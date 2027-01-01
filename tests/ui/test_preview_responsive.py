"""Offscreen checks for focus/dose browsing. No RCWA or device required."""
import os
import pickle
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import main
from PySide6.QtTest import QSignalSpy
from litho.ui import result_browser as browser
from litho.ui.analysis_ui import Analysis
from litho.ui.viewer import Panel


class PreviewResponsive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = main.W.QApplication.instance() or main.W.QApplication([])

    def settle(self):
        for _ in range(6):
            self.app.processEvents()

    def until(self, done):
        end = time.monotonic() + 5
        while not done():
            self.app.processEvents()
            time.sleep(.002)
            self.assertLess(time.monotonic(), end)
        self.settle()

    def widget(self, widget, width, height):
        self.addCleanup(widget.deleteLater)
        self.addCleanup(widget.close)
        widget.setAttribute(main.Qt.WA_DontShowOnScreen)
        widget.resize(width, height)
        widget.show()
        self.settle()
        return widget

    def test_worker_sweep_drag_and_release(self):
        w = self.widget(main.Window(), 1460, 925)
        errors = []
        w.error = errors.append
        c = dict(main.precision.engineering_example(), n=256, compute_backend='cpu', em_on=False,
                 source='point', scan_on=False, focus_steps=3, dose_mode='range', dose_steps=3)
        worker = main.Worker(c, 'process', w)
        worker.start()
        self.assertTrue(worker.wait(10000))
        self.assertIsNone(worker.error)
        rec = worker.output
        self.assertIn('_initial_frame', rec)
        w.present(rec)
        self.settle()
        self.assertFalse(w.refreshing)
        i, j = w.displayed
        target = ((i+1) % 3, (j+1) % 3)
        air = w.view.views[1]
        signals = QSignalSpy(air.im.sigImageChanged)
        point = main.C.QPointF(0, 40)

        def geometry():
            pos = air.view.getViewBox().mapViewToScene(point)
            return air.view.size(), air.view.mapTo(w, pos.toPoint())

        before = geometry()
        calls = []
        release = threading.Event()
        original = browser.full_frame

        def delayed(record, key, stop):
            calls.append((key, threading.get_ident()))
            release.wait(3)
            return original(record, key, stop)

        with patch.object(browser, 'full_frame', side_effect=delayed):
            try:
                with patch.object(main.process, 'evaluate', wraps=main.process.evaluate) as evaluate, \
                        patch.object(main.resist, 'develop', wraps=main.resist.develop) as develop:
                    w.sliders[1].setSliderDown(True)
                    w.sliders[1].setValue(target[1])
                    self.until(lambda: not w.preview_timer.isActive())
                    self.assertEqual(signals.count(), 0)
                    self.assertEqual(geometry(), before)
                    w.sliders[0].setSliderDown(True)
                    w.sliders[1].setSliderDown(False)
                    w.sliders[0].setValue((i+2) % 3)
                    w.sliders[0].setValue(target[0])
                    self.until(lambda: not w.preview_timer.isActive())
                    self.assertEqual(signals.count(), 1)
                    self.assertEqual(geometry(), before)
                    self.assertEqual(w.analysis.plot.data.current, target)
                    self.assertFalse(w.export_btn.isEnabled())
                    self.assertFalse(w.browser.wait.isActive())
                    self.assertIsNone(w.browser.job)
                    self.assertFalse(calls)
                    evaluate.assert_not_called()
                    develop.assert_not_called()
                w.sliders[0].setSliderDown(False)
                self.until(lambda: bool(calls))
                tick = threading.Event()
                main.C.QTimer.singleShot(0, tick.set)
                self.until(tick.is_set)
                self.assertTrue(w.refreshing)
                self.assertNotEqual(calls[0][1], threading.get_ident())
            finally:
                release.set()
                self.until(lambda: w.browser.job is None and not w.browser.wait.isActive())
            self.assertFalse(errors)
            self.assertEqual(w.displayed, target)
            self.assertEqual(geometry(), before)
            self.assertTrue(w.export_btn.isEnabled())
            expected, *_ = main.process.evaluate(c, w.current_img, w.current_dose, rec['goal'])
            np.testing.assert_array_equal(w.dev['resist'], expected['resist'])
            w.best()
            self.assertEqual(w.displayed, (i, j))
            w.pick(*target)
            self.assertEqual(w.displayed, target)
            self.assertEqual([key for key, _ in calls], [target])

    def test_small_previews_and_missing_field(self):
        for n in (128, 256, 512):
            c = dict(main.config.defaults(), n=n, pattern='custom', compute_backend='cpu')
            images = np.zeros((1, n, n))
            images[:, n//4:n//2, :] = .6
            record = dict(c=c, result=dict(images=images, dose=[25., 50.], passed=np.ones((1, 2))))
            self.assertTrue(browser.large(record))
            browser.thumbnails(record, lambda: False)
            expected = main.resist.develop(c, images[0], 50.)['resist']
            with patch.object(main.resist, 'develop', side_effect=AssertionError):
                air, response = browser.preview(record, 0, 1)
                self.assertTrue(np.shares_memory(air, images))
                np.testing.assert_allclose(response, expected, atol=2e-6)
                record.pop('_latent_preview')
                self.assertIsNone(browser.preview(record, 0, 0)[1])

    def test_received_plane_reuses_immutable_storage(self):
        # Simulate the array layout received from the separate solver.
        buffers = []

        def receive(buffer):
            buffers.append(memoryview(np.array(buffer.raw())))

        original = np.arange(2*128*128, dtype=float).reshape(2, 128, 128)
        packet = pickle.dumps(original, protocol=5, buffer_callback=receive)
        images = pickle.loads(packet, buffers=buffers)
        goal = np.zeros((128, 128))
        record = dict(c=dict(main.config.defaults(), n=128), mask=goal, goal=goal,
                      result=dict(images=images, passed=np.ones((2, 1)), best=(0, 0)))
        with patch.object(browser, 'full_frame', return_value=None):
            browser.prepare(record, lambda: False)
        stack = record['result']['images']
        self.assertTrue(np.shares_memory(images, stack))
        np.testing.assert_array_equal(stack, original)
        self.assertFalse(stack.flags.writeable)
        panel = self.widget(Panel('stack'), 500, 430)
        with patch('litho.ui.viewer.zlib.crc32', side_effect=AssertionError):
            panel.set_data(stack[0], 256)
            panel.set_data(stack[1], 256)
            panel.set_data(stack[1], 256)

    def test_line_centres_and_zoom_across_preview(self):
        panel = self.widget(Panel('Y'), 500, 430)
        stack = np.zeros((3, 256, 256))
        for image, start, intensity in zip(stack, (160, 160, 168), (1., .7, .8)):
            image[start:start+8, 40:216] = intensity
        stack.flags.writeable = False
        panel.set_data(stack[0], 256)
        panel.view.setRange(main.C.QRectF(-45, -10, 90, 90), padding=0)
        self.settle()
        bounds = panel.view.viewRange()
        for image, expected in zip(stack, (36, 36, 44)):
            thumb = np.empty((64, 64), np.float32)
            main.process._store_preview(thumb, image)
            thumb.flags.writeable = False
            panel.preview(thumb, 256)
            spy = QSignalSpy(panel.im.sigImageChanged)
            panel.preview(thumb.view(), 256)
            self.assertEqual(spy.count(), 0)
            for full in (False, True):
                if full:
                    panel.set_data(image, 256)
                self.settle()
                rows = np.flatnonzero(panel.im.image.max(axis=1))
                centre = panel.im.mapToParent(main.C.QPointF(0, rows.mean()+.5))
                self.assertEqual(centre.y(), expected)
                np.testing.assert_allclose(panel.view.viewRange(), bounds)

    def test_dense_heatmap_focus_and_dose_orientation(self):
        a = self.widget(Analysis(), 920, 500)
        axis = np.arange(80)
        cd = np.full((80, 80), 18.)
        cd[:40, 40:] = 22.
        cd[40:, 40:] = np.nan
        a.set_result({}, None, dict(focus=axis, dose=axis+1, cd=cd,
                                    best=(0, 0), passed=np.zeros_like(cd, bool)))
        self.settle()
        image = a.plot.grab().toImage()
        box = a.plot.area(a.plot.size())

        def color(i, j):
            x = box.left() + (i+.5)*box.width()/80
            y = box.bottom() - (j+.5)*box.height()/80
            return image.pixelColor(main.C.QPointF(x, y).toPoint()*image.devicePixelRatio()).name()

        self.assertEqual(color(20, 60), '#ad392f')
        self.assertEqual(color(20, 20), '#225793')
        self.assertEqual(color(60, 60), '#e9eff4')

    def test_dense_plot_reuses_only_static_content(self):
        a = self.widget(Analysis(), 920, 500)
        axis = np.arange(33)
        cd = 20 + np.sin(axis[:, None] + axis)
        result = dict(focus=axis, dose=axis+1, cd=cd, epe=cd-20,
                      best=(0, 0), passed=cd >= 20)
        a.set_result({}, None, result)
        for view in range(3):
            a.tabs.setCurrentIndex(view)
            self.settle()
            before = a.plot.grab().toImage()
            with patch.object(a.plot, 'draw', wraps=a.plot.draw) as draw:
                a.set_current(5+view, 10+view)
                after = a.plot.grab().toImage()
                draw.assert_not_called()
            self.assertNotEqual(before, after)
        a.tabs.setCurrentIndex(0)
        self.settle()
        with patch.object(a.plot, 'draw', wraps=a.plot.draw) as draw:
            a.metric_box.setCurrentIndex(1)
            a.plot.grab()
            self.assertTrue(draw.called)
            draw.reset_mock()
            a.set_result({}, None, dict(result, epe=cd))
            a.plot.grab()
            self.assertTrue(draw.called)


if __name__ == '__main__':
    unittest.main()
