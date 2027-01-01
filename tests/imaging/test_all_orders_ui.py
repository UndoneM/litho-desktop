"""全源面板的真实光学投射、鼠标读数和任务生命周期。"""
import os
from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import Qt, QPointF, QThread, QCoreApplication, QEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from litho.ui.imaging.orders_ui import Spectrum
import litho.ui.imaging.all_orders_ui as ui


class AllOrdersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        c = dict(n=128, size=128, na=.5, wavelength=8, source="custom",
                 source_points=[[.25, .5, 2], [-.5, 0, 1]],
                 mask3d_on=False, pupil_map=[[.4, .7], [.6, .9]])
        self.data = Spectrum(c, np.ones((128, 128)))
        self.w = ui.AllOrders(self.data)
        self.w.resize(1000, 650)
        self.w.show()
        self.app.processEvents()

    def tearDown(self):
        self.w.shutdown()
        self.w.close()
        self.w.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)

    def wait(self, ready):
        end = monotonic()+6
        while not ready() and monotonic() < end:
            self.app.processEvents()
            sleep(.003)
        self.app.processEvents()
        self.assertTrue(ready(), self.w.summary.text())

    def test_lazy_power_scale_and_orientation(self):
        w = self.w
        w.set_reference(1, 16.)
        self.assertIsNone(w.job)
        self.assertIsNone(w.result)
        with patch.object(ui.pupil_orders, "project", wraps=ui.pupil_orders.project) as project:
            w.activate()
            self.wait(lambda: w.result is not None)
            a, b = w.result["before"], w.result["after"]
            self.assertEqual(int(w.result["counts"].sum()), 2)
            self.assertAlmostEqual(a.sum(), 1.)
            self.assertAlmostEqual(a[600, 500], 2/3)
            self.assertAlmostEqual(b.sum()/self.data.op.clear, self.data.average.sum())
            self.assertIn(f"{b.sum():.8g}", w.totals[1].text())
            self.assertEqual(w.key, ("all", 1, 16.))
            self.assertEqual(w.mode.currentText(), "级次色")
            self.assertFalse(w.gradient.isVisible())
            for view in w.views:
                self.assertEqual(view.image.pixelColor(500, 200).name(), "#ffd16b")
            result, maps = w.result, w.maps
            w.activate()
            w.set_reference(1, 16.)
            w.mode.setCurrentIndex(w.mode.findText("功率图"))
            for width in (600, 1150, 800):
                w.resize(width, 600)
                self.app.processEvents()
                self.assertEqual(w.views[0].size().height(), w.views[1].size().height())
                self.assertFalse(w.grab().isNull())
            w.range_db.setValue(95)
            self.app.processEvents()
            self.assertEqual(project.call_count, 1)
            self.assertTrue(w.gradient.isVisible())
            self.assertIs(w.result, result)
            self.assertIs(w.maps, maps)
            self.assertIs(w.result["before"], a)
            self.assertFalse(w.delay.isActive())
            left, right = w.views
            self.assertGreater(left.image.pixelIndex(500, 200), right.image.pixelIndex(500, 200))
            self.assertEqual(left.image.pixelIndex(500, 600), 0)
            origin, radius = left.transform()
            target = origin+QPointF(.25, -.5)*radius
            np.testing.assert_allclose(left.coords(target), (.25, .5))
            QTest.mouseMove(left, target.toPoint())
            self.wait(lambda: "光源 #1" in w.details.text())
            self.assertEqual(w.cell, (500, 600))
            self.assertIn("+0.5000", w.readout.text())
            QTest.mouseClick(left, Qt.LeftButton, pos=target.toPoint())
            QTest.mouseMove(left, origin.toPoint())
            self.assertTrue(w.pinned)
            self.assertEqual(w.cell, (500, 600))
            QTest.mouseClick(left, Qt.LeftButton, pos=origin.toPoint())
            self.assertFalse(w.pinned)
            w.zoom_to(4., QPointF(.25, -.5))
            np.testing.assert_allclose(left.coords(target), (.25, .5))
            self.assertEqual(left.transform()[1], right.transform()[1])
            w.pan(QPointF(4, -4))
            self.assertEqual(w.offset, QPointF(.75, -.75))
            QTest.mouseDClick(right, Qt.LeftButton)
            self.assertEqual(w.zoom, 1.)
            self.assertEqual(w.offset, QPointF())
            w.mode.setCurrentIndex(w.mode.findText("级次色"))
            self.app.processEvents()
            self.assertEqual(left.image.pixelColor(500, 200).name(), "#ffd16b")
            self.assertIs(w.result, result)
            self.assertIs(w.maps, maps)
            self.assertFalse(w.delay.isActive())
            self.assertEqual(project.call_count, 1)

    def test_all_reclassifies_on_axis_and_pitch_changes(self):
        w = self.w
        # FFT (+2, −1) 在第一束光下落入 (u, v) = (0.5, 0.375)。
        h = self.data.h
        self.data.incident[h-1, h+2] = .25
        w.set_reference(1, 128.)
        self.assertTrue(w.axis.isEnabled())
        self.assertTrue(w.pitch.isEnabled())
        with patch.object(ui.pupil_orders, "project", wraps=ui.pupil_orders.project) as project:
            w.activate()
            baseline = None
            for count, (axis, pitch, m, color) in enumerate((
                    (1, 128., -1, "#41e5ce"), (0, 128., 2, "#c99aff"),
                    (0, 64., 1, "#ff868c")), 1):
                with self.subTest(axis=axis, pitch=pitch):
                    if count > 1:
                        w.set_reference(axis, pitch)
                        self.assertIsNone(w.result)
                        self.assertIsNone(w.maps)
                        self.assertIsNone(w.cell)
                        self.assertTrue(w.delay.isActive())
                    self.wait(lambda: w.result is not None)
                    r = w.result
                    self.assertEqual(w.key, ("all", axis, pitch))
                    self.assertEqual((r["band"], r["axis"], r["pitch"]), w.key)
                    self.assertEqual(project.call_count, count)
                    self.assertEqual(project.call_args.args[2:], w.key)
                    self.assertIs(project.call_args.kwargs["classify"], True)
                    if baseline is None:
                        baseline = (r["before"], r["after"])
                    for side, key in enumerate(("before", "after")):
                        np.testing.assert_array_equal(r[key], baseline[side])
                        self.assertGreater(r[key][550, 600], 0.)
                        bands = r["groups"][side, :, 550, 600]
                        self.assertEqual(np.count_nonzero(bands), 1)
                        self.assertEqual(bands[m+2], r[key][550, 600])
                        self.assertEqual(w.views[side].image.pixelColor(600, 250).name(), color)
                    w.inspect(.5, .375)
                    self.wait(lambda: "FFT 索引 (+2, -1)" in w.details.text())
                    self.assertIn(f"m = {m:+d}", w.details.text())

    def test_revisited_reference_rejects_queued_projection(self):
        w = self.w
        w.set_reference(1, 16.)
        with patch.object(ui.pupil_orders, "project", wraps=ui.pupil_orders.project) as project:
            w.activate()
            old = w.job
            # 工作线程已完成，但主线程尚未处理 finished。切回相同键也要丢弃旧任务。
            self.assertTrue(old.wait(6000))
            self.assertIsNone(old.error)
            self.assertIsNotNone(old.result)
            old_result, (_, old_maps, _, _) = old.result
            self.assertIsNone(w.result)
            w.set_reference(0, 37.)
            w.set_reference(1, 16.)
            self.assertTrue(old.cancelled.is_set())
            self.assertEqual(w.key, old.key)
            self.wait(lambda: w.result is not None)
            self.assertEqual(project.call_count, 2)
            self.assertEqual([call.args[2:] for call in project.call_args_list], [w.key, w.key])
            self.assertIsNot(w.result, old_result)
            self.assertIsNot(w.maps, old_maps)
            self.assertFalse(w.delay.isActive())
            self.assertIsNone(w.job)

    def test_debounce_band_and_empty(self):
        w = self.w
        with patch.object(ui.pupil_orders, "project", wraps=ui.pupil_orders.project) as project:
            w.activate()
            self.wait(lambda: w.result is not None)
            w.band.setCurrentIndex(w.band.findData("zero"))
            w.band.setCurrentIndex(w.band.findData("first"))
            w.set_reference(1, 32.)
            w.pitch.setValue(16.)
            self.wait(lambda: w.result is not None)
            self.assertEqual(project.call_count, 2)
            self.assertEqual(w.key, ("first", 1, 16.))
            self.assertEqual(w.result["after"].sum(), 0.)
            self.assertEqual(w.views[0].image.pixelIndex(400, 400), 0)
            w.band.setCurrentIndex(w.band.findData("dc"))
            self.wait(lambda: w.result is not None)
            self.assertFalse(w.axis.isEnabled())
            self.assertFalse(w.pitch.isEnabled())
            self.assertEqual(project.call_count, 3)
            self.assertEqual(w.result["band"], "dc")
            self.assertAlmostEqual(w.result["before"].sum(), 1.)

    def test_cancel_replace_and_shutdown(self):
        w = self.w
        entered, stopped = Event(), Event()
        original = ui.pupil_orders.project
        workers = []

        def slow(data, side, band, axis, pitch, progress, cancel, classify=False):
            workers.append(QThread.currentThread())
            if band == "dc":
                return original(data, side, band, axis, pitch, progress, cancel, classify=classify)
            entered.set()
            while not cancel():
                sleep(.002)
            stopped.set()
            raise InterruptedError

        with patch.object(ui.pupil_orders, "project", slow):
            w.activate()
            self.wait(entered.is_set)
            w.band.setCurrentIndex(w.band.findData("dc"))
            self.wait(lambda: w.result is not None)
            self.assertTrue(stopped.is_set())
            self.assertEqual(w.result["band"], "dc")
            self.assertTrue(all(t is not self.app.thread() for t in workers))
            entered.clear()
            stopped.clear()
            w.band.setCurrentIndex(w.band.findData("all"))
            self.wait(entered.is_set)
            w.shutdown()
            self.assertTrue(stopped.is_set())
            self.assertIsNone(w.job)
            w.activate()
            self.assertIsNone(w.job)

    def test_ignore_late_probe_and_reset_on_filter(self):
        w = self.w
        w.activate()
        self.wait(lambda: w.result is not None)
        entered = Event()
        release = Event()
        original = ui.pupil_orders.probe

        def blocked(*args, cancel):
            entered.set()
            release.wait(2)
            return original(*args, cancel=cancel)

        with patch.object(ui.pupil_orders, "probe", blocked):
            w.inspect(.2525, .5)
            self.assertEqual(w.cell, (500, 600))
            self.assertIn("吸附", w.readout.text())
            self.wait(entered.is_set)
            w.inspect(-.5, 0)
            release.set()
            self.wait(lambda: "光源 #2" in w.details.text())
            self.assertEqual(w.cell, (200, 400))
            w.band.setCurrentIndex(w.band.findData("higher"))
            self.assertIsNone(w.cell)
            self.wait(lambda: w.result is not None)
            self.assertNotIn("光源 #2", w.details.text())

    def test_probe_interrupt_on_move_filter_and_close(self):
        w = self.w
        w.activate()
        self.wait(lambda: w.result is not None)
        entered, cancelled = Event(), Event()

        def waiting(*args, cancel):
            entered.set()
            deadline = monotonic()+2
            while not cancel():
                if monotonic() >= deadline:
                    raise TimeoutError("反查没有收到取消信号")
                sleep(.002)
            cancelled.set()
            raise InterruptedError

        def start():
            entered.clear()
            cancelled.clear()
            w.inspect(.25, .5)
            self.wait(entered.is_set)

        with patch.object(ui.pupil_orders, "probe", waiting):
            start()
            w.inspect(.25, .5)
            self.assertFalse(w.job.cancelled.is_set())
            w.inspect(-.5, 0)
            self.assertTrue(w.job.cancelled.is_set())
            self.wait(cancelled.is_set)
            w.inspect(0, 0)
            self.wait(lambda: w.job is None)
            self.assertIn("无入射功率", w.details.text())
            start()
            w.band.setCurrentIndex(w.band.findData("dc"))
            self.wait(cancelled.is_set)
            self.wait(lambda: w.result is not None)
            self.assertEqual(w.result["band"], "dc")
            self.assertIsNone(w.cell)
            start()
            w.close()
            self.assertTrue(cancelled.is_set())
            self.assertIsNone(w.job)
            self.assertFalse(w.hover.isActive())
            self.assertFalse(w.delay.isActive())

    def test_same_cell_revisited_ignores_queued_completion(self):
        w = self.w
        w.activate()
        self.wait(lambda: w.result is not None)
        previous = [dict(source=90, i=0, j=0, u=.25, v=.5, before=1., after=1.)]
        current = [dict(previous[0], source=0)]
        with patch.object(ui.pupil_orders, "probe", side_effect=[previous, current]) as probe:
            w.inspect(.25, .5)
            w.hover.stop()
            w._launch()
            self.assertTrue(w.job.wait(2000))
            # 线程已返回，但 Qt 尚未向主线程派发 finished。
            w.inspect(-.5, 0)
            w.inspect(.25, .5)
            self.app.processEvents()
            self.assertNotIn("光源 #91", w.details.text())
            self.wait(lambda: "光源 #1" in w.details.text())
            self.assertEqual(probe.call_count, 2)

    def test_error_and_retry(self):
        with patch.object(ui.pupil_orders, "project", side_effect=ValueError("投射异常")):
            self.w.activate()
            self.wait(lambda: self.w.job is None)
            self.assertIn("投射异常", self.w.summary.text())
        self.assertTrue(self.w.retry.isVisible())
        self.w.retry.click()
        self.wait(lambda: self.w.result is not None)


if __name__ == "__main__":
    unittest.main()
