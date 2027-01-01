"""曝光成像 的光学一致性与 Qt 离屏交互回归。"""
import copy
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import Qt, QCoreApplication, QEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import litho.ui.imaging.orders_ui as ui


class SpectrumTests(unittest.TestCase):
    def test_components_and_parseval(self):
        c = dict(n=128, size=256, source="custom",
                 source_points=[[.61, -.2, 1], [-.4, .5, 3]],
                 pupil_map=[[.2, .3, .7], [1, .92, .9]],
                 mask_axis="y", angle=-8, polarization="unpolarized",
                 coeff=[0, .1, .2, .4] + [0]*60)
        mask = np.random.default_rng(71).random((128, 128))
        d = ui.Spectrum(c, mask)
        expected = d.op.components(17).mean(axis=(1, 2))
        actual = [d.transmit(x, y).sum() for x, y, w in d.op.beams]
        np.testing.assert_allclose(actual, expected, rtol=1e-12)
        self.assertAlmostEqual(d.average.sum(), d.op.image(-5).mean())
        region = slice(d.center-d.h, d.center+d.h+1)
        np.testing.assert_allclose(d.power[region, region], d.incident)
        self.assertLess(d.total, (mask**2).mean())
        for axis in (0, 1):
            for power in (d.power, d.average):
                self.assertAlmostEqual(d.bands(power, axis, 44).sum(), power.sum())

    def test_frequency_sign_cutoff_and_zero_amplitude(self):
        y, x = np.indices((128, 128))
        c = dict(n=128, size=128, wavelength=8, na=.5, source="point",
                 apo_on=False, mask3d_on=False)
        d = ui.Spectrum(c, np.exp(-2j*np.pi*(8*x-6*y)/128))
        self.assertAlmostEqual(d.power[64-6, 64+8], 1)
        self.assertAlmostEqual(d.transmit(0, .75).sum(), 1)
        self.assertLess(d.transmit(.01, .75).sum(), 1e-26)
        self.assertAlmostEqual(d.total, 1)
        self.assertEqual(ui.Spectrum(c, x*0).average.sum(), 0)

    def test_periodic_mask_and_half_bins(self):
        c = dict(n=128, size=128, wavelength=8, na=.5,
                 source="point", apo_on=False, mask3d_on=False)
        mask = np.tile([1.]*8 + [0.]*8, (128, 8))
        d = ui.Spectrum(c, mask)
        self.assertAlmostEqual(d.total, .5)
        bands = d.bands(d.average, 0, 16)
        first = (1 / (16*np.sin(np.pi/16)))**2
        np.testing.assert_allclose(bands, [.25, first, first, 0, 0, 0], atol=1e-15)
        line = np.zeros_like(mask)
        line[64, [60, 76, 84]] = [1, 2, 3]
        for axis, values in enumerate((line, line.T)):
            np.testing.assert_array_equal(d.bands(values, axis, 16), [0, 1, 0, 0, 2, 3])


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def assert_strict_default(self, w):
        self.assertIs(w.reader.currentWidget(), w.strict)
        self.assertTrue(w.reader_buttons[0].isChecked())
        self.assertIn("一维理想线栅", w.reader_buttons[0].text())
        self.assertTrue(w.strict.active)
        self.assertFalse(w.all_orders.active)
        self.assertFalse(w.all_orders.delay.isActive())
        self.assertIsNone(w.all_orders.job)
        self.assertIsNone(w.all_orders.result)

    def test_desktop_orders_button(self):
        import main

        window = main.Window()
        self.addCleanup(QCoreApplication.sendPostedEvents, None, QEvent.DeferredDelete)
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        errors = []
        window.error = errors.append
        window.settings.load(dict(main.config.defaults(), n=128, source="point"))
        before = ui._windows.copy()
        next(b for b in window.editables if b.text() == "衍射级次").click()
        timer = main.C.QElapsedTimer()
        timer.start()
        while window.worker is not None and timer.elapsed() < 12000:
            QTest.qWait(10)
        self.assertIsNone(window.worker)
        self.assertFalse(errors)
        dialog, = ui._windows - before
        self.addCleanup(dialog.close)
        self.assert_strict_default(dialog)
        self.assertIn("一维理想线栅", window.status.text())

    def test_controls(self):
        c = dict(n=128, source="custom", source_points=[[.25, .5, 2], [-.7, 0, 1]])
        original = copy.deepcopy(c)
        mask = np.eye(128)
        w = ui.show_orders(None, c, mask)
        try:
            self.app.processEvents()
            self.assertTrue(w.isVisible())
            self.assert_strict_default(w)
            w.reader_buttons[1].click()
            self.assertIs(w.reader.currentWidget(), w.tabs)
            self.assertEqual(w.tabs.currentIndex(), 0)
            self.assertTrue(w.pupil.isVisible())
            self.assertFalse(w.all_orders.active)
            w.beam.setCurrentIndex(2)
            self.assertEqual(w.source, (-.7, 0))
            average = w.data.average.copy()
            # QRect.center() is one pixel short on each even-sized axis.
            origin, _, _ = w.pupil.geometry_units()
            QTest.mouseClick(w.pupil, Qt.LeftButton, pos=origin.toPoint())
            self.assertLess(np.hypot(*w.source), .03)
            self.assertEqual(w.beam.currentIndex(), 0)
            w.move_probe(2, 2)
            self.assertAlmostEqual(np.hypot(*w.source), 1.)
            w.move_probe(0, 0)
            w.x.setValue(.6)
            w.axis.setCurrentIndex(0)
            w.pitch.setValue(44)
            self.assertIn("瞳内", w.table.item(0, 2).text())
            self.assertIn("截止", w.table.item(0, 3).text())
            for mode in range(4):
                w.mode.setCurrentIndex(mode)
                self.assertFalse(w.grab().isNull())
                w.inspect(-3, 2)
                self.assertIn("(-3, 2)", w.detail.text())
            np.testing.assert_array_equal(w.data.average, average)
            np.testing.assert_array_equal(mask, np.eye(128))
            self.assertEqual(c, original)
        finally:
            w.close()
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self.assertNotIn(w, ui._windows)


if __name__ == "__main__":
    unittest.main()
