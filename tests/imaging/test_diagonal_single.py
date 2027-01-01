"""单点分带、落点与坐标方向的离屏回归。"""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

import litho.imaging.order_axes as order_axes
from litho.ui.imaging.orders_ui import OrdersDialog, Spectrum, ORDER_COLORS


CONFIG = dict(n=128, size=128, wavelength=8, na=.5, source="point",
              apo_on=False, mask3d_on=False)
S = 1 / np.sqrt(2)
NORMALS = ((1, 0), (0, 1), (-S, S), (S, S))


class Projection(unittest.TestCase):
    def test_even_fft_and_odd_crop(self):
        rng = np.random.default_rng(17)
        d = Spectrum(CONFIG, rng.random((128, 128)) + 1j*rng.random((128, 128)))
        for power in (d.power, d.average, d.transmit(.6, -.25)):
            j, i = np.indices(power.shape) - len(power)//2
            for axis, (nx, ny) in enumerate(NORMALS):
                for pitch in (7.3, 29.7):
                    with self.subTest(shape=power.shape, axis=axis, pitch=pitch):
                        f = (i*nx + j*ny)*pitch/128
                        m = np.sign(f)*np.floor(abs(f)+.5)
                        expected = [power[m == k].sum() for k in (0, -1, 1, -2, 2)]
                        expected.append(power[abs(m) >= 3].sum())
                        np.testing.assert_allclose(d.bands(power, axis, pitch), expected,
                                                   atol=1e-15, rtol=1e-12)

    def test_large_projection_uses_linear_storage(self):
        d = Spectrum(CONFIG, np.eye(128))
        n = 4096
        power = np.broadcast_to(1., (n, n))
        with patch.object(order_axes, "indices", wraps=order_axes.indices) as indices:
            for axis in (2, 3):
                self.assertEqual(d.bands(power, axis, 24).sum(), n*n)
                i, j = indices.call_args.args[:2]
                self.assertEqual(np.broadcast(i, j).shape, (2*n-1,))

    def test_diagonal_half_bins_and_cache(self):
        d = Spectrum(CONFIG, np.eye(128))
        power = np.zeros_like(d.power)
        power[64, [63, 65]] = [1, 2]
        pitch = 64 / np.sqrt(.5)
        for axis, values in ((2, [2, 1]), (3, [1, 2])):
            np.testing.assert_array_equal(d.bands(power, axis, pitch), [0, *values, 0, 0, 0])
            for fixed in (d.power, d.average):
                d.bands(fixed, axis, 15)
                with patch.object(d, "_profile", side_effect=AssertionError):
                    self.assertAlmostEqual(d.bands(fixed, axis, 22).sum(), fixed.sum())


class DiagonalWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.w = OrdersDialog(None, CONFIG, np.eye(128))
        self.addCleanup(self.w.close)
        self.w.show()
        self.assertIs(self.w.reader.currentWidget(), self.w.strict)
        self.assertTrue(self.w.reader_buttons[0].isChecked())
        self.w.reader_buttons[1].click()
        self.assertIs(self.w.reader.currentWidget(), self.w.tabs)
        self.app.processEvents()

    def test_custom_default(self):
        from litho.imaging.diagonal_examples import geometry

        for axis in (2, 3):
            config = dict(CONFIG, **geometry(axis, 8, 12, 3))
            w = OrdersDialog(None, config, np.eye(128))
            self.addCleanup(w.close)
            self.assertIs(w.reader.currentWidget(), w.strict)
            self.assertTrue(w.reader_buttons[0].isChecked())
            w.reader_buttons[1].click()
            self.assertIs(w.reader.currentWidget(), w.tabs)
            self.assertEqual(w.axis.currentIndex(), axis)
            self.assertEqual(w.all_orders.axis.currentIndex(), axis)
            self.assertEqual((w.pupil.axis, w.map.axis), (axis, axis))

    def test_signed_positions_and_table(self):
        w = self.w
        self.assertEqual(tuple(w.axis.itemText(k) for k in range(w.axis.count())),
                         order_axes.LABELS)
        self.assertEqual(w.axis.toolTip(), order_axes.HINT)
        w.pitch.setValue(20)
        w.move_probe(.55, .2)
        for axis in (2, 3):
            w.axis.setCurrentIndex(axis)
            origin, scale, _ = w.pupil.geometry_units()
            image = w.pupil.grab().toImage()
            for col, m in enumerate((0, -1, 1, -2, 2), 1):
                x, y = w.source + np.array(NORMALS[axis]) * (.8*m)
                rho = np.hypot(x, y)
                state = "瞳内" if rho <= 1 else "截止"
                self.assertEqual(w.table.item(0, col).text(), f"{rho:.3f}  {state}")
                pos = (origin + QPointF(x, -y)*scale)*image.devicePixelRatio()
                color = ORDER_COLORS[m+2] if rho <= 1 else "white"
                self.assertEqual(image.pixelColor(pos.toPoint()), QColor(color))
            w.inspect(6, 0)
            self.assertIn("m=-1" if axis == 2 else "m=+1", w.detail.text())
            w.inspect(0, 6)
            self.assertIn("m=+1", w.detail.text())

    def test_spectrum_overlay_and_tab_sync(self):
        w = self.w
        w.pitch.setValue(24)
        for mode in range(4):
            w.mode.setCurrentIndex(mode)
            w.axis.setCurrentIndex(2)
            before = w.map.grab().toImage()
            heat = w.map.image.copy()
            w.axis.setCurrentIndex(3)
            self.assertEqual(w.map.image, heat)
            self.assertNotEqual(w.map.grab().toImage(), before)
        panel = w.all_orders
        with patch.object(panel, "activate"):
            w.tabs.setCurrentIndex(1)
            self.assertEqual((panel.axis.currentIndex(), panel.pitch.value()), (3, 24))
            panel.axis.setCurrentIndex(2)
            panel.pitch.setValue(37.5)
            w.tabs.setCurrentIndex(0)
        self.assertEqual((w.axis.currentIndex(), w.pitch.value()), (2, 37.5))
        self.assertEqual((w.pupil.axis, w.map.axis), (2, 2))


if __name__ == "__main__":
    unittest.main()
