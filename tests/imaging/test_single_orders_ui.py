"""单照明点瞳图的视野、级次标色与显示开关。"""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from litho.ui.imaging.all_orders_ui import ORDER_COLORS
from litho.ui.imaging.orders_ui import OrdersDialog


class SingleOrders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        c = dict(n=128, size=128, wavelength=8, na=.5, source="point")
        self.w = OrdersDialog(None, c, np.eye(128))
        self.addCleanup(self.w.close)
        self.w.show()
        self.assertIs(self.w.reader.currentWidget(), self.w.strict)
        self.assertTrue(self.w.reader_buttons[0].isChecked())
        self.w.reader_buttons[1].click()
        self.assertIs(self.w.reader.currentWidget(), self.w.tabs)
        self.app.processEvents()
        self.plot = self.w.pupil

    def pixels(self):
        image = self.plot.grab().toImage().convertToFormat(QImage.Format_RGB32)
        return np.frombuffer(image.constBits(), dtype=np.uint32).reshape(
            image.height(), image.width()).copy()

    def test_off_axis_fit_and_colors(self):
        w = self.w
        self.assertIn("轴上点", w.windowTitle())
        self.assertTrue(w.show_outside.isChecked())
        w.pitch.setValue(5)
        w.move_probe(.8, -.4)
        for axis in (0, 1):
            w.axis.setCurrentIndex(axis)
            origin, scale, extent = self.plot.geometry_units()
            self.assertGreater(extent, 3.5)
            pixels = self.pixels()
            for m, color in zip(range(-2, 3), ORDER_COLORS):
                with self.subTest(axis=axis, order=m):
                    xy = np.array(w.source)
                    xy[axis] += m * 16 / w.pitch.value()
                    point = origin + QPointF(xy[0], -xy[1])*scale
                    x, y = (point*self.plot.devicePixelRatioF()).toPoint().toTuple()
                    self.assertTrue(self.plot.rect().contains(point.toPoint()))
                    rgb = QColor(color).rgb()
                    self.assertEqual(pixels[y, x], QColor("white").rgb() if m else rgb)
                    self.assertIn(rgb, pixels[y-8:y+9, x-8:x+9])
                    self.assertGreater(np.count_nonzero(pixels == rgb), 200)

    def test_toggle_only_changes_pupil_view(self):
        w = self.w
        w.axis.setCurrentIndex(0)
        w.pitch.setValue(12)
        w.move_probe(.8, .4)
        def readings():
            return [w.table.item(r, c).text() for r in range(4) for c in range(7)]
        values = readings()
        original = self.pixels()
        old_scale = self.plot.geometry_units()[1]
        power = w.current
        spectrum = w.map.image.copy()
        QTest.mouseClick(w.show_outside, Qt.LeftButton)
        self.assertGreater(self.plot.geometry_units()[1], old_scale)
        pixels = self.pixels()
        for m, tint in zip(range(-2, 3), ORDER_COLORS):
            self.assertEqual(bool(np.any(pixels == QColor(tint).rgb())), m in (-1, 0))
        self.assertEqual(readings(), values)
        self.assertIs(w.current, power)
        self.assertEqual(w.map.image, spectrum)
        QTest.mouseClick(w.show_outside, Qt.LeftButton)
        np.testing.assert_array_equal(self.pixels(), original)

    def test_extreme_pitches_and_probe(self):
        w = self.w
        w.move_probe(0, 0)
        for axis in (0, 1):
            w.axis.setCurrentIndex(axis)
            for pitch in (.001, 1e6):
                w.pitch.setValue(pitch)
                pixels = self.pixels()
                for color in ORDER_COLORS[:5]:
                    self.assertGreater(np.count_nonzero(pixels == QColor(color).rgb()), 200)
        w.pitch.setValue(5)
        origin, scale, _ = self.plot.geometry_units()
        QTest.mouseClick(self.plot, Qt.LeftButton, pos=(origin + QPointF(.5, -.25)*scale).toPoint())
        np.testing.assert_allclose(w.source, [.5, .25], atol=1/scale)


if __name__ == "__main__":
    unittest.main()
