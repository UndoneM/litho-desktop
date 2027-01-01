"""离屏验证严格瞳图的坐标、筛选、探针和交互。"""
import os
from types import SimpleNamespace
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import litho.imaging.exact_orders as exact_orders
from litho.ui.strict_plot import StrictPlot, ORDER_COLORS


def solve(beams, axis=1, limit=3, beam=None):
    op = SimpleNamespace(size=10, F=1, beams=np.asarray(beams, float),
                         _amp=lambda u, v: np.full_like(u, .5))
    return exact_orders.solve(SimpleNamespace(op=op), axis, 25, 12.5, limit, beam=beam)


def point(view, u, v):
    c, r = view.transform()
    return (c+QPointF(u, -v)*r).toPoint()


class StrictPlotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.left, self.right = StrictPlot(), StrictPlot(after=True)
        self.data = solve([[.2, 0, .5], [0, 0, .5]], beam=1)
        for view in (self.left, self.right):
            view.resize(450, 300)
            view.set_data(self.data)
            view.show()
            self.addCleanup(view.deleteLater)
            self.addCleanup(view.close)
        self.app.processEvents()

    def test_filter_and_scale(self):
        a, b = self.left, self.right
        self.assertEqual(a.transform(), b.transform())
        self.assertEqual((a.minimumWidth(), a.minimumHeight()), (200, 180))
        for m in range(-3, 4):
            pt = point(a, 0, .4*m)
            self.assertEqual(a._hit(pt), m+3)
            self.assertEqual(b._hit(pt), m+3 if abs(m) < 2 else None)
        for view in (a, b):
            view.set_data(self.data, False, 0)
            self.assertIsNone(view._hit(point(view, 0, .4)))
            self.assertEqual(view._hit(point(view, 0, 0)), 3)
            view.set_data(self.data, False)
            self.assertIsNone(view._hit(point(view, 0, 1.2)))
            view.set_data(None)
            self.assertIsNone(view._hit(point(view, 0, 0)))
            view.grab()

    def test_diagonal_read_and_pick(self):
        a = self.left
        data = solve([[0, 0, 1]], axis=2)
        a.set_data(data)
        readings, picks = [], []
        a.read.connect(readings.append)
        a.picked.connect(picks.append)
        for i, status in ((4, "通过"), (1, "零振幅"), (6, "截止")):
            pt = point(a, data["u"][i], data["v"][i])
            if i == 4:
                self.assertLess(pt.x(), 225)
                self.assertLess(pt.y(), 150)
            QTest.mouseMove(a, pt)
            QTest.mouseClick(a, Qt.LeftButton, pos=pt)
            self.assertIn(status, readings[-1])
            self.assertIn(f"m={i-3:+d}", readings[-1])
        self.assertEqual(picks, [1, -2, 3])
        a.set_data(self.data)
        QTest.mouseMove(a, point(a, 0, 0))
        for part in ("光源 2", "m=0", "u=0", "v=0", "入射功率 0.25", "通过功率 0.0625"):
            self.assertIn(part, readings[-1])
        a.set_data(None)
        self.assertEqual(readings[-1], "")

    def test_colors_and_zero(self):
        a = self.left
        im = a.grab().toImage()
        for m in (-1, 0, 1):
            self.assertEqual(im.pixelColor(point(a, 0, .4*m)), QColor(ORDER_COLORS[m+2]))
        self.assertNotEqual(im.pixelColor(point(a, 0, .8)), QColor(ORDER_COLORS[4]))
        self.data["after"][3] = 0
        self.right.set_data(self.data)
        self.assertIsNone(self.right._hit(point(self.right, 0, 0)))

    def test_linked_navigation(self):
        a, b = self.left, self.right
        a.link_view(b)
        picks = []
        a.picked.connect(picks.append)
        pt = point(a, 0, .4)
        wheel = QWheelEvent(pt, a.mapToGlobal(pt), QPoint(), QPoint(0, 120),
                            Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
        self.app.sendEvent(a, wheel)
        self.assertGreater(a.transform()[1], 110)
        self.assertEqual(point(b, 0, .4), pt)
        end = pt + QPoint(30, 25)
        QTest.mousePress(a, Qt.LeftButton, pos=pt)
        QTest.mouseMove(a, end)
        QTest.mouseRelease(a, Qt.LeftButton, pos=end)
        self.assertEqual(point(b, 0, .4), end)
        self.assertEqual(picks, [])
        QTest.mouseDClick(b, Qt.LeftButton, pos=end)
        self.assertEqual(a.transform(), b.transform())
        self.assertEqual(point(a, 0, 0), QPoint(225, 150))

    def test_overlap_and_outside(self):
        a = self.left
        data = solve([[0, 0, .5], [.4, 0, .5]], axis=0)
        a.set_data(data)
        # 光源 1 的 +1 级与光源 2 的 0 级重合，筛选后应能分别读取。
        pt = point(a, .4, 0)
        self.assertTrue(a._layer()[2])
        row = a._hit(pt)
        picks = []
        a.picked.connect(picks.append)
        QTest.mouseClick(a, Qt.LeftButton, pos=pt)
        self.assertEqual(picks, [data["mx"][row]])
        a.set_data(data, selected=1)
        self.assertEqual(a._hit(point(a, .4, 0)), 4)
        for show in (True, False):
            a.set_data(data, show, selected=-3)
            pt = point(a, -1.2, 0)
            self.assertTrue(a.rect().contains(pt))
            self.assertEqual(a._hit(pt), 0 if show else None)
            self.assertEqual(a._hit(point(a, -.8, 0)), 7)

    def test_dense(self):
        xy = np.linspace(-.6, .6, 256)
        beams = np.column_stack([np.tile(xy, 256), np.repeat(xy, 256), np.ones(65536)])
        data = solve(beams, axis=0, limit=8)
        for a in (self.left, self.right):
            a.set_data(data)
            image = a.grab().toImage()
            hits, layer, merged = a._layer()
            self.assertTrue(merged)
            self.assertGreater(np.count_nonzero(hits), 1000)
            pt = point(a, 0, 0)
            row = a._hit(pt)
            self.assertGreater(data["after"][row], 0)
            m = int(data["mx"][row])
            color = ORDER_COLORS[m+2 if abs(m) <= 2 else 5]
            self.assertEqual(image.pixelColor(pt), QColor(color))
            for _ in range(20):
                self.assertEqual(a._hit(pt), row)
                self.assertIs(a._layer()[1], layer)


if __name__ == "__main__":
    unittest.main()
