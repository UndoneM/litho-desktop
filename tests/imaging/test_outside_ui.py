"""瞳外参考中心的真实 Qt 绘制、坐标反查与功率隔离。"""
import os
from time import monotonic, sleep
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import Qt, QPointF, QEvent, QCoreApplication
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import litho.ui.imaging.all_orders_ui as ui
from litho.ui.imaging.orders_ui import Spectrum


class OutsideUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def panel(self, beams=None, axis=0, pitch=16.):
        c = dict(n=128, size=128, na=.5, wavelength=8, source="custom",
                 source_points=beams or [[.25, .5, 2], [-.5, 0, 1]], mask3d_on=False)
        w = self.w = ui.AllOrders(Spectrum(c, np.ones((128, 128))))
        self.addCleanup(QCoreApplication.sendPostedEvents, None, QEvent.DeferredDelete)
        self.addCleanup(w.close)
        w.set_reference(axis, pitch)
        w.resize(1000, 710)
        w.show()
        w.activate()
        self.wait()
        return w

    def wait(self):
        deadline = monotonic()+8
        while self.w.result is None and monotonic() < deadline:
            self.app.processEvents()
            sleep(.003)
        self.app.processEvents()
        self.assertIsNotNone(self.w.result, self.w.summary.text())

    @staticmethod
    def screen(view, x, y):
        center, scale = view.transform()
        return center + QPointF(x, -y)*scale

    def test_switch_geometry_and_power_isolation(self):
        w = self.panel()
        self.assertFalse(w.outside.isChecked())
        self.assertEqual(w.outside_points.shape, (0, 6))
        result, maps = w.result, w.maps
        before = [result[k].copy() for k in ("before", "after", "counts")]
        image = w.data.op.image(0).copy()
        left, right = w.views
        with patch.object(ui.pupil_orders, "project", wraps=ui.pupil_orders.project) as project, \
                patch.object(ui.pupil_orders, "outside_points", wraps=ui.pupil_orders.outside_points) as points:
            w.outside.click()
            self.app.processEvents()
            points.assert_called_once()
            c, beams, axis, pitch = points.call_args.args
            self.assertIs(beams, w.data.op.beams)
            self.assertEqual((c["wavelength"], c["na"], axis, pitch), (8., .5, 0, 16.))
            self.assertEqual(w.outside_points.shape, (6, 6))
            self.assertIn("振幅可能为零", w.outside_note.text())
            for width, mode in ((1000, "级次色"), (540, "功率图")):
                w.resize(width, 620)
                w.mode.setCurrentIndex(w.mode.findText(mode))
                w.range_db.setValue(85)
                self.app.processEvents()
                self.assertEqual(left.transform()[1], right.transform()[1])
                self.assertEqual(w.width(), width)
                entrance, exit_image = [view.grab().toImage() for view in w.views]
                for x, y, m, *_ in w.outside_points:
                    point = self.screen(left, x, y)
                    np.testing.assert_allclose(left.coords(point), (x, y))
                    color = ui.ORDER_COLORS[int(m)+2]
                    px, py = round(point.x()), round(point.y())
                    for dx, dy in ((0, 0), (-2, 2), (2, 2), (-2, -2), (2, -2)):
                        self.assertTrue(left.rect().contains(px+dx, py+dy))
                        self.assertEqual(entrance.pixelColor(px+dx, py+dy).name(), color)
                    self.assertNotEqual(exit_image.pixelColor(self.screen(right, x, y).toPoint()).name(), color)
            w.outside.click()
            self.app.processEvents()
            self.assertEqual(len(w.outside_points), 0)
            self.assertIsNone(left.overlay)
            self.assertIs(w.result, result)
            self.assertIs(w.maps, maps)
            self.assertFalse(w.delay.isActive())
            project.assert_not_called()
        for key, original in zip(("before", "after", "counts"), before):
            np.testing.assert_array_equal(result[key], original)
        np.testing.assert_array_equal(w.data.op.image(0), image)

    def test_mouse_zoom_pin_and_inside(self):
        w = self.panel(axis=1)
        w.outside.click()
        self.app.processEvents()
        left, right = w.views
        anchor = QPointF(.25, -2.5)
        target = self.screen(left, .25, 2.5)
        with patch.object(ui.pupil_orders, "probe", wraps=ui.pupil_orders.probe) as probe:
            QTest.mouseMove(left, target.toPoint())
            self.app.processEvents()
            self.assertIsNotNone(w.marker)
            self.assertIsNone(w.cell)
            for text in ("m = +2", "光源 #1", "+2.50000"):
                self.assertIn(text, w.readout.text())
            QTest.mouseClick(left, Qt.LeftButton, pos=target.toPoint())
            self.assertTrue(w.pinned)
            self.assertIn("已锁定", w.readout.text())
            QTest.mouseMove(right, right.rect().center())
            self.assertIsNotNone(w.marker)
            w.zoom_to(3, anchor)
            self.app.processEvents()
            np.testing.assert_allclose(left.coords(target), (.25, 2.5))
            self.assertEqual(left.transform()[1], right.transform()[1])
            QTest.mouseClick(left, Qt.LeftButton, pos=target.toPoint())
            self.assertFalse(w.pinned)
            self.assertIsNone(w.marker)
            w.inspect(.25, 2.5, 1)
            self.assertIsNone(w.marker)
            self.assertFalse(w.hover.isActive())
            probe.assert_not_called()
        w.zoom_to(1)
        self.app.processEvents()
        QTest.mouseClick(left, Qt.LeftButton, pos=self.screen(left, .25, .5).toPoint())
        self.assertEqual(w.cell, (500, 600))
        self.assertTrue(w.pinned)
        w.outside.click()
        self.assertFalse(w.pinned)
        self.assertIsNone(w.cell)
        self.assertEqual(w.offset, QPointF())

    def test_rim_marker_does_not_steal_power_probe(self):
        # 真实零级落点 (0.99, 0)，另一束光的 +1 级几何中心 (1.01, 0)。
        w = self.panel([[.99, 0, 1], [.01, 0, 1]])
        w.outside.click()
        self.app.processEvents()
        self.assertLess(.02*w.views[0].transform()[1], 5.)
        w.inspect(.99, 0)
        self.assertEqual(w.cell, (796, 400))
        self.assertIsNone(w.marker)
        self.assertTrue(w.hover.isActive())
        w.inspect(1.01, 0)
        self.assertIsNone(w.cell)
        self.assertFalse(w.hover.isActive())
        self.assertIn("光源 #2", w.readout.text())
        self.assertIn("m = +1", w.readout.text())

    def test_overlap_filters_and_reference(self):
        w = self.panel([[-.5, 0, 1], [.5, 0, 1]])
        w.outside.click()
        w.inspect(1.5, 0.)
        self.assertIn("m = +2", w.readout.text())
        self.assertIn("+1、+2", w.breakdown.text())
        for code, expected in (("+2", {2}), ("first", {-1, 1}), ("higher", {-2, 2}),
                               ("other", set()), ("zero", set()), ("all", {-2, -1, 1, 2})):
            w.band.setCurrentIndex(w.band.findData(code))
            self.assertIsNone(w.marker)
            self.assertFalse(len(w.outside_points))
            self.wait()
            self.assertEqual(set(w.outside_points[:, 2]), expected)
        w.set_reference(1, 32.)
        self.wait()
        np.testing.assert_allclose(np.abs(w.outside_points[:, 1]), 1.)
        self.assertEqual(len(w.outside_points), 4)
        w.pitch.setValue(64.)
        self.wait()
        self.assertEqual(w.outside_points.shape, (0, 6))
        np.testing.assert_array_equal(w.extent, (1., 1.))
        self.assertIn("没有瞳外", w.readout.text())


if __name__ == "__main__":
    unittest.main()
