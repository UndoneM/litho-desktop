"""Offscreen checks for the non-scanning image viewer."""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6 import QtCore as C, QtWidgets as W
from PySide6.QtTest import QSignalSpy, QTest

from litho.ui.viewer import Viewer


class ViewerSections(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.v = Viewer()
        self.addCleanup(self.v.deleteLater)
        self.addCleanup(self.v.close)
        self.v.resize(1050, 640)
        self.v.show()
        self.requests = QSignalSpy(self.v.request_stack)
        self.z = np.array([-40., -10., 80.])
        k, y, x = np.indices((3, 8, 8))
        self.images = (100*k + 10*y + x).astype(np.float32)

    def refresh(self, focus, images, current=-10.):
        v = self.v
        v.set_stack(focus, images, current)
        im = self.images[1]
        v.update_data({'size': 80}, im, im, im, {'resist': im}, {})
        self.app.processEvents()

    def test_request_only_on_click_and_async_return(self):
        v = self.v
        self.assertEqual([v.direction.itemText(i) for i in range(v.direction.count())],
                         ['沿 X', '沿 Y', 'XOZ 空中像', 'YOZ 空中像'])
        v.direction.setCurrentIndex(2)
        for z, images in [(self.z, None), (self.z[:1], self.images[:1])]:
            self.refresh(z, images)
            v.direction.setCurrentIndex(3)
            v.locate(12, -18)
            self.assertTrue(v.compute.isVisible())
            self.assertEqual(v.compute.text(), '计算轴向截面')
        self.assertEqual(self.requests.count(), 0)
        QTest.mouseClick(v.compute, C.Qt.LeftButton)
        self.assertEqual(self.requests.count(), 1)
        self.assertEqual(self.requests.at(0), [])
        v.direction.setCurrentIndex(0)
        self.refresh(self.z, self.images)
        self.assertTrue(v.trace.isVisible())
        v.direction.setCurrentIndex(3)
        self.assertTrue(v.section.isVisible())
        self.assertFalse(v.compute.isVisible())
        self.refresh(self.z, None)
        self.assertTrue(v.compute.isVisible())
        self.assertFalse(v.section.isVisible())
        self.assertEqual(self.requests.count(), 1)

    def test_physical_axes_and_profile_round_trip(self):
        v = self.v
        self.refresh(self.z, self.images)
        v.views[1].cursor.emit(14, -24)
        s = v.section
        for mode, axis, fixed, cursor, data in [
            (2, 'X', 'Y = -25.00 nm', 14, self.images[:, 1, :]),
            (3, 'Y', 'X = 15.00 nm', -24, self.images[:, :, 5]),
        ]:
            v.direction.setCurrentIndex(mode)
            self.app.processEvents()
            self.assertTrue(s.isVisible())
            self.assertFalse(v.legend.isVisible())
            self.assertEqual(v.label.text(), fixed)
            self.assertEqual(s.getAxis('bottom').labelText, axis+' / nm')
            self.assertEqual(s.getAxis('left').labelText, '离焦 Z / nm')
            self.assertEqual(s.focus_line.value(), -10)
            self.assertEqual(s.cursor_line.value(), cursor)
            self.assertEqual(float(v.peak.text()), data.max())
            np.testing.assert_allclose(s.image.getLevels(), [0, data.max()])
            pixels = s.image.image
            rows = len(pixels)
            self.assertGreaterEqual(rows, 513)
            np.testing.assert_allclose(pixels[[0, (rows-1)//4, -1]], data)
            np.testing.assert_allclose(pixels[(rows-1)//8], data[:2].mean(axis=0))
            for col, row, u, z in [(0, 0, -35, -40), (7, rows-1, 35, 80)]:
                point = s.image.mapToParent(C.QPointF(col+.5, row+.5))
                self.assertAlmostEqual(point.x(), u)
                self.assertAlmostEqual(point.y(), z)
            v.direction.setCurrentIndex(mode-2)
            self.assertTrue(v.trace.isVisible())
            self.assertTrue(v.legend.isVisible())
            curves = v.trace.listDataItems()
            self.assertEqual(len(curves), 3)
            np.testing.assert_array_equal(curves[1].getData()[1], data[1])
        self.assertEqual(self.requests.count(), 0)

    def test_section_click_keeps_fixed_coordinate_and_focus(self):
        v = self.v
        v.direction.setCurrentIndex(2)
        self.refresh(self.z, self.images)
        v.locate(14, -24)
        s = v.section
        for mode in (2, 3):
            v.direction.setCurrentIndex(mode)
            self.app.processEvents()
            before = v.xy.copy()
            pos = s.getViewBox().mapViewToScene(C.QPointF(-8, 50))
            QTest.mouseClick(s.viewport(), C.Qt.LeftButton, pos=s.mapFromScene(pos))
            self.app.processEvents()
            self.assertAlmostEqual(v.xy[mode-2], -8, delta=.5)
            self.assertEqual(v.xy[3-mode], before[3-mode])
            for panel in v.views:
                np.testing.assert_allclose([panel.x.value(), panel.y.value()], v.xy)
            self.assertEqual(s.focus_line.value(), -10)
        self.refresh(self.z, self.images, 80)
        self.assertEqual(s.focus_line.value(), 80)
        self.assertEqual(self.requests.count(), 0)


if __name__ == '__main__':
    unittest.main()
