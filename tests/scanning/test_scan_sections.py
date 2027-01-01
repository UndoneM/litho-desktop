"""单点曝光的时间曲线、场内取点和正交截面。"""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from matplotlib.backend_bases import MouseEvent
from PySide6.QtWidgets import QApplication

import litho.ui.scanning.scan_ui as scan_ui


class ScanSectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        config = {"scan12c": {"extent": "custom", "centers": [[26, 10], [145, 0]]}}
        d = self.d = scan_ui.Editor(None, config)
        self.addCleanup(d.deleteLater)
        self.addCleanup(d.close)
        self.assertTrue(d.calculate(), d.summary.text())
        d.show()
        self.app.processEvents()
        self.r = d.result
        self.fig = d.canvas.figure
        self.center = next(i for i, f in enumerate(self.r["fields"]) if f.x == 26)
        d.field.setValue(self.center + 1)

    def click_point(self, axis, j, k):
        d = self.d
        d.draw()
        d.canvas.draw()
        idx = d.field.value()-1, j, k
        xy = self.fig.axes[axis].transData.transform((self.r["x"][idx], self.r["y"][idx]))
        event = MouseEvent("button_press_event", d.canvas, *xy, button=1)
        d.canvas.callbacks.process(event.name, event)
        self.assertEqual(d.point, (j, k))
        self.assertTrue(d.redraw.isActive())

    def test_pick_time_and_sections(self):
        d, r, i = self.d, self.r, self.center
        self.assertFalse(d.section_box.isVisible())
        self.click_point(1, 14, 3)
        d.tabs.setCurrentIndex(1)
        self.assertTrue(d.section_box.isVisible())
        self.assertEqual(d.section_box.currentIndex(), 0)
        d.draw()
        np.testing.assert_allclose(self.fig.axes[1].lines[0].get_xdata(),
                                   np.sort(r["time"][i, 14, 3]))
        for mode, axis in ((1, "x"), (2, "y")):
            d.section_box.setCurrentIndex(mode)
            self.assertTrue(d.redraw.isActive())
            j, k = 20 + mode, 4 + mode
            self.click_point(0, j, k)
            line = (i, j, slice(None)) if mode == 1 else (i, slice(None), k)
            for key in ("ma", "msd", "focus_ma", "focus_msd", "height"):
                with self.subTest(axis=axis, metric=key):
                    d.metric_box.setCurrentIndex(d.metric_box.findData(key))
                    self.assertEqual(d.metric_box.currentData(), key)
                    d.draw()
                    ax = self.fig.axes[1]
                    self.assertEqual(ax.get_xlabel(), axis.upper() + " / mm")
                    self.assertIn(d.metric_box.currentText() + " / nm", ax.get_ylabel())
                    np.testing.assert_allclose(ax.lines[0].get_xdata(), r[axis][line])
                    np.testing.assert_allclose(ax.lines[0].get_ydata(), r[key][line])
                    np.testing.assert_allclose(ax.lines[-1].get_xydata(),
                                               [[r[axis][i, j, k], r[key][i, j, k]]])
        d.section_box.setCurrentIndex(0)
        d.draw()
        self.assertEqual(self.fig.axes[-1].get_ylabel(), "归一权重")
        order = np.argsort(r["time"][i, j, k])
        np.testing.assert_allclose(self.fig.axes[1].lines[0].get_ydata(), r["nce"][i, j, k][order])

    def test_height_only_on_single_point_and_time_is_nce(self):
        d, r, i = self.d, self.r, self.center
        box = d.metric_box
        self.assertEqual(box.findData("height"), -1)
        box.setCurrentIndex(box.findData("focus_msd"))
        d.tabs.setCurrentIndex(1)
        box.setCurrentIndex(box.findData("height"))
        self.click_point(0, 12, 5)
        d.draw()
        d.canvas.draw()
        left, right = self.fig.axes[:2]
        self.assertIn("晶圆面形高度", left.get_title())
        dots = left.collections[1]
        np.testing.assert_allclose(dots.get_array(), r["height"][i][r["valid"][i]])
        self.assertLess(dots.norm.vmin, 0)
        self.assertIn("NCEz", right.get_title())
        self.assertEqual(right.get_ylabel(), "NCEz / nm")
        self.assertIn("时间曲线为几何 NCEz", d.detail.text())
        idx = i, 12, 5
        order = np.argsort(r["time"][idx])
        np.testing.assert_allclose(right.lines[0].get_ydata(), r["nce"][idx][order])
        np.testing.assert_allclose(right.lines[1].get_ydata(), r["ma"][idx])
        d.tabs.setCurrentIndex(0)
        d.draw()
        self.assertEqual(box.findData("height"), -1)
        self.assertEqual(box.currentData(), "focus_msd")
        self.assertNotIn("height", d.overviews)

    def test_initial_edge_cross_has_multiple_samples(self):
        d = self.d
        mask = self.r["valid"][self.center]
        mask[:] = False
        mask[:12, :10] = True
        mask[12:20, 8] = True
        d.select()
        j, k = d.point
        self.assertGreaterEqual(mask[j, :].sum(), 7)
        self.assertGreaterEqual(mask[:, k].sum(), 7)

    def test_edge_and_missing_samples(self):
        d, r = self.d, self.r
        d.tabs.setCurrentIndex(1)
        d.section_box.setCurrentIndex(1)
        i = 1 - self.center
        d.field.setValue(i + 1)
        j, k = d.point
        valid = r["valid"][i, j]
        self.assertFalse(valid.all())
        r["ma"][i, j, ~valid] = 42
        r["ma"][i, j, 3] = np.nan
        d.draw()
        z = self.fig.axes[1].lines[0].get_ydata()
        self.assertTrue(np.isnan(z[~valid]).all())
        self.assertTrue(np.isnan(z[3]))
        self.assertTrue(np.isfinite(z[[2, 4]]).all())
        r["msd"][i, j] = np.nan
        d.metric_box.setCurrentIndex(d.metric_box.findData("msd"))
        d.draw()
        d.canvas.draw()
        ax = self.fig.axes[1]
        self.assertEqual(ax.texts[0].get_text(), "截面无有效数据")
        np.testing.assert_allclose(ax.lines[1].get_xdata(), r["x"][i, j, k])


if __name__ == "__main__":
    unittest.main()
