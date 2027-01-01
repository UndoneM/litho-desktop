"""在项目目录运行 python -m unittest tests.ui.test_analysis_ui。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QImage
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QFileDialog

from litho.ui.analysis_ui import Analysis
import litho.imaging.layout as layout
import litho.imaging.process as process


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.widget = Analysis()
        self.addCleanup(self.widget.close)
        self.widget.resize(700, 490)
        self.widget.show()
        self.plot = self.widget.plot
        self.spy = QSignalSpy(self.widget.selected)
        self.mask = np.zeros((128, 128))
        self.mask[32:96, 59:69] = 1
        self.cd = np.array([[np.nan, 18, 21, 25], [16, 20, 22, 24], [15, 17, 19, 23.]])
        self.result = dict(focus=[-30, 0, 30], dose=[25, 39, 40, 55], cd=self.cd,
                           epe=abs(self.cd-20)/2, ler=self.cd*.01, lwr=self.cd*.02,
                           passed=abs(self.cd-20) <= 2, best=(1, 1), dof=30.)
        self.widget.set_result({}, self.mask, self.result)
        self.app.processEvents()

    def tab(self, index):
        self.widget.tabs.setCurrentIndex(index)
        self.app.processEvents()
        self.assertEqual(self.widget.width(), 700)
        self.assertFalse(self.plot.grab().isNull())

    def click(self, x, y):
        QTest.mouseClick(self.plot, Qt.LeftButton, pos=QPointF(x, y).toPoint())

    def test_grid_selection(self):
        self.assertEqual(self.spy.count(), 0)
        self.assertIn("偏离设计值最大", self.widget.metric_box.toolTip())
        self.assertIn("DOF", self.widget.tabs.tabToolTip(0))
        self.assertEqual(self.plot.data.current, (1, 1))
        box = self.plot.area(self.plot.size())
        self.click(20, 10)
        self.assertEqual(self.spy.count(), 0)
        for n, (i, j) in enumerate([(0, 3), (2, 0), (0, 0), (1, 2)]):
            box_metric = self.widget.metric_box
            box_metric.setCurrentIndex(n)
            key = ("cd", "epe", "ler", "lwr")[n]
            self.assertEqual((box_metric.currentText(), self.plot.metric_key), (key.upper(), key))
            self.assertEqual(box_metric.toolTip(), box_metric.itemData(n, Qt.ToolTipRole))
            self.assertIn(key.upper(), box_metric.toolTip())
            self.click(box.left()+box.width()*(i+.5)/3, box.bottom()-box.height()*(j+.5)/4)
            self.assertEqual(self.spy.at(n), [i, j])
            self.assertEqual(self.plot.data.current, (i, j))
            self.assertFalse(self.plot.grab().isNull())
        QTest.keyClick(self.plot, Qt.Key_Right)
        QTest.keyClick(self.plot, Qt.Key_Up)
        QTest.keyClick(self.plot, Qt.Key_Up)
        self.widget.best_button.click()
        self.assertEqual(self.spy.count(), 7)
        self.assertEqual([self.spy.at(k) for k in (4, 5, 6)], [[2, 2], [2, 3], [1, 1]])

    def test_curve_selection(self):
        box = self.plot.area(self.plot.size())
        for view, i, j, fraction in [(1, 2, 1, 1.), (2, 0, 2, .5)]:
            self.tab(view)
            x = box.left()+10+fraction*(box.width()-20)
            # 两条曲线共享 15–25 nm 的纵坐标范围，上下各加 9%。
            y = box.bottom()-(self.cd[i, j]-14.1)/11.8*box.height()
            self.click(x, y)
            self.assertEqual(self.spy.at(view-1), [i, j])
            self.click(box.left()+1, box.top()+1)
            self.assertEqual(self.spy.count(), view)
        self.tab(0)
        self.assertEqual(self.plot.data.current, (0, 2))
        self.assertTrue(self.widget.metric_box.isVisible())

    def test_curve_segments(self):
        self.tab(1)
        box = self.plot.area(self.plot.size())
        x = box.left()+10+.17*(box.width()-20)
        # 剂量 39 下，前两焦面的 CD 为 18 和 20，点击线段靠近第一个焦面处。
        self.click(x, box.bottom()-(18.68-14.1)/11.8*box.height())
        self.assertEqual(self.spy.at(0), [0, 1])
        self.cd[0, 1] = np.nan
        self.widget.set_result({}, self.mask, self.result)
        self.click(x, box.bottom()-(18.68-14.1)/11.8*box.height())
        self.assertEqual(self.spy.count(), 1)

    def test_target_orientation(self):
        self.mask.fill(0)
        self.mask[96:, :32] = 1
        self.widget.set_result({}, self.mask, self.result)
        preview = self.plot.data.target
        self.assertGreater(preview.pixelColor(5, 5).green(), preview.pixelColor(5, 90).green())

    def test_target_fractional_coverage(self):
        # 每个缩略像素覆盖 10⅔ 个原像素。第 10 列跨界，分给相邻两列。
        mask = np.zeros((1024, 1024))
        mask[512:, 10] = 1
        mask[:512, -128:] = 1
        mask.setflags(write=False)
        self.widget.set_result({}, mask, self.result)
        image = self.plot.data.target
        self.assertEqual((image.width(), image.height()), (96, 96))
        dark = image.pixelColor(2, 5).green()
        light = image.pixelColor(95, 90).green()
        self.assertGreater(light, dark)
        self.assertEqual(image.pixelColor(0, 90).green(), dark)
        self.assertEqual(image.pixelColor(95, 5).green(), dark)
        for x, coverage in enumerate((1/16, 1/32)):
            self.assertAlmostEqual(image.pixelColor(x, 5).green(),
                                   dark + coverage*(light-dark), delta=1)

    def test_set_current_silent(self):
        picked = QSignalSpy(self.plot.picked)
        for view, point in enumerate(((0, 3), (2, 0), (1, 2))):
            self.tab(view)
            before = self.plot.grab().toImage()
            with patch.object(self.plot, "update", wraps=self.plot.update) as update:
                self.widget.set_current(*point)
                update.assert_called_once_with()
            self.assertEqual(self.plot.data.current, point)
            self.assertNotEqual(before, self.plot.grab().toImage())
            self.assertEqual(self.widget.tabs.currentIndex(), view)
        for point in ((-1, 0), (3, 0), (0, -1), (0, 4)):
            self.widget.set_current(*point)
        self.assertEqual(self.plot.data.current, (1, 2))
        self.widget.set_result({}, None, None)
        self.widget.set_current(0, 0)
        self.assertIsNone(self.plot.data)
        self.assertEqual(picked.count(), 0)
        self.assertEqual(self.spy.count(), 0)

    def test_missing_and_reset(self):
        self.cd[:] = np.nan
        self.result.update(passed=np.zeros_like(self.cd, bool), dof=None, found=False)
        self.widget.set_result({}, self.mask, self.result)
        self.assertFalse(self.widget.best_button.isEnabled())
        for index in range(3):
            self.tab(index)
            self.click(*self.plot.area(self.plot.size()).center().toTuple())
        self.assertEqual(self.spy.count(), 1)
        self.assertEqual(self.plot.data.status((1, 1)), "无效")
        self.widget.set_result({}, None, None)
        self.assertFalse(self.widget.export_button.isEnabled())
        self.assertFalse(self.widget.grab().isNull())
        with self.assertRaises(ValueError):
            self.widget.export("empty.png")

    def test_custom_passed_and_singleton(self):
        data = dict(focus=[0], dose=[42], best=(0, 0), passed=[[False]],
                    cd=[[20]], epe=[[3]], dof=0., found=True)
        self.widget.set_result({"pattern": "custom"}, self.mask, data)
        self.assertIn("EPE", self.plot.data.rule)
        self.assertEqual(self.plot.data.status((0, 0)), "超限")
        for index in range(3):
            self.tab(index)
            self.click(*self.plot.area(self.plot.size()).center().toTuple())
            self.assertEqual(self.spy.at(index), [0, 0])

    def test_export(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "工艺结果"
            for view in range(3):
                self.tab(view)
                self.widget.export(path.with_suffix(".png"))
                img = QImage(str(path.with_suffix(".png")))
                self.assertGreaterEqual(img.width(), 1400)
                self.assertGreaterEqual(img.height(), 800)
                with patch.object(QFileDialog, "getSaveFileName",
                                  return_value=(str(path), "SVG 矢量图 (*.svg)")):
                    self.widget.export_button.click()
                svg = path.with_suffix(".svg")
                self.assertTrue(QSvgRenderer(str(svg)).isValid())
                self.assertIn(self.widget.tabs.tabText(view), svg.read_text("utf-8"))
            with self.assertRaises(ValueError):
                self.widget.export(path.with_suffix(".txt"))
            with self.assertRaises(OSError):
                self.widget.export(path / "missing.png")
            self.assertEqual(self.spy.count(), 0)

    def test_process(self):
        c = dict(n=128, size=256, pattern="H", source_count=5, scan_on=False,
                 focus_steps=3, focus_span=40, dose=45, dose_mode="fixed")
        target = layout.raster(c)
        initial = target.copy()
        for mode in ("fixed", "range", "auto"):
            c["dose_mode"] = mode
            result = process.run(c, target, lambda *_: None, lambda: False)
            snapshot = result["cd"].copy()
            self.widget.set_result(c, target, result)
            self.assertEqual(self.plot.data.current, result["best"])
            for view in range(3):
                self.tab(view)
            np.testing.assert_array_equal(result["cd"], snapshot)
            np.testing.assert_array_equal(target, initial)
            self.assertEqual(self.spy.count(), 0)


if __name__ == "__main__":
    unittest.main()
