"""光源与掩模优化 面板回归测试。使用已有结果结构，无需运行优化器。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import unittest

import numpy as np
from PySide6.QtCore import QPoint, QSize, Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

import optimization_ui as ui
import resist


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        if not QFontDatabase.families() and os.name == "nt":
            QFontDatabase.addApplicationFont(os.path.join(os.environ["WINDIR"], "Fonts", "msyh.ttc"))

    def setUp(self):
        self.panel = ui.Comparison()
        self.panel.resize(700, 520)
        self.panel.show()
        self.addCleanup(self.panel.deleteLater)
        self.addCleanup(self.panel.close)
        self.goal = np.zeros((128, 128))
        self.goal[90:100, 20:36] = 1
        self.printed = self.goal.copy()
        self.printed[90:92, 20:36] = 0
        self.printed[:2, :3] = 1
        self.printed[10:12, 80:90] = 1
        self.c = dict(n=128, size=256, pattern="HV", target="H", source="point")
        self.result = dict(mask=self.printed, source_points=[[0, .5, 1], [0, -.5, 3]], history=[])

    def show_result(self):
        self.panel.set_result(self.c, self.goal, self.result, self.printed, 2*self.goal,
                              {"binary": self.printed, "resist": .8*self.printed},
                              {"binary": self.goal, "resist": .9*self.goal})
        self.app.processEvents()

    def test_layout_orientation_and_common_scale(self):
        p = self.panel
        self.assertTrue(p.empty.isVisible())
        self.show_result()
        self.assertFalse(p.empty.isVisible())
        self.assertEqual(p.size(), QSize(700, 520))
        self.assertFalse(p.grab().isNull())
        for pair in p.tiles:
            for tile in pair:
                self.assertTrue(tile.isVisible())
                self.assertGreater(tile.height(), 90)
        first, last = p.tiles[0]
        self.assertEqual(first.image.pixelIndex(25, 127-90), 5)  # 原始轮廓，+Y 向上
        self.assertEqual(last.image.pixelIndex(25, 127-90), 1)   # 移除
        self.assertEqual(last.image.pixelIndex(1, 127), 4)       # 新增
        self.assertEqual(p.tiles[1][0].image.pixelIndex(25, 127-95), 128)
        self.assertEqual(p.tiles[1][1].image.pixelIndex(25, 127-95), 255)
        self.assertEqual(p.tiles[2][0].image.pixelIndex(25, 127-90), 1)
        self.assertEqual(p.tiles[2][0].image.pixelIndex(1, 127), 2)
        p.mode.setCurrentIndex(1)
        self.assertEqual(p.tiles[2][1].image.pixelIndex(25, 127-95), 230)
        self.assertIn("100.000%", p.legends[3].text())
        self.assertIn("75.000%", p.legends[3].text())
        self.assertIn("权重变化最大", p.tiles[3][0].toolTip())

    def test_original_target_and_area(self):
        # 每像素 4 nm²。优化后掩模有变，但显影精确还原原始目标。
        for target, over in (("H", 24), ("V", 80), ("both", 104)):
            self.c["target"] = target
            self.show_result()
            under = 0 if target == "V" else 128
            for key, value in (("over_nm2", over), ("under_nm2", under), ("error_nm2", over+under)):
                self.assertEqual([float(cell.text()) for cell in self.panel.cells[key]],
                                 [value, 0, -value])
        self.assertEqual(self.panel.cells["loss"][0].text(), "—")
        self.assertFalse(self.panel.curve.grab().isNull())

    def test_history_stages_and_refresh(self):
        history = [
            dict(round=0, stage="原始", loss=.2, error_nm2=200, worst_nm2=210),
            dict(round=1, stage="光源", loss=.12, error_nm2=150, accepted=True),
            dict(round=1, stage="边缘", loss=.12, error_nm2=150, worst_nm2=155, accepted=False),
        ]
        self.result.update(history=history)
        self.show_result()
        p = self.panel
        self.assertEqual([cell.text() for cell in p.cells["loss"]], ["0.2", "0.12", "-0.08"])
        self.assertEqual(p.cells["error_nm2"][1].text(), "150")
        self.assertEqual(len(p.curve.history), 3)
        for index in range(p.metric_box.count()):
            p.metric_box.setCurrentIndex(index)
            self.assertEqual(p.curve.key, p.metric_box.currentData())
            self.assertFalse(p.curve.grab().isNull())
        history[0]["loss"] = 0
        self.assertEqual(p.curve.history[0]["loss"], .2)
        self.result = dict(history=[dict(error_nm2=0)])
        self.show_result()
        self.assertEqual(p.curve.key, "error_nm2")
        self.assertEqual(len(p.curve.history), 1)
        self.assertFalse(p.grab().isNull())
        self.assertIn("保持不变", p.tiles[3][1].toolTip())

    def test_optimizer_records_and_displayed_print_are_distinct(self):
        self.result.update(before=dict(error_nm2=160), after=dict(error_nm2=4))
        self.show_result()
        cells = self.panel.cells["error_nm2"]
        self.assertEqual([float(cell.text()) for cell in cells], [160, 4, -156])
        self.assertIn("152 → 0 nm²", self.panel.tiles[2][1].toolTip())
        self.assertEqual(self.result["source_points"][1][2], 3)
        self.assertEqual(self.result["after"], dict(error_nm2=4))

    def test_zoom_pan_reset_and_replace(self):
        self.show_result()
        p = self.panel
        for i in range(4):
            QTest.mouseClick(p.tiles[i][1], Qt.LeftButton)
            self.app.processEvents()
            self.assertTrue(p.dialog.isVisible())
            view = p.dialog.findChild(ui._Zoom)
            self.assertEqual(view.images, [tile.image for tile in p.tiles[i]])
            controls = {button.text(): button for button in p.dialog.findChildren(QPushButton)}
            controls["放大"].click()
            self.assertEqual(view.factor, 2)
            QTest.mousePress(view, Qt.LeftButton, pos=QPoint(100, 100))
            QTest.mouseMove(view, QPoint(145, 150))
            QTest.mouseRelease(view, Qt.LeftButton, pos=QPoint(145, 150))
            self.assertLess(view.center.x(), .5)
            self.assertFalse(view.grab().isNull())
            controls["复位"].click()
            self.assertEqual(view.factor, 1)
            self.assertEqual(view.center.x(), .5)
            if i == 3:
                self.show_result()
            else:
                p.dialog.close()
            self.assertIsNone(p.dialog)

    def test_zero_field_readonly_and_bad_grid(self):
        a = np.zeros_like(self.goal)
        a.setflags(write=False)
        dev = resist.develop({}, a)
        self.panel.set_result({}, a, {}, a, a, dev, dev)
        self.assertEqual(self.panel.tiles[1][0].image.pixelIndex(0, 0), 0)
        self.assertFalse(self.panel.grab().isNull())
        with self.assertRaisesRegex(ValueError, "同尺寸"):
            self.panel.set_result({}, a, {}, a, a[:-1], dev, dev)
        self.assertEqual(self.panel.cells["error_nm2"][0].text(), "0")


if __name__ == "__main__":
    unittest.main()
