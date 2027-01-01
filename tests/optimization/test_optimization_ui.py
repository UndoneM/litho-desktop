"""光源与掩模优化 面板回归测试。使用已有结果结构，无需运行优化器。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import unittest

import numpy as np
from PySide6.QtCore import QPoint, QSize, Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QTableWidget

import litho.ui.optimization.optimization_ui as ui
import litho.imaging.resist as resist
import litho.imaging.source as source
import litho.ui.imaging.pupil_view as pupil_view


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

    def test_solver_start_sparse_basis_and_common_colors(self):
        points = source.facets()
        basis = points[:, :2].tolist()
        self.result.update(initial_source_points=points.tolist(), source_basis=basis,
                           source_points=points[[0, 90]].tolist())
        self.show_result()
        _, (before, after), legend, detail = self.panel.pairs["source"]
        self.assertIn("点亮 253 → 2", legend)
        self.assertIn("0.395% → 50.000%", legend)
        self.assertIn("0.2–0.9", detail)
        self.assertEqual(before.size(), after.size())
        for i in (0, 1, 90):
            x, y = basis[i]
            pos = round(384+318*x), round(384-318*y)
            self.assertEqual(before.pixelColor(*pos), pupil_view.color(2/253))
            self.assertEqual(after.pixelColor(*pos), pupil_view.color(int(i != 1)))
        self.assertEqual(self.result["initial_source_points"][0][2], 1.)

    def test_legacy_coordinates_and_equal_diameters(self):
        self.result["source_points"] = [[.31, .43, 1], [.31, -.43, 2], [.31, -.43, 1]]
        self.show_result()
        _, (_, image), legend, detail = self.panel.pairs["source"]
        self.assertIn("点亮 1 → 2", legend)
        self.assertNotIn("候选", detail)
        for y, weight in ((.43, .25), (-.43, .75)):
            row = round(384-318*y)
            for dx in (0, 10):
                self.assertEqual(image.pixelColor(round(384+318*.31)+dx, row), pupil_view.color(weight))
            self.assertEqual(image.pixelColor(500, row).name(), "#0a2032")

    def test_assist_area_is_separate_from_main_changes(self):
        bars = np.zeros_like(self.goal, dtype=bool)
        bars[:2, :3] = True
        bars.setflags(write=False)
        self.result["sraf"] = bars
        self.show_result()
        _, (before, after), legend, _ = self.panel.pairs["mask"]
        self.assertEqual(before.pixelIndex(1, 127), 0)
        self.assertEqual(after.pixelIndex(1, 127), 6)
        self.assertEqual(after.pixelIndex(80, 117), 4)
        for label in ("主图新增 80 nm²", "主图移除 128 nm²", "辅助条 24 nm²"):
            self.assertIn(label, legend)
        self.result["sraf"] = bars[:-1]
        with self.assertRaisesRegex(ValueError, "辅助条"):
            self.show_result()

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

    def open_details(self):
        self.panel.details.click()
        self.app.processEvents()
        dialog = self.panel.dialog
        self.assertTrue(dialog.isVisible())
        return dialog.findChild(QTableWidget), " ".join(w.text() for w in dialog.findChildren(QLabel))

    def test_details_decisions_and_step_deltas(self):
        self.c.update(smo_on=False, opc_on=True, sraf_on=True)
        history = [
            dict(round=0, stage="原始", error_nm2=100),
            dict(round=1, stage="边缘", accepted=True, method="移边", tested=5,
                 error_nm2=92, added_nm2=8, removed_nm2=4, sraf_nm2=0, sraf_peak=0),
            dict(round=1, stage="辅助图形", accepted=False, method="", tested=8,
                 rejected_geometry=2, rejected_print=3, no_gain=5, error_nm2=92,
                 sraf_nm2=12, sraf_peak=.72, active_directions=253),
            dict(round=2, stage="边缘", accepted=False, tested=0, rejected_geometry=0),
        ]
        self.result.update(history=history)
        self.show_result()
        history[1]["method"] = "已修改"
        table, labels = self.open_details()
        self.assertIn("未启用阶段　光源", labels)
        self.assertEqual(table.rowCount(), 4)
        for i, term in ((1, "OPC"), (2, "SRAF")):
            self.assertEqual(table.item(i, 1).text(), history[i]["stage"])
            self.assertIn(term, table.item(i, 1).toolTip())
        self.assertEqual(table.editTriggers(), QTableWidget.NoEditTriggers)
        def row(i):
            return {table.horizontalHeaderItem(j).text().replace("\n", ""): table.item(i, j).text()
                    for j in range(table.columnCount())}
        self.assertEqual(row(0)["决策与原因"], "基准")
        self.assertEqual(row(0)["较上步变化"], "—")
        for key, expected in {"方法": "移边", "较上步变化": "-8", "主图新增": "8",
                              "主图移除": "4", "辅助区峰比": "—"}.items():
            self.assertEqual(row(1)[key], expected)
        for key, expected in {"测试数": "8", "规则排除": "2", "辅助区超限": "3", "无收益": "5",
                              "名义错印": "92", "较上步变化": "0", "光源正权点": "253",
                              "辅助面积": "12", "辅助区峰比": "0.72"}.items():
            self.assertEqual(row(2)[key], expected)
        for reason in ("未采纳", "规则排除", "辅助区超限", "无收益"):
            self.assertIn(reason, row(2)["决策与原因"])
        self.assertIn("无候选进入测试", row(3)["决策与原因"])

    def test_details_missing_history_and_legacy_values(self):
        self.show_result()
        table, labels = self.open_details()
        self.assertIsNone(table)
        self.assertIn("暂无逐轮记录", labels)
        self.result.update(history=[dict(round=0, stage="原始", error_nm2=0)])
        self.show_result()
        self.assertIsNone(self.panel.dialog)
        self.assertIn("仅有原始记录", self.open_details()[1])
        self.result["history"].extend([dict(accepted=False, error_nm2=2, method=None),
                                       dict(error_nm2=None, loss=float("nan")), dict(error_nm2=5)])
        self.show_result()
        table, labels = self.open_details()
        self.assertNotIn("未启用阶段", labels)
        self.assertIn("原因未记录", table.item(1, 2).text())
        self.assertEqual(table.item(1, 3).text(), "—")
        delta = next(j for j in range(table.columnCount()) if "变化" in table.horizontalHeaderItem(j).text())
        self.assertEqual([table.item(i, delta).text() for i in range(4)], ["—", "+2", "—", "—"])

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
