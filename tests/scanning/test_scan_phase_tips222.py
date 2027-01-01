"""核对场序与两份时序 CSV 的提示，区分运动类型、扫描阶段和有效曝光。"""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication

from litho.ui.scanning import scan_ui


class ScanPhaseTipsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.editor = scan_ui.Editor(None, {"scan12c": {"extent": "single"}})
        self.addCleanup(self.editor.deleteLater)

    def test_settle_is_motion_before_scan(self):
        wait = self.editor.inputs["wait"]
        self.assertEqual(wait.value(), 6)
        self.assertEqual(wait.parentWidget().layout().labelForField(wait).toolTip(), wait.toolTip())
        self.assertIn("跳过稳定段", wait.toolTip())
        for widget in (wait, self.editor.exports[1], self.editor.command_btn, self.editor.command_hz):
            with self.subTest(tip=widget.toolTip()):
                for term in ("默认 6 ms", "匀速稳定", "Y 轴持续移动", "不属于扫描段", "不参与本场有效曝光"):
                    self.assertIn(term, widget.toolTip())

    def test_csv_phase_and_type(self):
        nodes = self.editor.exports[1].toolTip()
        commands = self.editor.command_btn.toolTip()
        self.assertIn("共用端点", nodes)
        self.assertIn("归下一阶段", commands)
        for tip in (nodes, commands):
            with self.subTest(tip=tip):
                for term in ("|vY|", "0 匀速扫描", "1 减速缓冲", "2 加速转场",
                             "3 匀速稳定（phase=settle）", "phase=transfer", "仅 phase=scan",
                             "匀速外拓", "不表示曝光开关"):
                    self.assertIn(term, tip)
                self.assertNotIn("0 匀速（扫描或稳定）", tip)
