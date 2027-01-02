"""双台离线指令的频率、工程往返、曝光复用和后台导出。"""
import csv
import os
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import get_ident
from time import monotonic, sleep
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QFileDialog, QSpinBox

from litho.core import config, desktop_io, project_io
from litho.scanning import scan, stage_path, stage_sampling
from litho.ui.scanning import scan_ui, wafer_ui
from tests._paths import TMP


class CommandUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        root = TMP / "v225"
        root.mkdir(parents=True, exist_ok=True)
        folder = TemporaryDirectory(dir=root)
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "双台指令.csv"
        c = dict(config.defaults(), n=128, source_count=5, scan12c={"extent": "single"})
        self.d = scan_ui.Editor(None, c)
        self.d.initial_preview = False
        self.d.show()
        self.app.processEvents()
        self.hz = self.d.inputs["command_hz"]
        self.button = next(b for b in self.d.exports if b.text() == "导出指令 CSV")

    def tearDown(self):
        self.d.stop()
        self.wait_for(lambda: not self.d.busy)
        self.d.close()
        self.d.deleteLater()

    def wait_for(self, done):
        deadline = monotonic() + 15
        while not done():
            self.app.processEvents()
            if monotonic() > deadline:
                self.fail(self.d.summary.text())
            sleep(.005)

    def export(self):
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(self.path), "")):
            self.button.click()
        self.assertTrue(self.d.busy)
        self.assertTrue(self.d.stop_btn.isEnabled())
        self.assertFalse(self.hz.isEnabled())
        self.assertFalse(any(b.isEnabled() for b in self.d.exports))

    def test_frequency_and_project_round_trip(self):
        d = self.d
        self.assertIsInstance(self.hz, QSpinBox)
        self.assertEqual((self.hz.minimum(), self.hz.maximum(), self.hz.value()), (10, 1_000_000, 10_000))
        self.assertTrue(self.hz.isVisible() and self.button.isVisible())
        self.assertFalse(self.button.isEnabled())
        self.assertIn("100 μs", d.command_info.text())
        self.assertIn("50 μm", d.command_info.text())
        d.inputs["speed"].setValue(400)
        self.hz.setValue(20_000)
        self.assertIn("50 μs", d.command_info.text())
        self.assertIn("20 μm", d.command_info.text())
        self.assertEqual(d.scan_params()["command_hz"], 20_000)
        d.inputs["wait"].setValue(5.)
        path = self.path.with_suffix(".json")
        desktop_io.save_config(path, d.config(), lambda *args: None, lambda: False)
        restored = scan_ui.Editor(None, project_io.load_config(path, {}))
        self.addCleanup(restored.deleteLater)
        self.assertEqual(restored.inputs["command_hz"].value(), 20_000)
        self.assertEqual(restored.inputs["wait"].value(), 5.)

    def test_first_field_settle_and_wait_change(self):
        d = self.d
        extent = d.inputs["extent"]
        wait = d.inputs["wait"]
        self.assertEqual(wait.value(), 6.)
        for layout, ms, count in (("single", 6, 851), ("single", 5, 841),
                                  ("single", 0, 791), ("96", 6, 146205)):
            with self.subTest(layout=layout, wait=ms):
                extent.setCurrentIndex(extent.findData(layout))
                wait.setValue(ms)
                self.assertIsNone(d.result)
                self.assertFalse(self.button.isEnabled())
                self.assertTrue(d.calculate(), d.summary.text())
                self.assertEqual(d.result["fields"][0].start, ms)
                self.assertIn(f"预计 {count:,} 行", d.command_info.text())
                self.export()
                self.wait_for(lambda: not d.busy)
                self.assertIn("已导出", d.summary.text())
                with self.path.open(encoding="utf-8-sig", newline="") as stream:
                    rows = list(islice(csv.DictReader(stream), ms*10 + 1))
                self.assertEqual([(r["phase"], r["类型"]) for r in rows],
                                 [("settle", "3")] * (ms*10) + [("scan", "0")])
                self.assertEqual(float(rows[-1]["time_ms"]), ms)
                self.assertAlmostEqual(float(rows[-1]["Y_ws_mm"]) - float(rows[0]["Y_ws_mm"]), ms*.5)

    def test_change_preserves_plan_and_exposure(self):
        d = self.d
        self.assertTrue(d.calculate(), d.summary.text())
        plan = d.result
        wafer = wafer_ui.Editor(None, d.config())
        self.addCleanup(wafer.deleteLater)
        wafer.planned = plan
        wafer.run_btn.click()
        self.wait_for(lambda: wafer.job is None)
        self.assertIsNotNone(wafer.data, wafer.status.text())
        self.assertIs(wafer.data.plan["planning"], plan)
        self.hz.setValue(50_000)
        wafer.base = d.config()
        wafer.settings_changed()
        self.assertIs(wafer.planned, plan)
        self.assertFalse(wafer.stale)
        self.assertIs(d.result, plan)
        self.assertTrue(all(b.isEnabled() for b in d.exports))
        self.assertIn(f"{stage_sampling.sample_count(plan, 50_000):,} 行", d.command_info.text())
        d.inputs["speed"].setValue(410)
        self.assertIsNone(d.result)
        self.assertFalse(self.button.isEnabled())
        self.assertIn("规划后", d.command_info.text())

    def test_large_estimate_and_compact_view(self):
        d = self.d
        self.assertTrue(d.calculate(), d.summary.text())
        with patch.object(stage_sampling, "sample_count", return_value=12_345_678):
            self.hz.setValue(1_000_000)
        self.assertIn("12,345,678 行", d.command_info.text())
        self.assertIn("磁盘空间", d.command_info.text())
        d._expand_mirrors(True)
        self.assertTrue(all(not w.isVisible() for w in (self.hz, self.button, d.command_info)))
        d._expand_mirrors(False)
        self.hz.setValue(10)
        self.assertNotIn("磁盘空间", d.command_info.text())
        self.assertTrue(self.button.isVisible())

    def test_export_uses_snapshot_and_whole_ticks(self):
        d = self.d
        self.assertTrue(d.calculate(), d.summary.text())
        plan = d.result
        self.hz.setValue(1234)
        expected = int(plan["total"] * 1234 / 1000) + 1
        self.assertIn(f"预计 {expected} 行", d.command_info.text())
        self.export()
        self.hz.setValue(8000)
        self.wait_for(lambda: not d.busy)
        self.assertIn("已导出", d.summary.text())
        self.assertIs(d.result, plan)
        self.assertTrue(self.hz.isEnabled() and self.button.isEnabled())
        with self.path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), expected)
        self.assertEqual({int(row["frequency_hz"]) for row in rows}, {1234})
        # 1234 Hz 下第 7 拍仍在 6 ms 之前，第 8 拍进入扫描（拍号从 0 起）。
        self.assertEqual([(r["phase"], r["类型"]) for r in rows],
                         [("settle", "3")] * 8 + [("scan", "0")] * (expected-8))
        self.assertEqual(float(rows[0]["time_ms"]), 0.)
        self.assertEqual(rows[0]["phase"], "settle")
        self.assertAlmostEqual(float(rows[-1]["time_ms"]), (expected - 1) * 1000 / 1234)
        self.assertLess(float(rows[-1]["time_ms"]), plan["total"])
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_trajectory_preserves_planning_nodes_and_appends_type(self):
        d = self.d
        for button in (d.exports[1], self.button):
            for term in ("|vY|", "0 匀速扫描", "3 匀速稳定", "1 减速缓冲", "2 加速转场"):
                self.assertIn(term, button.toolTip())
        plan = scan.run({"scan12c": dict(extent="custom", centers=[[0, 0], [26, 33]],
                                         route="alternate", command_hz=10)})
        scan_ui.export_csv(self.path, plan, trajectory=True)
        with self.path.open(encoding="utf-8-sig", newline="") as stream:
            header, *rows = csv.reader(stream)
        self.assertEqual(header, ("场号 阶段 时间_ms X_mm Y_mm Z_nm X斜率_μrad Y斜率_μrad "
                                  "z_ws_nm P_ws_urad R_ws_urad z_rs_nm P_rs_urad R_rs_urad "
                                  "方案编号 补偿方案 X_ws_mm Y_ws_mm Yaw_ws_urad X_rs_mm Y_rs_mm "
                                  "Yaw_rs_urad 类型").split())
        expected = []
        for i in range(len(plan["fields"])):
            parts = stage_path.segments(plan, i)
            for phase, label in (("transfer", "转场"), ("settle", "稳定"), ("scan", "扫描")):
                times = parts[phase][:, 0]
                if not len(times):
                    continue
                codes = stage_sampling.command_types(plan, i, phase, times)
                expected.extend((i + 1, label, t, code) for t, code in zip(times, codes, strict=True))
        self.assertTrue(all(len(row) == len(header) for row in rows))
        self.assertEqual({r[-1] for r in rows}, {"0", "1", "2", "3"})
        self.assertEqual([(r[1], r[-1]) for r in rows if float(r[2]) == 6.],
                         [("稳定", "3"), ("扫描", "0")])
        self.assertEqual([(int(r[0]), r[1], float(r[2]), int(r[-1])) for r in rows], expected)

    def test_cancel_and_failure_keep_original(self):
        d = self.d
        self.assertTrue(d.calculate(), d.summary.text())
        self.path.write_text("original", encoding="utf8")
        threads = []
        write = stage_sampling.write_commands

        def slow_write(path, result, hz, progress, cancel):
            # 等首批数据写入临时文件后再让界面取消，避免小文件先写完。
            def checkpoint(value, message):
                if not value:
                    return
                threads.append(get_ident())
                progress(value, message)
                deadline = monotonic() + 5
                while not cancel() and monotonic() < deadline:
                    sleep(.005)

            return write(path, result, hz, progress=checkpoint, cancel=cancel)

        with patch.object(stage_sampling, "write_commands", side_effect=slow_write):
            self.export()
            self.wait_for(lambda: d.progress.value() > 0)
            self.assertNotEqual(threads[0], get_ident())
            d.stop_btn.click()
            self.wait_for(lambda: not d.busy)
        self.assertIn("已取消", d.summary.text())
        self.assertEqual(self.path.read_text(encoding="utf8"), "original")
        with patch.object(stage_sampling, "write_commands", side_effect=OSError("空间不足")):
            self.export()
            self.wait_for(lambda: not d.busy)
        self.assertIn("空间不足", d.summary.text())
        self.assertEqual(self.path.read_text(encoding="utf8"), "original")
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.assertTrue(self.hz.isEnabled() and self.button.isEnabled())


if __name__ == "__main__":
    unittest.main()
