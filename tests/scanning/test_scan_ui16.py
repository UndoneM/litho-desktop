"""扫描方案入口、面形导入和后台任务的离屏交互测试。"""
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from time import monotonic, sleep
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QWidget

import numpy as np
from litho.scanning import stage_csv, stage_path
import litho.scanning.scan as scan
import litho.ui.scanning.scan_ui as scan_ui
import litho.scanning.wafer_inputs as wafer_inputs


class ScanUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "points.csv"
        self.logs = []
        self.host = QWidget()
        self.addCleanup(self.host.deleteLater)
        self.d = scan_ui.Editor(self.host, {"focus": 23., "scan12c": {"extent": "single"}}).embed(self.logs.append)
        self.d.initial_preview = False
        self.host.resize(1200, 820)
        self.host.show()
        self.d.show()
        self.app.processEvents()

    def tearDown(self):
        self.d.stop()
        self.wait_for(lambda: not self.d.busy)
        self.host.close()

    def wait_for(self, condition):
        deadline = monotonic()+15
        while not condition():
            self.app.processEvents()
            if monotonic() > deadline:
                self.fail(self.d.summary.text())
            sleep(.005)

    def test_top_scheme_and_mirror_controls(self):
        d = self.d
        self.assertEqual(d.scheme.currentData(), "1")
        self.assertEqual([d.scheme.itemText(i) for i in range(5)], [scan.SCHEMES[str(i)] for i in range(5)])
        self.assertNotIn("mesh", d.inputs)
        self.assertEqual(d.inputs["mode"].count(), 2)
        for i in range(d.settings.count()):
            d.settings.setCurrentIndex(i)
            self.assertTrue(d.scheme.isVisible())
        d.settings.setCurrentIndex(1)
        self.assertFalse(d.mirrors.isVisible())
        d.expand.click()
        self.assertTrue(d.mirrors.isVisible())
        for i in range(5):
            d.scheme.setCurrentIndex(i)
            self.assertEqual(d.config()["scan12c"]["scheme"], str(i))
            self.assertEqual(d.inputs["mode"].isEnabled(), i > 0)
            self.assertEqual(d.inputs["mirror_gain"].isEnabled(), i >= 2)
            self.assertEqual(d.inputs["mirror_stroke"].isEnabled(), i >= 3)
            self.assertEqual(d.inputs["dm_gain"].isEnabled(), i == 4)
        for key, value in dict(mirror_gain=10., mirror_stroke=10., mirror_rate=2., dm_rate=30.,
                               dm_gain=.15, mirror_reg=8.).items():
            w = d.inputs[key]
            self.assertEqual(w.value(), value)
            self.assertEqual((w.minimum(), w.maximum()), scan.RANGES[key])
            w.setValue(w.minimum())
            self.assertEqual(d.config()["scan12c"][key], w.minimum())
        d.inputs["mode"].setCurrentIndex(1)
        self.assertFalse(d.inputs["x_limit"].isEnabled())
        self.assertEqual(d.config()["scan12c"]["mode"], "z")

    def test_compact_terms_and_view_tips(self):
        d = self.d
        before = d.scan_params()
        self.assertIn("曝光轨迹补偿（ETC）", d.settings.tabToolTip(1))
        self.assertIn("双台", d.scheme.toolTip())
        d.expand.setChecked(True)
        for i in range(d.settings.count()):
            d.settings.setCurrentIndex(i)
            self.app.processEvents()
            self.assertEqual(d.settings.currentWidget().horizontalScrollBar().maximum(), 0)
        speed = d.inputs["speed"]
        self.assertEqual(speed.parentWidget().layout().labelForField(speed).text(), "扫描速度 mm/s")
        for key, term in (("jerk", "Jerk"), ("sag", "Sag"), ("dm_gain", "Deformable Mirror")):
            w = d.inputs[key]
            label = w.parentWidget().layout().labelForField(w)
            self.assertIn(term, label.toolTip())
            self.assertEqual(label.toolTip(), w.toolTip())
        for box, key, term in ((d.metric_box, "ma", "Moving Average"),
                               (d.metric_box, "focus_msd", "Z4"),
                               (d.nce_box, "msd_field", "Moving Standard Deviation"),
                               (d.track_box, "ws_field", "Wafer Stage"),
                               (d.track_box, "rs", "Reticle Stage")):
            box.setCurrentIndex(box.findData(key))
            self.assertEqual(box.currentData(), key)
            self.assertIn(term, box.toolTip())
            self.assertEqual(box.toolTip(), box.currentData(Qt.ToolTipRole))
        self.assertIn("Peak-to-Valley", d.track_box.toolTip())
        self.assertIn("Z 向不可补偿误差（NCEz）", d.nce_box.toolTip())
        self.assertIn("晶圆高度 − 基准高度 − 合成台面高度", d.nce_box.toolTip())
        d.tabs.setCurrentIndex(1)
        d.metric_box.setCurrentIndex(d.metric_box.findData("height"))
        self.assertNotIn("MSD", d.metric_box.toolTip())
        d.tabs.setCurrentIndex(0)
        self.assertIn("Moving Standard Deviation", d.metric_box.toolTip())
        self.assertEqual(before, d.scan_params())

    def test_legacy_off(self):
        c = {"scan12c": dict(mode="off", mesh=91)}
        d = scan_ui.Editor(self.host, c)
        self.assertEqual(d.scheme.currentData(), "0")
        d.scheme.setCurrentIndex(1)
        p = d.config()["scan12c"]
        self.assertEqual(p["mode"], "plane")
        self.assertNotIn("mesh", p)
        self.assertEqual(c["scan12c"], dict(mode="off", mesh=91))

    def click_import(self):
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(self.file), "")):
            self.d.load_btn.click()
        self.assertTrue(self.d.busy)

    def test_import_compact_then_replace(self):
        d = self.d
        self.assertEqual((d.xy_unit.currentText(), d.z_unit.currentText()), ("m", "m"))
        self.file.write_text("".join(f"{i*1e-5},0,2e-9\n" for i in range(2500)), encoding="utf8")
        self.click_import()
        self.wait_for(lambda: not d.busy)
        p = d.config()["scan12c"]
        self.assertIsInstance(p["xyz"], dict, d.summary.text())
        self.assertEqual(wafer_inputs.xyz_count(p["xyz"]), 2500)
        self.assertEqual(d.inputs["xyz"].toPlainText(), "")
        self.assertIn("2,500", d.xyz_info.text())
        other = scan_ui.Editor(self.host, d.config())
        self.assertEqual(other.config()["scan12c"]["xyz"], p["xyz"])
        self.assertEqual(other.inputs["xyz"].toPlainText(), "")
        self.file.write_text("0.001,0,2e-9\n0,0,1e-9\n", encoding="utf8")
        d.load_file(self.file)
        p = d.config()["scan12c"]
        self.assertEqual(p["xyz_method"], "direct")
        self.assertEqual([float(v) for v in p["xyz"].splitlines()[0].split(",")], [1., 0., 2.])
        self.assertFalse(d.inputs["degree"].isEnabled())
        d.inputs["xyz_method"].setCurrentIndex(1)
        self.assertTrue(d.inputs["degree"].isEnabled())
        self.assertEqual(d.config()["scan12c"]["xyz_method"], "fit")

    def test_cancel_buttons_and_late_result(self):
        d = self.d
        before = d.config()
        for target in ("litho.scanning.scan.run", "litho.scanning.wafer_inputs.load_surface"):
            started = Event()
            threads = []

            def work(*args, progress, cancel, **kwargs):
                threads.append(get_ident())
                progress(.2, "处理中")
                started.set()
                deadline = monotonic()+5
                while not cancel() and monotonic() < deadline:
                    sleep(.005)
                if target == "litho.scanning.scan.run":
                    raise InterruptedError
                return {"surface": "xyz", "xyz": "1,2,3"}

            with patch(target, side_effect=work):
                if target == "litho.scanning.scan.run":
                    d.run_btn.click()
                else:
                    self.click_import()
                self.wait_for(started.is_set)
                self.assertNotEqual(threads[0], get_ident())
                self.assertFalse(d.settings.isEnabled())
                self.assertTrue(d.scheme.isVisible())
                d.stop_btn.click()
                self.wait_for(lambda: not d.busy)
                self.assertIn("取消", d.summary.text())
                self.assertEqual(before, d.config())
                self.assertTrue(d.run_btn.isEnabled())
                self.assertIsNone(d.result)

    def test_async_planning_and_csv(self):
        d = self.d
        d.scheme.setCurrentIndex(4)
        d.run_btn.click()
        self.assertTrue(d.busy)
        self.wait_for(lambda: not d.busy and not d.redraw.isActive())
        r = d.result
        self.assertIsNotNone(r, d.summary.text())
        self.assertEqual((r["scheme"], r["grid"], r["valid"].shape), ("4", "plan", (1, 65, 17)))
        self.assertEqual(d.point, (32, 8))
        self.assertTrue(all(scan.SCHEMES["4"] in line for line in self.logs))
        for key in ("focus_ma", "focus_msd"):
            d.metric_box.setCurrentIndex(d.metric_box.findData(key))
            d.draw()
            self.assertIn("等效离焦", d.detail.text())
        d.tabs.setCurrentIndex(5)
        d.draw()
        self.assertEqual(len(d.canvas.figure.axes), 2)
        for trajectory in (True, False):
            scan_ui.export_csv(self.file, r, trajectory)
            with self.file.open(encoding="utf-8-sig") as f:
                row = next(csv.DictReader(f))
            self.assertEqual(row["补偿方案"], scan.SCHEMES["4"])
            self.assertEqual(row["方案编号"], "4")
            if not trajectory:
                for key, label in (("ma", "NCEz_MA_nm"), ("msd", "NCEz_MSD_nm"),
                                   ("focus_ma", "等效离焦_MA_nm"), ("focus_msd", "等效离焦_MSD_nm")):
                    self.assertAlmostEqual(float(row[label]), r[key][0, 0, 0])
        d.scheme.setCurrentIndex(0)
        self.assertIsNone(d.result)
        self.assertTrue(all(not b.isEnabled() for b in d.exports))

    def test_segment_length_and_empty_phases(self):
        d = self.d
        self.assertIn("计算光刻研究工具", d.windowTitle())
        length = d.inputs["segment_mm"]
        self.assertEqual((length.minimum(), length.maximum(), length.value()), (.5, 40., 4.))
        self.assertIn("等分 10 段", d.segment_info.text())
        length.setValue(2.)
        d.inputs["pre"].setValue(3.)
        d.inputs["wait"].setValue(0.)
        self.assertIn("等分 21 段", d.segment_info.text())
        self.assertEqual(d.config()["scan12c"]["segment_mm"], 2.)
        d.tabs.setCurrentIndex(2)
        self.assertTrue(d.calculate(), d.summary.text())
        self.assertEqual(len(d.result["curves"][0]), 21)
        self.assertIn("等分 21 段", d.summary.text())
        self.assertIn("等分 21 段", d.detail.text())
        for plot in d.canvas.figure.axes[1:]:
            lines = {line.get_label(): line for line in plot.lines}
            for name in ("转场", "稳定"):
                self.assertEqual(len(lines[name].get_xdata()), 0)
            self.assertEqual(len(plot.collections[0].get_segments()), 20)
        scan_ui.export_csv(self.file, d.result, True)
        with self.file.open(encoding="utf-8-sig") as stream:
            self.assertEqual({row["阶段"] for row in csv.DictReader(stream)}, {"扫描"})
        length.setValue(40.)
        self.assertIsNone(d.result)
        self.assertFalse(any(b.isEnabled() for b in d.exports))

    def test_trajectory_phases_and_stage_csv(self):
        config = dict(mag=5., scan12c=dict(extent="custom", centers=[[26, 33], [-26, 142]],
                                           route="alternate", surface="poly", segment_mm=3.))
        d = scan_ui.Editor(self.host, config)
        d.tabs.setCurrentIndex(2)
        self.assertTrue(d.calculate(), d.summary.text())
        r = d.result
        self.assertLess(r["fields"][1].sign, 0)
        self.assertIn("等分 11～14 段", d.summary.text())
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(self.file), "")):
            d.exports[1].click()
        self.wait_for(lambda: not d.busy)
        with self.file.open(encoding="utf-8-sig") as stream:
            header, *rows = csv.reader(stream)
        self.assertEqual(header[:16], "场号 阶段 时间_ms X_mm Y_mm Z_nm X斜率_μrad Y斜率_μrad z_ws_nm P_ws_urad "
                         "R_ws_urad z_rs_nm P_rs_urad R_rs_urad 方案编号 补偿方案".split())
        columns = [header.index(key) for key in (
            "时间_ms X_ws_mm Y_ws_mm z_ws_nm P_ws_urad R_ws_urad Yaw_ws_urad "
            "X_rs_mm Y_rs_mm z_rs_nm P_rs_urad R_rs_urad Yaw_rs_urad").split()]
        offset = 0
        for i, f in enumerate(r["fields"]):
            d.field.setValue(i+1)
            parts = stage_path.segments(r, i)
            for phase, label in (("transfer", "转场"), ("settle", "稳定"), ("scan", "扫描")):
                data = parts[phase]
                if not len(data):
                    continue
                block = rows[offset:offset+len(data)]
                offset += len(data)
                self.assertTrue(all(row[:2] == [str(i+1), label] for row in block))
                np.testing.assert_array_equal(np.array(block)[:, columns].astype(float), data)
                plane = np.column_stack((data[:, 9]/25 - data[:, 3], data[:, 5] - data[:, 11]/5,
                                         data[:, 10]/5 - data[:, 4]))
                np.testing.assert_allclose(np.array(block)[:, 3:8].astype(float),
                                           np.column_stack((data[:, 1:3], plane)), atol=1e-12)
                for index, expected in enumerate((plane, data[:, 3:6]*(-1, 1, 1), data[:, 9:12]*(-1, 1, 1))):
                    d.stage_box.setCurrentIndex(index)
                    d.draw()
                    self.assertIn(f"等分 {len(r['curves'][i])} 段", d.detail.text())
                    for plot, values in zip(d.canvas.figure.axes[1:], expected.T):
                        lines = {line.get_label(): line for line in plot.lines}
                        self.assertEqual(len({line.get_color() for line in lines.values()}), 3)
                        np.testing.assert_allclose(lines[label].get_xdata(), data[:, 0]-f.start)
                        np.testing.assert_allclose(lines[label].get_ydata(), values, atol=1e-12)
        self.assertEqual(offset, len(rows))

    def test_coefficient_button_atomic_background_export(self):
        d = self.d
        button = next(b for b in d.exports if b.text() == "导出六阶系数")
        self.assertTrue(button.isVisible())
        self.assertFalse(button.isEnabled())
        self.assertTrue(d.calculate(), d.summary.text())
        self.file.write_text("original", encoding="utf8")

        def start():
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(self.file), "")):
                button.click()
            self.assertTrue(d.busy)
            self.assertFalse(any(b.isEnabled() for b in d.exports))

        started = Event()
        threads = []

        def partial(path, result, progress, cancel):
            threads.append(get_ident())
            Path(path).write_text("partial", encoding="utf8")
            progress(.5, "正在导出系数")
            started.set()
            deadline = monotonic()+5
            while not cancel() and monotonic() < deadline:
                sleep(.005)

        with patch.object(stage_csv, "write_coefficients", side_effect=partial):
            start()
            self.wait_for(started.is_set)
            self.assertNotEqual(threads[0], get_ident())
            d.stop_btn.click()
            self.wait_for(lambda: not d.busy)
        self.assertIn("已取消", d.summary.text())
        self.assertEqual(self.file.read_text(encoding="utf8"), "original")
        with patch.object(stage_csv, "write_coefficients", side_effect=OSError("写入错误")):
            start()
            self.wait_for(lambda: not d.busy)
        self.assertIn("写入错误", d.summary.text())
        self.assertEqual(self.file.read_text(encoding="utf8"), "original")
        start()
        self.wait_for(lambda: not d.busy)
        self.assertIn("已导出", d.summary.text())
        with self.file.open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 12*len(d.result["curves"][0]))
        self.assertEqual({row["stage"] for row in rows}, {"WS", "RS"})
        self.assertEqual(list(self.file.parent.iterdir()), [self.file])
        self.assertTrue(button.isEnabled())

    def test_direct_surface_and_failed_import(self):
        d = self.d
        self.file.write_text(wafer_inputs.template_csv("xyz"), encoding="utf8")
        d.load_file(self.file)
        d.tabs.setCurrentIndex(3)
        self.assertTrue(d.calculate(), d.summary.text())
        self.assertIsNone(d.result["model"].coeff)
        self.assertIn("直接", d.detail.text())
        self.assertNotIn("RMS", d.detail.text())
        before = d.config()
        self.file.write_text("bad", encoding="utf8")
        self.click_import()
        self.wait_for(lambda: not d.busy)
        self.assertIn("失败", d.summary.text())
        self.assertEqual(d.config(), before)
        self.assertIsNotNone(d.result)


if __name__ == "__main__":
    unittest.main()
