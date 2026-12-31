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
from PySide6.QtWidgets import QApplication, QFileDialog, QWidget

import scan
import scan_ui
import wafer_inputs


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
        for target in ("scan.run", "wafer_inputs.load_surface"):
            started = Event()
            threads = []

            def work(*args, progress, cancel, **kwargs):
                threads.append(get_ident())
                progress(.2, "处理中")
                started.set()
                deadline = monotonic()+5
                while not cancel() and monotonic() < deadline:
                    sleep(.005)
                if target == "scan.run":
                    raise InterruptedError
                return {"surface": "xyz", "xyz": "1,2,3"}

            with patch(target, side_effect=work):
                if target == "scan.run":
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
