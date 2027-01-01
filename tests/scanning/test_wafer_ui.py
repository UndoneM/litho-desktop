"""扫描曝光 结果窗口的真实成像、地图交互、CSV 和异步生命周期。"""
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from threading import Event
from time import sleep, monotonic

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QApplication
import numpy as np
import litho.ui.scanning.wafer_ui as ui


class WaferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        if not QFontDatabase.families():
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")

    def setUp(self):
        self.c = dict(n=128, dose=70, source_count=5, other={"a": [1]},
                      scan12c=dict(mesh=3, samples=1, surface="flat"))
        self.dialog = ui.Editor(None, self.c)
        self.dialog.show()
        self.app.processEvents()

    def tearDown(self):
        self.dialog.reject()
        self.wait()
        self.dialog.deleteLater()

    def wait(self):
        limit = monotonic()+20
        while self.dialog.job and monotonic() < limit:
            self.app.processEvents()
            sleep(.005)
        self.assertIsNone(self.dialog.job)

    def test_edit(self):
        self.dialog.hide()
        before = json.dumps(self.c)
        QTimer.singleShot(0, lambda: self.app.activeModalWidget().reject())
        self.assertIsNone(ui.edit(None, self.c))

        def save():
            d = self.app.activeModalWidget()
            d.step.setValue(.25)
            d.save.click()
        QTimer.singleShot(0, save)
        out = ui.edit(None, self.c)
        self.assertEqual(out["scan12c"]["focus_step"], .25)
        self.assertEqual(out["scan12c"]["mesh"], 3)
        json.dumps(out, allow_nan=False)
        out["other"]["a"].append(7)
        self.assertEqual(before, json.dumps(self.c))

    def test_plan_navigation(self):
        d = self.dialog
        name = ui.scan.SCHEMES[ui.scan.options(self.c)["scheme"]]
        self.assertIn(name, d.scheme.text())
        for part in ("13×19", "247", "17×65", "MA/MSD"):
            self.assertIn(part, d.grids.text())
        other = next(k for k in ui.scan.SCHEMES if k != ui.scan.options(self.c)["scheme"])
        config = d.config()
        config["scan12c"]["scheme"] = other
        with patch("litho.ui.scanning.scan_ui.edit", return_value=config) as edit:
            d.plan_btn.click()
            edit.assert_called_once()
        self.assertIn(ui.scan.SCHEMES[other], d.scheme.text())
        self.assertNotIn("scheme", self.c["scan12c"])
        tabs = ui.Q.QTabWidget()
        tabs.addTab(ui.Q.QWidget(), "规划")
        tabs.addTab(d.embed(None), "曝光")
        tabs.setCurrentIndex(1)
        d.request_plan.connect(lambda: tabs.setCurrentIndex(0))
        d.plan_btn.click()
        self.assertEqual(tabs.currentIndex(), 0)
        d.setParent(None)
        tabs.deleteLater()

    def test_metric_terms_and_compact_readout(self):
        d = self.dialog
        before = d.config()
        self.assertIn("Moving Standard Deviation", d.grids.toolTip())
        self.assertIn("曝光轨迹补偿（ETC）", d.matrix_info.toolTip())
        box = d.metric_box
        d.resize(d.minimumSizeHint().width(), d.height())
        self.app.processEvents()
        self.assertGreaterEqual(box.width(), box.sizeHint().width())
        for key, term in (("cd", "Critical Dimension"), ("ler", "Line Edge Roughness"),
                          ("lwr", "Line Width Roughness"), ("epe", "Edge Placement Error"),
                          ("effective_focus", "Z4"), ("effective_motion", "Z2/Z3")):
            box.setCurrentIndex(box.findData(key))
            self.assertEqual(box.currentData(), key)
            self.assertIn(term, box.toolTip())
            self.assertEqual(box.currentData(Qt.ToolTipRole), box.toolTip())
            for col in (1, 2):
                self.assertEqual(d.labels[key, col].toolTip(), box.toolTip())
            if key in ("cd", "ler", "lwr", "epe"):
                self.assertIn(f"（{key.upper()}）", box.currentText())
                title = next(w for w in d.findChildren(ui.Q.QLabel) if w.text() == key.upper())
                self.assertEqual(title.toolTip(), box.toolTip())
        self.assertEqual(d.config(), before)

    def test_dynamic_step_hint(self):
        d = self.dialog
        d.step.setValue(.35)
        for code in ("2", "3", "4", "1"):
            d.base["scan12c"]["scheme"] = code
            d.settings_changed()
            self.assertEqual(d.step_hint.isVisible(), code in ("3", "4"))
            self.assertEqual(d.step_hint.text(), "动态波前下建议离焦步长 0，避免量化误差")
            self.assertEqual(d.config()["scan12c"]["focus_step"], .35)

    def test_calculate_legacy_and_cache(self):
        config = self.dialog.config()
        config["scan12c"].update(extent="single", samples=3)
        planned = ui.scan.run(config, grid="plan")
        self.assertEqual(planned["valid"].shape, (1, 65, 17))
        data = ui.calculate(config, lambda *args: None, lambda: False)
        self.assertEqual(data.inside.shape, (1, 19, 13))
        self.assertEqual(data.plan["grid"], "exposure")
        d = self.dialog
        d.base = config
        d.planned = planned
        d.run_btn.click()
        self.wait()
        self.assertIsNotNone(d.data, d.status.text())
        self.assertIs(d.data.plan["planning"], planned)
        np.testing.assert_allclose(d.data.grid["cd"], data.grid["cd"])
        for key in ("effective_blur", "effective_motion"):
            self.assertTrue(np.isfinite(d.data.values(key)).all())
        d.exact.click()
        self.wait()
        for key in ("effective_blur", "effective_motion"):
            self.assertEqual(d.labels[key, 2].text(), d.labels[key, 1].text())

        d.base["scan12c"]["scheme"] = "0"
        d.settings_changed()
        d.run_btn.click()
        self.wait()
        self.assertIsNot(d.data.plan["planning"], planned)
        self.assertEqual(d.data.scheme, ui.scan.SCHEMES["0"])

    def test_map_local_export(self):
        d = self.dialog
        self.assertAlmostEqual(d.step.value(), .1)
        d.run_btn.click()
        self.wait()
        self.assertIsNotNone(d.data, d.status.text())
        self.assertEqual(d.data.inside.shape, (96, 19, 13))
        self.assertEqual(d.field.currentIndex(), 0)
        self.assertEqual(d.detail.index[0], 0)
        scheme = ui.scan.SCHEMES[ui.scan.options(self.c)["scheme"]]
        self.assertIn(scheme, d.info.text())
        d.base["scan12c"]["scheme"] = next(k for k in ui.scan.SCHEMES
                                           if k != ui.scan.options(self.c)["scheme"])
        d.settings_changed()
        self.assertIn(scheme, d.info.text())
        self.assertTrue(d.csv.isEnabled())
        for k in ("cd", "ler", "lwr", "motion", "effective_focus", "blur"):
            d.metric_box.setCurrentIndex(d.metric_box.findData(k))
            for mode in (0, 1):
                d.view.setCurrentIndex(mode)
                self.assertFalse(d.grab().isNull())
            if k == "blur":
                self.assertTrue(np.isnan(d.wafer.low))
            else:
                self.assertTrue(np.isfinite(d.wafer.low))
        i = 42
        QTest.mouseClick(d.wafer, Qt.LeftButton, pos=d.wafer.field_rect(i).center().toPoint())
        self.assertEqual(d.field.currentIndex(), i)
        QTest.mouseClick(d.detail, Qt.LeftButton, pos=d.detail.bounds().topRight().toPoint()+ui.QPointF(-2, 2).toPoint())
        self.assertEqual(d.detail.index, (i, 18, 12))
        d.exact.click()
        self.assertIn(scheme, d.scheme.text())
        self.wait()
        self.assertFalse(d.previews[0].pixmap().isNull(), d.status.text())
        self.assertEqual(d.labels["error", 2].text(), "0")
        for key in ("motion", "effective_focus"):
            self.assertEqual(d.labels[key, 2].text(), d.labels[key, 1].text())
        d.field.setCurrentIndex(43)
        self.assertEqual(d.labels["error", 2].text(), "—")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"晶圆.csv"
            with patch.object(ui.Q.QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                d.csv.click()
                self.assertFalse(d.csv.isEnabled())
                self.wait()
            with path.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), d.data.inside.size)
            self.assertEqual(list(rows[0])[9:20], [
                "cd_nm", "ler_nm", "lwr_nm", "epe_nm", "focus_nm", "effective_focus_nm", "blur_nm",
                "motion_nm", "error_nm", "effective_blur_nm", "effective_motion_nm"])
            self.assertTrue(any(row["原因"] == "片外" and not row["cd_nm"] for row in rows))
            row = rows[(i+1)*247-1]
            self.assertEqual(row["方案编号"], ui.scan.options(self.c)["scheme"])
            self.assertEqual(row["补偿方案"], scheme)
            self.assertEqual(row["曝光网格"], "13×19")
            self.assertEqual(row["每场点数"], "247")
            with self.assertRaises(InterruptedError):
                d.data.export(path, cancel=lambda: True)
            self.assertEqual(list(Path(tmp).iterdir()), [path])
            self.assertGreater(path.stat().st_size, 0)
            self.assertEqual(row["场序"], str(i+1))
            self.assertEqual(float(row["cd_nm"]), d.data.grid["cd"][i, 18, 12])
            self.assertEqual(row["blur_nm"], "")
            self.assertEqual(float(row["motion_nm"]), 0.)
            self.assertEqual(float(row["effective_focus_nm"]), d.data.grid["effective_focus"][i, 18, 12])

    def test_legacy_diagnostics(self):
        shape = (1, 2, 13)
        plan = dict(fields=[None], valid=np.ones(shape, bool))
        result = dict(cd=np.ones(shape), valid=plan["valid"], stats={}, note="")
        data = ui.Results(plan, result)
        for key in ("motion", "effective_focus", "effective_blur", "effective_motion"):
            self.assertTrue(np.isnan(data.values(key)).all())

    def test_wavefront_metrics_and_first_inside_field(self):
        from types import SimpleNamespace
        d = self.dialog
        shape = (3, 1, 1)
        inside = np.array([False, True, True]).reshape(shape)
        fields = [SimpleNamespace(x=x, y=0, sign=1) for x in (160, 50, 0)]
        plan = dict(fields=fields, valid=inside, x=np.array([160, 50, 0]).reshape(shape), y=np.zeros(shape))
        stats = dict(points=2, unique=1, images=1, step=.1, max_error=0)
        result = dict(valid=inside, stats=stats, note="")
        metrics = dict(blur=1., motion=2., effective_blur=3.25, effective_motion=4.75)
        result.update({key: np.full(shape, value) for key, value in metrics.items()})
        d.show_result(ui.Results(plan, result))
        self.assertEqual(d.field.currentIndex(), 1)
        self.assertEqual(d.wafer.index, (1, 0, 0))
        pixels = np.ones((2, 2))
        d.show_local(dict(image=pixels, developed=dict(resist=pixels), reason="", valid=True))
        for key in ("effective_blur", "effective_motion"):
            self.assertEqual(d.labels[key, 2].text(), "—")
        d.show_local(dict(metrics, image=pixels, developed=dict(resist=pixels), reason="", valid=True))
        for key, value in metrics.items():
            d.metric_box.setCurrentIndex(d.metric_box.findData(key))
            self.assertEqual(d.wafer.low, value)
            self.assertEqual(d.detail.high, value)
            self.assertEqual(d.labels[key, 1].text(), ui.number(value))
            self.assertEqual(d.labels[key, 2].text(), ui.number(value))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"metrics.csv"
            d.data.export(path)
            with path.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            for key, value in metrics.items():
                self.assertEqual(rows[0][key+"_nm"], "")
                self.assertEqual(float(rows[1][key+"_nm"]), value)

    def test_cancel_and_close(self):
        d = self.dialog
        started = Event()

        def slow(c, progress, cancel):
            started.set()
            while not cancel():
                sleep(.005)
            raise InterruptedError

        with patch.object(ui, "calculate", slow):
            for closing in (False, True):
                started.clear()
                d.run_btn.click()
                self.assertTrue(started.wait(2))
                self.assertFalse(d.save.isEnabled())
                self.assertFalse(d.plan_btn.isEnabled())
                self.assertIn("正在运行", d.scheme.text())
                running = ui.scan.SCHEMES[ui.scan.options(d.base)["scheme"]]
                d.base["scan12c"]["scheme"] = "4"
                d.settings_changed()
                self.assertIn(running, d.scheme.text())
                if closing:
                    d.close()
                else:
                    d.cancel_btn.click()
                self.wait()
                self.assertEqual(d.isVisible(), not closing)
                self.assertIsNone(d.result_config)
                self.assertFalse(d.csv.isEnabled())

    def test_invalid_planning_settings(self):
        d = self.dialog
        d.base["scan12c"].update(speed=1500, vmax=1200)
        d.settings_changed()
        d.run_btn.click()
        self.assertIsNone(d.job)
        self.assertIn("请检查规划设置", d.scheme.text())
        self.assertTrue(d.plan_btn.isEnabled())

    def test_failed_run(self):
        d = self.dialog
        with patch.object(ui, "calculate", side_effect=ValueError("模拟失败")):
            d.run_btn.click()
            self.wait()
        self.assertIn("模拟失败", d.status.text())
        self.assertTrue(d.run_btn.isEnabled())


if __name__ == "__main__":
    unittest.main()

