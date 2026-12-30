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
import wafer_ui as ui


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

    def test_map_local_export(self):
        d = self.dialog
        self.assertAlmostEqual(d.step.value(), .1)
        d.run_btn.click()
        self.wait()
        self.assertIsNotNone(d.data, d.status.text())
        self.assertEqual(len(d.data.fields), 96)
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
        QTest.mouseClick(d.detail, Qt.LeftButton, pos=d.detail.bounds().topRight().toPoint()+ui.QPointF(-5, 5).toPoint())
        self.assertEqual(d.detail.index, (i, 2, 12))
        d.exact.click()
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
            with path.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), d.data.inside.size)
            self.assertTrue(any(row["原因"] == "片外" and not row["cd_nm"] for row in rows))
            row = rows[(i+1)*39-1]
            self.assertEqual(row["场序"], str(i+1))
            self.assertEqual(float(row["cd_nm"]), d.data.grid["cd"][i, 2, 12])
            self.assertEqual(row["blur_nm"], "")
            self.assertEqual(float(row["motion_nm"]), 0.)
            self.assertEqual(float(row["effective_focus_nm"]), d.data.grid["effective_focus"][i, 2, 12])

    def test_legacy_diagnostics(self):
        shape = (1, 2, 13)
        plan = dict(fields=[None], valid=np.ones(shape, bool))
        result = dict(cd=np.ones(shape), valid=plan["valid"], stats={}, note="")
        data = ui.Results(plan, result)
        for key in ("motion", "effective_focus"):
            self.assertTrue(np.isnan(data.values(key)).all())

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
                if closing:
                    d.close()
                else:
                    d.cancel_btn.click()
                self.wait()
                self.assertEqual(d.isVisible(), not closing)
                self.assertIsNone(d.result_config)
                self.assertFalse(d.csv.isEnabled())

    def test_failed_run(self):
        d = self.dialog
        with patch.object(ui, "calculate", side_effect=ValueError("模拟失败")):
            d.run_btn.click()
            self.wait()
        self.assertIn("模拟失败", d.status.text())
        self.assertTrue(d.run_btn.isEnabled())


if __name__ == "__main__":
    unittest.main()

