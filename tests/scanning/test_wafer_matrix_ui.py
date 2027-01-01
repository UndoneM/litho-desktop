"""晶圆曝光页的物镜来源、地图有效性及异步操作。"""
import csv
from copy import deepcopy
import os
from pathlib import Path
from time import monotonic, sleep
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtWidgets import QApplication, QFileDialog

from tests._paths import temporary_directory
import litho.scanning.objective_matrix as objective_matrix
import litho.ui.scanning.wafer_ui as wafer_ui


def matrix(columns=30):
    values = np.zeros((64, columns))
    values[3, 0] = .02
    return objective_matrix.make(values)


class WaferMatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.d = wafer_ui.Editor(None, dict(
            n=128, source="point", dose=70, focus=0.,
            scan12c=dict(extent="single", scheme="2", samples=1, surface="flat")))
        self.d.show()
        self.app.processEvents()

    def tearDown(self):
        self.d.reject()
        self.wait()
        self.d.deleteLater()

    def wait(self):
        end = monotonic()+15
        while self.d.job and monotonic() < end:
            self.app.processEvents()
            sleep(.005)
        self.assertIsNone(self.d.job)

    def expose(self):
        previous = self.d.data
        self.d.run_btn.click()
        self.wait()
        self.assertIsNot(previous, self.d.data, self.d.status.text())
        self.check_ready(True)

    def check_ready(self, ready):
        self.assertEqual(self.d.csv.isEnabled(), ready)
        self.assertEqual(self.d.exact.isEnabled(), ready)
        self.assertEqual(self.d.stale_hint.isVisible(), not ready)

    def test_source_and_plan_navigation(self):
        d = self.d
        self.assertIn("内置", d.matrix_info.text())
        c = d.config()
        spec = objective_matrix.make(np.zeros((5, 13, 64, 46)), "physical")
        c["scan12c"]["objective_matrix"] = spec
        with patch("litho.ui.scanning.scan_ui.edit", return_value=c):
            d.plan_btn.click()
        for code in "01234":
            d.base["scan12c"]["scheme"] = code
            d.settings_changed()
            self.assertEqual(d.matrix_info.isVisible(), code in "234")
            if code in "234":
                self.assertIn(objective_matrix.describe(spec), d.matrix_info.text())
                self.assertIn("狭缝与 ETC", d.matrix_info.text())
            else:
                self.assertFalse(d.matrix_info.text())

    def test_in_place_edit_and_rerun(self):
        d = self.d
        p = d.base["scan12c"]
        p["objective_matrix"] = matrix()
        self.expose()
        p["objective_matrix"]["values"][3][0] = .03
        d.settings_changed()
        d.jump(0)
        self.check_ready(False)
        self.assertTrue(d.detail.isEnabled())
        self.assertEqual(d.map_config["scan12c"]["objective_matrix"]["values"][3][0], .02)
        with patch.object(QFileDialog, "getSaveFileName") as save, patch.object(wafer_ui, "Exposure") as job:
            d.export()
            d.start(True)
            d.start(False, "blocked.csv")
            save.assert_not_called()
            job.assert_not_called()
        self.expose()
        d.exact.click()
        self.wait()
        self.assertEqual(d.labels["error", 2].text(), "0", d.status.text())
        with temporary_directory() as tmp:
            path = Path(tmp)/"map.csv"
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                d.csv.click()
                self.wait()
            with path.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 247)
            self.assertEqual(rows[0]["方案编号"], "2")
        p["objective_matrix"] = None
        d.settings_changed()
        self.check_ready(False)

    def test_ordinary_changes_and_restore(self):
        d = self.d
        self.expose()
        saved = d.config()
        for changes in (dict(dose=55), dict(focus=1), dict(source="disk"),
                        dict(threshold=10), dict(coeff=[0., 1.]+[0.]*62)):
            d.base = dict(saved, **changes)
            d.settings_changed()
            self.check_ready(False)
        for changes in (dict(scheme="1"), dict(samples=2), dict(objective_matrix=matrix()),
                        dict(speed=1500, vmax=1200)):
            d.base = dict(saved, scan12c=dict(saved["scan12c"], **changes))
            d.settings_changed()
            self.check_ready(False)
        d.base = deepcopy(saved)
        d.settings_changed()
        self.check_ready(True)
        d.step.setValue(.25)
        self.check_ready(False)
        d.step.setValue(.1)
        self.check_ready(True)
        d.base.update(focus_span=95, smo_steps=12, source_count=50, scan_on=False, seed=123)
        d.base["scan12c"].update(mesh=7, objective_matrix=None, dm_gain=.8, bow=44)
        d.settings_changed()
        self.check_ready(True)

    def test_inactive_matrix_and_dm(self):
        d = self.d
        p = d.base["scan12c"]
        p["scheme"] = "1"
        self.expose()
        p.update(objective_matrix=matrix(46), dm_gain=.5)
        d.settings_changed()
        self.check_ready(True)
        p["scheme"] = "4"
        self.expose()
        p["dm_gain"] = .1
        p["objective_matrix"]["values"][0][30] = .5
        d.settings_changed()
        self.check_ready(True)
        p["objective_matrix"]["values"][3][30] = .5
        d.settings_changed()
        self.check_ready(False)
        p["objective_matrix"] = matrix(30)
        self.expose()
        p["dm_gain"] = .2
        d.settings_changed()
        self.check_ready(False)

    def test_snapshot_during_job_and_failed_refresh(self):
        d = self.d
        d.run_btn.click()
        d.base["scan12c"]["objective_matrix"] = matrix()
        d.settings_changed()
        self.assertIn("内置", d.matrix_info.text())
        self.wait()
        self.assertIn("自定义", d.matrix_info.text())
        self.check_ready(False)
        with patch.object(wafer_ui, "calculate", side_effect=ValueError("失败")):
            d.run_btn.click()
            self.wait()
        self.check_ready(False)
        d.base["scan12c"]["objective_matrix"] = None
        d.settings_changed()
        self.check_ready(True)
        d.base["dose"] += 1
        d.start(True)
        self.assertIsNone(d.job)
        self.check_ready(False)

    def test_plan_return_and_export_dialog_recheck(self):
        d = self.d
        self.expose()
        old = d.config()
        new = deepcopy(old)
        new["scan12c"]["objective_matrix"] = matrix()
        with patch("litho.ui.scanning.scan_ui.edit", side_effect=[new, old]):
            d.plan_btn.click()
            self.check_ready(False)
            d.plan_btn.click()
            self.check_ready(True)

        def change_while_choosing(*args):
            d.base["dose"] += 1
            return "blocked.csv", ""

        with patch.object(QFileDialog, "getSaveFileName", side_effect=change_while_choosing), \
                patch.object(wafer_ui, "Exposure") as job:
            d.csv.click()
            job.assert_not_called()
        self.check_ready(False)


if __name__ == "__main__":
    unittest.main()
