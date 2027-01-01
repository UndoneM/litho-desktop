"""从机台数据、镜组编辑器到工程和规划的回归。"""
import unittest
from unittest.mock import patch
import os
from pathlib import Path
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtWidgets import QApplication

import main
import litho.ui.machine_ui as machine_ui
import litho.scanning.objective_matrix as om
import litho.ui.scanning.objective_matrix_ui as ui
import litho.core.project_io as project_io
import litho.scanning.scan as scan


class MatrixEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def dialog(self, *args):
        d = ui.Editor(None, *args)
        self.addCleanup(d.deleteLater)
        return d

    def test_edit_only_one_field_and_preserve_numbers(self):
        a = om.nominal()
        d = self.dialog(None)
        d.accept()
        self.assertIsNone(d.result_spec)
        d = self.dialog(om.make(a))
        d.x.setCurrentIndex(4)
        d.y.setCurrentIndex(3)
        model = d.table.grid
        self.assertTrue(model.setData(model.index(2, 9), "4.591286511000003e-5"))
        d.accept()
        a[3, 4, 2, 9] = 4.591286511000003e-5
        np.testing.assert_array_equal(a, om.matrix(d.result_spec))
        d = self.dialog(d.result_spec)
        d.mode.setCurrentIndex(0)
        d.accept()
        self.assertIsNone(d.result_spec)

    def test_immutable_default_and_unit_conversion(self):
        d = self.dialog(None)
        model = d.table.grid
        self.assertFalse(model.setData(model.index(3, 0), "27"))
        d.mode.setCurrentIndex(1)
        d.columns.setCurrentIndex(0)
        d.units.setCurrentIndex(1)
        self.assertTrue(model.setData(model.index(3, 0), ".125"))
        d.units.setCurrentIndex(0)
        d.accept()
        self.assertEqual(d.result_spec["values"][3][0], 12.5)
        self.assertEqual(om.matrix(d.result_spec).shape, (64, 30))

    def test_machine_dialog_snapshot_and_scan_page_refresh(self):
        w = main.Window()
        self.addCleanup(w.deleteLater)
        w.nav.setCurrentIndex(2)
        w.plan.inputs["dm_gain"].setValue(.37)
        w.nav.setCurrentIndex(0)
        base = w.settings.get()
        d = machine_ui.Editor(w, base)
        self.addCleanup(d.deleteLater)
        spec = om.make(np.eye(64, 30))
        with patch.object(ui, "edit", return_value=(True, spec)) as edit:
            d.matrix_button.click()
            edit.assert_called_once_with(d, None, dm_gain=.37)
        self.assertNotIn("objective_matrix", base["scan12c"])
        out = d.config()
        self.assertEqual(out["scan12c"]["objective_matrix"], spec)
        with patch.object(machine_ui, "edit", return_value=out):
            w.editor("machine_ui")
        w.nav.setCurrentIndex(2)
        self.assertEqual(w.plan.config()["scan12c"]["objective_matrix"], spec)
        self.assertEqual(w.plan.inputs["dm_gain"].value(), .37)

    def test_invalid_project_and_tampered_calibration(self):
        spec = om.make(np.eye(64, 30))
        c = dict(main.config.defaults(), scan12c=dict(scheme="3", extent="single",
                                                      objective_matrix=spec))
        sig = scan._signature(c, scan.options(c))
        spec["values"][1][1] += .001
        self.assertNotEqual(sig, scan._signature(c, scan.options(c)))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"matrix.json"
            for invalid in [True, "0.5", None]:
                spec["values"][1][1] = invalid
                path.write_text(main.dump(c), "utf8")
                with self.assertRaises(ValueError):
                    project_io.load_config(path, {})

if __name__ == "__main__":
    unittest.main()
