"""在项目目录运行 python -m unittest tests.ui.test_precision_ui。"""
import json
import os
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtWidgets as Q
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest

from litho.core import config, precision
from litho.ui import precision_ui as ui


class PrecisionUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = Q.QApplication.instance() or Q.QApplication([])

    def editor(self, **updates):
        c = dict(config.defaults(), source="point", size=48.)
        c.update(updates)
        dialog = ui.Editor(None, c)
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        return dialog

    def test_legacy_defaults_and_backend_labels(self):
        legacy = {k: v for k, v in config.defaults().items() if k not in precision.defaults()}
        dialog = ui.Editor(None, legacy)
        self.addCleanup(dialog.deleteLater)
        self.assertEqual(dialog.config(), {**legacy, **precision.defaults()})
        self.assertEqual(dialog.controls["polarization"].currentData(), legacy["polarization"])
        backend = dialog.controls["compute_backend"]
        for key, title in (("auto", "自动"), ("cpu", "CPU"), ("gpu", "GPU")):
            backend.setCurrentIndex(backend.findData(key))
            self.assertEqual(backend.currentText(), title)
            self.assertEqual(dialog.config()["compute_backend"], key)

    def test_array_drafts_persist_across_presets(self):
        dialog = self.editor(ml_layers=[], jones_on=True)
        self.assertIn("裸基底", dialog.optical_note.text())
        dialog.tabs.setCurrentIndex(1)
        for key in dialog.texts:
            dialog.kind.setCurrentIndex(dialog.kind.findData(key))
            dialog.fill_template()
        for mode in ("engineering", "fast", "high"):
            dialog.mode_buttons[mode].click()
            out = dialog.config()
            self.assertEqual(dialog.summary.text(), precision.describe(out))
            for key in dialog.texts:
                self.assertEqual(out[key], dialog.template(key))

    def test_old_manual_config_is_not_reset(self):
        c = dict(config.defaults(), polarization="y", mask3d_on=False, jones_on=True,
                 trace_on=True, compute_backend="auto", scan12c={"old": [[2]]},
                 source="point", source_jones=[[[0, 1], [1, 0]]])
        original = deepcopy(c)
        dialog = ui.Editor(None, c)
        self.addCleanup(dialog.deleteLater)
        out = dialog.config()
        self.assertEqual(out, {**precision.defaults(), **c})
        out["scan12c"]["old"][0][0] = 8
        out["source_jones"][0][0][0] = 8
        self.assertEqual(c, original)

    def test_modal_cancel_close_and_apply(self):
        c = dict(config.defaults(), source="point", mirror_pose=[1.] * 30)
        before = deepcopy(c)

        def interact(action):
            dialog = self.app.activeModalWidget()
            dialog.mode_buttons["fast"].click()
            dialog.zero_pose()
            dialog.fill_template()
            if action == "escape":
                QTest.keyClick(dialog, Qt.Key_Escape)
            elif action == "close":
                dialog.close()
            else:
                dialog.apply_button.click()

        for action in ("escape", "close", "apply"):
            QTimer.singleShot(0, lambda: interact(action))
            result = ui.edit(None, c)
            if action == "apply":
                self.assertEqual(result["mirror_pose"], [0.] * 30)
                self.assertEqual(result["polarization"], "scalar")
                self.assertTrue(result["jones_map"])
                self.assertFalse(result["jones_on"])
            else:
                self.assertIsNone(result)
            self.assertEqual(c, before)

    def test_presets_and_manual_switches(self):
        dialog = self.editor(polarization="x", source_jones=[[[0, 0], [1, 0]]])
        fields = dialog.controls
        fields["compute_backend"].setCurrentIndex(fields["compute_backend"].findData("gpu"))
        fields["ml_pairs"].setValue(17)
        fields["absorber_n"].setText("0.9467890123456789")
        dialog.pose[29].setText("-1.25e-3")
        for mode in ("engineering", "fast", "high"):
            expected = precision.preset(dialog.config(), mode)
            dialog.mode_buttons[mode].click()
            self.assertEqual(dialog.config(), expected)
            self.assertEqual(dialog.summary.text(), precision.describe(expected))
            self.assertEqual(dialog.mode_buttons[mode].text(), precision.LABELS[mode])
        for key in ("dynamic_jacobian", "em_on", "trace_on", "image_etc_on", "tmm_on", "jones_on"):
            fields[key].click()
            self.assertFalse(dialog.config()[key])
        out = dialog.config()
        self.assertEqual(out["compute_backend"], "gpu")
        self.assertEqual(out["mirror_pose"][-1], -.00125)
        self.assertEqual(out["ml_pairs"], 17)
        self.assertEqual(out["absorber_n"], .9467890123456789)
        self.assertEqual(out["source_jones"], [[[0, 0], [1, 0]]])

    def test_rcwa_coverage_budget_and_limits(self):
        dialog = self.editor(size=180., source="point")
        dialog.mode_buttons["high"].click()
        self.assertEqual(dialog.required, precision.required_order(dialog.config()))
        self.assertIn("禁止计算", dialog.notice.text())
        order = dialog.controls["rcwa_order"]
        self.assertEqual((order.minimum(), order.maximum()), (1, 7))
        order.setValue(dialog.required)
        self.assertIn("已覆盖", dialog.notice.text())
        self.assertIn(f"每源 {(2 * dialog.required + 1)**2} 级", dialog.budget.text())
        limit = dialog.controls["opt_verify_top_k"]
        self.assertEqual((limit.minimum(), limit.value(), limit.maximum()), (0, 0, 100000))
        for k in (1, 100000, 0):
            limit.setValue(k)
            self.assertEqual(dialog.config()["opt_verify_top_k"], k)
        large = self.editor(size=512., em_on=True)
        self.assertIn("超上限 7", large.notice.text())
        large.controls["em_on"].click()
        self.assertTrue(large.notice.isHidden())

    def test_pose_order_and_etc(self):
        dialog = self.editor()
        values = [i / 2 - 7 for i in range(30)]
        self.assertEqual(dialog.pose[24].accessibleName(), "M6 Tx")
        self.assertEqual(dialog.pose[29].accessibleName(), "M6 Rz")
        for cell, value in zip(dialog.pose, values):
            cell.setText(str(value))
        controls = dialog.controls
        controls["image_etc_on"].setChecked(True)
        controls["image_etc_span"].setText("90.5")
        controls["image_etc_steps"].setValue(41)
        controls["image_epe_weight"].setText("2e-5")
        out = dialog.config()
        self.assertEqual(out["mirror_pose"], values)
        self.assertEqual(out["image_etc_span"], 90.5)
        self.assertEqual(out["image_etc_steps"], 41)
        self.assertEqual(out["image_epe_weight"], 2e-5)
        dialog.zero_pose()
        self.assertEqual(dialog.config()["mirror_pose"], [0.] * 30)

    def test_validation_keeps_dialog_open(self):
        dialog = self.editor(image_etc_on=True)
        dialog.show()
        for cell, tab in ((dialog.pose[5], 3), (dialog.controls["absorber_n"], 2),
                          (dialog.controls["image_cd_weight"], 4)):
            prev = cell.text()
            cell.setText("nan")
            with patch.object(Q.QMessageBox, "warning") as warning:
                dialog.apply_button.click()
                warning.assert_called_once()
            self.assertTrue(dialog.isVisible())
            self.assertIsNone(dialog.result_config)
            self.assertEqual(dialog.tabs.currentIndex(), tab)
            cell.setText(prev)
        for key in ("image_cd_weight", "image_epe_weight", "image_focus_weight"):
            dialog.controls[key].setText("0")
        with self.assertRaisesRegex(ValueError, "权重"):
            dialog.config()
        dialog.controls["image_etc_on"].setChecked(False)
        with patch.object(precision, "validate", side_effect=ValueError("模型校验失败")):
            with self.assertRaisesRegex(ValueError, "模型校验失败"):
                dialog.config()

    def test_custom_layers_and_invalid_json(self):
        dialog = self.editor(ml_layers=[[1.1, 0., 3.]])
        dialog.kind.setCurrentIndex(dialog.kind.findData("ml_layers"))
        layers = dialog.texts["ml_layers"]
        self.assertFalse(dialog.controls["ml_pairs"].isEnabled())
        layers.setPlainText("[]")
        self.assertEqual(dialog.config()["ml_layers"], [])
        layers.clear()
        self.assertNotIn("ml_layers", dialog.config())
        self.assertTrue(dialog.controls["ml_pairs"].isEnabled())
        for key, invalid in (("jones_map", "[1"), ("jones_map", "[1, 2]"),
                             ("source_jones", "[[[0,0],[0,0]]]"), ("ml_layers", "[[1,0,-1]]"),
                             ("ml_substrate", "[0,0]")):
            dialog.kind.setCurrentIndex(dialog.kind.findData(key))
            dialog.texts[key].setPlainText(invalid)
            with self.assertRaisesRegex(ValueError, key):
                dialog.config()
            self.assertEqual(dialog.tabs.currentIndex(), 1)
            dialog.texts[key].clear()

    def test_json_files_and_templates(self):
        dialog = self.editor(source="custom", source_points=[[0, 0, 1], [0, .2, 0], [0, .7, 1]])
        self.assertEqual(len(dialog.template("source_jones")), 2)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "模板.json"
            data = {}
            for key in dialog.texts:
                dialog.kind.setCurrentIndex(dialog.kind.findData(key))
                with patch.object(Q.QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                    dialog.save_template()
                data.update(json.loads(path.read_text(encoding="utf8")))
                self.assertEqual(data[key], dialog.template(key))
            with patch.object(Q.QFileDialog, "getOpenFileName", return_value=(str(path), "")):
                path.write_text(json.dumps(data), encoding="utf-8-sig")
                dialog.import_file()
                for key, value in data.items():
                    self.assertEqual(dialog.config()[key], value)
                dialog.kind.setCurrentIndex(dialog.kind.findData("ml_substrate"))
                path.write_text("[1.5, 0]", encoding="utf8")
                dialog.import_file()
                self.assertEqual(dialog.config()["ml_substrate"], [1.5, 0])
                prior = dialog.config()
                for invalid in ('{"ml_substrate":[1,0],"ml_layers":[4]}', '{"size":42}', "{"):
                    path.write_text(invalid, encoding="utf8")
                    with patch.object(Q.QMessageBox, "warning") as warning:
                        dialog.import_file()
                        warning.assert_called_once()
                    self.assertEqual(dialog.config(), prior)

    def test_disabled_jones_preserves_unmatched_source_data(self):
        dialog = self.editor(source_jones=[[[1, 0], [0, 0]]] * 2)
        dialog.mode_buttons["fast"].click()
        self.assertEqual(len(dialog.config()["source_jones"]), 2)
        dialog.controls["jones_on"].click()
        with self.assertRaisesRegex(ValueError, "正权源"):
            dialog.config()
        dialog.fill_template()
        self.assertEqual(len(dialog.config()["source_jones"]), 1)

    def test_laptop_layout(self):
        dialog = self.editor(em_on=True, size=512.)
        dialog.resize(760, 540)
        dialog.show()
        self.assertEqual(dialog.tabs.count(), 5)
        for i in range(dialog.tabs.count()):
            dialog.tabs.setCurrentIndex(i)
            self.app.processEvents()
            self.assertEqual(dialog.width(), 760)
            self.assertEqual(dialog.height(), 540)
            self.assertEqual(dialog.tabs.currentWidget().horizontalScrollBar().maximum(), 0)
            self.assertTrue(dialog.rect().contains(dialog.apply_button.geometry()))
            self.assertGreaterEqual(dialog.notice.height(), dialog.notice.heightForWidth(dialog.notice.width()))


if __name__ == "__main__":
    unittest.main()
