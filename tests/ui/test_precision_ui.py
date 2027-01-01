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
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtTest import QTest

from litho.core import config, precision
from litho.ui import precision_ui as ui
from litho.ui.model_bar import ModelBar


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
        self.assertEqual((order.minimum(), order.maximum()), (1, precision.MAX_ORDER))
        self.assertEqual(order.maximum(), 20)
        order.setValue(dialog.required)
        self.assertIn("已覆盖", dialog.notice.text())
        self.assertIn(f"每源 {(2 * dialog.required + 1)**2} 级", dialog.budget.text())
        limit = dialog.controls["opt_verify_top_k"]
        self.assertEqual((limit.minimum(), limit.value(), limit.maximum()), (0, 0, 100000))
        for k in (1, 100000, 0):
            limit.setValue(k)
            self.assertEqual(dialog.config()["opt_verify_top_k"], k)
        large = self.editor(size=1024., em_on=True)
        self.assertIn("超上限 20", large.notice.text())
        large.controls["em_on"].click()
        self.assertTrue(large.notice.isHidden())

    def test_rcwa_limits_and_legacy_round_trip(self):
        old = dict(config.defaults(), em_on=True, rcwa_order=7, source="point")
        for key in list(old):
            if key.startswith("rcwa_") and key != "rcwa_order":
                del old[key]
        dialog = ui.Editor(None, old)
        self.addCleanup(dialog.deleteLater)
        self.assertEqual(dialog.config(), {**precision.defaults(), **old})
        controls = dialog.controls
        self.assertEqual(controls["rcwa_method"].currentData(), "full")
        self.assertFalse(controls["rcwa_adaptive"].isChecked())
        for key, low, default, high in (("rcwa_tol", 1e-6, .01, .2),
                                        ("rcwa_tile_nm", 8, 96, 32768),
                                        ("rcwa_overlap", .05, .2, .4),
                                        ("rcwa_fraction", .01, .3, 1)):
            spin = controls[key]
            self.assertFalse(spin.isEnabled())
            self.assertEqual((spin.minimum(), spin.value(), spin.maximum()), (low, default, high))
            for value in (low, high):
                spin.setValue(value)
                self.assertEqual(dialog.config()[key], value)
        self.assertNotIn("rcwa_method", old)

    def test_rcwa_decimal_steps_and_loaded_precision(self):
        tol = .00001234567890123456
        dialog = self.editor(rcwa_tol=tol, rcwa_method="hybrid", rcwa_fraction=.1, size=512.)
        self.assertEqual(dialog.config()["rcwa_tol"], tol)
        fraction = dialog.controls["rcwa_fraction"]
        fraction.stepUp()
        self.assertEqual(dialog.config()["rcwa_fraction"], .15)
        self.assertIn("严格块 ≤ 15", dialog.budget.text())

    def test_rcwa_adaptive_budget_and_risk(self):
        dialog = self.editor(em_on=True, size=180., rcwa_order=4)
        controls = dialog.controls
        controls["rcwa_adaptive"].click()
        self.assertTrue(controls["rcwa_tol"].isEnabled())
        self.assertIn("上限", dialog.order_label.text())
        self.assertIn("余量不足", dialog.notice.text())
        self.assertIn("未收敛", dialog.convergence.text())
        controls["rcwa_tol"].setValue(1e-6)
        self.assertEqual(controls["rcwa_tol"].text(), "0.000001")
        self.assertEqual(dialog.summary.text(), precision.describe(dialog.config()))
        controls["rcwa_order"].setValue(6)
        self.assertEqual(dialog.notice.objectName(), "info")
        self.assertIn("3 次", dialog.budget.text())
        controls["rcwa_order"].setValue(20)
        self.assertEqual(dialog.notice.objectName(), "alert")
        self.assertIn("高阶", dialog.notice.text())
        self.assertIn("3362 × 3362", dialog.budget.text())
        self.assertIn("172 MiB", dialog.budget.text())
        self.assertIn("17 次", dialog.budget.text())
        controls["rcwa_adaptive"].click()
        self.assertIn("1 次", dialog.budget.text())
        self.assertFalse(controls["rcwa_tol"].isEnabled())
        self.assertEqual(dialog.config()["rcwa_tol"], 1e-6)

    def test_rcwa_local_coverage_geometry_and_fraction(self):
        from litho.imaging.rcwa_tiles import tile_geometry

        dialog = self.editor(em_on=True, size=512., n=256, rcwa_order=3)
        fields = dialog.controls
        method = fields["rcwa_method"]
        bar = ModelBar()
        self.addCleanup(bar.deleteLater)
        self.assertEqual(dialog.required, 12)
        method.setCurrentIndex(method.findData("tiles"))
        self.assertTrue(fields["rcwa_tile_nm"].isEnabled())
        self.assertTrue(fields["rcwa_overlap"].isEnabled())
        self.assertFalse(fields["rcwa_fraction"].isEnabled())
        self.assertEqual(dialog.required, 2)
        self.assertIn("已覆盖", dialog.notice.text())
        self.assertIn("100 次", dialog.budget.text())
        self.assertIn("跨块", dialog.method_note.text())
        fields["rcwa_tile_nm"].setValue(181.5)
        self.assertEqual(dialog.required, 4)
        self.assertIn("禁止计算", dialog.notice.text())
        bar.sync(dialog.config(), False)
        self.assertIn("减小局部边长", bar.note.toolTip())
        before = dialog.budget.text()
        fields["rcwa_overlap"].setValue(.25)
        self.assertNotEqual(dialog.budget.text(), before)
        fields["rcwa_order"].setValue(4)
        method.setCurrentIndex(method.findData("hybrid"))
        self.assertTrue(fields["rcwa_fraction"].isEnabled())
        fields["rcwa_fraction"].setValue(.31)
        out = dialog.config()
        side, margin, across = tile_geometry(out, out["n"])
        self.assertEqual((side, margin, across), (90, 23, 6))
        for text in ("局部 180 nm", "每侧重叠 23 px", "6 × 6 块", "严格块 ≤ 12", "12 次"):
            self.assertIn(text, dialog.budget.text())
        self.assertEqual(dialog.required, precision.required_order(out))
        bar.sync(out, False)
        self.assertIn("混合", bar.note.toolTip())
        self.assertEqual(bar.note.objectName(), "modelState")
        fields["rcwa_fraction"].setValue(1)
        self.assertIn("36 次", dialog.budget.text())
        fields["rcwa_adaptive"].click()
        fields["rcwa_tol"].setValue(.000012345678)
        for mode in ("fast", "engineering", "high"):
            expected = precision.preset(dialog.config(), mode)
            dialog.mode_buttons[mode].click()
            self.assertEqual(dialog.config(), expected)
        self.assertEqual(self.editor(**expected).config(), expected)
        method.setCurrentIndex(method.findData("full"))
        self.assertEqual(dialog.required, 12)
        self.assertFalse(fields["rcwa_overlap"].isEnabled())
        self.assertEqual(dialog.config()["rcwa_tile_nm"], 181.5)

    def test_rcwa_invalid_geometry_and_source_clear_stale_estimates(self):
        dialog = self.editor(em_on=True, n=128, size=512., rcwa_method="tiles")
        self.assertEqual(dialog.required, 2)
        dialog.controls["rcwa_tile_nm"].setValue(8)
        self.assertIsNone(dialog.required)
        self.assertIn("像素", dialog.budget.text())
        self.assertNotIn("已覆盖", dialog.notice.text())
        self.assertEqual(len(dialog.template("source_jones")), 1)
        dialog.controls["rcwa_tile_nm"].setValue(512)
        self.assertEqual(dialog.required, 12)
        self.assertIn("1 × 1 块", dialog.budget.text())
        self.assertIn("重叠 0 px", dialog.budget.text())
        invalid = self.editor(em_on=True, source="custom", source_points=[])
        self.assertIsNone(invalid.required)
        self.assertIn("无法评估", invalid.notice.text())

    def test_backend_scope_and_model_bar(self):
        dialog = self.editor(em_on=True, rcwa_order=20)
        bar = ModelBar()
        self.addCleanup(bar.deleteLater)
        for key in ("auto", "cpu", "gpu"):
            backend = dialog.controls["compute_backend"]
            backend.setCurrentIndex(backend.findData(key))
            bar.sync(dialog.config(), False)
            self.assertEqual(bar.backend.currentData(), key)
            for note in (dialog.backend_note.text(), bar.backend.toolTip()):
                for term in ("FFT", "矩阵乘", "线性方程", "特征分解", "CPU"):
                    self.assertIn(term, note)
            self.assertIn("高阶", bar.note.toolTip())
        bar.sync(dict(em_on=True, source="point", size=48.), False)
        self.assertEqual(bar.note.objectName(), "modelState")
        self.assertIn("全域", bar.note.toolTip())
        bar.sync(dict(em_on=True, source="custom", source_points=[]), False)
        self.assertEqual(bar.note.objectName(), "modelWarning")
        self.assertIn("无法评估", bar.note.toolTip())

    def test_rcwa_scroll_does_not_change_order(self):
        dialog = self.editor(em_on=True, rcwa_order=7)
        dialog.resize(680, 480)
        dialog.tabs.setCurrentIndex(2)
        dialog.show()
        self.app.processEvents()
        page = dialog.tabs.currentWidget()
        self.assertEqual(page.horizontalScrollBar().maximum(), 0)
        order = dialog.controls["rcwa_order"]
        order.setFocus()
        pos = order.mapTo(dialog, order.rect().center())
        QTest.wheelEvent(dialog.windowHandle(), pos, QPoint(0, -120))
        self.app.processEvents()
        self.assertEqual(order.value(), 7)
        self.assertGreater(page.verticalScrollBar().value(), 0)
        page.verticalScrollBar().setValue(page.verticalScrollBar().maximum())
        last = dialog.controls["opt_verify_top_k"]
        self.assertTrue(page.viewport().rect().contains(last.mapTo(page.viewport(), last.rect().center())))
        self.assertTrue(dialog.rect().contains(dialog.apply_button.geometry()))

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
        dialog = self.editor(em_on=True, size=512., rcwa_method="hybrid", rcwa_adaptive=True,
                             rcwa_order=20, compute_backend="auto")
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
