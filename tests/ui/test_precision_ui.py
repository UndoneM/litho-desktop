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
from PySide6.QtGui import QFont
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
        self.assertEqual(dialog.windowTitle(), "计算光刻研究工具 · 高级模型设置")
        self.assertEqual(dialog.config(), {**legacy, **precision.defaults()})
        self.assertEqual(dialog.controls["rcwa_order"].value(), 10)
        self.assertTrue(dialog.controls["rcwa_adaptive"].isChecked())
        self.assertTrue(dialog.controls["rcwa_tol"].isEnabled())
        self.assertEqual(dialog.controls["compute_backend"].currentData(), "cpu")
        self.assertEqual(dialog.controls["rcwa_workers"].value(), 20)
        self.assertEqual(dialog.controls["rcwa_eig"].currentData(), "auto")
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
            dialog.controls["rcwa_workers"].setValue(4)
            eig = dialog.controls["rcwa_eig"]
            eig.setCurrentIndex(eig.findData("cpu"))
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
                self.assertEqual(result["rcwa_workers"], 4)
                self.assertEqual(result["rcwa_eig"], "cpu")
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
        dialog = self.editor(size=180., source="point", em_on=True, rcwa_order=3, rcwa_adaptive=False)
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
        self.assertEqual(dialog.config(), {**precision.defaults(), **old, "rcwa_adaptive": False})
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
        self.assertNotIn("rcwa_adaptive", old)

    def test_only_high_preset_restores_adaptive_limit(self):
        dialog = self.editor(precision_mode="high", em_on=True, rcwa_order=5, rcwa_adaptive=False,
                             rcwa_tol=.002, compute_backend="cpu", rcwa_workers=16, rcwa_eig="cpu")
        fields = dialog.controls
        for mode in (None, "fast", "engineering", "high"):
            if mode:
                dialog.mode_buttons[mode].click()
            out = dialog.config()
            self.assertEqual((out["compute_backend"], out["rcwa_workers"], out["rcwa_eig"]),
                             ("cpu", 16, "cpu"))
            self.assertEqual(out["rcwa_tol"], .002)
            self.assertEqual((out["rcwa_order"], out["rcwa_adaptive"]),
                             (10, True) if mode == "high" else (5, False))
        self.assertEqual(fields["rcwa_order"].value(), 10)
        self.assertIn("上限", fields["rcwa_order"].accessibleName())
        self.assertIn("实际阶数", fields["rcwa_order"].toolTip())
        self.assertIn("提前停止", dialog.method_note.text())
        self.assertIn("逐源报告", dialog.method_note.text())
        self.assertIn("自适应上限 h = 10", dialog.budget.text())
        self.assertIn("每源 441 级", dialog.budget.text())

    def test_rcwa_decimal_steps_and_loaded_precision(self):
        tol = .00001234567890123456
        dialog = self.editor(rcwa_tol=tol, rcwa_method="hybrid", rcwa_fraction=.1, size=512.)
        self.assertEqual(dialog.config()["rcwa_tol"], tol)
        fraction = dialog.controls["rcwa_fraction"]
        fraction.stepUp()
        self.assertEqual(dialog.config()["rcwa_fraction"], .15)
        self.assertIn("严格块 ≤ 15", dialog.budget.text())

    def test_rcwa_adaptive_budget_and_risk(self):
        dialog = self.editor(em_on=True, size=180., rcwa_order=4, rcwa_adaptive=False)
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
        self.assertIn("固定阶 h = 20", dialog.budget.text())
        self.assertIn("固定阶", dialog.order_label.text())
        self.assertIn("固定阶", controls["rcwa_order"].toolTip())
        self.assertNotIn("提前停止", dialog.method_note.text())
        self.assertFalse(controls["rcwa_tol"].isEnabled())
        self.assertEqual(dialog.config()["rcwa_tol"], 1e-6)

    def test_rcwa_local_coverage_geometry_and_fraction(self):
        from litho.imaging.rcwa_tiles import tile_geometry

        dialog = self.editor(em_on=True, size=512., n=256, rcwa_order=3, rcwa_adaptive=False)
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

    def test_rcwa_workers_preserved_on_open_and_preset_change(self):
        for count in (0, 1, 37, 64):
            with self.subTest(count=count):
                dialog = self.editor(rcwa_workers=count)
                workers = dialog.controls["rcwa_workers"]
                self.assertEqual(workers.text(), "0 自动" if count == 0 else f"{count} 个")
                for mode in ("high", "fast", "engineering"):
                    dialog.mode_buttons[mode].click()
                    self.assertTrue(workers.isEnabled())
                    self.assertEqual(dialog.config()["rcwa_workers"], count)

    def test_rcwa_workers_and_eig_round_trip(self):
        dialog = self.editor(em_on=True, compute_backend="cpu", source="custom",
                             source_points=[[0, 0, 1], [0, .2, 1]])
        workers = dialog.controls["rcwa_workers"]
        eig = dialog.controls["rcwa_eig"]
        self.assertEqual((workers.minimum(), workers.value(), workers.maximum()), (0, 20, 64))
        self.assertEqual(workers.accessibleName(), "光源并行数")
        self.assertEqual(workers.suffix(), " 个")
        for term in ("0 自动", "1 串行", "2–64 自选", "光源数上限", "默认 20 个"):
            self.assertIn(term, workers.toolTip())
        dialog.tabs.setCurrentIndex(2)
        dialog.show()
        self.app.processEvents()
        for count in (0, 1, 2, 16, 20, 64):
            workers.setFocus()
            workers.selectAll()
            QTest.keyClicks(workers, str(count))
            QTest.keyClick(workers, Qt.Key_Tab)
            self.assertEqual(workers.text(), "0 自动" if count == 0 else f"{count} 个")
            self.assertEqual(dialog.config()["rcwa_workers"], count)
        self.assertEqual([eig.itemData(i) for i in range(eig.count())], ["auto", "cpu", "gpu"])
        eig.setCurrentIndex(eig.findData("gpu"))
        for mode in ("fast", "engineering", "high"):
            dialog.mode_buttons[mode].click()
            out = dialog.config()
            self.assertEqual((out["rcwa_workers"], out["rcwa_eig"]), (64, "gpu"))
        self.assertEqual(self.editor(**out).config(), out)

    def test_rcwa_eig_follows_backend(self):
        dialog = self.editor(em_on=True, compute_backend="cpu", rcwa_workers=3, rcwa_eig="gpu")
        backend = dialog.controls["compute_backend"]
        eig = dialog.controls["rcwa_eig"]
        for key in ("auto", "gpu", "cpu"):
            backend.setCurrentIndex(backend.findData(key))
            for option in ("auto", "cpu", "gpu"):
                with self.subTest(backend=key, eig=option):
                    eig.setCurrentIndex(eig.findData(option))
                    out = dialog.config()
                    self.assertEqual((out["compute_backend"], out["rcwa_eig"], out["rcwa_workers"]),
                                     (key, option, 3))
                    hint = dialog.eig_note.text()
                    workers = dialog.worker_note.text()
                    self.assertEqual(dialog.controls["rcwa_workers"].toolTip(), workers)
                    for term in ("实际并行数受光源数", "内存", "预算", "矩阵规模"):
                        self.assertIn(term, workers)
                    if key == "cpu":
                        self.assertNotIn("CUDA", workers)
                    else:
                        for term in ("RCWA 稠密矩阵", "独立 CUDA 流", "显存预算"):
                            self.assertIn(term, workers)
                        self.assertNotIn("最多同时处理 4 个光源", workers)
                        self.assertEqual("Xgeev" in workers, option != "cpu")
                    if key == "cpu":
                        self.assertIn("只用 CPU", hint)
                        if option == "gpu":
                            self.assertIn("「自动」或「GPU」", hint)
                    elif option == "gpu":
                        self.assertIn("cuSOLVER Xgeev", hint)
                        self.assertIn("报错", hint)
                    elif option == "cpu":
                        self.assertIn("固定用 CPU", hint)
                    else:
                        self.assertIn("自动使用 CPU", hint)

    def test_backend_scope_and_model_bar(self):
        dialog = self.editor(em_on=True, rcwa_order=20)
        bar = ModelBar()
        self.addCleanup(bar.deleteLater)
        for key in ("auto", "cpu", "gpu"):
            backend = dialog.controls["compute_backend"]
            backend.setCurrentIndex(backend.findData(key))
            bar.sync(dialog.config(), False)
            self.assertEqual(bar.backend.currentData(), key)
            for note in (dialog.backend_note.text(), backend.toolTip(), bar.backend.toolTip()):
                for term in ("FFT", "矩阵乘", "线性方程", "一般特征分解", "CPU 模式只用 CPU",
                             "「自动」或「GPU」", "较新版 cuSOLVER Xgeev", "强制", "报错"):
                    self.assertIn(term, note)
                self.assertNotIn("始终用 CPU", note)
            self.assertIn("高阶", bar.note.toolTip())
        bar.sync(dict(em_on=True, source="point", size=48., rcwa_order=3, rcwa_adaptive=False), False)
        self.assertEqual(bar.note.objectName(), "modelState")
        self.assertIn("全域", bar.note.toolTip())
        bar.sync(dict(em_on=True, source="custom", source_points=[]), False)
        self.assertEqual(bar.note.objectName(), "modelWarning")
        self.assertIn("无法评估", bar.note.toolTip())

    def test_rcwa_compact_layout_across_backends(self):
        dialog = self.editor(size=512., rcwa_method="hybrid", rcwa_workers=16)
        dialog.mode_buttons["high"].click()
        dialog.resize(680, 480)
        dialog.tabs.setCurrentIndex(2)
        dialog.show()
        page = dialog.tabs.currentWidget()
        backend = dialog.controls["compute_backend"]
        for key in ("auto", "gpu", "cpu"):
            with self.subTest(backend=key):
                backend.setCurrentIndex(backend.findData(key))
                self.app.processEvents()
                self.assertEqual((dialog.width(), dialog.height()), (680, 480))
                self.assertEqual(page.horizontalScrollBar().maximum(), 0)
                self.assertEqual(page.verticalScrollBar().value(), 0)
                self.assertEqual(dialog.config()["rcwa_workers"], 16)
                for name in ("rcwa_method", "rcwa_order", "rcwa_adaptive", "rcwa_tol", "rcwa_tile_nm",
                             "rcwa_overlap", "rcwa_fraction", "rcwa_workers", "rcwa_eig"):
                    self.assertTrue(page.viewport().rect().contains(dialog.controls[name].geometry()), name)
                    self.assertLess(dialog.controls[name].geometry().bottom(), dialog.method_note.y(), name)
                for label in (dialog.summary, dialog.backend_note, dialog.notice, dialog.method_note,
                              dialog.worker_note, dialog.eig_note, dialog.budget, dialog.convergence):
                    self.assertGreaterEqual(label.height(), label.heightForWidth(label.width()), label.text())

    def test_rcwa_worker_row_at_large_fonts(self):
        self.addCleanup(self.app.setFont, self.app.font())
        for pixels, count in ((16, 20), (18, 64), (20, 0)):
            with self.subTest(pixels=pixels, count=count):
                font = QFont("Microsoft YaHei UI")
                font.setPixelSize(pixels)
                self.app.setFont(font)
                dialog = self.editor(size=512., rcwa_method="hybrid", compute_backend="gpu",
                                     rcwa_workers=count, rcwa_eig="gpu")
                dialog.mode_buttons["high"].click()
                dialog.resize(680, 480)
                dialog.tabs.setCurrentIndex(2)
                dialog.show()
                self.app.processEvents()
                page = dialog.tabs.currentWidget()
                workers = dialog.controls["rcwa_workers"]
                self.assertEqual(workers.font().pixelSize(), pixels)
                self.assertEqual((dialog.width(), dialog.height()), (680, 480))
                self.assertEqual(page.horizontalScrollBar().maximum(), 0)
                self.assertEqual(page.verticalScrollBar().value(), 0)
                labels = page.widget().findChildren(Q.QLabel)
                title = next(label for label in labels if label.buddy() is workers)
                self.assertEqual(title.text(), "光源并行数")
                modes = next(label for label in labels if "2–64 自选" in label.text() and not label.wordWrap())
                for term in ("0 自动", "1 串行"):
                    self.assertIn(term, modes.text())
                for widget in (title, workers, modes, dialog.controls["rcwa_eig"]):
                    self.assertTrue(page.viewport().rect().contains(widget.geometry()), widget.objectName())
                    self.assertTrue(widget.isVisible())
                for label in (title, modes):
                    self.assertGreaterEqual(label.width(), label.sizeHint().width())
                edit = workers.findChild(Q.QLineEdit)
                self.assertGreaterEqual(edit.width(), edit.fontMetrics().horizontalAdvance(workers.text()))
                self.assertGreaterEqual(dialog.worker_note.height(),
                                        dialog.worker_note.heightForWidth(dialog.worker_note.width()))
                dialog.close()

    def test_rcwa_scroll_does_not_change_controls(self):
        dialog = self.editor(em_on=True, rcwa_order=7, rcwa_workers=4, rcwa_eig="cpu")
        dialog.resize(680, 480)
        dialog.tabs.setCurrentIndex(2)
        dialog.show()
        self.app.processEvents()
        page = dialog.tabs.currentWidget()
        self.assertEqual(page.horizontalScrollBar().maximum(), 0)
        for key in ("rcwa_order", "rcwa_workers", "rcwa_eig"):
            control = dialog.controls[key]
            control.setFocus()
            page.ensureWidgetVisible(control)
            self.app.processEvents()
            scroll = page.verticalScrollBar()
            before = scroll.value()
            value = dialog.config()[key]
            pos = control.mapTo(dialog, control.rect().center())
            QTest.wheelEvent(dialog.windowHandle(), pos, QPoint(0, -120))
            self.app.processEvents()
            self.assertEqual(dialog.config()[key], value)
            self.assertGreater(scroll.value(), before)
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
        for key in ("image_cd_weight", "image_epe_weight", "image_focus_weight", "image_msd_weight"):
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

    def test_dynamic_coating_requires_tmm_and_respects_measured_pupil(self):
        dialog = self.editor(jones_on=True, tmm_on=False)
        fields = dialog.controls
        dynamic = fields["dynamic_coating"]
        self.assertFalse(dynamic.isChecked())
        self.assertFalse(dynamic.isEnabled())
        fields["tmm_on"].click()
        self.assertTrue(dynamic.isEnabled())
        dynamic.click()
        for note in (dialog.coating_note, dialog.optical_note):
            self.assertIn("动态六镜 TMM", note.text())
        dialog.fill_template()
        self.assertFalse(dynamic.isEnabled())
        self.assertTrue(dialog.config()["dynamic_coating"])
        self.assertIn("当前投影瞳为实测 Jones 瞳", dialog.coating_note.text())
        fields["jones_on"].click()
        self.assertTrue(dynamic.isEnabled())
        fields["tmm_on"].click()
        self.assertFalse(dynamic.isEnabled())
        self.assertTrue(dynamic.isChecked())
        self.assertIn("单位偏振矩阵", dialog.coating_note.text())

    def test_roughness_and_defect_limits_and_drafts(self):
        dialog = self.editor()
        fields = dialog.controls
        groups = {
            "edge_roughness_on": (("edge_rms_nm", 0, 1., 100), ("edge_corr_nm", .1, 10., 10000),
                                  ("edge_seed", 0, 42, 2147483647)),
            "defect_on": (("defect_x_nm", -32768, 0., 32768), ("defect_y_nm", -32768, 0., 32768),
                          ("defect_radius_nm", .1, 12., 32768), ("defect_height_nm", -10, .5, 10),
                          ("defect_depth", 1, 5, 1000)),
        }
        for switch, params in groups.items():
            self.assertFalse(fields[switch].isChecked())
            self.assertTrue(all(not fields[key].isEnabled() for key, *_ in params))
            fields[switch].click()
            for key, low, default, high in params:
                with self.subTest(key=key):
                    box = fields[key]
                    self.assertTrue(box.isEnabled())
                    self.assertEqual((box.minimum(), box.value(), box.maximum()), (low, default, high))
                    for value in (low, high):
                        box.setValue(value)
                        result = dialog.config()[key]
                        self.assertEqual(result, value)
                        self.assertIs(type(result), type(default))
            fields[switch].click()
            for key, _, _, high in params:
                self.assertFalse(fields[key].isEnabled())
                self.assertEqual(dialog.config()[key], high)
            fields[switch].click()
        fields["defect_height_nm"].setValue(-.375)
        fields["tmm_on"].setChecked(True)
        fields["dynamic_coating"].click()
        for mode in ("fast", "high"):
            dialog.mode_buttons[mode].click()
            out = dialog.config()
            self.assertTrue(out["edge_roughness_on"] and out["defect_on"] and out["dynamic_coating"])
            self.assertEqual(out["defect_height_nm"], -.375)
        self.assertEqual(self.editor(**out).config(), out)

    def test_coating_and_mask_page(self):
        dialog = self.editor()
        last = dialog.tabs.count() - 1
        self.assertEqual(dialog.tabs.tabText(last), "动态镀膜与掩模缺陷")
        page = dialog.tabs.widget(last).widget()
        for key in ("dynamic_coating", "edge_roughness_on", "edge_rms_nm", "edge_corr_nm", "edge_seed",
                    "defect_on", "defect_x_nm", "defect_y_nm", "defect_radius_nm", "defect_height_nm",
                    "defect_depth"):
            self.assertTrue(page.isAncestorOf(dialog.controls[key]))
            if key.endswith("_nm"):
                self.assertIn("nm", dialog.controls[key].accessibleName())
        help_text = "".join(label.text() for label in page.findChildren(Q.QLabel))
        for term in ("TMM", "动镜", "实测 Jones 瞳优先", "4×", "NA ≤ 0.33", "二值栅格", "局部近似",
                     "非三维全波", "晶圆侧", "掩模侧", "从表面起算"):
            self.assertIn(term, help_text)

    def test_laptop_layout(self):
        dialog = self.editor(em_on=True, size=512., rcwa_method="hybrid", rcwa_adaptive=True,
                             rcwa_order=20, compute_backend="auto", rcwa_eig="gpu", dynamic_coating=True,
                             tmm_on=True, defect_on=True, edge_roughness_on=True, edge_seed=2147483647)
        dialog.resize(760, 540)
        dialog.show()
        self.assertEqual(dialog.tabs.count(), 6)
        for i in range(dialog.tabs.count()):
            dialog.tabs.setCurrentIndex(i)
            self.app.processEvents()
            self.assertEqual(dialog.width(), 760)
            self.assertEqual(dialog.height(), 540)
            self.assertEqual(dialog.tabs.currentWidget().horizontalScrollBar().maximum(), 0)
            self.assertTrue(dialog.rect().contains(dialog.apply_button.geometry()))
            for label in (dialog.notice, dialog.backend_note):
                self.assertGreaterEqual(label.height(), label.heightForWidth(label.width()))
            if i == 2:
                for hint in (dialog.method_note, dialog.worker_note, dialog.eig_note, dialog.budget, dialog.convergence):
                    self.assertGreaterEqual(hint.height(), hint.heightForWidth(hint.width()))
                viewport = dialog.tabs.currentWidget().viewport()
                for key in ("rcwa_workers", "rcwa_eig"):
                    widget = dialog.controls[key]
                    self.assertTrue(viewport.rect().contains(widget.mapTo(viewport, widget.rect().center())))
            if i == 5:
                page = dialog.tabs.currentWidget()
                page.verticalScrollBar().setValue(page.verticalScrollBar().maximum())
                last = dialog.controls["defect_depth"]
                self.assertTrue(page.viewport().rect().contains(last.mapTo(page.viewport(), last.rect().center())))


if __name__ == "__main__":
    unittest.main()
