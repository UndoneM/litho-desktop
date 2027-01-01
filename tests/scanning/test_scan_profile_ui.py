"""狭缝与 ETC 的光强编辑、逐点预览和规划结果离屏测试。"""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import QMimeData, QTimer
from PySide6.QtWidgets import QApplication

import litho.ui.scanning.scan_ui as scan_ui
import litho.imaging.slit_profile as slit_profile


def independent_rows():
    # 左、中、右三列分别有 1、2、3 个非零分区。
    return [[1.] * 13, [0.] * 6 + [2.] * 7, [0.] * 12 + [4.]]


class ScanProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def editor(self, **params):
        d = scan_ui.Editor(None, {"scan12c": {"extent": "single", **params}})
        self.addCleanup(d.deleteLater)
        self.addCleanup(d.close)
        d.initial_preview = False
        d.resize(1040, 640)
        d.settings.setCurrentIndex(1)
        d.show()
        self.app.processEvents()
        return d

    def choose(self, d, key, value):
        box = d.inputs[key]
        box.setCurrentIndex(box.findData(value))
        self.app.processEvents()

    def set_map(self, d, rows):
        d.map_panel.rows = rows
        d.map_panel.map_on = bool(rows)
        d.map_panel.changed.emit()
        self.app.processEvents()

    def test_preset_preview_and_first_paste(self):
        for mode in ("gauss", "flat", "trap"):
            with self.subTest(mode=mode):
                d = self.editor()
                self.choose(d, "profile", mode)
                w = d.inputs["weights"]
                expected = slit_profile.preset_weights(mode, 5)
                self.assertTrue(w.isHidden())
                self.assertFalse(w.isEnabled())
                self.assertTrue(d.map_panel.isVisible())
                self.assertFalse(d.map_panel.map_on)
                self.assertEqual(d.map_panel.rows, [[v]*13 for v in expected])
                self.choose(d, "profile", "custom")
                self.assertTrue(w.isVisible() and w.isEnabled())
                np.testing.assert_allclose(slit_profile.parse_weights(w.toPlainText(), 5), expected, rtol=1e-11)
                self.assertEqual(w.textCursor().selectedText(), w.toPlainText())
                self.assertTrue(w.hasFocus())
                for term in ("5 点", "−Y→+Y", "归一化", "粘贴"):
                    self.assertIn(term, d.weights_hint.text())
                form = w.parentWidget().layout()
                self.assertEqual(form.getWidgetPosition(w)[0], form.getWidgetPosition(d.inputs["profile"])[0]+1)
                self.assertLess(w.geometry().bottom(), d.weights_hint.y())
                self.assertLess(d.weights_hint.geometry().bottom(), d.map_panel.y())
                data = QMimeData()
                data.setText("0\t1，2\n3；4")
                w.insertFromMimeData(data)
                self.assertEqual(d.scan_params()["weights"], data.text())
                self.assertEqual(d.map_panel.rows, [[i]*13 for i in range(5)])
                self.choose(d, "profile", "flat")
                self.choose(d, "profile", "custom")
                self.assertEqual(w.toPlainText(), data.text())
                d.close()

    def test_image_side_pitch_for_every_profile(self):
        d = self.editor()
        for mode in ("gauss", "flat", "trap", "custom"):
            self.choose(d, "profile", mode)
            self.assertTrue(d.slit_info.isVisible())
            self.assertIn("像方分区中心间距", d.slit_info.text())
            self.assertIn("2.5 ÷ 5 = 0.5 mm", d.slit_info.text())
            self.assertIn("-1、-0.5、0、+0.5、+1", d.slit_info.text())
        with patch.object(d.map_panel, "set_data", wraps=d.map_panel.set_data) as sync:
            d.inputs["slit"].setValue(4.)
            d.inputs["sag"].setValue(.75)
            d.inputs["samples"].setValue(4)
            sync.assert_called_with(d.map_panel.rows, 4., .75, False, column=None)
        info = d.slit_info.text()
        self.assertIn("4 ÷ 4 = 1 mm", info)
        self.assertIn("-1.5、-0.5、+0.5、+1.5", info)
        self.choose(d, "sub", 6)
        self.assertEqual(d.slit_info.text(), info)
        self.assertIn("4 点", d.weights_hint.text())
        self.assertIn("不改变分区", d.inputs["sub"].toolTip())
        d.inputs["samples"].setValue(1)
        self.assertIn("单分区宽度", d.slit_info.text())
        self.assertTrue(d.slit_info.text().endswith(" 0"))
        d.inputs["slit"].setValue(.2)
        d.inputs["samples"].setValue(41)
        self.app.processEvents()
        self.assertIn("0.004878 mm", d.slit_info.text())
        self.assertIn("+0.092683", d.slit_info.toolTip())
        self.assertEqual(d.settings.currentWidget().horizontalScrollBar().maximum(), 0)
        self.assertLess(d.inputs["weights"].geometry().bottom(), d.weights_hint.y())

    def test_load_resize_restore_and_import(self):
        original = "0\n1.2345678912345\n2"
        d = self.editor(profile="custom", samples=3, weights=original)
        w = d.inputs["weights"]
        self.assertEqual(w.toPlainText(), original)
        for n in (1, 7, 3):
            d.inputs["samples"].setValue(n)
            expected = slit_profile.resample_weights([0, 1.2345678912345, 2], n)
            self.assertEqual(slit_profile.parse_weights(w.toPlainText(), n), expected)
        self.assertEqual(w.toPlainText(), original)
        self.set_map(d, independent_rows())
        d.kind.setCurrentIndex(d.kind.findData("slit"))
        data = dict(profile="custom", samples=2, weights="0.1,0.9")
        with patch("litho.scanning.wafer_inputs.load_slit", return_value=data):
            self.assertTrue(d.load_file("slit.csv"))
        self.assertFalse(d.map_panel.map_on)
        self.assertEqual(d.map_panel.rows, [[.1]*13, [.9]*13])
        self.assertEqual(w.toPlainText(), data["weights"])
        self.assertIn("2 点", d.weights_hint.text())
        self.assertIn("1.25 mm", d.slit_info.text())
        self.assertEqual(self.editor(**d.scan_params()).scan_params(), d.scan_params())

    def test_invalid_draft_cannot_run_or_save_and_can_be_repaired(self):
        d = self.editor(profile="custom", samples=3, weights="")
        w = d.inputs["weights"]
        with patch("litho.ui.scanning.scan_ui._plan") as plan, patch.object(d, "_start") as start:
            for text in ("", "1,2", "1,,3", "0 0 0", "1 -2 3", "1 nan 3", "1 inf 3", "1 x 3"):
                with self.subTest(text=text):
                    w.setPlainText(text)
                    self.assertEqual(w.toPlainText(), text)
                    self.assertTrue(d.weights_error.isVisible())
                    self.assertEqual(d.map_panel.rows, [])
                    self.assertFalse(d.calculate())
                    d.save()
                    self.assertFalse(d.pending_save)
                    self.assertIn(d.weights_error.text(), d.summary.text())
                    self.assertIsNone(d.result_config)
            plan.assert_not_called()
            start.assert_not_called()
        self.choose(d, "profile", "gauss")
        self.assertTrue(d.weights_error.isHidden())
        self.assertTrue(d.calculate(), d.summary.text())
        self.choose(d, "profile", "custom")
        self.assertIsNone(d.result)
        self.assertFalse(any(b.isEnabled() for b in d.exports))
        self.assertEqual(w.toPlainText(), "1 x 3")
        w.setPlainText("1 2 3 4")
        d.inputs["samples"].setValue(4)
        self.assertEqual(w.toPlainText(), "1 2 3 4")
        self.assertTrue(d.weights_error.isHidden())
        d._busy(True)
        self.assertFalse(w.isEnabled() or d.map_panel.isEnabled())
        d._busy(False)
        self.assertTrue(w.isEnabled() and d.map_panel.isEnabled())

    def test_active_map_label_tracks_the_selected_profile_without_changing_codes(self):
        d = self.editor(profile="gauss", samples=3, weights="1 2 3", slit_map_on=True, slit_map=independent_rows())
        box = d.inputs["profile"]
        names = [name for _, name in scan_ui.CHOICES["profile"]]
        for mode in ("gauss", "custom", "trap", "flat"):
            self.choose(d, "profile", mode)
            self.assertFalse(box.isEnabled())
            self.assertEqual(box.currentText(), "逐点光强")
            self.assertEqual(box.currentData(), mode)
            self.assertEqual(d.scan_params()["profile"], mode)
            expected = names.copy()
            expected[box.currentIndex()] = "逐点光强"
            self.assertEqual([box.itemText(i) for i in range(box.count())], expected)
        self.set_map(d, [])
        self.assertEqual(box.currentText(), "均匀")
        self.assertTrue(box.isEnabled())
        self.assertEqual([box.itemText(i) for i in range(box.count())], names)
        self.choose(d, "profile", "custom")
        self.assertEqual(box.currentText(), "自定义")
        self.assertEqual(d.inputs["weights"].toPlainText(), "1 2 3")

    def test_edit_65_points_cancel_apply_and_reset(self):
        d = self.editor(profile="custom", weights="0 1 2 3 4")
        panel = d.map_panel
        self.assertIsNone(panel.column)
        self.assertEqual(panel.rows, [[v]*13 for v in range(5)])
        original = d.scan_params()

        def edit(action):
            def interact():
                dialog = self.app.activeModalWidget()
                try:
                    if action == "reset":
                        dialog.reset_button.click()
                    else:
                        dialog.table.item(4, 12).setText("9")
                    if action != "cancel":
                        dialog.apply_button.click()
                finally:
                    if dialog.isVisible():
                        dialog.reject()

            QTimer.singleShot(0, interact)
            panel.edit_button.click()
            self.app.processEvents()

        edit("cancel")
        self.assertEqual(d.scan_params(), original)
        edit("apply")
        saved = d.scan_params()
        self.assertTrue(saved["slit_map_on"])
        self.assertEqual(saved["slit_map"][4][12], 9.)
        self.assertEqual(saved["slit_map"][4][11], 4.)
        self.assertEqual(saved["weights"], original["weights"])
        self.assertFalse(d.inputs["profile"].isEnabled())
        self.assertEqual(d.inputs["profile"].currentText(), "逐点光强")
        edit("reset")
        self.assertEqual(d.inputs["profile"].currentText(), "自定义")
        self.assertEqual(d.scan_params(), original)
        self.assertEqual(panel.rows, [[v]*13 for v in range(5)])

    def test_map_edit_load_resize_clear_preserves_shared_draft(self):
        d = self.editor(profile="custom", samples=3, weights="1 2 3")
        rows = independent_rows()
        self.set_map(d, rows)
        params = d.scan_params()
        self.assertTrue(params["slit_map_on"])
        self.assertEqual(params["slit_map"], rows)
        params["slit_map"][0][0] = 100.
        self.assertEqual(d.scan_params()["slit_map"], rows)
        d = self.editor(profile="custom", samples=3, weights="1 2 3", slit_map_on=True, slit_map=rows)
        self.assertFalse(d.inputs["profile"].isEnabled())
        self.assertFalse(d.inputs["weights"].isEnabled())
        self.assertTrue(d.inputs["weights"].isHidden() and d.weights_hint.isHidden())
        for n in (5, 1, 3):
            d.inputs["samples"].setValue(n)
            self.assertEqual(d.map_panel.rows, slit_profile.resize_map(rows, n))
            self.assertEqual(d.scan_params()["slit_map"], d.map_panel.rows)
        self.assertEqual(rows, independent_rows())
        self.set_map(d, [])
        self.assertTrue(d.inputs["profile"].isEnabled())
        self.assertEqual(d.inputs["profile"].currentData(), "custom")
        self.assertTrue(d.inputs["weights"].isVisible())
        self.assertEqual(d.inputs["weights"].toPlainText(), "1 2 3")
        self.assertEqual(d.map_panel.rows, [[v]*13 for v in (1, 2, 3)])
        self.assertFalse(d.scan_params()["slit_map_on"])
        self.assertEqual(d.scan_params()["slit_map"], [])

    def test_map_resize_save_reload_and_restore_shared(self):
        for text in ("1 3 2", "1 ??? 2"):
            with self.subTest(text=text):
                d = self.editor(profile="custom", samples=3, weights=text,
                                slit_map_on=True, slit_map=independent_rows())
                d.inputs["samples"].setValue(5)
                saved = d.scan_params()
                d.inputs["samples"].setValue(3)
                self.assertEqual(d.scan_params()["weights"], text)
                d = self.editor(**saved)
                self.assertEqual(d.inputs["profile"].currentText(), "逐点光强")
                self.assertEqual(d.map_panel.rows, slit_profile.resize_map(independent_rows(), 5))
                self.assertTrue(d.weights_error.isHidden())
                self.set_map(d, [])
                self.assertEqual(d.inputs["profile"].currentText(), "自定义")
                if "?" in text:
                    self.assertEqual(d.inputs["weights"].toPlainText(), text)
                    self.assertTrue(d.weights_error.isVisible())
                else:
                    expected = slit_profile.resample_weights([1, 3, 2], 5)
                    self.assertEqual(d.map_panel.rows, [[v]*13 for v in expected])
                    self.assertTrue(d.weights_error.isHidden())

    def test_invalid_map_switch_can_be_reset(self):
        for value in (None, "false", 1):
            with self.subTest(value=value):
                d = self.editor(profile="gauss", samples=3, slit_map_on=value, slit_map=independent_rows())
                self.assertTrue(d.weights_error.isVisible())
                self.assertEqual(d.map_panel.rows, [])
                self.assertFalse(d.calculate())
                d.restore_shared.click()
                self.assertIs(d.scan_params()["slit_map_on"], False)
                self.assertEqual(d.inputs["profile"].currentText(), "高斯")
                self.assertTrue(d.weights_error.isHidden())

    def test_invalid_map_does_not_preview_or_replace_shared_values(self):
        dark = independent_rows()
        dark[0][0] = 0
        for rows in ([], [[1, 2]], dark):
            d = self.editor(profile="flat", samples=3, slit_map_on=True, slit_map=rows)
            self.assertFalse(d.calculate())
            self.assertTrue(d.weights_error.isVisible())
            self.assertEqual(d.map_panel.rows, [])
            self.assertTrue(d.restore_shared.isVisible())
            d.restore_shared.click()
            self.assertTrue(d.restore_shared.isHidden())
            self.assertTrue(d.weights_error.isHidden())
            self.assertEqual(d.map_panel.rows, [[1.]*13]*3)

    def test_shared_summary_counts_and_stale_result(self):
        d = self.editor(profile="custom", samples=3, sub=3, weights="0；1\n2")
        d.summary.setMaximumHeight(70)
        self.assertTrue(d.calculate(), d.summary.text())
        self.app.processEvents()
        self.assertIn("3 分区 × 3 子采样 = 9 点（6 点有光）", d.summary.text())
        self.assertLessEqual(d.summary.heightForWidth(d.summary.width()), d.summary.height())
        d.inputs["weights"].setPlainText("1 1 2")
        self.assertIsNone(d.result)
        self.assertTrue(d.calculate(), d.summary.text())
        self.assertNotIn("点有光", d.summary.text())
        self.set_map(d, independent_rows())
        self.assertIsNone(d.result)

    def test_column_weights_time_curve_and_summary(self):
        rows = independent_rows()
        d = self.editor(profile="custom", weights="未完成", samples=3, sub=3, slit_map_on=True, slit_map=rows)
        self.assertTrue(d.calculate(), d.summary.text())
        r = d.result
        self.assertEqual(d.tabs.tabText(1), "单点曝光")
        self.assertIn("3 分区 × 3 子采样 = 9 点", d.summary.text())
        self.assertIn("每列 3～9 点有光", d.summary.text())
        self.assertEqual(r["weights_by_x"].shape, (17, 9))
        d.tabs.setCurrentIndex(1)
        for k in (0, 8, 16):
            d.point = (32, k)
            d.draw()
            axis = d.canvas.figure.axes[-1]
            segments = np.asarray(axis.collections[0].get_segments())
            np.testing.assert_allclose(segments[:, 1, 0], r["time"][0, 32, k])
            np.testing.assert_allclose(segments[:, 1, 1], r["weights_by_x"][k])
            self.assertAlmostEqual(axis.get_ylim()[1], 1.4*r["weights_by_x"][k].max())
        self.set_map(d, [])
        self.assertEqual(d.inputs["weights"].toPlainText(), "未完成")
        self.assertFalse(d.calculate())


if __name__ == "__main__":
    unittest.main()
