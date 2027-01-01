"""波像差编辑器的狭缝光强、像方坐标和逐列积分。PYTHONPATH=.deps，Qt 离屏运行。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt, QTimer
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton

import litho.core.config as config
import litho.imaging.slit_profile as slit
import litho.ui.imaging.wave_ui as ui
import litho.imaging.zernike as z


class WaveProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        warning = patch.object(QMessageBox, "warning")
        self.warning = warning.start()
        self.addCleanup(warning.stop)
        self.addCleanup(self.warning.assert_not_called)
        self.addCleanup(QApplication.sendPostedEvents, None, QEvent.DeferredDelete)

    def editor(self, **c):
        dialog = ui.Editor(None, c)
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        return dialog

    def select(self, dialog, profile):
        dialog.profile.setCurrentIndex(dialog.profile.findData(profile))

    def test_main_entry_accept_and_cancel(self):
        import main
        window = main.Window()
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        button = next(b for b in window.settings.findChildren(QPushButton) if b.text() == "波像差 Z64")

        def edit(accept):
            d = self.app.activeModalWidget()
            try:
                self.select(d, "custom")
                d.slit.text.setPlainText("1 2 3 4 5" if accept else "5 4 3 2 1")
                if accept:
                    d.save()
            finally:
                if d.isVisible():
                    d.reject()

        with patch.object(window, "error") as error:
            for accept in (True, False):
                QTimer.singleShot(0, lambda accept=accept: edit(accept))
                button.click()
                error.assert_not_called()
                c = window.settings.get()
                self.assertEqual(c["profile"], "custom")
                self.assertEqual(c["weights"], [1, 2, 3, 4, 5])

    def test_visible_input_and_preset_seed(self):
        d = self.editor()
        d.show()
        self.app.processEvents()
        self.assertFalse(d.slit.text.isVisible())
        self.select(d, "trap")
        d.table.scrollToBottom()
        self.select(d, "custom")
        self.app.processEvents()
        self.assertTrue(d.slit.text.isVisible() and d.slit.text.isEnabled())
        self.assertLess(d.slit.geometry().bottom(), d.table.geometry().top())
        for label in ("−Y", "+Y", "5 点", "自动归一化"):
            self.assertIn(label, d.slit.title.text())
        np.testing.assert_allclose(d.config()["weights"], slit.preset_weights("trap", 5))
        d.slit.text.setPlainText("0\t1，2\n3 4")
        self.assertEqual(d.config()["weights"], [0, 1, 2, 3, 4])
        np.testing.assert_allclose(d.slit.plot.fractions, [0, .1, .2, .3, .4])
        self.assertFalse(d.table.item(0, 1).flags() & Qt.ItemIsEditable)
        self.assertEqual(d.table.item(0, 5).text(), "40.000%")
        d.table.item(1, 0).setText("1")
        d.table.item(64, 5).setText("2")
        d.save()
        self.assertEqual(d.result_config["coeff"][0], 1)
        self.assertEqual(d.result_config["field_coeff"][4][-1], 2)
        np.testing.assert_allclose([w for _, w, _ in z.fields(d.result_config)], [0, .1, .2, .3, .4])

    def test_presets_do_not_invent_or_overwrite_samples(self):
        d = self.editor(**config.defaults())
        d.save()
        self.assertEqual(d.result_config["weights"], [])
        values = [0., .12345678912345678, 8., 0., 5.]
        d = self.editor(profile="custom", weights=values)
        for profile in ("flat", "gauss", "trap"):
            self.select(d, profile)
            self.assertEqual(d.config()["weights"], values)
            self.assertTrue(d.slit.isHidden())
        d.count.setValue(3)
        d.save()
        self.assertEqual(d.result_config["weights"], values)
        reopened = self.editor(**d.result_config)
        self.select(reopened, "custom")
        np.testing.assert_allclose(reopened.config()["weights"], slit.resample_weights(values, 3))
        reopened.count.setValue(5)
        self.assertEqual(reopened.config()["weights"], values)

    def test_sparse_samples_and_field_edits_survive_round_trip(self):
        d = self.editor(profile="flat")
        self.select(d, "custom")
        d.slit.text.setPlainText("0 0 7 0 0")
        d.table.item(64, 3).setText("0.02")
        d.count.setValue(2)
        self.assertIn("2 点", d.slit.title.text())
        self.assertGreater(sum(d.config()["weights"]), 0)
        d.count.setValue(1)
        self.assertIn("Y = 0 mm", d.spacing.text())
        d.count.setValue(5)
        self.assertEqual(d.config()["weights"], [0, 0, 7, 0, 0])
        self.assertEqual(d.config()["field_coeff"][2][-1], .02)
        d.slit.text.setPlainText("1 4 2")
        d.count.setValue(3)
        d.count.setValue(4)
        d.count.setValue(3)
        self.assertEqual(d.config()["weights"], [1, 4, 2])

    def test_invalid_draft_is_inline_and_does_not_replace_last_valid_data(self):
        d = self.editor(profile="custom", weights=[])
        self.assertTrue(d.slit.error)
        d.slit.text.setPlainText("1 2 3 4 5")
        for value in ("1 2", "1 2 -1 4 5", "0 0 0 0 0", "1 2 nan 4 5", ""):
            with self.subTest(value=value):
                d.slit.text.setPlainText(value)
                self.assertTrue(d.slit.error)
                self.assertEqual(d.table.item(0, 2).text(), "—")
                with self.assertRaisesRegex(ValueError, "光强"):
                    d.save()
        d.pick.setCurrentIndex(0)
        d.tabs.setCurrentIndex(2)
        d.tabs.setCurrentIndex(0)
        self.assertIsNone(d.result_config)
        self.select(d, "flat")
        self.assertEqual(d.config()["weights"], [1, 2, 3, 4, 5])
        self.select(d, "custom")
        self.assertEqual(d.config()["weights"], [1, 2, 3, 4, 5])

    def test_scan_off_keeps_draft_and_arc_uses_full_grid(self):
        d = self.editor(profile="custom", weights=[0, 0, 7, 0, 0])
        d.table.item(64, 3).setText(".05")
        d.scan.setChecked(False)
        d.count.setValue(2)
        self.assertFalse(d.slit.text.isEnabled())
        self.assertEqual(d.config()["weights"], [0, 0, 7, 0, 0])
        self.assertEqual(len(z.fields(d.config())), 1)
        d.tabs.setCurrentIndex(2)
        self.assertIn("全弧加权 RMS", d.arc_stats.text())
        d.clear_coeff()
        d.count.setValue(5)
        d.scan.setChecked(True)
        self.assertEqual(d.config()["weights"], [0, 0, 7, 0, 0])
        np.testing.assert_array_equal(d.config()["field_coeff"], np.zeros((5, 64)))

    def test_field_coordinates_and_preview(self):
        d = self.editor()
        self.assertIn("2.5 mm", d.spacing.text())
        self.assertIn("点距 0.5 mm", d.spacing.text())
        for i, offset in enumerate(("-1", "-0.5", "0", "+0.5", "+1")):
            header = d.table.horizontalHeaderItem(i+1)
            self.assertIn(offset+" mm", header.text())
            self.assertIn(offset+" mm", d.pick.itemText(i))
            self.assertNotIn("H=", d.pick.itemText(i))
            self.assertEqual(header.toolTip(), d.pick.itemData(i, Qt.ToolTipRole))
        d.pick.setCurrentIndex(4)
        self.assertIn("+1 mm", d.stats.text())
        self.assertIn("H=+0.8", d.pick.toolTip())
        self.assertIn("H=+0.8", d.plot.toolTip())
        d = self.editor(slit_width=4., profile="custom", weights=[1]*5)
        d.pick.setCurrentIndex(0)
        self.assertIn("-1.6 mm", d.stats.text())
        self.assertIn("点距 0.8 mm", d.spacing.text())
        plot = d.slit.plot
        pos = QPointF(1., 1.)
        QApplication.sendEvent(plot, QMouseEvent(QEvent.MouseMove, pos, pos, Qt.NoButton, Qt.NoButton, Qt.NoModifier))
        self.assertIn("-1.6 mm", plot.toolTip())
        np.testing.assert_allclose([h for h, _, _ in z.fields(d.config())], [-.8, -.4, 0, .4, .8])

    def test_dense_fields_fit_and_row_indices_are_stable(self):
        d = self.editor(slit_width=.2, profile="custom", weights=[1, 2, 3])
        d.resize(1030, 660)
        d.show()
        d.count.setValue(258)
        self.app.processEvents()
        self.assertEqual(d.count.value(), 257)
        self.assertEqual((d.table.rowCount(), d.table.columnCount()), (65, 258))
        self.assertTrue(d.table.verticalHeaderItem(64).text().startswith("Z64 "))
        header = d.table.horizontalHeader()
        self.assertTrue(all(header.sectionSize(i) >= header.sectionSizeHint(i) for i in range(1, 258)))
        self.assertGreaterEqual(d.pick.width(), d.pick.minimumSizeHint().width())
        self.assertGreater(d.table.viewport().height(), 0)
        self.assertTrue(d.slit.text.isVisible())
        self.assertEqual(len(config.validate(d.config())["weights"]), 257)

    def test_two_dimensional_column_is_read_only_and_preserves_1d(self):
        raw = np.ones((3, 13))
        raw[:, 10] = [0, 9, 3]
        c = dict(scan_count=3, slit_map_on=True, slit_column=11, slit_map=raw.tolist(),
                 profile="custom", weights=[9, 0, 0, 0, 1])
        before = deepcopy(c)
        d = self.editor(**c)
        self.assertFalse(d.count.isEnabled() or d.profile.isEnabled() or d.slit.text.isEnabled())
        self.assertIn("在主界面编辑二维光强", d.slit.note.text())
        self.assertIn("第 11 列", d.slit.title.text())
        self.assertIn("X = 8 mm", d.slit.title.text())
        self.assertEqual(d.table.item(0, 2).text(), "75.000%")
        np.testing.assert_allclose(d.slit.plot.fractions, [0, .75, .25])
        d.count.setValue(4)
        self.assertEqual(d.count.value(), 3)
        d.clear_coeff()
        d.save()
        for key in c:
            self.assertEqual(d.result_config[key], before[key])
        d.result_config["slit_map"][0][0] = 17
        self.assertEqual(c, before)

    def test_inactive_map_remains_loadable_when_changing_count(self):
        raw = np.arange(39.).reshape(3, 13).tolist()
        d = self.editor(scan_count=3, slit_map_on=False, slit_map=raw)
        d.count.setValue(2)
        self.assertEqual(config.validate(d.config())["slit_map"], slit.resize_map(raw, 2))
        d.count.setValue(3)
        self.assertEqual(d.config()["slit_map"], raw)

    def test_arc_fit_and_rms_use_each_columns_own_distribution(self):
        raw = np.arange(1., 40.).reshape(3, 13)
        raw[:, 0] = [1000, 0, 0]
        weights = raw / raw.sum(axis=0)
        delta = np.zeros((3, 13, 64))
        delta[:, :, 0] = 10  # 活塞不计入 RMS
        delta[:, :, 1] = np.arange(39.).reshape(3, 13)/100
        d = self.editor(scan_count=3, slit_width=6., slit_map_on=True, slit_column=1,
                        slit_map=raw.tolist(), arc_delta=delta.tolist())
        with patch.object(z, "optimize_arc", wraps=z.optimize_arc) as optimize:
            d.fit(True)
            coords, rows, actual = optimize.call_args.args
            np.testing.assert_allclose(coords, np.repeat([-2/3, 0, 2/3], 13))
            np.testing.assert_allclose(rows, delta.reshape(-1, 64))
            np.testing.assert_allclose(actual, weights.ravel())
            after = z.arc_grid(d.config(), d.controls())[-1]
            scores = [np.sqrt(np.sum(weights*np.sum(a[:, :, 1:]**2, axis=2))/13) for a in (delta, after)]
            self.assertIn("%.6g → %.6g nm" % tuple(scores), d.arc_stats.text())
            dots = d.arc.figure.axes[0].collections[0].get_offsets().reshape(3, 13, 2)
            np.testing.assert_allclose(dots[:, 6, 1], [-2, 0, 2])
            d.col.setValue(13)
            d.fit(False)
            np.testing.assert_allclose(optimize.call_args.args[2], weights[:, 12])
            self.assertEqual(d.config()["slit_column"], 1)


if __name__ == "__main__":
    unittest.main()
