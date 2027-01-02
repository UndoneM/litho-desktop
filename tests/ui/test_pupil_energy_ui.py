"""离屏测试瞳面能量窗口。只用照明快览与合成报告，不启动成像或 Worker。"""
import csv
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from PySide6.QtTest import QTest

from litho.ui.imaging import pupil_energy_ui as ui


def _report(source_only=False):
    axis = np.linspace(-1., 1., 5)
    source = np.zeros((5, 5))
    source[3, 1], source[2, 2], source[1, 3] = .625, .25, .125
    r = dict(axis=axis, source=source, source_power=1., origin="preview",
             notes=["测试提示 <保留原文>"])
    if not source_only:
        r.update(entrance=source[::-1, ::-1] / 3, entrance_power=1/3,
                 exit=np.zeros_like(source), exit_power=0., mean_image=0., origin="exposure")
    for value in r.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    return r


def _hover(card, pos):
    # WA_DontShowOnScreen 的窗口不会收到系统光标移动，直接投递 Qt 事件。
    event = G.QMouseEvent(C.QEvent.MouseMove, C.QPointF(pos), C.QPointF(card.mapToGlobal(pos)),
                          C.Qt.NoButton, C.Qt.NoButton, C.Qt.NoModifier)
    W.QApplication.sendEvent(card, event)


class PupilEnergyUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def dialog(self, report, preview=False, *, tab=1, **params):
        c = dict(na=.33, wavelength=13.5, source="ring")
        c.update(params)
        d = ui.PupilEnergyDialog(None, c, report, preview=preview)
        self.assertEqual(d.tabs.currentIndex(), 0)
        d.tabs.setCurrentIndex(tab)
        self.addCleanup(d.deleteLater)
        self.addCleanup(d.close)
        d.setAttribute(C.Qt.WA_DontShowOnScreen)
        d.resize(1024, 680)
        d.show()
        self.app.processEvents()
        return d

    def test_preview_draft_and_exposure_are_distinct(self):
        fast = self.dialog(_report(True), preview=True)
        self.assertIn("快速预览", fast.mode)
        self.assertTrue(fast.view.isHidden())
        self.assertTrue(fast.common.isHidden())
        self.assertTrue(fast.run.isVisible())
        self.assertEqual(len(fast.cards), 1)
        draft = self.dialog(_report(), preview=True)
        self.assertIn("草稿", draft.mode)
        self.assertTrue(draft.run.isHidden())  # 三图均已完成，无需重复求解
        d = self.dialog(_report())
        self.assertIn("曝光", d.mode)
        self.assertIn("空中像均值 0", d.context)
        self.assertTrue(d.run.isHidden())
        self.assertEqual(d.view.count(), 4)
        d.help.click()
        self.assertTrue(d.guide.isVisible())
        for text in ("测试提示 <保留原文>", "全亮场", "功率重心", "右半功率", "上半功率", "−60"):
            self.assertIn(text, d.guide.toPlainText())
        d.help.click()
        self.assertTrue(d.area.isVisible())
        self.assertIn("精算", self.dialog(dict(_report(), origin="calculate")).mode)

    def test_centroid_and_balance_use_original_grid_and_split_axis(self):
        r = _report()
        d = self.dialog(r)
        source, entrance, dark = d.cards
        np.testing.assert_allclose(source.stats, (-.25, .25, -.5, .5))
        np.testing.assert_allclose(entrance.stats, (.25, -.25, .5, -.5))
        self.assertIsNone(dark.stats)
        self.assertEqual([c.limit for c in d.cards], [.625]*3)
        d.common.click()
        d.scale.setCurrentIndex(1)
        d.grab()
        self.assertEqual([c.limit for c in d.cards], [.625, .625/3, 0.])
        self.assertFalse(source.db)
        self.assertEqual(dark.image.pixelIndex(1, 1), 0)
        self.assertEqual(source.image.pixelIndex(1, 1), 255)
        self.assertEqual(source.image.pixelIndex(3, 3), 51)
        d.view.setCurrentIndex(2)
        self.assertEqual(d.visible_cards, [entrance])
        d.common.click()
        self.assertEqual(entrance.limit, .625)
        self.assertIs(entrance.data, r["entrance"])
        d.view.setCurrentIndex(0)
        self.assertEqual(d.visible_cards, d.cards)
        self.assertEqual(r["source"][3, 1], .625)

    def test_hover_positive_y_is_up_and_clears_on_switch(self):
        d = self.dialog(_report())
        card = d.cards[0]
        card.grab()
        box = card.box
        pos = box.topLeft() + C.QPoint(round(.3*box.width()), round(.3*box.height()))
        _hover(card, pos)
        for text in ("照明瞳", "X -0.5", "Y +0.5", "单格功率 0.625", "62.5000%"):
            self.assertIn(text, d.readout.text())
        d.view.setCurrentIndex(3)
        self.assertNotIn("0.625", d.readout.text())
        dark = d.cards[-1]
        self.app.processEvents()
        dark.grab()
        _hover(dark, dark.box.center())
        self.assertIn("占本图 —", d.readout.text())
        _hover(dark, C.QPoint(10, 10))
        self.assertEqual(d.readout.text(), ui._HINT)

    def test_shrunk_sparse_point_uses_true_peak_coordinate(self):
        from litho.imaging.pupil_energy import source_preview

        r = source_preview(dict(source="custom", source_points=[[-.5, .5, 1.]]))
        axis, source = r["axis"], r["source"]
        d = self.dialog(r, preview=True)
        self.assertIn("1 个光源点", d.context)
        d.resize(500, 520)
        self.app.processEvents()
        card = d.cards[0]
        card.grab()
        self.assertLess(card.box.width(), len(axis))
        peak = np.unravel_index(source.argmax(), source.shape)
        i, j = np.searchsorted(card.edges, peak[::-1], side="right") - 1
        pos = C.QPoint(i+1, card.box.height()-1-j)
        self.assertEqual(card.image.pixelIndex(pos), 255)
        _hover(card, card.box.topLeft()+pos)
        self.assertIn("X -0.5", d.readout.text())
        self.assertIn("Y +0.5", d.readout.text())
        self.assertIn("单格功率 1", d.readout.text())
        self.assertEqual(source.sum(), 1.)

    def test_db_and_linear_bars_share_the_same_reference(self):
        r = _report()
        r.update(entrance=r["source"]*.001, entrance_power=.001)
        d = self.dialog(r)
        card = d.cards[1]
        card.grab()
        self.assertTrue(card.db)
        self.assertEqual(card.limit, d.cards[0].peak)
        self.assertAlmostEqual(10*math.log10(card.peak/card.limit), -30.)
        self.assertAlmostEqual(card.image.pixelIndex(1, 1), 127.5, delta=.5)
        d.scale.setCurrentIndex(1)
        card.grab()
        self.assertEqual(card.image.pixelIndex(1, 1), 0)
        self.assertEqual(card.limit, d.cards[0].peak)
        d.common.click()
        card.grab()
        self.assertEqual(card.image.pixelIndex(1, 1), 255)

    def test_small_screen_and_restored_three_columns(self):
        d = self.dialog(_report(), preview=True)
        d.resize(560, 390)
        self.app.processEvents()
        self.assertEqual(d.size(), C.QSize(560, 390))
        self.assertGreater(d.area.verticalScrollBar().maximum(), 0)
        self.assertEqual(d.area.horizontalScrollBar().maximum(), 0)
        self.assertTrue(d.run.isHidden())
        for b in (d.png, d.csv, d.dismiss, d.help):
            self.assertTrue(b.isVisible())
            self.assertTrue(d.rect().contains(b.geometry()))
            self.assertFalse(d.pages.geometry().intersects(b.geometry()))
        self.assertGreater(d.cards[-1].y(), d.cards[0].y())
        d.area.verticalScrollBar().setValue(500)
        d.common.click()
        self.assertEqual(d.area.verticalScrollBar().value(), 500)
        d.view.setCurrentIndex(1)
        self.app.processEvents()
        self.assertEqual(d.area.verticalScrollBar().value(), 0)
        d.resize(784, 580)
        d.view.setCurrentIndex(0)
        self.app.processEvents()
        self.assertEqual(d.area.horizontalScrollBar().maximum(), 0)
        d.resize(1024, 680)
        self.app.processEvents()
        self.assertGreater(d.cards[-1].x(), d.cards[0].x())
        self.assertEqual(d.area.verticalScrollBar().maximum(), 0)

    def test_png_selected_view_and_csv_all_raw_planes(self):
        r = _report()
        d = self.dialog(r)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "瞳图"
            with patch.object(W.QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                d.png.click()
                wide = G.QImage(str(path.with_suffix(".png")))
                self.assertFalse(wide.isNull())
                d.view.setCurrentIndex(3)
                d.png.click()
                single = G.QImage(str(path.with_suffix(".png")))
                self.assertGreater(wide.width(), single.width()*2)
                self.assertEqual(wide.height(), single.height())
                d.csv.click()
            with path.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 25)
            self.assertEqual((rows[0]["x"], rows[0]["y"]), ("-1", "-1"))
            self.assertEqual((rows[16]["x"], rows[16]["y"]), ("-0.5", "0.5"))
            for key in ("source", "entrance", "exit"):
                np.testing.assert_array_equal([float(row[key]) for row in rows], r[key].ravel())
            fast = self.dialog(_report(True), preview=True)
            with patch.object(W.QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                fast.csv.click()
            header = path.with_suffix(".csv").read_text(encoding="utf-8-sig").splitlines()[0]
            self.assertEqual(header, "x,y,source")

    def test_density_shows_same_integral_with_different_widths(self):
        from litho.imaging.pupil_energy import source_preview
        r = source_preview(dict(source="custom", source_points=[[-.5, .25, 2], [0, -1., 1]]))
        d = self.dialog(r, preview=True, tab=0)
        card, = d.cards
        peak = card.peak
        base = card.stats
        self.assertEqual(card.sigma, .035)
        self.assertAlmostEqual(card.values.sum()/256**2, 1.)
        d.blur.setCurrentIndex(2)
        self.assertLess(card.peak, peak)
        self.assertAlmostEqual(card.values.sum()/256**2, 1.)
        self.assertEqual(base, card.stats)
        card.grab()
        _hover(card, card.box.center())
        self.assertIn("密度", d.readout.text())
        d.tabs.setCurrentIndex(1)
        self.assertIs(card.values, r["source"])
        self.assertIsNone(card.sigma)
        self.assertEqual(card.stats, base)
        self.assertEqual(card.limit, float(r["source"].max()))
        d.tabs.setCurrentIndex(0)
        self.assertEqual(card.sigma, .065)
        self.assertIsNot(card.values, r["source"])

    def test_apodization_is_accessible_before_exposure_and_does_not_need_light(self):
        d = self.dialog(_report(True), preview=True, tab=2)
        self.assertTrue(d.run.isVisible())
        self.assertTrue(d.scale.isHidden())
        self.assertTrue(d.blur.isHidden())
        self.assertTrue(d.part.isHidden())
        self.assertEqual(d.visible_cards, d.apo_cards)
        intensity, amplitude = d.apo_cards
        self.assertAlmostEqual(amplitude.minimum, .95)
        self.assertAlmostEqual(intensity.floor, .9025)
        self.assertEqual(intensity.values[2, 2], 1.)
        intensity.grab()
        _hover(intensity, intensity.box.center())
        self.assertIn("强度 100.0000%", d.readout.text())
        _hover(intensity, intensity.box.topLeft())
        self.assertEqual(d.readout.text(), ui._APO_HINT)
        d.absolute.click()
        self.assertEqual(intensity.floor, 0.)
        self.assertEqual(intensity.limit, 1.)
        self.assertFalse(d._png().isNull())
        d.tabs.setCurrentIndex(0)
        self.assertEqual(d.visible_cards, d.cards)

    def test_measured_analytic_product_does_not_change_raw_exports(self):
        r = _report()
        d = self.dialog(r, tab=2, apo_edge=.8, pupil_map=[[.3,.3],[.7,.7]])
        self.assertTrue(d.part.isVisible())
        intensity, amplitude = d.apo_cards
        self.assertAlmostEqual(intensity.values[-1, 2], (.8*.7)**2)
        self.assertAlmostEqual(amplitude.values[0, 2], .8*.3)
        for part, edge in (("analytic", .8), ("pupil", .7), ("intensity", .8*.7)):
            d.part.setCurrentIndex(d.part.findData(part))
            self.assertAlmostEqual(intensity.values[-1,2], edge**2)
            self.assertAlmostEqual(amplitude.values[-1,2], edge)
        output = C.QBuffer()
        output.open(C.QIODevice.WriteOnly)
        d._csv(output)
        rows = list(csv.DictReader(bytes(output.data()).decode("utf-8-sig").splitlines()))
        self.assertAlmostEqual(float(rows[22]["amplitude"]), .56)
        self.assertAlmostEqual(float(rows[22]["intensity"]), .56**2)
        d.tabs.setCurrentIndex(0)
        self.assertIs(d.cards[0].data, r["source"])
        self.assertTrue(d.common.isVisible())
        self.assertEqual(d.visible_cards, d.cards)
        d.resize(560, 390)
        for tab in (0, 1, 2):
            d.tabs.setCurrentIndex(tab)
            self.app.processEvents()
            self.assertEqual(d.area.horizontalScrollBar().maximum(), 0)

    def test_export_cancel_and_failure_keep_window_open(self):
        d = self.dialog(_report(), preview=True)
        with tempfile.TemporaryDirectory() as folder, patch.object(W.QMessageBox, "warning") as warning:
            with patch.object(W.QFileDialog, "getSaveFileName", return_value=("", "")):
                d.png.click()
            warning.assert_not_called()
            missing = str(Path(folder) / "missing" / "export.csv")
            with patch.object(W.QFileDialog, "getSaveFileName", return_value=(missing, "")):
                d.csv.click()
            warning.assert_called_once()
            self.assertTrue(d.isVisible())
            self.assertFalse(Path(missing).exists())

    def test_modal_return_only_for_explicit_request(self):
        def press_return_then_close():
            dialog = self.app.activeModalWidget()
            QTest.keyClick(dialog, C.Qt.Key_Return)
            dialog.close()

        for action, expected in ((press_return_then_close, False),
                                 (lambda: self.app.activeModalWidget().dismiss.click(), False),
                                 (lambda: self.app.activeModalWidget().run.click(), True)):
            C.QTimer.singleShot(0, action)
            self.assertIs(ui.show(None, {}, _report(True), preview=True), expected)
        C.QTimer.singleShot(0, lambda: self.app.activeModalWidget().accept())
        self.assertIs(ui.show(None, {}, _report(), preview=True), False)
        C.QTimer.singleShot(0, lambda: self.app.activeModalWidget().reject())
        self.assertIs(ui.show(None, {}, _report()), False)


if __name__ == "__main__":
    unittest.main()
