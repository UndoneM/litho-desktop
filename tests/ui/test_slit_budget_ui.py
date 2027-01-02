"""离屏验证狭缝诊断，使用小型报告，不启动成像或扫焦。"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6 import QtCore as C, QtWidgets as W
from PySide6.QtTest import QTest

from litho.imaging import slit_budget
from litho.ui.imaging import slit_budget_ui as ui


def _report(optical=False, focus=0.):
    y = np.linspace(-1., 1., 5)
    weights = np.array([1., 2., 4., 2., 1.]) / 10
    xyz = np.column_stack((3+y, 4+2*y, focus-6*y))
    sigma = np.sqrt(.4)*np.array([1., 2., 6.])
    shake = np.array([.5, .5, 0.])
    zeros = np.zeros(3)

    def part(name, data, mean, sd, variance, within=(0., 0.)):
        return dict(name=name, xyz_nm=data, mean_nm=np.array(mean), sigma_nm=sd,
                    variance_nm2=np.array(variance), within_variance_nm2=np.array(within))

    jitter = part("独立运动抖动", xyz*0, zeros, shake, shake**2)
    r = dict(method="optical" if optical else "geometry", focus_nm=focus,
             y_mm=y, weights=weights, xyz_nm=xyz, best_nm=6*y,
             status=["三点抛物线插值" if optical else "满瞳近轴"]*5,
             mean_nm=np.array([3., 4., focus]), sigma_nm=sigma,
             combined_nm=np.hypot(sigma, shake), cov_nm2=np.cov(xyz.T, aweights=weights, ddof=0),
             kernel_notes=["胶扩散每轴 σ = 2 nm"], notes=["重组误差 < 0.01%" if optical else "几何估算"])
    if optical:
        drift = np.column_stack((0*y, 1-y, 0*y))
        coating = part("投影镀膜", drift, [0., 1., 0.], [0., np.sqrt(.4), 0.], [0., -.8, 0.])
        base = part("图案", xyz-drift, [3., 3., focus], np.sqrt(.4)*np.array([1., 3., 6.]),
                    [.4, 2.4, 14.4])
        r.update(parts=[base, coating, jitter], span_nm=90.5, steps=17)
    else:
        setting = part("设定焦面", xyz*0, zeros, zeros, zeros)
        base = part("公共波像差", xyz.copy(), [3., 4., 0.], sigma, sigma**2, (4., 5.))
        mode = part("Z5", xyz*0, zeros, zeros, zeros, (-.25, 3.))
        mode["coeff_nm"] = 1+y
        r.update(parts=[setting, base, jitter], modes=[mode], na=.33,
                 within_base_nm2=np.array([4., 5.]), within_rate_nm=np.zeros(2))
        setting["within_rate_nm"] = np.zeros(2)
    return r


def _record(optical=None):
    result = {"slit_budget": _report()}
    if optical is not None:
        result["slit_optical"] = optical
    return {"result": result}


class SlitBudgetUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def dialog(self, record, focus=0.):
        d = ui.SlitBudgetDialog(None, record, focus)
        self.addCleanup(d.deleteLater)
        self.addCleanup(d.close)
        d.setAttribute(C.Qt.WA_DontShowOnScreen)
        d.show()
        self.app.processEvents()
        return d

    def test_geometry_rebases_only_the_view_and_keeps_blur_separate(self):
        record = _record()
        nominal = record["result"]["slit_budget"]
        before = json.dumps(ui._json_value(nominal))
        with patch.object(slit_budget, "at_focus", wraps=slit_budget.at_focus) as rebase:
            d = self.dialog(record, -20)
        rebase.assert_called_once_with(nominal, -20.)
        self.assertEqual(json.dumps(ui._json_value(nominal)), before)
        self.assertEqual(d.method.count(), 1)
        self.assertEqual([v.text() for v in d.values], ["5 nm", "-20 nm", "1.5811 nm", "3.7947 nm"])
        self.assertEqual(d.points.item(0, 5).text(), "-14")
        self.assertEqual(d.points.item(0, 6).text(), "-6")
        self.assertEqual(d.points.item(2, 2).text(), "0.4")
        self.assertIn("场内光斑", d.spot.text())
        self.assertIn("几何总光斑", d.spot.text())
        self.assertIn(ui._num(np.sqrt(4+3.3**2)), d.spot.text())
        self.assertIn(ui._num(np.sqrt(5+3.3**2+1.85)), d.spot.text())
        self.assertIn("胶扩散每轴 σ = 2 nm", d.notes.toPlainText())
        self.assertIn("协方差矩阵", d.notes.toPlainText())
        self.assertEqual(d.parts.table.item(0, 10).text(), "+21.78")
        self.assertEqual(d.parts.table.item(2, 0).text(), "独立运动抖动")
        self.assertEqual(d.parts.table.item(2, 7).text(), "+0.25")

    def test_mode_keeps_signed_within_contribution_without_centroid_motion(self):
        d = self.dialog(_record(_report(True, 5)))
        d.tabs.setCurrentWidget(d.modes)
        self.assertIn("不含追迹", d.modes.tip.text())
        self.assertEqual(d.modes.table.item(0, 0).text(), "Z5")
        self.assertEqual(d.modes.table.item(0, 1).text(), "0")
        self.assertEqual(d.modes.table.item(0, 10).text(), "+2.75")
        d.modes.open.click()
        self.assertIs(d.tabs.currentWidget(), d.detail)
        self.assertIn("Z5", d.source.currentText())
        self.assertEqual(d.points.item(4, 3).text(), "0")
        self.assertEqual(d.points.item(4, 8).text(), "+2")
        self.assertFalse(d.points.isColumnHidden(8))
        d.tabs.setCurrentWidget(d.modes)
        d.method.setCurrentIndex(1)
        self.assertIs(d.tabs.currentWidget(), d.parts)
        self.assertTrue(d.points.isColumnHidden(8))
        self.assertFalse(d.tabs.isTabVisible(d.tabs.indexOf(d.modes)))
        self.assertNotIn("Z5", [d.source.itemText(i) for i in range(d.source.count())])

    def test_same_focus_optical_outside_sweep_and_coating_detail(self):
        optical = _report(True, 210.)
        d = self.dialog(_record(optical), 210)
        self.assertIs(d.report, optical)
        self.assertIn("图案套刻估计", d.titles[0].text())
        self.assertIn("+210 nm", d.context.text())
        self.assertIn("±90.5 nm", d.context.text())
        self.assertIn("以 0 nm 为中心", d.scan_hint.text())
        self.assertTrue(d.spot.isHidden())
        self.assertIn("投影镀膜 Y 漂移", d.coating.text())
        self.assertIn("均值 +1 nm", d.coating.text())
        self.assertIn("-0.8 nm²", d.coating.text())
        self.assertTrue(d.parts.table.isColumnHidden(10))
        for phrase in ("重组误差 < 0.01%", "中心反演", "薄掩模", "无像差", "无镀膜",
                       "标量", "互相关", "交互效应", "独立扩散核"):
            self.assertIn(phrase, d.notes.toPlainText())
        self.assertEqual(d.parts.table.item(1, 8).text(), "-0.8")
        d.parts.table.setCurrentCell(1, 2)
        d.parts.open.click()
        self.assertIn("投影镀膜", d.source.currentText())
        self.assertEqual(d.points.item(2, 4).text(), "+1")
        self.assertTrue(d.points.isColumnHidden(6))
        d.source.setCurrentIndex(0)
        self.assertFalse(d.points.isColumnHidden(6))
        self.assertEqual(d.points.item(0, 4).text(), "+2")
        self.assertEqual(d.points.item(2, 4).text(), "+4")
        d.method.setCurrentIndex(0)
        self.assertFalse(d.parts.table.isColumnHidden(10))
        self.assertEqual(d.report["focus_nm"], 210.)
        self.assertNotIn("重组误差", d.notes.toPlainText())
        self.assertTrue(d.coating.isHidden())

    def test_negative_within_and_zero_jitter_are_retained(self):
        record = _record()
        r = record["result"]["slit_budget"]
        r["modes"][0]["within_variance_nm2"] = np.array([1., -3.5])
        r["parts"][-1]["sigma_nm"] = np.zeros(3)
        r["parts"][-1]["variance_nm2"] = np.zeros(3)
        r["combined_nm"] = r["sigma_nm"].copy()
        d = self.dialog(record)
        self.assertEqual(d.modes.table.item(0, 10).text(), "-2.5")
        self.assertEqual(d.parts.table.item(2, 0).text(), "独立运动抖动")
        self.assertEqual(d.parts.table.item(2, 7).text(), "0")
        self.assertEqual(d.values[2].text(), "1.4142 nm")

    def test_different_focus_defaults_to_geometry_but_reuses_settings(self):
        d = self.dialog(_record(_report(True, -12.)), 300.)
        self.assertEqual(d.report["method"], "geometry")
        self.assertEqual((d.span.value(), d.steps.currentData()), (90.5, 17))
        d.method.setCurrentIndex(1)
        self.assertIn("历史焦面", d.context.text())
        self.assertIn("-12 nm", d.context.text())
        self.assertIn("+300 nm", d.scan_hint.text())
        self.assertEqual(d.values[1].text(), "-12 nm")
        d.method.setCurrentIndex(0)
        self.assertEqual(d.values[1].text(), "+300 nm")

    def test_unmeasurable_export_and_single_point_plot(self):
        r = _report(True)
        for key in ("mean_nm", "sigma_nm", "combined_nm"):
            r[key][0] = np.nan
        r["xyz_nm"][:, 0] = np.nan
        r["parts"][1]["variance_nm2"][0] = np.nan
        r["status"][0] = "X 方向不可辨"
        d = self.dialog(_record(r))
        self.assertEqual(d.values[0].text(), "—")
        self.assertEqual(d.values[2].text(), "—")
        self.assertEqual(d.points.item(0, 3).text(), "—")
        self.assertEqual(d.points.item(0, 7).text(), "X 方向不可辨")
        self.assertEqual(d.parts.table.item(1, 7).text(), "—")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "报告"
            with patch.object(W.QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                d.export.click()
            raw = path.with_suffix(".json").read_text(encoding="utf-8")
            self.assertNotIn("NaN", raw)
            data = json.loads(raw)
            self.assertIsNone(data["xyz_nm"][0][0])
            self.assertIsNone(data["parts"][1]["variance_nm2"][0])
            self.assertEqual(data["method"], "optical")
        d.plot.set_report(dict(r, y_mm=np.zeros(1), weights=np.ones(1),
                               xyz_nm=np.full((1, 3), np.nan)))
        self.assertFalse(d.plot.grab().isNull())
        self.assertTrue(np.isfinite(d.plot.x[0]))

    def test_small_screen_actions_remain_accessible_and_plot_selects_point(self):
        record = _record()
        record["result"]["slit_budget"]["modes"] = []
        d = self.dialog(record)
        self.assertFalse(d.modes.open.isEnabled())
        d.resize(560, 390)
        self.app.processEvents()
        self.assertLessEqual(d.width(), 560)
        self.assertLessEqual(d.height(), 390)
        for widget in (d.run, d.span, d.steps, d.export):
            self.assertTrue(d.rect().contains(widget.geometry()))
            self.assertFalse(d.area.geometry().intersects(widget.geometry()))
        self.assertGreater(d.area.verticalScrollBar().maximum(), 0)
        d.resize(920, 640)
        self.app.processEvents()
        d.plot.grab()
        QTest.mouseClick(d.plot, C.Qt.LeftButton, pos=C.QPoint(round(d.plot.x[3]), 70))
        self.assertIs(d.tabs.currentWidget(), d.detail)
        self.assertEqual(d.points.currentRow(), 3)

    def test_modal_close_defaults_and_odd_scan_request(self):
        record = _record()
        d = self.dialog(record)
        self.assertEqual(d.run.text(), "逐点衍射复算")
        self.assertEqual([d.steps.itemData(i) for i in range(d.steps.count())], list(range(9, 82, 2)))
        d.close()
        C.QTimer.singleShot(0, lambda: self.app.activeModalWidget().reject())
        self.assertIsNone(ui.show(None, record, 0))
        C.QTimer.singleShot(0, lambda: self.app.activeModalWidget().run.click())
        self.assertEqual(ui.show(None, record, 0), (150., 13))

        def request():
            dialog = self.app.activeModalWidget()
            dialog.span.setValue(42.25)
            dialog.steps.setCurrentIndex(dialog.steps.count()-1)
            dialog.run.click()

        C.QTimer.singleShot(0, request)
        self.assertEqual(ui.show(None, record, 325), (42.25, 81))
        self.assertNotIn("slit_optical", record["result"])
