"""RCWA 判定窗口离屏回归。数据只用报告契约中的字段。"""
from copy import deepcopy
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from PySide6.QtTest import QTest

from litho.ui.imaging import rcwa_status_ui as ui


def _report(status="unconfirmed", **changes):
    adaptive = status != "fixed"
    r = dict(status=status, sx=.25, sy=-.5, weight=1., method="full",
             order=7, min_order=7, limit=7, required_order=2, tolerance=.01,
             adaptive=adaptive, checked=int(adaptive), failed=int(status == "unconfirmed"),
             backend="CPU", reused=0, cause="测试判据 <保留原文>", effective_error=None)
    if status in ("unconfirmed", "confirmed"):
        error = .015 if status == "unconfirmed" else .007
        r.update(peak_order=3, guard_order=6, effective_error=error,
                 history=[dict(order=h, error=e, effective=e is not None)
                          for h, e in enumerate((None, .05, .01, .03, .009, error), 2)])
    r.update(changes)
    return r


def _summary(reports, largest=None, worst=None):
    def weight(*states):
        return sum(r["weight"] for r in reports.values() if r["status"] in states)

    first = reports[0]
    return dict(headline="本次曝光判定", advice="建议复核两阶成像", method=first["method"],
                confirmed_weight=weight("confirmed"), unconfirmed_weight=weight("unconfirmed"),
                unchecked_weight=weight("fixed", "analytic"), source_count=len(reports),
                largest_unconfirmed_index=largest, worst_index=worst,
                tolerance=first["tolerance"], limit=first["limit"])


class RcwaUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])
        if not G.QFontDatabase.families():
            font = G.QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
            if font >= 0:
                cls.addClassCleanup(G.QFontDatabase.removeApplicationFont, font)

    def dialog(self, reports, largest=None, worst=None):
        summary = _summary(reports, largest, worst) if reports else None
        d = ui.RcwaDialog(None, reports, summary)
        self.addCleanup(d.deleteLater)
        self.addCleanup(d.close)
        d.setAttribute(C.Qt.WA_DontShowOnScreen)
        d.resize(1120, 780)
        d.show()
        self.app.processEvents()
        return d

    def test_filter_and_jump_use_source_id_not_filtered_row(self):
        reports = {2: _report(weight=.5), 0: _report(weight=.3, effective_error=.04),
                   1: _report("confirmed", weight=.2, backend="GPU")}
        snapshot = deepcopy(reports)
        d = self.dialog(reports, largest=2, worst=0)
        self.assertEqual(d.current_id, 2)
        self.assertIn("#3", d.title.text())
        self.assertEqual(d.model.index(0, 0).data(), "#1")
        self.assertEqual(d.model.index(2, 2).data(), "50.00%")
        self.assertEqual(d.cause.text(), reports[2]["cause"])
        text = " ".join(label.text() for label in d.findChildren(W.QLabel))
        for part in ("本次曝光判定", "建议复核两阶成像", "80.00%", "20.00%", "收敛检查"):
            self.assertIn(part, text)
        d.only.click()
        self.assertEqual(d.model.ids, [0, 2])
        self.assertEqual(d.sources.currentIndex().row(), 1)
        d.maximum.click()
        self.assertEqual(d.current_id, 0)
        self.assertTrue(d.only.isChecked())
        d.heaviest.click()
        self.assertEqual(d.current_id, 2)
        d.only.click()
        self.assertEqual(d.sources.currentIndex().row(), 2)
        QTest.keyClick(d.sources, C.Qt.Key_Up)
        self.assertEqual(d.current_id, 1)
        self.assertIn("GPU", d.backend.text())
        self.assertIs(d.curve.history, reports[1]["history"])
        self.assertEqual(reports, snapshot)

    def test_maximum_can_be_confirmed(self):
        reports = {0: _report(weight=.8, effective_error=None, history=[]),
                   1: _report("confirmed", weight=.2)}
        d = self.dialog(reports, largest=0, worst=1)
        self.assertEqual(d.current_id, 0)
        self.assertTrue(d.curve.isHidden())
        d.only.click()
        d.maximum.click()
        self.assertFalse(d.only.isChecked())
        self.assertEqual(d.model.rowCount(), 2)
        self.assertEqual(d.current_id, 1)
        self.assertTrue(d.curve.isVisible())

    def test_peak_streak_boundary_reset_and_guard(self):
        d = self.dialog({0: _report("confirmed")}, worst=0)
        self.assertFalse(d.only.isEnabled())
        self.assertEqual([d.history.item(j, 3).text() for j in range(6)],
                         ["首阶基准", "未过主峰", "达标 × 1", "超差", "达标 × 1", "达标 × 2"])
        self.assertIn("主峰 3 阶", d.params.text())
        self.assertIn("保护阶 6 阶", d.params.text())
        self.assertIn("通光所需 2 阶", d.params.text())
        self.assertIn("上限 7 阶", d.params.text())
        self.assertIn("连续两次", d.rule.text())
        self.assertEqual(d.curve.tolerance, .01)
        self.assertFalse(d.curve.grab().isNull())

    def test_empty_increment_never_replaces_last_effective_error(self):
        r = _report()
        r["history"] = [dict(order=2, error=None, effective=False),
                        dict(order=6, error=.015, effective=True),
                        dict(order=7, error=0., effective=False)]
        d = self.dialog({0: r}, largest=0, worst=0)
        self.assertEqual(d.model.index(0, 4).data(), "1.50%")
        self.assertIn("末次有效误差 1.50%", d.params.text())
        self.assertEqual(d.history.item(0, 1).text(), "—")
        self.assertEqual(d.history.item(2, 1).text(), "0.00%")
        self.assertEqual(d.history.item(2, 3).text(), "无新增谐波")
        self.assertFalse(d.curve.grab().isNull())

    def test_first_only_and_missing_error(self):
        r = _report(order=2, min_order=2, limit=2, effective_error=None,
                    history=[dict(order=2, error=None, effective=False)])
        d = self.dialog({0: r}, largest=0)
        self.assertEqual(d.model.index(0, 4).data(), "—")
        self.assertTrue(d.maximum.isHidden())
        self.assertEqual(d.history.rowCount(), 1)
        self.assertFalse(d.curve.grab().isNull())

    def test_local_statistics_and_explanation(self):
        for method, part in (("tiles", "加权合成"), ("hybrid", "解析背景")):
            r = _report(method=method, min_order=4, history=None, strict_tiles=8,
                        total_tiles=8 if method == "tiles" else 16, reused=3, checked=5, failed=2)
            d = self.dialog({0: r}, largest=0, worst=0)
            self.assertTrue(d.curve.isHidden())
            self.assertTrue(d.history.isHidden())
            for value in ("局部实际阶 4–7", "严格块 8 /", "复用 3 次", "检查 5 次",
                          "2 次未确认", "局部最大有效误差 1.50%"):
                self.assertIn(value, d.params.text())
            self.assertIn(part, d.rule.text())
            self.assertIn("拼接", d.rule.text())

    def test_fixed_and_analytic_are_unchecked(self):
        for r, part in ((_report("fixed"), "固定阶"),
                        (_report("analytic", method="hybrid", strict_tiles=0, total_tiles=9,
                                 order=0, min_order=0, checked=0), "无需解结构模态")):
            d = self.dialog({0: r})
            self.assertIn(part, d.rule.text())
            self.assertTrue(d.history.isHidden())
            self.assertFalse(d.only.isEnabled())
            self.assertTrue(d.heaviest.isHidden())
            self.assertEqual(d.model.index(0, 4).data(), "—")
            self.assertNotIn("容差", d.params.text())

    def test_full_analytic_ignores_structural_history_even_with_adaptive_enabled(self):
        for adaptive, cause in ((True, "全域均匀介质"), (False, "掩模高度为 0")):
            with self.subTest(cause=cause):
                # 保留原始解中的阶数和历史，解析状态必须优先。
                analytic = _report("analytic", adaptive=adaptive, weight=.5, cause=cause,
                                   history=_report()["history"], effective_error=.03,
                                   backend="均匀层解析解")
                d = self.dialog({0: _report(weight=.5), 1: analytic}, largest=0, worst=0)
                self.assertTrue(d.curve.isVisible())
                d.sources.setCurrentIndex(d.model.index(1, 0))
                self.assertIn("解析解", d.title.text())
                self.assertEqual(d.cause.text(), cause)
                self.assertIn("无需解结构模态，不作增阶判定", d.rule.text())
                self.assertNotIn("严格块", d.rule.text() + d.params.text())
                self.assertNotIn("主峰", d.params.text())
                self.assertNotIn("实际阶", d.params.text())
                self.assertEqual(d.model.index(1, 3).data(), "—")
                self.assertEqual(d.model.index(1, 4).data(), "—")
                self.assertTrue(d.history.isHidden())
                self.assertEqual(d.history.rowCount(), 0)
                self.assertTrue(d.curve.isHidden())
                self.assertFalse(d.curve.history)
                self.assertTrue(d.chart_title.isHidden())
                d.sources.setCurrentIndex(d.model.index(0, 0))
                self.assertTrue(d.history.isVisible())
                self.assertEqual(d.history.rowCount(), 6)

    def test_large_list_is_lazy_and_selection_stays_visible(self):
        class UnreadHistory:
            def __bool__(self):
                raise AssertionError("不应预读未选中源的历史")

        n = 50000
        other = _report("confirmed", weight=1/n, history=UnreadHistory())
        reports = dict.fromkeys(range(n), other)
        reports[n-1] = _report(weight=1/n)
        d = self.dialog(reports, largest=n-1, worst=n-1)
        self.assertEqual(d.model.rowCount(), n)
        self.assertEqual(d.sources.currentIndex().row(), n-1)
        self.assertTrue(d.sources.viewport().rect().contains(d.sources.visualRect(d.sources.currentIndex())))
        d.only.click()
        self.assertEqual(d.model.rowCount(), 1)
        self.assertEqual(d.model.index(0, 0).data(), "#50000")
        d.only.click()
        self.assertEqual(d.current_id, n-1)

    def test_narrow_layout_jump_and_resize(self):
        reports = {i: _report(weight=.05) for i in range(20)}
        d = self.dialog(reports, largest=12, worst=19)
        d.resize(480, 390)
        self.app.processEvents()
        self.assertEqual(d.size(), C.QSize(480, 390))
        self.assertEqual(d.area.horizontalScrollBar().maximum(), 0)
        self.assertGreater(d.detail.y(), d.source_card.y())
        self.assertTrue(d.sources.viewport().rect().contains(d.sources.visualRect(d.sources.currentIndex())))
        self.assertTrue(d.jump.isVisible())
        self.assertTrue(d.rect().contains(d.dismiss.geometry()))
        d.jump.click()
        self.assertGreater(d.area.verticalScrollBar().value(), 0)
        d.jump.click()
        self.assertEqual(d.area.verticalScrollBar().value(), 0)
        d.resize(1120, 780)
        self.app.processEvents()
        self.assertTrue(d.jump.isHidden())
        self.assertGreater(d.detail.x(), d.source_card.x())
        self.assertEqual(d.area.horizontalScrollBar().maximum(), 0)
        self.assertEqual(d.current_id, 12)

    def test_modal_and_empty_state(self):
        d = self.dialog({})
        self.assertTrue(d.detail.isHidden())
        d.close()
        observed = []

        def close():
            active = self.app.activeModalWidget()
            observed.append((active.windowTitle(), active.isModal()))
            QTest.keyClick(active, C.Qt.Key_Escape)

        C.QTimer.singleShot(0, close)
        reports = {0: _report("fixed")}
        ui.show(None, reports, _summary(reports))
        self.assertEqual(observed, [("RCWA 判定", True)])


if __name__ == "__main__":
    unittest.main()
