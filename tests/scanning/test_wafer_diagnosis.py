"""晶圆计量诊断按片内点统计，分向显示不改变目标判据。"""
import csv
from io import StringIO
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QTabBar, QWidget

from litho.scanning import scan
from litho.ui.scanning import wafer_ui as ui


def _measure(cd, reason, valid):
    cd = np.asarray(cd, float)
    return dict(cd=cd, ler=cd/10, lwr=cd/5, epe=cd/20,
                reason=np.array(reason, object), valid=np.array(valid, bool))


def _mixed():
    # 片内三点依次仅 H、仅 V、两向可测。片外故意给出有限值。
    x = np.arange(4.).reshape(1, 1, 4)
    plan = dict(fields=[SimpleNamespace(x=0, y=0, sign=1)], valid=x < 3, x=x, y=x*0)
    target = _measure([np.nan, np.nan, 20, 999], ["主体断线或未曝光", "开口偏离目标中心", "", "片外"],
                      [0, 0, 1, 1])
    h = _measure([18, np.nan, 20, 999], ["", "开口偏离目标中心", "", "片外"], [1, 0, 1, 0])
    v = _measure([np.nan, 22, 20, 999], ["主体断线或未曝光", "", "", "片外"], [0, 1, 1, 1])
    target.update(directional={"H": h, "V": v}, focus=np.arange(4.), note="量化说明",
                  stats=dict(points=3, unique=3, images=3, step=.1, max_error=.05))
    return plan, target


class WaferDiagnosis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        if not QFontDatabase.families():
            QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")

    def editor(self, plan, result):
        d = ui.Editor(None, dict(dose=40., dose_mode="auto", target="both"))
        self.addCleanup(d.deleteLater)
        d.show_result(ui.Results(plan, result))
        return d

    def choose(self, d, key):
        d.metric_box.setCurrentIndex(d.metric_box.findData(key))
        self.assertEqual(d.metric_box.currentData(), key)

    def test_all_missing_in_96_field_layout(self):
        # 使用真实片内范围，固定失效样本，避免模型或预设更新改变界面测试覆盖。
        plan = scan.run({}, grid="exposure")
        inside = plan["valid"]
        self.assertEqual(inside.sum(), 20272)

        def failed(reason):
            return _measure(np.full(inside.size, np.nan),
                            np.where(inside, reason, "片外").ravel(), np.zeros(inside.size, bool))

        result = failed("开口偏离目标中心")
        result.update(directional={"H": failed("开口偏离目标中心"), "V": failed("主体断线或未曝光")},
                      stats=dict(points=20272, unique=9, images=3, step=.1, max_error=.05), note="")
        d = self.editor(plan, result)
        self.assertIn("计算光刻研究工具", d.windowTitle())
        self.assertIn("固定剂量 40", d.summary.text())
        self.assertIn("自动搜索", d.summary.text())
        self.assertIn("0/20272", d.diagnosis.text())
        self.assertNotIn("片外", d.diagnosis.text())
        self.assertIn("无有效计量", d.status.text())
        self.assertEqual(d.data.failures["目标"], {"开口偏离目标中心": 20272})
        self.assertEqual(d.data.failures["V"], {"主体断线或未曝光": 20272})
        for key in ("cd", "ler", "lwr", "epe"):
            for prefix in ("", "H_", "V_"):
                self.choose(d, prefix+key)
                self.assertIn("缺测", d.range_label.text())
                self.assertTrue(np.isnan(d.wafer.low) and np.isnan(d.detail.high))
                self.assertEqual(d.labels[key, 1].text(), "—")
        self.assertIn("未曝光", d.reason.text())
        with patch.object(ui.Q.QMessageBox, "information") as show:
            d.diagnose_btn.click()
        text = show.call_args.args[2]
        for part in ("开口偏离目标中心", "主体断线或未曝光", "显影阈值", "焦面与剂量", "运行扫焦"):
            self.assertIn(part, text)

    def test_directional_layers_averages_and_original_csv(self):
        d = self.editor(*_mixed())
        before = d.config()
        self.assertEqual(d.data.measurable, {"目标": 1, "H": 2, "V": 2})
        self.assertEqual(d.data.failures["目标"], {"主体断线或未曝光": 1, "开口偏离目标中心": 1})
        self.assertNotIn("片外", d.data.diagnosis(full=True))
        for direction, low, high in (("H", 18., 20.), ("V", 20., 22.)):
            for metric, factor in (("cd", 1.), ("ler", .1), ("lwr", .2), ("epe", .05)):
                self.choose(d, f"{direction}_{metric}")
                d.view.setCurrentIndex(1)
                self.assertAlmostEqual(d.wafer.low, (low+high)*factor/2)
                self.assertEqual(d.wafer.high, d.wafer.low)
                d.view.setCurrentIndex(0)
                self.assertIs(d.detail.images, d.wafer.images)
                self.assertAlmostEqual(d.detail.low, low*factor)
                self.assertAlmostEqual(d.detail.high, high*factor)
        self.assertEqual(before, d.config())
        np.testing.assert_array_equal(d.data.values("cd").ravel(), [np.nan, np.nan, 20., np.nan])
        stream = StringIO()
        d.data._write_csv(stream, None, None)
        rows = list(csv.DictReader(stream.getvalue().splitlines()))
        self.assertEqual([row["cd_nm"] for row in rows], ["", "", "20.0", ""])
        self.assertEqual(rows[0]["原因"], "主体断线或未曝光")
        self.assertEqual(rows[0]["测量有效"], "0")

    def test_point_comparison_switch_clear_and_legacy(self):
        plan, result = _mixed()
        d = self.editor(plan, result)
        pixels = np.ones((3, 3))
        d.show_local(dict(image=pixels, developed=dict(resist=pixels), valid=False,
                          reason="主体断线或未曝光", focus=.1,
                          metrics={"H": dict(valid=True, cd=18.75, reason=""),
                                   "V": dict(valid=False, cd=np.nan, reason="主体断线或未曝光")}))
        self.assertIn("H 可测", d.status.text())
        self.assertIn("CD 18.75", d.reason.toolTip())
        self.assertIn("V 主体断线或未曝光", d.status.text())
        for key, expected in (("H_cd", ("18", "18.75")), ("V_cd", ("—", "—")), ("cd", ("—", "—"))):
            self.choose(d, key)
            self.assertEqual(tuple(d.labels["cd", i].text() for i in (1, 2)), expected)
            self.assertEqual(d.labels["focus", 2].text(), "0.1")
        d.select(0, 1., 0.)
        self.assertEqual(d.reason.toolTip(), "")
        self.choose(d, "V_cd")
        self.assertEqual(d.labels["cd", 1].text(), "22")
        self.assertEqual(d.labels["cd", 2].text(), "—")
        del result["directional"]
        d.show_result(ui.Results(plan, result))
        self.assertEqual(d.metric_box.currentData(), "cd")
        self.assertFalse(d.metric_box.model().item(d.metric_box.findData("V_cd")).isEnabled())
        self.assertNotIn("V", d.diagnosis.text())

    def test_unreported_roughness_and_sraf_failures(self):
        plan, result = _mixed()
        h = result["directional"]["H"]
        h["ler"].fill(np.nan)
        result["sraf_peak"] = np.array([1., 1.1, .3, np.nan])
        result["reason"][:2] = ["SRAF 辅助区峰比 1.0 超过 0.9", "SRAF 辅助区峰比 1.1 超过 0.9"]
        h["valid"][0] = False
        h["reason"][0] = result["reason"][0]
        d = self.editor(plan, result)
        self.assertEqual(d.data.failures["目标"], {"SRAF 辅助区峰比超限": 2})
        self.choose(d, "H_cd")
        self.assertEqual(d.wafer.low, 20)
        self.assertEqual(d.labels["cd", 1].text(), "18")
        self.assertIn("SRAF", d.reason.text())
        self.choose(d, "H_ler")
        self.assertIn("未报告", d.range_label.text())
        self.assertEqual(d.data.measurable["H"], 1)

    def test_one_direction_absent_and_failure_without_reason(self):
        plan, result = _mixed()
        result["valid"][:] = True
        h = result["directional"]["H"]
        del h["reason"]
        v = result["directional"]["V"]
        v["valid"][:] = False
        v["reason"][:] = "该方向无目标"
        d = self.editor(plan, result)
        self.assertIn("V 向 · 该方向无目标", d.diagnosis.text())
        self.assertEqual(d.data.failures["H"], {"未提供原因": 1})
        self.assertNotIn("无有效计量", d.status.text())
        self.choose(d, "V_cd")
        self.assertTrue(np.isnan(d.wafer.low))
        self.assertIn("无目标", d.reason.text())

    def test_dose_navigation_does_not_apply_search_results(self):
        window = QWidget()
        self.addCleanup(window.deleteLater)
        window.nav = QTabBar(window)
        for title in ("曝光成像", "优化", "扫描曝光"):
            window.nav.addTab(title)
        window.nav.setCurrentIndex(2)
        dose = QDoubleSpinBox(window)
        dose.setValue(40.)
        window.settings = SimpleNamespace(expand=Mock(), items={"dose": dose})
        d = ui.Editor(window, dict(dose=40., dose_mode="auto"), embedded=True).embed(None)
        d.dose_btn.click()
        self.assertEqual(window.nav.currentIndex(), 0)
        window.settings.expand.assert_called_once_with(1)
        self.assertEqual(dose.value(), 40.)
        self.assertEqual(d.config()["dose_mode"], "auto")


if __name__ == "__main__":
    unittest.main()
