"""扫描规划、晶圆曝光和精算的配置边界与报告。"""
from copy import deepcopy
import os
from time import monotonic, sleep
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtWidgets import QApplication

from litho.core import precision
from litho.scanning import objective_matrix, scan, wafer_imaging
from litho.ui.scanning import scan_ui, wafer_ui


def config(**changes):
    c = dict(n=128, source="point", pattern="H", dose=40., compute_backend="cpu",
             scan12c=dict(extent="single", surface="flat", samples=1, scheme="1"))
    return c | changes


class PrecisionReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.logs = []

    def editor(self, ui, c):
        d = ui.Editor(None, c, embedded=True).embed(self.logs.append)
        self.addCleanup(d.deleteLater)
        self.addCleanup(d.close)
        return d

    def wait(self, d):
        end = monotonic()+20
        while d.job is not None and monotonic() < end:
            self.app.processEvents()
            sleep(.005)
        if d.job is not None:
            d.stop()
            d.job.wait()
            self.fail("异步任务超时")

    def test_manual_switches_and_matrix_priority(self):
        c = config(precision_mode="high", polarization="scalar", em_on=False,
                   trace_on=False, dynamic_jacobian=True, image_etc_on=False)
        c["scan12c"]["scheme"] = "3"
        original = deepcopy(c)
        with patch("litho.imaging.compute_backend.backend_status") as lookup:
            for ui in (scan_ui, wafer_ui):
                d = self.editor(ui, c)
                self.assertIn("几何 NCE", d.precision.text())
                self.assertIn(precision.describe(c), d.precision.toolTip())
                self.assertIn("Jacobian", d.matrix_info.text())
                self.assertFalse(d.config()["em_on"])
                self.assertNotIn("precision_mode", d.config()["scan12c"])
                custom = deepcopy(c)
                custom["scan12c"]["objective_matrix"] = objective_matrix.make(np.zeros((64, 30)))
                other = self.editor(ui, custom)
                self.assertIn("自定义", other.matrix_info.text())
                self.assertNotIn("Jacobian", other.matrix_info.text())
            lookup.assert_not_called()
        self.assertEqual(original, c)

    def test_real_plan_and_exposure_share_image_report(self):
        d = self.editor(scan_ui, config(image_etc_on=True, image_epe_weight=0.))
        d.start()
        self.wait(d)
        self.assertIsNotNone(d.result, d.summary.text())
        report = d.result["image_etc"]
        self.assertIn("几何 NCEz", d.summary.text())
        self.assertIn("目标离焦", d.nce_note.text())
        w = self.editor(wafer_ui, d.config())
        w.planned = d.result
        w.step.setValue(.25)
        w.start(False)
        self.wait(w)
        self.assertIsNotNone(w.data, w.status.text())
        self.assertIs(w.data.plan["planning"], d.result)
        self.assertIs(w.data.plan["image_etc"], report)
        for message in (d.summary.toolTip(), w.info.toolTip(), "\n".join(self.logs)):
            for term in ("成像质量 ETC", "目标 CD", "目标离焦", "几何 NCEz RMS", "等效离焦 RMS",
                         "查表估计损失", "成像后端 CPU", report["note"],
                         f"{report['baseline']['loss']:.5g} → {report['optimized']['loss']:.5g}"):
                self.assertIn(term, message)
        w.base["image_cd_weight"] = .5
        w.settings_changed()
        self.assertIsNone(w.planned)
        self.assertTrue(w.stale)
        self.assertFalse(w.csv.isEnabled())
        d.base = dict(d.base, dose=33.)
        self.assertIsNone(d.result)
        self.assertFalse(any(b.isEnabled() for b in d.exports))
        self.assertNotIn("查表估计损失", d.summary.toolTip())

    def test_inflight_plan_rejected_after_optical_change(self):
        d = self.editor(scan_ui, config(image_etc_on=True, image_etc_steps=3))
        d.start()
        d.base = dict(d.base, size=310.)
        self.wait(d)
        self.assertIsNone(d.result)
        self.assertIn("作废", d.summary.text())
        self.assertFalse(any(b.isEnabled() for b in d.exports))

    def test_backend_fallback_and_missing_statistics(self):
        with patch("litho.imaging.compute_backend.backend_status",
                   return_value=dict(active="cpu", reason="无 GPU")):
            status = scan_ui._backend_text({"compute_backend": "auto"})
        self.assertIn("CPU", status)
        self.assertIn("无 GPU", status)
        text = scan_ui._etc_result({"note": "保留几何方案", "target_focus_nm": np.nan})
        self.assertIn("保留几何方案", text)
        self.assertNotIn("nan", text)

    def test_geometry_reuse_with_new_optics_and_field_invalidation(self):
        d = self.editor(scan_ui, config())
        self.assertTrue(d.calculate(), d.summary.text())
        old = d.result
        d.base = dict(d.base, dose=42., jones_on=True, source_jones=[[[1., 0.], [0., 0.]]])
        self.assertIs(d.result, old)
        w = self.editor(wafer_ui, d.config())
        w.planned = old
        with patch.object(wafer_imaging, "run", wraps=wafer_imaging.run) as expose:
            w.start(False)
            self.wait(w)
        actual = expose.call_args.args[0]
        self.assertEqual(actual["source_jones"], d.base["source_jones"])
        self.assertTrue(actual["jones_on"])
        self.assertIsNot(actual["source_jones"], w.base["source_jones"])
        self.assertIsNotNone(w.data, w.status.text())
        self.assertIs(w.data.plan["planning"], old)
        self.assertEqual(w.map_config["dose"], 42.)
        self.assertIn("逐源偏振", w.info.toolTip())
        w.base["source_jones"][0][1][0] = 1.
        w.settings_changed()
        self.assertTrue(w.stale)
        self.assertFalse(w.exact.isEnabled())
        self.assertEqual(w.map_config["source_jones"][0][1][0], 0.)
        w.base = dict(w.map_config, size=192.)
        w.settings_changed()
        self.assertTrue(w.stale)
        d.base = dict(d.base, field_coeff=[[0.]*64])
        self.assertIsNone(d.result)
        self.assertTrue(d.calculate())
        d.base["field_coeff"][0][3] = .25
        d.settings_changed()
        self.assertIsNone(d.result)

    def test_legacy_report_fallback_and_unprintable(self):
        d = self.editor(scan_ui, {"scan12c": {"extent": "single"}})
        self.assertTrue(d.calculate())
        self.assertNotIn("image_etc_on", d.config())
        self.assertNotIn("目标离焦", d.summary.toolTip())
        d.base = config(image_etc_on=True, dose=0., image_etc_steps=3)
        self.assertIsNone(d.result)
        self.assertTrue(d.calculate(), d.summary.text())
        self.assertIn("保留几何", d.nce_note.text())
        self.assertNotIn("nan", d.summary.toolTip().lower())
        text = scan_ui._precision_report(d.base, "0", None, {})
        self.assertIn("对照方案不施加补偿", text)
        self.assertIn("未返回", text)

    def test_map_optical_dependencies(self):
        c = config(image_etc_on=True, jones_on=True, em_on=True, mask3d_on=False,
                   tmm_on=True, trace_on=True, mirror_pose=[0.]*30)
        p = scan.options(c)
        old = wafer_ui._exposure_inputs(c, p, .1)
        for k, v in dict(precision_mode="high", compute_backend="gpu", trace_on=False,
                         dynamic_jacobian=True, mirror_pose=[.01]*30, rcwa_order=5,
                         em_on=False, absorber_n=.9, absorber_k=.1, mask_height=85,
                         angle=4, mask_axis="y", tmm_on=False, ml_pairs=30, ml_layers=[],
                         ml_substrate=[.98, .001], jones_on=False, jones_map=np.zeros((1, 1, 2, 2, 2)),
                         source_jones=[[[0, 0], [1, 0]]], image_etc_on=False, image_etc_steps=7,
                         image_etc_span=40, image_cd_weight=2., image_epe_weight=.5,
                         image_focus_weight=.1, image_msd_weight=.8).items():
            with self.subTest(k=k):
                new = wafer_ui._exposure_inputs(dict(c, **{k: v}), p, .1)
                self.assertFalse(wafer_ui._same_inputs(old, new))

    def test_workers_do_not_invalidate_image_plans_or_maps(self):
        c = config(em_on=True, image_etc_on=True, rcwa_workers=1)
        p = scan.options(c)
        before = scan._signature(c, p)
        inputs = wafer_ui._exposure_inputs(c, p, .1)
        for value in (0, 20, 48, 64):
            changed = dict(c, rcwa_workers=value)
            self.assertEqual(before, scan._signature(changed, p))
            self.assertTrue(wafer_ui._same_inputs(inputs, wafer_ui._exposure_inputs(changed, p, .1)))

    def test_physical_rcwa_settings_invalidate_image_plans_and_maps(self):
        c = config(em_on=True, image_etc_on=True)
        p = scan.options(c)
        before = scan._signature(c, p)
        inputs = wafer_ui._exposure_inputs(c, p, .1)
        explicit = dict(c, **scan.rcwa_settings(c))
        self.assertEqual(before, scan._signature(explicit, p))
        self.assertTrue(wafer_ui._same_inputs(inputs, wafer_ui._exposure_inputs(explicit, p, .1)))
        geometry = dict(c, image_etc_on=False)
        for name, value in dict(rcwa_method="hybrid", rcwa_order=20,
                                rcwa_adaptive=not explicit["rcwa_adaptive"],
                                rcwa_tol=1e-6, rcwa_tile_nm=128., rcwa_overlap=.4,
                                rcwa_fraction=1., compute_backend="auto").items():
            with self.subTest(name=name):
                changed = dict(c, **{name: value})
                self.assertNotEqual(before, scan._signature(changed, p))
                self.assertFalse(wafer_ui._same_inputs(inputs, wafer_ui._exposure_inputs(changed, p, .1)))
                self.assertEqual(scan._signature(geometry, p), scan._signature(dict(geometry, **{name: value}), p))

    def test_rcwa_report_uses_local_geometry_without_solver_or_gpu_probe(self):
        from litho.imaging.rcwa_tiles import tile_geometry
        c = config(em_on=True, image_etc_on=True, size=256., rcwa_method="hybrid",
                   rcwa_tile_nm=80., rcwa_overlap=.25, rcwa_fraction=.42, rcwa_order=20,
                   rcwa_adaptive=True, rcwa_tol=.003, compute_backend="auto")
        side, overlap, count = tile_geometry(c, c["n"])
        need = precision.required_order(c)
        self.assertLess(need, precision.required_order(dict(c, rcwa_method="full")))
        with patch("litho.imaging.compute_backend.backend_status", side_effect=AssertionError), \
                patch("litho.imaging.optics.Optics", side_effect=AssertionError):
            for ui in (scan_ui, wafer_ui):
                d = self.editor(ui, c)
                self.assertIn("混合", d.precision.text())
                for term in ("自适应", "±20", "0.003", "80 nm", "25%", "42%", "特征分解 AUTO",
                             f"局部通光所需阶数 ±{need}", f"{count}×{count} 块",
                             f"{side}×{side} 像素", f"每侧重叠 {overlap} 像素"):
                    self.assertIn(term, d.precision.toolTip())
                self.assertEqual(scan.rcwa_settings(d.config()), scan.rcwa_settings(c))

    def test_wafer_reuses_own_etc_table_and_rejects_stale_rcwa(self):
        c = config(em_on=True, image_etc_on=True, size=96., length=84., count=1,
                   rcwa_order=2, rcwa_adaptive=True, image_etc_steps=3)
        w = self.editor(wafer_ui, c)
        w.start(False)
        self.wait(w)
        self.assertIsNotNone(w.data, w.status.text())
        first = w.data.plan["planning"]
        w.step.setValue(.25)
        with patch("litho.scanning.image_etc._curve", side_effect=AssertionError):
            w.start(False)
            self.wait(w)
        self.assertEqual(w.data.stats["step"], .25, w.status.text())
        self.assertIs(w.data.plan["planning"], first)
        w.start(True)
        self.wait(w)
        report = first["image_etc"]["rcwa_report"]
        self.assertRegex(report, "未(确认)?收敛")
        self.assertIn(report, w.status.text())
        self.assertIn("ETC 查表 · " + report, w.info.toolTip())
        self.assertIn("晶圆曝光 · " + report, w.info.toolTip())
        self.assertIn(report, "\n".join(self.logs))
        w.base["rcwa_tol"] = .015
        w.settings_changed()
        self.assertTrue(w.stale)
        self.assertFalse(w.csv.isEnabled() or w.exact.isEnabled())
        w.start(False)
        self.wait(w)
        self.assertIsNot(w.data.plan["planning"], first, w.status.text())
        self.assertFalse(w.stale)

    def test_sraf_limits_visible_and_reference_edit_invalidates_results(self):
        from tests.scanning.test_scan_sraf import replay
        c = replay(target="H", dose=100., focus=0.)
        d = self.editor(scan_ui, c)
        self.assertTrue(d.calculate(), d.summary.text())
        self.assertIn("SRAF", d.nce_note.text())
        self.assertIn("计量方向 V", d.summary.toolTip())
        w = self.editor(wafer_ui, d.config())
        w.planned = d.result
        w.start(False)
        self.wait(w)
        self.assertIn("SRAF 超限 247 点", w.status.text())
        self.assertIn("SRAF", w.reason.text())
        w.start(True)
        self.wait(w)
        self.assertIn("SRAF", w.status.text())
        w.base["mask_reference"]["sraf"] = w.base["mask_reference"]["ink"]
        w.settings_changed()
        self.assertTrue(w.stale)
        self.assertIsNone(w.planned)
        self.assertFalse(w.exact.isEnabled() or w.csv.isEnabled())

    def test_local_column_change_preserves_wafer_but_scan_column_expires_it(self):
        c = config(image_etc_on=True, image_etc_steps=3, slit_column=7,
                   slit_map_on=True, slit_map=[[1.]*13, [2.]*13], scan_count=2)
        c["scan12c"].update(samples=2, slit_map_on=True, slit_map=[[1.]*13, [2.]*13])
        w = self.editor(wafer_ui, c)
        w.planned = plan = scan.run(w.config())
        w.start(False)
        self.wait(w)
        self.assertIsNotNone(w.data, w.status.text())
        w.base.update(slit_column=1, slit_map=[[2.]*13, [1.]*13])
        w.settings_changed()
        self.assertIs(w.planned, plan)
        self.assertFalse(w.stale)
        self.assertTrue(w.exact.isEnabled() and w.csv.isEnabled())
        w.base["scan12c"]["slit_map"][0][0] = 3.
        w.settings_changed()
        self.assertIsNone(w.planned)
        self.assertTrue(w.stale)
        self.assertFalse(w.exact.isEnabled() or w.csv.isEnabled())

    def test_field_switch_discards_pending_local_result(self):
        c = config()
        c["scan12c"].update(extent="custom", centers=[[0., 0.], [30., 0.]])
        w = self.editor(wafer_ui, c)
        w.start(False)
        self.wait(w)
        self.assertIsNotNone(w.data, w.status.text())
        w.start(True)
        w.field.setCurrentIndex(1)
        self.wait(w)
        self.assertIn("已作废", w.status.text())
        self.assertEqual(w.labels["error", 2].text(), "—")
        self.assertTrue(w.previews[0].pixmap().isNull())
        w.start(True)
        w.base["focus"] = 15.
        self.wait(w)
        self.assertTrue(w.stale)
        self.assertIn("已作废", w.status.text())
        self.assertEqual(w.labels["error", 2].text(), "—")


if __name__ == "__main__":
    unittest.main()
