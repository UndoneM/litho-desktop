"""RCWA 小窗口对照脚本的指标、实算和设备缺席路径。"""
from contextlib import redirect_stdout
import io
import json
import unittest
from unittest.mock import patch

import numpy as np

from litho.imaging.optics import Optics
from tools import verify_rcwa21 as verify


class VerifyRCWA21(unittest.TestCase):
    def test_errors_per_focus(self):
        ref = np.array([[[3., 4.]], [[0., 2.]]])
        image = np.array([[[0., 4.]], [[2., 2.]]])
        result = verify.errors(image, ref)
        np.testing.assert_allclose(result["relative_l2"], [.6, 1.])
        self.assertEqual(result["max_abs"], [3., 2.])
        for invalid in (ref[:1], ref * 0, ref * np.nan):
            with self.assertRaises(ValueError):
                verify.errors(image, invalid)

    def test_no_gpu_fallback_label(self):
        with patch.object(verify.compute_backend, "backend_status") as probe:
            self.assertEqual(verify.gpu_status(False)["status"], "disabled")
            probe.assert_not_called()
            probe.return_value = dict(active="unavailable", reason="没有设备")
            self.assertEqual(verify.gpu_status(True), dict(status="skipped", reason="没有设备"))
            probe.return_value = dict(active="gpu", device="test")
            with patch("litho.imaging.rcwa_cuda.get_backend", side_effect=RuntimeError("矩阵不可用")):
                self.assertEqual(verify.gpu_status(True), dict(status="skipped", reason="矩阵不可用"))

    def test_repeated_real_images(self):
        c = dict(verify.BASE, compute_backend="cpu", **verify.METHODS["full3"])
        images, stats = verify.measure(c, verify.patterns()["条纹"], 2)
        self.assertEqual(images.shape, (3, 128, 128))
        self.assertGreater(np.max(abs(images[0] - images[1])), .01)
        self.assertEqual(len(stats["times_ms"]), 2)
        self.assertEqual(stats["median_ms"], np.median(stats["times_ms"]))
        self.assertLess(stats["repeat_max_abs"], 1e-10)

    def test_dense_adaptive_matches_reported_order(self):
        mask = verify.patterns()["密集条纹"]
        c = dict(verify.BASE, compute_backend="cpu", rcwa_tol=.01, **verify.METHODS["adaptive"])
        images, stats = verify.measure(c, mask, 1)
        info = stats["solver"]
        self.assertTrue(info["adaptive"])
        self.assertIsInstance(info["converged"], bool)
        self.assertTrue(1 <= info["order"] <= c["rcwa_order"])
        if info["order"] < info["guard_order"]:
            self.assertFalse(info["converged"])
        # 停阶策略可以演进，只核对该次报告所对应的定阶成像。
        fixed = Optics(dict(c, rcwa_adaptive=False, rcwa_order=info["order"]), mask)
        expected = np.stack([fixed.image(z) for z in verify.FOCUS_NM])
        np.testing.assert_allclose(images, expected, rtol=1e-10, atol=1e-12)

    def test_cpu_json(self):
        output = io.StringIO()
        with redirect_stdout(output):
            verify.main(["--json"])
        report = json.loads(output.getvalue())
        summary = io.StringIO()
        with redirect_stdout(summary):
            verify.summary(report)
        self.assertEqual(report["gpu"]["status"], "disabled")
        self.assertEqual(report["reference"], "cpu/full6")
        self.assertEqual(report["focus_nm"], [0., -50., 50.])
        self.assertGreater(report["tiles"]["per_axis"], 1)
        self.assertLess(report["local_required"][0], report["full_required"][0])
        self.assertIn("非真值", report["limitations"])
        self.assertIn("不可泛化", report["limitations"])
        rows = {(r["pattern"], r["method"]): r for r in report["results"]}
        for row in rows.values():
            if row["solver"].get("warning"):
                self.assertIn(row["solver"]["warning"], summary.getvalue())
        for name in verify.patterns():
            self.assertEqual(rows[name, "full6"]["vs_full6"]["relative_l2"], [0.] * 3)
            for method in ("tiles", "hybrid", "adaptive"):
                r = rows[name, method]
                self.assertEqual(r["backend"], "cpu")
                self.assertNotIn("vs_cpu", r)
                for key in ("vs_full6", "vs_fixed"):
                    values = r[key]["relative_l2"]
                    self.assertEqual(len(values), 3)
                    self.assertTrue(np.isfinite(values).all())
        # 同阶分区不可静默退化为全域，混合也应实际改变拐角图像。
        for method in ("tiles", "hybrid"):
            self.assertGreater(max(rows["二维拐角", method]["vs_fixed"]["relative_l2"]), 1e-8)
        info = rows["二维拐角", "hybrid"]["solver"]
        self.assertTrue(0 < info["strict_tiles"] < info["total_tiles"])
        self.assertTrue(rows["条纹", "adaptive"]["solver"]["adaptive"])
        self.assertNotIn(("二维拐角", "full20"), rows)
        for name in ("条纹", "密集条纹"):
            self.assertEqual(rows[name, "full20"]["solver"]["order"], 20)
            self.assertIn("vs_fixed", rows[name, "adaptive20"])

        # 独立重算一个离焦平面，防止焦面顺序或对照配置错配。
        mask = verify.patterns()["二维拐角"]
        c = dict(verify.BASE, compute_backend="cpu", rcwa_method="full",
                 rcwa_order=6, rcwa_adaptive=False)
        ref = Optics(c, mask).image(-50.)
        image = Optics(dict(c, rcwa_method="tiles", rcwa_order=3), mask).image(-50.)
        expected = np.sqrt(np.sum((image - ref)**2) / np.sum(ref**2))
        self.assertAlmostEqual(rows["二维拐角", "tiles"]["vs_full6"]["relative_l2"][1],
                               expected, places=10)
