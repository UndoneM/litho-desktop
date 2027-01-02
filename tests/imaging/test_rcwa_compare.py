"""最终成像定阶对照，使用小窗口真实 CPU 求解。"""
import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from litho.core import precision
from litho.imaging import compute_backend, layout, optics, process, rcwa, rcwa_compare


class OrderComparisonTests(unittest.TestCase):
    def setUp(self):
        self.c = dict(precision.benchmark(), rcwa_adaptive=True, stochastic_on=True,
                      compute_backend="cpu", dose_mode="auto")
        compute_backend.clear_response_cache()

    def test_fixed_orders_change_verdict(self):
        before = deepcopy(self.c)
        progress = []
        with patch.object(rcwa, "solve", wraps=rcwa.solve) as solve, \
             patch.object(layout, "raster", wraps=layout.raster) as raster, \
             patch.object(process, "_auto", side_effect=AssertionError):
            r = rcwa_compare.compare(self.c, 3, 5, progress=lambda p, m: progress.append(p))
        raster.assert_called_once()
        self.assertEqual([(call.args[0]["rcwa_order"], call.args[0]["rcwa_adaptive"])
                          for call in solve.call_args_list], [(3, False), (5, False)])
        self.assertEqual(self.c, before)
        self.assertEqual((progress[0], progress[-1]), (0., 1.))
        self.assertTrue(np.all(np.diff(progress) >= 0))
        self.assertEqual(r["required"], 2)
        self.assertTrue(r["changed"])
        a, b = r["base"], r["trial"]
        self.assertEqual((a["h"], b["h"]), (3, 5))
        self.assertEqual((a["status"], b["status"]), ("超差", "合格"))
        self.assertTrue(a["valid"] and not a["passed"] and b["passed"])
        self.assertAlmostEqual(a["cd"], 30.59635, places=4)
        self.assertAlmostEqual(b["cd"], 31.37634, places=4)
        self.assertGreater(a["epe"], self.c["epe_limit"])
        self.assertLess(b["epe"], self.c["epe_limit"])
        self.assertAlmostEqual(r["dcd"], b["cd"]-a["cd"])
        self.assertAlmostEqual(r["depe"], b["epe"]-a["epe"])
        self.assertAlmostEqual(r["rms"], .02066947, places=6)
        self.assertAlmostEqual(r["peak"], .05039292, places=6)

    def test_off_axis_weighted_source_and_selected_direction(self):
        c = dict(self.c, pattern="HV", target="H", cd=16., gap=12., length=38.,
                 focus=7., dose=55., trace_on=False, tmm_on=False, scan_count=2,
                 source="custom", source_points=[[0., 0., 1.], [.2, 0., 2.]])
        ref = deepcopy(c)
        actual = layout.raster(c)
        goal = actual.copy()

        def mutate(*args):
            c["source_points"][0][2] = 0.
            c["target"] = "V"
            actual.fill(0.)
            goal.fill(0.)

        with patch.object(layout, "raster", side_effect=AssertionError):
            result = rcwa_compare.compare(c, 2, 3, mask=actual, target_mask=goal, progress=mutate)
        self.assertEqual(result["beams"], 2)
        mask = layout.raster(ref)
        images = []
        for row in (result["base"], result["trial"]):
            cfg = dict(ref, stochastic_on=False, rcwa_adaptive=False, rcwa_order=row["h"])
            image = optics.Optics(cfg, mask).image(7.)
            images.append(image)
            _, summary, groups = process.evaluate(cfg, image, 55., mask)
            self.assertFalse(groups["V"]["valid"])
            self.assertTrue(row["valid"])
            for key in ("cd", "epe", "passed"):
                self.assertEqual(row[key], summary[key])
        delta = images[1]-images[0]
        np.testing.assert_allclose(result["delta"], delta, atol=1e-12)
        self.assertAlmostEqual(result["rms"], np.sqrt(np.mean(delta**2)))
        self.assertAlmostEqual(result["peak"], abs(delta).max())

    def test_loss_and_unmeasurable(self):
        c = dict(self.c, dose=9.15, angle=0., aberration_on=False, trace_on=False, tmm_on=False)
        r = rcwa_compare.compare(c, 2, 3)
        self.assertTrue(r["changed"])
        self.assertTrue(r["base"]["valid"])
        self.assertEqual(r["trial"]["status"], "失印")
        self.assertIn("未曝光", r["trial"]["reason"])
        self.assertFalse(r["trial"]["passed"])
        self.assertTrue(np.isnan(r["dcd"]) and np.isnan(r["depe"]))
        self.assertGreater(r["peak"], 0.)
        r = rcwa_compare.compare(dict(self.c, dose=10.25), 3, 5)
        self.assertEqual(r["base"]["status"], "不可测")
        self.assertIn("偏离", r["base"]["reason"])

    def test_custom_uses_full_field_epe_and_cached_failures(self):
        c = dict(self.c, pattern="custom", layout=[[0., 0., 32., 96.]])
        r = rcwa_compare.compare(c, 3, 5)
        limit = c["cd"] * c["tolerance"]
        self.assertLess(abs(r["base"]["cd"] - c["cd"]), limit)
        self.assertGreater(r["base"]["epe"], limit)
        self.assertFalse(r["base"]["passed"])
        self.assertTrue(r["trial"]["passed"])
        with patch.object(process, "evaluate", wraps=process.evaluate) as evaluate:
            r = rcwa_compare.compare(dict(c, dose=0.), 3, 5)
        self.assertEqual(evaluate.call_count, 2)
        self.assertEqual(r["trial"]["status"], "失印")

    def test_replay_original_target_and_assist_guard(self):
        goal = layout.raster(self.c)
        actual = np.roll(goal, 1, axis=1)
        bars = np.zeros_like(goal, dtype=bool)
        bars[64, 64] = True
        replay = layout.replay(dict(c=self.c, mask=actual, goal=goal, sraf=bars))
        with patch.object(process, "run", wraps=process.run) as run:
            r = rcwa_compare.compare(replay, 3, 5)
        self.assertEqual(run.call_count, 2)
        for call in run.call_args_list:
            self.assertEqual(call.args[0]["pattern"], "V")
            np.testing.assert_array_equal(call.args[1], actual)
            np.testing.assert_array_equal(call.kwargs["target_mask"], goal)
            np.testing.assert_array_equal(call.kwargs["assist_mask"], bars)
        self.assertTrue(r["trial"]["valid"])
        self.assertFalse(r["trial"]["passed"])
        self.assertIn("辅助区", r["trial"]["reason"])

    def test_local_order_not_synthesized_order(self):
        for method in ("tiles", "hybrid"):
            c = dict(self.c, rcwa_method=method, rcwa_tile_nm=64.)
            r = rcwa_compare.compare(c, 1, 2)
            self.assertEqual(r["required"], 1)
            self.assertIn("局部周期 63.75 nm", r["scope"])
            self.assertIn("全域精度", r["scope"])
            self.assertEqual(r["base"]["h"], 1)
            self.assertGreater(r["rms"], 0.)
            if method == "hybrid":
                self.assertIn("未选区", r["scope"])
                self.assertIn("3/9", r["trial"]["reason"])
            else:
                self.assertIn("9/9", r["trial"]["reason"])

    def test_preflight_and_limits(self):
        with patch.object(layout, "raster") as raster, patch.object(process, "run") as run:
            for c, low, high, message in (
                    (dict(self.c, em_on=False), 3, 5, "启用 RCWA"),
                    (self.c, 1, 5, "至少需要"),
                    (self.c, 3, 3, "高于"),
                    (self.c, 4, 3, "高于"),
                    (self.c, 20, 20, "上限"),
                    (self.c, 19, 21, "1 至 20"),
                    (dict(self.c, size=830.), 19, 20, "上限"),
                    (dict(self.c, size=900.), 19, 20, "超过"),
                    (dict(self.c, source="custom", source_points=[[0,0,1],[.8,0,.01]]),
                     2, 4, "至少需要")):
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    rcwa_compare.compare(c, low, high)
            raster.assert_not_called()
            run.assert_not_called()
        r = rcwa_compare.compare(self.c, 19, precision.MAX_ORDER)
        self.assertEqual(r["trial"]["h"], precision.MAX_ORDER)

    def test_only_analytic_or_wrong_order(self):
        with self.assertRaisesRegex(ValueError, "解析解"):
            rcwa_compare.compare(dict(self.c, mask_height=0.), 3, 5)
        run = process.run

        def wrong_order(*args, **kwargs):
            result = run(*args, **kwargs)
            result["rcwa_reports"][0]["order"] = 2
            return result

        with patch.object(process, "run", side_effect=wrong_order):
            with self.assertRaisesRegex(ValueError, "不符"):
                rcwa_compare.compare(self.c, 3, 5)

    def test_cancel_before_and_between_solves(self):
        with patch.object(layout, "raster") as raster, self.assertRaises(InterruptedError):
            rcwa_compare.compare(self.c, 3, 5, cancel=lambda: True)
        raster.assert_not_called()
        progress = []
        with patch.object(rcwa, "solve", wraps=rcwa.solve) as solve, self.assertRaises(InterruptedError):
            rcwa_compare.compare(self.c, 3, 5, progress=lambda p, m: progress.append(p),
                                 cancel=lambda: bool(progress and progress[-1] >= .49))
        self.assertEqual(solve.call_count, 1)


if __name__ == "__main__":
    unittest.main()
