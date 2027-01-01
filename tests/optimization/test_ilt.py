"""小周期格点实算。独立复算优化窗口，不据此推断工艺良率或最小曲率。"""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi

from litho.imaging import optics, resist
from litho.optimization import adjoint, ilt, mask_rules, optimize


class InverseOPC(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((64, 64))
        self.mask[12:52, 27:37] = 1
        self.c = dict(n=64, size=128., source="custom",
                      source_points=[[-.45, 0, 1], [.35, .18, 2]],
                      mask3d_on=False, scan_on=False, opt_df=12., opt_de=.1,
                      focus=0., dose=60., rounds=1, opc_on=True, mask_rule="free")
        self.log = []

    def solve(self, c):
        self.log.clear()
        return optimize.run(c, self.mask, lambda f, s: self.log.append((f, s)), None)

    def replay(self, c, result):
        cfg = dict(c, source="custom", source_points=result["source_points"], stochastic_on=False)
        after = result["after"]
        engine = optics.Optics(cfg, result["mask"])
        guard = ndi.maximum_filter(result["sraf"], 3, mode="wrap")
        losses, errors, peak = [], [], 0.
        focus, dose = c["focus"], c["dose"]
        for f in (focus, focus-c["opt_df"], focus+c["opt_df"]):
            image = engine.image(f)
            for d in (dose, dose*(1-c["opt_de"]), dose*(1+c["opt_de"])):
                row = after["conditions"][len(errors)]
                self.assertEqual((row["focus"], row["dose"]), (f, d))
                dev = resist.develop(cfg, image, d)
                errors.append(np.count_nonzero(dev["binary"] != self.mask)*(c["size"]/c["n"])**2)
                self.assertAlmostEqual(row["full_error_nm2"], errors[-1])
                losses.append(np.mean((dev["resist"]-self.mask)**2))
                if guard.any():
                    self.assertFalse(dev["binary"][guard].any())
                    peak = max(peak, dev["latent"][guard].max()/dev["threshold"])
        self.assertEqual(len(after["conditions"]), 9)
        self.assertAlmostEqual(after["loss"], np.mean(losses), places=12)
        self.assertAlmostEqual(after["worst_nm2"], max(errors))
        self.assertAlmostEqual(after["sraf_peak"], peak)
        self.assertLessEqual(peak, .9)
        for key in ("loss", "error_nm2", "worst_nm2", "full_error_nm2", "full_worst_nm2"):
            self.assertTrue(np.all(np.diff([r[key] for r in result["history"]]) <= 0))
        self.assertTrue(np.isin(result["mask"], [0., 1.]).all())
        json.dumps(result["history"], allow_nan=False)

    def test_joint_uses_current_beams_main_and_fixed_assists(self):
        for method in ("ilt", "curve"):
            with self.subTest(method=method):
                c = dict(self.c, opc_method=method, mask_rule="regular", smo_on=True,
                         smo_mode="locked", sraf_on=True, rounds=2, stochastic_on=True)
                original = deepcopy(c)
                with patch.object(adjoint, "loss_gradient", wraps=adjoint.loss_gradient) as grad:
                    r = self.solve(c)
                self.assertEqual(original, c)
                self.assertEqual(grad.call_count, 12)
                _, source, edge, bars, source2, edge2, _ = r["history"]
                self.assertTrue(source["accepted"] and edge["accepted"] and bars["accepted"])
                self.assertFalse(source2["accepted"])
                self.assertNotEqual(r["source_points"], r["initial_source_points"])
                self.assertGreater(edge["rejected_geometry"], 0)
                self.assertEqual(edge2["opc_method"], method)
                for call in grad.call_args_list:
                    cfg, a, target = call.args
                    self.assertEqual(cfg["source"], "custom")
                    self.assertEqual(cfg["source_points"], r["source_points"])
                    np.testing.assert_array_equal(target, self.mask)
                    self.assertTrue(np.all((0 <= a) & (a <= 1)))
                np.testing.assert_array_equal(grad.call_args_list[0].args[1], self.mask)
                second = grad.call_args_list[1].args[1]
                self.assertAlmostEqual(np.max(abs(second-self.mask)), .15)
                restart = grad.call_args_list[6].args[1]
                first = self.solve(dict(c, rounds=1))
                self.assertTrue(first["sraf"].any())
                np.testing.assert_array_equal(restart, first["mask"])
                for call in grad.call_args_list[6:]:
                    self.assertTrue(np.all(call.args[1][first["sraf"]] == 1))
                self.assertTrue(mask_rules.valid(r["mask"]-r["sraf"], r["sraf"], 5, 4, 3))
                self.replay(c, r)

    def test_free_binary_and_radius(self):
        solutions = []
        for method, radius in (("ilt", 4.), ("curve", 4.), ("curve", 8.)):
            c = dict(self.c, opc_method=method, curve_radius=radius, mask_min_width=500.)
            r = self.solve(c)
            self.assertTrue(r["after"]["accepted"])
            self.assertLess(r["after"]["loss"], r["before"]["loss"])
            self.replay(c, r)
            self.assertFalse(any(np.array_equal(x, r["mask"]) for x in solutions))
            solutions.append(r["mask"])

    def test_regular_curve_projection_preserves_minimum_shoulders(self):
        self.mask.fill(0)
        self.mask[16:48, 26:38] = 1
        c = dict(self.c, source="point", dose=35., opt_df=0., opt_de=0.,
                 opc_method="curve", mask_rule="regular")
        r = self.solve(c)
        self.assertTrue(r["after"]["accepted"])
        self.assertLess(r["after"]["error_nm2"], r["before"]["error_nm2"])
        self.assertTrue(mask_rules.valid(r["mask"], r["sraf"], 5, 4, 3))
        parts = list(mask_rules._components(r["mask"] >= .5))
        self.assertEqual(len(parts), 1)
        self.assertFalse(parts[0][2].all())

    def test_shadow_and_hard_resist_replayed(self):
        for method in ("ilt", "curve"):
            c = dict(self.c, opc_method=method, mask3d_on=True, resist_on=False)
            r = self.solve(c)
            self.assertTrue(r["after"]["accepted"])
            self.replay(c, r)

    def test_rcwa_top_k_with_jones_and_transparent_absorber(self):
        self.mask = np.zeros((48, 48))
        self.mask[8:40, 20:28] = 1
        for method in ("ilt", "curve"):
            c = dict(self.c, n=48, size=64., opc_method=method, em_on=True,
                     rcwa_order=2, rcwa_adaptive=False, opt_verify_top_k=2, jones_on=True, polarization="unpolarized",
                     source_jones=[[[1., 0], [0., 0]], [[0., 0], [1., 0]]])
            r = self.solve(c)
            self.assertTrue(r["after"]["accepted"])
            self.assertEqual(r["after"]["tested"], 2)
            self.assertGreater(r["after"]["screened"], 2)
            self.assertTrue(np.all(np.diff([f for f, _ in self.log]) >= 0))
            self.replay(c, r)
            transparent = dict(c, absorber_n=1., absorber_k=0.)
            r = self.solve(transparent)
            self.assertFalse(r["after"]["accepted"])
            self.assertEqual(r["after"]["rejection_reasons"]["损失未下降"], 2)
            self.assertTrue(any("未采纳原因" in s for _, s in self.log))
            np.testing.assert_array_equal(r["mask"], self.mask)
            self.replay(transparent, r)

    def test_strict_rectangles_and_roi(self):
        self.mask = np.roll(self.mask, -14, axis=1)
        self.mask[12:52, 44:54] = 1
        for method in ("ilt", "curve"):
            c = dict(self.c, opc_method=method, mask_rule="strict", pattern="HV", target="H")
            r = self.solve(c)
            self.assertTrue(r["after"]["accepted"])
            np.testing.assert_array_equal(r["mask"][:, 32:], self.mask[:, 32:])
            self.assertTrue(mask_rules.valid(r["mask"], r["sraf"], 5, 4, 3))
            parts = list(mask_rules._components(r["mask"] > .5))
            self.assertEqual(len(parts), 2)
            self.assertTrue(all(view.all() for _, _, view in parts))

    def test_periodic_contour_and_islands(self):
        a = self.mask.astype(bool)
        a[22:30, 30:34] = False
        smooth = ndi.gaussian_filter(a.astype(float), 1., mode="wrap")
        expected = ilt._raster(smooth, .5)
        self.assertFalse(expected[25, 31])
        self.assertTrue(expected[18, 31])
        shift = (-25, -33)
        rolled = np.roll(smooth, shift, (0, 1))
        np.testing.assert_array_equal(ilt._raster(rolled, .5), np.roll(expected, shift, (0, 1)))
        a = np.roll(a, -27, axis=1)
        trial = a.copy()
        trial[15:23, -2:] = True
        self.assertTrue(ilt.anchored(a, trial))
        trial[15:23, -6:-4] = True
        self.assertFalse(ilt.anchored(a, trial))
        self.assertFalse(ilt.anchored(~a, ~trial))
        split = a.copy()
        split[32:36] = False
        self.assertFalse(ilt.anchored(a, split))
        self.assertFalse(ilt.anchored(split, a))

    def test_classic_default_off_and_cancellation(self):
        with patch.object(adjoint, "loss_gradient", side_effect=AssertionError):
            first = self.solve(self.c)
            explicit = self.solve(dict(self.c, opc_method="classic"))
            self.assertEqual(first["history"], explicit["history"])
            np.testing.assert_array_equal(first["mask"], explicit["mask"])
            self.assertEqual(len(self.solve(dict(self.c, opc_method="ilt", opc_on=False))["history"]), 1)
        events = []
        with self.assertRaises(InterruptedError):
            optimize.run(dict(self.c, opc_method="curve"), self.mask,
                         lambda f, msg: events.append(msg), lambda: bool(events and "伴随 2/" in events[-1]))
        blank = optimize.run(dict(self.c, opc_method="ilt"), self.mask*0, None, None)
        self.assertFalse(blank["after"]["accepted"])
        self.assertTrue(blank["after"]["rejection_reasons"])

    def test_parameters_and_bad_gradient(self):
        c = dict(self.c, opc_method="curve")
        for key, value in (("opc_method", "bad"), ("ilt_steps", 0), ("ilt_steps", 1.5),
                           ("ilt_steps", 101), ("ilt_step", True), ("ilt_step", .0009), ("ilt_step", 1.1),
                           ("curve_radius", .09), ("curve_radius", 201), ("curve_radius", np.nan)):
            with self.assertRaisesRegex(ValueError, key):
                self.solve(dict(c, **{key: value}))
        with patch.object(adjoint, "loss_gradient", return_value=(1., self.mask*np.nan)):
            with self.assertRaisesRegex(ValueError, "梯度"):
                self.solve(c)


if __name__ == "__main__":
    unittest.main()
