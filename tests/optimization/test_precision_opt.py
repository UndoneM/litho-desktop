"""V2 优化的独立物理复算。用小视场实际求解，保留完整光源与九工况。"""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import maximum_filter

from litho.core import precision
from litho.imaging import layout, optics, resist, source
from litho.optimization import illumination_solve as illum
from litho.optimization import optimize


class PrecisionOpt(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((48, 48))
        self.mask[8:40, 20:28] = 1
        self.c = dict(n=48, size=64., compute_backend="cpu", scan_on=False,
                      mask3d_on=False, mask_rule="free", dose=60., opt_df=12., opt_de=.1,
                      smo_on=True, smo_mode="locked", opc_on=True, sraf_on=True, rounds=1,
                      source="custom", source_points=[[-.45, 0, 1], [.1, .1, 0], [.35, .18, 2]],
                      source_jones=[[[1., 0], [0., 0]], [[0., 0], [1., 0]]],
                      polarization="unpolarized", jones_on=True, tmm_on=False,
                      em_on=True, rcwa_order=2, opt_verify_top_k=2)
        self.log = []

    def solve(self, c, mask=None):
        return optimize.run(c, self.mask if mask is None else mask,
                            lambda f, msg: self.log.append((f, msg)), None)

    def replay(self, c, mask, pts, metrics, bars=None):
        cfg = dict(c, source="custom", source_points=pts, stochastic_on=False)
        engine = optics.Optics(cfg, mask)
        target = self.mask > .5
        losses, errors, peak = [], [], 0.
        self.assertEqual(len(metrics["conditions"]), 9)
        for sample in metrics["conditions"]:
            image = engine.image(sample["focus"])
            dev = resist.develop(cfg, image, sample["dose"])
            losses.append(np.mean((target-dev["resist"])**2))
            errors.append(np.count_nonzero(target != dev["binary"])*(cfg["size"]/cfg["n"])**2)
            self.assertAlmostEqual(errors[-1], sample["error_nm2"])
            if bars is not None:
                guard = maximum_filter(bars, 3, mode="wrap")
                self.assertFalse(dev["binary"][guard].any())
                peak = max(peak, dev["latent"][guard].max()/dev["threshold"])
        self.assertAlmostEqual(metrics["loss"], np.mean(losses), places=12)
        self.assertAlmostEqual(metrics["worst_nm2"], max(errors))
        self.assertAlmostEqual(metrics["sraf_peak"], peak)
        self.assertLessEqual(peak, .9)

    def test_joint_replay_every_accepted_stage(self):
        c = deepcopy(self.c)
        r = self.solve(c)
        self.assertEqual(self.c, c)
        base, smo, opc, assist = r["history"]
        self.assertTrue(all(h["accepted"] for h in (smo, opc, assist)))
        self.assertTrue(r["sraf"].any())
        self.assertEqual(smo["screened"], 0)
        for h in (opc, assist):
            self.assertGreater(h["screened"], h["tested"])
            self.assertEqual(h["tested"], 2)
        self.assertEqual(sorted(x for x, _ in self.log), [x for x, _ in self.log])
        self.assertTrue(any("预筛" in s and "复核" in s for _, s in self.log))
        pts = r["source_points"]
        np.testing.assert_array_equal(np.array(pts)[:, :2], source.samples(c)[:, :2])
        self.replay(c, self.mask, r["initial_source_points"], base)
        self.replay(c, self.mask, pts, smo)
        self.replay(c, r["mask"] - r["sraf"], pts, opc)
        self.replay(c, r["mask"], pts, assist, r["sraf"])
        full = self.solve(dict(c, opt_verify_top_k=0))
        self.assertGreater(full["after"]["rejected_print"], 0)
        self.assertGreater(full["after"]["tested"], assist["tested"])
        np.testing.assert_array_equal(full["mask"], r["mask"])
        ample = self.solve(dict(c, opt_verify_top_k=30))
        self.assertFalse(any(h["screened"] for h in ample["history"][1:]))
        np.testing.assert_array_equal(ample["mask"], full["mask"])

    def test_transparent_absorber_cannot_accept_thin_mask_gain(self):
        # 吸收层等同真空，真实 RCWA 清场与图案无关。薄掩模预筛仍有强对比。
        c = dict(self.c, smo_on=False, absorber_n=1., absorber_k=0.)
        thin = self.solve(dict(c, em_on=False))
        self.assertLess(thin["after"]["loss"], thin["before"]["loss"])
        r = self.solve(c)
        self.assertGreater(r["history"][1]["tested"], 0)
        self.assertFalse(any(h["accepted"] for h in r["history"][1:]))
        np.testing.assert_array_equal(r["mask"], self.mask)
        np.testing.assert_allclose(optics.Optics(c, self.mask).image(), 1., atol=1e-12)

    def test_per_beam_material_angle_polarization_and_clear(self):
        # 用两次独立单源求解重建多源图像，单源归一化须先乘回各自清场。
        c = dict(self.c, rounds=0)
        for delta in ({}, {"angle": 12.}, {"absorber_n": .97}, {"absorber_k": .01},
                      {"ml_pairs": 10}, {"source_jones": c["source_jones"][::-1]},
                      {"tmm_on": True}):
            with self.subTest(delta=delta):
                cfg = dict(c, **delta)
                pts = source.samples(cfg)
                images, throughput = [], []
                for point, state in zip(pts, cfg["source_jones"]):
                    one = dict(cfg, source_points=[point.tolist()], source_jones=[state])
                    engine = optics.Optics(one, self.mask)
                    images.append(engine.image())
                    throughput.append(engine.clear)
                if not delta:
                    ref = np.asarray(images)
                else:
                    self.assertTrue(np.all(np.max(np.abs(ref-images), axis=(1, 2)) > 1e-6))
                expected = np.average(images, axis=0, weights=pts[:, 2]*throughput)
                multi = optics.Optics(cfg, self.mask)
                np.testing.assert_allclose(multi.clear_by_source, throughput, rtol=1e-12)
                np.testing.assert_allclose(multi.image(), expected, atol=1e-12)
                r = self.solve(cfg)
                self.replay(cfg, self.mask, r["source_points"], r["before"])

    def test_measured_jones_free_smo_denominator(self):
        table = np.zeros((2, 2, 2, 2, 2))
        table[:, :, 0, 0, 0] = [.2, 1.]
        table[:, :, 1, 1, 0] = .8
        c = dict(self.c, em_on=False, apo_on=False, source_jones=[], polarization="x",
                 jones_map=table.tolist(), smo_mode="grid", smo_steps=3, opc_on=False,
                 sraf_on=False, precision_mode="high")
        with patch.object(illum, "_objective", wraps=illum._objective) as obj:
            r = self.solve(c)
        xy = np.asarray(r["source_basis"])
        expected = (.6 + .4*xy[:, 0])**2
        np.testing.assert_allclose(obj.call_args_list[0].args[2], expected/expected.mean())
        self.assertGreater(r["after"]["tested"], 0)
        self.replay(c, self.mask, r["source_points"], r["after"])

    def test_locked_table_and_direction_changes(self):
        c = self.c
        for mode in ("grid", "annulus", "legacy"):
            with self.assertRaisesRegex(ValueError, "source_jones.*locked"):
                self.solve(dict(c, smo_mode=mode))
        with self.assertRaisesRegex(ValueError, "source_jones.*正权"):
            self.solve(dict(c, smo_on=False, source_jones=c["source_jones"][:1]))
        fixed = self.solve(dict(c, smo_on=False))
        np.testing.assert_allclose(fixed["source_points"], source.samples(c))
        self.replay(c, fixed["mask"], fixed["source_points"], fixed["after"], fixed["sraf"])
        # 关闭 Jones 时保留旧表，不能影响自由搜索。
        self.solve(dict(c, jones_on=False, em_on=False, smo_mode="grid", smo_steps=1,
                        opc_on=False, sraf_on=False))

    def test_manual_jones_and_legacy_locked(self):
        c = dict(self.c, em_on=False, smo_expand=False, source_jones=np.asarray(self.c["source_jones"]))
        del c["smo_mode"], c["jones_on"]
        r = self.solve(c)
        self.assertNotIn("jones_on", c)
        np.testing.assert_array_equal(np.array(r["source_points"])[:, :2], source.samples(c)[:, :2])
        cfg = dict(self.c, em_on=False)
        self.replay(cfg, r["mask"], r["source_points"], r["after"],
                    r["sraf"] if r["sraf"].any() else None)

    def test_rcwa_failure_is_not_replaced_by_preview(self):
        real = optics.Optics
        calls = []

        def checked(cfg, mask, cancel=None):
            calls.append(cfg["em_on"])
            if cfg["em_on"] and not np.array_equal(mask, self.mask):
                raise RuntimeError("RCWA 求解失败")
            return real(cfg, mask, cancel=cancel)

        with patch.object(optics, "Optics", checked), self.assertRaisesRegex(RuntimeError, "RCWA"):
            self.solve(dict(self.c, smo_on=False))
        self.assertTrue(calls[0] and calls[-1])
        self.assertIn(False, calls)

    def test_rcwa_search_coverage_and_legacy_expansion(self):
        c = dict(self.c, source_jones=[], source="point", rcwa_order=1, smo_steps=3,
                 opc_on=False, sraf_on=False, smo_seed="preset")
        for mode in ("grid", "annulus"):
            r = self.solve(dict(c, smo_mode=mode))
            pool = illum.basis(mode)
            valid = precision.required_orders(c, pool) <= 1
            self.assertGreater(r["before"]["excluded_directions"], 0)
            np.testing.assert_array_equal(r["source_basis"], pool[valid])
            self.assertTrue(np.all(precision.required_orders(c, r["source_points"]) <= 1))
            self.replay(c, self.mask, r["source_points"], r["after"])
        r = self.solve(dict(c, smo_mode="legacy"))
        self.assertGreater(r["after"]["rejected_coverage"], 0)
        self.assertTrue(any("未覆盖" in s for _, s in self.log))

    def test_preflight_and_cancel_before_solving(self):
        c = self.c
        with patch.object(optics, "Optics") as engine:
            for delta, message in (({"rcwa_order": 8}, "rcwa_order"),
                                   ({"rcwa_order": 1}, "固定光源"),
                                   ({"size": 512., "rcwa_order": 7}, "上限 7"),
                                   ({"smo_mode": "grid", "source_jones": [], "size": 256.}, "搜索池"),
                                   ({"opt_verify_top_k": -1}, "opt_verify_top_k")):
                with self.assertRaisesRegex(ValueError, message):
                    self.solve(dict(c, **delta))
            with self.assertRaisesRegex(ValueError, "二值"):
                self.solve(c, self.mask*.7)
            messages = []
            with self.assertRaises(InterruptedError):
                optimize.run(c, self.mask, lambda f, msg: messages.append(msg),
                             lambda: any("耗时" in msg for msg in messages))
            engine.assert_not_called()

    def test_high_benchmark_with_trace(self):
        c = precision.benchmark()
        mask = layout.raster(c)
        r = self.solve(c, mask)
        self.assertTrue(c["trace_on"] and c["tmm_on"] and c["em_on"])
        image = optics.Optics(dict(c, source="custom", source_points=r["source_points"]),
                              r["mask"]).image(c["focus"])
        dev = resist.develop(c, image, c["dose"])
        self.assertAlmostEqual(r["after"]["loss"], np.mean(((mask >= .5)-dev["resist"])**2))


if __name__ == "__main__":
    unittest.main()
