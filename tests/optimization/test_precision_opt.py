"""V2 优化的独立物理复算。用小视场实际求解，保留完整光源与九工况。"""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import maximum_filter

from litho.core import precision
from litho.imaging import compute_backend, layout, optics, resist, source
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
                      em_on=True, rcwa_order=2, rcwa_adaptive=False, opt_verify_top_k=2)
        self.log = []

    def solve(self, c, mask=None):
        return optimize.run(c, self.mask if mask is None else mask,
                            lambda f, msg: self.log.append((f, msg)), None)

    def replay(self, c, mask, pts, metrics, bars=None):
        cfg = dict(c, source="custom", source_points=pts, stochastic_on=False)
        engine = optics.Optics(cfg, mask)
        target = self.mask > .5
        losses, errors, peak = [], [], 0.
        f, df = cfg.get("focus", 0.), cfg["opt_df"]
        self.assertEqual([s["focus"] for s in metrics["conditions"]],
                         [f]*3 + [f-df]*3 + [f+df]*3)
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

    def test_signed_focus_in_screening_and_replay(self):
        # 标称焦面偏离零点，避免正负焦面互换后九工况平均损失仍相同。
        image = optics.Optics.image
        for method in ("full", "tiles", "hybrid"):
            with self.subTest(method=method):
                c = dict(self.c, rcwa_method=method, rcwa_tile_nm=48., rcwa_overlap=.125)
                losses = []
                for focus in (23., -23.):
                    c["focus"] = focus
                    previews = []

                    def tracked(engine, focus=0.):
                        if not engine.electromagnetic.em:
                            previews.append(focus)
                        return image(engine, focus)

                    with patch.object(optics.Optics, "image", tracked):
                        r = self.solve(c)
                    self.assertTrue(previews)
                    self.assertEqual(set(previews), {focus})
                    losses.append(r["before"]["loss"])
                    self.replay(c, self.mask, r["initial_source_points"], r["before"])
                    self.replay(c, r["mask"], r["source_points"], r["after"],
                                r["sraf"] if r["sraf"].any() else None)
                self.assertNotAlmostEqual(*losses, places=6)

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
            valid = precision.solver_orders(c, pool) <= 1
            self.assertGreater(r["before"]["excluded_directions"], 0)
            np.testing.assert_array_equal(r["source_basis"], pool[valid])
            self.assertTrue(np.all(precision.solver_orders(c, r["source_points"]) <= 1))
            self.replay(c, self.mask, r["source_points"], r["after"])
        r = self.solve(dict(c, smo_mode="legacy"))
        self.assertGreater(r["after"]["rejected_coverage"], 0)
        self.assertTrue(any("未覆盖" in s for _, s in self.log))

    def test_backend_in_screening_and_verification(self):
        c = dict(self.c, compute_backend="auto", rcwa_method="hybrid", rcwa_order=1,
                 size=96., rcwa_tile_nm=48., rcwa_overlap=.125, rcwa_fraction=.4,
                 dose=40., rcwa_tol=.002, rcwa_adaptive=False)
        # 模拟自动模式缺少 CUDA。成像与优化的 FFT 均需保留调用者的后端选择。
        settings = {k: v for k, v in c.items() if k.startswith("rcwa_") or k == "compute_backend"}
        with patch.object(compute_backend, "_get_gpu", return_value=None), patch.object(
                optics, "Optics", wraps=optics.Optics) as build:
            self.solve(c)
            with patch.object(compute_backend, "fft2", wraps=compute_backend.fft2) as transform:
                filtered = optimize._smooth(self.mask, 10, c["compute_backend"])
                self.assertEqual(transform.call_count, 2)
                for call in transform.call_args_list:
                    self.assertEqual(call.args[1]["compute_backend"], "auto")
        np.testing.assert_allclose(filtered, optimize._smooth(self.mask, 10), atol=1e-14)
        modes = []
        for call in build.call_args_list:
            cfg = call.args[0]
            modes.append(cfg["em_on"])
            self.assertEqual({k: cfg[k] for k in settings}, settings)
        self.assertIn(False, modes)
        self.assertTrue(modes[0] and modes[-1])

    def test_full_max_order_clear_field(self):
        # 均匀开口有解析解，实际传入第 20 阶，无需构造稠密的二维模态系统。
        c = dict(self.c, n=128, size=832., source="point", source_jones=[],
                 rcwa_order=20, rounds=0)
        self.assertEqual(precision.required_order(c), 20)
        r = self.solve(c, np.ones((128, 128)))
        self.assertEqual(r["before"]["worst_nm2"], 0.)

    def test_local_joint_replay(self):
        # 全域不能覆盖两个固定源。局部求解保留原逐源偏振，复核所有焦面和剂量。
        for method in ("tiles", "hybrid"):
            with self.subTest(method=method):
                c = dict(self.c, size=96., rcwa_method=method, rcwa_order=1,
                         rcwa_tile_nm=48., rcwa_overlap=.125, rcwa_fraction=.4,
                         dose=40., opt_verify_top_k=2)
                beams = source.samples(c)
                self.assertTrue(np.all(precision.required_orders(c, beams) > 1))
                self.assertTrue(np.all(precision.solver_orders(c, beams) <= 1))
                original = deepcopy(c)
                r = self.solve(c)
                self.assertEqual(c, original)
                self.assertFalse(any("未收敛" in s for _, s in self.log))
                base, smo, opc, assist = r["history"]
                self.assertTrue(all(h["accepted"] for h in (smo, opc, assist)))
                self.assertTrue(r["sraf"].any())
                self.assertEqual(smo["screened"], 0)
                for h in (opc, assist):
                    self.assertGreater(h["screened"], 2)
                    self.assertEqual(h["tested"], 2)
                np.testing.assert_array_equal(np.asarray(r["source_points"])[:, :2], beams[:, :2])
                compute_backend.clear_response_cache()
                self.replay(c, self.mask, r["initial_source_points"], base)
                self.replay(c, self.mask, r["source_points"], smo)
                self.replay(c, r["mask"] - r["sraf"], r["source_points"], opc)
                self.replay(c, r["mask"], r["source_points"], assist, r["sraf"])

    def test_local_pool_and_legacy_expansion(self):
        c = dict(self.c, source_jones=[], source="point", size=120., rcwa_order=1,
                 rcwa_tile_nm=60., rcwa_overlap=.125, rcwa_method="hybrid",
                 smo_seed="preset", smo_steps=2, opc_on=False, sraf_on=False)
        pool = illum.basis("grid")
        self.assertGreater(precision.required_orders(c, pool).min(), 1)
        keep = precision.solver_orders(c, pool) <= 1
        self.assertTrue(keep.any() and not keep.all())
        r = self.solve(dict(c, smo_mode="grid"))
        np.testing.assert_array_equal(r["source_basis"], pool[keep])
        self.assertEqual(r["before"]["excluded_directions"], int((~keep).sum()))
        self.replay(c, self.mask, r["source_points"], r["after"])
        r = self.solve(dict(c, smo_mode="legacy"))
        self.assertGreater(r["after"]["tested"], 0)
        self.assertGreater(r["after"]["rejected_coverage"], 0)
        self.replay(c, self.mask, r["source_points"], r["after"])
        with self.assertRaisesRegex(ValueError, "固定光源"):
            self.solve(dict(c, source="custom", source_points=[[1., 0., 1.]]))

    def test_cache_across_local_settings(self):
        # 固定掩模和照明，依次切换配置，再分别清空缓存独立复算。
        base = dict(self.c, size=96., rounds=0, rcwa_order=2, rcwa_tile_nm=48.,
                    rcwa_overlap=.125, rcwa_method="hybrid", rcwa_fraction=.12)
        configs = [dict(base, **delta) for delta in (
            {"rcwa_method": "tiles"}, {}, {"rcwa_fraction": .7},
            {"rcwa_overlap": .25}, {"rcwa_tile_nm": 54.},
            {"rcwa_adaptive": True, "rcwa_tol": .02})]
        self.addCleanup(compute_backend.clear_response_cache)
        compute_backend.clear_response_cache()
        results = [self.solve(c)["before"] for c in configs]
        self.assertNotAlmostEqual(results[0]["loss"], results[1]["loss"], places=8)
        for c, expected in zip(configs, results):
            with self.subTest(config=c):
                compute_backend.clear_response_cache()
                self.replay(c, self.mask, source.samples(c).tolist(), expected)

    def test_adaptive_warning_survives_cache_hit(self):
        c = dict(self.c, rounds=0, rcwa_adaptive=True, rcwa_tol=1e-6, opt_verify_top_k=0)
        compute_backend.clear_response_cache()
        self.addCleanup(compute_backend.clear_response_cache)
        cold = self.solve(c)
        stats = compute_backend.response_cache_info()
        self.log.clear()
        warm = self.solve(c)
        self.assertGreater(compute_backend.response_cache_info()["hits"], stats["hits"])
        self.assertEqual(warm["before"]["rcwa_report"], cold["before"]["rcwa_report"])
        self.replay(c, self.mask, warm["source_points"], warm["before"])
        self.assertEqual(compute_backend.response_cache_info()["misses"], stats["misses"])
        self.assertIn("未收敛", self.log[-1][1])
        with self.assertWarnsRegex(UserWarning, "未收敛"):
            optimize.run(c, self.mask, None, None)

        # 九工况和多个候选共享提醒，未收敛仍按配置复核，不用预筛图代替。
        self.log.clear()
        c.update(rounds=1, rcwa_method="hybrid", rcwa_tile_nm=48., opt_verify_top_k=1)
        r = self.solve(c)
        self.assertEqual(sum("候选排序可能受影响" in s for _, s in self.log), 1)
        self.assertIn("未收敛", self.log[-1][1])
        self.replay(c, r["mask"], r["source_points"], r["after"],
                    r["sraf"] if r["sraf"].any() else None)

    def test_preflight_and_cancel_before_solving(self):
        c = self.c
        with patch.object(optics, "Optics") as engine:
            self.assertEqual(precision.MAX_ORDER, 20)
            for delta, message in (({"rcwa_order": 21}, "rcwa_order"),
                                   ({"rcwa_order": 1}, "固定光源"),
                                   ({"size": 1024., "rcwa_order": 20}, "上限 20"),
                                   ({"rcwa_method": "other"}, "RCWA"),
                                   ({"rcwa_adaptive": 1}, "rcwa_adaptive"),
                                   ({"rcwa_tol": 0}, "rcwa_tol"),
                                   ({"rcwa_tile_nm": 7}, "rcwa_tile_nm"),
                                   ({"rcwa_overlap": .41}, "rcwa_overlap"),
                                   ({"rcwa_fraction": 0}, "rcwa_fraction"),
                                   ({"smo_mode": "grid", "source_jones": [], "size": 256.}, "搜索池"),
                                   ({"opt_verify_top_k": -1}, "opt_verify_top_k")):
                with self.assertRaisesRegex(ValueError, message):
                    self.solve(dict(c, **delta))
            with self.assertRaisesRegex(ValueError, "二值"):
                self.solve(c, self.mask*.7)
            for order in (8, 20):
                messages = []
                with self.assertRaises(InterruptedError):
                    optimize.run(dict(c, rcwa_order=order), self.mask,
                                 lambda f, msg: messages.append(msg),
                                 lambda: any("耗时" in msg for msg in messages))
                self.assertIn(f"±{order}", messages[-1])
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
