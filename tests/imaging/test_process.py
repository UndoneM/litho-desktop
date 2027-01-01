"""工艺窗口的解析剖面、真实成像及回调测试。运行 python -m unittest tests.imaging.test_process。"""
import unittest
from unittest.mock import patch

import numpy as np

import litho.imaging.layout as layout
import litho.imaging.process as process
import litho.imaging.resist as resist


class ProcessTest(unittest.TestCase):
    def setUp(self):
        self.c = dict(n=128, size=128, pattern="V", count=1, cd=16, length=80,
                      blur=0, threshold=20, focus_span=0)
        self.mask = layout.raster(self.c)
        self.x = np.arange(128)[None, :] - 63.5

    def profile(self, width, shift=0.):
        # 剂量 40 时阈值为 0.5，交点恰为 shift ± width/2。
        a = np.clip(.5 + (width/2-abs(self.x-shift))/8, 0, 1)
        return np.broadcast_to(a, self.mask.shape).copy()

    def simulate(self, images, **options):
        c = dict(self.c, **options)
        with patch("litho.imaging.process.Optics") as engine:
            engine.return_value.image.side_effect = images
            return process.run(c, self.mask)

    def test_defaults_and_keys(self):
        mask = layout.raster({})
        out = process.run({}, mask)
        self.assertEqual(set(out), {"focus", "dose", "images", "best", "found", "cd",
                                    "ler", "lwr", "epe", "passed", "error", "dof",
                                    "limits", "clipped", "dof_interp", "limits_interp"})
        np.testing.assert_array_equal(out["focus"], np.arange(-80, 81, 20))
        self.assertTrue((np.diff(out["dose"]) > 0).all())
        self.assertTrue(out["passed"][out["best"]])
        fixed = process.run({"dose": 40}, mask)
        np.testing.assert_array_equal(fixed["dose"], [40.])
        self.assertEqual(out["images"].shape, (9, 256, 256))
        self.assertEqual(out["passed"].dtype, np.bool_)
        self.assertTrue(out["found"])
        self.assertTrue(np.isfinite(out["cd"][out["best"]]))
        self.assertIsInstance(out["dof"], float)
        for k in ("cd", "ler", "lwr", "epe", "error"):
            self.assertEqual(out[k].shape, (9, len(out["dose"])))
            self.assertEqual(out[k].dtype, np.float64)

    def test_exact_tolerance_and_nonfinite_cd(self):
        def group(cd):
            return dict(cd=cd, valid=True, epe=1, ler=2, lwr=3)

        for h, v in [(18, 22), (22, 18), (20, np.nan), (np.inf, 20), (20, 0)]:
            with self.subTest(h=h, v=v), patch.object(
                    resist, "measure", return_value=dict(H=group(h), V=group(v))):
                summary, _ = process.metrics({}, None, None)
                if h in (18, 22):
                    self.assertTrue(summary["passed"])
                    self.assertEqual(summary["error"], .1)
                else:
                    self.assertFalse(summary["valid"])
                    self.assertFalse(summary["passed"])
                    self.assertEqual(summary["error"], np.inf)
                    self.assertTrue(np.isnan(summary["cd"]))

        for width in (14.4, 17.6, np.nextafter(17.6, np.inf)):
            with patch.object(resist, "measure", return_value={"V": group(width)}):
                v, _ = process.metrics(self.c, None, None)
                self.assertEqual(v["passed"], width <= 17.6)
                self.assertEqual(v["passed"], v["error"] <= .1)

    def test_worst_selected_line(self):
        h = dict(valid=True, cd=20., cd_min=18., cd_max=22., epe=2.)
        v = dict(valid=True, cd=20., cd_min=17., cd_max=21., epe=1.)
        with patch.object(resist, "measure", return_value=dict(H=h, V=v)):
            summary, _ = process.metrics({}, None, None)
            self.assertFalse(summary["passed"])
            self.assertEqual(summary["cd"], 17.)
            self.assertEqual(summary["error"], .15)
            self.assertTrue(process.metrics(dict(target="H"), None, None)[0]["passed"])
            v["cd_min"] = np.nan
            self.assertFalse(process.metrics({}, None, None)[0]["valid"])

    def test_directional_failure(self):
        c = dict(n=128, pattern="HV", blur=0, threshold=20)
        mask = layout.raster(c)
        for kept, region in (("H", np.s_[:, :64]), ("V", np.s_[:, 64:])):
            image = np.zeros_like(mask)
            image[region] = mask[region]
            _, summary, groups = process.evaluate(c, image, 40, mask)
            self.assertTrue(groups[kept]["valid"])
            self.assertFalse(summary["valid"] or summary["passed"])
            self.assertTrue(all(np.isnan(summary[k]) for k in ("cd", "ler", "lwr", "epe")))
            only = dict(c, target=kept)
            self.assertTrue(process.evaluate(only, image, 40, mask)[1]["passed"])
            with patch("litho.imaging.process.Optics") as engine:
                engine.return_value.image.return_value = image
                r = process.run(dict(only, focus_span=0, dose_mode="auto"), mask)
                self.assertAlmostEqual(r["dose"][r["best"][1]], 40.)
                self.assertTrue(r["passed"][r["best"]])

    def test_matrix_against_selected_line_extremes(self):
        for target in ("H", "V", "both"):
            c = dict(n=128, pattern="HV", target=target, dose_mode="range",
                     dose_min=30, dose_max=50, dose_steps=5, focus_steps=3, focus_span=40)
            mask = layout.raster(c)
            out = process.run(c, mask)
            dirs = "HV" if target == "both" else target
            for i, image in enumerate(out["images"]):
                for j, dose in enumerate(out["dose"]):
                    m = resist.measure(c, mask, resist.develop(c, image, dose))
                    if not all(m[k]["valid"] for k in dirs):
                        self.assertFalse(out["passed"][i, j])
                        self.assertTrue(np.isnan(out["cd"][i, j]))
                        continue
                    widths = [m[k][key] for k in dirs for key in ("cd_min", "cd_max")]
                    worst = max(widths, key=lambda width: abs(width-20))
                    self.assertAlmostEqual(out["cd"][i, j], worst)
                    self.assertAlmostEqual(out["error"][i, j], abs(worst-20)/20)
                    self.assertEqual(out["passed"][i, j], all(18 <= w <= 22 for w in widths))

    def test_range_matches_independent_development(self):
        for opts in (dict(blur=2), dict(blur=18), dict(resist_on=False)):
            c = dict(n=128, focus=5., focus_span=30., focus_steps=3, stochastic_on=True,
                     dose_mode="range", dose_min=25., dose_max=55., dose_steps=7, **opts)
            mask = layout.raster(c)
            original = mask.copy()
            log = []
            with patch.object(resist, "develop", wraps=resist.develop) as develop:
                r = process.run(c, mask, lambda f, msg: log.append(f))
                self.assertEqual(develop.call_count, 3)
            self.assertTrue(c["stochastic_on"])
            np.testing.assert_array_equal(mask, original)
            np.testing.assert_array_equal(r["focus"], [-25., 5., 35.])
            np.testing.assert_array_equal(r["dose"], np.arange(25., 56., 5.))
            self.assertEqual(log, sorted(log))
            self.assertEqual((log[0], log[-1]), (0., 1.))
            cfg = dict(c, stochastic_on=False)
            for i, image in enumerate(r["images"]):
                for j, dose in enumerate(r["dose"]):
                    v = process.evaluate(cfg, image, dose, mask)[1]
                    for key in ("cd", "ler", "lwr", "epe", "error", "passed"):
                        np.testing.assert_allclose(r[key][i, j], v[key], atol=1e-11)

    def test_auto_narrow_window_and_different_focus_scales(self):
        # 两个焦面的可测区分别只有约 0.01% 宽，最优剂量相差三个数量级。
        profile = .5 + 1e-5*(8-abs(self.x))
        field = np.broadcast_to(profile, self.mask.shape)
        r = self.simulate([field/1000, field, self.mask*0], focus_steps=3, focus_span=20,
                          dose_mode="auto", dose_min=1, dose_max=2, tolerance=1e-8)
        self.assertTrue(r["passed"][r["best"]])
        self.assertEqual(r["focus"][r["best"][0]], 0.)
        self.assertAlmostEqual(r["dose"][r["best"][1]], 40.)
        self.assertTrue((np.diff(r["dose"]) > 0).all())
        dim = self.simulate([field/1000], dose_mode="auto")
        self.assertAlmostEqual(dim["dose"][dim["best"][1]], 40000., places=5)

    def test_per_line_cd_and_balanced_auto(self):
        # 三条线中一根过宽，两根偏窄。方向均值恰好达标。
        c = dict(self.c, count=3, gap=20, tolerance=.1)
        mask = layout.raster(c)
        field = np.maximum.reduce([
            self.profile(14, -36), self.profile(20), self.profile(14, 36)])
        _, worst, groups = process.evaluate(c, field, 40, mask)
        self.assertEqual(worst["cd"], 20)
        self.assertFalse(worst["passed"])
        self.assertEqual(groups["V"]["cd"], 16)
        self.assertEqual(groups["V"]["cd_min"], 14)
        self.assertEqual(groups["V"]["cd_max"], 20)
        with patch("litho.imaging.process.Optics") as engine:
            engine.return_value.image.return_value = field
            r = process.run(dict(c, dose_mode="auto"), mask)
        self.assertTrue(r["found"])
        self.assertFalse(r["passed"].any())
        # 令最宽和最窄的线分别变成 19 和 13，最坏误差缩小到 3 nm。
        self.assertAlmostEqual(r["error"][r["best"]], 3/16)

    def test_auto_inclusive_peak(self):
        # 平顶图恰在曝光阈值时，首末亮像素中心相距 15 nm。
        r = self.simulate([self.mask], cd=15, tolerance=0, dose_mode="auto")
        self.assertEqual(r["dose"][r["best"][1]], 20.)
        self.assertEqual(r["error"][r["best"]], 0.)
        self.assertTrue(r["passed"][r["best"]])

    def test_auto_diffused_boundary(self):
        # 扩散后临界像素可能因舍入而跌破阈值，最终结果须能用实际曝光复现。
        c = dict(n=128, size=256, pattern="HV", target="V", source="quad",
                 radius=0, source_count=8, scan_count=3, length=110, blur=2,
                 focus_span=40, focus_steps=3, dose_mode="auto")
        mask = layout.raster(c)
        r = process.run(c, mask)
        i, j = r["best"]
        v = process.evaluate(c, r["images"][i], r["dose"][j], mask)[1]
        self.assertTrue(v["valid"])
        self.assertEqual(r["passed"][i, j], v["passed"])
        self.assertAlmostEqual(r["cd"][i, j], v["cd"])

    def test_custom_off_center_optimum(self):
        # 目标边缘在 ±8 nm，14 nm 剖面在该处的单位剂量响应为 0.375。
        field = self.profile(14) * self.mask.any(axis=1)[:, None]
        r = self.simulate([field], pattern="custom", dose_mode="auto",
                          dose=32, tolerance=1e-12)
        self.assertAlmostEqual(r["dose"][r["best"][1]], 20/.375, places=9)
        self.assertLess(r["epe"][r["best"]], 1e-11)
        self.assertTrue(r["passed"][r["best"]])

    def test_focus_center_and_resolution(self):
        r = self.simulate([self.mask]*3, focus=.1, focus_span=80, focus_steps=3, dose=40)
        self.assertEqual(r["focus"][1], .1)
        for opts in (dict(focus=1e18, focus_span=1),
                     dict(dose_mode="range", dose_min=40, dose_max=np.nextafter(40., 41.))):
            with self.subTest(**opts), patch("litho.imaging.process.Optics") as engine:
                with self.assertRaises(ValueError):
                    process.run(dict(self.c, **opts), self.mask)
                engine.assert_not_called()

    def test_progress_details(self):
        for dark in (False, True):
            log = []
            with patch("litho.imaging.process.Optics") as engine:
                engine.return_value.image.return_value = self.mask*(not dark)
                r = process.run(dict(self.c, dose_mode="auto"), self.mask,
                                lambda f, msg: log.append((f, msg)))
            fractions, messages = zip(*log)
            self.assertTrue(np.all(np.diff(fractions) >= 0))
            self.assertEqual((fractions[0], fractions[-1]), (0., 1.))
            self.assertIn("无可测剂量" if dark else "候选剂量", " ".join(messages))
            self.assertIn("剂量 13/13", messages[-2])
            self.assertIn(f"合格 {r['passed'].sum()}/13", messages[-1])
            self.assertIn("无可测点" if dark else "最佳离焦", messages[-1])

    def test_auto_split_opening(self):
        field = self.profile(16)
        field[:, 77] = .49  # 小副峰让部分剂量下的剖面产生两个开口
        r = self.simulate([field], dose_mode="auto", dose=44.)
        self.assertAlmostEqual(r["dose"][r["best"][1]], 40.)
        self.assertAlmostEqual(r["cd"][r["best"]], 16.)
        self.assertFalse(process.evaluate(self.c, field, 44, self.mask)[1]["valid"])

    def test_auto_joint_minimax(self):
        c = dict(n=128, pattern="HV", dose_mode="auto", focus_span=0,
                 dose_min=1, dose_max=2, dose_steps=18, stochastic_on=True)
        mask = layout.raster(c)
        log = []
        r = process.run(c, mask, lambda f, msg: log.append(f))
        self.assertEqual(log, sorted(log))
        self.assertEqual((log[0], log[-1]), (0., 1.))
        i, j = r["best"]
        self.assertTrue(r["passed"][i, j])
        d = r["dose"][j]
        self.assertGreater(d, 2.)
        cfg = dict(c, stochastic_on=False)
        _, v, by_dir = process.evaluate(cfg, r["images"][i], d, mask)
        lo = min(by_dir[k]["cd_min"] for k in ("H", "V"))
        hi = max(by_dir[k]["cd_max"] for k in ("H", "V"))
        self.assertAlmostEqual(lo + hi, 40.)
        self.assertAlmostEqual(r["error"][i, j], v["error"])
        for factor in (.999, 1.001):
            near = process.evaluate(cfg, r["images"][i], d*factor, mask)[1]
            self.assertLess(v["error"], near["error"])

    def test_custom_target_and_dot(self):
        c = dict(self.c, pattern="custom", dose_mode="auto", cd=30, tolerance=.02)
        with patch("litho.imaging.process.Optics") as engine:
            engine.return_value.image.return_value = self.profile(16) * self.mask.any(axis=1)[:, None]
            # OPC 后的掩模用于成像，计量依旧使用原始 16 nm 目标。
            r = process.run(c, np.roll(self.mask, 5, axis=1), target_mask=self.mask)
        self.assertAlmostEqual(r["cd"][r["best"]], 16., places=5)
        self.assertAlmostEqual(r["epe"][r["best"]], 0., places=5)
        self.assertTrue(r["passed"][r["best"]])
        dot = dict(self.c, pattern="dot")
        m = layout.raster(dot)
        v = process.evaluate(dot, m, 40, m)[1]
        self.assertTrue(v["passed"])
        self.assertTrue(np.isnan(v["ler"]) and np.isnan(v["lwr"]))

    def test_custom_full_field_through_optics(self):
        # 原目标外多出一整块。中心弦仍在 2 nm 容差内。
        c = dict(n=256, size=256, pattern="custom", cd=20, tolerance=.1,
                 source="point", polarization="scalar", mask3d_on=False,
                 flare_on=False, oob_on=False, jitter_on=False, apo_on=False,
                 resist_on=False, threshold=10, dose=40, focus_span=0)
        goal = np.zeros((256, 256))
        goal[108:148, 108:148] = 1
        mask = goal.copy()
        mask[30:70, 30:70] = 1
        r = process.run(c, mask, target_mask=goal)
        dev, v, groups = process.evaluate(c, r["images"][0], 40, goal)
        self.assertEqual(dev["binary"][30:70, 30:70].sum(), 1374)
        self.assertLess(max(groups[k]["epe"] for k in ("H", "V")), 2)
        self.assertGreater(v["epe"], 80)
        self.assertTrue(r["found"] and v["valid"])
        self.assertFalse(v["passed"] or r["passed"].any())
        self.assertEqual(r["epe"][0, 0], v["epe"])
        self.assertIsNone(r["limits"])

    def test_custom_limits_and_auto_overprint(self):
        # 线端外多印 24 nm，不能用正确的主体 CD 掩盖。
        r = self.simulate([self.profile(16)], pattern="custom", dose=40)
        self.assertEqual(r["epe"][0, 0], 24)
        self.assertFalse(r["passed"].any())
        field = np.roll(self.mask, 1, axis=0)
        for tol, limit, ok in [(.1, 0, True), (.1, 1, True), (.1, .9, False),
                               (.05, 0, False), (.05, 2, False)]:
            r = self.simulate([field], pattern="custom", dose=40, tolerance=tol,
                              epe_limit=limit)
            self.assertEqual(r["passed"][0, 0], ok)
        # 标称剂量恰好会印出远处副峰，略降剂量可避免。
        field = self.mask.copy()
        field[5:10, 5:10] = .5
        r = self.simulate([field], pattern="custom", dose_mode="auto", dose=40)
        self.assertTrue(r["passed"][r["best"]])
        self.assertLess(r["dose"][r["best"][1]], 40)

    def test_epe_limit_direction_and_boundary(self):
        field = self.profile(16, 4)
        for limit, ok in [(0, True), (4, True), (np.nextafter(4., 0.), False)]:
            c = dict(self.c, epe_limit=limit)
            v = process.evaluate(c, field, 40, self.mask)[1]
            self.assertEqual(v["cd"], 16)
            self.assertEqual(v["epe"], 4)
            self.assertEqual(v["passed"], ok)
            self.assertEqual(v["error"] <= .1, ok)
        h = dict(valid=True, cd=16, epe=1)
        for epe in (5, np.nan):
            with patch.object(resist, "measure", return_value=dict(H=h, V=dict(h, epe=epe))):
                c = dict(self.c, pattern="HV", epe_limit=4)
                self.assertTrue(process.metrics(dict(c, target="H"), None, None)[0]["passed"])
                self.assertFalse(process.metrics(c, None, None)[0]["passed"])

    def test_epe_disabled_compatibility_and_all_failed(self):
        images = [self.profile(16, 5)] * 3
        options = dict(focus_span=20, focus_steps=3, dose_mode="auto")
        legacy = self.simulate(images, **options)
        disabled = self.simulate(images, epe_limit=0, **options)
        limited = self.simulate(images, epe_limit=4, **options)
        self.assertEqual(set(legacy), set(limited))
        for key in legacy:
            np.testing.assert_equal(legacy[key], disabled[key], err_msg=key)
        self.assertTrue(legacy["passed"][legacy["best"]])
        self.assertTrue(limited["found"])
        self.assertFalse(limited["passed"].any())
        self.assertIsNone(limited["limits_interp"])
        self.assertEqual(limited["dof"], 0)
        self.assertEqual(limited["dof_interp"], 0)

    def test_epe_window_and_auto(self):
        r = self.simulate([self.profile(16, s) for s in (6, 2, 6)],
                          focus_span=20, focus_steps=3, dose_mode="range",
                          dose_min=39, dose_max=41, dose_steps=3, epe_limit=4)
        self.assertEqual(r["best"], (1, 1))
        self.assertEqual(r["limits"], (0., 0.))
        np.testing.assert_allclose(r["limits_interp"], [-10, 10])
        # 局部窄颈使最优平均 CD 对应的 EPE 超限。可行剂量区间很窄。
        field = self.profile(16)
        field[64] = self.profile(12)[64]
        opts = dict(dose_mode="auto", dose=40, tolerance=.15)
        original = self.simulate([field], **opts)
        self.assertGreater(original["epe"][original["best"]], 1.9)
        r = self.simulate([field], epe_limit=1.00001, **opts)
        self.assertTrue(r["passed"][r["best"]])
        self.assertAlmostEqual(r["epe"][r["best"]], 1.)
        self.assertAlmostEqual(r["dose"][r["best"][1]], 20/.375)

    def test_dof_interp_two_crossings(self):
        # CD 容差 2 nm。左侧在 -16 与 -6 的中点，右侧在 14 到 24 的 1/3 处。
        r = self.simulate([self.profile(w) for w in (13, 15, 16, 17, 20)],
                          focus=4, focus_span=20, focus_steps=5, tolerance=.125,
                          dose_mode="range", dose_min=30, dose_max=50, dose_steps=3)
        self.assertEqual(r["best"], (2, 1))
        self.assertEqual(r["limits"], (-6., 14.))
        self.assertEqual(r["dof"], 20.)
        self.assertFalse(r["clipped"])
        np.testing.assert_allclose(r["limits_interp"], (-11., 14+10/3))
        self.assertAlmostEqual(r["dof_interp"], 25+10/3)
        self.assertIsInstance(r["dof_interp"], float)

    def test_dof_interp_single_pass_and_exact_boundary(self):
        for tol, width in ((.125, 10.), (0., 0.)):
            r = self.simulate([self.profile(w) for w in (12, 16, 20)],
                              focus_span=10, focus_steps=3, dose=40, tolerance=tol)
            self.assertEqual(r["dof"], 0.)
            self.assertEqual(r["limits_interp"], (-width/2, width/2))
            self.assertEqual(r["dof_interp"], width)

    def test_dof_interp_missing_neighbor(self):
        # 失效点外还有超差点，不得跨过失效点寻找交点。
        images = [self.profile(12), self.mask*0, self.profile(16),
                  self.profile(17), self.profile(19)]
        for sign in (1, -1):
            log = []
            with patch("litho.imaging.process.Optics") as engine:
                engine.return_value.image.side_effect = images[::sign]
                r = process.run(dict(self.c, focus_span=20, focus_steps=5,
                                     dose=40, tolerance=.125), self.mask,
                                lambda f, msg: log.append(msg))
            self.assertFalse(r["clipped"])
            self.assertEqual(r["dof"], 10.)
            self.assertEqual(r["limits_interp"], tuple(sorted((0., sign*15.))))
            self.assertEqual(r["dof_interp"], 15.)
            self.assertIn("左侧邻点缺测" if sign == 1 else "右侧邻点缺测", log[-1])

    def test_dof_contiguous_and_clipped(self):
        r = self.simulate([self.profile(w) for w in (16, 17, 19, 17, 17, 17, 17)],
                          focus=4, focus_span=30, focus_steps=7, dose_mode="fixed")
        self.assertEqual(r["best"], (0, 0))
        self.assertEqual(r["limits"], (-26., -16.))
        self.assertEqual(r["dof"], 10.)
        self.assertTrue(r["clipped"])
        np.testing.assert_allclose(r["limits_interp"], (-26., -13.))
        self.assertAlmostEqual(r["dof_interp"], 13.)
        self.assertEqual(process.window(r["focus"], r["passed"][:, 0], 4), (3, 6))
        self.assertIsNone(process.window(r["focus"], r["passed"][:, 0], 2))
        r = self.simulate([self.profile(16)], focus=7, focus_steps=1, focus_span=20, dose=40)
        self.assertEqual(r["limits"], (7., 7.))
        self.assertEqual(r["limits_interp"], (7., 7.))
        self.assertEqual(r["dof_interp"], 0.)
        self.assertEqual(r["dof"], 0.)

    def test_unmeasurable_and_out_of_tolerance(self):
        for mode in ("auto", "range", "fixed"):
            c = dict(self.c, dose_mode=mode, focus_span=40, focus_steps=3)
            r = process.run(c, self.mask*0)
            self.assertFalse(r["found"] or r["passed"].any() or r["clipped"])
            self.assertEqual(r["focus"][r["best"][0]], 0.)
            self.assertIsNone(r["limits"])
            self.assertIsNone(r["limits_interp"])
            self.assertEqual(r["dof_interp"], 0.)
            self.assertEqual(r["dof"], 0.)
            self.assertTrue(np.isinf(r["error"]).all() and np.isnan(r["cd"]).all())
        r = self.simulate([self.profile(20)], dose_mode="fixed")
        self.assertTrue(r["found"])
        self.assertFalse(r["passed"].any())
        self.assertEqual(r["error"][0, 0], .25)
        self.assertIsNone(r["limits"])
        self.assertIsNone(r["limits_interp"])
        self.assertEqual(r["dof_interp"], 0.)

    def test_cancellation(self):
        with patch("litho.imaging.process.Optics") as engine, self.assertRaises(InterruptedError):
            process.run({}, self.mask, cancel=lambda: True)
        engine.assert_not_called()
        c = dict(self.c, dose_mode="auto")
        for phase in ("传播计算", "自动搜索", "显影计量"):
            log = []
            with self.subTest(phase=phase), self.assertRaises(InterruptedError):
                process.run(c, self.mask, lambda f, msg: log.append(msg),
                            lambda: bool(log and log[-1].startswith(phase)))
            self.assertFalse(any(msg.startswith("工艺窗口计算完成") for msg in log))
        calls = []

        def cancel():
            calls.append(1)
            return len(calls) >= 12

        with self.assertRaises(InterruptedError):
            process.run(dict(self.c, dose_mode="fixed"), self.mask, cancel=cancel)

    def test_reject_bad_inputs(self):
        for opts in (dict(n=2048, focus_steps=200, focus_span=10),
                     dict(dose_mode="range", dose_max=25), dict(dose_mode="unknown"),
                     dict(dose_mode="auto", dose_steps=0), dict(focus_span=-1),
                     dict(tolerance=np.inf), dict(cd=0), dict(target="X"), dict(dose=-1),
                     dict(epe_limit=-1), dict(epe_limit=np.nan), dict(epe_limit=np.inf)):
            with self.subTest(**opts), self.assertRaises(ValueError):
                process.run(dict(self.c, **opts), self.mask)


if __name__ == "__main__":
    unittest.main()
