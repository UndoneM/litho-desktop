"""在项目目录用 python -m unittest tests.optimization.test_optimize 运行。"""
import json
import unittest

import numpy as np
from scipy.ndimage import maximum_filter

import litho.imaging.optics as optics
import litho.optimization.optimize as optimize
import litho.imaging.resist as resist
import litho.imaging.source as source


class Optimization(unittest.TestCase):
    def setUp(self):
        self.c = dict(n=128, size=256, smo_on=True, opc_on=True, sraf_on=True, rounds=2)
        self.a = np.zeros((128, 128))
        self.a[30:98, 58:70] = 1

    def verify(self, c, a, r):
        points = np.array(r["source_points"])
        self.assertAlmostEqual(points[:, 2].sum(), 1)
        self.assertTrue((points[:, 2] >= 0).all())
        engine = optics.Optics(dict(c, source="custom", source_points=points.tolist()), r["mask"])
        guard = maximum_filter(r["sraf"], 3, mode="wrap")
        losses = []
        roi = optimize._region(c, len(a))
        for m in r["after"]["conditions"]:
            dev = resist.develop(dict(c, stochastic_on=False), engine.image(m["focus"]), m["dose"])
            goal = a >= .5
            printed = dev["binary"]
            losses.append(np.mean((goal[roi]-dev["resist"][roi])**2))
            self.assertEqual((c.get("size", 256)/len(a))**2*np.count_nonzero(printed != goal), m["full_error_nm2"])
            self.assertEqual(m["error_nm2"], m["over_nm2"]+m["under_nm2"])
            if guard.any():
                self.assertFalse(printed[guard].any())
                self.assertLessEqual(dev["latent"][guard].max(), .9*dev["threshold"])
        self.assertAlmostEqual(r["after"]["loss"], np.mean(losses))
        for key in ("loss", "error_nm2", "full_error_nm2", "worst_nm2", "full_worst_nm2"):
            self.assertTrue((np.diff([h[key] for h in r["history"]]) <= 0).all())
        json.dumps(r["history"], allow_nan=False)

    def test_joint(self):
        self.c["mask_rule"]="free"
        log = []
        old = self.a.copy()
        cfg = self.c.copy()
        r = optimize.run(self.c, self.a, lambda f, msg: log.append(f), lambda: False)
        self.assertEqual(self.c, cfg)
        np.testing.assert_array_equal(old, self.a)
        self.assertEqual((log[0], log[-1]), (0, 1))
        self.assertEqual(log, sorted(log))
        self.verify(cfg, old, r)
        self.assertLess(r["after"]["error_nm2"], r["before"]["error_nm2"])
        self.assertNotEqual(source.samples(cfg).tolist(), r["source_points"])
        self.assertTrue(r["sraf"].any())

    def test_signed_focus_with_known_wavefront(self):
        # 轴上点源、正弦振幅光栅只含 0、±1 级。正 Z4 使两侧焦面的强度不再对称。
        n = 64
        c = dict(n=n, size=54., na=.375, wavelength=13.5, source="point",
                 scan_on=False, polarization="scalar", mask3d_on=False, apo_on=False,
                 flare_on=False, oob_on=False, jitter_on=False, resist_on=False,
                 aberration_on=True, coeff=[0., 0., 0., .8] + [0.]*60,
                 opt_df=15., dose=40., threshold=12., rounds=0)
        x = 2*np.pi*(np.arange(n)+.5)/n
        mask = np.tile(.5 + .5*np.cos(x), (n, 1))
        # 直接合成相对零级的场。朝物镜为正，ΔZ = -f，传播与波前相位相加。
        sine = c["wavelength"]/c["size"]
        q = np.sqrt(1-sine**2)
        wave = 2*np.sqrt(3)*c["coeff"][3]*(sine/c["na"])**2
        for focus in (40., -40.):
            with self.subTest(focus=focus):
                result = optimize.run(dict(c, focus=focus), mask, None, None)["before"]
                planes = [focus, focus-15., focus+15.]
                self.assertEqual([s["focus"] for s in result["conditions"]], planes)
                errors = []
                for f in planes:
                    phase = 2*np.pi/c["wavelength"] * (f*(1-q) + wave)
                    intensity = abs(.5 + .5*np.cos(x)*np.exp(1j*phase))**2
                    printed = intensity*c["dose"] >= c["threshold"]
                    errors.append(np.mean(printed != (mask[0] >= .5)))
                np.testing.assert_allclose([s["error_nm2"] for s in result["conditions"]],
                                           np.array(errors)*c["size"]**2)
                self.assertAlmostEqual(result["loss"], np.mean(errors))

    def test_window_with_perfect_nominal(self):
        a = np.zeros((64, 64))
        a[:, 24:28] = 1
        c = dict(n=64, size=256, source="point", smo_on=True, rounds=1,
                 resist_on=False, dose=41, opt_de=.4)
        log = []
        r = optimize.run(c, a, lambda f, msg: log.append((f, msg)), None)
        self.verify(c, a, r)
        before, after = r["before"], r["after"]
        self.assertEqual(before["error_nm2"], 0)
        self.assertLess(after["loss"], before["loss"])
        self.assertEqual(sum("候选" in msg for _, msg in log), after["tested"])
        self.assertTrue(any("采纳"+after["method"] in msg and "最坏" in msg
                            and "损失" in msg for _, msg in log))
        self.assertTrue(np.all(np.diff([f for f, _ in log]) > 0))

    def test_sraf_stagnation(self):
        log = []
        c = dict(n=128, source="point", sraf_on=True, rounds=6)
        r = optimize.run(c, np.zeros_like(self.a), lambda f, msg: log.append(msg), None)
        self.assertEqual([h["round"] for h in r["history"]], [0, 1, 2])
        self.assertIn("提前结束", log[-2])
        self.assertEqual(log[-1], "优化完成")

    def test_cancel_at_candidate(self):
        log = []
        with self.assertRaises(InterruptedError):
            optimize.run(self.c, self.a, lambda f, msg: log.append(msg),
                         lambda: bool(log and "候选" in log[-1]))
        self.assertIn("候选 1", log[-1])

    def test_custom(self):
        a = self.a.T.copy()
        a[15:64, 25:40] = 1
        a[25:35, 30:36] = 0
        a[58, :] = .45
        c = dict(self.c, mask_rule="free", pattern="custom", target="V", focus=-13, opt_df=20,
                 opt_de=.08, source="point", smo_expand=False, stochastic_on=True, rounds=1)
        r = optimize.run(c, a, None, None)
        self.verify(c, a, r)
        self.assertEqual(len(r["after"]["conditions"]), 9)
        self.assertEqual(r["source_points"], [[0, 0, 1]])

    def test_auto_expand(self):
        a = self.a.copy()
        a[30:98, 56:72] = 1
        c = dict(n=128, source="point", smo_on=True, rounds=1)
        r = optimize.run(c, a, None, None)
        self.verify(c, a, r)
        self.assertGreater(len(r["source_points"]), 1)
        self.assertLess(r["after"]["error_nm2"], r["before"]["error_nm2"])
        np.testing.assert_array_equal(r["mask"], a)

    def test_reactivate(self):
        points = [[.9, 0, 1], [0, .28, 0], [0, -.28, 0]]
        c = dict(n=128, source="custom", source_points=points, smo_on=True, rounds=1)
        before = json.dumps(c)
        r = optimize.run(c, self.a, None, None)
        self.verify(c, self.a, r)
        self.assertTrue(any(abs(y) == .28 and w > 0 for x, y, w in r["source_points"]))
        self.assertLess(r["after"]["error_nm2"], r["before"]["error_nm2"])
        locked = optimize.run(dict(c, smo_expand=False), self.a, None, None)
        self.assertEqual(locked["source_points"], points[:1])
        self.assertEqual(json.dumps(c), before)

    def test_reweight_only(self):
        c = dict(n=128, source="custom", smo_on=True, smo_expand=False, rounds=1,
                 source_points=[[.9, 0, 1], [0, 0, 1], [0, .28, 0]])
        r = optimize.run(c, self.a, None, None)
        self.verify(c, self.a, r)
        result = np.asarray(r["source_points"])
        np.testing.assert_array_equal(result[:, :2], source.samples(c)[:, :2])
        self.assertGreater(result[1, 2], .5)
        self.assertLess(r["after"]["error_nm2"], r["before"]["error_nm2"])

    def test_dark_start(self):
        for points in ([], [[.8, 0, 0], [-.8, 0, 0]]):
            c = dict(n=128, source="custom", source_points=points, smo_on=True, rounds=1)
            r = optimize.run(c, self.a, None, None)
            self.verify(c, self.a, r)
            self.assertGreater(r["after"]["tested"], 0)
            with self.assertRaises(ValueError):
                optimize.run(dict(c, smo_expand=False), self.a, None, None)

    def test_opc_ends(self):
        c = dict(n=128, source="point", opc_on=True, rounds=1, mask_rule="free")
        line = np.zeros_like(self.a)
        line[30:98, 59:69] = 1
        square = np.zeros_like(line)
        square[30:42, 30:42] = 1
        for a, kind in ((line, "锤头"), (line.T, "锤头"), (square, "角点")):
            with self.subTest(kind=kind):
                r = optimize.run(c, a, None, None)
                self.verify(c, a, r)
                self.assertEqual(r["after"]["method"], kind)
                self.assertLess(r["after"]["error_nm2"], r["before"]["error_nm2"])
                self.assertFalse(r["sraf"].any())

    def test_sraf_only(self):
        a = np.zeros_like(self.a)
        a[30:98, 60:68] = 1
        c = dict(n=128, sraf_on=True, opt_df=10, opt_de=.1, rounds=1)
        r = optimize.run(c, a, None, None)
        self.verify(c, a, r)
        self.assertEqual(len(r["after"]["conditions"]), 9)
        self.assertTrue(r["sraf"].any())
        self.assertFalse(maximum_filter(r["sraf"], 5, mode="wrap")[a > 0].any())
        np.testing.assert_array_equal(r["mask"], a+r["sraf"])
        np.testing.assert_allclose(r["source_points"], source.samples(c))
        self.assertLess(r["after"]["error_nm2"], r["before"]["error_nm2"])

    def test_roi(self):
        a = np.roll(self.a, -32, axis=1)
        a[:, 64:] = a[:, :64]
        c = dict(self.c, pattern="HV", target="H")
        r = optimize.run(c, a, None, None)
        np.testing.assert_array_equal(r["mask"][:, 64:], a[:, 64:])
        self.verify(c, a, r)

    def test_constant(self):
        for v in (0., 1.):
            a = np.full_like(self.a, v)
            r = optimize.run(dict(self.c, source="point"), a, None, None)
            np.testing.assert_array_equal(r["mask"], a)
            self.assertEqual(r["after"]["error_nm2"], 0)

    def test_off(self):
        c = dict(n=128)
        r = optimize.run(c, self.a, None, None)
        np.testing.assert_array_equal(r["mask"], self.a)
        self.assertEqual(len(r["history"]), 1)
        self.verify(c, self.a, r)

    def test_invalid(self):
        for k, v in (("size", 0), ("dose", np.inf), ("opt_de", 1), ("rounds", -1),
                     ("n", 128.5), ("n", np.inf), ("size", 1e200), ("size", 1e-200),
                     ("focus", np.nan), ("rounds", 1.5), ("target", "X")):
            with self.assertRaises(ValueError):
                optimize.run(dict(self.c, **{k:v}), self.a, None, None)
        for a in (self.a[:-1], self.a+1, self.a-1, self.a*np.nan, self.a+1j):
            with self.assertRaises(ValueError):
                optimize.run(self.c, a, None, None)

    def test_periodic(self):
        a = np.zeros_like(self.a)
        a[:, 0] = 1
        strips = list(optimize._assist_trials(a, a > 0, a > 1, a, 2, 40, 0))
        self.assertTrue(strips)
        for b in strips:
            self.assertFalse(b[:, -2:].any())
            np.testing.assert_array_equal(b[:, 1:], b[:, :0:-1])
        smooth = optimize._smooth(a, 10)
        self.assertAlmostEqual(float(smooth.sum()), float(a.sum()))
        np.testing.assert_allclose(smooth[:, 1], smooth[:, -1])

    def test_large(self):
        a = np.repeat(np.repeat(self.a, 8, axis=0), 8, axis=1)
        c = dict(self.c, n=1024, rounds=1)
        r = optimize.run(c, a, None, None)
        self.verify(c, a, r)
        self.assertGreater(r["history"][1]["tested"], 0)

    def test_cancel(self):
        calls = []
        with self.assertRaises(InterruptedError):
            optimize.run(self.c, self.a, lambda f, msg: calls.append(f), lambda: len(calls)>2)


if __name__ == "__main__":
    unittest.main()

