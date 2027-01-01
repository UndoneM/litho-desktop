"""成像 ETC 的真实传播、约束、几何回退和跨网格复用。"""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from litho.imaging import layout, optics, resist
from litho.scanning import scan, wafer_imaging


def config(scheme="1", **settings):
    p = dict(extent="single", scheme=scheme, surface="flat")
    p.update(settings)
    return dict(image_etc_on=True, scan12c=p, pattern="H", n=128, source="point",
                dose=40., compute_backend="cpu")


class ImageETC(unittest.TestCase):
    def test_curve_matches_independent_slit_exposure(self):
        weights = np.tile([1., 3., 0.], (13, 1)).T
        weights[:, 6] = [0., 1., 4.]
        c = config(samples=3, slit_map_on=True, slit_map=weights)
        rows = np.zeros((3, 64))
        rows[:, 3] = [-.25, .1, .22]
        rows[:, 8] = [.02, -.03, .05]
        c.update(field_coeff=rows, scan_tilt=7., drift_y=1.5, dose=38.,
                 image_etc_span=28., image_etc_steps=5)
        plan = scan.run(c)
        r = plan["image_etc"]
        axis = np.linspace(-28, 28, 5)
        assert_array_equal(r["focus_nm"], axis)
        mask = layout.raster(c)
        # 对每个缝内位置独立传播，再按扫描中心列光强积分，避免沿用查表路径。
        pos = np.array([-2/3, 0., 2/3])
        w = np.array([0., .2, .8])
        offset = w @ (7*pos-4*np.sqrt(3)/.33**2*rows[:, 3])
        models = [optics.Optics(dict(c, coeff=row, field_coeff=[], scan_count=2,
                                    scan_on=True, profile="custom", weights=[0., 1.],
                                    scan_tilt=0., drift_y=3*y), mask)
                  for y, row in zip(pos, rows)]
        for i, z in enumerate(axis):
            image = sum(a*m.image(z-offset+7*y) for a, m, y in zip(w, models, pos))
            item = resist.measure(c, mask, resist.develop(c, image, 38.))["all"]
            self.assertEqual(item["valid"], r["valid"][i])
            assert_allclose([r["cd_nm"][i], r["epe_nm"][i]], [item["cd"], item["epe"]],
                            atol=1e-10, equal_nan=True)
        self.assertTrue(r["valid"].any())

    def test_real_cd_gain_and_geometric_cost(self):
        c = dict(config(), image_epe_weight=0.)
        old = dict(c, image_etc_on=False)
        base = scan.run(old, grid="exposure")
        grid = scan.run(c, grid="exposure")
        info = grid["image_etc"]
        goal = info["target_focus_nm"]
        self.assertGreater(abs(goal), 10.)
        self.assertEqual(info["changed_fields"], 1)
        self.assertLess(info["optimized"]["loss"], info["baseline"]["loss"])
        self.assertAlmostEqual(info["optimized"]["nce_rms_nm"], abs(goal))
        assert_allclose(grid["focus_ma"], goal, atol=1e-8)
        assert_allclose(grid["nce"], goal, atol=1e-8)
        assert_allclose(grid["trajectory"][0][:, 2], -goal, atol=1e-8)
        before = wafer_imaging.local(old, base, 123)
        after = wafer_imaging.local(c, grid, 123)
        self.assertLess(abs(after["cd"]-20.), abs(before["cd"]-20.)/2)
        self.assertAlmostEqual(after["effective_focus"], goal)
        self.assertGreater(after["epe"], before["epe"])
        for change in (dict(image_epe_weight=1.), dict(image_focus_weight=100.), dict(dose=30.)):
            report = scan.run(dict(c, **change))["image_etc"]
            self.assertEqual(report["target_focus_nm"], 0.)
            self.assertEqual(report["changed_fields"], 0)

    def test_stage_limits_and_unprintable_fallback(self):
        c = dict(config(mode="z", z_limit=4.), focus=24.)
        r = scan.run(c)
        self.assertTrue(r["fields"][0].limited)
        path = r["trajectory"][0]
        assert_array_equal(path[:, 3:], 0.)
        self.assertLessEqual(abs(path[:, 2]).max(), 4.+1e-10)
        self.assertGreater(abs(path[:, 2]).max(), 3.)
        assert_allclose(r["focus_ma"], r["ma"]+24., atol=1e-10)
        for d in (dict(c, dose=0.), dict(config("0"), focus=24.)):
            off = scan.run(dict(d, image_etc_on=False))
            on = scan.run(d)
            self.assertEqual(on["image_etc"]["changed_fields"], 0)
            for key in ("nce", "trajectory", "stage_commands", "focus_ma"):
                assert_array_equal(on[key], off[key])
            if d["dose"] == 0.:
                self.assertFalse(on["image_etc"]["valid"].any())
                self.assertIn("保留几何", on["image_etc"]["note"])

    def test_static_wave_including_higher_orders_matches_exposure(self):
        response = np.zeros((64, 30))
        response[3, 0], response[8, 0] = .12, .024
        p = dict(values=response, units="normalized")
        c = dict(config("2", objective_matrix=p), coeff=.21*np.eye(64)[3],
                 focus=10., image_epe_weight=0.)
        baseline = scan.run(dict(c, image_etc_on=False))
        grid = scan.run(c, grid="exposure")
        info = grid["image_etc"]
        self.assertNotEqual(grid["etc"].static[0], 0.)
        assert_array_equal(grid["etc"].static, baseline["etc"].static)
        self.assertAlmostEqual(info["baseline"]["nce_rms_nm"],
                               np.sqrt(np.mean(baseline["nce"]**2)))
        self.assertGreater(info["optimized"]["nce_rms_nm"], info["baseline"]["nce_rms_nm"])
        item = wafer_imaging.local(c, grid, 123)
        index = np.argmin(info["loss"])
        self.assertAlmostEqual(item["effective_focus"], info["focus_nm"][index])
        self.assertAlmostEqual(item["cd"], info["cd_nm"][index])
        self.assertAlmostEqual(item["epe"], info["epe_nm"][index])

    def test_mirrors_can_adjust_with_stage_locked(self):
        for scheme in ("3", "4"):
            c = dict(config(scheme, z_limit=0., x_limit=0., y_limit=0.), image_epe_weight=0.)
            plan = scan.run(c)
            info = plan["image_etc"]
            self.assertLess(info["optimized"]["loss"], info["baseline"]["loss"])
            assert_array_equal(plan["nce"], 0.)
            commands = plan["commands"][0]
            self.assertGreater(abs(commands).max(), .001)
            assert_array_equal(commands[[0, -1]], 0.)
            dt = np.diff(plan["trajectory"][0][:, 0])/1000
            limits = np.repeat([20., 30.], [30, 16])
            self.assertTrue((abs(np.diff(commands, axis=0)) <= dt[:, None]*limits+1e-12).all())
            self.assertLessEqual(abs(commands).max(), 1.)
            if scheme == "3":
                assert_array_equal(commands[:, 30:], 0.)
            else:
                self.assertGreater(abs(commands[:, 30:]).max(), .001)
            grid = scan.run(c, grid="exposure", planned=plan)
            item = wafer_imaging.local(c, grid, 123)
            self.assertAlmostEqual(item["effective_focus"], grid["focus_ma"][0, 9, 6])

    def test_full_wafer_one_table_and_clipped_fields(self):
        c = dict(config(extent="96", route="alternate"), focus=20.)
        with patch.object(resist, "develop", wraps=resist.develop) as develop:
            p = scan.run(c)
            q = scan.run(c, grid="exposure", planned=p)
            self.assertIs(q["image_etc"], p["image_etc"])
            self.assertEqual(develop.call_count, 9)
        self.assertEqual(p["image_etc"]["points"], p["valid"].sum())
        self.assertEqual(p["image_etc"]["changed_fields"], 96)
        for grid in (p, q):
            self.assertEqual(len(grid["fields"]), 96)
            self.assertFalse(grid["valid"].all())
            assert_array_equal(np.isfinite(grid["nce"]).all(axis=-1), grid["valid"])
            assert_allclose(grid["ma"][grid["valid"]], -20., atol=1e-6)
        c["scan12c"].update(extent="custom", centers=[[137., 78.], [162.5, 0.]])
        edge = scan.run(c)
        self.assertFalse(edge["valid"][1].any())
        self.assertEqual(edge["image_etc"]["changed_fields"], 1)
        self.assertTrue(np.isfinite(edge["image_etc"]["optimized"]["loss"]))

    def test_signature_and_custom_layout(self):
        c = dict(config(), pattern="custom", layout=[[0, 0, 110, 24]])
        plan = scan.run(c)
        self.assertAlmostEqual(plan["image_etc"]["target_cd_nm"], 24.)
        c["scan12c"]["focus_step"] = 1.
        c.update(dose_steps=41, focus_span=70., smo_steps=4)
        self.assertIs(scan.run(c, grid="exposure", planned=plan)["planning"], plan)
        for key, val in dict(na=.35, source="disk", blur=5., threshold=10., dose=41.,
                             image_cd_weight=0., image_etc_steps=5, image_etc_on=False,
                             jones_on=True, em_on=True, target="H").items():
            d = dict(c, **{key: val})
            self.assertNotEqual(plan["_signature"], scan._signature(d, scan.options(d)))
        c["layout"][0][3] = 20
        with self.assertRaisesRegex(ValueError, "不匹配"):
            wafer_imaging.local(c, plan, 123)
        q = scan.run(c, grid="exposure", planned=plan)
        self.assertIsNot(q["planning"], plan)
        self.assertAlmostEqual(q["image_etc"]["target_cd_nm"], 20.)
        self.assertNotEqual(q["image_etc"]["cd_nm"][4], plan["image_etc"]["cd_nm"][4])

    def test_disabled_and_trace_inputs(self):
        c = dict(config("2"), image_etc_on=False)
        with patch.object(optics, "Optics", side_effect=AssertionError):
            p = scan.run(c)
            self.assertNotIn("image_etc", p)
            d = dict(c, dose=0., pattern="custom", image_etc_steps=-3)
            self.assertIs(scan.run(d, grid="exposure", planned=p)["planning"], p)
        for key, value in dict(trace_on=True, dynamic_jacobian=True, wavelength=13.,
                               precision_mode="fast", mirror_pose=np.ones(30)).items():
            self.assertNotEqual(p["_signature"], scan._signature(dict(c, **{key: value}), scan.options(c)))
        wave = np.zeros(64)
        wave[3] = .2
        with patch("litho.imaging.mirror_trace.wave_delta", return_value=wave):
            for scheme in ("0", "1"):
                d = dict(config(scheme), trace_on=True, aberration_on=False, image_etc_on=False)
                assert_allclose(scan.run(d)["focus_ma"], -.2*4*np.sqrt(3)/.33**2)
            with patch.object(optics, "Optics", wraps=optics.Optics) as model:
                scan.run(dict(d, image_etc_on=True))
                self.assertTrue(model.call_args.args[0]["_trace_applied"])

    def test_validation_and_cancel(self):
        for change in (dict(image_etc_span=0), dict(image_etc_steps=42),
                       dict(image_etc_steps=3.2), dict(image_focus_weight=np.inf),
                       dict(image_cd_weight=0, image_epe_weight=0, image_focus_weight=0)):
            with self.assertRaises(ValueError):
                scan.run(dict(config(), **change))
        events = []
        with self.assertRaises(InterruptedError):
            scan.run(config(), lambda v, msg: events.append(msg),
                     lambda: any("焦面 2/" in msg for msg in events))


if __name__ == "__main__":
    unittest.main()
