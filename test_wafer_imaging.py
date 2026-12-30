"""扫描曝光 逐缝积分、量化复用及扫描接口回归。"""
import unittest
from copy import deepcopy

import numpy as np
from numpy.testing import assert_allclose

import layout
import optics
import resist
import scan
import wafer_imaging as imaging


def plan(rows, weights=(1, 3)):
    values = np.asarray(rows, float).reshape(-1, 1, 1, len(weights))
    pos = (2*np.arange(len(weights))+1)/len(weights)-1
    return dict(valid=np.ones(values.shape[:-1], bool), pos=pos,
                weights=np.asarray(weights, float), nce=values)


class WaferImaging(unittest.TestCase):
    def setUp(self):
        self.c = dict(n=128, pattern="H", source="point", focus=4.2)
        self.mask = layout.raster(self.c)

    def test_optics_equivalence(self):
        rows = np.zeros((2, 64))
        rows[:, 3] = [-.23, .6]
        c = dict(self.c, scan_count=2, weights=[1, 3], profile="custom",
                 field_coeff=rows.tolist(), drift_x=3, drift_y=-1, scan_tilt=10)
        original = deepcopy(c)
        r = imaging.local(c, plan([[7, 7]]), 0)
        image = optics.Optics(c, self.mask).image(11.2)
        assert_allclose(r["image"], image, atol=1e-13)
        assert_allclose(r["focuses"], [6.2, 16.2])
        assert_allclose(r["weights"], [.25, .75])
        self.assertAlmostEqual(r["motion"], np.sqrt(10*.25*.75))
        expected = r["focus"] - 4*np.sqrt(3)*(-.23*.25+.6*.75)/.33**2
        self.assertAlmostEqual(r["effective_focus"], expected)
        grid = imaging.run(c, plan([[7, 7]]))
        self.assertAlmostEqual(grid["effective_focus"][0], expected)
        self.assertAlmostEqual(grid["motion"][0], r["motion"])
        self.assertEqual(c, original)

    def test_integrate_before_development(self):
        c = dict(self.c, stochastic_on=True, seed=3, dose=42)
        p = plan([[-35, 65], [40, 40]])
        model = optics.Optics(c, self.mask)
        expected = .25*model.image(-30.8)+.75*model.image(69.2)
        r = imaging.local(c, p, 0, mask=self.mask)
        assert_allclose(r["image"], expected, atol=1e-13)
        self.assertFalse(np.allclose(r["image"], imaging.local(c, p, 1)["image"]))
        dev = resist.develop(c, expected, 42)
        assert_allclose(r["developed"]["latent"], dev["latent"])
        self.assertAlmostEqual(r["focus"], 44.2)
        self.assertAlmostEqual(r["blur"], np.sqrt(1875))

    def test_cross_field_cache_and_error(self):
        p = plan([[.12, 1.34], [-.2, .6], [1.12, .12], [np.nan, np.nan]])
        p["valid"][-1] = False
        c = dict(self.c, scan12c=dict(focus_step=1))
        r = imaging.run(c, p)
        self.assertEqual(r["stats"]["unique"], 2)
        self.assertEqual(r["stats"]["images"], 2)
        self.assertEqual(r["stats"]["points"], 3)
        self.assertAlmostEqual(r["stats"]["max_error"], .4)
        assert_allclose(r["error"], [.34, .4, .12, np.nan])
        self.assertEqual(r["cd"][0], r["cd"][1])
        self.assertNotEqual(r["focus"][0], r["focus"][1])
        self.assertFalse(r["valid"][3])
        self.assertTrue(np.isnan(r["cd"][3]))
        self.assertTrue(r["reason"][3])
        exact = imaging.local(c, p, 0)
        self.assertEqual(exact["error"], 0)
        self.assertAlmostEqual(r["blur"][0], exact["blur"])
        self.assertAlmostEqual(r["focus"][0], exact["focus"])
        with self.assertRaises(ValueError):
            imaging.local(c, p, 3)

    def test_scan_contract_and_exact_map(self):
        c = dict(self.c, scan12c=dict(extent="single", mesh=2, focus_step=0,
                                    samples=3, sub=3, mode="off"))
        p = scan.run(c)
        log = []
        r = imaging.run(c, p, lambda f, text: log.append(f))
        self.assertEqual(log[-1], 1.)
        self.assertTrue(np.all(np.diff(log) >= 0))
        assert_allclose(r["focus"], p["ma"].ravel()+c["focus"])
        assert_allclose(r["blur"], p["msd"].ravel(), atol=1e-12)
        self.assertEqual(r["stats"]["max_error"], 0)
        i = 14
        local = imaging.local(c, p, i)
        self.assertTrue(local["valid"], local["reason"])
        for k in ("cd", "ler", "lwr", "epe"):
            self.assertAlmostEqual(r[k][i], local["metrics"]["all"][k])

    def test_column_wave_and_disabled_aberrations(self):
        delta = np.zeros((1, 13, 64))
        delta[0, 3, 3] = 1.2
        c = dict(self.c, scan_count=1, arc_delta=delta.tolist(),
                 scan12c=dict(extent="single", surface="flat", mesh=2))
        p = scan.run(c)
        r = imaging.run(c, p)
        self.assertEqual(r["stats"]["unique"], 2)
        self.assertFalse(np.allclose(imaging.local(c, p, 3)["image"],
                                     imaging.local(c, p, 0)["image"]))
        c["aberration_on"] = False
        self.assertEqual(imaging.run(c, p)["stats"]["unique"], 1)

    def test_zero_weight_and_missing_target(self):
        p = plan([[4, 45]], [1, 0])
        r = imaging.run(dict(self.c, target="V"), p)
        self.assertFalse(r["valid"][0])
        self.assertTrue(r["reason"][0])
        self.assertTrue(np.isnan(r["blur"][0]))
        self.assertAlmostEqual(r["focus"][0], 8.2)
        self.assertEqual(r["stats"]["images"], 1)

    def test_complex_mask_and_logging(self):
        mask = 1j*self.mask
        p = plan([[0, 0]])
        with self.assertLogs("wafer_imaging", level="INFO") as log:
            local = imaging.local(self.c, p, 0, mask=mask)
            grid = imaging.run(self.c, p, mask=mask)
        expected = optics.Optics(self.c, mask).image(self.c["focus"])
        assert_allclose(local["image"], expected, atol=1e-13)
        self.assertTrue(local["valid"])
        self.assertAlmostEqual(grid["cd"][0], local["cd"])
        self.assertIn("有效样本 2", log.output[0])
        self.assertIn("最大离焦偏差 0 nm", log.output[-1])
        with self.assertRaises(ValueError):
            imaging.run(self.c, p, mask=[])

    def test_focus_precision(self):
        p = plan([[0, 1e-9]], [1, 1])
        c = dict(self.c, focus=1e8)
        self.assertAlmostEqual(imaging.local(c, p, 0)["blur"], 5e-10, delta=1e-24)
        c = dict(self.c, scan12c=dict(focus_step=1e-320))
        with np.errstate(over="raise", invalid="raise"):
            r = imaging.run(c, plan([[1., 2.]]))
        self.assertEqual(r["stats"]["max_error"], 0.)
        self.assertAlmostEqual(r["focus"][0], self.c["focus"]+1.75)

    def test_invalid_and_cancel(self):
        p = plan([[1, 2]])
        with self.assertRaises(InterruptedError):
            imaging.run(self.c, p, cancel=lambda: True)
        with self.assertRaises(InterruptedError):
            imaging.local(self.c, p, 0, cancel=lambda: True)
        for weights in ([1, -1], [0, 0], [np.nan, 1], [1]):
            with self.assertRaises(ValueError):
                imaging.run(self.c, dict(p, weights=weights))
        with self.assertRaises(ValueError):
            imaging.run(dict(self.c, scan12c=dict(focus_step=-1)), p)


if __name__ == "__main__":
    unittest.main()
