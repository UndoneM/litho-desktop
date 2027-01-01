"""晶圆积分按 X 列取光强，片外点和各列暗点不参与曝光。"""
import unittest
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import litho.imaging.layout as layout
import litho.imaging.optics as optics
import litho.imaging.resist as resist
import litho.scanning.scan as scan
import litho.scanning.wafer_imaging as imaging


def exposure():
    # 前两列只换权重，第一、三列的正权重相同但位置不同，第四列只有一个亮点。
    w = np.array([[1, 0, 0, 3, 0], [3, 0, 0, 1, 0],
                  [0, 1, 0, 0, 3], [0, 0, 4, 0, 0]], float)[np.arange(13) % 4] / 4
    valid = np.ones((2, 2, 13), bool)
    valid[0, 0, :4] = False
    valid[1, 1, 6] = False
    nce = np.full(valid.shape+(5,), 4.)
    nce[..., w == 0] = np.nan
    nce[~valid] = np.nan
    return dict(valid=valid, pos=np.arange(-4, 5, 2)/5, nce=nce,
                weights_by_x=w, weights=w[6].copy())


class WaferColumnWeights(unittest.TestCase):
    def setUp(self):
        # 顶层曝光成像的光强与扫描计划故意不同，非零漂移会启用内部双点模拟。
        self.c = dict(n=128, source="point", pattern="H", focus=9., dose=37., blur=0.,
                      scan_count=5, slit_map_on=True, slit_map=np.ones((5, 13)).tolist(),
                      drift_x=2., drift_y=5., scan12c=dict(focus_step=0.))
        self.mask = layout.raster(self.c)

    def test_scan_plan_with_subsamples(self):
        # 每列总光强也不同，细分后仍按原列的相对光强分摊同一曝光剂量。
        raw = np.zeros((5, 13))
        raw[0], raw[-1] = np.arange(13), 2*np.arange(12, -1, -1)
        scan_cfg = dict(extent="single", scheme="0", surface="flat", focus_step=0.,
                        samples=5, sub=3, slit_map_on=True, slit_map=raw.tolist())
        c = dict(self.c, scan12c=scan_cfg, scan_tilt=25.)
        p = scan.run(c, grid="exposure")
        grid = imaging.run(c, p)
        w = np.repeat((raw/raw.sum(axis=0)).T/3, 3, axis=1)
        assert_allclose(p["weights_by_x"], w)
        assert_allclose(grid["effective_focus"], p["focus_ma"].ravel(), atol=1e-12)
        assert_allclose(grid["effective_blur"], p["focus_msd"].ravel(), atol=1e-12)
        self.assertEqual(grid["stats"]["unique"], 13)
        self.assertEqual(grid["stats"]["images"], 6)
        for x in range(13):
            local = imaging.local(c, p, 13+x)
            assert_allclose(local["weights"], w[x])
            cfg = dict(c, slit_map_on=False, profile="custom", weights=w[x].tolist(), scan_count=15)
            expected = optics.Optics(cfg, self.mask).image(c["focus"])
            assert_allclose(local["image"], expected, atol=1e-13, rtol=0)

    def test_image_dose_and_cache(self):
        p = exposure()
        w = p["weights_by_x"].copy()
        inside = p["valid"].ravel()
        for corrected in (False, True):
            with self.subTest(corrected=corrected):
                if corrected:
                    wave = np.zeros((13, 5, 64))
                    wave[w == 0] = np.nan
                    p["etc"] = SimpleNamespace(wave=wave)
                grid = imaging.run(self.c, p)
                self.assertEqual(grid["stats"]["points"], inside.sum())
                self.assertEqual(grid["stats"]["unique"], 4)
                self.assertEqual(grid["stats"]["images"], 5)
                self.assertFalse(grid["valid"][~inside].any())
                self.assertTrue(np.isnan(grid["focus"][~inside]).all())
                for x in range(4):
                    # 用完整五点光学模型独立核对，跨场及跨行检查展平索引。
                    cfg = dict(self.c, slit_map_on=False, profile="custom", weights=w[x].tolist())
                    expected = optics.Optics(cfg, self.mask).image(13.)
                    local = imaging.local(self.c, p, 39+x)
                    assert_allclose(local["image"], expected, atol=1e-13, rtol=0)
                    assert_allclose(local["developed"]["latent"], expected*37., atol=1e-11, rtol=0)
                    assert_array_equal(local["weights"], w[x])
                    metrics = resist.measure(cfg, self.mask, resist.develop(cfg, expected, 37.))["all"]
                    self.assertTrue(metrics["valid"])
                    same = inside & (np.arange(inside.size) % 13 % 4 == x)
                    for key in ("cd", "ler", "lwr", "epe"):
                        assert_allclose(grid[key][same], metrics[key], atol=1e-10, rtol=0)
                self.assertTrue(np.isnan(grid["blur"][42]))
                self.assertTrue(np.isnan(grid["effective_blur"][42]))
                assert_array_equal(p["weights_by_x"], w)

    def test_arc_and_dynamic_optics(self):
        p = exposure()
        pos, w = p["pos"], p["weights_by_x"]
        w[9] = [.2, 0., .3, 0., .5]
        p["valid"][:] = False
        p["valid"][1, 0, [2, 9]] = True
        p["nce"][:] = np.nan
        arc = np.zeros((5, 13, 64))
        arc[:, :, 1] = pos[:, None]*.1
        arc[:, :, 2] = pos[:, None]**2*.2
        arc[:, :, 3] = pos[:, None]*np.arange(13)*.04
        c = dict(self.c, arc_delta=arc.tolist(), scan_tilt=12., na=.33)
        for x in (2, 9):
            p["nce"][1, 0, x, w[x] > 0] = x
        for dynamic in (False, True):
            if dynamic:
                wave = arc.transpose(1, 0, 2).copy()
                response = np.zeros((13, 5, 64, 46))
                response[:, :, 3, 0] = .03*(1+pos)
                wave[w == 0] = np.nan
                response[w == 0] = np.nan
                times = np.where(np.isfinite(p["nce"]), 2-2*pos, np.nan)
                q = np.zeros((2, 46))
                q[1, 0] = 4.
                p.update(etc=SimpleNamespace(wave=wave, sensitivity=response), time=times,
                         commands=[None, q], trajectory=[None, np.array([[0.], [4.]])])
            grid = imaging.run(c, p)
            self.assertEqual(grid["stats"]["images"], 5)
            for x in (2, 9):
                with self.subTest(dynamic=dynamic, column=x):
                    i = 26+x
                    local = imaging.local(c, p, i)
                    coeff = arc[:, x].copy()
                    if dynamic:
                        coeff[:, 3] += .03*(1+pos)*(2-2*pos)
                    cfg = dict(c, slit_map_on=False, profile="custom", weights=w[x].tolist(),
                               arc_delta=None, field_coeff=coeff.tolist())
                    expected = optics.Optics(cfg, self.mask).image(c["focus"]+x)
                    assert_allclose(local["image"], expected, atol=1e-13, rtol=0)
                    z = c["focus"]+x+pos*c["scan_tilt"]
                    effective = z+4*np.sqrt(3)*coeff[:, 3]/c["na"]**2
                    xy = pos[:, None]*[c["drift_x"], c["drift_y"]]
                    adjusted = xy+2*coeff[:, 1:3]/c["na"]

                    def spread(values):
                        variance = np.average((values-w[x]@values)**2, axis=0, weights=w[x])
                        return np.sqrt(np.sum(variance))

                    checks = dict(focus=w[x]@z, blur=spread(z), motion=spread(xy),
                                  effective_focus=w[x]@effective, effective_blur=spread(effective),
                                  effective_motion=spread(adjusted))
                    for key, value in checks.items():
                        self.assertAlmostEqual(local[key], value)
                        self.assertAlmostEqual(grid[key][i], value)
        p["time"][1, 0, 9, 2] = np.nan
        imaging.local(c, p, 28)
        with self.assertRaisesRegex(ValueError, "时刻"):
            imaging.local(c, p, 35)

    def test_quantization_only_uses_lit_samples(self):
        p = exposure()
        p["nce"][:] = [.11, .22, .33, .44, .49]
        c = dict(self.c, scan12c=dict(focus_step=1.))
        grid = imaging.run(c, p)
        assert_allclose(grid["error"][13:17], [.44, .44, .49, .33])
        self.assertEqual(grid["stats"]["unique"], 4)
        local = imaging.local(c, p, 13)
        self.assertEqual(local["error"], 0.)
        self.assertAlmostEqual(local["focus"], 9.+.25*.11+.75*.44)
        assert_allclose(local["focuses"], 9.+p["nce"][0, 1, 0])
        p["nce"][0, 1, 0, 3] = np.nan
        with self.assertRaisesRegex(ValueError, "残差"):
            imaging.run(c, p)
        with self.assertRaises(ValueError):
            imaging.local(c, p, 0)

    def test_legacy_plan_and_weight_validation(self):
        p = exposure()
        del p["weights_by_x"]
        p["nce"][:] = np.arange(5)*7.
        p["weights"] = np.array([0., 1., 0., 0., 3.])
        w = np.broadcast_to(p["weights"], (13, 5)).copy()
        w[0] *= 5e307
        legacy = imaging.run(self.c, p)
        current = imaging.run(self.c, dict(p, weights_by_x=w))
        self.assertEqual(legacy["stats"], current["stats"])
        self.assertEqual(current["stats"]["unique"], 1)
        for key in ("focus", "blur", "motion", "cd", "valid"):
            assert_array_equal(current[key], legacy[key])
        for bad in (w.T, w[0], w[:-1], w[:, :-1]):
            with self.assertRaisesRegex(ValueError, "权重"):
                imaging.run(self.c, dict(p, weights_by_x=bad))
        for value in (0., -1., np.nan, np.inf):
            bad = w.copy()
            bad[12] = value
            with self.assertRaisesRegex(ValueError, "权重"):
                imaging.run(self.c, dict(p, weights_by_x=bad))


if __name__ == "__main__":
    unittest.main()
