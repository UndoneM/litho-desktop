"""独立运行 python -m tests.imaging.test_resist。只使用解析图形和合成曝光场。"""
import unittest
import numpy as np

import litho.imaging.resist as resist


class TestResist(unittest.TestCase):
    def setUp(self):
        self.c = dict(n=128, size=128, count=1, pattern="V", length=90,
                      cd=16, blur=0, threshold=20)
        self.y, self.x = np.mgrid[:128, :128] - 63.5
        self.mask = ((abs(self.x)<8) & (abs(self.y)<45)).astype(float)

    def metrics(self, image, **options):
        c = dict(self.c, **options)
        return resist.measure(c, self.mask, resist.develop(c, image, 40))

    def test_response(self):
        a = np.array([[0., .25], [.5, 1.]])
        d = resist.develop(dict(n=2, threshold=20, blur=0, contrast=2), a)
        np.testing.assert_allclose(d["resist"], [[0, .2], [.5, .8]])
        np.testing.assert_array_equal(d["binary"], [[False, False], [True, True]])
        self.assertTrue(d["binary"].dtype == bool)
        np.testing.assert_array_equal(d["latent"], a*40)
        hard = resist.develop(dict(resist_on=False, dose=20), a)
        np.testing.assert_array_equal(hard["resist"], hard["binary"])
        np.testing.assert_array_equal(hard["latent"], a*20)
        self.assertFalse(resist.develop({}, a, 0, True)["resist"].any())

    def test_diffusion(self):
        impulse = np.zeros_like(self.mask)
        impulse[0, 0] = 1
        for b in (0, .01, 2, 9, 10000):
            z = resist.develop(dict(self.c, blur=b), impulse)["latent"]
            self.assertAlmostEqual(z.sum(), 40)
            self.assertAlmostEqual(z[0, -1], z[1, 0])
            self.assertGreaterEqual(z.min(), 0)
        np.testing.assert_allclose(z, 40/z.size)

    def test_uniform_threshold(self):
        for b in (2, 8, 30):
            for dose in (np.nextafter(12., 0.), 12., np.nextafter(12., 13.)):
                d = resist.develop(dict(blur=b), np.ones((256, 256)), dose)
                np.testing.assert_array_equal(d["binary"], dose >= 12)
                np.testing.assert_array_equal(d["latent"], dose)

    def test_clear_field_roundoff(self):
        # 模拟归一化和传播后出现的负向偏差及像素间舍入差。
        eps = np.spacing(1.)
        for im in (np.full_like(self.x, 1-2*eps),
                   np.where(self.x < 0, 1-2*eps, 1+21*eps)):
            before = im.copy()
            for opts in (dict(blur=2), dict(blur=10), dict(resist_on=False)):
                for dose in (np.nextafter(12., 0.), 12., np.nextafter(12., 13.)):
                    d = resist.develop(dict(self.c, threshold=12., **opts), im, dose)
                    np.testing.assert_array_equal(d["latent"], dose)
                    np.testing.assert_array_equal(d["binary"], dose >= 12.)
                    if dose == 12.:
                        expected = .5 if opts.get("resist_on", True) else 1.
                        np.testing.assert_array_equal(d["resist"], expected)
            noisy = resist.develop(self.c, im, 20., stochastic=True)
            np.testing.assert_array_equal(noisy["reference"], 20.)
            self.assertGreater(noisy["latent"].std(), 0)
            np.testing.assert_array_equal(im, before)

    def test_no_local_threshold_rounding(self):
        # 有真实对比度时，保留阈值两侧相邻浮点数；均匀衰减也不应归一化。
        im = np.array([[0., np.nextafter(1., 0.)], [1., np.nextafter(1., 2.)]])
        c = dict(n=2, threshold=1., blur=0)
        d = resist.develop(c, im, 1.)
        np.testing.assert_array_equal(d["latent"], im)
        np.testing.assert_array_equal(d["binary"], im >= 1)
        dim = np.full_like(im, 1.-1e-12)
        d = resist.develop(c, dim, 1.)
        np.testing.assert_array_equal(d["latent"], dim)
        self.assertFalse(d["binary"].any())

    def test_individual_lines(self):
        # 三条线均值恰为设计值，两侧线却各偏差 2 nm。
        import litho.imaging.layout as layout
        c = dict(self.c, count=3, gap=16)
        field = ((abs(self.x+32) < 7) | (abs(self.x) < 8) | (abs(self.x-32) < 9))
        for direction, im in (("V", field), ("H", field.T)):
            cfg = dict(c, pattern=direction)
            mask = layout.raster(cfg)
            groups = resist.measure(cfg, mask, resist.develop(cfg, im, 40))
            for key in (direction, "all"):
                item = groups[key]
                self.assertTrue(item["valid"])
                self.assertEqual((item["cd_min"], item["cd"], item["cd_max"]), (14, 16, 18))
            broken = im & (abs(self.x if direction == "V" else self.y) > 8)
            invalid = resist.measure(cfg, mask, resist.develop(cfg, broken, 40))
            for item in invalid.values():
                self.assertFalse(item["valid"])
                self.assertTrue(np.isnan(item["cd_min"]) and np.isnan(item["cd_max"]))

    def test_linear_edges(self):
        # 宽 16.6，整体右移 0.4，沿线斜率 0.01。
        image = np.clip(.5+(8.3-abs(self.x-.4-.01*self.y))/4, 0, 1)
        v = self.metrics(image)["V"]
        self.assertAlmostEqual(v["cd"], 16.6)
        self.assertAlmostEqual(v["epe"], .7+.365)
        self.assertAlmostEqual(v["ler"], 0)
        self.assertAlmostEqual(v["lwr"], 0)
        h = self.metrics(image.T, pattern="H")["H"]
        self.assertEqual(v, h)

    def test_roughness(self):
        wave = np.cos(self.y*.5)*.4
        expected = 3*np.std(wave[27:101, 0])
        for common in (True, False):
            distance = abs(self.x-wave)-8 if common else abs(self.x)-8-wave
            image = np.clip(.5-distance/4, 0, 1)
            v = self.metrics(image)["all"]
            self.assertAlmostEqual(v["cd_min"], v["cd"])
            self.assertAlmostEqual(v["cd_max"], v["cd"])
            self.assertAlmostEqual(v["ler"], expected)
            self.assertAlmostEqual(v["lwr"], 0 if common else 2*expected)
            d = resist.develop(self.c, image)
            d["reference"] = d["latent"].copy()
            self.assertEqual(resist.measure(self.c, self.mask, d)["all"]["ler"], 0)

    def test_failures(self):
        for x in [np.zeros_like(self.mask), np.ones_like(self.mask),
                  self.mask*(self.y != .5), self.mask*(self.x != .5),
                  np.roll(self.mask, 10, axis=1)]:
            v = self.metrics(x)["all"]
            self.assertFalse(v["valid"])
            self.assertTrue(v["reason"])
            self.assertTrue(np.isnan(v["cd"]))
        for options in (dict(cd=1), dict(length=20), dict(count=2, gap=0)):
            self.assertFalse(self.metrics(self.mask, **options)["V"]["valid"])

    def test_patterns(self):
        import litho.imaging.layout as layout
        for pattern in ("H", "V", "HV", "dot"):
            for n in (128, 256, 512):
                c = dict(n=n, threshold=20, blur=0, pattern=pattern)
                m = layout.raster(c)
                v = resist.measure(c, m, resist.develop(c, m))
                self.assertAlmostEqual(v["all"]["cd"], 20)
                self.assertEqual(v["all"]["epe"], 0)
                if pattern == "dot":
                    self.assertTrue(np.isnan(v["all"]["ler"]))
                if pattern == "HV":
                    m[:, :n//2] = 0
                    v = resist.measure(c, m, resist.develop(c, m))
                    self.assertTrue(v["V"]["valid"])
                    self.assertFalse(v["H"]["valid"] or v["all"]["valid"])

    def test_custom(self):
        c = dict(self.c, pattern="custom")
        m = self.mask.copy()
        m[15:25, 5:45] = 1
        r = resist.measure(c, m, resist.develop(c, m))
        self.assertAlmostEqual(r["H"]["cd"], 10)
        self.assertAlmostEqual(r["V"]["cd"], 16)
        self.assertAlmostEqual(r["all"]["cd"], (30*10+74*16)/104)
        self.assertEqual((r["all"]["cd_min"], r["all"]["cd_max"]), (10., 16.))
        m[:] = 0
        self.assertFalse(resist.measure(c, m, resist.develop(c, m))["all"]["valid"])

    def test_custom_full_grid_epe(self):
        c = dict(self.c, pattern="custom", size=64)
        goal = np.zeros_like(self.mask)
        goal[40:88, 40:88] = 1
        for defect, expected in [(None, 0), (np.s_[40:48, 40:48], 4),
                                 (np.s_[37, 36], 2.5), (np.s_[0, 40], 20)]:
            image = goal.copy()
            if defect is not None:
                image[defect] = 1 - image[defect]
            d = resist.develop(c, image, 40)
            measured = resist.measure(c, goal, d)
            self.assertEqual(measured["H"]["epe"], 0)
            self.assertEqual(measured["V"]["epe"], 0)
            self.assertEqual(measured["all"]["epe"], expected)

    def test_poisson(self):
        x = np.ones_like(self.mask)
        d = resist.develop(self.c, x, 40, True)
        again = resist.develop(dict(self.c, stochastic_on=True), x)
        np.testing.assert_array_equal(d["latent"], again["latent"])
        expected = 40*1e-17*.5/(6.62607015e-34*299792458/13.5e-9)
        self.assertAlmostEqual(d["photons_per_pixel"], expected)
        counts = d["latent"]*expected/40
        np.testing.assert_allclose(counts, counts.round(), atol=1e-12)
        self.assertAlmostEqual(counts.mean(), expected, delta=.2)
        self.assertAlmostEqual(counts.var(), expected, delta=.6)

    def test_pooling(self):
        c = dict(self.c, blur=2)
        summary = resist.statistics(c, self.mask, self.mask, trials=4)["all"]
        rows = [resist.measure(c, self.mask, resist.develop(dict(c, seed=i),
                self.mask, 40, True))["all"] for i in range(42, 46)]
        self.assertEqual(summary["failed"], 0)
        self.assertGreater(summary["cd_std"], 0)
        self.assertEqual(summary["cd_min"], min(r["cd"] for r in rows))
        self.assertEqual(summary["cd_max"], max(r["cd"] for r in rows))
        self.assertAlmostEqual(summary["ler"], np.sqrt(np.mean([r["ler"]**2 for r in rows])))
        bad = resist.statistics(c, self.mask, self.mask, dose=0, trials=2)["all"]
        self.assertEqual(bad["failed"], 2)
        self.assertFalse(bad["valid"])

    def test_invalid(self):
        for k, value in (("threshold", 0), ("size", np.inf), ("n", 256),
                         ("contrast", 0), ("absorption", 1.1), ("blur", -1),
                         ("dose", -1), ("seed", -1), ("wavelength", np.nan)):
            with self.assertRaises(ValueError, msg=k):
                resist.develop(dict(self.c, **{k:value}), self.mask, stochastic=True)
        for a in (-self.mask, self.mask+np.nan, self.mask[:-1]):
            with self.assertRaises(ValueError):
                resist.develop(self.c, a)


if __name__ == "__main__":
    unittest.main()
