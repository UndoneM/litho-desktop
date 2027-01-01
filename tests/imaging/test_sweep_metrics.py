"""确定性扫焦回放及单位剂量预览。"""
import unittest
from unittest.mock import patch

import numpy as np

import litho.imaging.process as process
import litho.imaging.resist as resist


class SweepMetricsTest(unittest.TestCase):
    def setUp(self):
        self.c = dict(pattern="custom", n=64, size=64, cd=8, focus_span=0,
                      threshold=12, dose=24, blur=0)
        self.goal = np.zeros((64, 64))
        self.goal[8:56, 28:36] = 1

    def sweep(self, c, images, **kwargs):
        with patch("litho.imaging.process.Optics") as engine:
            engine.return_value.image.side_effect = images
            return process.run(c, np.zeros_like(images[0]), **kwargs)

    def check_replay(self, c, result, goal):
        cfg = dict(c, stochastic_on=False)
        for i, image in enumerate(result["images"]):
            field = resist.develop(cfg, image, 1.)["latent"]
            nd = len(result["dose"])
            for j, dose in enumerate(result["dose"]):
                with self.subTest(i=i, j=j):
                    if nd == 1 or dose == 0 or (c.get("dose_mode") == "auto" and j == nd//2):
                        _, v, by = process.evaluate(cfg, image, dose, goal)
                    else:
                        v, by, _ = process._measure(cfg, goal, field, dose)
                    for key in ("cd", "ler", "lwr", "epe", "error"):
                        np.testing.assert_equal(result[key][i, j], v[key])
                    with patch.object(resist, "measure", side_effect=AssertionError):
                        actual, groups = process.cached_metrics(result, i, j)
                    np.testing.assert_equal(actual, v)
                    np.testing.assert_equal(groups, by)

    def test_hard_threshold_rounding(self):
        c = dict(self.c, resist_on=False, dose_mode="range", dose_min=0,
                 dose_max=13, dose_steps=2)
        # 此强度低于 12/13，但乘以 13 后恰好舍入至 12。
        image = self.goal * np.nextafter(12/13, 0.)
        r = self.sweep(c, [image], target_mask=self.goal)
        self.assertFalse(np.isfinite(r["cd"][0, 1]))
        self.assertTrue(process.evaluate(c, image, 13, self.goal)[1]["valid"])
        self.assertFalse(process.cached_metrics(r, 0, 1)[0]["valid"])
        self.assertFalse(process.cached_metrics(r, 0, 0)[0]["valid"])
        self.check_replay(c, r, self.goal)
        self.assertNotIn("latent_preview", r)

    def test_sraf_and_independent_copies(self):
        assist = self.goal.copy()
        with patch.object(resist, "measure", wraps=resist.measure) as measure:
            r = self.sweep(self.c, [self.goal], target_mask=self.goal, assist_mask=assist)
            self.assertEqual(measure.call_count, 1)
        self.assertGreater(r["sraf_peak"][0, 0], .9)
        self.assertFalse(r["passed"][0, 0])
        v, by = process.cached_metrics(r, 0, 0)
        self.assertTrue(v["passed"])
        v["passed"] = False
        by["all"].clear()
        self.check_replay(self.c, r, self.goal)
        for i, j in ((-1, 0), (0, -1), (1, 0), (0, 1)):
            self.assertIsNone(process.cached_metrics(r, i, j))

    def test_auto_diffusion_and_budget_fallback(self):
        c = dict(self.c, blur=1.5, dose_mode="auto", stochastic_on=True)
        r = self.sweep(c, [self.goal], target_mask=self.goal)
        self.check_replay(c, r, self.goal)
        with patch.object(process, "_DETAIL_LIMIT", 1):
            plain = self.sweep(c, [self.goal], target_mask=self.goal)
        self.assertIsNone(process.cached_metrics(plain, 0, 0))
        for key, value in plain.items():
            np.testing.assert_equal(r[key], value)

    def test_large_grid_preview_and_metrics(self):
        c = dict(n=1024, size=256, pattern="V", count=1, cd=16, length=80,
                 focus_span=5, focus_steps=2, dose_mode="range",
                 dose_min=24, dose_max=36, dose_steps=2, blur=.5)
        goal = np.zeros((1024, 1024))
        goal[352:672, 480:544] = 1
        images = [goal, np.roll(goal, 1, axis=1)*.75]
        with (patch.object(resist, "measure", wraps=resist.measure) as measure,
              patch.object(resist, "develop", wraps=resist.develop) as develop,
              patch.object(process, "evaluate", side_effect=AssertionError)):
            r = self.sweep(c, images, target_mask=goal)
            self.assertEqual(measure.call_count, 4)
            self.assertEqual(develop.call_count, 2)
        preview = r["latent_preview"]
        self.assertEqual(preview.shape, (2, 512, 512))
        self.assertEqual(preview.dtype, np.float32)
        for i, image in enumerate(images):
            field = resist.develop(c, image, 1.)["latent"]
            expected = sum(field[y::2, x::2] for y in range(2) for x in range(2))/4
            np.testing.assert_allclose(preview[i], expected, atol=1e-12)
        self.check_replay(c, r, goal)

    def test_preview_budget(self):
        for nf, side in ((64, 512), (65, 256), (256, 256), (257, 128), (301, 128)):
            self.assertEqual(process._preview_side(nf), side)
            self.assertLessEqual(nf * side**2 * 4, 64 << 20)

    def test_fixed_preview_reuses_development(self):
        c = dict(n=1024, size=256, pattern="V", focus_span=0, dose=37., blur=.5)
        image = np.zeros((1024, 1024))
        image[201:799, 401:621] = .75
        latent = resist.develop(c, image, c["dose"])["latent"]
        for side in (512, 256, 128):
            with (self.subTest(side=side), patch.object(process, "_preview_side", return_value=side),
                  patch.object(resist, "develop", wraps=resist.develop) as develop,
                  patch.object(resist, "measure", wraps=resist.measure) as measure):
                r = self.sweep(c, [image])
                self.assertEqual(develop.call_count, 1)
                self.assertEqual(measure.call_count, 1)
                block = 1024 // side
                expected = (latent / c["dose"]).reshape(side, block, side, block).mean(axis=(1, 3))
                self.assertEqual(r["latent_preview"].shape, (1, side, side))
                np.testing.assert_allclose(r["latent_preview"][0], expected, atol=1e-12)
        zero = self.sweep(dict(c, dose=0.), [image])
        self.assertNotIn("latent_preview", zero)
        self.assertIsNotNone(process.cached_metrics(zero, 0, 0))

    def test_activation(self):
        for n, nd in ((512, 2), (512, 1), (1025, 2)):
            c = dict(n=n, pattern="V", focus_span=0, dose=24, resist_on=False,
                     dose_mode="fixed" if nd == 1 else "range", dose_steps=nd)
            r = self.sweep(c, [np.zeros((n, n))])
            self.assertNotIn("latent_preview", r)
            self.assertEqual(process.cached_metrics(r, 0, 0) is None, n < 1024)


if __name__ == "__main__":
    unittest.main()
