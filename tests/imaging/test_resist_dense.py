"""密集自绘计量回归测试。运行 python -B -m unittest tests.imaging.test_resist_dense。"""
import unittest
from unittest.mock import patch

import numpy as np

import litho.imaging.process as process
import litho.imaging.resist as resist


def lines(width=4, gap=8, start=12):
    mask = np.zeros((256, 256))
    for i in range(12):
        x = start+i*(width+gap)
        mask[20:45, x:x+width] = 1
    return mask


class DenseMeasurement(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(pattern="custom", n=256, size=351.7)

    def compare(self, mask, **developed):
        bounds, baseline = {}, {}
        expected = resist.measure(self.cfg, mask, developed, _bounds=baseline, _scalar=True)
        actual = resist.measure(self.cfg, mask, developed, _bounds=bounds)
        np.testing.assert_equal(actual, expected)
        np.testing.assert_equal(bounds, baseline)
        return actual

    def test_per_line_exact_with_reference(self):
        rng = np.random.default_rng(187)
        for width in (2, 3, 4, 5, 8):
            for mask in (lines(width), lines(width).T):
                field = mask + rng.random(mask.shape)*.45
                ref = mask + rng.random(mask.shape)*.45
                field[200, 200] = .5  # 窗口外多印仍要计入全图 EPE
                dx = self.cfg["size"]/len(mask)
                targets = list(resist._targets(self.cfg, mask, dx))
                args = field, ref, .5, dx, mask
                expected = [resist._one(t, *args) for t in targets]
                self.assertEqual(resist._rectangles(targets, *args), expected)
                result = self.compare(mask, latent=field, reference=ref, threshold=.5)
                self.assertGreater(result["all"]["epe"], 100*dx)

    def test_clipped_neighbors_and_chords(self):
        for mask in (lines(gap=1), lines(start=1), lines(start=0)):
            mask[90:96, 50:56] = 1
            mask[120:130, 70:80] = 1
            mask[120:124, 70:73] = 0
            self.compare(mask, latent=mask, threshold=.5)

    def test_first_failure_and_other_direction(self):
        mask = lines()
        mask += np.roll(mask.T, 90, axis=0)
        field = mask.copy()
        field[30, 12:16] = 0
        field[30, 22] = 1
        result = self.compare(mask, latent=field, threshold=.5)
        self.assertEqual(result["V"]["reason"], "主体断线或未曝光")
        self.assertTrue(result["H"]["valid"])

    def test_cache_scope_and_identity(self):
        mask = lines()
        cfg = dict(self.cfg, _target_cache={})
        for goal in (mask, mask.T.copy()):
            result = resist.measure(cfg, goal, dict(latent=goal, threshold=.5))
            self.assertTrue(result["all"]["valid"])
            self.assertIs(cfg["_target_cache"]["mask"], goal)
        cfg = dict(self.cfg, size=256, cd=4, dose_mode="range", dose_steps=3,
                   focus_steps=2, threshold=20, blur=0)
        with patch("litho.imaging.process.Optics") as engine, patch.object(
                resist.ndimage, "label", wraps=resist.ndimage.label) as label:
            for i in (1, 2):
                engine.return_value.image.return_value = mask
                result = process.run(cfg, mask)
                self.assertEqual(label.call_count, i)
                self.assertNotIn("_target_cache", cfg)
                self.assertTrue(np.isfinite(result["cd"]).all())
                mask[:] = mask.T.copy()


if __name__ == "__main__":
    unittest.main()
