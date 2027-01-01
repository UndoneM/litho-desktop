"""Run with python -B -m unittest tests.optimization.test_sraf_check."""
import unittest
from unittest.mock import patch

import numpy as np

import litho.imaging.resist as resist
from litho.optimization.sraf_check import check_window


class CheckWindow(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(n=32, size=32., threshold=9., stochastic_on=True)
        self.images = np.random.default_rng(7).random((3, 32, 32)).astype(np.float32)
        self.doses = np.array([36., 0., 12., 24.])
        self.bars = np.zeros((32, 32), bool)
        self.bars[0:11, 29:32] = True

    def test_matches_direct_development(self):
        guard = np.zeros_like(self.bars)
        guard[np.ix_(np.r_[31, 0:12], np.r_[28:32, 0])] = True
        for blur in (0., 2., 10.):
            cfg = dict(self.cfg, blur=blur)
            reference = dict(cfg, stochastic_on=False)
            expected = np.empty((3, 4))
            for i, image in enumerate(self.images):
                for j, dose in enumerate(self.doses):
                    result = resist.develop(reference, image, dose)
                    expected[i, j] = result["latent"][guard].max() / result["threshold"]
            with patch("litho.optimization.sraf_check.resist.develop", wraps=resist.develop) as develop:
                actual = check_window(cfg, self.images, self.doses, self.bars, None)
                self.assertEqual(develop.call_count, len(self.images))
            np.testing.assert_allclose(actual, expected, rtol=1e-12)
            self.assertTrue(cfg["stochastic_on"])

    def test_periodic_diagonal_guard_is_exactly_one_pixel(self):
        self.images.fill(0.)
        self.images[0, -1, 0] = .75
        self.images[1, 11, 28] = .5
        self.images[2, 4, 30] = .25
        self.images[:, -2, 0] = 1.
        self.images[:, 11, 27] = 1.
        cfg = dict(self.cfg, resist_on=False)
        actual = check_window(cfg, self.images, [9., 18.], self.bars, None)
        np.testing.assert_array_equal(actual, [[.75, 1.5], [.5, 1.], [.25, .5]])

    def test_empty_bars_skip_development(self):
        with patch("litho.optimization.sraf_check.resist.develop") as develop:
            result = check_window(self.cfg, self.images, [10.], np.zeros_like(self.bars), None)
            develop.assert_not_called()
        np.testing.assert_array_equal(result, np.zeros((3, 1)))

    def test_cancel(self):
        with self.assertRaises(InterruptedError):
            check_window(self.cfg, self.images, self.doses, self.bars, lambda: True)
        calls = iter([False, False, True])
        with self.assertRaises(InterruptedError):
            check_window(self.cfg, self.images, self.doses, self.bars, lambda: next(calls))

    def test_reject_invalid_inputs(self):
        for doses in ([-1.], [np.nan], [[2.]]):
            with self.assertRaises(ValueError):
                check_window(self.cfg, self.images, doses, self.bars, None)
        with self.assertRaises(ValueError):
            check_window(self.cfg, self.images[:, :-1], self.doses, self.bars, None)


if __name__ == "__main__":
    unittest.main()
