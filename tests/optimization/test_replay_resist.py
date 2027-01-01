"""大网格显影与 resist.develop 的逐像素回归测试。"""
import threading
import unittest
from unittest.mock import patch

import numpy as np

import litho.optimization.replay_resist as replay_resist
import litho.imaging.resist as resist


class ReplayResistTest(unittest.TestCase):
    def compare(self, image, dose=40., **settings):
        c = dict(n=len(image), size=float(len(image)), stochastic_on=False)
        c.update(settings)
        before = image.copy()
        expected = resist.develop(c, image, dose, stochastic=c["stochastic_on"])
        actual = replay_resist.develop(c, image, dose)
        self.assertEqual(actual.keys(), expected.keys())
        for key, value in expected.items():
            with self.subTest(key=key):
                if isinstance(value, np.ndarray):
                    self.assertEqual(actual[key].dtype, value.dtype)
                    np.testing.assert_array_equal(actual[key], value)
                else:
                    self.assertEqual(actual[key], value)
        np.testing.assert_array_equal(before, image)

    def test_random(self):
        rng = np.random.default_rng(186)
        for n, sigma in [(256, 1.), (1024, .12499), (1025, .125),
                         (1153, 1.625), (2048, 2 * 2048 / 30000)]:
            with self.subTest(n=n, sigma=sigma):
                image = rng.random((n, n))
                image[0, 0] = -1e-12
                self.compare(image, blur=sigma, contrast=3.7, threshold=13.25)

    def test_periodic_and_seams(self):
        a = np.zeros((1031, 1031), dtype=np.float32)
        a[[0, 127, 128, 1023, 1024, -1], 0] = 1
        a[128, -1] = .75
        self.compare(a, blur=8.)
        self.compare(a.T[::-1], blur=.625)

    def test_clear_constant_and_threshold(self):
        a = np.full((1024, 1024), np.nextafter(1., 0.))
        self.compare(a, 12.)
        a[-1, -1] = .5  # 其他块虽接近全亮，也不能局部恢复为 1
        self.compare(a, 12., blur=0)
        self.compare(a, 12., resist_on=False, blur=-1, contrast=0)
        self.compare(a, 0.)
        a.fill(.3)
        self.compare(a, None, blur=3.5)
        a[0, 0] = np.nextafter(.3, 0.)
        self.compare(a, resist_on=False)

    def test_fallbacks(self):
        a = np.random.default_rng(1).random((1024, 1024))
        self.compare(a, stochastic_on=True, seed=23)
        self.compare(a, blur=8.01)
        self.compare(a[:4, :4].tolist())

    def test_validation(self):
        a = np.zeros((1024, 1024))
        for pixel, dose, c in [
                (np.nan, 40, {}), (np.inf, 40, {}), (-2e-12, 40, {}),
                (1, 40, dict(n=512)), (1, 40, dict(size=0)), (1, -1, {}),
                (1, 40, dict(threshold=0)), (1, 40, dict(blur=-1)),
                (1, 40, dict(contrast=np.inf)), (1e308, 40, {})]:
            with self.subTest(pixel=pixel, dose=dose, c=c):
                a[-1, -1] = pixel
                with self.assertRaises(ValueError) as expected:
                    resist.develop(c, a, dose)
                with self.assertRaises(ValueError) as actual:
                    replay_resist.develop(c, a, dose)
                self.assertEqual(str(expected.exception), str(actual.exception))

    def test_cancel(self):
        a = np.zeros((1024, 1024))
        a[0, 0] = 1
        with self.assertRaises(InterruptedError):
            replay_resist.develop({}, a, 40, cancel=lambda: True)
        with self.assertRaises(InterruptedError):
            replay_resist.develop({}, a[:4, :4], 40, cancel=iter([False, False, True]).__next__)

        started = threading.Event()
        original = resist.ndimage.gaussian_filter

        def filtering(*args, **kwargs):
            started.set()
            return original(*args, **kwargs)

        with patch.object(resist.ndimage, "gaussian_filter", filtering):
            with self.assertRaises(InterruptedError):
                replay_resist.develop(dict(size=1024), a, 40, cancel=started.is_set)


if __name__ == "__main__":
    unittest.main()
