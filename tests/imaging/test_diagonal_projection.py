"""斜向分带的投射、逐格反查、瞳外标记与分块内存约束。"""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import litho.imaging.order_axes as order_axes
import litho.imaging.pupil_orders as pupil
from tests.imaging.test_pupil_orders import reference, spectrum


class DiagonalProjection(unittest.TestCase):
    def test_signed_half_orders(self):
        data = spectrum()
        pitch = data.op.size * math.sqrt(.5)
        for axis, sign in ((2, -1), (3, 1)):
            for k in range(-7, 8):
                expected = (abs(k)+1)//2 * (-1 if k < 0 else 1)
                for i, j in ((sign*k, 0), (0, k), (sign*(k-2), 2)):
                    self.assertEqual(pupil.order_of(data, i, j, axis, pitch), expected)
            self.assertEqual(pupil.order_of(data, 3, -sign*3, axis, pitch), 0)
        for axis in (-1, 4):
            with self.assertRaises(ValueError):
                pupil.order_of(data, 0, 1, axis, pitch)
            with self.assertRaises(ValueError):
                pupil.project(data, 3, axis=axis)

    def test_irrational_half_band(self):
        data = spectrum()
        for axis in (2, 3):
            for count in (1, 3, 7):
                p = data.op.size/(math.sqrt(2)*count)
                for j in range(-31, 32, 2):
                    k = j*count
                    m = ((abs(j)+1)//2) * (1 if j > 0 else -1)
                    self.assertEqual(pupil.order_of(data, 0, k, axis, p), m)
                    self.assertEqual(pupil.order_of(data, 0, k, axis, p*(1-1e-11)),
                                     m-(1 if j > 0 else -1))

    def test_projection_and_probe(self):
        data = spectrum()
        cells = reference(data, 3)
        bands = {"all": range(6), "zero": [2], "-1": [1], "+1": [3],
                 "-2": [0], "+2": [4], "first": [1, 3], "second": [0, 4],
                 "higher": [0, 4, 5], "other": [5], "dc": [2]}
        for axis, sign in ((2, -1), (3, 1)):
            for band, keep in bands.items():
                with self.subTest(axis=axis, band=band):
                    args = 3, band, axis, 48.
                    plain = pupil.project(data, *args)
                    with patch.object(pupil, "_BLOCK", 10):
                        result = pupil.project(data, *args, classify=True)
                    expected = np.zeros((2, 6, 3, 3))
                    for row, col in np.ndindex(3, 3):
                        selected = []
                        for item in cells.get((row, col), []):
                            i, j = item["i"], item["j"]
                            if band == "dc" and (i or j):
                                continue
                            t = (sign*i+j)*48 / (math.sqrt(2)*data.op.size)
                            m = math.floor(abs(t)+.5)*(-1 if t < 0 else 1)
                            group = m+2 if abs(m) <= 2 else 5
                            if group in keep:
                                expected[:, group, row, col] += item["before"], item["after"]
                                selected.append(item)
                        selected.sort(key=lambda x: (x["after"], x["before"]), reverse=True)
                        hits = pupil.probe(data, col-1, row-1, *args, limit=256)
                        self.assertEqual(hits, selected)
                        self.assertEqual(result["counts"][row, col], len(selected))
                    for key in ("counts", "before", "after"):
                        np.testing.assert_array_equal(result[key], plain[key])
                    np.testing.assert_array_equal(result["groups"], expected)
                    np.testing.assert_allclose(expected.sum(1), [plain["before"], plain["after"]],
                                               rtol=1e-14, atol=0)

    def test_outside_points(self):
        beams = [[0., 0., 1.], [.4, .3, 0.], [-.4, .3, .5]]
        for axis, sign in ((2, -1), (3, 1)):
            expected = []
            for index, (sx, sy, weight) in enumerate(beams):
                for m in range(-2, 3):
                    x, y = sx+sign*m/math.sqrt(2), sy+m/math.sqrt(2)
                    if weight and x*x+y*y > 1+3e-12:
                        expected.append([x, y, m, index, sx, sy])
            actual = pupil.outside_points(dict(wavelength=8, na=.5), beams, axis, 16.)
            np.testing.assert_allclose(actual, expected, rtol=1e-14)

    def test_large_grid_block_limit_and_cancel(self):
        # 广播只读视图，不为测试输入分配整幅功率数组。
        n = 4096
        op = SimpleNamespace(freq=np.arange(n)-n//2, size=n, F=n, clear=1.,
                             beams=[[0., 0., 1.]], _amp=lambda x, y: np.ones_like(x))
        data = SimpleNamespace(op=op, incident=np.broadcast_to(1., (n, n)))
        indices = order_axes.indices
        sizes = []

        def checked(i, j, *args):
            self.assertEqual(i.ndim, 1)
            self.assertEqual(i.shape, j.shape)
            self.assertLessEqual(i.size, pupil._BLOCK)
            sizes.append(i.size)
            return indices(i, j, *args)

        with patch.object(order_axes, "indices", checked):
            with self.assertRaises(InterruptedError):
                pupil.project(data, 5, "first", 2, 44., classify=True,
                              cancel=lambda: len(sizes) >= 2)
            self.assertEqual(len(sizes), 2)


if __name__ == "__main__":
    unittest.main()
