"""单位瞳外几何标记的轴向、边界和源索引。"""
import unittest

import numpy as np

from litho.imaging.pupil_orders import outside_points


class OutsidePoints(unittest.TestCase):
    def test_both_axes_and_source_indices(self):
        c = dict(wavelength=8, na=.5)
        beams = np.array([[.25, -.125, .3], [0., 0., 0.], [-.5, .375, .7], [1.1, 0., .1]])
        original = beams.copy()
        for axis in (0, 1):
            expected = []
            for index, (sx, sy, weight) in enumerate(beams):
                for m in range(-2, 3):
                    x = sx + (m*.8 if axis == 0 else 0)
                    y = sy + (m*.8 if axis == 1 else 0)
                    if weight and x*x+y*y > 1+3e-12:
                        expected.append([x, y, m, index, sx, sy])
            result = outside_points(c, beams, axis, 20.)
            self.assertEqual(result.dtype, np.float64)
            np.testing.assert_allclose(result, expected, rtol=1e-15, atol=0)
            self.assertTrue(np.any(result[:, 2] == 0))
        np.testing.assert_array_equal(beams, original)

    def test_rim_and_empty(self):
        c = dict(wavelength=10, na=.5)
        for beams in ([], np.empty((0, 3)), [[0, 0]], [[0, 0, 1]]):
            points = outside_points(c, beams, 0, 40)
            self.assertEqual(points.shape, (0, 6))
            self.assertEqual(points.dtype, np.float64)
        pts = outside_points(c, [[0, 0]], 1, 20)
        np.testing.assert_array_equal(pts, [[0, -2, -2, 0, 0, 0], [0, 2, 2, 0, 0, 0]])
        self.assertEqual(outside_points(c, [[1e-13, 0]], 0, 40).shape, (0, 6))
        self.assertEqual(outside_points(c, [[1e-8, 0]], 0, 40).shape, (1, 6))

    def test_overlaps(self):
        pts = outside_points(dict(wavelength=8, na=.5), [[0, 0], [.75, 0]], 0, 16/.75)
        hits = pts[pts[:, 0] == 1.5]
        np.testing.assert_array_equal(hits[:, 2:4], [[2, 0], [1, 1]])

    def test_invalid_inputs(self):
        for c, axis, pitch in [({}, -1, 10), ({}, 0, 0), ({}, 1, np.inf),
                               ({"na": 0}, 1, 10), ({"wavelength": np.nan}, 0, 10)]:
            with self.assertRaises(ValueError):
                outside_points(c, [[0, 0]], axis, pitch)


if __name__ == "__main__":
    unittest.main()
