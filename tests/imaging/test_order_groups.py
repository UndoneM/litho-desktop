"""全源瞳面按参考轴分带的逐格功率、筛选及取消。"""
import math
import unittest
from unittest.mock import patch

import numpy as np

import litho.imaging.pupil_orders as pupil
from tests.imaging.test_pupil_orders import reference, spectrum


class OrderGroups(unittest.TestCase):
    def test_signed_half_orders(self):
        d = spectrum()
        for i in range(-7, 8):
            for axis in (0, 1):
                m = pupil.order_of(d, i, -i, axis, 32.)
                self.assertIs(type(m), int)
                self.assertEqual(m, ((abs(i)+1)//2)*(1 if i >= 0 else -1)*(-1)**axis)
        for pitch in (0, -1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                pupil.order_of(d, 0, 1, 0, pitch)
            with self.assertRaises(ValueError):
                pupil.project(d, 5, pitch=pitch, classify=True)
        with self.assertRaises(ValueError):
            pupil.order_of(d, 0, 1, 4, 32.)

    def test_cells_filters_and_probe(self):
        d = spectrum()
        side = 3
        cells = reference(d, side)
        bands = {"all": range(6), "zero": [2], "-1": [1], "+1": [3],
                 "-2": [0], "+2": [4], "first": [1, 3], "second": [0, 4],
                 "higher": [0, 4, 5], "other": [5], "dc": [2]}
        for axis in (0, 1):
            for band, keep in bands.items():
                with self.subTest(axis=axis, band=band):
                    args = d, side, band, axis, 32.
                    plain = pupil.project(*args)
                    result = pupil.project(*args, classify=True)
                    self.assertNotIn("groups", plain)
                    self.assertEqual(result.keys(), plain.keys() | {"groups"})
                    for key in plain:
                        np.testing.assert_array_equal(result[key], plain[key])
                    groups = result["groups"]
                    self.assertEqual(groups.shape, (2, 6, side, side))
                    self.assertEqual(groups.dtype, np.float64)
                    expected = np.zeros_like(groups)
                    for (r, c), items in cells.items():
                        selected = []
                        for item in items:
                            i, j = item["i"], item["j"]
                            if band == "dc" and (i or j):
                                continue
                            k = (i, j)[axis]
                            m = (abs(k)+1)//2 * (-1 if k < 0 else 1)
                            g = m+2 if abs(m) <= 2 else 5
                            if g in keep:
                                expected[0, g, r, c] += item["before"]
                                expected[1, g, r, c] += item["after"]
                                selected.append(item)
                        selected.sort(key=lambda x: (x["after"], x["before"]), reverse=True)
                        hits = pupil.probe(d, c-1, r-1, side, band, axis, 32., limit=256)
                        self.assertEqual(hits, selected)
                        self.assertEqual(result["counts"][r, c], len(selected))
                    np.testing.assert_array_equal(groups, expected)
                    np.testing.assert_allclose(groups.sum(1), [plain["before"], plain["after"]],
                                               rtol=1e-14, atol=0)
                    if band == "all":
                        self.assertTrue(np.all(groups[0].sum((1, 2)) > 0))
                        self.assertGreater(np.count_nonzero(groups[0, :, 1, 1]), 1)

    def test_rim_and_blocked_output(self):
        d = spectrum()
        d.op.beams = np.array([[0., 0., 1.]])
        d.op.pupil = np.array([[1., 1.], [0., 0.]])
        d.incident.fill(0.)
        d.incident[d.h+4, d.h] = 2.
        d.incident[d.h+4, d.h+1] = 10.
        d.incident[d.h-4, d.h] = 1e-280
        g = pupil.project(d, 5, axis=1, pitch=32., classify=True)["groups"]
        self.assertEqual(np.count_nonzero(g), 3)
        self.assertEqual(g[0, 4, 4, 2], 2.)
        self.assertEqual(g[1, 4, 4, 2], 0.)
        np.testing.assert_array_equal(g[:, 0, 0, 2], [1e-280, 1e-280*d.op.edge**2])

    def test_blocks_and_cancel(self):
        d = spectrum()
        events = []
        normal = pupil.project(d, 7, classify=True)
        with patch.object(pupil, "_BLOCK", 10):
            def report(fraction, message):
                events.append(fraction)

            blocked = pupil.project(d, 7, progress=report, classify=True)
            for key in ("groups", "before", "after", "counts"):
                np.testing.assert_array_equal(blocked[key], normal[key])
            self.assertEqual(events, sorted(events))
            self.assertEqual((events[0], events[-1]), (0., 1.))
            events.clear()
            with self.assertRaises(InterruptedError):
                pupil.project(d, 7, progress=report, cancel=lambda: len(events) >= 2,
                              classify=True)
            self.assertLess(events[-1], .5)


if __name__ == "__main__":
    unittest.main()
