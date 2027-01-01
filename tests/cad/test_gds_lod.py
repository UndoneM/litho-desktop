"""Occupancy checks in nm. Only small reference layouts are flattened."""
import math
import unittest
from unittest.mock import patch

import gdstk
import numpy as np

from litho.cad.gds_lod import overview
from litho.cad.gds_window import WindowIndex


class OverviewTests(unittest.TestCase):
    def test_layers_orientation_and_intensity(self):
        cell = gdstk.Cell("C").add(
            gdstk.rectangle((-1, 6), (2, 8), layer=1),
            gdstk.rectangle((1, 6), (2, 8), layer=1),
            gdstk.rectangle((7, 0), (10, 2), layer=1, datatype=2))
        idx = WindowIndex(cell)
        box = (0, 0, 10, 8)
        a = overview(idx, [(1, 0)], box, 10, 4)
        self.assertEqual(a.shape, (4, 10))
        self.assertEqual(a.dtype, np.uint8)
        self.assertEqual(np.count_nonzero(a), 2)
        self.assertGreater(a[0, 1], a[0, 0])
        b = overview(idx, [(1, 2)], box, 10, 4)
        self.assertTrue(b[-1, 7:].all())
        self.assertEqual(np.count_nonzero(b), 3)
        for specs in ([], [(2, 0)]):
            self.assertFalse(overview(idx, specs, box, 10, 4).any())

    def test_nested_transform_and_selected_bounds(self):
        leaf = gdstk.Cell("L").add(
            gdstk.rectangle((1, 3), (4, 6), layer=4),
            gdstk.rectangle((500, 300), (501, 305), layer=7))
        mid = gdstk.Cell("M").add(gdstk.Reference(
            leaf, rotation=math.pi/5, columns=4, rows=3, spacing=(30, 35)))
        top = gdstk.Cell("T").add(gdstk.Reference(
            mid, origin=(30, -20), magnification=1.5, x_reflection=True,
            rotation=math.pi/2))
        a = overview(WindowIndex(top), [(4, 0)], (-100, -100, 300, 300), 400, 400)
        for p in top.get_polygons():
            if p.layer == 4:
                x, y = p.points.mean(axis=0)
                self.assertTrue(a[math.floor(300-y), math.floor(x+100)])
        self.assertLess(np.count_nonzero(a), 1000)

    def test_flat_blocks_and_crop(self):
        cell = gdstk.Cell("T")
        for i in range(10000):
            x, y = i % 100, i // 100
            cell.add(gdstk.rectangle((x, y), (x+.25, y+.25)))
        idx = WindowIndex(cell)
        self.assertTrue(overview(idx, [(0, 0)], (0, 0, 100, 100), 100, 100).all())
        crop = overview(idx, [(0, 0)], (96, 95, 100, 100), 16, 20)
        self.assertTrue(crop[3::4, ::4].all())
        self.assertEqual(np.count_nonzero(crop), 20)

    def test_ten_billion_and_far_crop(self):
        leaf = gdstk.Cell("L").add(gdstk.rectangle((0, 0), (100, 100)))
        ref = gdstk.Reference(leaf, columns=100000, rows=100000, spacing=(1040, 1320))
        idx = WindowIndex(gdstk.Cell("T").add(ref))
        with patch.object(idx, "polygons", side_effect=AssertionError):
            a = overview(idx, [(0, 0)], (0, 0, 104000000, 132000000), 520, 660)
            self.assertTrue(a.all())
            for col, row in [(0, 0), (55222, 23123), (99999, 99999)]:
                x, y = col*1040, row*1320
                crop = overview(idx, [(0, 0)], (x, y, x+1040, y+1320), 104, 132)
                self.assertTrue(crop[-10:, :10].all())
                self.assertEqual(np.count_nonzero(crop), 100)

    def test_sparse_stripes_and_diagonal(self):
        p = gdstk.rectangle((0, 0), (1, 1))
        p.repetition = gdstk.Repetition(columns=10000000, rows=3, spacing=(1, 40))
        a = overview(WindowIndex(gdstk.Cell("A").add(p)), [(0, 0)],
                     (0, 0, 10000000, 100), 200, 100)
        self.assertTrue(a[[19, 59, 99]].all())
        self.assertEqual(np.count_nonzero(a), 600)
        q = gdstk.rectangle((0, 0), (1, 1))
        q.repetition = gdstk.Repetition(columns=100000, rows=100000,
                                       v1=(1, 1), v2=(-1, 1))
        idx = WindowIndex(gdstk.Cell("B").add(q))
        b = overview(idx, [(0, 0)], (-100000, 0, 100000, 200000), 200, 200)
        self.assertTrue(b[100, 100])
        self.assertFalse(b[5, 5])
        self.assertTrue(19000 < np.count_nonzero(b) < 21000)

    def test_explicit_and_negative_steps(self):
        p = gdstk.rectangle((0, 0), (1, 1))
        p.repetition = gdstk.Repetition(offsets=[(10, 10), (20, 20)])
        ref = gdstk.Reference(gdstk.Cell("L").add(p), origin=(100, 0))
        ref.repetition = gdstk.Repetition(columns=3, rows=1, spacing=(-50, 0))
        idx = WindowIndex(gdstk.Cell("T").add(ref))
        a = overview(idx, [(0, 0)], (0, 0, 121, 21), 121, 21)
        self.assertEqual(np.count_nonzero(a), 9)
        self.assertTrue(a[0, [20, 70, 120]].all())

    def test_nested_repetitions_preserve_streets(self):
        leaf = gdstk.Cell("UNIT").add(gdstk.rectangle((0, 0), (1, 1)))
        block = gdstk.Cell("BLOCK").add(gdstk.Reference(
            leaf, columns=10000, rows=10000, spacing=(1, 1)))
        top = gdstk.Cell("TOP").add(gdstk.Reference(
            block, columns=20, rows=20, spacing=(20000, 20000)))
        idx = WindowIndex(top)
        a = overview(idx, [(0, 0)], (0, 0, 400000, 400000), 400, 400)
        self.assertTrue(a[5+10::20, 5::20].all())
        self.assertFalse(a[:, 15::20].any())
        self.assertFalse(a[5::20].any())

    def test_rotated_mirrored_huge_array(self):
        leaf = gdstk.Cell("L").add(gdstk.rectangle((2, 3), (7, 9)))
        top = gdstk.Cell("T").add(gdstk.Reference(
            leaf, origin=(-500, -700), rotation=math.pi/2, x_reflection=True,
            magnification=2, columns=30000, rows=20000, spacing=(40, 60)))
        idx = WindowIndex(top)
        x, y = -500 + 19999*60, -700 + 29999*40
        a = overview(idx, [(0, 0)], (x, y, x+60, y+40), 60, 40)
        self.assertTrue(a[26:36, 6:18].all())
        self.assertFalse(a[:, 20:].any())
        self.assertFalse(a[:24].any())

    def test_invalid_or_empty(self):
        idx = WindowIndex(gdstk.Cell("E"))
        self.assertFalse(overview(idx, [(0, 0)], (0, 0, 1, 1), 1, 1).any())
        for box in [(0, 0, 0, 1), (0, 0, math.inf, 1), (0, math.nan, 1, 1)]:
            with self.assertRaises(ValueError):
                overview(idx, [], box, 2, 3)
        with self.assertRaises(ValueError):
            overview(idx, [], (0, 0, 1, 1), 0, 1)


if __name__ == "__main__":
    unittest.main()
