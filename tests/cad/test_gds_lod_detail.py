"""Regression cases for overview detail at hierarchy budget boundaries."""
import math
import unittest
from unittest.mock import patch

import gdstk
import numpy as np

import litho.cad.gds_lod as lod
from litho.cad.gds_window import WindowIndex


def bands(n=20):
    cell = gdstk.Cell("bands")
    for i in range(n):
        for x in (0, 980):
            cell.add(gdstk.rectangle((x+i*20/n, 0), (x+(i+1)*20/n, 1)))
    return cell


def array(cell, rows=100000):
    return gdstk.Cell("grid").add(gdstk.Reference(
        cell, columns=1, rows=rows, spacing=(0, 2)))


class DetailTests(unittest.TestCase):
    def test_budget_boundary_and_empty_crop(self):
        idx = WindowIndex(array(bands()))
        for height in (8190, 8200, 200000):
            gap = lod.overview(idx, {(0, 0)}, (200, 0, 800, height), 100, 100)
            self.assertFalse(gap.any())
        image = lod.overview(idx, {(0, 0)}, (0, 0, 1000, 200000), 100, 100)
        self.assertTrue(image[:, [0, 1, 98, 99]].all())
        self.assertFalse(image[:, 2:98].any())

    def test_separate_columns_above_small_template_limit(self):
        leaf = gdstk.Cell("dots")
        for i in range(63):
            leaf.add(gdstk.rectangle((4*i, 0), (4*i+1, 1)))
        image = lod.overview(WindowIndex(array(leaf)), {(0, 0)},
                             (0, 0, 252, 200000), 252, 64)
        self.assertTrue(image[:, ::4].all())
        self.assertEqual(np.count_nonzero(image), 63*64)

    def test_cluster_budget_and_late_layer(self):
        leaf = bands(500).add(gdstk.rectangle((500, 0), (501, 1), layer=1))
        idx = WindowIndex(array(leaf, 100000000))
        box = (0, 0, 1000, 200000000)
        with patch.object(idx, "polygons", side_effect=AssertionError), \
                patch.object(lod._Overview, "merge", autospec=True,
                             side_effect=lod._Overview.merge) as merge:
            image = lod.overview(idx, {(0, 0), (1, 0)}, box, 1000, 128)
            self.assertLessEqual(merge.call_count, 32)
        self.assertTrue(image[:, [0, 19, 500, 980, 999]].all())
        self.assertFalse(image[:, 20:500].any())
        self.assertFalse(image[:, 501:980].any())
        self.assertFalse(lod.overview(idx, {(0, 0)}, box, 1000, 128)[:, 500].any())

    def test_nested_array_shares_detail_across_siblings(self):
        top = gdstk.Cell("top").add(gdstk.Reference(
            array(bands()), columns=64, rows=1, spacing=(1000, 0)))
        image = lod.overview(WindowIndex(top), {(0, 0)},
                             (0, 0, 64000, 200000), 1280, 200)
        self.assertTrue(image[:, ::20].all())
        self.assertTrue(image[:, 19::20].all())
        self.assertFalse(image[:, 10::20].any())

    def test_rotated_reflected_far_crop(self):
        mid = gdstk.Cell("mid").add(gdstk.Reference(bands(100)))
        top = gdstk.Cell("top").add(gdstk.Reference(
            array(mid), rotation=math.pi/2, x_reflection=True, magnification=2))
        idx = WindowIndex(top)
        gap = lod.overview(idx, {(0, 0)}, (360000, 100, 400000, 1900), 400, 90)
        self.assertFalse(gap.any())
        edge = lod.overview(idx, {(0, 0)}, (360000, 1940, 400000, 2000), 400, 60)
        self.assertTrue(edge[:39].all())
        self.assertFalse(edge[42:].any())

    def test_thin_transformed_view_excludes_offscreen_references(self):
        leaf = gdstk.Cell("two").add(gdstk.rectangle((0, 0), (1, 1)),
                                     gdstk.rectangle((99, 0), (100, 1)))
        mid = gdstk.Cell("strip")
        for y in range(0, 10000, 2):
            mid.add(gdstk.Reference(leaf, origin=(0, y)))
        top = gdstk.Cell("top").add(gdstk.Reference(mid, origin=(10, 0)))
        # Thousands of offscreen references would consume the entire share
        # if the inverse viewport were padded to a square.
        image = lod.overview(WindowIndex(top), {(0, 0)}, (-9900, 0, 10100, 1), 4000, 8)
        self.assertTrue(image[:, [1982, 2001]].all())
        self.assertFalse(image[:, 1983:2001].any())

    def test_explicit_offsets_keep_gap(self):
        ref = gdstk.Reference(bands(100), origin=(0, 20000))
        ref.repetition = gdstk.Repetition(y_offsets=-np.arange(1, 10001)*2.)
        idx = WindowIndex(gdstk.Cell("top").add(ref))
        image = lod.overview(idx, {(0, 0)}, (0, 0, 1000, 20000), 100, 100)
        self.assertTrue(image[:, [0, -1]].all())
        self.assertFalse(image[:, 2:-2].any())

    def test_progress_and_exact_cache(self):
        idx = WindowIndex(array(bands(), 300))
        args = idx, {(0, 0)}, (0, 0, 1000, 600), 200, 600
        values = []
        result = lod.overview(*args, progress=values.append)
        self.assertEqual((values[0], values[-1]), (0., 1.))
        self.assertTrue(np.all(np.diff(values) > 0))
        self.assertTrue(5 < len(values) <= 102)
        self.assertTrue(any(.1 < p < .7 for p in values))
        self.assertTrue(any(.8 < p < 1 for p in values))
        values.clear()
        with patch.object(lod, "_render", side_effect=AssertionError):
            cached = lod.overview(*args, progress=values.append)
            np.testing.assert_array_equal(result, cached)
            cached.fill(0)
            np.testing.assert_array_equal(result, lod.overview(*args))
        self.assertEqual(values, [0., 1.])

    def test_cancel_and_uncached_empty(self):
        idx = WindowIndex(array(bands()))
        args = idx, {(0, 0)}, (100, 0, 900, 200000), 64, 64
        values = []

        def check():
            if values[-1] >= .8:
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            lod.overview(*args, check=check, progress=values.append)
        self.assertLess(values[-1], 1.)
        self.assertNotIn(idx, lod._views)
        values.clear()
        with patch.object(lod, "_CACHE_BYTES", 1):
            self.assertFalse(lod.overview(*args, progress=values.append).any())
        self.assertEqual((values[0], values[-1]), (0., 1.))
        self.assertNotIn(idx, lod._views)


if __name__ == "__main__":
    unittest.main()
