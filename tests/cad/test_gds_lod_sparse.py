"""Sparse cells must keep their empty space when array visits are coalesced."""
import math
import unittest
from unittest.mock import patch

import gdstk
import numpy as np

from litho.cad.gds_lod import _Overview, overview
from litho.cad.gds_window import WindowIndex


def pair():
    return gdstk.Cell("pair").add(
        gdstk.rectangle((0, 0), (10, 10)),
        gdstk.rectangle((1000000, 0), (1000010, 10)))


class SparseOverviewTests(unittest.TestCase):
    def test_vertical_array_and_empty_crop(self):
        ref = gdstk.Reference(pair(), columns=1, rows=5000, spacing=(0, 200))
        idx = WindowIndex(gdstk.Cell("top").add(ref))
        image = overview(idx, {(0, 0)}, (0, 0, 1000010, 1000000), 64, 64)
        self.assertTrue(image[:, [0, -1]].all())
        self.assertEqual(np.count_nonzero(image), 128)
        crop = overview(idx, {(0, 0)}, (100000, 0, 900000, 1000000), 64, 64)
        self.assertFalse(crop.any())

    def test_ten_billion_nested_rotated_with_hidden_layer(self):
        leaf = pair().add(gdstk.rectangle((0, 0), (1000010, 10), layer=4))
        mid = gdstk.Cell("mid").add(gdstk.Reference(leaf, x_reflection=True))
        ref = gdstk.Reference(mid, columns=100000, rows=100000, spacing=(.01, 10))
        top = gdstk.Cell("top").add(gdstk.Reference(
            gdstk.Cell("grid").add(ref), rotation=math.pi/2))
        idx = WindowIndex(top)
        box = (-1000000, 0, 20, 1001020)
        with patch.object(idx, "polygons", side_effect=AssertionError), \
                patch.object(_Overview, "merge", autospec=True,
                             side_effect=_Overview.merge) as merge:
            image = overview(idx, {(0, 0)}, box, 64, 64)
            self.assertLessEqual(merge.call_count, 4)
        self.assertTrue(image[[0, -1], :].all())
        self.assertFalse(image[1:-1].any())
        self.assertTrue(overview(idx, {(4, 0)}, box, 64, 64).all())

    def test_over_budget_keeps_late_geometry(self):
        leaf = pair()
        # The first table fits, the second exceeds the template budget.
        for i in range(40):
            leaf.add(gdstk.rectangle((500000+i, 0), (500010+i, 10), layer=1))
        ref = gdstk.Reference(leaf, columns=1, rows=5000, spacing=(0, 200))
        idx = WindowIndex(gdstk.Cell("top").add(ref))
        box = (0, 0, 1000010, 1000000)
        both = overview(idx, {(0, 0), (1, 0)}, box, 64, 64)
        self.assertTrue(both[:, [0, 32, -1]].all())
        ends = overview(idx, {(0, 0)}, box, 64, 64)
        self.assertFalse(ends[:, 1:-1].any())

    def test_explicit_and_negative_steps(self):
        for rep in (gdstk.Repetition(y_offsets=-np.arange(1, 5000)*200.),
                    gdstk.Repetition(columns=1, rows=5000, spacing=(0, -200))):
            ref = gdstk.Reference(pair(), (0, 999800))
            ref.repetition = rep
            idx = WindowIndex(gdstk.Cell("top").add(ref))
            a = overview(idx, {(0, 0)}, (0, 0, 1000010, 1000000), 64, 64)
            self.assertTrue(a[:, [0, -1]].all())
            self.assertFalse(a[:, 1:-1].any())

    def test_sparse_rows_of_dense_columns(self):
        ref = gdstk.Reference(pair(), columns=100000, rows=3, spacing=(.01, 40000))
        idx = WindowIndex(gdstk.Cell("top").add(ref))
        a = overview(idx, {(0, 0)}, (0, 0, 1001020, 100000), 64, 100)
        self.assertTrue(a[[19, 59, 99], :][:, [0, -1]].all())
        self.assertEqual(np.count_nonzero(a), 6)


if __name__ == "__main__":
    unittest.main()
