"""Work-based progress and query equivalence for GDS spatial indexing."""
import unittest
from unittest.mock import patch

import gdstk
import numpy as np

import litho.cad.gds_window as gw


class CountingCell(gdstk.Cell):
    reads = 0

    @property
    def polygons(self):
        self.reads += 1
        return super().polygons


class IndexProgressTests(unittest.TestCase):
    def check_progress(self, values):
        self.assertEqual(values[0], 0.)
        self.assertEqual(values[-1], 1.)
        self.assertTrue(all(a < b for a, b in zip(values, values[1:])))
        self.assertLessEqual(len(values), 1001)

    def test_empty_and_failed_builds(self):
        values = []
        self.assertIsNone(gw.WindowIndex(gdstk.Cell("EMPTY"), values.append).bounds)
        self.check_progress(values)
        bad = gdstk.Cell("BAD").add(gdstk.rectangle((0, 0), (np.nan, 1)))
        missing = gdstk.Cell("MISSING").add(gdstk.Reference("UNKNOWN"))
        for cell in (bad, missing):
            values = []
            with self.assertRaises(ValueError):
                gw.WindowIndex(cell, progress=values.append)
            self.assertEqual(values[0], 0.)
            self.assertTrue(all(0 <= f < 1 for f in values))

    def test_callback_error_is_not_a_geometry_error(self):
        cell = gdstk.Cell("STOP").add(gdstk.rectangle((0, 0), (1, 1)))
        values = []

        def cancel(f):
            values.append(f)
            if f > 0:
                raise RuntimeError("cancel")

        with self.assertRaisesRegex(RuntimeError, "cancel"):
            gw.WindowIndex(cell, cancel)
        self.assertLess(values[-1], 1.)

    def test_group_boxes_and_sort_in_order(self):
        n = 70003
        cell = CountingCell("FLAT")
        xy = np.random.default_rng(83).integers(-500, 500, (n, 2))
        for start in range(0, n, 1000):
            cell.add(*(gdstk.rectangle((x, y), (x+2, y+1))
                       for x, y in xy[start:start+1000]))
        events = []
        boxes = sorts = 0
        poly_box, argsort = gw._poly_box, np.argsort

        def measure_box(p):
            nonlocal boxes
            boxes += 1
            return poly_box(p)

        def measure_sort(*args, **kwargs):
            nonlocal sorts
            result = argsort(*args, **kwargs)
            sorts += 1
            return result

        with patch.object(gw, "_poly_box", measure_box), patch.object(np, "argsort", measure_sort):
            result = gw.WindowIndex(cell, lambda f: events.append((f, boxes, sorts)))
        self.check_progress([f for f, _, _ in events])
        self.assertEqual(cell.reads, 1)
        self.assertEqual(boxes, n)
        self.assertGreater(sum(f > 0 and i == 0 for f, i, _ in events), 2)
        self.assertGreater(len({i for _, i, _ in events if 0 < i < n}), 3)
        self.assertGreater(len({s for _, _, s in events if 0 < s < sorts}), 2)
        self.assertGreater(sum(s == sorts for _, _, s in events), 2)
        expected = gw.WindowIndex(cell)
        self.assertEqual(result.bounds, expected.bounds)
        a, b = result._root.tables[0][1], expected._root.tables[0][1]
        for attr in ("boxes", "order", "blocks"):
            np.testing.assert_array_equal(getattr(a, attr), getattr(b, attr))
        for window in (a.bounds, (-5, -1, 10, 6)):
            self.assertEqual(list(a.query(window)), list(b.query(window)))

    def test_late_layer_change_and_scaled_paths(self):
        leaf = CountingCell("LEAF")
        for y in range(10):
            leaf.add(*(gdstk.rectangle((x, y), (x+1, y+1)) for x in range(1000)))
        leaf.add(gdstk.rectangle((2, 3), (4, 5), datatype=7),
                 gdstk.FlexPath([(0, 0), (4, 0)], 1, scale_width=False, layer=2),
                 gdstk.FlexPath([(0, 0), (0, 6)], 2, layer=3))
        mid = gdstk.Cell("MID").add(gdstk.Reference(leaf, columns=3, rows=2, spacing=(20, 10)))
        root = gdstk.Cell("TOP").add(gdstk.Reference(mid), gdstk.Reference(mid, magnification=2),
                                     gdstk.Reference(gdstk.Cell("EMPTY")))
        values = []
        actual = gw.WindowIndex(root, values.append)
        self.check_progress(values)
        self.assertEqual(leaf.reads, 1)
        expected = gw.WindowIndex(root)
        self.assertEqual(actual.bounds, expected.bounds)
        specs = {(0, 0), (0, 7), (2, 0), (3, 0)}
        self.assertEqual(actual.first_center(specs), expected.first_center(specs))

        def crop(index):
            return [(p.layer, p.datatype, p.points.tolist())
                    for p in index.polygons_rect(specs, (2, 3), 9, 7)]

        self.assertEqual(crop(actual), crop(expected))
        self.assertEqual({(a, b) for a, b, _ in crop(actual)}, specs)

    def test_many_references_to_shared_cell(self):
        leaf = CountingCell("ONE").add(gdstk.rectangle((0, 0), (1, 1)))
        top = gdstk.Cell("MANY")
        for y in range(33):
            top.add(*(gdstk.Reference(leaf, (x, y)) for x in range(1000)))
        events = []
        count = 0
        ref_box = gw._ref_box

        def measure(*args):
            nonlocal count
            count += 1
            return ref_box(*args)

        with patch.object(gw, "_ref_box", measure):
            index = gw.WindowIndex(top, lambda f: events.append((f, count)))
        self.check_progress([f for f, _ in events])
        self.assertEqual(count, 33000)
        self.assertEqual(leaf.reads, 1)
        self.assertGreater(sum(i == 0 for _, i in events), 5)
        self.assertGreater(len({i for _, i in events if 0 < i < count}), 2)
        self.assertEqual(index.bounds, ((0, 0), (1000, 33)))
        self.assertEqual(len(list(index.polygons({(0, 0)}, (1, 2), 2))), 12)


if __name__ == "__main__":
    unittest.main()
