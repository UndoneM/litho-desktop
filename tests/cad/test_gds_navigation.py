"""Navigation must not flatten the source or mutate its geometry."""
import math
import unittest
from unittest.mock import patch

import gdstk
import numpy as np

import litho.cad.gds_navigation as nav
import litho.cad.gds_patch as gds_patch
from litho.cad.gds_window import WindowIndex


A, B = (1, 0), (2, 7)


def rect(x, y, u, v, spec=A):
    return gdstk.rectangle((x, y), (u, v), *spec)


def edit(box, *polys, spec=A):
    return dict(spec=spec, box=box, polys=[p.points.tolist() for p in polys])


class NavigationTests(unittest.TestCase):
    def check_feature(self, index, specs, patches=()):
        center, box, spec = nav.locate_feature(index, specs, patches)
        self.assertIn(spec, specs)
        x, y = center
        # Independent local query of the real composite, including hole edges.
        query = x-1, y-1, x+1, y+1
        for p in gds_patch.iter_polys(index, {spec}, query, patches):
            if not p.contain(center):
                continue
            # Local queries ignore cuts outside the window. Assert composite
            # extents separately when edits change a feature's bounds.
            if not patches:
                np.testing.assert_allclose(np.ravel(p.bounding_box()), box, atol=1e-6)
            for dx, dy in ((.001, 0), (-.001, 0), (0, .001), (0, -.001)):
                self.assertTrue(p.contain(x+dx, y+dy))
            return center, box, spec
        self.fail("No composite geometry at the located point")

    def test_empty_selection_and_empty_cell(self):
        idx = WindowIndex(gdstk.Cell("empty"))
        full = WindowIndex(gdstk.Cell("full").add(rect(0, 0, 20, 30)))
        for index, specs in [(idx, {A}), (full, set()), (full, {B})]:
            self.assertIsNone(nav.navigation_bounds(index, specs))
            with self.assertRaises(ValueError):
                nav.locate_feature(index, specs, [])
        added = edit((0, 0, 10, 10), rect(2, 4, 6, 8, B), spec=B)
        self.assertEqual(self.check_feature(idx, {B}, [added]),
                         ((4, 6), (2, 4, 6, 8), B))

    def test_alternating_rotations_and_hidden_outlier(self):
        c = gdstk.Cell("leaf").add(rect(0, 0, 100, 100), rect(1e9, 2e8, 2e9, 3e8, B))
        for k in range(32):
            c = gdstk.Cell(str(k)).add(gdstk.Reference(c, rotation=(-1)**k*math.pi/4))
        idx = WindowIndex(c)
        self.assertEqual(nav.navigation_bounds(idx, iter([A])), (0, 0, 100, 100))
        self.assertEqual(nav.navigation_bounds(idx, {B}), (1e9, 2e8, 2e9, 3e8))
        self.assertEqual(self.check_feature(idx, {A})[0], (50, 50))

    def test_mirror_rotation_scale_and_parent_offsets(self):
        shape = gdstk.Polygon([(0, 0), (30, 0), (5, 10)], *A)
        shape.repetition = gdstk.Repetition(offsets=[(-30, 70), (100, -90)])
        leaf = gdstk.Cell("leaf").add(shape, rect(1e6, 1e6, 2e6, 2e6, B))
        ref = gdstk.Reference(leaf, (120, 24), .35, 2, True)
        ref.repetition = gdstk.Repetition(columns=3, rows=4, v1=(-8, 10), v2=(30, 7))
        mid = gdstk.Cell("mid").add(ref)
        top = gdstk.Cell("top")
        for pos in [(120, 400), (-200, 600)]:
            top.add(gdstk.Reference(mid, pos, -.6, 1.5, True))
        idx = WindowIndex(top)
        # Only this tiny fixture is flattened to provide an independent oracle.
        pts = np.vstack([p.points for p in top.get_polygons(layer=1, datatype=0)])
        expected = np.r_[pts.min(axis=0), pts.max(axis=0)]
        np.testing.assert_allclose(nav.navigation_bounds(idx, {A}), expected)
        with patch.object(nav, "_BOUND_WORK", 1):
            x, y, u, v = nav.navigation_bounds(idx, {A})
            self.assertTrue(np.all([x, y] <= expected[:2]+1e-8))
            self.assertTrue(np.all([u, v] >= expected[2:]-1e-8))
            self.assertLess(u-x, 10000)
        self.check_feature(idx, {A})
        self.assertEqual(shape.repetition.size, 3)

    def test_huge_grid_with_deleted_first_instances(self):
        leaf = gdstk.Cell("pixel").add(rect(0, 0, 10, 20))
        ref = gdstk.Reference(leaf, columns=100000, rows=100000, spacing=(100, 200))
        idx = WindowIndex(gdstk.Cell("grid").add(ref))
        self.assertEqual(nav.navigation_bounds(idx, {A}), (0, 0, 9999910, 19999820))
        cuts = [edit((-1, -1, 9999899, 20000000))]
        self.assertEqual(self.check_feature(idx, {A}, cuts)[0][0], 9999905)
        cuts = [edit((-1, -1, 1234499, 20000000)),
                edit((1234511, -1, 10000000, 20000000))]
        self.assertEqual(self.check_feature(idx, {A}, cuts)[0][0], 1234505)
        with self.assertRaises(ValueError):
            nav.locate_feature(idx, {A}, [edit((-1, -1, 10000000, 20000000))])

    def test_flat_stream_with_single_survivor(self):
        cell = gdstk.Cell("flat")
        for k in range(1000):
            cell.add(rect(k*10, 0, k*10+5, 5))
        patches = [edit((-1, -1, 3730, 6)), edit((3735, -1, 10000, 6))]
        self.assertEqual(self.check_feature(WindowIndex(cell), {A}, patches)[0],
                         (3732.5, 2.5))

    def test_small_feature_before_frame(self):
        top = gdstk.Cell("frame").add(rect(-1e6, -1e6, 1e6, 1e6))
        leaf = gdstk.Cell("detail").add(rect(0, 0, 12, 6, B))
        top.add(gdstk.Reference(leaf, (1.5e9, -1.2e9)))
        idx = WindowIndex(top)
        center, _, spec = self.check_feature(idx, {A, B})
        self.assertEqual((center, spec), ((1.5e9+6, -1.2e9+3), B))
        self.assertEqual(nav.navigation_bounds(idx, {A}), (-1e6, -1e6, 1e6, 1e6))

    def test_concave_ring_and_degenerate(self):
        ring, = gdstk.boolean(rect(0, 0, 100, 100), rect(3, 3, 97, 97), "not", layer=1)
        u = gdstk.Polygon([(0, 0), (100, 0), (100, 100), (95, 100),
                           (95, 5), (5, 5), (5, 100), (0, 100)], *A)
        for shape in [u, ring]:
            self.assertFalse(shape.contain(50, 50))
            idx = WindowIndex(gdstk.Cell("concave").add(shape))
            self.check_feature(idx, {A})
        line = gdstk.Polygon([(0, 0), (1, 1), (2, 2)], *A)
        with self.assertRaises(ValueError):
            nav.locate_feature(WindowIndex(gdstk.Cell("line").add(line)), {A}, [])

    def test_overwrites_deletions_and_partially_cut_source(self):
        shape = rect(0, 0, 100, 100)
        before = shape.points.copy()
        idx = WindowIndex(gdstk.Cell("base").add(shape))
        patches = [edit((0, 0, 80, 100), rect(1, 1, 3, 3)), edit((0, 0, 10, 10))]
        part, = gds_patch.iter_polys(idx, {A}, (0, 0, 100, 100), patches)
        self.assertEqual(self.check_feature(idx, {A}, patches)[1],
                         tuple(np.ravel(part.bounding_box())))
        patches.append(edit((80, 0, 100, 100)))
        with self.assertRaises(ValueError):
            nav.locate_feature(idx, {A}, patches)
        patches.append(edit((200, 200, 300, 300), rect(250, 250, 255, 255)))
        self.assertEqual(self.check_feature(idx, {A}, patches)[1], (250, 250, 255, 255))
        np.testing.assert_array_equal(shape.points, before)


if __name__ == "__main__":
    unittest.main()
