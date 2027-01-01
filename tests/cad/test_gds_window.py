"""以 nm 为单位验证 GDS 空间索引。仅小版图使用全展开作为基准。"""
from itertools import islice
import math
import unittest

import gdstk
import numpy as np

from litho.cad.gds_window import WindowIndex


def clipped(polygons, spec, window):
    selected = [p for p in polygons if (p.layer, p.datatype) == spec]
    return gdstk.boolean(selected, window, "and", precision=1e-4)


class WindowIndexTests(unittest.TestCase):
    def check_crop(self, index, flat, specs, center, width):
        x, y = center
        r = width / 2
        window = gdstk.rectangle((x - r, y - r), (x + r, y + r))
        candidates = list(index.polygons(set(specs), center, width))
        for p in candidates:
            self.assertIn((p.layer, p.datatype), specs)
        # 按层做对称差，避免其他层或等面积的错位图形掩盖漏选。
        for spec in specs:
            expected = clipped(flat, spec, window)
            actual = clipped(candidates, spec, window)
            diff = gdstk.boolean(expected, actual, "xor", precision=1e-4)
            self.assertFalse(diff, (spec, center, width, sum(p.area() for p in diff)))
        return candidates

    def test_empty_cell_and_empty_windows(self):
        empty = WindowIndex(gdstk.Cell("EMPTY"))
        self.assertIsNone(empty.bounds)
        self.assertEqual(list(empty.polygons({(0, 0)}, (0, 0), 10)), [])

        top = gdstk.Cell("TOP").add(gdstk.rectangle((-90, -50), (-70, -20)),
                                    gdstk.rectangle((70, 20), (90, 50)))
        index = WindowIndex(top)
        np.testing.assert_allclose(index.bounds, ((-90, -50), (90, 50)))
        for center in [(0, 0), (-200, -200)]:
            self.assertEqual(list(index.polygons({(0, 0)}, center, 10)), [])
        self.assertEqual(list(index.polygons({(0, 1)}, (-80, -30), 10)), [])

    def test_nested_transformed_arrays(self):
        leaf = gdstk.Cell("LEAF").add(
            gdstk.Polygon([(-17, -6), (13, -4), (-9, 16)], layer=3, datatype=2),
            gdstk.rectangle((5, 7), (19, 15), layer=3, datatype=7),
            gdstk.rectangle((-8, -8), (8, 8), layer=4, datatype=2))
        mid = gdstk.Cell("MID").add(gdstk.Reference(
            leaf, origin=(-31, 14), rotation=math.pi / 5, x_reflection=True,
            magnification=1.5, columns=4, rows=3, spacing=(71, 53)))
        top = gdstk.Cell("TOP").add(
            gdstk.Reference(mid, origin=(-420, -320), rotation=-math.pi / 2,
                            magnification=0.75, columns=2, rows=2, spacing=(350, 310)),
            gdstk.Reference(leaf, origin=(90, -50), rotation=math.pi / 7))
        flat = top.get_polygons()
        index = WindowIndex(top)
        specs = {(3, 2), (3, 7)}
        # 从实际展开的图形取窗，保证各行列、首尾实例均有非空的局部裁切。
        for p in flat:
            if (p.layer, p.datatype) in specs:
                center = tuple(p.points.mean(axis=0))
                with self.subTest(center=center):
                    self.check_crop(index, flat, specs, center, 19)
        self.check_crop(index, flat, {(3, 2)}, (-200, -400), 1200)

    def test_path_width_and_datatype(self):
        leaf = gdstk.Cell("WIRE").add(
            gdstk.FlexPath([(-100, 0), (100, 0)], 20, simple_path=True,
                           layer=3, datatype=7),
            gdstk.rectangle((-90, -10), (90, 10), layer=3, datatype=2))
        top = gdstk.Cell("TOP").add(gdstk.Reference(
            leaf, origin=(-50, -60), rotation=math.pi / 2, magnification=2))
        flat = top.get_polygons()
        index = WindowIndex(top)
        np.testing.assert_allclose(index.bounds, ((-70, -260), (-30, 140)))
        # 窗口只碰到线宽边缘，中心线在窗外。
        self.check_crop(index, flat, {(3, 7)}, (-31, -60), 6)

    def test_independent_unclipped_copies(self):
        leaf = gdstk.Cell("LEAF").add(gdstk.rectangle((0, 0), (20, 30)))
        top = gdstk.Cell("TOP").add(
            gdstk.rectangle((-20, -30), (0, 0)),
            gdstk.Reference(leaf, origin=(60, 80)))
        flat = top.get_polygons()
        index = WindowIndex(top)
        for center, bounds in [((-5, -5), ((-20, -30), (0, 0))),
                               ((65, 85), ((60, 80), (80, 110)))]:
            args = index, flat, {(0, 0)}, center, 4
            first, = self.check_crop(*args)
            second, = self.check_crop(*args)
            np.testing.assert_allclose(first.bounding_box(), bounds)
            first.translate(1000, 2000)
            first.layer = 99
            np.testing.assert_allclose(second.bounding_box(), bounds)
            self.assertEqual(second.layer, 0)
            self.check_crop(*args)
        np.testing.assert_allclose(index.bounds, ((-20, -30), (80, 110)))
        current = top.get_polygons()
        self.assertEqual(len(current), len(flat))
        for p, original in zip(current, flat):
            np.testing.assert_array_equal(p.points, original.points)
            self.assertEqual((p.layer, p.datatype), (original.layer, original.datatype))

    def test_huge_rotated_array(self):
        # 6 亿个实例。镜像后旋转 90 度交换 x、y，阵列步距不随放大率变化。
        leaf = gdstk.Cell("UNIT").add(gdstk.rectangle((2, 3), (7, 9), layer=8))
        top = gdstk.Cell("TOP").add(gdstk.Reference(
            leaf, origin=(-500, -700), rotation=math.pi / 2, x_reflection=True,
            magnification=2, columns=30000, rows=20000, spacing=(40, 60)))
        index = WindowIndex(top)
        np.testing.assert_allclose(index.bounds,
                                   ((-494, -696), (-482 + 19999*60, -686 + 29999*40)),
                                   rtol=0, atol=1e-6)
        for col, row in [(0, 0), (23456, 12345), (29999, 19999)]:
            x, y = -500 + row*60, -700 + col*40
            hits = index.polygons({(8, 0)}, (x + 12, y + 9), 4)
            hit, = islice(hits, 2)
            np.testing.assert_allclose(hit.bounding_box(), ((x + 6, y + 4), (x + 18, y + 14)),
                                       rtol=0, atol=1e-6)
            self.assertAlmostEqual(hit.area(), 120, places=5)
        self.assertEqual(list(index.polygons({(8, 0)}, (-470, -670), 4)), [])

    def test_invalid_window(self):
        index = WindowIndex(gdstk.Cell("TOP").add(gdstk.rectangle((0, 0), (10, 10))))
        for width in [0, -1, math.inf, math.nan]:
            with self.subTest(width=width), self.assertRaises(ValueError):
                list(index.polygons({(0, 0)}, (0, 0), width))
        for center in [(math.nan, 0), (0, math.inf)]:
            with self.subTest(center=center), self.assertRaises(ValueError):
                list(index.polygons({(0, 0)}, center, 10))


if __name__ == "__main__":
    unittest.main()
