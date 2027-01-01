"""用小版图的逐层 XOR 和巨阵列的结构回读检查另存。"""
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import gdstk as g

from tests._paths import temporary_directory
from litho.cad.gds_save import save_copy


def edit(box, polys=(), spec=(1, 2)):
    return dict(spec=spec, box=box, polys=list(polys))


def rect(a=(0, 0), b=(10, 10)):
    return g.rectangle(a, b, layer=1, datatype=2)


class SaveTests(unittest.TestCase):
    def setUp(self):
        folder = temporary_directory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "新版.gds"
        self.lib = g.Library("SAMPLE", unit=1e-9, precision=1e-12)
        self.leaf = self.lib.new_cell("LEAF").add(rect())
        self.top = self.lib.new_cell("TOP")

    def save(self, patches, name="TOP", **kwargs):
        save_copy(self.lib, name, patches, self.path, **kwargs)
        return g.read_gds(self.path, unit=1e-9)

    def same(self, cell, expected, spec=(1, 2)):
        actual = cell.get_polygons(include_paths=False, layer=spec[0], datatype=spec[1])
        for path in cell.get_paths():
            actual.extend(p for p in path.to_polygons() if (p.layer, p.datatype) == spec)
        diff = g.boolean(actual, expected, "xor", precision=.001)
        self.assertFalse(diff, sum(p.area() for p in diff))

    def test_order_units_and_all_parents(self):
        self.top.add(g.Reference(self.leaf), g.Reference(self.leaf, (20, 0)))
        self.leaf.add(g.rectangle((0, 0), (11, 11), layer=1, datatype=3))
        self.lib.new_cell("OTHER").add(g.Reference(self.leaf, (0, 30)))
        source = self.path.with_name("source.gds")
        self.lib.write_gds(source)
        before = source.read_bytes()
        self.lib = g.read_gds(source, unit=1e-9)
        result = self.save([edit((2, -1, 8, 11), [rect((-1, 4), (12, 6)).points.tolist()]),
                            edit((5, 0, 9.123, 10))], "LEAF", original_unit=1e-6)
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(result.name, "SAMPLE")
        self.assertAlmostEqual(g.gds_units(self.path)[0], 1e-6, delta=1e-20)
        self.assertAlmostEqual(result.precision, 1e-12, delta=1e-25)
        expected = [rect(b=(2, 10)), rect((2, 4), (5, 6)), rect((9.123, 0))]
        self.same(result["LEAF"], expected)
        self.same(result["TOP"], expected + [p.copy().translate(20, 0) for p in expected])
        self.same(result["OTHER"], [p.copy().translate(0, 30) for p in expected])
        self.same(result["LEAF"], [rect(b=(11, 11))], (1, 3))
        self.same(self.lib["LEAF"], [rect()])
        self.assertEqual(len(result["TOP"].references), 2)

    def test_read_nm_restore_original_units(self):
        src = self.path.with_name("original.gds")
        lib = g.Library(unit=1e-6, precision=1e-10)
        lib.new_cell("TOP").add(rect(b=(.1, .05)))
        lib.write_gds(src)
        self.lib = g.read_gds(src, unit=1e-9)
        out = self.save([edit((20, -1, 40, 60))], original_unit=g.gds_units(src)[0])
        self.assertEqual(g.gds_units(src), g.gds_units(self.path))
        self.same(out["TOP"], [rect(b=(20, 50)), rect((40, 0), (100, 50))])

    def test_giant(self):
        self.lib.precision = 1e-9
        r = g.Reference(self.leaf, columns=26000, rows=30000, spacing=(4000, 4400))
        self.top.add(r)
        x, y = 52000000, 66000000
        out = self.save([edit((x+2, y-1, x+8, y+11))])
        refs = out["TOP"].references
        self.assertLessEqual(len(refs), 5)
        self.assertEqual(sum(q.repetition.size or 1 for q in refs), 780000000)
        self.assertEqual(r.repetition.size, 780000000)
        self.assertLess(self.path.stat().st_size, 4096)
        self.assertEqual(sum(p.area() for p in out["TOP"].polygons), 40)
        self.same(out["LEAF"], [rect()])

    def test_skew_mirror_nested_path(self):
        path = g.FlexPath([(0, 14), (10, 14)], 4, layer=1, datatype=2,
                          simple_path=True, scale_width=False)
        self.leaf.add(path, g.Label("mark", (2, 3)))
        r = g.Reference(self.leaf, rotation=math.pi/2, x_reflection=True, magnification=2)
        r.repetition = g.Repetition(columns=5, rows=4, v1=(50, 8), v2=(-4, 60))
        mid = self.lib.new_cell("MID").add(r)
        self.top.add(g.Reference(mid, (20, 10)), g.Reference(mid, (500, 500)))
        # get_polygons strokes before magnification, even for negative WIDTH.
        expected = self.top.get_polygons(include_paths=False)
        for p in self.top.get_paths():
            expected.extend(p.to_polygons())
        boxes = [(92, 140, 149, 154), (127, 144, 167, 162)]
        for x, y, u, v in boxes:
            expected = g.boolean(expected, rect((x, y), (u, v)), "not", precision=.001)
        out = self.save([edit(box) for box in boxes])
        self.same(out["TOP"], expected)
        self.assertEqual(len(out["TOP"].get_labels()), 40)
        self.assertEqual(len(out["LEAF"].paths), 1)
        self.assertEqual(len(out["MID"].references), 1)
        self.assertEqual(len(mid.references), 1)

    def test_huge_skew_and_colrow(self):
        r = g.Reference(self.leaf)
        r.repetition = g.Repetition(columns=40000, rows=25000, v1=(24, 3), v2=(1, 27))
        self.top.add(r)
        out = self.save([edit((-1, -1, 11, 11))])
        refs = out["TOP"].references
        self.assertLess(len(refs), 10)
        self.assertEqual(sum(q.repetition.size or 1 for q in refs), 10**9)
        for q in refs:
            if q.repetition.size:
                self.assertEqual(q.repetition.v1, (24, 3))
                self.assertEqual(q.repetition.v2, (1, 27))

    def test_failure(self):
        for patches in ([edit((1, 2, 1, 2))], [edit((0, 0, 3e6, 3))],
                        [edit((1, 2, 3, float("nan")))], [edit((1, 2, 3, 4), spec=(-1, 0))]):
            with self.assertRaises(ValueError):
                self.save(patches)
        self.top.add(g.Reference(self.leaf, magnification=-1))
        with self.assertRaises(ValueError):
            self.save([])
        self.top.references[0].magnification = 1
        self.top.add(g.Reference(self.leaf, columns=2, rows=2, spacing=(1200000, 1)))
        with self.assertRaises(ValueError):
            self.save([])
        self.assertFalse(self.path.exists())

    def test_atomic(self):
        with patch("litho.cad.gds_save._finish", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                self.save([])
        self.assertEqual(list(self.path.parent.iterdir()), [])
        self.path.write_bytes(b"source")
        with self.assertRaises(FileExistsError):
            self.save([])
        self.assertEqual(self.path.read_bytes(), b"source")

    def test_multitrack_path_and_untouched_path(self):
        path = g.FlexPath([(0, 0), (40, 0)], [2, 4], offset=10, simple_path=True,
                          layer=[1, 5], datatype=[2, 3], scale_width=False)
        self.top.add(path, g.FlexPath([(0, 50), (40, 50)], 2, layer=1, datatype=2,
                                     simple_path=True))
        out = self.save([edit((10, -8, 30, 0))])
        self.same(out["TOP"], [rect((0, -6), (10, -4)), rect((30, -6), (40, -4)),
                               rect((0, 49), (40, 51))])
        self.same(out["TOP"], [rect((0, 3), (40, 7))], (5, 3))
        self.assertEqual(len(out["TOP"].paths), 2)
        self.assertEqual(path.layers, (1, 5))

    def test_polygon_repetition_and_name_collision(self):
        p = rect()
        p.repetition = g.Repetition(columns=3, rows=2, spacing=(50, 40))
        self.lib.new_cell("LD_EDIT_1")
        self.top.add(p)
        out = self.save([edit((45, -5, 65, 15))])
        self.same(out["TOP"], [rect().translate(x, y) for x in (0, 50, 100)
                               for y in (0, 40) if (x, y) != (50, 0)])
        self.assertEqual(p.repetition.size, 6)
        self.assertEqual(len(self.top.references), 0)

    def test_path_write_does_not_clean_source_in_place(self):
        p = g.FlexPath([(0, 0), (0, 0), (10, 0)], 2, simple_path=True)
        self.top.add(p)
        self.save([])
        self.assertEqual(p.size, 3)

    def test_rotated_giant(self):
        angle = .4
        r = g.Reference(self.leaf, rotation=angle, columns=30000, rows=30000, spacing=(50, 50))
        self.top.add(r)
        center = complex(math.cos(angle), math.sin(angle))*complex(750000, 750000)
        x, y = center.real, center.imag
        out = self.save([edit((x-1, y-1, x+5, y+5))])
        refs = out["TOP"].references
        self.assertEqual(len(refs), 5)
        self.assertEqual(sum(q.repetition.size or 1 for q in refs), 900000000)
        self.assertLess(self.path.stat().st_size, 2048)

    def test_gap_preserves_array(self):
        self.leaf.add(rect((30, 0), (40, 10)))
        self.top.add(g.Reference("LEAF", columns=10, rows=5, spacing=(100, 100)))
        out = self.save([edit((312, 102, 316, 108))])
        self.assertEqual(len(out.cells), 2)
        self.assertEqual(out["TOP"].references[0].repetition.size, 50)

    def test_full_clear_reuses_one_cell(self):
        self.leaf.add(g.rectangle((0, 0), (1, 1), layer=9))
        self.top.add(g.Reference(self.leaf, columns=30000, rows=30000, spacing=(20, 20)))
        out = self.save([edit((-1, -1, 600000, 600000))])
        ref, = out["TOP"].references
        self.assertEqual(ref.repetition.size, 900000000)
        self.assertEqual([p.layer for p in ref.cell.polygons], [9])
        self.assertEqual(len(self.leaf.polygons), 2)

    def test_invalid_hierarchy(self):
        self.top.add(g.Reference("missing"))
        with self.assertRaises(ValueError):
            self.save([])
        self.top.references[0].cell = self.leaf
        self.leaf.add(g.Reference(self.top))
        with self.assertRaises(ValueError):
            self.save([])


if __name__ == "__main__":
    unittest.main()
