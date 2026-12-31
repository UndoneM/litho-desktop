"""Windows 原生 GDS 概览的黑盒测试。仅使用已经编译的程序。"""
from math import pi
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest


TMP = Path(__file__).resolve().parent / "tmp"
EXE = TMP / "native" / "gds_preview.exe"
HEADER = struct.Struct("<4s4dI")
SIDE = 1024


@unittest.skipUnless(sys.platform == "win32" and EXE.is_file(),
                     "需要 Windows 和 tmp/native/gds_preview.exe")
class NativePreviewTests(unittest.TestCase):
    def setUp(self):
        import gdstk

        self.gds = gdstk
        folder = tempfile.TemporaryDirectory(dir=TMP)
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "sample layout.gds"
        self.lib = gdstk.Library(unit=1e-9, precision=1e-9)

    def invoke(self):
        return subprocess.run([EXE, self.path], capture_output=True, timeout=10,
                              cwd=self.path.parent, creationflags=subprocess.CREATE_NO_WINDOW)

    def preview(self, name, bounds):
        self.lib.write_gds(self.path)
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr[:500])
        data = result.stdout
        self.assertGreaterEqual(len(data), HEADER.size)
        magic, *box, length = HEADER.unpack_from(data)
        self.assertEqual(magic, b"GQV1")
        self.assertEqual(length, len(name.encode("ascii")))
        start = HEADER.size + length
        self.assertEqual(len(data), start + SIDE * SIDE)
        self.assertEqual(data[HEADER.size:start], name.encode("ascii"))
        for actual, expected in zip(box, bounds):
            self.assertAlmostEqual(actual, expected, delta=1e-6)
        pixels = data[start:]
        self.assertTrue(any(pixels), "概览全为空白")
        return pixels

    def check_pixel(self, pixels, x, y, occupied):
        # 在方形范围内按从左下角起算的百分比取样，避开包围盒边沿。
        col = x * SIDE // 100
        row = SIDE - 1 - y * SIDE // 100
        self.assertEqual(bool(pixels[row * SIDE + col]), occupied, (x, y))

    def test_path_width_and_caps(self):
        g = self.gds
        cell = self.lib.new_cell("PATHS")
        cell.add(g.FlexPath([(80,50),(20,50)], 20, ends="flush", simple_path=True))
        cell.add(g.FlexPath([(40,10),(40,80)], 10, ends=(5,15), simple_path=True))
        data = self.preview("PATHS",(20,5,80,95))
        self.check_pixel(data, 80, 57, True)
        self.check_pixel(data, 80, 29, False)

    def test_units_negative_coordinates_and_row_order(self):
        self.lib = self.gds.Library(unit=2.5e-7, precision=2.5e-10)
        self.lib.new_cell("MASK1").add(
            self.gds.rectangle((-3.125, 1), (-2.125, 2)),
            self.gds.rectangle((0, -2), (0.875, -1)))
        pixels = self.preview("MASK1", (-781.25, -500, 218.75, 500))
        self.check_pixel(pixels, 12, 87, True)
        self.check_pixel(pixels, 90, 12, True)
        self.check_pixel(pixels, 12, 12, False)
        self.check_pixel(pixels, 90, 87, False)

    def test_nested_rotation_and_reflection(self):
        leaf = self.lib.new_cell("LEAF").add(
            self.gds.rectangle((0, 0), (20, 20)),
            self.gds.rectangle((80, 80), (100, 100)))
        mid = self.lib.new_cell("MID").add(
            self.gds.Reference(leaf, (10, -20), rotation=pi/2, x_reflection=True))
        self.lib.new_cell("TOP").add(self.gds.Reference(mid, (30, 40), rotation=pi/2))
        # (x,y) -> (10+y,-20+x) -> (50-x,50+y)
        pixels = self.preview("TOP", (-50, 50, 50, 150))
        self.check_pixel(pixels, 10, 90, True)
        self.check_pixel(pixels, 90, 10, True)
        self.check_pixel(pixels, 10, 10, False)

    def test_aref_spacing_and_gaps(self):
        tile = self.lib.new_cell("TILE").add(self.gds.rectangle((0, 0), (20, 20)))
        self.lib.new_cell("ARRAY").add(
            self.gds.Reference(tile, (-40, -30), columns=3, rows=2, spacing=(40, 80)))
        pixels = self.preview("ARRAY", (-40, -30, 60, 70))
        for y in (10, 90):
            for x in (10, 50, 90):
                self.check_pixel(pixels, x, y, True)
            self.check_pixel(pixels, 30, y, False)
        self.check_pixel(pixels, 50, 50, False)

    def test_multiple_tops_choose_most_shapes(self):
        rect = self.gds.rectangle
        self.lib.new_cell("WIDE").add(rect((-500, -500), (500, 500)))
        self.lib.new_cell("DENSE").add(rect((1, 2), (3, 4)), rect((5, 6), (7, 8)))
        self.lib.new_cell("LAST").add(rect((30, 30), (40, 40)))
        self.preview("DENSE", (1, 2, 7, 8))

    def test_empty_reference_does_not_expand_bounds(self):
        empty = self.lib.new_cell("EMPTY")
        self.lib.new_cell("ROOT").add(self.gds.Reference(empty, (-500, 900)),
                                      self.gds.rectangle((4, 5), (8, 9)))
        self.preview("ROOT", (4, 5, 8, 9))

    def assert_rejected(self):
        result = self.invoke()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout.startswith(b"GQV1"))

    def test_only_empty_cell(self):
        self.lib.new_cell("EMPTY")
        self.lib.write_gds(self.path)
        self.assert_rejected()

    def test_truncated_xy_record(self):
        self.lib.new_cell("TOP").add(self.gds.rectangle((0, 0), (10, 10)))
        self.lib.write_gds(self.path)
        data = self.path.read_bytes()
        xy = data.index(struct.pack(">HBB", 44, 0x10, 3))
        self.path.write_bytes(data[:xy + 13])
        self.assert_rejected()

    def test_huge_aref(self):
        # 9 亿份实例，输入仅一个 AREF。避免在测试进程内展开阵列。
        tile = self.lib.new_cell("DOT").add(self.gds.rectangle((0, 0), (1, 1)))
        self.lib.new_cell("HUGE").add(
            self.gds.Reference(tile, (-10, -20), columns=30000, rows=30000,
                               spacing=(2, 3)))
        self.preview("HUGE", (-10, -20, 59989, 89978))


if __name__ == "__main__":
    unittest.main()
