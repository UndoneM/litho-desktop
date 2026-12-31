"""用实际 GDS 字节和 gdstk 验证预览兼容路径。"""
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import warnings

import gdstk
import numpy as np

import gds_compat
from gds_compat import load_preview
from gds_window import WindowIndex


def record(kind, dtype=0, payload=b""):
    return struct.pack(">HBB", 4 + len(payload), kind, dtype) + payload


class PreviewTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parent / "tmp"
        root.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "预览.gds"
        self.lib = gdstk.Library(unit=1e-6, precision=1e-10)
        self.child = self.lib.new_cell("CHILD")
        self.child.add(gdstk.rectangle((0, 0), (1, 2), layer=3))
        self.top = self.lib.new_cell("TOP")
        self.top.add(gdstk.Reference(self.child, (2, 0), magnification=2))

    def write(self, after_boundary=b""):
        self.lib.write_gds(self.path)
        data = self.path.read_bytes()
        if after_boundary:
            data = data.replace(record(8), record(8) + after_boundary, 1)
            self.path.write_bytes(data)
        return data

    def check_geometry(self, lib):
        self.assertEqual(lib.unit, 1e-9)
        self.assertAlmostEqual(lib.precision, 1e-10, places=18)
        index = WindowIndex(lib["TOP"])
        np.testing.assert_allclose(index.bounds, ((2000, 0), (4000, 4000)), rtol=0, atol=1e-9)
        poly, = index.polygons({(3, 0)}, (3000, 2000), 6000)
        self.assertAlmostEqual(poly.area(), 8000000)

    def test_clean_single_read(self):
        self.write()
        with patch.object(gdstk, "read_gds", wraps=gdstk.read_gds) as read, \
                patch.object(gds_compat, "_check_records", side_effect=AssertionError), \
                patch.object(gds_compat, "_remove_missing", side_effect=AssertionError):
            lib, notice = load_preview(str(self.path))
        read.assert_called_once_with(self.path, unit=1e-9)
        self.assertEqual(notice, "")
        self.check_geometry(lib)

    def test_metadata(self):
        for name, extra in [("PLEX", record(47, 3, bytes(4))),
                            ("ELFLAGS", record(38, 1, bytes(2)))]:
            with self.subTest(name=name), warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                self.write(extra)
                lib, notice = load_preview(self.path)
                self.assertIn(name, notice)
                self.assertIn("只读", notice)
                self.check_geometry(lib)

    def test_unsupported_node(self):
        data = self.write()
        node = (record(21) + record(13, 2, bytes(2)) + record(42, 2, bytes(2))
                + record(16, 3, bytes(8)) + record(17))
        self.path.write_bytes(data.replace(record(7), node + record(7), 1))
        lib, notice = load_preview(self.path)
        self.assertIn("NODE", notice)
        self.assertIn("不完整", notice)
        self.check_geometry(lib)

    def test_missing_only(self):
        self.top.add(gdstk.Reference("UNDEFINED"))
        self.write()
        lib, notice = load_preview(self.path)
        self.assertIn("未解析引用", notice)
        self.assertIn("UNDEFINED", notice)
        self.assertIn("只读", notice)
        self.check_geometry(lib)

    def test_unknown_record(self):
        data = self.write()
        self.path.write_bytes(data.replace(record(7), record(0x7E) + record(7), 1))
        lib, notice = load_preview(self.path)
        self.assertIn("不支持", notice)
        self.assertIn("只读", notice)
        self.assertIn("不完整", notice)
        self.check_geometry(lib)

    def test_missing_nested_and_array(self):
        self.child.add(gdstk.Reference("LOST"))
        self.top.add(gdstk.Reference("ARRAY", columns=3, rows=2, spacing=(1, 1)))
        self.lib.new_cell("OTHER").add(gdstk.rectangle((0, 0), (1, 1)))
        data = self.write(record(47, 3, bytes(4)))
        lib, notice = load_preview(self.path)
        for token in ("只读", "不完整", "LOST", "ARRAY", "7 个实例", "PLEX"):
            self.assertIn(token, notice)
        self.assertEqual(self.path.read_bytes(), data)
        self.assertEqual({c.name for c in lib.top_level()}, {"TOP", "OTHER"})
        self.assertEqual(lib["CHILD"].references, [])
        self.assertEqual(len(lib["TOP"].references), 1)
        self.check_geometry(lib)

    def test_absolute_transform_even_with_missing_reference(self):
        self.lib.new_cell("PARENT").add(gdstk.Reference(self.top, magnification=3),
                                        gdstk.Reference("LOST"))
        data = self.write()
        relative = record(26, 1, bytes(2))
        self.assertIn(relative, data)
        for flag in (2, 4, 6):
            with self.subTest(flag=flag):
                absolute = record(26, 1, bytes([0, flag]))
                self.path.write_bytes(data.replace(relative, absolute, 1))
                with self.assertRaisesRegex(ValueError, "STRANS"):
                    load_preview(self.path)

    def test_mirror_allowed_with_warning(self):
        self.top.references[0].x_reflection = True
        self.write(record(47, 3, bytes(4)))
        lib, notice = load_preview(self.path)
        self.assertIn("只读", notice)
        np.testing.assert_allclose(WindowIndex(lib["TOP"]).bounds, ((2000, -4000), (4000, 0)),
                                   rtol=0, atol=1e-9)

    def test_bad_files(self):
        data = self.write()
        for bad in (b"invalid", data[:-4], data[:-20]):
            self.path.write_bytes(bad)
            with self.assertRaises((ValueError, OSError)):
                load_preview(self.path)
        self.lib.add(gdstk.Cell("TOP"))
        self.write()
        with self.assertRaisesRegex(ValueError, "重名"):
            load_preview(self.path)

    def test_no_usable_geometry(self):
        self.child.add(gdstk.Reference(self.top))
        self.write()
        with self.assertRaisesRegex(ValueError, "顶层"):
            load_preview(self.path)
        self.lib = gdstk.Library()
        self.lib.new_cell("EMPTY").add(gdstk.Reference("LOST"))
        self.write()
        with self.assertRaisesRegex(ValueError, "图形层"):
            load_preview(self.path)


if __name__ == "__main__":
    unittest.main()
