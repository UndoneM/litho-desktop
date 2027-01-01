"""源掩模局部编辑的几何、精度及 CAD 往返测试。"""
from copy import deepcopy
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import gdstk
import numpy as np
from PySide6.QtWidgets import QApplication

import litho.cad.cad_ui as cad_ui
import litho.imaging.layout as layout
from litho.cad.gds_patch import edit_config, iter_polys, make_patch
from litho.cad.gds_window import WindowIndex


A, B = (7, 2), (7, 3)
ORIGIN = (52_000_000, -66_000_000)


def patch(center, size, rows):
    return make_patch(dict(size=size, n=32, layout=rows), A, center, 1)


class PatchTests(unittest.TestCase):
    def setUp(self):
        self.empty = WindowIndex(gdstk.Cell("EMPTY"))

    def assertGeometry(self, actual, expected):
        diff = gdstk.boolean(actual, expected, "xor", precision=1e-6)
        self.assertFalse(diff, sum(p.area() for p in diff))

    def test_order_and_datatype(self):
        cell = gdstk.Cell("TOP")
        for spec in (A, B):
            cell.add(gdstk.rectangle((-20, -20), (20, 20), *spec))
        index = WindowIndex(cell)
        patches = [patch((-4, 0), 16, [[0, 0, 16, 6]]),
                   patch((4, 0), 16, []),
                   patch((0, 2), 4, [[0, 0, 2, 4]])]
        saved = deepcopy(patches)
        box = (-25, -22, 25, 22)
        for edits in (patches, patches[::-1]):
            expected = [cell.polygons[0]]
            for edit in edits:
                bounds = edit["box"]
                window = gdstk.rectangle(bounds[:2], bounds[2:])
                expected = gdstk.boolean(expected, window, "not") + [
                    gdstk.Polygon(p) for p in edit["polys"]]
            got = list(iter_polys(index, {A, B}, box, edits))
            self.assertEqual({(p.layer, p.datatype) for p in got}, {A, B})
            self.assertGeometry([p for p in got if p.datatype == 2], expected)
            self.assertGeometry([p for p in got if p.datatype == 3], cell.polygons[1])
        self.assertEqual(saved, patches)
        self.assertEqual(cell.polygons[0].area(), 1600)

    def test_empty_and_new_layer(self):
        cfg = edit_config(self.empty, A, ORIGIN, 12000, 64, [])
        self.assertEqual(cfg["layout"]["shapes"], [])
        cfg["layout"]["shapes"].append([10, 10, 6, 12, "triangle"])
        edit = make_patch(cfg, A, ORIGIN, 1)
        self.assertEqual(edit["box"], (51994000, -66006000, 52006000, -65994000))
        reopened = edit_config(self.empty, A, ORIGIN, 12000, 64, [edit])
        self.assertEqual(cfg, reopened)
        self.assertEqual(edit_config(self.empty, B, ORIGIN, 12000, 64,
                                     [edit])["layout"]["shapes"], [])

    def test_cad_clipping_and_ink(self):
        app = QApplication.instance() or QApplication([])
        cell = gdstk.Cell("TOP").add(
            gdstk.rectangle((-9000, -1), (-200, 1), *A).translate(*ORIGIN))
        cfg = edit_config(WindowIndex(cell), A, ORIGIN, 10000, 100, [])
        editor = cad_ui.Editor(None, cfg)
        self.addCleanup(editor.close)
        editor.ink[20:23, 60:65] = True
        edit = make_patch(editor.config(), A, ORIGIN, 1)
        self.assertEqual(len(edit["polys"]), 2)
        parts = [gdstk.Polygon(np.array(p)-ORIGIN) for p in edit["polys"]]
        self.assertGeometry(parts, [gdstk.rectangle((-5000, -1), (-200, 1)),
                                    gdstk.rectangle((1000, -3000), (1500, -2700))])
        self.assertIsNotNone(app)

    def test_array_single_instance_and_sub_nm(self):
        pixel = gdstk.Cell("PIXEL").add(gdstk.rectangle((-2, -2), (2, 2), *A))
        cell = gdstk.Cell("TOP").add(gdstk.Reference(
            pixel, ORIGIN, columns=26000, rows=33000, spacing=(-4000, 4000)))
        index = WindowIndex(cell)
        erase = patch(ORIGIN, 1.125, [])
        cfg = edit_config(index, A, ORIGIN, 8, 64, [erase])
        parts = [gdstk.Polygon(row["points"]) for row in cfg["layout"]["shapes"]]
        self.assertAlmostEqual(sum(p.area() for p in parts), 16-1.125**2)
        neighbor = (ORIGIN[0]-4000, ORIGIN[1])
        cfg = edit_config(index, A, neighbor, 8, 64, [erase])
        self.assertEqual(layout.raster(cfg).sum(), 32**2)

    def test_patch_cannot_leak_and_query_is_rectangular(self):
        edit = dict(spec=A, box=(0, 0, 4, 4),
                    polys=[[[-1, -1], [6, -1], [6, 6], [-1, 6]]])
        result = list(iter_polys(self.empty, [A], (-2, -2, 12, 8), [edit]))
        self.assertGeometry(result, gdstk.rectangle((0, 0), (4, 4)))
        self.assertFalse(list(iter_polys(self.empty, [A], (-2, 5, 12, 7), [edit])))

    def test_complex_polygon_and_point_budget(self):
        circle = gdstk.ellipse((0, 0), 4000, tolerance=.0005, layer=7, datatype=2)
        self.assertGreater(circle.size, 4096)
        index = WindowIndex(gdstk.Cell("ROUND").add(circle))
        cfg = edit_config(index, A, (0, 0), 9000, 64, [])
        parts = cfg["layout"]["shapes"]
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len(p["points"]) <= 4096 for p in parts))
        output = make_patch(cfg, A, (0, 0), .001)
        area = sum(gdstk.Polygon(p).area() for p in output["polys"])
        self.assertAlmostEqual(area, circle.area(), delta=.03)
        with self.assertRaisesRegex(ValueError, "顶点"):
            patch((0, 0), 10, [{"points": [[0, 0]] * 4096}] * 123)

    def test_budget_and_invalid_geometry(self):
        with self.assertRaisesRegex(ValueError, "坍缩"):
            patch((0, 0), .2, [])
        with self.assertRaisesRegex(ValueError, "32 位"):
            patch((2**31-1, 0), 20, [])
        for rows, center, dbu in [
            ([[0, 0, .2, 1]], ORIGIN, 1),
            ([[0, 0, 1, 1]], ORIGIN, .001),
            ([[5, 0, 2, 2]], (0, 0), 1),
            ([[0, 0, 2, 2]], (0, 0), 0),
            ([[0, 0, 2, 2]]*20001, (0, 0), 1),
        ]:
            with self.subTest(count=len(rows), center=center, dbu=dbu):
                with self.assertRaises(ValueError):
                    make_patch(dict(layout=rows, size=10), A, center, dbu)
        polygon = gdstk.rectangle((0, 0), (1, 1), *A)
        polygon.repetition = gdstk.Repetition(columns=20001, rows=1, spacing=(2, 2))
        index = WindowIndex(gdstk.Cell("TOP").add(polygon))
        with self.assertRaisesRegex(ValueError, "图元"):
            edit_config(index, A, (20000, 0), 50000, 64, [])


if __name__ == "__main__":
    unittest.main()
