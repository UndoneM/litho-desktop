"""Visibility at mask scale, including the RGB32 worker protocol."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gdstk
import numpy as np

import bench_reticle
from gds_window import WindowIndex
import reticle_worker as worker


COLORS = {(0, 0): worker.COLORS[0]}
BG = worker.G.QColor(worker.BACKGROUND).rgb()
INK = worker.G.QColor(worker.COLORS[0]).rgb()


def view(cell, box, size=64, colors=COLORS, patches=()):
    raw, caption = worker.render(WindowIndex(cell), colors, box, size, size, patches)
    return np.frombuffer(raw, np.uint32).reshape(size, size), caption


class VisibilityTests(unittest.TestCase):
    def test_sparse_mask_and_zoom(self):
        dot = gdstk.rectangle((12_345_678, 4_567_890), (12_345_688, 4_567_910))
        before = dot.points.copy()
        cell = gdstk.Cell("dots").add(dot, gdstk.rectangle((-2e7, -1e7), (-2e7+1, -1e7+1)))
        a, caption = view(cell, (-5e7, -5e7, 5e7, 5e7), 512)
        self.assertIn("示意", caption)
        self.assertEqual(np.count_nonzero(a == INK), 2)
        self.assertEqual(a[232, 319], INK)
        x, y = before[0]
        b, caption = view(cell, (x-10, y-10, x+54, y+54))
        self.assertIn("轮廓", caption)
        self.assertNotIn("示意", caption)
        self.assertEqual(np.count_nonzero(b == INK), 200)
        np.testing.assert_array_equal(dot.points, before)

    def test_clipped_line_and_diagonal(self):
        line = gdstk.rectangle((-1e9, 350000), (1e9, 350001))
        diagonal = gdstk.Polygon([(0, 0), (1e6, 1e6), (1e6, 1e6+1), (0, 1)])
        a, caption = view(gdstk.Cell("lines").add(line, diagonal), (0, 0, 1e6, 1e6))
        self.assertIn("示意", caption)
        self.assertGreaterEqual((a[41] == INK).sum(), 63)
        self.assertGreaterEqual((a[:40] == INK).sum(), 38)
        self.assertLess(np.count_nonzero(a != BG), 220)
        self.assertEqual(a[5, 5], BG)

    def test_thin_edges_stay_in_last_row_and_column(self):
        cell = gdstk.Cell("edges").add(
            gdstk.rectangle((-1e9, 0), (1e9, 1)),
            gdstk.rectangle((63999999, -1e9), (64000000, 1e9)))
        a, _ = view(cell, (0, 0, 64e6, 64e6))
        self.assertTrue((a[-1] == INK).all())
        self.assertTrue((a[:, -1] == INK).all())
        self.assertTrue((a[:-1, :-1] == BG).all())

    def test_empty_selection_layer_and_view(self):
        cell = gdstk.Cell("tri").add(gdstk.Polygon([(0, 0), (10, 0), (0, 10)]))
        for colors, message in [({}, "未选择"), ({(1, 0): "#fff"}, "为空"),
                                (COLORS, "视野内无图形")]:
            a, caption = view(cell, (7, 7, 9, 9), colors=colors)
            self.assertTrue((a == BG).all())
            self.assertIn(message, caption)

    def test_dense_counts_above_old_saturation(self):
        cell = gdstk.Cell("flat")
        for x in range(16):
            for y in range(16):
                for i in range(20 if x < 8 else 40):
                    cell.add(gdstk.rectangle((x, y), (x+.1, y+.1)))
        a, caption = view(cell, (0, 0, 16, 16), 16)
        self.assertIn("示意", caption)
        self.assertTrue((a[:, :8] < a[:, 8:]).all())
        self.assertFalse((a == BG).any())

    def test_uniform_ten_billion(self):
        leaf = gdstk.Cell("leaf").add(gdstk.rectangle((0, 0), (10, 10)))
        cell = gdstk.Cell("grid").add(gdstk.Reference(
            leaf, columns=100000, rows=100000, spacing=(1000, 1000)))
        a, caption = view(cell, (0, 0, 1e8, 1e8))
        self.assertIn("同色", caption)
        self.assertTrue((a == a[0, 0]).all())
        self.assertNotEqual(a[0, 0], BG)
        self.assertNotEqual(a[0, 0], INK)

    def test_hierarchical_gds_contrast(self):
        tmp = Path(__file__).parent / "tmp"
        tmp.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=tmp) as folder:
            path = Path(folder) / "visibility.gds"
            bench_reticle.generate(path)
            cell, = gdstk.read_gds(path).top_level()
            a, caption = view(cell, (-52e6, -66e6, 52e6, 66e6),
                              colors={(1, 0): "#fff", (2, 0): "#fff"})
            self.assertIn("示意", caption)
            self.assertGreater(np.unique(a).size, 2)

    def test_comb_with_subpixel_teeth(self):
        # Each tooth is 0.001 px wide, but together they exceed 64 px².
        side = 64 * 64000
        pts = [(0, 0), (side, 0), (side, 1)]
        for i in reversed(range(1024)):
            x = (2*i+1)*2000
            pts.extend([(x+64, 1), (x+64, side), (x, side), (x, 1)])
        pts.append((0, 1))
        cell = gdstk.Cell("comb").add(gdstk.Polygon(pts))
        a, caption = view(cell, (0, 0, side, side))
        self.assertIn("示意", caption)
        self.assertTrue((a[32] == INK).any())

    def test_first_patch_polygon_over_vertex_budget(self):
        angle = np.arange(55001) * (2*np.pi/55001)
        points = 50 + 40*np.column_stack((np.cos(angle), np.sin(angle)))
        patch = dict(spec=(0, 0), box=(0, 0, 100, 100), polys=[points.tolist()])
        a, caption = view(gdstk.Cell("empty"), patch["box"], patches=[patch])
        self.assertIn("示意", caption)
        self.assertEqual(a[32, 32], INK)
        self.assertEqual(a[0, 0], BG)

    def test_inspect_patch_only_layer_and_frame(self):
        doc = object.__new__(worker.Document)
        doc.notice = ""
        doc.name = doc.index = None
        doc.cells = {"empty": gdstk.Cell("empty")}
        box = (100, 200, 164, 264)
        doc.patches = [dict(spec=(0, 0), box=box,
                            polys=[gdstk.rectangle((110, 210), (120, 220)).points.tolist()]),
                       dict(spec=(1, 0), box=(0, 0, 1, 1), polys=[])]
        bounds, specs = doc.dispatch("inspect", ("empty",))
        self.assertEqual(specs, [(0, 0)])
        self.assertEqual(bounds, box)
        raw, _, count = doc.dispatch("frame", (COLORS, bounds, 64, 64))
        self.assertEqual(count, 100)
        self.assertEqual(count, np.count_nonzero(np.frombuffer(raw, np.uint32) != BG))
        doc.dispatch("history", ([],))
        self.assertEqual(doc.dispatch("inspect", ("empty",)), (None, []))

    def test_zero_source_overview_with_dense_patch(self):
        patch = dict(spec=(0, 0), box=(0, 0, 100, 100),
                     polys=[gdstk.rectangle((x, y), (x+.1, y+.1)).points
                            for x in range(70) for y in range(70)])
        a, caption = view(gdstk.Cell("empty"), patch["box"], patches=[patch])
        self.assertIn("零", caption)
        self.assertIn("部分", caption)
        self.assertTrue((a == INK).any())


if __name__ == "__main__":
    unittest.main()
