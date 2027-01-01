"""Run with unittest for regressions or call benchmark() for local timings."""
import gc
from statistics import median
from time import perf_counter_ns
import unittest
from unittest.mock import patch
import weakref

import gdstk
import numpy as np

from tests._paths import TMP
import litho.cad.gds_lod as lod
from litho.cad.gds_window import WindowIndex


def layout(hierarchical, side=512):
    n = 16 if hierarchical else side
    cell = gdstk.Cell("dots")
    for y in range(n):
        for x in range(n):
            cell.add(gdstk.rectangle((4*x, 4*y), (4*x+1, 4*y+1)))
    if hierarchical:
        cell = gdstk.Cell("top").add(gdstk.Reference(
            cell, columns=side//n, rows=side//n, spacing=(4*n, 4*n)))
    return WindowIndex(cell)


class OverviewSpeedTests(unittest.TestCase):
    def test_cartesian_edges_match_individual_corners(self):
        # Compare the actual difference image before contrast normalization.
        rep = gdstk.Repetition(columns=40, rows=40, spacing=(-3.25, 2.5))
        t = lod._Transform(scale=1.25, flip=True)
        for width in (.25, 2.75):
            view = lod._Overview({(0, 0)}, (0, 0, 100, 100), 120, 90)
            rect = (125., 92., 125.+width, 92.+width)
            with patch.object(view, "paint", side_effect=AssertionError):
                view.repeat(rep, t, rect, None, 0)
            expected = lod._Overview(view.specs, view.box, view.w, view.h)
            offsets = rep.get_offsets()
            dx = offsets[:, 0]*t.scale*view.sx
            dy = -offsets[:, 1]*t.scale*view.sy
            x, y, u, v = rect
            expected.paint(x+dx, y+dy, u+dx, v+dy, weighted=width >= 1)
            np.testing.assert_array_equal(view.diff, expected.diff)

    def test_alternating_views_reuse_and_independent_pixels(self):
        for hierarchical in (False, True):
            idx = layout(hierarchical, 128)
            boxes = [(0, 0, 512, 512), (64, 64, 192, 192)]
            with patch.object(lod, "_render", wraps=lod._render) as render:
                for box in boxes:
                    a = lod.overview(idx, [(0, 0)], box, 256, 256)
                    self.assertTrue(a.any())
                    a.fill(0)
                for box in boxes:
                    a = lod.overview(idx, [(0, 0)]*2, box, 256, 256)
                    self.assertTrue(a[-1, 0])
                    self.assertFalse(a[:, -1].any())
                    a.fill(0)
                    self.assertTrue(lod.overview(idx, {(0, 0)}, box, 256, 256).any())
                self.assertEqual(render.call_count, 2)

    def test_exact_keys_sparse_gap_and_geometry(self):
        leaf = gdstk.Cell("leaf").add(
            gdstk.rectangle((0, 0), (1, 1)),
            gdstk.rectangle((99, 0), (100, 1)),
            gdstk.rectangle((0, 0), (100, 1), datatype=1))
        idx = WindowIndex(gdstk.Cell("top").add(gdstk.Reference(
            leaf, rows=5000, columns=1, spacing=(0, 2))))
        box = (0, 0, 100, 10000)
        for _ in range(2):
            ends = lod.overview(idx, [(0, 0)], box, 100, 32)
            self.assertTrue(ends[:, [0, -1]].all())
            self.assertFalse(ends[:, 1:-1].any())
            self.assertTrue(lod.overview(idx, [(0, 1)], box, 100, 32).all())
            shifted = lod.overview(idx, [(0, 0)], (.01, 0, 100.01, 10000), 100, 32)
            self.assertTrue(shifted[:, -2].all())
            self.assertEqual(lod.overview(idx, [(0, 0)], box, 80, 40).shape, (40, 80))
        self.assertFalse(list(idx.polygons([(0, 0)], (50, .5), 2)))
        self.assertEqual(len(list(idx.polygons([(0, 0)], (.5, .5), 1))), 1)
        empty = WindowIndex(gdstk.Cell("empty"))
        self.assertFalse(lod.overview(empty, [(0, 0)], box, 100, 32).any())

    def test_lru_limits_and_lifetime(self):
        idx = layout(False, 8)

        def draw(x, size=8):
            return lod.overview(idx, [(0, 0)], (x, 0, x+32, 32), size, size)

        with patch.object(lod, "_CACHE_BYTES", 128), \
                patch.object(lod, "_render", wraps=lod._render) as render:
            for x in (0, 1, 0, 2, 0, 1):
                draw(x)
            self.assertEqual(render.call_count, 4)
            draw(0, 12)
            draw(0, 12)
            self.assertEqual(render.call_count, 6)
        del render
        for x in range(30):
            draw(x, 1)
        self.assertEqual(len(lod._views[idx]), lod._CACHE_ENTRIES)
        pixels = weakref.ref(next(iter(lod._views[idx].values())))
        del idx
        gc.collect()
        self.assertIsNone(pixels())


def benchmark(overview=lod.overview):
    """Time alternating full and 4x zoom views, excluding index construction."""
    for hierarchical in (False, True):
        idx = layout(hierarchical)
        times = {"full": [], "zoom": []}
        for _ in range(10):
            for name, box in (("full", (0, 0, 2048, 2048)),
                              ("zoom", (768, 768, 1280, 1280))):
                start = perf_counter_ns()
                result = overview(idx, [(0, 0)], box, 1024, 1024)
                times[name].append((perf_counter_ns()-start)/1e6)
                assert np.count_nonzero(result) == (512**2 if name == "full" else 256**2)
        for name, samples in times.items():
            print("hierarchical" if hierarchical else "flat", name,
                  f"first {samples[0]:.3f} ms, repeat median {median(samples[1:]):.3f} ms")


def benchmark_reticle(path=TMP / "reticle18.gds"):
    """Measure first visits and revisits at the four reported zoom levels."""
    lib = gdstk.read_gds(path, unit=1e-9)
    idx = WindowIndex(lib.top_level()[0])
    for power in range(4, 8):
        y = 132e6*1.13/2/1.65**power
        x = y*800/600
        args = idx, {(1, 0), (2, 0)}, (-x, -y, x, y), 800, 600
        start = perf_counter_ns()
        first = lod.overview(*args)
        middle = perf_counter_ns()
        again = lod.overview(*args)
        end = perf_counter_ns()
        np.testing.assert_array_equal(first, again)
        print(f"zoom {power}: {(middle-start)/1e6:.3f} ms, repeat {(end-middle)/1e6:.3f} ms")


if __name__ == "__main__":
    unittest.main()
