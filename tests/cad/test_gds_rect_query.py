"""Rectangular hierarchy queries and optional reticle18 worker benchmark."""
import json
import math
from time import perf_counter
import unittest
from unittest.mock import patch

import gdstk
import numpy as np

from tests._paths import TMP
from litho.cad.gds_navigation import _Samples
from litho.cad.gds_patch import iter_polys
from litho.cad.gds_window import WindowIndex, _Transform


class RectQueryTests(unittest.TestCase):
    def test_inverse_bounds_match_four_corners(self):
        for angle in (0, math.pi/2, -.31, 2.47):
            for flip in (False, True):
                t = _Transform(1.7, flip, angle, 23-37j)
                for w, h in ((100, 2), (1, 200)):
                    bounds = t.window(7+9j, w, h)
                    corners = [(7+dx, 9+dy) for dx in (-w, w) for dy in (-h, h)]
                    matrix = [[t.point(1).real-23, t.point(1j).real-23],
                              [t.point(1).imag+37, t.point(1j).imag+37]]
                    local = np.linalg.solve(matrix, (np.array(corners) - [23, -37]).T)
                    np.testing.assert_allclose(bounds, [*local.min(axis=1), *local.max(axis=1)],
                                               atol=1e-10, rtol=0)

    def test_nested_rotated_arrays_match_flattened_geometry(self):
        p = gdstk.rectangle((-2, -1), (4, 2), layer=7, datatype=3)
        p.repetition = gdstk.Repetition(offsets=[(-7, 5), (4, -9)])
        leaf = gdstk.Cell("leaf").add(p, gdstk.rectangle((-50, -50), (50, 50)))
        mid = gdstk.Cell("mid").add(gdstk.Reference(
            leaf, (3, -4), rotation=.46, x_reflection=True, magnification=1.3,
            columns=7, rows=5, spacing=(17, 21)))
        for angle in (math.pi/2, -.73):
            top = gdstk.Cell("top").add(gdstk.Reference(
                mid, (23, 17), rotation=angle, magnification=.8, x_reflection=True))
            idx = WindowIndex(top)
            flat = top.get_polygons(layer=7, datatype=3)
            for p in flat[::13]:
                x, y = p.points.mean(axis=0)
                for w, h in ((60, .4), (.3, 55)):
                    box = (x-w, y-h, x+w, y+h)
                    got = list(iter_polys(idx, [(7, 3)], box, []))
                    self.assertTrue(all((q.layer, q.datatype) == (7, 3) for q in got))
                    clip = gdstk.rectangle(box[:2], box[2:])
                    expected = gdstk.boolean(flat, clip, "and", precision=1e-5)
                    actual = gdstk.boolean(got, clip, "and", precision=1e-5)
                    self.assertTrue(expected)
                    self.assertFalse(gdstk.boolean(actual, expected, "xor", precision=1e-5))

    def test_prunes_offscreen_rows_and_preserves_square(self):
        leaf = gdstk.Cell("leaf").add(gdstk.rectangle((-1, -1), (1, 1)))
        top = gdstk.Cell("top").add(gdstk.Reference(
            leaf, (0, -500), rows=101, columns=1, spacing=(0, 10)))
        idx = WindowIndex(top)
        specs = {(0, 0)}
        square = list(idx.polygons(specs, (0, 0), 1000))
        self.assertEqual(len(square), 101)
        same = list(idx.polygons_rect(specs, (0, 0), 1000, 1000))
        np.testing.assert_array_equal([p.points for p in same], [p.points for p in square])
        self.assertEqual(len(list(idx.polygons_rect(specs, (0, 0), 1000, 1))), 1)
        box = (-500, -.5, 500, .5)
        with patch.object(idx, "polygons", side_effect=AssertionError):
            got, = iter_polys(idx, specs, box, [])
            self.assertEqual(got.area(), 4)  # candidate remains unclipped
        with patch.object(idx, "polygons_rect", side_effect=AssertionError):
            self.assertEqual(len(list(iter_polys(idx, specs, (-5, -5, 5, 5), []))), 1)
        # Navigation probes just the first copy over the full layout bounds.
        samples = _Samples(idx._root, [])
        with patch.object(samples, "polygons", wraps=samples.polygons) as probe:
            fallback, = iter_polys(samples, specs, (-1, -501, 1, 501), [])
            probe.assert_called_once_with(specs, (0, 0), 1002)
        np.testing.assert_array_equal(fallback.points, square[0].points)

    def test_patch_cuts_and_invalid_sizes(self):
        idx = WindowIndex(gdstk.Cell("top").add(gdstk.rectangle((-5, -2), (5, 2))))
        specs = [(0, 0)]
        cuts = [{"spec": (0, 0), "box": (-1, -3, 1, 3), "polys": []}]
        got = list(iter_polys(idx, specs, (-10, -3, 10, 3), cuts))
        self.assertEqual(sum(p.area() for p in got), 32)
        for size in (0, -1, math.inf, math.nan, None):
            with self.assertRaises(ValueError):
                idx.polygons_rect(specs, (0, 0), 10, size)
            with self.assertRaises(ValueError):
                idx.polygons_rect(specs, (0, 0), size, 10)


def benchmark_reticle():
    """Replay logged frames with a fresh index per call, excluding build time."""
    from litho.cad.reticle_worker import render

    class SquareIndex(WindowIndex):
        polygons_rect = None

    lib = gdstk.read_gds(TMP / "reticle18.gds", unit=1e-9)
    top, = lib.top_level()
    colors = {(1, 0): "#fff", (2, 0): "#fff"}
    with open(TMP / "cad_preview_v181.jsonl", encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("file") != "reticle18.gds":
                continue
            frames, times = [], []
            for cls in (SquareIndex, WindowIndex):
                index = cls(top)
                start = perf_counter()
                frames.append(render(index, colors, row["box"], 800, 600, []))
                times.append((perf_counter()-start)*1000)
            assert frames[0] == frames[1], row["step"]
            print(f"{row['step']} square {times[0]:.2f} ms, rect {times[1]:.2f} ms")


if __name__ == "__main__":
    unittest.main()
