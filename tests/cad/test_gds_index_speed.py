"""V1.82 spatial index regressions. Run with --bench for a million rectangles."""
from math import isqrt
import sys
from time import perf_counter
import unittest

import gdstk
import numpy as np

from litho.cad.gds_window import WindowIndex, _Table, _overlap


class IndexTests(unittest.TestCase):
    def test_stable_order_and_closed_windows(self):
        rng = np.random.default_rng(182)
        for n in (1, 4095, 4096, 33001):
            with self.subTest(n=n):
                # Ties, negative coordinates, partial strips and a short final block.
                xy = rng.integers(-100, 100, (n, 2)).astype(float)
                xy[:, 1] *= 2
                boxes = np.column_stack((xy, xy + rng.integers(0, 8, (n, 2))))
                items = list(range(n))
                table = _Table(items, iter(boxes))
                self.assertIs(table.items, items)
                np.testing.assert_array_equal(table.boxes, boxes)
                order = items.copy()
                if n >= 4096:
                    order.sort(key=lambda i: boxes[i, 1])
                    strip = isqrt(n // 256) * 256
                    for start in range(0, n, strip):
                        order[start:start+strip] = sorted(
                            order[start:start+strip], key=lambda i: boxes[i, 0])
                    np.testing.assert_array_equal(table.order, order)
                    self.assertEqual(table.order.dtype, np.int32)
                    for k, block in enumerate(table.blocks):
                        part = boxes[order[k*256:(k+1)*256]]
                        np.testing.assert_array_equal(
                            block, [*part[:, :2].min(0), *part[:, 2:].max(0)])
                else:
                    self.assertIsNone(table.order)
                x, y = boxes[order[-1], 2:]
                for window in (table.bounds, (x, y, x, y), (-40, -200, 60, 205),
                               (-80, -150, 85, 175), (300, 300, 400, 400)):
                    expected = [i for i in order if _overlap(boxes[i], window)]
                    self.assertEqual(list(table.query(window)), expected)

    def test_sorted_sub_float32_spacing(self):
        base = 2.0**40
        x = base + np.arange(4101) * 0.125
        boxes = [(a, 0, a + 0.0625, 1) for a in x]
        table = _Table(range(len(x)), (b for b in boxes))
        self.assertEqual(table.boxes.dtype, np.float64)
        np.testing.assert_array_equal(table.boxes, boxes)
        np.testing.assert_array_equal(table.order, np.arange(len(x)))
        edge = boxes[4096][2]
        self.assertEqual(list(table.query((edge, 1, edge, 1))), [4096])
        gap = np.nextafter(edge, np.inf)
        self.assertEqual(list(table.query((gap, 1, gap, 1))), [])

    def test_invalid_bounds(self):
        for bad in (np.inf, -np.inf, np.nan):
            with self.assertRaisesRegex(ValueError, "GDS"):
                _Table([1, 2], [(0, 0, 1, 1), (0, bad, 2, 3)])

    def test_single_layer_with_path_and_repetition(self):
        p = gdstk.rectangle((0, 0), (2, 3))
        p.repetition = gdstk.Repetition(columns=2, rows=1, spacing=(10, 0))
        cell = gdstk.Cell("TOP").add(p, gdstk.FlexPath([(20, 0), (30, 0)], 2))
        index = WindowIndex(cell)
        self.assertEqual(index.first_center({(0, 0)}), (1, 1.5))
        self.assertEqual(len(list(index.polygons({(0, 0)}, (15, 0), 40))), 3)
        self.assertEqual(len(cell.polygons), 1)
        self.assertEqual(p.repetition.size, 2)


def benchmark():
    from tools.bench_gds import peak_mib

    cell = gdstk.Cell("FLAT")
    for y in range(1000):
        cell.add(*(gdstk.rectangle((x, y), (x + .75, y + .5)) for x in range(1000)))
    peak = peak_mib()
    start = perf_counter()
    index = WindowIndex(cell)
    print(f"Build {perf_counter()-start:.3f} s, peak increase {peak_mib()-peak:.1f} MiB")
    table = index._root.tables[0][1]
    for size, rounds in ((4, 5000), (100, 100), (1000, 3)):
        total = 0
        start = perf_counter()
        for i in range(rounds):
            x, y = i*71 % 1000, i*13 % 1000
            total += len(list(table.query((x, y, x+size, y+size))))
        elapsed = perf_counter() - start
        expected = sum(min(size+1, 1000-i*71 % 1000) * min(size+1, 1000-i*13 % 1000)
                       for i in range(rounds))
        if total != expected:
            raise AssertionError((total, expected))
        print(f"Width {size}, {total} hits, mean {elapsed*1e6/rounds:.2f} us")


if __name__ == "__main__":
    if sys.argv[1:] == ["--bench"]:
        benchmark()
    else:
        unittest.main()
