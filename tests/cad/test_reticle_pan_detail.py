"""Settled CAD frames must retain resolvable detail across small pans."""
import unittest

import gdstk
import numpy as np

import litho.cad.gds_patch as gds_patch
from litho.cad.gds_window import WindowIndex
import litho.cad.reticle_worker as worker


WIDTH, HEIGHT = 1800, 1000
COLORS = {(0, 0): worker.COLORS[0]}
BG = worker.G.QColor(worker.BACKGROUND).rgb()
INK = worker.G.QColor(worker.COLORS[0]).rgb()


def elbow(pitch):
    points = np.array([(1, 1), (19, 1), (19, 5), (5, 5), (5, 19), (1, 19)])
    return gdstk.Polygon(points * (pitch / 20))


def grid(shape, columns, rows, pitch):
    unit = gdstk.Cell("UNIT").add(shape)
    top = gdstk.Cell("TOP").add(gdstk.Reference(
        unit, columns=columns, rows=rows, spacing=(pitch, pitch)))
    # Only the second viewport sees the first pixel of this four-vertex shape.
    top.add(gdstk.rectangle((WIDTH + 1, 1), (WIDTH + 19, 19)))
    return WindowIndex(top)


def pixels(raw):
    # One nm per pixel. Index rows from the bottom to use mask coordinates.
    return np.frombuffer(raw, np.uint32).reshape(HEIGHT, WIDTH)[::-1]


class PanDetailTests(unittest.TestCase):
    def frame(self, index, left, count, vertices, colors=COLORS):
        box = (left, 0, left + WIDTH, HEIGHT)
        shapes = list(gds_patch.iter_polys(index, colors, box, []))
        self.assertEqual((len(shapes), sum(p.size for p in shapes)), (count, vertices))
        reference = pixels(worker.detailed(shapes, box, WIDTH, HEIGHT, colors))
        raw, caption = worker.render(index, colors, box, WIDTH, HEIGHT, [], check=None)
        self.assertIsInstance(caption, str)
        return pixels(raw), reference

    def assert_elbow(self, image, left, pitch):
        # Sample the same physical L at (200, 200), well inside both views.
        x = 200 - left
        middle, arm = pitch // 2, pitch // 8
        self.assertEqual(image[200 + middle, x + middle], BG, "L gap filled")
        self.assertEqual(image[200 + middle, x + arm], INK, "vertical arm lost")
        self.assertEqual(image[200 + arm, x + middle], INK, "horizontal arm lost")

    def test_pan_from_4500_to_4501_keeps_same_detail(self):
        index = grid(elbow(20), 90, 50, 20)
        before, ref = self.frame(index, 0, 4500, 27000)
        self.assert_elbow(before, 0, 20)
        np.testing.assert_array_equal(before, ref)
        after, ref = self.frame(index, 2, 4501, 27004)
        self.assert_elbow(after, 2, 20)
        np.testing.assert_array_equal(after, ref)
        np.testing.assert_array_equal(before[:, 2:], after[:, :-2])

    def test_18000_resolvable_elbows(self):
        index = grid(elbow(10), 180, 100, 10)
        image, ref = self.frame(index, 0, 18000, 108000)
        self.assert_elbow(image, 0, 10)
        # Half-pixel edges may use a different antialiasing algorithm.
        solid = (ref == BG) | (ref == INK)
        np.testing.assert_array_equal(image[solid], ref[solid])

    def test_pan_from_55000_to_55004_vertices_preserves_round_corners(self):
        angles = np.arange(55) * (2 * np.pi / 55)
        disk = gdstk.Polygon(10 + 8 * np.column_stack((np.cos(angles), np.sin(angles))))
        index = grid(disk, 50, 20, 20)
        for left, count, vertices in [(0, 1000, 55000), (2, 1001, 55004)]:
            with self.subTest(left=left, vertices=vertices):
                image, ref = self.frame(index, left, count, vertices)
                self.assertEqual(image[202, 202 - left], BG, "disk bounding corner filled")
                self.assertEqual(image[210, 210 - left], INK, "disk center lost")
                solid = (ref == BG) | (ref == INK)
                np.testing.assert_array_equal(image[solid], ref[solid])

    def test_subpixel_first_layer_does_not_hide_distant_detail(self):
        top = gdstk.Cell("MULTI")
        top.add(*(gdstk.rectangle((i%100, i//100), (i%100+.1, i//100+.1))
                  for i in range(5000)))
        top.add(elbow(20).translate(1600,800))
        index = WindowIndex(top)
        image, ref = self.frame(index, 0, 5001, 20006)
        np.testing.assert_array_equal(image[797:825,1597:1625],ref[797:825,1597:1625])

    def test_subpixel_cluster_does_not_hide_overlapping_layers_elsewhere(self):
        dot = gdstk.Cell("DOT").add(gdstk.rectangle((0, 0), (.25, .25)))
        top = gdstk.Cell("MIXED").add(
            gdstk.Reference(dot, columns=100, rows=100, spacing=(.5, .5)),
            elbow(20).translate(200, 200),
            gdstk.rectangle((202, 207), (216, 210), layer=1))
        colors = {(0, 0): worker.COLORS[0], (1, 0): worker.COLORS[1]}
        index = WindowIndex(top)
        for left in (0, 2):
            with self.subTest(left=left):
                columns = 100 - 2 * left
                image, ref = self.frame(index, left, columns * 100 + 2,
                                        columns * 400 + 10, colors)
                # Allow an overview for the cluster. Compare both layer colors,
                # the overlap and the uncovered part of the gap in the sparse ROI.
                roi = np.s_[195:225, 195-left:225-left]
                self.assertEqual(set(np.unique(ref[roi])),
                                 {BG, INK, worker.G.QColor(colors[1, 0]).rgb()})
                np.testing.assert_array_equal(image[roi], ref[roi])


if __name__ == "__main__":
    unittest.main()
