"""Numerical checks for the wafer-side 2D order grid."""
import unittest
from unittest.mock import patch

import numpy as np

import litho.imaging.grid_orders as grid
from litho.ui.imaging.orders_ui import Spectrum


def spectrum():
    c = dict(n=64, size=64, na=.5, wavelength=8, mask3d_on=False,
             source="custom", source_points=[[.25, -.125, 1], [-.5, .375, 3]],
             pupil_map=[[0., .5, .7], [1., .6, .4]])
    return Spectrum(c, np.random.default_rng(190).random((64, 64)))


def reference(d, px, py, exact, beam):
    # Integer arithmetic on the full shifted FFT, independent of the block scan.
    def label(k, p):
        q, r = divmod(abs(k)*p, 64)
        if exact and r:
            return None
        return (-1 if k < 0 else 1)*(q + int(2*r >= 64))

    cells = {}
    rest = np.zeros(2)
    dc = np.zeros(2)
    for source, (sx, sy, w) in enumerate(d.op.beams):
        if beam is not None:
            if beam != source:
                continue
            w = 1.
        for (row, col), power in np.ndenumerate(d.power):
            i, j = col-32, row-32
            u, v = sx+i/4, sy+j/4
            if u*u+v*v > 1+3e-12 or w*power <= 0:
                continue
            value = w*power*np.array([1., d.op._amp(np.array([u]), np.array([v]))[0]**2])
            if i == j == 0:
                dc += value
            x, y = label(i, px), label(j, py)
            if None in (x, y) or max(abs(x), abs(y)) > 1:
                rest += value
                continue
            maps, count = cells.setdefault((x, y), (np.zeros((2, 4, 4)), 0))
            maps[:, round((1+v)*1.5), round((1+u)*1.5)] += value
            cells[x, y] = maps, count+1
    return cells, rest, dc


class GridOrders(unittest.TestCase):
    @patch("litho.imaging.pupil_orders._BLOCK", 5)
    def test_against_full_fft(self):
        d = spectrum()
        beams = d.op.beams.copy()
        for px, py in ((16, 32), (24, 16), (32, 64)):
            for exact in (False, True):
                for beam in (None, 0, 1):
                    with self.subTest(px=px, py=py, exact=exact, beam=beam):
                        cells, rest, dc = reference(d, px, py, exact, beam)
                        result = grid.solve(d, px, py, 1, beam, exact=exact)
                        for name in ("pairs", "before", "after", "aligned"):
                            self.assertEqual(result[name].shape, (3, 3))
                        self.assertEqual(result["aligned"].dtype, np.bool_)
                        for row, col in np.ndindex(3, 3):
                            x, y = col-1, row-1
                            self.assertEqual(result["aligned"][row, col],
                                             x*64 % px == y*64 % py == 0)
                            maps, count = cells.get((x, y), (np.zeros((2, 4, 4)), 0))
                            self.assertEqual(result["pairs"][row, col], count)
                            image = grid.project_cell(d, px, py, x, y, beam, exact=exact, side=4)
                            for k, name in enumerate(("before", "after")):
                                np.testing.assert_allclose(image[name], maps[k], rtol=1e-13)
                                np.testing.assert_allclose(result[name][row, col], maps[k].sum(),
                                                           rtol=1e-13)
                        for k, name in enumerate(("before", "after")):
                            np.testing.assert_allclose(result["rest_"+name], rest[k], rtol=1e-13)
                            np.testing.assert_allclose(result["dc_"+name], dc[k], rtol=1e-13)
                        total = d.average if beam is None else d.transmit(*beams[beam, :2])
                        np.testing.assert_allclose(result["after"].sum()+result["rest_after"],
                                                   total.sum()*d.op.clear, rtol=1e-13)
                        np.testing.assert_array_equal(d.op.beams, beams)

    def test_fft_bounds_and_higher_aligned_order(self):
        d = spectrum()
        a = grid.solve(d, 2, 96, 3, exact=True)["aligned"]
        # -32 exists, +32 does not. Every third Y order falls on a bin.
        expected = np.zeros((7, 7), dtype=bool)
        expected[::3, 2:4] = True
        np.testing.assert_array_equal(a, expected)
        self.assertTrue(grid.solve(d, 64/3, 64/3, 1, exact=True)["aligned"].all())
        self.assertFalse(grid.solve(d, 16+1e-9, 32, 1)["aligned"][1, 2])

    def test_dc_rim_and_weak_unmatched_power(self):
        d = spectrum()
        d.op.beams = np.array([[0., 0., 1.]])
        d.op.pupil = np.array([[1., 1.], [0., 0.]])
        d.incident.fill(0)
        h = d.h
        d.incident[h, h] = 1.
        d.incident[h, h-1] = 1e-280
        d.incident[h+4, h] = 2.
        d.incident[h+4, h+1] = 3.
        result = grid.solve(d, 16, 16, 1, exact=True)
        self.assertEqual(result["rest_before"], 1e-280)
        self.assertEqual(result["pairs"].sum(), 2)
        self.assertEqual(result["after"][2, 1], 0.)
        self.assertEqual(result["dc_before"], 1.)
        self.assertEqual(grid.solve(d, 16, 16, 0)["pairs"].item(), 2)
        self.assertEqual(grid.project_cell(d, 16, 16, 0, 1)["before"][400, 200], 2.)

    @patch("litho.imaging.pupil_orders._BLOCK", 1)
    def test_validation_and_cancel(self):
        d = spectrum()
        for fn, args in ((grid.solve, (1,)), (grid.project_cell, (0, 0))):
            for beam in (-1, len(d.op.beams)):
                with self.assertRaises(ValueError):
                    fn(d, 16, 16, *args, beam=beam)
            for pitches in ((0, 16), (16, np.nan), (np.inf, 16)):
                with self.assertRaises(ValueError):
                    fn(d, *pitches, *args)
            for checks in ([True], [False, False, False, True]):
                with self.assertRaises(InterruptedError):
                    fn(d, 8, 8, *args, cancel=iter(checks).__next__)
        with self.assertRaises(ValueError):
            grid.solve(d, 16, 16, -1)
        with self.assertRaises(ValueError):
            grid.project_cell(d, 16, 16, 0, 0, side=1)


if __name__ == "__main__":
    unittest.main()
