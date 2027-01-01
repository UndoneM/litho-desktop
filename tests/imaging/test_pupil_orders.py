"""独立运行 python -B -m unittest tests.imaging.test_pupil_orders。"""
import math
import unittest
from unittest.mock import patch

import numpy as np

from litho.ui.imaging.orders_ui import Spectrum
import litho.imaging.pupil_orders as pupil


def spectrum():
    c = dict(n=64, size=64, wavelength=8, na=.5, mask3d_on=False,
             source="custom", source_points=[[.25, -.125, 1], [-.5, .375, 3]],
             pupil_map=[[0., .5, .7], [1., .6, .4]])
    return Spectrum(c, np.random.default_rng(187).random((64, 64)))


def reference(data, side):
    op = data.op
    cells = {}
    for source, (sx, sy, w) in enumerate(op.beams):
        for row, j in enumerate(op.freq):
            for col, i in enumerate(op.freq):
                u, v = sx+i/op.F, sy+j/op.F
                a = w*data.incident[row, col]
                if u*u+v*v > 1+3e-12 or a <= 0:
                    continue
                b = a*op._amp(np.array([u]), np.array([v]))[0]**2
                cell = round((1+v)*(side-1)/2), round((1+u)*(side-1)/2)
                cells.setdefault(cell, []).append(dict(source=source, i=int(i), j=int(j),
                                                       u=u, v=v, before=a, after=b))
    return cells


class PupilOrders(unittest.TestCase):
    def test_every_pixel_and_probe(self):
        d = spectrum()
        for side in (4, 9):
            result = pupil.project(d, side)
            cells = reference(d, side)
            self.assertEqual(result["counts"].sum(), sum(map(len, cells.values())))
            for key in ("before", "after"):
                self.assertEqual(result[key].dtype, np.float64)
                self.assertEqual(result[key].shape, (side, side))
            for (row, col), items in cells.items():
                self.assertEqual(result["counts"][row, col], len(items))
                for key in ("before", "after"):
                    self.assertEqual(result[key][row, col], sum(item[key] for item in items))
                expected = sorted(items, key=lambda t: (t["after"], t["before"]), reverse=True)
                actual = pupil.probe(d, 2*col/(side-1)-1, 2*row/(side-1)-1, side, limit=3)
                self.assertEqual(actual, expected[:3])
            np.testing.assert_allclose(result["after"].sum()/d.op.clear, d.average.sum(),
                                       rtol=1e-14, atol=0)
        self.assertEqual(pupil.probe(d, 1.5, 0), [])

    def test_bands_both_axes_and_half_intervals(self):
        d = spectrum()
        for axis in (0, 1):
            bands = d.bands(d.average, axis, 16.)
            totals = dict(zero=bands[0], first=bands[1:3].sum(), higher=bands[3:].sum(),
                          dc=d.average[d.h, d.h])
            totals.update({"-1": bands[1], "+1": bands[2]})
            for name, expected in totals.items():
                result = pupil.project(d, 7, name, axis, 16.)
                np.testing.assert_allclose(result["after"].sum()/d.op.clear, expected,
                                           rtol=1e-14, atol=0)
                for row, col in zip(*np.nonzero(result["counts"])):
                    items = pupil.probe(d, col/3-1, row/3-1, 7, name, axis, 16., limit=128)
                    self.assertEqual(len(items), result["counts"][row, col])
                    items.sort(key=lambda t: (t["source"], t["j"], t["i"]))
                    power = np.add.accumulate([t["after"] for t in items])
                    self.assertEqual(power[-1], result["after"][row, col])

    def test_rim_zero_amplitude_and_tiny_orders(self):
        d = spectrum()
        op = d.op
        op.beams = np.array([[0., 0., 1.], [0., 0., 0.]])
        op.pupil = np.array([[1., 1.], [0., 0.]])
        d.incident.fill(0)
        d.incident[d.h+4, d.h] = 2.
        d.incident[d.h, d.h-4] = 1e-280
        d.incident[d.h+4, d.h+1] = 10.
        result = pupil.project(d, 5)
        self.assertEqual(result["counts"].sum(), 2)
        self.assertEqual(result["before"][4, 2], 2.)
        self.assertEqual(result["after"][4, 2], 0.)
        self.assertEqual(result["before"][2, 0], 1e-280)
        self.assertEqual(pupil.probe(d, 0, 1, 5)[0]["source"], 0)
        self.assertEqual(pupil.probe(d, 0, 0, 5), [])

    def test_probe_cancel_before_and_during_scan(self):
        d = spectrum()
        with self.assertRaises(InterruptedError):
            pupil.probe(d, 0, 0, cancel=lambda: True)
        d.op.beams = np.repeat(d.op.beams[:1], 10000, axis=0)
        with patch.object(d.op, "_amp", wraps=d.op._amp) as amp:
            with self.assertRaises(InterruptedError):
                pupil.probe(d, .25, -.125, cancel=lambda: amp.call_count >= 2)
            self.assertEqual(amp.call_count, 2)
        d.op.beams = d.op.beams[:1]
        with patch.object(pupil, "_BLOCK", 10), patch.object(
                d.op, "_amp", wraps=d.op._amp) as amp:
            with self.assertRaises(InterruptedError):
                pupil.probe(d, 0, 0, side=3, cancel=lambda: amp.call_count == 1)
            self.assertEqual(amp.call_count, 1)

    def test_overlapping_weak_sources(self):
        d = spectrum()
        beams = np.zeros((10000, 3))
        beams[:, 2] = 4e-17
        beams[0, 2] = 1.
        d.op.beams = beams
        d.op.pupil = np.full((2, 2), .5)
        d.incident.fill(0.)
        d.incident[d.h, d.h] = 1.
        expected = math.fsum(beams[:, 2])
        d.op.clear = expected*.25
        events = []
        r = pupil.project(d, 5, progress=lambda f, msg: events.append(f))
        self.assertEqual(r["counts"][2, 2], len(beams))
        self.assertEqual(r["before"][2, 2], expected)
        self.assertEqual(r["after"][2, 2], expected*.25)
        self.assertEqual(r["after"].sum()/d.op.clear, 1.)
        self.assertEqual(events, sorted(events))
        self.assertEqual(events[-1], 1.)
        self.assertEqual(d.op.beams[0, 2], 1.)

    def test_progress_cancellation_and_blocks(self):
        d = spectrum()
        events = []
        def report(fraction, message):
            self.assertTrue(message)
            events.append(fraction)

        normal = pupil.project(d, 17)
        with patch.object(pupil, "_BLOCK", 10):
            blocked = pupil.project(d, 17, progress=report)
            for key in ("before", "after", "counts"):
                np.testing.assert_array_equal(blocked[key], normal[key])
            self.assertEqual(events, sorted(events))
            self.assertEqual((events[0], events[-1]), (0., 1.))
            self.assertGreater(len(events), len(d.op.beams)+1)
            events.clear()
            with self.assertRaises(InterruptedError):
                pupil.project(d, 17, progress=report, cancel=lambda: len(events) >= 2)
            self.assertLess(events[-1], 1.)
        with self.assertRaises(InterruptedError):
            pupil.project(d, cancel=lambda: True)


if __name__ == "__main__":
    unittest.main()
