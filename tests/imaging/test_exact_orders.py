"""严格单轴级次的解析解、原始功率和分块回归。"""
import unittest
from unittest.mock import patch

import numpy as np

import litho.imaging.exact_orders as exact_orders
from litho.imaging.exact_orders import solve
from litho.ui.imaging.orders_ui import Spectrum


def spectrum(**options):
    config = dict(n=64, size=128, wavelength=8, na=.5, source="point",
                  apo_on=False, mask3d_on=False)
    config.update(options)
    return Spectrum(config, np.ones((64, 64)))


class ExactOrdersTests(unittest.TestCase):
    def test_signed_coefficients_extinction_and_cutoff(self):
        r = solve(spectrum(), 0, 32, 16, 3)
        m = np.arange(-3, 4)
        a = 1/np.pi
        coeff = np.array([-a/3, 0, a, .5, a, 0, -a/3])
        np.testing.assert_allclose(r["coeff"], coeff)
        np.testing.assert_array_equal(r["mx"], m)
        np.testing.assert_array_equal(r["my"], 0)
        np.testing.assert_array_equal(r["u"], m/2)
        np.testing.assert_array_equal(r["v"], 0)
        np.testing.assert_array_equal(r["inside"], abs(m) <= 2)
        np.testing.assert_allclose(r["before"], coeff**2)
        np.testing.assert_allclose(r["after"], np.where(abs(m) <= 2, coeff**2, 0))

    def test_axes_weights_and_selected_beam(self):
        d = spectrum(source="custom", source_points=[[.25, 0, 1], [0, -.5, 3]])
        s = np.sqrt(.5)
        for axis, (nx, ny) in enumerate(((1, 0), (0, 1), (-s, s), (s, s))):
            r = solve(d, axis, 16, 4, 1)
            offsets = np.array([-1, 0, 1])
            np.testing.assert_array_equal(r["beam"], [0, 0, 0, 1, 1, 1])
            np.testing.assert_allclose(r["u"], np.r_[.25+nx*offsets, nx*offsets])
            np.testing.assert_allclose(r["v"], np.r_[ny*offsets, -.5+ny*offsets])
            power = np.array([.5/np.pi**2, 1/16, .5/np.pi**2])
            np.testing.assert_allclose(r["before"], np.r_[.25*power, .75*power])
            for b, weight in enumerate((.25, .75)):
                single = solve(d, axis, 16, 4, 1, beam=np.int64(b))
                np.testing.assert_array_equal(single["beam"], [b]*3)
                for key in ("before", "after"):
                    np.testing.assert_allclose(single[key]*weight, r[key][r["beam"] == b])

    def test_raw_pupil_and_apodization(self):
        d = spectrum(apo_on=True, apo_edge=.8, pupil_map=[[.2, .6], [.4, .8]])
        r = solve(d, 0, 16, 8, 1)
        np.testing.assert_array_equal(r["inside"], True)
        np.testing.assert_allclose(r["after"], r["before"] * np.square([.3*.8, .5, .7*.8]))
        self.assertAlmostEqual(r["after"][1], .0625)

    def test_maximum_and_cancellation(self):
        d = spectrum()
        d.op.beams = np.tile([0., 0., 1/65536], (65536, 1))
        with patch.object(d.op, "_amp", wraps=d.op._amp) as amp:
            with self.assertRaises(InterruptedError):
                solve(d, 0, 256, 64, 8, cancel=lambda: amp.called)
            self.assertEqual(amp.call_count, 1)
            self.assertLess(amp.call_args.args[0].size, 65536*17)
        r = solve(d, 0, 256, 64, 8)
        self.assertEqual(set(r), set("u v mx my beam inside before after coeff".split()))
        for key, values in r.items():
            self.assertEqual(values.shape, (17 if key == "coeff" else 65536*17,))
        np.testing.assert_array_equal(r["beam"][::17], np.arange(65536))
        np.testing.assert_array_equal(r["mx"][-17:], np.arange(-8, 9))
        np.testing.assert_allclose(r["after"].reshape(-1, 17).sum(axis=0), r["coeff"]**2)

    def test_invalid_parameters(self):
        d = spectrum()
        for args in ((4, 16, 8, 1), (0, 0, 0, 1), (0, np.inf, 8, 1),
                     (0, 16, np.nan, 1), (0, 16, 17, 1), (0, 16, -1, 1),
                     (0, 16, 8, 0), (0, 16, 8, 9), (0, 16, 8, 1.5),
                     (0, 16, 8, 1, -1), (0, 16, 8, 1, 1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                solve(d, *args)


if __name__ == "__main__":
    unittest.main()
