"""瞳图与成像振幅、逐源高斯积分的独立对照。"""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from litho.core import machine
from litho.imaging import pupil_energy, pupil_maps
from litho.imaging.optics import Optics


class Apodization(unittest.TestCase):
    def setUp(self):
        self.axis = np.linspace(-1., 1., 9)
        self.x, self.y = np.meshgrid(self.axis, self.axis)
        self.r2 = self.x**2 + self.y**2
        self.inside = self.r2 <= 1.

    def test_analytic_amplitude_and_intensity(self):
        for c, edge in [({}, .95), (dict(apo_edge=.4), .4), (dict(apo_edge=0.), 0.)]:
            with self.subTest(edge=edge):
                m = pupil_maps.apodization(c, self.axis)
                a = (1 - (1-edge)*self.r2)*self.inside
                assert_allclose(m["amplitude"], a)
                assert_allclose(m["analytic"], a**2)
                assert_allclose(m["intensity"], a**2)
                assert_array_equal(m["pupil"], self.inside)

    def test_import_intensity_and_orientation(self):
        # 非方表，首行在 -Y。先对振幅插值再平方，中心强度为 .4²。
        table = machine.parse("pupil", "# unit=intensity_pct\n0,4,16\n16,36,100")
        c = machine.apply(dict(source="point", apo_edge=.5), dict(pupil=table), apo_on=True)
        m = pupil_maps.apodization(c, self.axis)
        p = m["pupil"]
        assert_allclose(p[[0, 4, 8], 4], [.2**2, .4**2, .6**2])
        assert_allclose(p[4, [0, 4, 8]], [.2**2, .4**2, .7**2])
        self.assertAlmostEqual(p[6, 6], (.25*.3 + .75*.8)**2)
        assert_allclose(m["analytic"], (1-.5*self.r2)**2*self.inside)
        assert_allclose(m["intensity"], m["analytic"]*p)
        assert_allclose(m["intensity"], m["amplitude"]**2)
        for key in ("amplitude", "intensity", "analytic", "pupil"):
            self.assertFalse(m[key][~self.inside].any())
        op = Optics(dict(c, n=32, size=64), np.ones((32, 32)))
        assert_array_equal(m["amplitude"][self.inside],
                           op._amp(self.x[self.inside], self.y[self.inside]))

    def test_independent_switches(self):
        c = dict(apo_on=False, pupil_map=[[.3, .3], [.3, .3]])
        m = pupil_maps.apodization(c, self.axis)
        assert_array_equal(m["analytic"], self.inside)
        assert_allclose(m["intensity"], .09*self.inside)
        disabled = pupil_maps.apodization(dict(c, pupil_on=False), self.axis)
        for key in ("amplitude", "intensity", "analytic", "pupil"):
            assert_array_equal(disabled[key], self.inside)

    def test_reject_invalid_enabled_inputs(self):
        for c in (dict(apo_edge=1.1), dict(pupil_map=[.5]),
                  dict(pupil_map=[[-.1]]), dict(pupil_map=[[np.nan]])):
            with self.subTest(c=c), self.assertRaises(ValueError):
                pupil_maps.apodization(c, self.axis)


class Density(unittest.TestCase):
    def test_each_source_normalized_against_direct_sum(self):
        axis = np.linspace(-1., 1., 33)
        x, y = np.meshgrid(axis, axis)
        inside = x*x + y*y <= 1.
        area = (axis[1]-axis[0])**2
        power = np.zeros_like(x)
        power[16, 32], power[28, 6], power[15, 17] = 2., .125, .3
        for sigma in (.035, .18, 1.3):
            with self.subTest(sigma=sigma):
                expected = np.zeros_like(x)
                for i, j in zip(*np.nonzero(power)):
                    r2 = (x-axis[j])**2 + (y-axis[i])**2
                    g = np.exp(-r2/(2*sigma**2))*inside
                    expected += power[i, j]*g/(g.sum()*area)
                d = pupil_maps.density(power, axis, sigma)
                assert_allclose(d, expected, rtol=2e-14, atol=1e-14)
                self.assertAlmostEqual(d.sum()*area, power.sum(), places=14)
                self.assertFalse(d[~inside].any())

    def test_preview_grid_direction_and_conservation(self):
        report = pupil_energy.source_preview(dict(source="custom", source_points=[
            [-.5, .25, 2], [0., -1., 1], [.6, .8, 1]]))
        axis, power = report["axis"], report["source"]
        power.setflags(write=False)
        d = pupil_maps.density(power, axis, .035)
        outside = axis[:, None]**2 + axis**2 > 1.
        self.assertFalse(d[outside].any())
        self.assertTrue(np.isfinite(d).all() and d.min() >= 0.)
        self.assertAlmostEqual(d.sum()*(axis[1]-axis[0])**2, report["source_power"], places=14)
        self.assertEqual(d[320, 128], d[256:, :256].max())
        self.assertAlmostEqual(d[320, 137]/d[320, 128], np.exp(-.5*(9/256/.035)**2))

    def test_zero_width_and_outside(self):
        axis = np.linspace(-1., 1., 5)
        power = np.zeros((5, 5), dtype=int)
        power[0, 0] = 3
        assert_array_equal(pupil_maps.density(power, axis, .2), np.zeros_like(power))
        power[2, 0] = 2
        d = pupil_maps.density(power, axis, 0.)
        self.assertEqual(d[2, 0], 8.)
        self.assertEqual(d.sum(), 8.)

    def test_reject_invalid_grid_power_or_width(self):
        p = np.eye(3)
        a = [-1, 0, 1]
        for args in [(p, a, -.1), (p, a, np.nan), (p, [-1, .1, 1], .2),
                     (p, a[::-1], .2), (p[0], a, .2), (-p, a, .2), (p*np.nan, a, .2)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                pupil_maps.density(*args)


if __name__ == "__main__":
    unittest.main()
