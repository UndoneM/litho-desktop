"""独立核验复反射振幅。运行 python -B -m unittest tests.imaging.test_multilayer。"""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from litho.imaging.multilayer import reflection


def _boundary_solution(layers, substrate, u, wavelength, p):
    """逐界面联立切向 E、H 连续条件，直接求所有行波，供非截止薄层对照。"""
    indices = np.array([1] + [n for n, _ in layers] + [substrate], complex)
    q = np.sqrt(indices**2 - u**2)
    admittance = indices**2 / q if p else q
    depths = [0] + [d for _, d in layers]
    # 列依次为每种介质顶面的向下、向上切向电场，首末列已知为 1、0。
    system = np.zeros((2*len(depths), 2*len(indices)), complex)
    for j, depth in enumerate(depths):
        phase = np.exp(2j*np.pi*q[j]*depth/wavelength)
        k = 2*j
        system[k, k:k+4] = phase, 1/phase, -1, -1
        y, z = admittance[j:j+2]
        system[k+1, k:k+4] = y*phase, -y/phase, -z, z
    fields = np.linalg.solve(system[:, 1:-1], -system[:, 0])
    power_t = None
    if u < 1:
        power_t = abs(fields[-1])**2 * admittance[-1].real / admittance[0].real
    return fields[0], power_t


class Multilayer(unittest.TestCase):
    def test_bare_interface_and_fixed_tangential_basis(self):
        c = dict(ml_layers=[], ml_substrate=[1.5, 0])
        for r in reflection(c, 0):
            self.assertIs(type(r), complex)
            self.assertAlmostEqual(r, -.2)
        u = np.array([0., .5, 1.5/np.hypot(1, 1.5), 1., 1.2, 1.5, 2.])
        a, b = np.sqrt(1-u*u+0j), np.sqrt(2.25-u*u+0j)
        rs, rp = reflection(c, u)
        assert_allclose(rs, (a-b)/(a+b), atol=1e-15)
        assert_allclose(rp, (b-2.25*a)/(b+2.25*a), atol=1e-15)
        self.assertAlmostEqual(rp[2], 0)  # 布儒斯特角
        assert_allclose([rs[3], rp[3]], [-1, 1])
        assert_allclose([rs[5], rp[5]], [1, -1])

    def test_shapes_sign_and_scalar_agreement(self):
        for u in (np.array(.3), np.empty((2, 0)), np.arange(12).reshape(2, 3, 2)/5):
            rs, rp = reflection({}, -u if u.ndim else u)
            for r in (rs, rp):
                self.assertIsInstance(r, np.ndarray)
                self.assertEqual(r.dtype, np.complex128)
                self.assertEqual(r.shape, u.shape)
            for i in np.ndindex(u.shape):
                assert_allclose([rs[i], rp[i]], reflection({}, u[i]), atol=2e-14)
        self.assertEqual(*reflection({}, 0.))

    def test_default_period_order_and_fixed_constants(self):
        si = .999 + .00182j
        layers = [(si, 4.17), (.923 + .00622j, 2.78)] * 40
        for u, wave in [(0., 13.5), (.24, 13.8)]:
            expected = [_boundary_solution(layers, si, u, wave, p)[0] for p in (False, True)]
            actual = reflection({}, u, None if wave == 13.5 else wave)
            assert_allclose(actual, expected, atol=5e-14, rtol=0)
        u = [0., .6, 1.05]
        assert_allclose(reflection(dict(ml_pairs=0), u),
                        reflection(dict(ml_layers=[], ml_substrate=si), u))
        assert_allclose(reflection(dict(ml_pairs=np.int64(3)), u),
                        reflection(dict(ml_layers=layers[:6]), u), atol=2e-14)

    def test_phase_reference_and_evanescent_decay(self):
        # 在裸基底上加真空间隙，唯一变化是往返传播因子。
        u = np.array([0., .34, .999, 1., 1.2, 3., 30.])
        base = dict(ml_layers=[], ml_substrate=1.4+.03j, wavelength=17)
        gap = dict(base, ml_layers=[[1, 0, 2.6]], wavelength=0, ml_pairs=-1)
        phase = np.exp(4j*np.pi*2.6/17 * np.sqrt(1-u*u+0j))
        assert_allclose(reflection(gap, u, wavelength=17),
                        np.array(reflection(base, u))*phase, atol=0, rtol=1e-12)

    def test_evanescent_orders_are_not_clipped(self):
        layers = [(1.6+.01j, 3.7), (.82, 1.5), (1.28, 5.)]
        c = dict(ml_layers=layers, ml_substrate=.92, wavelength=12.)
        u = np.hypot([1.1, 1.23, 1.35], [.1, 0., 0.])
        with np.errstate(all="raise"):
            for p, r in enumerate(reflection(c, u)):
                expected = [_boundary_solution(layers, .92, x, 12., p)[0] for x in u]
                self.assertGreater(abs(r).max(), 1.)
                assert_allclose(r, expected, rtol=1e-13)

    def test_energy_and_complex_phase_against_boundary_system(self):
        for k in (0., .04):
            layers = [(1.6+1j*k, 3.7), (.82, 1.5), (1.28, 5.)]
            c = dict(ml_layers=[dict(n=1.6, k=k, d=3.7), [.82, 0, 1.5], (1.28, 5.)],
                     ml_substrate=1.45, wavelength=12.)
            for u in (0., .45, .91):
                for p, r in enumerate(reflection(c, u)):
                    expected, transmitted = _boundary_solution(layers, 1.45, u, 12., p)
                    self.assertAlmostEqual(r, expected, places=13)
                    total = abs(r)**2 + transmitted
                    if k:
                        self.assertLess(total, 1.)
                    else:
                        self.assertAlmostEqual(total, 1., places=13)

    def test_total_reflection_and_passivity(self):
        u = np.linspace(.81, 1, 101)
        reflected = reflection(dict(ml_layers=[(1.3, 5.)], ml_substrate=.8), u)
        assert_allclose(np.abs(reflected), 1., atol=2e-14, rtol=0)
        self.assertTrue(np.all(np.abs(reflection({}, np.linspace(0, 1, 1001))) <= 1+1e-14))

    def test_finite_layer_at_cutoff(self):
        # q=0，s 层为串联导抗的极限，p 层为其对偶；不把该层当作全反射界面。
        u = .8
        c = dict(ml_layers=[(u, 4.)], ml_substrate=1.)
        h = -2j*np.pi*4./13.5 * .6
        expected = [h/(2+h), -h*u**2/(2+h*u**2)]
        with np.errstate(all="raise"):
            for x in [np.nextafter(u, 0), u, np.nextafter(u, 1)]:
                assert_allclose(reflection(c, x), expected, atol=5e-15, rtol=0)

    def test_grazing_and_matched_media(self):
        u = [np.nextafter(1., 0), 1., np.nextafter(1., 2)]
        with np.errstate(all="raise"):
            assert_allclose(reflection({}, u), [[-1]*3, [1]*3], atol=3e-7, rtol=0)
            for layers in ([], [(1., 10.)], [(1.7, 0.)]):
                assert_allclose(reflection(dict(ml_layers=layers, ml_substrate=1), u),
                                0, atol=5e-16)
            # 真空两侧，恰掠射处的半波膜与空层等效。
            resonant = dict(ml_layers=[(1.5, 13.5/(2*np.sqrt(1.25)))], ml_substrate=1)
            assert_allclose(reflection(resonant, 1.), 0, atol=1e-15)

    def test_opaque_limit_and_many_periods(self):
        with np.errstate(all="raise"):
            for index, u in [(.9+.2j, [0., .2, .95, 1., 1.3]), (.7, [.8, 1.4, 1000.])]:
                thick = dict(ml_layers=[(index, 1e8)], ml_substrate=1.5)
                bare = dict(ml_layers=[], ml_substrate=index)
                assert_allclose(reflection(thick, u), reflection(bare, u), atol=1e-14)
            u = [0., .3, .98, 1., 1.5, 1000.]
            assert_allclose(reflection(dict(ml_pairs=100000), u),
                            reflection(dict(ml_pairs=10000), u), atol=1e-13, rtol=0)

    def test_validation(self):
        for key, values in {
            "wavelength": [0, -1, np.inf, np.nan, 1+0j, None, True],
            "ml_pairs": [-1, 1.5, False, "40", np.inf],
            "ml_substrate": [0, -1, 1-.01j, [1, -1], [1], [1, np.nan], np.inf, True],
            "ml_layers": [None, 3, {}, [None], [[1]], [[1, 0, 2, 3]], [dict(n=1, d=0)],
                          [[0, 0, 0]], [[1, -.3, 0]], [[1, 0, -1]], [(1-.1j, 5)],
                          [[1, 0, np.inf]], [[np.nan, 0, 1]], [(1, "2")]],
        }.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    reflection({key: value}, 0.)
        for u in (np.nan, [0., np.inf], .1j, [1+0j], "0", None, True):
            with self.subTest(u=u), self.assertRaisesRegex(ValueError, "sin_theta"):
                reflection({}, u)
        with self.assertRaises(ValueError):
            reflection(None, 0.)
        with self.assertRaises(ValueError):
            reflection({}, .3, 0.)


if __name__ == "__main__":
    unittest.main()
