"""掩模形貌回归。局部平面解用独立的 Fresnel 行波递推核验。"""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from litho.imaging import rcwa
from litho.imaging.mask_physics import apply_defect, roughen, thin_defect
from litho.imaging.rcwa_tiles import solve_tiles


def _fresnel(layers, substrate, u, wavelength):
    indices = np.array([1., *(x for x, _ in layers), substrate], complex)
    q = np.sqrt(indices**2-u*u)
    adm = np.stack((q, indices**2/q), axis=1)
    r = 0.
    for j in reversed(range(len(indices)-1)):
        interface = (adm[j]-adm[j+1])/(adm[j]+adm[j+1])
        r = (interface+r)/(1+interface*r)
        if j:
            r *= np.exp(4j*np.pi*q[j]*layers[j-1][1]/wavelength)
    return r


class Edges(unittest.TestCase):
    def test_seed_type_and_identity(self):
        a = np.zeros((127, 127), np.uint8)
        a[:, 31:91] = 1
        before = a.copy()
        c = dict(edge_roughness_on=True, edge_seed=42, size=63.5)
        for dtype in (bool, np.uint8, np.float32, np.complex128):
            out = roughen(c, a.astype(dtype))
            self.assertEqual(out.dtype, dtype)
            assert_array_equal(out, roughen(c, a))
            self.assertTrue(np.all((out == 0) | (out == 1)))
        self.assertFalse(np.array_equal(out, a))
        self.assertFalse(np.array_equal(out, roughen(dict(c, edge_seed=43), a)))
        assert_array_equal(a, before)
        assert_array_equal(roughen({}, a), a)
        assert_array_equal(roughen(dict(c, edge_rms_nm=0.), a), a)
        for b in (np.ones_like(a), np.zeros_like(a)):
            assert_array_equal(roughen(c, b), b)
        with self.assertRaises(ValueError):
            roughen(c, a*.5)
        for bad in (dict(edge_seed=True), dict(edge_corr_nm=0.), dict(edge_rms_nm=-1)):
            with self.assertRaises(ValueError):
                roughen(dict(c, **bad), a)

    def test_wafer_rms_and_correlation(self):
        # 两条直边、多个种子，测量二值化后每行的开口宽度偏差。
        a = np.zeros((512, 512), bool)
        a[:, 128:384] = True
        for length, rms in ((8., 1.), (16., 2.)):
            samples = []
            for seed in range(8):
                c = dict(edge_roughness_on=True, edge_seed=seed, size=256.,
                         edge_corr_nm=length, edge_rms_nm=rms)
                b = roughen(c, a)
                samples.extend((side.sum(1)-128)*.5 for side in np.hsplit(b, 2))
            s = np.array(samples)
            var = np.mean(s*s)
            self.assertAlmostEqual(np.sqrt(var), rms, delta=.15*rms)
            corr = np.mean(s*np.roll(s, int(length/.5), axis=1))/var
            self.assertAlmostEqual(corr, np.exp(-1.), delta=.12)
        with np.errstate(all="raise"):
            self.assertTrue(roughen(dict(c, edge_corr_nm=10000.), a).any())


class BuriedInterface(unittest.TestCase):
    def setUp(self):
        self.a = np.ones((33, 33), float)
        self.c = dict(size=66., defect_on=True, defect_radius_nm=5., defect_height_nm=.5,
                      angle=0., rcwa_order=3, compute_backend="cpu")

    def test_disabled_zero_and_cancellation(self):
        a = self.a.astype(np.complex64)
        j = np.ones((9, 9, 2, 2), np.complex64)*(1+2j)
        for c in ({}, dict(self.c, defect_height_nm=0., ml_pairs=0)):
            assert_array_equal(thin_defect(c, a, 0, 0), a)
            assert_array_equal(apply_defect(c, a, 0, 0, j), j)
        with self.assertRaises(InterruptedError):
            apply_defect(self.c, a, 0, 0, j, lambda: True)
        with self.assertRaises(InterruptedError):
            thin_defect(self.c, a, 0, 0, lambda: True)
        q = thin_defect(self.c, a, 0, 0)
        m = apply_defect(self.c, a, 0, 0, j)
        self.assertEqual(q.dtype, a.dtype)
        self.assertEqual(m.dtype, j.dtype)
        self.assertGreater(abs(m-j).max(), 1e-5)
        assert_array_equal(a, 1)
        assert_array_equal(j, 1+2j)

    def test_signed_height_depth_and_polarized_spectrum(self):
        # 独立逐像素生成参考场，包括非零方位角、吸收区和首像素相位。
        a = np.indices((11, 11)).sum(axis=0) % 2
        layers = [(.97+.01j, 3.), (.9+.02j, 2.5), (.99+.003j, 4.)]
        substrate = 1.3+.01j
        sx, sy = .4, -.25
        x, y = sx*.33/4-np.sin(np.deg2rad(11)), sy*.33/4
        u = np.hypot(x, y)
        rot = np.array([[-y, x], [x, y]])/u
        for depth, height in ((1, .75), (2, -.6), (3, .3)):
            c = dict(self.c, size=22., angle=11., ml_layers=layers, ml_substrate=substrate,
                     defect_depth=depth, defect_height_nm=height, defect_x_nm=2., defect_y_nm=-4.)
            base = np.full((7, 7, 2, 2), .2+.3j)
            field = np.empty((*a.shape, 2, 2), complex)
            thin = np.zeros(a.shape, complex)
            for i, j in np.ndindex(a.shape):
                dy, dx = min(abs(i-3), 11-abs(i-3)), min(abs(j-6), 11-abs(j-6))
                h = height*np.exp(-(dy**2+dx**2)*4/50)
                changed = [(n, d-h*(k == depth)+h*(k == depth+1))
                           for k, (n, d) in enumerate(layers, 1)]
                top = [(1. if a[i, j] else .95+.03j, 60.)]
                r0, r = [_fresnel(top+stack, substrate, u, 13.5) for stack in (layers, changed)]
                field[i, j] = rot.T @ np.diag(r-r0) @ rot
                thin[i, j] = a[i, j]*np.vdot(r0, r)/np.vdot(r0, r0)
            ref = np.fft.ifft2(field, axes=(0, 1))
            orders = np.arange(-3, 4)
            got = apply_defect(c, a, sx, sy, base)
            assert_allclose(got-base, ref[np.ix_(orders, orders)], atol=2e-10, rtol=0)
            assert_allclose(thin_defect(c, a, sx, sy), thin, atol=1e-9, rtol=0)
            self.assertGreater(abs(got-base)[..., 0, 1].max(), 1e-7)

    def test_full_tiled_and_thin_share_the_same_default_stack(self):
        c = dict(self.c, rcwa_method="tiles", rcwa_tile_nm=44., rcwa_overlap=.2)
        thin = thin_defect(c, self.a, 0, 0)
        self.assertGreater(abs(thin.imag).max(), .01)
        self.assertGreater(abs(abs(thin)-1).max(), 1e-4)
        full = rcwa.solve(c, self.a, 0, 0)
        tiled, info = solve_tiles(c, self.a, 0, 0, None, rcwa.solve)
        self.assertGreater(info["total_tiles"], 1)
        for base in (full, tiled):
            h = len(base)//2
            k = np.arange(-h, h+1)
            delta = np.fft.ifft2(thin-1)[np.ix_(k, k)]
            got = apply_defect(c, self.a, 0, 0, base)
            assert_allclose(got-base, delta[..., None, None]*rcwa.clear(c, 0, 0), atol=1e-13)
        a = np.full_like(thin, .2-.3j)
        assert_allclose(thin_defect(c, a, 0, 0), a*thin, atol=1e-14)

    def test_periodic_translation_and_subpixel_average(self):
        a = np.ones((32, 32))
        c = dict(self.c, size=64., defect_x_nm=31., defect_y_nm=-31.)
        q = thin_defect(c, a, 0, 0)
        moved = thin_defect(dict(c, defect_x_nm=33., defect_y_nm=-35.), a, 0, 0)
        assert_allclose(moved, np.roll(q, (-2, 1), axis=(0, 1)), atol=1e-14)
        narrow = dict(self.c, size=64., defect_radius_nm=.2)
        # 峰在像素交点和中心，比较积分复场而非最高像素。
        means = [(thin_defect(dict(narrow, defect_x_nm=d, defect_y_nm=d), a, 0, 0)-1).mean()
                 for d in (0., 1.)]
        self.assertGreater(abs(means[0]), 1e-7)
        assert_allclose(means[0], means[1], rtol=1e-7)
        ref = thin_defect(narrow, np.ones((1024, 1024)), 0, 0)
        assert_allclose(means[0], (ref-1).mean(), rtol=1e-7)

    def test_multiple_bands_and_unresolved_orders(self):
        # 非中心小缺陷跨周期边界，同时跨越多个 y 行带与 x 级次带。
        a = np.ones((133, 133))
        c = dict(self.c, size=128., defect_radius_nm=9., defect_x_nm=-58., defect_y_nm=56.)
        base = np.full((137, 137, 2, 2), .1-.03j)
        delta = apply_defect(c, a, 0, 0, base)-base
        freq = np.arange(-68, 69)
        propagating = np.hypot(freq[:, None], freq)*13.5/(4*128) < 1
        ref = np.fft.ifft2(thin_defect(c, a, 0, 0)-1)[np.ix_(freq, freq)]
        assert_allclose(delta, (ref*propagating)[..., None, None]*rcwa.clear(c, 0, 0), atol=1e-13)
        assert_array_equal(delta[~propagating], 0.)
        # 视场较大时，网格的 Nyquist 先于传播上限到达。
        b = np.ones((16, 16))
        small = apply_defect(c, b, 0, 0, base)-base
        assert_array_equal(small[np.maximum(abs(freq[:, None]), abs(freq)) >= 8], 0.)
        self.assertGreater(abs(small).max(), 1e-5)

    def test_invalid_geometry_and_no_index_contrast(self):
        for bad in (dict(defect_radius_nm=0.), dict(ml_pairs=2), dict(defect_depth=0),
                    dict(defect_depth=1.2), dict(defect_height_nm=5.),
                    dict(defect_height_nm=-3.), dict(ml_layers=[])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                thin_defect(dict(self.c, **bad), self.a, 0, 0)
        c = dict(self.c, ml_layers=[(.96, 3.), (.96, 2.)], defect_depth=1)
        assert_allclose(thin_defect(c, self.a, 0, 0), 1, atol=1e-13)
        with self.assertRaises(ValueError):
            apply_defect(c, self.a, 0, 0, np.ones((6, 6, 2, 2), complex))
