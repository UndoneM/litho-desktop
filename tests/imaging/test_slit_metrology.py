import unittest

import numpy as np

from litho.imaging.slit_metrology import best_focus, make_reference, offset_nm, sharpness


def _spot(x, y):
    return np.exp(-.5 * ((x / 3)**2 + ((y - .65*x) / 4)**2))


class OffsetTests(unittest.TestCase):
    def test_zero_drift_and_reference_reuse(self):
        y, x = np.indices((64, 64))
        a = _spot(x - 25, y - 32)
        original = a.copy()
        ref = make_reference(a, 128.)
        np.testing.assert_array_equal(offset_nm(ref, a), [0., 0.])
        np.testing.assert_array_equal(a, original)
        a.fill(0)
        for dy, dx in ((3, -5), (-9, 4), (35, -34)):
            moved = np.roll(original, (dy, dx), (0, 1))
            moved.setflags(write=False)
            expected = ((np.array([dx, dy]) + 32) % 64 - 32) * 2.
            np.testing.assert_allclose(offset_nm(ref, moved), expected, atol=1e-8)

    def test_finite_pattern_gain_background_and_xy_coupling(self):
        y, x = np.indices((95, 95)) - 47
        ref = make_reference(_spot(x, y), 47.5)
        for dx, dy in ((.031, -.008), (-2.49, 3.48), (4.12, .5)):
            moved = 2.4 * _spot(x-dx, y-dy) + .17
            np.testing.assert_allclose(offset_nm(ref, moved), np.array([dx, dy]) * .5,
                                       atol=1e-7)

    def test_axis_stripes_and_coating_like_y_drift(self):
        y, x = np.indices((96, 96))
        for coord, expected in ((y, [np.nan, -.36]), (x, [-.36, np.nan])):
            def stripes(shift):
                return 1. + .6*np.sin(2*np.pi*(coord-shift)/12)
            ref = make_reference(stripes(0), 192.)
            np.testing.assert_allclose(offset_nm(ref, stripes(-.18)), expected, atol=1e-8)
            np.testing.assert_allclose(offset_nm(ref, stripes(11.82)), expected, atol=1e-8)

    def test_diagonal_stripes_dark_uniform_and_disjoint_spectra(self):
        y, x = np.indices((64, 64)) * (2*np.pi/64)
        diagonal = 1 + np.cos(3*x - 4*y)
        valid = 2 + np.cos(x) + np.sin(y)
        ref = make_reference(valid, 64)
        for a in (np.zeros_like(x), np.ones_like(x), np.full_like(x, np.nan),
                  np.full_like(x, np.inf), diagonal):
            self.assertTrue(np.isnan(offset_nm(make_reference(a, 64), a)).all())
            self.assertTrue(np.isnan(offset_nm(ref, a)).all())
            self.assertTrue(np.isnan(offset_nm(make_reference(a, 64), valid)).all())
        np.testing.assert_allclose(offset_nm(ref, 1 + np.sin(y-.3)),
                                   [np.nan, .3*64/(2*np.pi)], atol=1e-8)

    def test_nyquist_only_has_no_subpixel_phase(self):
        a = np.broadcast_to(np.arange(126) % 2, (126, 126))
        self.assertTrue(np.isnan(offset_nm(make_reference(a, 126), a)).all())

    def test_large_low_frequency_diagonal_is_still_one_dimensional(self):
        # 覆盖大图的单精度半谱路径。低频斜条纹不能因高频舍入噪声变得可辨。
        n = 2048
        phase = np.arange(n) * (2*np.pi/n)
        a = np.add.outer(phase, phase)
        np.cos(a, out=a)
        a *= .7
        a += 1.
        ref = make_reference(a, n)
        self.assertTrue(np.isnan(offset_nm(ref, a)).all())

    def test_periodic_noninteger_pitch_nearest_peak(self):
        y, x = np.indices((128, 128))
        def lattice(dx, dy):
            return 2 + np.cos(2*np.pi*5*(x-dx)/128) + .4*np.sin(2*np.pi*7*(y-dy)/128)
        ref = make_reference(lattice(0, 0), 128.)
        # 远处等价峰更接近采样点，不能直接选离散最大值。
        np.testing.assert_allclose(offset_nm(ref, lattice(.39, -2.34)), [.39, -2.34],
                                   atol=1e-8)

    def test_half_pixel_shift_broadband_and_fine_pitch(self):
        n = 64
        rng = np.random.default_rng(225)
        y, x = np.indices((n, n)) * (2*np.pi/n)
        # 用多个解析谐波叠加宽频图，不调用计量模块的插值代码。
        waves = rng.integers(-30, 31, size=(60, 2))
        def broadband(u, v):
            return 60 + sum(np.cos(i*u + j*v) for i, j in waves)
        def fine(u, v):
            return 2 + np.cos(29*u) + .7*np.sin(21*v)
        for pattern in (broadband, fine):
            ref = make_reference(pattern(x, y), n)
            moved = pattern(x-np.pi/n, y+np.pi/n)
            np.testing.assert_allclose(offset_nm(ref, moved), [.5, -.5], atol=1e-8)

    def test_deformation_and_asymmetric_intensity_change(self):
        y, x = np.indices((128, 128)) - 64
        def pair(dx, dy, separation, gain):
            return (_spot(x-dx-separation, y-dy) +
                    gain * _spot(x-dx+separation, y-dy))
        ref = make_reference(pair(0, 0, 24, 1.), 128.)
        # 两个有限图形等量反向形变；改变亮度时，光强重心会明显偏移。
        np.testing.assert_allclose(offset_nm(ref, pair(.27, -.34, 24.65, 1.)),
                                   [.27, -.34], atol=1e-7)
        np.testing.assert_allclose(offset_nm(ref, pair(.27, -.34, 24, .7)),
                                   [.27, -.34], atol=1e-7)

    def test_invalid_grid(self):
        for a in (np.empty((0, 0)), np.zeros(4), np.zeros((3, 4))):
            with self.assertRaises(ValueError):
                make_reference(a, 64)
        for size in (0, -2, np.nan, np.inf):
            with self.assertRaises(ValueError):
                make_reference(np.eye(8), size)
        with self.assertRaises(ValueError):
            offset_nm(make_reference(np.eye(8), 10), np.eye(7))


class FocusTests(unittest.TestCase):
    def test_periodic_normalized_energy_across_blocks(self):
        a = np.random.default_rng(225).integers(0, 200, (137, 137), dtype=np.uint8)
        b = a.astype(float)
        expected = sum(np.sum((b - np.roll(b, 1, axis))**2) for axis in (0, 1)) / np.sum(b*b)
        self.assertAlmostEqual(sharpness(a), expected)
        self.assertAlmostEqual(sharpness(np.roll(3.7*b, 17, 0)), expected)
        self.assertEqual(sharpness(np.ones_like(a)), 0.)
        self.assertTrue(np.isnan(sharpness(np.zeros_like(a))))
        b[10, 5] = np.nan
        self.assertTrue(np.isnan(sharpness(b)))

    def test_blur_and_through_focus(self):
        y, x = np.indices((64, 64)) - 32
        z = np.arange(-12., 13., 2.)
        widths = 1 + .01*(z-2)**2
        scores = [sharpness(_spot(x/w, y/w)) for w in widths]
        self.assertGreater(scores[7], scores[0])
        self.assertAlmostEqual(best_focus(z, scores)[0], 2.)

    def test_quadratic_peak_nonuniform_unsorted(self):
        z = np.array([5., -10., -2., 17., 0.])
        for scale in (1., 1e-14):
            peak, state = best_focus(z, scale * (400. - (z-1.25)**2))
            self.assertAlmostEqual(peak, 1.25)
            self.assertIn("插值", state)

    def test_invalid_and_boundary_never_extrapolate(self):
        for scores in ([1., 2., 3.], [3., 2., 1.]):
            peak, state = best_focus([-2, 0, 2], scores)
            self.assertTrue(np.isnan(peak))
            self.assertIn("边界", state)
        for z, scores in (([], []), ([0, 1], [1, 2]), ([1, 2, 3], [1, 2]),
                          ([1, 2, 2], [1, 2, 1]), ([1, 2, np.inf], [1, 2, 1]),
                          ([1, 2, 3], [1, np.nan, 1]), ([1, 2, 3], [1, 1, 1]),
                          ([1, 2, 3, 4], [1, 2, 2, 1]), (range(5), [1, 2, 1, 2, 1])):
            peak, state = best_focus(z, scores)
            self.assertTrue(np.isnan(peak))
            self.assertTrue(state)
