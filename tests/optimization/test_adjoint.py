"""独立用 Optics.image 和 resist.develop 复算损失并做中心差分。"""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from litho.imaging import optics, resist
from litho.optimization import adjoint


def _reference(c, mask, goal, roi=np.s_[:, :]):
    engine = optics.Optics(c, mask)
    f, df = c.get("focus", 0), c.get("opt_df", 0)
    d, de = c.get("dose", 40), c.get("opt_de", 0)
    errors = []
    for z in sorted({f, f-df, f+df}):
        image = engine.image(z)
        for dose in sorted({d, d*(1-de), d*(1+de)}):
            soft = resist.develop(c, image, dose)["resist"]
            errors.append(np.mean((soft[roi]-goal[roi])**2))
    return np.mean(errors)


class Adjoint(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(6262)
        self.mask = self.rng.uniform(.15, .85, (37, 37))
        self.target = np.zeros_like(self.mask)
        self.target[3:29, 6:13] = .5
        self.target[19:28, 17:35] = 1.
        self.target[0] = .499
        self.c = dict(n=37, size=121., mask3d_on=False, focus=21., dose=41.,
                      scan_count=3, profile="custom", weights=[1, 0, 3],
                      coeff=[0, .6, .1, -.4]+[0]*60,
                      field_coeff=[[0]*64, [0]*7+[.32]+[0]*56],
                      drift_x=14., drift_y=-5., scan_tilt=9.,
                      source="custom", source_points=[[-.7, .12, 2], [0, 0, 0], [.3, .52, .5]],
                      polarization="unpolarized", jitter=1.3, contrast=4.5,
                      flare=.11, oob=.09, pupil_map=[[.7, 1.], [1., .8]])

    def check_derivative(self, c, mask, target, directions, roi=np.s_[:, :]):
        goal = target >= .5
        loss, grad = adjoint.loss_gradient(c, mask, target)
        self.assertIsInstance(loss, float)
        self.assertEqual(grad.shape, mask.shape)
        self.assertTrue(np.isrealobj(grad) and np.isfinite(grad).all())
        self.assertAlmostEqual(loss, _reference(c, mask, goal, roi), places=13)
        eps = 1e-5
        for direction in directions:
            plus = _reference(c, mask + eps*direction, goal, roi)
            minus = _reference(c, mask - eps*direction, goal, roi)
            fd = (plus-minus)/(2*eps)
            np.testing.assert_allclose(np.sum(grad*direction), fd, rtol=2e-6, atol=2e-10)
        return loss, grad

    def test_window_weighted_source_scan_and_polarizations(self):
        direction = self.rng.normal(size=self.mask.shape)
        for pol in ("scalar", "x", "y", "unpolarized"):
            with self.subTest(polarization=pol):
                c = dict(self.c, polarization=pol, opt_df=20., opt_de=.12, blur=3.)
                self.check_derivative(c, self.mask, self.target, [direction])

    def test_every_pixel_near_sampling_limit(self):
        # 4F = 8.8，奇数网格上只有最外一对级次与 Nyquist 相邻。
        c = dict(n=9, size=90., mask3d_on=False, source="custom",
                 source_points=[[-.37, .25, 3], [.7, 0., 1]], polarization="x",
                 focus=-18., blur=5.)
        rng = np.random.default_rng(321)
        mask = rng.uniform(.2, .8, (9, 9))
        goal = rng.random((9, 9)) > .5
        self.check_derivative(c, mask, goal, np.eye(mask.size).reshape(-1, 9, 9))

    def test_padded_fft_and_coating(self):
        # 通带宽 13，Optics 的小网格会用 next_fast_len 补零。
        c = dict(self.c, size=131., tmm_on=True, ml_pairs=8)
        self.check_derivative(c, self.mask, self.target, [self.rng.normal(size=self.mask.shape)])

    def test_complex_jones_and_roi(self):
        table = self.rng.normal(size=(2, 3, 2, 2, 2))
        c = dict(self.c, jones_on=True, jones_map=table, pattern="HV", target="V",
                 source_jones=[[[1., 0.], [0., .8]], [[.1, .2], [.9, 0.]]])
        self.check_derivative(c, self.mask, self.target, [self.rng.normal(size=self.mask.shape)],
                              np.s_[:, 18:])

    def test_zero_orders_and_periodic_edges(self):
        # 常量掩模除直流外的频谱均为零，但非均匀目标对这些级次仍有导数。
        mask = np.full((32, 32), .5)
        c = dict(n=32, size=144., source="point", mask3d_on=False, blur=0.)
        directions = []
        for pixel in ((0, 0), (-1, 0), (0, -1), (17, 11)):
            unit = np.zeros_like(mask)
            unit[pixel] = 1
            directions.append(unit)
        _, g = self.check_derivative(c, mask, self.target[:32, :32], directions)
        self.assertGreater(np.ptp(g), 1e-4)

    def test_wide_diffusion_and_descent(self):
        for blur in (28., 1100.):
            with self.subTest(blur=blur):
                c = dict(self.c, blur=blur)
                loss, g = self.check_derivative(c, self.mask, self.target,
                                                [self.rng.normal(size=self.mask.shape)])
                trial = np.clip(self.mask - .15*g, 0., 1.)
                self.assertLess(adjoint.loss_gradient(c, trial, self.target)[0], loss)

    def test_dark_clear_and_threshold(self):
        c = dict(n=16, size=40., source="point", dose=12., threshold=12., contrast=8.)
        dark = np.zeros((16, 16))
        clear = np.ones_like(dark)
        with np.errstate(invalid="raise", divide="raise"):
            loss, g = adjoint.loss_gradient(c, dark, clear)
            self.assertEqual(loss, 1.)
            np.testing.assert_array_equal(g, 0.)
            loss, g = adjoint.loss_gradient(c, clear, dark)
            self.assertEqual(loss, .25)
            # R=1/2，沿全亮振幅方向 d(R²)/da = gamma/2。
            np.testing.assert_allclose(g, 4./clear.size, rtol=1e-13)
            loss, g = adjoint.loss_gradient(dict(c, dose=0.), clear, clear)
            self.assertEqual(loss, 1.)
            np.testing.assert_array_equal(g, 0.)

    def test_thin_deterministic_surrogate_and_immutable_inputs(self):
        c = dict(self.c, em_on=True, mask3d_on=True, stochastic_on=True, resist_on=False)
        before = deepcopy(c)
        mask, target = self.mask.copy(), self.target.copy()
        # 灰度掩模不可送给 RCWA。关闭胶时仍应以无扩散软阈值产生搜索方向。
        loss, grad = adjoint.loss_gradient(c, mask, target)
        self.assertEqual(c, before)
        np.testing.assert_array_equal(mask, self.mask)
        np.testing.assert_array_equal(target, self.target)
        expected = dict(self.c, blur=0.)
        ref_loss, ref_grad = adjoint.loss_gradient(expected, mask, target >= .5)
        self.assertAlmostEqual(loss, _reference(expected, mask, target >= .5), places=13)
        self.assertEqual(loss, ref_loss)
        np.testing.assert_array_equal(grad, ref_grad)
        self.assertGreater(np.linalg.norm(grad), 0.)

    def test_source_points_and_weight_scale(self):
        c = dict(self.c)
        del c["source"]
        points = np.array(c["source_points"])
        points[:, 2] *= 7
        a, g = adjoint.loss_gradient(self.c, self.mask, self.target)
        b, h = adjoint.loss_gradient(dict(c, source_points=points), self.mask, self.target)
        self.assertAlmostEqual(a, b, places=14)
        np.testing.assert_allclose(g, h, atol=1e-15)

    def test_validation(self):
        for invalid in (self.mask[:-1], self.mask.astype(complex), self.mask+1,
                        -self.mask, self.mask*np.nan, self.mask[:-1, :-1]):
            with self.assertRaises(ValueError):
                adjoint.loss_gradient(self.c, invalid, self.target)
            with self.assertRaises(ValueError):
                adjoint.loss_gradient(self.c, self.mask, invalid)
        for options in (dict(n=36), dict(size=1e4), dict(opt_df=-1), dict(opt_de=1),
                        dict(dose=-1), dict(contrast=0), dict(focus=np.nan),
                        dict(weights=[0]*3), dict(source_points=[[0, 0, 0]])):
            with self.subTest(options=options), self.assertRaises(ValueError):
                adjoint.loss_gradient(dict(self.c, **options), self.mask, self.target)

    def test_cancel_before_and_during_reverse(self):
        with self.assertRaises(InterruptedError):
            adjoint.loss_gradient(self.c, self.mask, self.target, lambda: True)
        # 此模块的 FFT 在反向传播才调用。
        with patch.object(adjoint, "fft2", wraps=adjoint.fft2) as transform:
            with self.assertRaises(InterruptedError):
                adjoint.loss_gradient(self.c, self.mask, self.target,
                                      lambda: transform.call_count >= 3)
            self.assertEqual(transform.call_count, 3)
