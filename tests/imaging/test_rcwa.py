"""周期吸收层独立回归。python -m unittest -v tests.imaging.test_rcwa"""
import unittest
from unittest.mock import Mock, patch

import numpy as np
from numpy.testing import assert_allclose

from litho.imaging import rcwa
from litho.imaging.multilayer import reflection


class RCWA(unittest.TestCase):
    def setUp(self):
        self.c = dict(size=64., angle=6., mask_axis="x", na=.33, mag=4., wavelength=13.5,
                      rcwa_order=3, rcwa_adaptive=False)
        self.source = (.4, -.2)
        y, x = np.mgrid[:128, :128]
        self.mask = ((x-39)**2 + (y-71)**2 < 30**2) | ((x > 90) & (y < 60))

    def test_uniform_limits_against_tmm(self):
        c = self.c | dict(mask_axis="y", angle=-21., mask_height=43.,
                          ml_layers=[[.98, .01, 12.], [.75, .06, 2.2]],
                          ml_substrate=[1.2, .04])
        k = np.array(self.source)*.33/4
        k[1] -= np.sin(np.deg2rad(-21))
        u = np.linalg.norm(k)
        pp = np.outer(k, k)/u**2
        for value, index in [(1, 1.), (0, .95+.03j)]:
            # 将均匀覆盖层直接并入独立 TMM，包含从吸收体顶面起算的相位。
            layers = [(index, 43.)] + c["ml_layers"]
            rs, rp = reflection(c | dict(ml_layers=layers), u)
            expected = np.zeros((7, 7, 2, 2), complex)
            expected[3, 3] = rs*np.eye(2) + (rp-rs)*pp
            mask = np.full((11, 8), value, complex)
            j = rcwa.solve(c, mask, *self.source)
            self.assertEqual(j.dtype, np.complex128)
            assert_allclose(j, expected, atol=2e-13, rtol=0)
            if value:
                assert_allclose(rcwa.clear(c, *self.source), expected[3, 3], atol=2e-13)
                flat = c | dict(absorber_n=1, absorber_k=0)
                assert_allclose(rcwa.solve(flat, self.mask, *self.source), expected, atol=2e-13)

            # 迫使完整二维模态路径接近均匀极限，避免只检验解析快路径。
            near = np.full((256, 256), value)
            near[0, 0] = 1-value
            self.assertLess(np.max(abs(rcwa.solve(c, near, *self.source)-expected)), 1e-4)

    def test_zero_height_fresnel(self):
        c = dict(mask_height=0., angle=0., ml_layers=[], ml_substrate=1.5, rcwa_order=1)
        j = rcwa.solve(c, self.mask, 0., 0.)
        expected = np.zeros((3, 3, 2, 2), complex)
        expected[1, 1] = -.2*np.eye(2)
        assert_allclose(j, expected, atol=1e-15)

    def test_thin_layer_pixel_phase_and_power_basis(self):
        # 真空背景正入射的一阶散射。投影至出射正交基并带 1/sqrt(q)。
        c = dict(rcwa_order=2, size=13., angle=0., ml_layers=[], ml_substrate=1.)
        mask = self.mask[::2, ::3]
        ny, nx = mask.shape
        my, mx = np.mgrid[-2:3, -2:3]
        k = np.stack([mx, my], axis=-1)*13.5/(4*13)
        q = np.sqrt(1-np.sum(k*k, axis=-1))
        coeff = np.fft.ifft2(1-mask)[my, mx]*np.sinc(mx/nx)*np.sinc(my/ny)
        delta = ((.95+.03j)**2-1)*coeff
        proj = np.eye(2) - k[..., :, None]*k[..., None, :]/(1+q)[..., None, None]
        expected = (.5j*delta/np.sqrt(q))[..., None, None]*proj

        def derivative(d):
            return rcwa.solve(c | dict(mask_height=d*13.5/(2*np.pi)), mask, 0., 0.)/d

        actual = 2*derivative(5e-5)-derivative(1e-4)
        assert_allclose(actual, expected, atol=5e-10, rtol=0)

    def test_translation_and_axis_exchange(self):
        mask = self.mask[:, :117]
        j = rcwa.solve(self.c, mask, *self.source)
        self.assertGreater(np.max(abs(j[..., 0, 1])), 1e-3)
        dy, dx = 13, -17
        my, mx = np.mgrid[-3:4, -3:4]
        phase = np.exp(2j*np.pi*(dy*my/128 + dx*mx/117))
        moved = rcwa.solve(self.c, np.roll(mask, (dy, dx), (0, 1)), *self.source)
        assert_allclose(moved, j*phase[:, :, None, None], atol=2e-12, rtol=0)
        swapped = rcwa.solve(self.c | dict(mask_axis="y"), mask.T, *self.source[::-1])
        assert_allclose(swapped, j.swapaxes(0, 1)[:, :, ::-1, ::-1], atol=2e-12, rtol=0)

    def test_energy_total_reflection_and_loss(self):
        # 所有级次在无损低折射率基底中均倏逝。真空只统计传播级，
        # 两列的 Gram 矩阵也验证相干混合偏振的能量守恒。
        c = self.c | dict(size=12., angle=29., absorber_k=0.,
                          ml_layers=[[1.17, 0., 5.], [.92, 0., 3.]], ml_substrate=.025)
        my, mx = np.mgrid[-3:4, -3:4]
        x, y = np.array(self.source)*.33/4
        step = 13.5/(4*12)
        u = np.hypot(x-np.sin(np.deg2rad(29))+step*mx, y+step*my)
        self.assertGreater(u.min(), .025)
        self.assertGreater(u.max(), 1)

        def power(cfg):
            j = rcwa.solve(cfg, self.mask, *self.source)[u < 1].reshape(-1, 2)
            return j.conj().T @ j

        assert_allclose(power(c), np.eye(2), atol=2e-11, rtol=0)
        lossy = np.linalg.eigvalsh(power(c | dict(absorber_k=.03)))
        self.assertTrue(np.all((lossy > 0) & (lossy < 1)))

    def test_thick_evanescent_and_grazing(self):
        # 一阶恰好掠射，更高阶在如此厚的层中会使增长指数溢出。
        c = self.c | dict(size=13.5/4, angle=0, mask_height=1e5)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            j = rcwa.solve(c, self.mask, 0, 0)
        self.assertTrue(np.isfinite(j).all())
        assert_allclose(j[[2, 4, 3, 3], [3, 3, 2, 4]], 0., atol=1e-14)
        self.assertTrue(0 < np.linalg.norm(j[3, 3]) < 1)

    def test_internal_cutoff_of_unresolved_grating(self):
        # 基频为第 5 级，h=1 的卷积只见均值 ε=.25，内部一级 kz 恰为零。
        c = dict(size=6.75, rcwa_order=1, angle=0., absorber_n=.25, absorber_k=0.)
        mask = np.tile(np.arange(5) < 1, (4, 5))
        expected = rcwa.solve(c | dict(absorber_n=.5), np.zeros_like(mask), 0., 0.)
        with np.errstate(divide="raise", invalid="raise"):
            actual = rcwa.solve(c, mask, 0., 0.)
        assert_allclose(actual, expected, atol=2e-11, rtol=0)

    def test_low_order_convergence(self):
        # 只对这个二维样例检验共同的 ±1 级，锐边不保证逐阶单调收敛。
        common = []
        for h in (3, 5, 7):
            j = rcwa.solve(self.c | dict(rcwa_order=h), self.mask, *self.source)
            self.assertEqual(j.shape, (2*h+1, 2*h+1, 2, 2))
            common.append(j[h-1:h+2, h-1:h+2])
        change = [np.linalg.norm(b-a)/np.linalg.norm(b) for a, b in zip(common, common[1:])]
        self.assertLess(change[1], change[0])
        self.assertLess(change[1], .03)

    def test_stripes_against_dense_2d(self):
        # 显式保留所有二维级次，含倏逝级。斜入射时沿条纹的波矢非零。
        h = 4
        c = self.c | dict(rcwa_order=h, size=12., angle=17.)
        x, y, step, depth = rcwa._geometry(c, *self.source)
        my, mx = np.mgrid[-h:h+1, -h:h+1].reshape(2, -1)
        stripes = np.tile([0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1], (7, 1))
        for axis, mask in enumerate((stripes, stripes.T)):
            with self.subTest(axis=axis):
                eps = rcwa._convolution(mask, .95+.03j, mx, my)
                with rcwa._single_thread():
                    dense = rcwa._pattern(c, eps, x+step*mx, y+step*my, depth, None)
                j = rcwa.solve(c, mask, *self.source)
                self.assertEqual(j.shape, (9, 9, 2, 2))
                assert_allclose(j, dense.reshape(j.shape), atol=2e-11, rtol=0)
                self.assertEqual(np.count_nonzero(np.delete(j, h, axis=axis)), 0)
                self.assertGreater(abs(j[..., 0, 1]).max(), 1e-5)
                self.assertGreater(abs(j[..., 1, 0]).max(), 1e-5)

    def test_order_20_stripes_and_broken_symmetry(self):
        stripes = np.tile([1, 0, 0, 1, 0, 1, 1], (5, 1))
        c = self.c | dict(rcwa_order=20)
        run = rcwa.run_backend

        def reduced(config, dim, operation):
            # 在实际求解前断言，回归时避免误跑耗时的 20 阶二维特征分解。
            self.assertIs(config, c)
            self.assertEqual(dim, 82)
            return run(config, dim, operation)

        for axis, mask in enumerate((stripes, stripes.T)):
            with self.subTest(axis=axis), patch.object(rcwa, "run_backend", reduced):
                j = rcwa.solve(c, mask, *self.source)
                self.assertEqual(j.shape, (41, 41, 2, 2))
                self.assertEqual(j.dtype, np.complex128)
                self.assertTrue(np.isfinite(j).all())
                line = np.take(j, 20, axis=axis)
                self.assertGreater(abs(line[[0, -1]]).max(), 1e-8)

        # 一个像素破坏平移对称，回到完整的二维问题。8 阶在旧上限之外。
        stripes[2, 1] = 1
        with patch.object(rcwa, "run_backend", wraps=run) as backend:
            j = rcwa.solve(self.c | dict(rcwa_order=8), stripes, *self.source)
        backend.assert_called_once()
        self.assertEqual(backend.call_args.args[1], 2*17**2)
        self.assertGreater(abs(j[9, 9]).max(), 1e-6)

    def test_backend_operators_and_retry(self):
        # eig 允许覆盖输入，后端重试必须能从原始卷积重新求解。
        c = self.c | dict(rcwa_order=2)
        spy = rcwa.run_backend(c, 50, lambda alg: Mock(wraps=alg))

        def retry(config, dim, operation):
            first = operation(spy)
            self.assertEqual([call.args[0].shape for call in spy.solve.call_args_list],
                             [(25, 25), (50, 50), (50, 50)])
            spy.eig.assert_called_once()
            self.assertEqual(spy.eig.call_args.args[0].shape, (50, 50))
            self.assertEqual(sum(call.args[1].shape == (50, 50)
                                 for call in spy.gemm.call_args_list), 3)
            second = operation(spy)
            assert_allclose(first, second, atol=2e-12, rtol=0)
            return second

        with patch.object(rcwa, "run_backend", retry):
            rcwa.solve(c, self.mask, *self.source)

    def test_cancel_before_eig(self):
        spy = rcwa.run_backend(self.c, 98, lambda alg: Mock(wraps=alg))
        with patch.object(rcwa, "run_backend", lambda c, dim, op: op(spy)):
            with self.assertRaises(InterruptedError):
                rcwa.solve(self.c, self.mask, *self.source, cancel=lambda: spy.gemm.called)
        spy.eig.assert_not_called()

    def test_cancel_and_restore_threads(self):
        ctl = rcwa._BLAS
        before = ctl[0]() if ctl else None
        calls = []

        def cancel():
            calls.append(ctl[0]() if ctl else None)
            return len(calls) == 5

        with self.assertRaises(InterruptedError):
            rcwa.solve(self.c, self.mask, *self.source, cancel=cancel)
        if ctl:
            self.assertEqual(calls[-1], 1)
            self.assertEqual(ctl[0](), before)

    def test_validation(self):
        for mask in ([], [1], [[]], [[.5]], [[np.nan]], [[1j]], [[2]]):
            with self.assertRaises(ValueError):
                rcwa.solve(self.c, mask, *self.source)
        for change in ([dict(rcwa_order=h) for h in (0, 21, 1.5, True)] +
                       [dict(mask_axis="z"), dict(absorber_k=-.1), dict(absorber_n=0),
                        dict(mask_height=-1), dict(angle=90), dict(mag=0), dict(size=np.nan)]):
            with self.assertRaises(ValueError):
                rcwa.solve(self.c | change, self.mask, *self.source)
        with self.assertRaises(ValueError):
            rcwa.clear(self.c, 20., 0.)
