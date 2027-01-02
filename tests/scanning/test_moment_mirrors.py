"""动态调镜逐点目标。独立参考使用物理波前和逐通道 np.interp。"""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from litho.scanning import etc_optics, moment_mirrors as mm, scan


NA = .4
K = 4*np.sqrt(3)/NA**2
POS = np.array([-.8, 0., .8])
DRIFT = np.array([.8, -.3])


def optics(scheme="4", **kwargs):
    g = np.zeros((5, 13, 64, 46))
    # 刚体两列及 DM 一列，混合横向和轴向响应，保留无照明的中间 X 列。
    for j, k in enumerate([2, 16, 39]):
        g[..., 1, k] = .03*(j-1)
        g[..., 2, k] = .02*(j+1)
        g[..., 3, k] = (.05+.03*j)*np.arange(-2, 3)[:, None]+np.arange(13)*.01
    c = dict(na=NA, drift_x=DRIFT[0], drift_y=DRIFT[1],
             coeff=.06*np.eye(64)[1]-.02*np.eye(64)[3])
    p = dict(scheme=scheme, objective_matrix=dict(units="normalized", values=g), **kwargs)
    return etc_optics.prepare(c, p, [-12., 0., 12.], POS, [1., 1., 1.])


def objective(etc, commands, column, u, residual, weights, a, b):
    """按物理轴插值，成对差求方差，不使用生产代码的均值梯度和插值阵。"""
    result = 0.
    grid = np.linspace(0., 1., len(commands))
    for i, x in enumerate(column):
        w = weights if weights.ndim == 1 else weights[i]
        values = []
        for s in np.flatnonzero(w):
            q = [np.interp(u[i, s], grid, signal) for signal in commands.T]
            wave = etc.sensitivity[x, s] @ q
            xy = (etc.wave[x, s, 1:3]+wave[1:3])*2/NA+POS[s]*DRIFT
            result += 8*w[s]*(xy @ xy)
            values.append((w[s], residual[i, s]+K*wave[3]))
        result += a*sum(wi*fi for wi, fi in values)**2
        result += b*sum(wi*wj*(fi-fj)**2 for k, (wi, fi) in enumerate(values)
                        for wj, fj in values[:k])
    active = commands[:, etc.cols]
    return result/len(column) + np.sum(etc.reg*(
        (active**2).sum(axis=0)+(np.diff(active, axis=0)**2).sum(axis=0)))/(len(grid)-1)


class MomentMirrors(unittest.TestCase):
    def setUp(self):
        self.etc = optics()
        self.col = np.array([2, 0, 2, 0])
        self.u = np.array([[.02, .26, .46], [.93, .42, .3], [.6, .45, .38], [0., .2, 1.]])
        self.r = np.array([[-4., 1., 3.], [2., -7., 5.], [8., -4., 6.], [1., 2., 3.]])
        self.w = np.array([[.7, .1, .2], [0., .25, .75], [0., 1., 0.], [.6, .1, .3]])
        self.zero = np.zeros((7, 46))

    def test_gradient_and_curvature(self):
        rng = np.random.default_rng(226)
        etc = self.etc
        q = rng.normal(size=(7, etc.dim))*.03
        d = rng.normal(size=q.shape)
        assert_array_equal(etc.cols, [2, 16, 39])
        for a, b in [(1., 0.), (0., 3.), (.7, 2.), (0., 0.)]:
            field = mm._Field(etc, len(q), self.col, self.u, self.r, self.w, a, b, None)

            def loss(x):
                cmd = self.zero.copy()
                cmd[:, etc.cols] = x
                return objective(etc, cmd, self.col, self.u, self.r, self.w, a, b)

            eps = 1.e-5
            fd = np.empty_like(q)
            for i in np.ndindex(q.shape):
                h = np.zeros_like(q)
                h[i] = eps
                fd[i] = (loss(q+h)-loss(q-h))/(2*eps)
            g = field.gradient(q)
            assert_allclose(g, fd, atol=3.e-9, rtol=1.e-8)
            hd = field.gradient(d, hessian=True)
            assert_allclose(loss(q+d)-loss(q), np.sum(d*(g+.5*hd)), atol=1.e-11, rtol=1.e-12)

    def test_feasibility_and_descent(self):
        for scheme in ("3", "4"):
            etc = optics(scheme, mirror_gain=.04, mirror_stroke=20., mirror_rate=30., dm_rate=3.)
            dt = 2.
            q = self.zero.copy()
            q[1:-1, etc.cols] = np.array([1., 2., 3., 2., 1.])[:, None]*etc.speed*dt/1000
            q[:, etc.cols] = np.clip(q[:, etc.cols], etc.lo, etc.hi)
            before = q.copy()
            for a, b in [(1., 1.), (1., 5.), (0., 1.), (1., 0.)]:
                args = self.col, self.u, self.r, self.w
                out = mm.refine(etc, q, *args, dt, a, b, None)
                self.assertLess(objective(etc, out, *args, a, b), objective(etc, q, *args, a, b))
                assert_array_equal(q, before)
                self.assertFalse(np.shares_memory(out, q))
                self.assertEqual(out.shape, q.shape)
                assert_array_equal(out[[0, -1]], 0.)
                assert_array_equal(np.delete(out, etc.cols, axis=1), 0.)
                self.assertTrue(np.all(abs(out[:, :30]+etc.static) <= .04+1.e-13))
                self.assertTrue(np.all(abs(out[:, :30]) <= .008+1.e-13))
                self.assertTrue(np.all(abs(out[:, 30:]) <= 1.+1.e-13))
                self.assertTrue(np.all(abs(np.diff(out[:, etc.cols], axis=0))
                                       <= etc.speed*dt/1000+1.e-13))

    def test_original_commands_at_static_limit(self):
        c = dict(na=NA, drift_x=DRIFT[0], drift_y=DRIFT[1],
                 coeff=.06*np.eye(64)[1]-.02*np.eye(64)[3])
        path = np.arange(13.)[:, None]
        col = np.array([0, 1, 2, 1])
        w = np.array([.2, .1, .7])
        args = col, self.u, self.r, w
        for scheme in ("3", "4"):
            p = dict(scheme=scheme, mirror_gain=.02, mirror_rate=100., mirror_stroke=100.)
            etc = etc_optics.prepare(c, p, [-12., 0., 12.], POS, w)
            self.assertAlmostEqual(abs(etc.static).max(), .02)
            q = scan._dispatch(etc, self.r, col, self.u, path, w, None)
            out = mm.refine(etc, q, *args, 1., 1., 4.)
            self.assertLess(objective(etc, out, *args, 1., 4.), objective(etc, q, *args, 1., 4.))
            self.assertLessEqual(abs(out[:, :30]+etc.static).max(), .02+1.e-13)
            self.assertLessEqual(abs(np.diff(out[:, :30], axis=0)).max(), .002+1.e-13)
            self.assertLessEqual(abs(np.diff(out[:, 30:], axis=0)).max(), .03+1.e-13)
            self.assertEqual(out[:, 30:].any(), scheme == "4")
            assert_array_equal(out[[0, -1]], 0.)

    def test_two_sample_solution_and_large_offset(self):
        # 第二个样本作用在唯一内节点，焦移为 -2q。解析目标为
        # a(1-q)^2 + b q^2 + 1.5 reg q^2。首样本始终处于零位。
        g = np.zeros((64, 30))
        g[3, 0] = -2/K
        etc = etc_optics.prepare(dict(na=NA), dict(scheme="3", mirror_reg=.2,
            objective_matrix=dict(units="normalized", values=g)), [0.], [-.5, .5], [.5, .5])
        for a, b in [(1., 1.), (1., 4.), (1., 0.), (0., 1.)]:
            out = mm.refine(etc, self.zero[:3], [0], [[0., .5]], [[1., 1.]],
                            [.5, .5], 100., a, b, None)
            self.assertAlmostEqual(out[1, 0], a/(a+b+.3), places=12)
        # 纯 MSD 对公共离焦不敏感。
        for offset in (0., 1.e12):
            out = mm.refine(etc, self.zero[:3], [0], [[0., .5]], [[offset, offset+2]],
                            [.5, .5], 100., 0., 1., None)
            self.assertAlmostEqual(out[1, 0], 1/1.3, places=12)

    def test_shared_weights_dark_points_and_reversal(self):
        w = np.array([.25, 0., .75])
        u, r = self.u.copy(), self.r.copy()
        r[:, 1] = u[:, 1] = np.nan
        args = (self.etc, self.zero, self.col)
        out = mm.refine(*args, u, r, w, 1., 1., 4.)
        self.assertGreater(abs(out).max(), 0.)
        reverse = mm.refine(*args, 1-u, r, np.tile(w, (len(r), 1)), 1., 1., 4.)
        assert_allclose(out, reverse[::-1], atol=1.e-12)
        # 穿过分块边界，检查正则与过缝点均值不会随点数倍增。
        repeated = mm.refine(self.etc, self.zero, np.tile(self.col, 700),
                             np.tile(u, (700, 1)), np.tile(r, (700, 1)), w, 1., 1., 4.)
        assert_allclose(out, repeated, atol=1.e-12)

    def test_single_sample_and_xy_only(self):
        g = np.zeros((64, 46))
        g[3, 30], g[1, 31] = 1./K, NA/2
        etc = etc_optics.prepare(dict(na=NA, drift_x=1.), dict(scheme="4",
            objective_matrix=dict(units="normalized", values=g)), [0.], [.5], [1.])
        out = mm.refine(etc, self.zero[:3], [0], [[.5]], [[10.]], [1.], 100., 0., 4.)
        self.assertEqual(out[1, 30], 0.)
        self.assertAlmostEqual(out[1, 31], -4/(8+1.5*.4), places=12)

    def test_no_points_disabled_and_cancel(self):
        z = self.zero
        empty = mm.refine(self.etc, z, [], self.u[:0], self.r[:0], self.w[:0], 1., 1., 1.)
        assert_array_equal(empty, z)
        for etc, q in [(optics("2"), z), (optics(mirror_rate=0., dm_rate=0.), z),
                       (self.etc, z[:2])]:
            assert_array_equal(mm.refine(etc, q, self.col, self.u, self.r, self.w, 1., 1., 1.), q)
        for n in [0, 3]:
            with self.assertRaises(InterruptedError):
                mm.refine(self.etc, z, self.col, self.u, self.r, self.w, 1., 1., 1.,
                          iter([False]*n+[True]).__next__)

    def test_invalid_input(self):
        args = [self.etc, self.zero, self.col, self.u, self.r, self.w, 1., 1., 1.]
        for i, val in [(1, self.zero[:, :30]), (2, [-1, 0, 1, 2]), (2, [0, 3, 1, 2]),
                       (3, self.u[:, :2]), (4, self.r*np.nan), (5, [0., 0., 0.]),
                       (5, [1., -1., 1.]), (6, 0.), (7, -1.), (8, np.inf)]:
            with self.subTest(index=i), self.assertRaises(ValueError):
                mm.refine(*args[:i], val, *args[i+1:])


if __name__ == "__main__":
    unittest.main()
