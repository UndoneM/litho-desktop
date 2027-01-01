"""ETC 内核独立数值与约束检查。"""
import unittest

import numpy as np
from numpy.testing import assert_allclose as close

from litho.scanning.etc_optics import prepare


X = np.arange(-12., 13., 2.)
Y = np.linspace(-.8, .8, 5)
K = 4*np.sqrt(3)/.33**2


class EtcTests(unittest.TestCase):
    def test_web_reference(self):
        # 网页首次 build18，及相同输入执行 lens91(gain=10) 的输出。
        a = prepare({}, dict(scheme='4'), X, Y, np.ones(5))
        g = a.sensitivity
        self.assertEqual(g.shape, (13, 5, 64, 46))
        close([g[0, 0, 1, 0], g[6, 2, 3, 15], g[-1, -1, 63, 29]],
              [-.1602947101651535, .048082546437728205, -.003718588866168745],
              atol=2e-15, rtol=0)
        close(g[:, :, 0], 0)
        close(np.delete(g[..., 30:], 3, axis=2), 0)
        close(g[0, 0, 3, 30], .15*np.exp(-((1/13)**2+.2**2)/.36))
        a = prepare(dict(coeff=.1*np.sin(np.arange(64))), dict(scheme='2'),
                    X, [-.6, 0, .9], [1, 2, 3])
        close(a.static[[0, 1, 2, 3, 4, 29]]*[100, 100, 50, 2, 2, 5],
              [-5.18112083267, -8.66688118762, 4.21244249648, .09254991519,
               -.22039736855, 1.15970133147], rtol=0, atol=2e-8)
        rms = np.sqrt(np.sum((a.wave[..., 1:]**2).sum(axis=2) @ [1, 2, 3])/78)
        close(rms, .4975676450886924, rtol=0, atol=1e-10)
        close(a.sensitivity[:, 0, :, :30], g[:, :2, :, :30].mean(axis=1), atol=1e-15)
        close(a.sensitivity[:, 2, :, :30], g[:, -1, :, :30], atol=1e-15)
        r = np.ones((5, 13, 3))
        close(a.solve(r, r, 1.), 0)

    def test_same_static_grid_and_field_interpolation(self):
        arc = np.zeros((2, 13, 64))
        arc[:, :, 4] = X
        arc[1, :, 4] += 2
        c = dict(coeff=2*np.eye(64)[0], field_coeff=np.eye(64)[1:3],
                 arc_delta=arc, scan_count=2)
        x = np.linspace(-12, 12, 17)
        a, b = [prepare(c, dict(scheme=s), grid, Y, [0, 1, 2, 3, 4])
                for s, grid in [('2', X), ('4', x)]]
        close(a.static, b.static, atol=1e-13)
        close(a.wave[::3], b.wave[::4], atol=1e-13)
        base = b.wave-b.sensitivity[..., :30] @ b.static
        close(base[..., 0], 2)
        close(base[:, 2, 1:3], .5)
        close(base[:, 2, 4], x+1)
        close(base[:, 0, 4], x)
        close(base[:, -1, 4], x+2)
        off = prepare(dict(c, aberration_on=False), dict(scheme='3'), x, Y, np.ones(5))
        close(off.wave, 0)
        close(off.static, 0)

    def test_focus_sign_and_motion(self):
        for scheme, gain in [('3', 10.), ('4', 10.), ('4', 0.)]:
            with self.subTest(scheme=scheme, gain=gain):
                a = prepare({}, dict(scheme=scheme, mirror_gain=gain), X, Y, np.ones(5))
                r = np.broadcast_to(X[:, None], (151, 13, 5))
                q = a.solve(r, np.ones_like(r), .66)
                self.assertEqual(q.shape, (151, 46))
                close(q[[0, -1]], 0)
                speed = np.repeat([gain*2, 30], [30, 16])*.00066
                self.assertTrue((abs(np.diff(q, axis=0)) <= speed+1e-13).all())
                self.assertTrue((abs(q[:, :30]) <= gain*.1).all())
                self.assertLessEqual(abs(q[:, 30:]).max(), 1)
                self.assertEqual(q[:, 30:].any(), scheme == '4')
                self.assertEqual(q[:, :30].any(), gain > 0)
                dz = K*np.einsum('xsk,tk->txs', a.sensitivity[:, :, 3], q)
                self.assertLess(np.linalg.norm(r+dz), .55*np.linalg.norm(r))
                if gain:
                    self.assertTrue((a.sensitivity[:, :, 4:] @ q[70]).any())

    def test_xy_and_total_travel(self):
        for k in (1, 2):
            a = prepare(dict(coeff=np.eye(64)[k]*.2),
                        dict(scheme='3', mirror_gain=.02), X, [0], [1])
            r = np.zeros((61, 13, 1))
            q = a.solve(r, np.ones_like(r), 1.)
            self.assertLessEqual(abs(q[:, :30]+a.static).max(), .02+1e-14)
            xy = a.wave[..., 1:3]
            self.assertLess(np.linalg.norm(xy+a.sensitivity[..., 1:3, :] @ q[30]),
                            np.linalg.norm(xy))

    def test_dark_and_cancel(self):
        a = prepare({}, dict(scheme='4'), X, Y, np.ones(5))
        w = np.zeros((9, 13, 5))
        r = np.full_like(w, np.nan)
        close(a.solve(r, w, 1.), 0)
        w[:, 3, 2] = 1.
        with self.assertRaises(ValueError):
            a.solve(r, w, 1.)
        r[:, 3, 2] = 1.
        q = a.solve(r, w, 1.)
        self.assertLess(a.sensitivity[3, 2, 3] @ q[4], 0)
        close(q, a.solve(r, w*3, 1.))
        with self.assertRaises(InterruptedError):
            a.solve(r, w, 1., cancel=iter([False, False, True]).__next__)

    def test_scan_reuses_plan(self):
        import litho.scanning.scan as scan
        c = dict(scan12c=dict(scheme='4', extent='single', surface='poly'),
                 scan_tilt=5., coeff=.1*np.sin(np.arange(64)))
        plan = scan.run(c)
        exposure = scan.run(c, grid='exposure', planned=plan)
        self.assertEqual(plan['etc'].wave.shape, (17, 5, 64))
        self.assertEqual(exposure['etc'].wave.shape, (13, 5, 64))
        close(plan['etc'].static, exposure['etc'].static)
        close(plan['commands'][0], exposure['commands'][0])
        self.assertTrue(np.isfinite(exposure['focus_ma']).all())
        self.assertTrue(exposure['commands'][0][:, 30:].any())

    def test_disabled_dm_matches_rigid_through_imaging(self):
        import litho.scanning.scan as scan
        import litho.scanning.wafer_imaging as wafer_imaging

        p = dict(extent='single', surface='poly', datum='zero',
                 poly='0,0,10\n1,0,55\n0,2,600\n1,1,230',
                 profile='custom', weights='0,1,2,4,1', focus_step=0)
        arc = np.zeros((5, 13, 64))
        arc[:, :, 3] = np.arange(13)*.035
        field = np.zeros((5, 64))
        field[:, 3] = np.arange(5)*.07
        field[:, 1] = np.arange(5)*.13

        def expose(scheme, **params):
            c = dict(n=128, pattern='H', target='H', source='point', focus=7.,
                     na=.33, scan_tilt=4., drift_x=2., drift_y=-1.,
                     coeff=[0, .2, -.1, .3, .1, .2, -.12]+[0]*57,
                     field_coeff=field.tolist(), arc_delta=arc.tolist(),
                     scan12c=dict(p, scheme=scheme, **params))
            e = scan.run(c, grid='exposure')
            image = wafer_imaging.local(c, e, 123)['image']
            return e['commands'][0], e['focus_ma'], image

        rigid, focus, image = expose('3')
        active = expose('4')[0]
        # 正 Z4 增大等效离焦。保持原面形、设定离焦和倾斜，只更新轴向约定后的基准。
        close([np.linalg.norm(rigid), np.linalg.norm(active)],
              [5.560820383232089, 8.479407864239759], rtol=1e-10)
        for key in ('dm_gain', 'dm_rate'):
            with self.subTest(disabled=key):
                q, ma, im = expose('4', **{key: 0})
                np.testing.assert_array_equal(q[:, 30:], 0)
                np.testing.assert_array_equal(q[:, :30], rigid[:, :30])
                np.testing.assert_array_equal(ma, focus)
                close(im, image, rtol=0, atol=1e-11)

    def test_disabled_channels(self):
        r = np.ones((8, 13, 5))
        dm_only = []
        for key in ('mirror_gain', 'mirror_rate', 'mirror_stroke'):
            a = prepare({}, {'scheme': '4', key: 0}, X, Y, np.ones(5))
            q = a.solve(r, r, 1.)
            self.assertEqual(a.dim, 16)
            np.testing.assert_array_equal(q[:, :30], 0)
            self.assertTrue(q[:, 30:].any())
            dm_only.append(q)
        for q in dm_only[1:]:
            np.testing.assert_array_equal(q, dm_only[0])
        for params in [dict(mirror_rate=0, dm_rate=0),
                       dict(mirror_stroke=0, dm_gain=0)]:
            a = prepare({}, dict(scheme='4', **params), X, Y, np.ones(5))
            close(a.solve(r, r, 1.), 0)


if __name__ == '__main__':
    unittest.main()
