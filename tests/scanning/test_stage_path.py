"""双台扫描系数、绝对时间、名义路由及各拼接处的解析导数。"""
from math import factorial
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.interpolate import BPoly, PPoly

from litho.scanning import scan, stage_path as path


_ZPR = [2, 3, 4, 8, 9, 10]


def _plan(**options):
    settings = dict(extent="custom", centers=[[-26, -33], [26, 33], [0, 143]],
                    route="alternate", pre=.25, post=1.75, share_z=31.,
                    surface="poly", speed=485., segment_mm=3.)
    return scan.run({"mag": 5., "scan12c": settings | options})


def _jet(poly, x, ms):
    # 在无量纲区间上独立求导，再按带方向的实际时长换算到 ms。
    return np.array([poly(x, nu=d) / ms**d for d in range(5)])


def _power(c, x, ms):
    return _jet(PPoly(c[::-1, None, :], [0., 1.]), x, ms)


def _bezier(control):
    return BPoly(control[:, None, :], [0., 1.])


class StagePath(unittest.TestCase):
    def test_coefficients_and_scan_nodes(self):
        r = _plan()
        for i, f in enumerate(r["fields"]):
            c = path.stage_coefficients(r, i)
            self.assertEqual(c.shape, (len(r["curves"][i]), 7, 12))
            self.assertFalse(np.shares_memory(c, r["curves"][i]))
            assert_array_equal(c[:, :, [5, 6, 11]], 0.)
            a = path.segments(r, i)["scan"]
            t, y = r["trajectory"][i][:, :2].T
            assert_array_equal(a[:, 0], t)
            assert_array_equal(a[:, 1], f.x)
            assert_array_equal(a[:, 2], f.y+y)
            assert_array_equal(a[:, 8], 5*y)
            assert_array_equal(a[:, [3, 4, 5, 9, 10, 11]], r["stage_commands"][i])
            u = (y-f.entry) / (f.exit-f.entry) * len(c)
            j = np.clip(u.astype(int), 0, len(c)-1)
            values = np.einsum("ij,ijk->ik", np.vander(u-j, 7, increasing=True), c[j])
            assert_allclose(values, a[:, 1:], atol=2e-10, rtol=1e-12)
            assert_allclose(c[:, 1, [1, 7]] * len(c) / f.duration,
                            np.tile([.485, 2.425], (len(c), 1)) * f.sign, atol=1e-14)

    def test_routing_and_shared_endpoints(self):
        for wait, route, share in [(0., "alternate", 0.), (5., "up", 100.),
                                   (100., "alternate", 35.)]:
            r = _plan(wait=wait, route=route, share_z=share)
            previous = None
            for i, f in enumerate(r["fields"]):
                parts = path.segments(r, i)
                self.assertEqual(set(parts), {"transfer", "settle", "scan"})
                for key in ("transfer", "settle", "scan"):
                    a = parts[key]
                    self.assertEqual(a.shape[1], 13)
                    self.assertEqual(a.dtype, float)
                    self.assertTrue(np.isfinite(a).all())
                    self.assertTrue(np.all(np.diff(a[:, 0]) > 0))
                    if len(a):
                        if previous is None:
                            self.assertEqual(a[0, 0], 0.)
                        else:
                            assert_array_equal(previous, a[0])
                        previous = a[-1]
                settle = parts["settle"]
                if wait:
                    assert_allclose(settle[:, 2], f.y+f.entry+(settle[:, 0]-f.start)*f.sign*.485)
                    assert_allclose(settle[:, 8], 5*(settle[:, 2]-f.y), atol=1e-12)
                else:
                    self.assertEqual(settle.shape, (0, 13))
                transfer = parts["transfer"]
                if not i:
                    self.assertEqual(transfer.shape, (0, 13))
                    continue
                route_rows = np.searchsorted(transfer[:, 0], f.path[:-3, 0])
                route_rows[-1] = len(transfer)-1
                assert_allclose(transfer[route_rows, :3], f.path[:-3], atol=3e-13, rtol=0)
                # RS 即使 share_z=0 也要换向或回程，不能把全片 Y 直接乘倍率。
                prev = r["fields"][i-1]
                left = [prev.exit, .485*prev.sign, 0., 0., 0.]
                right = [f.settle, .485*f.sign, 0., 0., 0.]
                rs = BPoly.from_derivatives([0., f.transfer], [left, right])
                assert_allclose(transfer[:, 8], 5*rs(transfer[:, 0]-prev.end),
                                atol=2e-12, rtol=0)
                self.assertGreater(np.ptp(transfer[:, 8]), 1.)
            self.assertEqual(previous[0], r["total"])

    def test_wait_one_ulp_longer_than_a_segment(self):
        r = _plan(segment_mm=4., speed=500., wait=np.nextafter(7.9, np.inf))
        parts = path.segments(r, 1)
        settle = parts["settle"]
        self.assertTrue(np.all(np.diff(settle[:, 0]) > 0))
        assert_array_equal(parts["transfer"][-1], settle[0])
        assert_array_equal(settle[-1], parts["scan"][0])

    def test_segment_extremes_and_short_transition_sampling(self):
        for length, wait, count in ((40., 100., 1), (.5, 0., 79), (.5, 100., 79)):
            r = _plan(centers=[[0, -130], [0, 130], [0, 20]], segment_mm=length,
                      speed=2000., vmax=5000., wait=wait)
            for i, f in enumerate(r["fields"]):
                c = path.stage_coefficients(r, i)
                self.assertEqual(len(c), count)
                parts = path.segments(r, i)
                rows = parts["scan"]
                u = np.linspace(0., 1., len(rows))
                assert_allclose(scan._evaluate(c, u), rows[:, 1:], atol=2e-11, rtol=1e-12)
                if not i:
                    continue
                transfer = parts["transfer"]
                self.assertTrue(np.all(np.diff(transfer[:, 0]) > 0))
                self.assertTrue(np.isfinite(transfer).all())
                # 含加密点在内的全部 XY 应与原始九次路由一致。
                prev = r["fields"][i-1]
                a = np.zeros((5, 4))
                b = np.zeros((5, 4))
                a[0] = prev.x, prev.y+prev.exit, 0., 5*prev.exit
                b[0] = f.x, f.y+f.settle, 0., 5*f.settle
                a[1, [1, 3]] = 2*prev.sign, 10*prev.sign
                b[1, [1, 3]] = 2*f.sign, 10*f.sign
                route = BPoly.from_derivatives([0., f.transfer], [a, b])
                assert_allclose(transfer[:, [1, 2, 7, 8]], route(transfer[:, 0]-prev.end),
                                rtol=0, atol=3e-12)
                for state, ms in ((a, f.transfer), (b, -f.transfer)):
                    controls = path._offsets(state, ms)
                    edge = _bezier(np.vstack((controls, np.zeros_like(controls))))
                    assert_allclose(_jet(edge, 0., ms)[1:], state[1:], atol=1e-12)

    def test_nonzero_derivatives_at_every_join(self):
        # 单段与多于十段，正反扫，含五、六阶项。每场用一个全局六次式
        # 平移到各段，独立于拟合器端点条件。
        rng = np.random.default_rng(123)
        r = _plan()
        for i, (f, k) in enumerate(zip(r["fields"], [1, 13, 17])):
            coeff = rng.normal(size=(7, 3))
            poly = PPoly(coeff[::-1, None, :], [0., 1.])
            r["curves"][i] = np.stack([poly(np.arange(k)/k, nu=d) / (factorial(d)*k**d)
                                      for d in range(7)], axis=1)
            c = path.stage_coefficients(r, i)
            step = f.duration / k
            for a, b in zip(c, c[1:]):
                assert_allclose(_power(a, 1., step), _power(b, 0., step), atol=1e-12)
            start = _power(c[0], 0., step)
            assert_allclose(path._endpoint(c[0], step, False), start, atol=1e-13)
            controls = path._settle_controls(start, step)
            settle = _bezier(controls)
            want = start.copy()
            want[0] = 0.
            assert_allclose(_jet(settle, 0., -step), want, atol=1e-12)
            assert_allclose(_jet(settle, 1., -step)[1:, _ZPR], 0., atol=1e-12)
            for wait in (0., .4*step, 2*step):
                _, _, right = path._settle(start, step, wait)
                expected = _jet(settle, min(wait/step, 1.), -step)
                expected[0] += start[0]
                expected[0, [1, 7]] = start[0, [1, 7]] - wait*start[1, [1, 7]]
                assert_allclose(right, expected, atol=2e-12)
                if i:
                    # 不触发保护时，整段应与独立构造的九次 Hermite 完全一致。
                    ms = f.transfer
                    u = np.linspace(0., 1., 65)
                    ref = BPoly.from_derivatives([0., ms], [left, right])
                    u, actual = path._transfer(left, right, ms, u, np.full(6, np.inf))
                    assert_allclose(actual, ref(u*ms), atol=2e-11, rtol=1e-12)
                    for edge, duration in ((left, ms), (right, -ms)):
                        control = path._offsets(edge, duration)
                        jet = _jet(_bezier(np.vstack((control, np.zeros_like(control)))),
                                   0., duration)
                        assert_allclose(jet[1:], edge[1:], atol=2e-13)
            left = _power(c[-1], 1., step)
            assert_allclose(path._endpoint(c[-1], step, True), left, atol=2e-13)

    def test_absolute_transfer_limits_on_curved_wafer(self):
        # verify_stage22 的 PV 1000 nm 四场。第三场出口接近上限且仍在上升。
        poly = "3,0,256\n2,1,576\n1,2,432\n0,3,108\n2,0,90\n1,1,-240\n0,2,160"
        for smooth, zlim in ((1.5, 500.), (0., 1000.)):
            r = _plan(centers=[[-26, 0], [0, 0], [65, 148.5], [-65, -148.5]],
                      poly=poly, datum="zero", share_z=37., pre=4., post=6., wait=3.,
                      speed=640., profile="custom", samples=3, weights="2,1,5",
                      segment_mm=.5, smooth=smooth, z_limit=zlim)
            for i in range(1, 4):
                prev, f = r["fields"][i-1:i+1]
                parts = path.segments(r, i)
                a = parts["transfer"]
                # 等待超过单段，稳定起点仅 Y 有速度。独立重建两端状态。
                c = path.stage_coefficients(r, i-1)
                left = _power(c[-1], 1., prev.duration/len(c))
                right = np.zeros_like(left)
                right[0] = parts["settle"][0, 1:]
                right[1, [1, 7]] = .64*f.sign, 3.2*f.sign
                span = np.maximum(np.ptp(np.vstack(r["stage_commands"][i-1:i+1]), axis=0),
                                  1e-12)
                limits = np.array([.63*zlim, 6300., 6300., 9.25*zlim, 18500., 18500.])
                # 每个真实区间再细分 128 份，用独立的 Bernstein 插值器求值。
                nodes = (a[:, 0]-prev.end)/f.transfer
                u = np.r_[np.linspace(nodes[:-1], nodes[1:], 128, endpoint=False).T.ravel(), 1.]
                zero = np.zeros_like(left)
                start, stop = zero.copy(), zero.copy()
                start[0], stop[0] = left[0], right[0]
                values = BPoly.from_derivatives([0., 1.], [start, stop])(u)
                for edge, ms, t in ((left, f.transfer, u), (right, -f.transfer, 1-u)):
                    width, _ = path._edge_controls(edge, ms, span, limits)
                    deriv = edge * (ms*width)**np.arange(5)[:, None]
                    deriv[0] = 0.
                    correction = BPoly.from_derivatives([0., 1.], [deriv, zero])
                    points = edge[0] + correction.c[:, 0]
                    self.assertTrue(np.all(abs(points[:, _ZPR]) <= limits+1e-9))
                    for w in np.unique(width):
                        axes = width == w
                        values[:, axes] += correction(np.minimum(t/w, 1.))[:, axes]
                assert_allclose(values[::128], a[:, 1:], atol=1e-7, rtol=0)
                self.assertTrue(np.all(abs(values[:, _ZPR]) <= limits+1e-9))
                self.assertLessEqual(abs(values[:, 8]/25-values[:, 2]).max(), zlim+1e-9)

    def test_settle_and_transfer_respect_split_limits(self):
        for share in (0., 31., 100.):
            b = share/100
            r = _plan(centers=[[26, 0], [0, 0]], route="up", surface="poly",
                      poly="0,0,80\n0,1,-150", datum="zero", segment_mm=4.,
                      pre=.75, post=1.25, wait=10., speed=640., share_z=share,
                      z_limit=92., x_limit=.2, y_limit=1.3)
            limits = np.array([92*(1-b), 1.3*(1-b), .2*(1-b), 92*25*b, 1.3*5*b, .2*5*b])
            assert_allclose(path._limits(r), limits)
            # 指定一条入口接近三个限值的直线，不依赖拟合器裁剪的舍入方向。
            curve = r["curves"][1]
            origin = np.array([91.99, -.199, 1.299])
            slope = np.array([-10., .1, -.4])
            curve[:] = 0.
            curve[:, 0] = origin + np.arange(len(curve))[:, None]/len(curve)*slope
            curve[:, 1] = slope/len(curve)
            traj = r["trajectory"][1]
            traj[:, 2:] = origin + np.linspace(0., 1., len(traj))[:, None]*slope
            r["stage_commands"][1] = scan._stage_commands(traj, b, 5.)
            c = path.stage_coefficients(r, 1)
            dt = r["fields"][1].duration/len(c)
            entry = _power(c[0], 0., dt)
            short = path._settle_step(entry, dt, limits)
            self.assertLess(short, dt)
            controls = path._settle_controls(entry, short)
            self.assertTrue(np.all(abs((entry[0]+controls)[:, _ZPR]) <= limits+1e-12))
            # 在归一化时间上比较，避免短时长的四次方放大基变换误差。
            for d in range(1, 5):
                assert_allclose(_bezier(controls)(0., nu=d), entry[d]*(-short)**d, atol=1e-12)
            parts = path.segments(r, 1)
            for phase in parts.values():
                self.assertTrue(np.all(abs(phase[:, np.array(_ZPR)+1]) <= limits+1e-11))
            assert_array_equal(parts["transfer"][-1], parts["settle"][0])
            assert_array_equal(parts["settle"][-1], parts["scan"][0])

    def test_active_bounds_and_incompatible_contact(self):
        limits = np.array([1., 2., 3., 4., 5., 6.])
        entry = np.zeros((5, 12))
        entry[0, _ZPR] = limits * [.99, -.99, .99, -.99, .99, -.99]
        entry[1, _ZPR] = -entry[0, _ZPR]
        span = 2*limits
        width, delta = path._edge_controls(entry, -10., span, limits)
        self.assertTrue(np.all(width[_ZPR] < 1.))
        self.assertTrue(np.all(abs((entry[0]+delta)[:, _ZPR]) <= limits))
        assert_array_equal(width[2:5], width[8:11])
        _, values, _ = path._settle(entry, 10., 100., limits)
        self.assertTrue(np.all(abs(values[:, _ZPR]) <= limits))
        # 正时间朝内，倒推则向外。不能靠裁剪采样值伪造 C4。
        entry[0, 2] = limits[0]
        path._edge_controls(entry, 10., span, limits)
        with self.assertRaisesRegex(ValueError, "C4"):
            path._edge_controls(entry, -10., span, limits)
        with self.assertRaisesRegex(ValueError, "C4"):
            path._settle(entry, 10., 100., limits)
        entry[1, 2] = 0.
        entry[4, 2] = 1.
        with self.assertRaisesRegex(ValueError, "C4"):
            path._edge_controls(entry, 10., span, limits)

    def test_long_transfer_and_wait_are_bounded_and_c4(self):
        # 单段仅 0.25 ms，不能把四阶 Taylor 项直接放大到几百 ms。
        c = np.zeros((7, 12))
        c[0, _ZPR] = 1.e8
        c[1:5, _ZPR] = np.array([1., -2., 3., -4.])[:, None]
        c[1, [1, 7]] = [.5, 2.]
        entry = _power(c, 0., .25)
        _, positions, start = path._settle(entry, .25, 100.)
        assert_array_equal(start[1:, _ZPR], 0.)
        self.assertLess(abs(positions[:, _ZPR]-1.e8).max(), 2.)
        assert_array_equal(positions[0, [1, 7]], [-200., -800.])
        span = np.ones(6)
        for ms in (-500., 500.):
            width, offset = path._edge_controls(entry, ms, span)
            assert_array_equal(width[[1, 7]], 1.)
            self.assertTrue(np.all(width[_ZPR] < .01))
            self.assertTrue(np.all(abs(offset[:, _ZPR]) <= span))
            poly = _bezier(np.vstack((offset, np.zeros_like(offset))))
            dt = ms * width[_ZPR]
            for d in range(1, 5):
                assert_allclose(poly(0., nu=d)[_ZPR] / dt**d, entry[d, _ZPR], rtol=1e-12)
                assert_array_equal(poly(1., nu=d)[_ZPR], 0.)
        u = np.linspace(0., 1., 33)
        u, a = path._transfer(entry, entry, 500., u, span)
        self.assertGreater(len(u), 33)
        self.assertTrue(np.all(np.diff(u) > 0))
        self.assertTrue(np.isfinite(a).all())
        self.assertLess(abs(a[:, _ZPR]-1.e8).max(), 1.)
        self.assertGreater(np.ptp(a[:, 2]), .01)


if __name__ == "__main__":
    unittest.main()
