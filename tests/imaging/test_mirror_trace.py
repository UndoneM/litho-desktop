"""用公开处方参考脚本及独立的光程差计算检验六镜追迹。"""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.linalg import expm

from litho.imaging import mirror_trace as mt, zernike
from tools import trace_mirror_reference as ref


_POSE = np.array([
    80., -60., 45., 1.8, -1., 3.,
    -23., 91., -30., -.7, 1.1, -4.,
    95., 77., 17., 1.4, .9, 5.,
    -73., -39., -40., 1., -1.9, -3.8,
    57., -99., 11., -1.5, 1.6, 4.2,
])


def _reference_fit(x, slit, pose, nr, nt, na=.33):
    # 独立按掩模方向余弦发射，先用参考脚本追迹到晶圆，保留各段长度。
    u, w = np.polynomial.legendre.leggauss(nr)
    r = np.sqrt((1+u[:, None])/2)
    theta = 2*np.pi*np.arange(nt)/nt
    start = 4*np.array([x, np.sqrt(34.5**2-x*x)+slit, 0.])
    fan = (-na/4*r*np.exp(1j*theta)).ravel()
    xy = ref.unit([*start[:2], -1351.04])[:2]
    uv = np.column_stack((fan.real, fan.imag))-xy
    direction = np.column_stack((uv, np.sqrt(1-ref.dot(uv, uv))))
    point = np.broadcast_to(start, direction.shape)
    hits, directions = ref.trace(point, direction)
    lengths = np.linalg.norm(np.diff(hits, axis=0), axis=2)

    # 用沿光线的有向距离求根，参考脚本的复步长斜率计算反射。
    delta = np.zeros(len(point))
    motions = np.insert(pose.reshape(5, 6), 4, 0., axis=0)*1e-6
    for i, (center, motion) in enumerate(zip(mt._PIVOT, motions)):
        a, b, c = motion[3:]
        rot = expm([[0, -c, b], [c, 0, -a], [-b, a, 0]])
        t = lengths[i].copy()
        for _ in range(8):
            hit = point+t[:, None]*direction
            local = (hit-center-motion[:3]) @ rot + center
            h, grad = ref.surface(i, local[:, :2], False)
            normal = np.column_stack((-grad, np.ones(len(h)))) @ rot.T
            err = local[:, 2]-ref.Z[i+1]-h
            if np.max(np.abs(err)) < 2e-12:
                break
            t -= err/ref.dot(direction, normal)
        else:
            raise AssertionError('参考光线未收敛')
        normal = ref.unit(normal)
        direction = ref.unit(direction-2*ref.dot(direction, normal)[:, None]*normal)
        point = hit
        delta += t-lengths[i]

    def to_sphere(p, d):
        v = p-np.array([*start[:2]/4, ref.Z[-1]])
        b = ref.dot(v, d)
        return -b-np.sqrt(b*b-ref.dot(v, v)+200.**2)

    def spot(p, d):
        # 与波前和参考球无关的几何校验。求晶圆上光斑质心，以及使
        # 质心周围均方半径最小的像面 Z 位移。
        slope = d[:, :2]/d[:, 2:]
        intercept = p[:, :2]+(ref.Z[-1]-p[:, 2:])*slope
        weight = np.repeat(w/(2*nt), nt)
        center = weight @ intercept
        diff = slope-weight @ slope
        focus = -(weight @ ref.dot(diff, intercept-center))/(weight @ ref.dot(diff, diff))
        return np.r_[center, focus]

    direct = (spot(point, direction)-spot(hits[-2], directions[-1]))*1e6
    delta += to_sphere(point, direction)-to_sphere(hits[-2], directions[-1])
    design = np.column_stack([zernike.wave(r, theta, a).ravel() for a in np.eye(64)])
    root = np.sqrt(np.repeat(w, nt))
    result = np.linalg.lstsq(design*root[:, None], delta*root*1e6, rcond=None)[0]
    result[0] = 0.
    return result, direct


class MirrorTraceTests(unittest.TestCase):
    def test_launch_custom_pupil(self):
        default = mt._launch(12., -.5)
        explicit = mt._launch(12., -.5, pupil=mt._pupil()[0])
        for a, b in zip(default, explicit):
            assert_array_equal(a, b)
        pupil = [[0., 0.], [1., 0.], [0., -1.], [-.6, .8], [.1, .2]]
        start, direction, image = mt._launch(12., -.5, pupil)
        self.assertEqual(direction.shape, (5, 3))
        assert_array_equal(start, default[0])
        assert_array_equal(image, default[2])
        assert_allclose(direction[0], ref.unit([-start[0], -start[1], ref.PUPIL_DZ]))
        assert_allclose(direction[:, :2]-direction[0, :2], -.33/4*np.array(pupil), atol=1e-15)
        assert_allclose(np.linalg.norm(direction, axis=1), 1., rtol=0, atol=3e-16)
        assert_array_equal(mt._launch(12., -.5, [pupil[3]])[1], direction[3:4])

    def test_launch_rejects_bad_pupil(self):
        for pupil in ([0, 0], np.empty((0, 2)), [[1., 2., 3.]], [[np.nan, 0.]],
                      [[1., .01]], [[0., 1j]], [[np.inf, 0.]]):
            with self.assertRaises(ValueError):
                mt._launch(0., 0., pupil)

    def test_qbfs_sag_and_slope(self):
        for i, rho in enumerate(ref.RHO):
            r = rho*np.linspace(0, 1, 101)
            h, slope = mt._surface(i, r*r)
            href, grad = ref.surface(i, np.column_stack((r, 0*r)), False)
            assert_allclose(h, href, rtol=0, atol=4e-14)
            assert_allclose(slope*r, grad[:, 0], rtol=0, atol=2e-15)

    def test_reference_paths(self):
        for x, slit in [(0., 0.), (-13., -1.), (13., 1.)]:
            p, d, image = mt._launch(x, slit)
            hits, vectors = ref.trace(np.broadcast_to(p, d.shape), d)
            lengths, heights = mt._reference(x, slit)
            assert_allclose(np.array(heights)[:, 0]+ref.Z[1:7, None],
                            hits[1:7, :, 2], rtol=0, atol=2e-10)
            assert_allclose(lengths[:6, 0], np.linalg.norm(np.diff(hits[:7], axis=0), axis=2),
                            rtol=0, atol=2e-10)
            last = hits[-2]+vectors[-1]*lengths[-1, 0, :, None]
            assert_allclose(np.linalg.norm(last-image, axis=1), 200., rtol=0, atol=2e-10)
            self.assertTrue(np.all(last[:, 2] < image[2]))

    def test_independent_perturbed_fit(self):
        for x, slit, na in [(0., 0., .33), (13., 1., .231), (-13., -1., .33), (4., -.8, .2)]:
            result = mt.wave_delta({'na': na}, x, slit, _POSE)
            self.assertEqual(result.shape, (64,))
            self.assertEqual(result[0], 0.)
            expected, _ = _reference_fit(x, slit, _POSE, 16, 40, na)
            assert_allclose(result, expected, rtol=0, atol=1e-5)

    def test_physical_na_against_geometric_image(self):
        # 满瞳横移和轴移。另在受限场点核对目标 NA 在两种入口下的一致性。
        for slit, actual in [(0., .33), (1., .231)]:
            for index, stroke in [(24, 100.), (26, 50.)]:
                q = np.eye(30)[index]*stroke
                _, direct = _reference_fit(0., slit, q, 16, 40, actual)
                for a in (mt.wave_delta({}, slit=slit, q=q), mt.jacobian({}, slit=slit) @ q):
                    if index == 24:
                        self.assertTrue(178. < direct[0] < 181.)
                        self.assertAlmostEqual(2*a[1]/.33, direct[0], delta=1.)
                    else:
                        self.assertTrue(80. < direct[2] < 83.)
                        # Z4 近轴换算和用方向余弦拟合离焦给出不同近似。
                        self.assertAlmostEqual(4*np.sqrt(3)*a[3]/.33**2, direct[2], delta=2.)
                        u, w = np.polynomial.legendre.leggauss(32)
                        dz = np.sqrt(1-.33**2*(1+u)/2)
                        dz -= w @ dz/2
                        best = -(a[3]*np.sqrt(3)*(w*u @ dz))/(w*dz @ dz)
                        self.assertAlmostEqual(best, direct[2], delta=1.5)

    def test_subpupil_coordinates_and_regularization(self):
        uv, _ = mt._pupil()
        for f in (.7, .85, .95):
            x, y = (uv*f).T
            sample = np.array([2*x, 2*y, np.sqrt(3)*(2*(x*x+y*y)-1)])
            assert_allclose(mt._fit(sample[None]*1e-6, f), np.eye(64)[1:4], atol=1e-12)
            # 对 n>=5 的输出检查最坏情形噪声增益，避免无约束高阶延拓。
            high = np.array([n >= 5 for n, _ in zernike.MODES])
            self.assertLess(np.linalg.norm(mt._extension(f)[high], 2), 4.)
        for sample in (mt.wave_delta, mt.jacobian):
            small = sample({'na': .231}, 0., 1., _POSE)
            full = sample({'na': .33}, 0., 1., _POSE)
            self.assertGreater(np.linalg.norm(full-small), 1.)
            assert_array_equal(full, sample({}, 0., 1., _POSE))

    def test_unit_rms_fringe_and_piston(self):
        xy, _ = mt._pupil()
        r, t = np.linalg.norm(xy, axis=1), np.arctan2(xy[:, 1], xy[:, 0])
        basis = np.array([zernike.wave(r, t, a) for a in np.eye(64)])
        target = np.eye(64)
        target[0, 0] = 0
        assert_allclose(mt._fit((basis+5.)[None]*1e-6), target, atol=3e-14)

    def test_pose_and_field(self):
        c = dict(mirror_pose=_POSE.tolist(), coeff=[1.]*64)
        assert_array_equal(mt.wave_delta({}), np.zeros(64))
        assert_array_equal(mt.wave_delta(c, q=-_POSE), np.zeros(64))
        actual = mt.wave_delta(c, -12., .5)
        assert_array_equal(actual, mt.wave_delta({}, -12., .5, _POSE))
        self.assertGreater(np.linalg.norm(actual-mt.wave_delta(c, 12., .5)), .1)
        self.assertGreater(np.linalg.norm(actual-mt.wave_delta(c, -12., -.5)), .01)
        actual[:] = 0.
        self.assertTrue(mt.wave_delta(c, -12., .5).any())
        assert_array_equal(c['mirror_pose'], _POSE)

    def test_all_columns_at_current_pose(self):
        c = dict(mirror_pose=_POSE/2)
        q = _POSE/2
        j = mt.jacobian(c, 11., .75, q)
        self.assertEqual(j.shape, (64, 30))
        assert_array_equal(j[0], np.zeros(30))
        self.assertTrue(np.all(np.linalg.norm(j, axis=0) > 1e-4))
        self.assertGreater(np.linalg.norm(j-mt.jacobian({}, 11., .75)), 1e-4)
        # 另取步长，逐轴调用公开波前接口，检验向量化与物理单位。
        steps = np.tile([5., 5., 5., .125, .125, .125], 5)
        for k, inc in enumerate(np.diag(steps)):
            plus = mt.wave_delta(c, 11., .75, q+inc)
            minus = mt.wave_delta(c, 11., .75, q-inc)
            assert_allclose(j[:, k]*steps[k], (plus-minus)/2, rtol=0, atol=3e-7)

    def test_cache_key_and_copy(self):
        c = dict(mirror_pose=_POSE.copy())
        first = mt.jacobian(c, 7.25, .3)
        with patch.object(mt, '_trace', wraps=mt._trace) as trace:
            again = mt.jacobian({}, 7.25, .3, _POSE)
            trace.assert_not_called()
            assert_array_equal(again, first)
            again[:] = 0.
            assert_array_equal(mt.jacobian(c, 7.25, .3), first)
            c['mirror_pose'][3] += 2.
            changed = mt.jacobian(c, 7.25, .3)
            self.assertTrue(trace.called)
            self.assertGreater(np.linalg.norm(first-changed), 1e-5)

    def test_invalid_input_and_ray(self):
        for func in (mt.wave_delta, mt.jacobian):
            for na in [0., -1., 1.01, np.inf, np.nan]:
                with self.assertRaises(ValueError):
                    func({'na': na})
            for x, s in [(13.01, 0.), (0., -1.01), (np.nan, 0.), (0., np.inf)]:
                with self.assertRaises(ValueError):
                    func({}, x, s)
            for bad in ([0.]*29, np.zeros((5, 6)), [np.inf]*30, [np.nan]*30, [1j]*30):
                with self.assertRaises(ValueError):
                    func(dict(mirror_pose=bad))
                with self.assertRaises(ValueError):
                    func({}, q=bad)
            # M1 横移 100 mm，只有部分射线超限也必须拒绝，不能改变拟合瞳。
            with self.assertRaisesRegex(ValueError, 'M1.*归一化半径'):
                func({}, q=1e8*np.eye(30)[0])
        with self.assertRaisesRegex(ValueError, '参考球'):
            mt._sphere(np.array([[300., 0., -400.]]), np.array([[0., 0., 1.]]), np.zeros(3))


if __name__ == '__main__':
    unittest.main()
