"""动态六镜投影瞳。用独立的交点、偏振反射和三束成像校验。"""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.linalg import expm
from scipy.optimize import brentq

from litho.imaging import coating_pupil as cp, jones, mirror_trace, multilayer
from litho.imaging.optics import Optics, _vectors
from tools import trace_mirror_reference as ref


_POSE = np.array([64., -25., 47., 1.2, -1.4, .8,
                  -43., 86., -21., -.6, 1.5, -2.8,
                  92., 47., 12., 1.6, .8, 3.7,
                  -69., -52., -37., 1.1, -1.7, -4.2,
                  54., -98., 17., -1.6, 1.3, 3.8])
_DYNAMIC = dict(dynamic_coating=True, tmm_on=True, na=.33, _field_x_mm=9.,
                _slit_pos=.4, mirror_pose=_POSE.tolist())


def _frame(d):
    return np.column_stack([_vectors(*d[:, None], pol)[:, 0] for pol in ("x", "y")])


def _independent(c, x, y):
    """按物理方向余弦发射，用轴向距离括根、复步长法线和 Householder 反射。"""
    field = c["_field_x_mm"]
    p = 4*np.array([field, np.sqrt(34.5**2-field**2)+c["_slit_pos"], 0.])
    uv = ref.unit([-p[0], -p[1], 1351.04])[:2] - np.array([x, y])/4
    d = np.r_[uv, np.sqrt(1-uv@uv)]
    # 零位路径只用于给动镜求根选取短区间，避免超出 Q-bfs 有效半径太远。
    nominal, _ = ref.trace(p, d)
    guesses = np.linalg.norm(np.diff(nominal[:, 0], axis=0), axis=1)
    electric = _frame(d)
    pose = np.insert(np.reshape(c["mirror_pose"], (5, 6)), 4, 0., axis=0)*1e-6
    for i, (center, motion) in enumerate(zip(mirror_trace._PIVOT, pose)):
        a, b, g = motion[3:]
        rot = expm([[0., -g, b], [g, 0., -a], [-b, a, 0.]])
        local = center + rot.T @ (p-center-motion[:3])
        direction = rot.T @ d

        def residual(t):
            hit = local + t*direction
            return hit[2]-ref.Z[i+1]-ref.sag(i, hit[:2] @ hit[:2])

        t = brentq(residual, guesses[i]-.1, guesses[i]+.1, xtol=1e-13)
        hit = local + t*direction
        if np.linalg.norm(hit[:2]) > ref.RHO[i]:
            raise AssertionError(f"独立参考射线超出 M{i+1}")
        _, grad = ref.surface(i, hit[:2], False)
        normal = rot @ ref.unit(np.r_[-grad, 1.])
        s = np.cross(normal, d)
        sine = np.linalg.norm(s)
        s /= sine
        period = (6.960, 6.970, 7.748, 7.143, 7.123, 6.944)[i]
        pair = [[.999, .00182, .6*period], [.923, .00622, .4*period]]
        rs, rp = multilayer.reflection(dict(c, ml_layers=pair*c.get("ml_pairs", 40)), sine)
        surface = np.eye(3) - 2*np.outer(normal, normal)
        electric = surface @ (rp*np.eye(3)+(rs-rp)*np.outer(s, s)) @ electric
        p = p+t*d
        d = ref.unit(surface @ d)
    return _frame(d).T @ electric


class DynamicCoating(unittest.TestCase):
    def test_independent_off_axis_complex_matrix(self):
        # 正缝侧 y=-.31 超过波前拟合子瞳，仍有真实的六镜交点。
        x, y = np.array([[.04, -.18, .12], [-.31, .1, .08]])
        c = dict(_DYNAMIC, _slit_pos=1., wavelength=13.42, ml_pairs=12, size=2048.)
        expected = np.stack([_independent(c, u, v) for u, v in zip(x, y)])
        assert_allclose(cp.sample(c, x, y), expected, atol=2e-13, rtol=0)
        assert_allclose(cp.sample(dict(c, na=.24), x[1:], y[1:]), expected[1:], atol=2e-13)
        mask = np.array([[[.6, .3j], [-.4j, .8]]]*3)
        z = np.sqrt(1-x*x-y*y)
        actual = jones.vectors(c, x, y, z, 0, mask).reshape(2, 3, -1).transpose(2, 1, 0)
        basis = np.stack([_frame(d) for d in np.column_stack((x, y, z))])
        assert_allclose(actual*np.sqrt(2), basis @ expected @ mask, atol=2e-13, rtol=0)

    def test_legacy_center_and_cache(self):
        x, y = np.array([[0., -.083, .209], [.01, .110, -.18]])
        ref_j = cp.sample({}, x, y)
        assert_array_equal(cp.sample(dict(_DYNAMIC, dynamic_coating=False), x, y), ref_j)
        assert_allclose(cp.sample(dict(dynamic_coating=True), x, y), ref_j, atol=1e-14)
        pose = np.zeros(30)
        c = dict(_DYNAMIC, mirror_pose=pose)
        initial = cp.sample(c, x, y)
        for k in range(30):
            pose[k] = 100. if k % 6 < 3 else 2.
            self.assertGreater(np.linalg.norm(cp.sample(c, x, y)-initial), 1e-8)
            pose[k] = 0.
        for change in (dict(_field_x_mm=-9.), dict(_slit_pos=-.4),
                       dict(tuned_coatings=False), dict(wavelength=13.3)):
            self.assertGreater(np.linalg.norm(cp.sample(dict(c, **change), x, y)-initial), 1e-4)
        reverse = cp.sample(c, x[::-1], y[::-1])
        assert_allclose(reverse, initial[::-1], atol=1e-14)
        initial[:] = 0.
        assert_array_equal(cp.sample(c, x, y), reverse[::-1])

    def test_first_miss_and_absolute_power(self):
        c = dict(dynamic_coating=True, tmm_on=True, _slit_pos=1.)
        x, y = np.zeros(5), np.array([.33, -.33, .28, 0., .26])
        report = cp.diagnostics(c, x, y)
        self.assertEqual(report["first_miss"], [3, 0, 4, 0, 4])
        self.assertEqual(report["rejected_by_mirror"], {"M3": 1, "M4": 2})
        self.assertEqual(report["limiting_mirror"], "M4")
        self.assertIn("M4", report["limitation"])
        self.assertEqual(report["pass_fraction"], 2/5)
        # 诊断先填充缓存，之后投影仍要告警。越界点与通过点保持原序。
        with self.assertWarnsRegex(cp.PupilDomainWarning, "3/5.*M4"):
            power = jones.clear_power(c, x, y, np.sqrt(1-y*y), 0)
        assert_array_equal(power[[0, 2, 4]], 0.)
        self.assertTrue(np.all(power[[1, 3]] > 0.))
        self.assertAlmostEqual(power.mean(), report["mean_power"], places=14)
        with self.assertWarnsRegex(cp.PupilDomainWarning, "1/1.*M3"):
            assert_array_equal(cp.sample(c, x[:1], y[:1]), 0.)
        report = cp.diagnostics(dict(c, _slit_pos=0.))
        self.assertEqual(report["pass_fraction"], 1.)
        self.assertAlmostEqual(report["mean_power"], .086689867022, places=11)

    def test_block_boundary_and_geometric_count(self):
        c = dict(_DYNAMIC, _slit_pos=1., ml_layers=[], ml_substrate=[1., 0.])
        x = np.zeros(cp._BLOCK+2)
        y = np.zeros_like(x)
        y[[0, -3, -2]] = [.33, .33, .33]
        report = cp.diagnostics(c, x, y)
        self.assertEqual(report["passed"], len(y)-3)
        self.assertEqual(report["mean_power"], 0.)
        self.assertEqual(report["first_miss"][-3:], [3, 3, 0])

    def test_measured_precedence_and_disabled_tmm(self):
        table = np.zeros((1, 1, 2, 2, 2))
        table[0, 0, :, :, 1] = np.diag([.4, .2])
        c = dict(_DYNAMIC, jones_on=True, jones_map=table, na=.55, mirror_pose=[np.nan])
        self.assertAlmostEqual(jones.clear_power(c, [0.], [0.], [1.], 0)[0], .1)
        info = cp.diagnostics(c, [0.], [0.])
        self.assertEqual(info["mode"], "measured")
        self.assertIsNone(info["pass_fraction"])
        self.assertAlmostEqual(info["mean_power"], .1)
        off = dict(c, jones_on=False, tmm_on=False)
        self.assertAlmostEqual(jones.clear_power(off, [0.], [0.], [1.], 0)[0], 1.)
        self.assertEqual(cp.diagnostics(off)["mode"], "identity")

    def test_reference_diagnostics_ignore_pose_and_flag_mapped_na(self):
        c = dict(_DYNAMIC, dynamic_coating=False)
        info = cp.diagnostics(c, [0.], [0.])
        self.assertEqual(info["mode"], "reference")
        self.assertEqual(info["passed"], 1)
        self.assertAlmostEqual(info["mean_power"], .13367405115846, places=12)
        mapped = cp.diagnostics(dict(c, na=.55), [.5], [0.])
        self.assertIsNone(mapped["passed"])
        self.assertIsNone(mapped["pass_fraction"])
        self.assertGreater(mapped["mean_power"], 0.)

    def test_invalid_geometry_is_fatal(self):
        for change in (dict(na=.55), dict(mag=5.), dict(_field_x_mm=13.1),
                       dict(_slit_pos=np.nan), dict(mirror_pose=[0.]*29),
                       dict(mirror_pose=[np.inf]*30)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                cp.sample(dict(_DYNAMIC, **change), [0.], [0.])
        with self.assertRaisesRegex(ValueError, "M1"):
            cp.sample(dict(_DYNAMIC, mirror_pose=2e6*np.eye(30)[3]), [0.], [0.])
        with self.assertRaisesRegex(ValueError, "超出配置 NA"):
            cp.sample(_DYNAMIC, [.34], [0.])
        assert_allclose(cp.sample(_DYNAMIC, [.33*(1+1e-12)], [0.]),
                        cp.sample(_DYNAMIC, [.33], [0.]), atol=1e-13)
        self.assertEqual(cp.sample(_DYNAMIC, [], []).shape, (0, 2, 2))

    def test_projection_three_beam_image(self):
        c = dict(_DYNAMIC, source="point", n=64, wavelength=13.5, size=64.,
                 scan_on=False, mask3d_on=False, apo_on=False, jitter_on=False,
                 oob_on=False, flare_on=False, polarization="x")
        phase = 2*np.pi*np.arange(64)/64
        mask = np.tile(.5+.32*np.cos(phase), (64, 1))
        orders = np.arange(-1, 2)
        u = orders*13.5/64
        field = np.stack([_frame(np.array([v, 0., np.sqrt(1-v*v)]))
                          @ _independent(c, v, 0.)[:, 0] for v in u])
        clear = np.sum(abs(field[1])**2)
        waves = (field.T*[.16, .5, .16]) @ np.exp(-1j*np.outer(orders, phase))
        expected = np.sum(abs(waves)**2, axis=0)/clear
        engine = Optics(c, mask)
        self.assertAlmostEqual(engine.clear, clear, places=12)
        assert_allclose(engine.image(), np.tile(expected, (64, 1)), atol=2e-12, rtol=0)


if __name__ == "__main__":
    unittest.main()
