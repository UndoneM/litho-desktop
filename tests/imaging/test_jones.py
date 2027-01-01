"""Jones 功率基、复振幅取样及清场定标的独立检验。"""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from litho.imaging import coating_pupil, mirror_trace
from litho.imaging.jones import _six_mirrors, clear_power, vectors
from litho.imaging.multilayer import reflection
from litho.imaging.optics import Optics, _vectors


def _json_map(a):
    a = np.asarray(a, complex)
    return np.stack((a.real, a.imag), axis=-1).tolist()


def _explicit_mirror(c, i):
    # 以报告的固定周期显式展开 Si/Mo，不用等效波长或周期矩阵快速幂。
    period = (6.960, 6.970, 7.748, 7.143, 7.123, 6.944)[i]
    pair = [[.999, .00182, .6*period], [.923, .00622, .4*period]]
    return dict(c, ml_layers=pair*c["ml_pairs"])


class Jones(unittest.TestCase):
    def setUp(self):
        x = np.array([0., .45, 0., -.3, .18])
        y = np.array([0., 0., -.45, .4, .24])
        self.xyz = x, y, np.sqrt(1-x*x-y*y)
        self.k = x.size

    def test_transverse_orthonormal_and_identity(self):
        a, b = [vectors(dict(polarization=p), *self.xyz, 0) for p in ("x", "y")]
        for field in (a, b):
            assert_allclose(np.sum(self.xyz*field, axis=0), 0, atol=3e-16)
            assert_allclose(np.sum(abs(field)**2, axis=0), 1, atol=4e-16, rtol=0)
        assert_allclose(np.sum(a*b, axis=0), 0, atol=3e-16)

        eye = np.broadcast_to(np.eye(2), (self.k, 2, 2))
        table = _json_map(np.broadcast_to(np.eye(2), (2, 3, 2, 2)))
        for pol in ("x", "y", "unpolarized"):
            with self.subTest(pol=pol):
                c = dict(na=.5, polarization=pol, jones_on=True, jones_map=table)
                ref = _vectors(*self.xyz, pol)
                assert_allclose(vectors(c, *self.xyz, 0, eye), ref, atol=3e-16, rtol=0)
                assert_allclose(vectors(dict(polarization=pol), *self.xyz, 0),
                                ref, atol=3e-16, rtol=0)

    def test_bilinear_complex_pupil_and_mask_order(self):
        # 含混合项的双线性面，在非方形网格上插值应精确复原。
        def surface(u, v):
            return np.array([[.4+u*v*.2j, .3*v], [.1j*u, .5j+.2*u-.1*v]])

        table = _json_map([[surface(u, v) for u in (-1, 0, 1)] for v in (-1, 1)])
        c = dict(na=.5, jones_on=True, jones_map=table, polarization="x")
        mask = np.zeros((self.k, 2, 2), complex)
        mask[:, 0, 0] = .2j
        mask[:, 1, 0] = np.linspace(.2, .8, self.k)
        basis = np.stack([_vectors(*self.xyz, p).T for p in ("x", "y")], axis=-1)
        x, y, _ = self.xyz
        expected = [b @ surface(u/.5, v/.5) @ m[:, 0]
                    for b, u, v, m in zip(basis, x, y, mask)]
        assert_allclose(vectors(c, *self.xyz, 0, mask), np.array(expected).T, atol=2e-16)
        # 实测图独立工作，同时开启 TMM 也不得叠加或访问无效膜系。
        c.update(tmm_on=True, ml_pairs=-1)
        assert_allclose(vectors(c, *self.xyz, 0, mask), np.array(expected).T, atol=2e-16)

    def test_source_states_and_disabled_tables(self):
        c = dict(polarization="y", jones_on=True, na=.5,
                 source_jones=[[[3, 0], [4, 0]], [[0, 2], [-1, 0]]])
        a, b = [_vectors(*self.xyz, p) for p in ("x", "y")]
        for index, ref in enumerate(((3*a+4*b)/5, (2j*a-b)/np.sqrt(5))):
            field = vectors(c, *self.xyz, index)
            assert_allclose(field, ref, atol=3e-16)
            assert_allclose(np.sum(abs(field)**2, axis=0), 1, atol=5e-16, rtol=0)
        c.update(jones_on=False, jones_map=_json_map([[np.zeros((2, 2))]]))
        assert_allclose(vectors(c, *self.xyz, 0), b, atol=3e-16)
        c.update(tmm_on=True)
        assert_allclose(vectors(c, *self.xyz, 0),
                        vectors(dict(polarization="y", tmm_on=True, na=.5), *self.xyz, 0))

    def test_unpolarized_incoherent_power(self):
        rng = np.random.default_rng(77)
        mask = rng.normal(size=(self.k, 2, 2)) + 1j*rng.normal(size=(self.k, 2, 2))
        c = dict(polarization="unpolarized", jones_map=[], source_jones=[])
        expected = np.sum(abs(mask)**2, axis=(1, 2))/2
        assert_allclose(clear_power(c, *self.xyz, 0, mask), expected, rtol=1e-15)
        field = vectors(c, *self.xyz, 0, mask)
        for part, pol in zip((field[:3], field[3:]), ("x", "y")):
            assert_allclose(part*np.sqrt(2), vectors(dict(polarization=pol), *self.xyz,
                                                      0, mask), atol=1e-15)

    def test_same_source_clear_preserves_throughput(self):
        c = dict(na=.5, jones_on=True, source_jones=[[[2, 0], [0, 0]], [[0, 0], [0, 3]]],
                 jones_map=_json_map([[np.eye(2), np.diag([1., .5j])]]))
        weights = np.array([.25, .75])
        power = []
        for i, x in enumerate((-.5, .5)):
            mask = np.eye(2)[None, :, :]*(.5j if i == 0 else .25)
            power.append(clear_power(c, [x], [0.], [np.sqrt(.75)], i, mask)[0])
        assert_allclose(power, [.25, 1/64])
        clear = np.dot(weights, power)
        assert_allclose(power/clear, [64/19, 4/19])
        assert_allclose(np.dot(weights, power/clear), 1.)

    def test_reference_center_and_48nm_first_orders(self):
        c = dict(tmm_on=True, jones_on=True, jones_map=[], polarization="unpolarized",
                 na=.33, wavelength=13.5, ml_pairs=40)
        u = 13.5/48
        x = np.array([0, u, -u, 0, 0])
        y = np.array([0, 0, 0, u, -u])
        z = np.sqrt(1-x*x-y*y)
        field = vectors(c, x, y, z, 0)
        self.assertTrue(np.isfinite(field).all())
        power = clear_power(c, x, y, z, 0)
        self.assertTrue(np.all((power > 0) & (power <= 1)))
        # 正负 X 关于子午面对称。正负 Y 落点、入射角不同。
        assert_allclose(power[0], .13367405115846, rtol=2e-10)
        assert_allclose(power/power[0], [1, .884089469525, .884089469525,
                                         .027564226265, .649593686562], rtol=2e-8)
        # 主光线在子午面内，X 为 s，Y 为 p。用六个独立参考角检验复相位。
        angles = [6.48119747, 7.12691821, 25.91563668, 14.09547288, 13.49143587, 5.28729642]
        rs, rp = np.array([reflection(_explicit_mirror(c, i), u)
                           for i, u in enumerate(np.sin(np.deg2rad(angles)))]).T
        assert_allclose(field[:, 0]*np.sqrt(2), [rs.prod(), 0, 0, 0, rp.prod(), 0],
                        atol=3e-9, rtol=0)
        shared = clear_power(dict(c, tuned_coatings=False), x, y, z, 0)
        assert_allclose(shared[0], 6.41053186211e-5, rtol=2e-10)
        assert_allclose(clear_power(dict(c, tuned_coatings=True), x, y, z, 0), power)

    def test_48nm_binary_grating_contrast(self):
        c = dict(n=128, size=48., na=.33, wavelength=13.5, source="point",
                 polarization="unpolarized", tmm_on=True, compute_backend="cpu",
                 mask3d_on=False, apo_on=False, jitter_on=False, oob_on=False, flare_on=False)
        mask = np.tile((np.arange(128) < 64).astype(float), (128, 1))
        image = Optics(c, mask).image()
        contrast = (image.max()-image.min())/(image.max()+image.min())
        assert_allclose(contrast, .794805583406, atol=2e-8, rtol=0)

    def test_full_pupil_mean_transmission(self):
        # 与报告的中心场满口径对照，36×80 等面积点，不归一到主光线。
        r = np.sqrt((np.arange(36)+.5)/36)
        xy = (.33*r[:, None]*np.exp(2j*np.pi*np.arange(80)/80)).ravel()
        z = np.sqrt(1-abs(xy)**2)
        for tuned, expected in ((False, .000187942564), (True, .086689867)):
            c = dict(na=.33, tmm_on=True, tuned_coatings=tuned)
            power = clear_power(c, xy.real, xy.imag, z, 0)
            assert_allclose(power.mean(), expected, rtol=1e-7)

    def test_oblique_basis_against_surface_reflections(self):
        # 另一种推导：s、p 先在入射横截面上改变振幅，再将场沿镜面作
        # Householder 反射。这样自动保留镜面切向分量的符号。
        c = dict(tmm_on=True, na=.5, ml_pairs=8, wavelength=13.4, ml_substrate=[1.2, .02])
        uv = np.array([[.4, -.5], [-.7, .3], [.6, .8]])
        point, d, _ = mirror_trace._launch(0., 0., pupil=uv)

        def frame(ray):
            return np.stack([_vectors(*ray.T, p).T for p in ("x", "y")], axis=2)

        field = frame(d)
        for i in range(6):
            point, out, _, _ = mirror_trace._reflect(i, point, d, np.zeros(3), np.eye(3), None)
            normal = d-out
            normal /= np.linalg.norm(normal, axis=1)[:, None]
            s = np.cross(normal, d)
            sine = np.linalg.norm(s, axis=1)
            s /= sine[:, None]
            rs, rp = reflection(_explicit_mirror(c, i), sine)
            proj = s[:, :, None] * s[:, None, :]
            coating = rp[:, None, None]*np.eye(3) + (rs-rp)[:, None, None]*proj
            mirror = np.eye(3) - 2*normal[:, :, None]*normal[:, None, :]
            field = mirror @ coating @ field
            d = out
        expected = frame(d).transpose(0, 2, 1) @ field
        self.assertGreater(np.max(abs(expected[:, 0, 1])), 1e-7)
        x, y = c["na"]*uv.T
        assert_allclose(_six_mirrors(c, x, y), expected, atol=1e-14, rtol=1e-11)
        xyz = np.column_stack((x, y, np.sqrt(1-x*x-y*y)))
        actual = vectors(c, *xyz.T, 0).reshape(2, 3, -1).transpose(2, 1, 0)
        assert_allclose(actual*np.sqrt(2), frame(xyz) @ expected, atol=1e-14, rtol=1e-11)

    def test_physical_na_and_reference_limit(self):
        # 小口径与满口径的同一物理光线相同，高 NA 按参考瞳归一化位置映射。
        uv = np.array([[.2, -.7, 1.], [.6, .3, 0.]])
        inner = _six_mirrors(dict(na=.2), *(.2*uv))
        full = _six_mirrors(dict(na=.33), *(.33*uv))
        assert_allclose(inner, _six_mirrors(dict(na=.33), *(.2*uv)), atol=2e-13)
        self.assertGreater(np.linalg.norm(inner-full), .01)
        assert_allclose(full, _six_mirrors(dict(na=.55), *(.55*uv)), atol=2e-13)

    def test_layer_precedence_bare_and_mask_unchanged(self):
        from litho.imaging import rcwa

        c = dict(ml_pairs=0, ml_substrate=[1.5, .02], tuned_coatings=True)
        x, y = np.array([0., .11]), np.array([0., -.18])
        bare = _six_mirrors(c, x, y)
        self.assertGreater(np.linalg.norm(bare), 0)
        assert_allclose(bare, _six_mirrors(dict(c, ml_pairs=40, ml_layers=[]), x, y))
        custom = dict(c, ml_layers=[dict(n=.9, k=.06, d=4.3)])
        coated = _six_mirrors(custom, x, y)
        self.assertGreater(np.linalg.norm(coated-bare), 1e-6)
        assert_allclose(coated, _six_mirrors(dict(custom, ml_pairs=40, tuned_coatings=False),
                                             x, y), atol=1e-16)
        c.update(ml_pairs=40)
        before = rcwa.clear(c, .3, -.45)
        _six_mirrors(c, x, y)
        self.assertEqual(c, dict(ml_pairs=40, ml_substrate=[1.5, .02], tuned_coatings=True))
        assert_allclose(rcwa.clear(c, .3, -.45), before, rtol=0, atol=0)
        assert_allclose(rcwa.clear(dict(c, tuned_coatings=False), .3, -.45),
                        before, rtol=0, atol=0)

    def test_lossless_and_index_matched(self):
        # n=0.01 的裸基底使所有镜面全反射，s/p 相位仍不同。
        c = dict(tmm_on=True, na=.5, ml_layers=[], ml_substrate=[.01, 0])
        x, y, z = self.xyz
        matrix = _six_mirrors(c, x, y)
        gram = matrix.conj().transpose(0, 2, 1) @ matrix
        assert_allclose(gram, np.broadcast_to(np.eye(2), gram.shape), atol=5e-15, rtol=0)
        assert_allclose(clear_power(c, x, y, z, 0), 1, atol=5e-15, rtol=0)
        c["ml_substrate"][0] = 1.
        assert_allclose(vectors(c, x, y, z, 0), 0, atol=1e-20)

    def test_large_pupil_matches_direct_trace(self):
        rng = np.random.default_rng(48)
        radii = np.sqrt(rng.random(4200))
        radii[:128] = 1.
        points = radii*np.exp(2j*np.pi*rng.random(radii.size))
        points[:5] = [0, 1, -1, 1j, -1j]
        xy = np.array([points.real, points.imag])
        # 圆周、内部、跨块样本，分别验证两张表及开关切换后的缓存命中。
        idx = np.r_[:128, 128:4200:16, 4095:4098, 4199]
        for tuned, na in ((True, .33), (False, .33), (True, .2)):
            with self.subTest(tuned=tuned, na=na):
                c = dict(na=na, tuned_coatings=tuned)
                grid = _six_mirrors(c, *(na*xy))
                self.assertTrue(np.isfinite(grid).all())
                direct = coating_pupil._trace(c, xy[:, idx].T*(na/.33))
                error = np.linalg.norm(grid[idx]-direct, axis=(1, 2))
                self.assertLess(np.max(error/np.linalg.norm(direct, axis=(1, 2))), 5e-8)
                # 同一成像配置的清场与成像批量不同，公共瞳点须完全一致。
                small = _six_mirrors(dict(c, size=1000.), *(na*xy[:, idx]))
                assert_allclose(small, grid[idx], atol=1e-16, rtol=0)
        self.assertEqual(_six_mirrors({}, np.array([]), np.array([])).shape, (0, 2, 2))

    def test_reject_invalid_inputs(self):
        for options in (dict(source_jones=[[[0, 0], [0, 0]]]),
                        dict(source_jones=[[[1, 0], [0, np.inf]]]),
                        dict(jones_map=[[1]]), dict(polarization="bad"),
                        dict(jones_map=_json_map([[np.full((2, 2), np.nan)]]))):
            with self.subTest(options=options), self.assertRaises(ValueError):
                vectors(dict(jones_on=True, **options), *self.xyz, 0)
        for mask in (np.eye(2), np.full((self.k, 2, 2), np.inf)):
            with self.assertRaises(ValueError):
                vectors({}, *self.xyz, 0, mask)
        with self.assertRaises(ValueError):
            vectors({}, [0., 0.], [0.], [1.], 0)


if __name__ == "__main__":
    unittest.main()
