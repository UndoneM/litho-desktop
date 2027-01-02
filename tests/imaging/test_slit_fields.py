"""狭缝单场曝光与原积分的逐像素回归，使用小型 CPU 算例。"""
from copy import deepcopy
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from litho.imaging import mirror_trace, zernike
from litho.imaging.focus_drift import centroid_nm
from litho.imaging.optics import Optics
from litho.imaging.slit_fields import field_config, trace_coeff


class SlitFields(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:32, :32]
        self.mask = ((abs(x-13) < 6) & (abs(y-17) < 4)).astype(float)
        self.c = dict(n=32, size=120., na=.25, compute_backend="cpu", mask3d_on=False,
                      source="custom", source_points=[[.16, -.21, 1.], [-.28, .32, 3.]],
                      scan_count=5, profile="custom", weights=[2, 0, 1, 6, 3],
                      coeff=[.5, .12, -.18, .25]+[0.]*60,
                      field_coeff=[[0., -.17, .35]+[0.]*61, [0., .2, -.15]+[0.]*61],
                      drift_x=3.5, drift_y=-4.1, scan_tilt=26., focus=-19.,
                      jitter=1.4, pupil_map=[[.72, .9], [1., .83]])

    def check_images(self, c, mask=None):
        if mask is None:
            mask = self.mask
        focuses = [c["focus"], 0., 31.]
        expected = Optics(c, mask).images(focuses)
        rebuilt = np.zeros_like(expected)
        for i, (_, weight, _) in enumerate(zernike.fields(c)):
            single = field_config(c, i)
            self.assertEqual(single["focus"], c["focus"])
            engine = Optics(single, mask)
            self.assertEqual(list(engine.fields.values()), [1.])
            rebuilt += weight*engine.images(focuses)
        assert_allclose(rebuilt, expected, rtol=0, atol=2e-12)

    def test_resample_and_drift_including_dark_row(self):
        original = deepcopy(self.c)
        self.check_images(self.c)
        for i, (pos, _, coeff) in enumerate(zernike.fields(self.c)):
            single = field_config(self.c, np.int64(i))
            params, = Optics(single, self.mask).fields
            assert_array_equal(params[0], [0., *coeff[1:]])
            assert_array_equal(params[1:], pos*np.array([3.5, -4.1, 26.]))
            # 独立用原网格仅点亮这一行，零权点也要能单独曝光。
            ref = dict(self.c, weights=np.eye(5)[i])
            assert_allclose(Optics(single, self.mask).image(-19.),
                            Optics(ref, self.mask).image(-19.), rtol=0, atol=1e-14)
        self.assertEqual(self.c, original)

    def test_index_and_scan_off(self):
        for i in (-1, 5):
            with self.assertRaises(IndexError):
                field_config(self.c, i)
        for i in (True, np.bool_(False), 1., "2"):
            with self.assertRaises(TypeError):
                field_config(self.c, i)
        c = dict(self.c, scan_on=False, dynamic_coating=True, tmm_on=True,
                 slit_map_on=True, slit_column=9)
        self.check_images(c)
        with self.assertRaises(IndexError):
            field_config(c, 1)

    def test_trace_and_dynamic_coating(self):
        slit = np.ones((5, 13))
        slit[:, 8] = [1., 0., 4., 2., 6.]
        c = dict(self.c, slit_map_on=True, slit_column=9, slit_map=slit.tolist(),
                 tmm_on=True, dynamic_coating=True, trace_on=True,
                 mirror_pose=[12., -4., 9., .1, -.25, .3]+[0.]*24)
        self.check_images(c)
        for i, (pos, _, coeff) in enumerate(zernike.fields(c)):
            delta = mirror_trace.wave_delta(c, 4., pos)
            self.assertGreater(np.linalg.norm(delta[1:]), 0.)
            assert_array_equal(trace_coeff(c, pos), delta)
            single = field_config(c, i)
            self.assertEqual((single["_field_x_mm"], single["_slit_pos"]), (4., pos))
            params, = Optics(single, self.mask).fields
            assert_array_equal(params[0][1:], (coeff+delta)[1:])
            assert_allclose(Optics(single, np.ones_like(self.mask)).image(31.),
                            1., rtol=0, atol=2e-14)

        # 显式镀膜 X 不改变原积分的追迹列，关闭公共像差也不关闭镜姿。
        c.update(_field_x_mm=-6., aberration_on=False)
        single = field_config(c, 1)
        self.assertEqual(single["_field_x_mm"], -6.)
        params, = Optics(single, self.mask).fields
        assert_array_equal(params[0][1:], mirror_trace.wave_delta(c, 4., -.4)[1:])
        self.check_images(c)
        for option in (dict(trace_on=False), dict(_trace_applied=True)):
            disabled = dict(c, **option)
            assert_array_equal(trace_coeff(disabled, -.4), np.zeros(64))
            params, = Optics(field_config(disabled, 1), self.mask).fields
            assert_array_equal(params[0], np.zeros(64))

    def test_coating_y_and_fixed_pupil(self):
        c = dict(self.c, tmm_on=True, dynamic_coating=True, aberration_on=False,
                 drift_x=0., drift_y=0., scan_tilt=0., _field_x_mm=6.)
        centers = []
        for i in (0, 4):
            image = Optics(field_config(c, i), self.mask).image(c["focus"])
            ref = Optics(dict(c, weights=np.eye(5)[i]), self.mask).image(c["focus"])
            assert_allclose(image, ref, rtol=0, atol=2e-12)
            centers.append(centroid_nm(image, c["size"])[1])
        self.assertGreater(centers[1]-centers[0], 1e-6)
        self.check_images(c)
        fixed = dict(self.c, tmm_on=True, dynamic_coating=True, _slit_pos=.23)
        self.check_images(fixed)
        self.assertEqual(field_config(fixed, 0)["_slit_pos"], .23)

    def test_measured_jones_precedence(self):
        table = np.zeros((2, 2, 2, 2, 2))
        table[:, :, 0, 0, 0] = [[.6, .8], [.9, .7]]
        table[:, :, 1, 1, 1] = .5
        c = dict(self.c, jones_map=table, jones_on=True, tmm_on=True,
                 source_jones=[[[1, 0], [0, 1]], [[0, 1], [2, 0]]],
                 dynamic_coating=True, ml_pairs=-1)
        self.check_images(c)  # 实测图启用时不应访问无效膜系。
        c.update(jones_on=False, ml_pairs=12)
        self.check_images(c)
        self.assertEqual(field_config(c, 0)["_slit_pos"], -.8)

    def test_dynamic_rcwa(self):
        c = dict(self.c, em_on=True, rcwa_order=2, rcwa_workers=1, rcwa_eig="cpu",
                 source="point", size=96., tmm_on=True, dynamic_coating=True,
                 scan_count=3, profile="gauss")
        self.check_images(c, np.broadcast_to(self.mask[:, 13, None], self.mask.shape))
