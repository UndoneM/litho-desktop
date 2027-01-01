"""用独立平面波相位和几何像面位移约束穿焦方向。"""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from litho.core import precision
from litho.imaging import layout
from litho.imaging.optics import Optics
from tests.imaging.test_mirror_trace import _reference_fit


class ThroughFocusSign(unittest.TestCase):
    def test_two_plane_waves_at_physical_wafer_plane(self):
        # +Z 从物镜指向晶圆。两束波在 Z=0 相差 π/2，保留各自的绝对传播相位。
        n, size, wavelength = 128, 48., 13.5
        k = 2*np.pi/wavelength
        kx = -2*np.pi/size
        kz = np.sqrt(k*k-kx*kx)
        quarter = np.pi/(2*(k-kz))
        x = np.arange(n)*size/n
        oblique = 1j*np.exp(1j*kx*x)
        mask = np.tile((1+oblique)/2, (n, 1))
        c = dict(n=n, size=size, wavelength=wavelength, na=.33, source="point",
                 polarization="scalar", mask3d_on=False, apo_on=False, jitter_on=False,
                 flare_on=False, oob_on=False, trace_on=False, scan_on=False)
        op = Optics(c, mask)
        for f, origin in ((-quarter, 1.), (0., .5), (quarter, 0.)):
            with self.subTest(focus=f):
                z = -f
                expected = abs((np.exp(1j*k*z)+oblique*np.exp(1j*kz*z))/2)**2
                image = op.image(f)
                self.assertAlmostEqual(image[0, 0], origin, places=13)
                assert_allclose(image, np.broadcast_to(expected, image.shape), atol=2e-14, rtol=0)

        # 两个等宽分区只点亮 +0.5，扫描倾斜与绝对焦移必须同向叠加。
        slit = dict(c, scan_on=True, scan_count=2, profile="custom",
                    weights=[0., 1.], scan_tilt=quarter)
        assert_allclose(Optics(slit, mask).image(quarter/2), op.image(quarter),
                        atol=2e-14, rtol=0)

    def test_m6_refocus_matches_geometric_image_plane(self):
        # V 线沿 Y 连续，排除 M6 轴向运动伴随的 Y 向像移。保留 RCWA 复相位。
        c = precision.benchmark()
        mask = layout.raster(c)
        reference = Optics(c, mask).image()
        for stroke in (-50., 50.):
            with self.subTest(tz_nm=stroke):
                pose = np.zeros(30)
                pose[26] = stroke
                # 只取独立射线截距拟合的最小弥散面，不用 OPD 或 Z4 预测焦移。
                _, displacement = _reference_fit(0., 0., pose, 16, 40)
                dz = displacement[2]
                self.assertGreater(dz*stroke, 0.)
                op = Optics(dict(c, mirror_pose=pose.tolist()), mask)

                def rms(f):
                    return np.sqrt(np.mean((op.image(f)-reference)**2))

                self.assertLess(rms(-dz), .001)
                self.assertGreater(rms(dz), .1)
                focuses = np.arange(-100., 101.)
                best = min(focuses, key=rms)
                self.assertAlmostEqual(best, -dz, delta=1.)
