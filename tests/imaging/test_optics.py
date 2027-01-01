"""在项目目录运行 python -m unittest -v tests.imaging.test_optics。仅用合成解析图形。"""
import unittest
import numpy as np
from numpy.testing import assert_allclose
import litho.imaging.source as source
from litho.imaging.optics import Optics, _shadow


class Imaging(unittest.TestCase):
    def setUp(self):
        self.c = dict(n=128, size=160, wavelength=10, na=.5, source="point",
                      apo_on=False, mask3d_on=False, flare_on=False, oob_on=False)
        self.y, self.x = np.mgrid[:128, :128] - 63.5
        self.one = np.ones_like(self.x)

    def engine(self, mask, **options):
        return Optics(self.c | options, mask)

    def test_clear_dark_and_weights(self):
        c = dict(n=128, source="custom", source_points=[[0, 0, 1], [.6, .8, 3]],
                 polarization="unpolarized", jitter=2, pupil_map=[[.8, .7], [.9, 1]])
        for amplitude in (0, 1, .3j):
            o = Optics(c, self.one * amplitude)
            assert_allclose(o.image(20), abs(amplitude)**2, atol=1e-13)
            assert_allclose(np.einsum("i,ijk->jk", source.samples(c)[:, 2],
                                      o.components(20)), o.image(20), atol=1e-13)

    def test_two_beams(self):
        # 第 8 级恰在瞳缘，第 9 级被阻断。解析解同时检验复振幅、离焦符号与偏振。
        phi = -2*np.pi*8*self.y/128
        a = .4 + .3j*np.exp(1j*phi) + .2*np.exp(-2j*np.pi*9*self.x/128)
        z = np.sqrt(.75)
        for pol, contrast in (("scalar", 1), ("x", 1), ("y", z), ("unpolarized", (1+z)/2)):
            o = self.engine(a, polarization=pol)
            for f, result in zip([-17, 0, 37], o.images([-17, 0, 37])):
                ref = .25 - .24*contrast*np.sin(phi+2*np.pi*f*(1-z)/10)
                assert_allclose(result, ref, atol=2e-14, rtol=0)

    def test_piston_preserves_relative_phase(self):
        # 大活塞应完全抵消，微小的倾斜和离焦相位差仍须保留。
        phi = -2*np.pi*4*self.x/128
        mask = .5 + .25*np.exp(1j*phi)
        coeff = [2.**40, .071] + [0.]*62
        phase = 2*np.pi/10*(.071 + 19*(1-np.sqrt(15/16)))
        expected = .3125 + .25*np.cos(phi+phase)
        assert_allclose(self.engine(mask, coeff=coeff).image(19), expected,
                        atol=2e-14, rtol=0)

    def test_dense_incoherent_sums(self):
        # 同一零焦面重复积分时，归一化强度应与单次曝光一致。
        mask = .5 + .25*np.exp(-2j*np.pi*4*self.x/128)
        for options in (dict(source="custom", source_points=[[0, 0, 1]]*1500),
                        dict(scan_count=3000, profile="flat")):
            with self.subTest(keys=list(options)):
                assert_allclose(self.engine(mask, **options).image(), abs(mask)**2,
                                atol=5e-15, rtol=0)

    def test_scan_period_and_opposite_pupil_edges(self):
        # 源在负瞳缘，零级和 +16 级落在相对的两端，离焦相位相同。
        # 横向漂移覆盖一个完整周期时，条纹应在积分后消失。
        phi = -2*np.pi*16*self.x/128
        mask = .5 + .25*np.exp(1j*phi)
        opts = dict(source="custom", source_points=[[-1, 0, 1]],
                    polarization="x", profile="flat")
        expected = .3125 + .125*np.cos(phi)
        assert_allclose(self.engine(mask, **opts).image(37), expected,
                        atol=1e-14, rtol=0)
        scan = self.engine(mask, **opts, drift_x=5, scan_count=257)
        assert_allclose(scan.image(37), .3125, atol=5e-15, rtol=0)

    def test_pupil_and_source_sign(self):
        a = .5 + .25*np.exp(-2j*np.pi*4*self.x/128)
        o = self.engine(a, source="custom", source_points=[[.75, 0, 1], [-.75, 0, 3]])
        assert_allclose(o.components()[0], .25, atol=1e-14)
        assert_allclose(o.components()[1], abs(a)**2, atol=1e-14)
        # 纵向振幅斜坡在中心为 0.5，在 +0.5 为 0.75
        b = a.T
        p = self.engine(b, pupil_map=[[0, 0], [1, 1]])
        assert_allclose(p.image(), abs(.5+1.5*(b-.5))**2, atol=1e-14)
        assert_allclose(self.engine(b, apo_on=True, apo_edge=.6).image(),
                        abs(.5+.9*(b-.5))**2, atol=1e-14)

    def test_scan_tilt(self):
        # Fringe Z3=2y，1 nm 系数使像向 +Y 平移 4 nm
        a = .5 + .3*np.cos(2*np.pi*self.y/128)
        coeff = [0.]*64
        coeff[2] = 1
        shifted = (.5+.3*np.cos(2*np.pi*(self.y/128-4/160)))**2
        opts = dict(scan_count=2, field_coeff=[[0.]*64, coeff],
                    profile="custom", weights=[1, 3])
        assert_allclose(self.engine(a, **opts).image(), .25*a*a+.75*shifted, atol=1e-14)
        assert_allclose(self.engine(a, **opts, aberration_on=False).image(), a*a, atol=1e-14)

    def test_filters(self):
        wave = np.exp(-2j*np.pi*2*self.x/128)
        o = self.engine(.6+.2*wave, jitter=3, flare_on=True, flare=.4,
                        flare_sigma=11, oob_on=True, oob=.2)
        r = 2*np.pi**2*(2/160)**2
        gain = np.exp(-9*r)*(.6+.4*np.exp(-121*r))/1.2
        assert_allclose(o.image(), .4+.24*gain*wave.real, atol=1e-14)

    def test_shadow_periodic(self):
        a = self.one*1j
        a[:, -1] = 0
        for direction in (1, -1):
            for width in (.5, 1.5, 2.5, 5.5):
                b = _shadow(a, dict(mag=1, mask_height=width, angle=45*direction), 1)
                ref = a.copy()
                for j in range(1, int(width)+2):
                    ref[:, (-1+direction*j)%128] *= max(0, j-width)
                assert_allclose(b, ref, atol=2e-14)

    def test_full_fft_reference(self):
        rng = np.random.default_rng(451)
        a = rng.random(self.x.shape)*np.exp(2j*np.pi*rng.random(self.x.shape))
        v, u = np.meshgrid(np.fft.fftfreq(128)*128, np.fft.fftfreq(128)*128, indexing="ij")
        points = [[.6, .8, .2], [-.41, .27, .8]]
        for size in (160, 241.5, 639.99):
            engine = self.engine(a, source="custom", source_points=points, size=size)
            expected = np.zeros_like(self.x)
            for sx, sy, weight in points:
                r2 = (u*20/size+sx)**2 + (v*20/size+sy)**2
                ok = r2 <= 1+1e-12
                pupil = np.zeros_like(a)
                pupil[ok] = np.exp(2j*np.pi*4.7*(1-np.sqrt(1-.25*r2[ok])))
                expected += weight*abs(np.fft.fft2(np.fft.ifft2(a)*pupil))**2
            assert_allclose(engine.image(47), expected, atol=2e-14, rtol=1e-13)
            assert_allclose(np.einsum("i,ijk->jk", [.2, .8], engine.components(47)),
                            expected, atol=2e-14, rtol=1e-13)

    def test_cache_cancel_and_bounds(self):
        a = self.one.copy()
        o = self.engine(a)
        a[:] = 0
        o.image()[:] = 0
        assert_allclose(o.image(), 1)
        with self.assertRaises(InterruptedError):
            Optics(self.c, a, cancel=lambda: True)
        for option in (dict(na=0), dict(size=640), dict(wavelength=np.nan),
                       dict(pupil_map=[[0]]), dict(flare_on=True, flare=1.1)):
            with self.assertRaises(ValueError):
                self.engine(a, **option)
        with self.assertRaises(ValueError):
            o.image(np.inf)
        with self.assertRaises(ValueError):
            self.engine(a[:1])
        assert_allclose(self.engine(a+1, size=1).image(), 1)


if __name__ == "__main__":
    unittest.main()

