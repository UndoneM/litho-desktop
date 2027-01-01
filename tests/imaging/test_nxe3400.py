"""Independent geometry checks on reference source directions."""
import unittest
import numpy as np

from litho.imaging.nxe3400 import MODES, samples


class PupilGeometry(unittest.TestCase):
    def test_angular_moments(self):
        # An axisymmetric circle has <r^2>=(r_in^2+r_out^2)/2.
        for i, r2 in ((1, (.65**2+.9**2)/2), (2, (.2**2+.65**2)/2),
                      (3, (.2**2+.9**2)/2), (13, .1), (14, .5)):
            x, y, w = samples(f"nxe{i:02}", 100).T
            self.assertAlmostEqual(w @ (x*x+y*y), r2, places=12)
        for key in MODES:
            for count in (12, 100, 4096):
                p = samples(key, count)
                n = len(p)//2
                np.testing.assert_allclose(p[:n, :2], -p[n:, :2], atol=2e-14)
                self.assertEqual(len(np.unique(p[:,2])), 1)
                self.assertAlmostEqual(p[:,2].sum(), 1.)

    def test_angles(self):
        for i, angle in [(6, 90), (7, 0), (11, 90), (12, 0),
                         (15, 120), (16, 60), (17, 30), (18, -30),
                         (19, 112), (20, 68), (21, 22), (22, -22)]:
            x, y, w = samples(f"nxe{i:02}", 100).T
            local = (x+1j*y)*np.exp(-1j*np.deg2rad(angle))
            self.assertAlmostEqual((w @ local**2).imag, 0.)
            self.assertGreater((w @ local**2).real, .1)
            if i >= 11:
                # The 26 nm reference grating must pass at least one first order.
                d = 13.5/(.33*26)
                self.assertTrue(np.all(np.minimum(abs(local+d), abs(local-d)) <= 1.))

    def test_input_limits_and_isolation(self):
        for key in MODES:
            a = samples(key, 65536)
            self.assertLessEqual(len(a), 65536)
            self.assertTrue(np.all(np.hypot(*a[:,:2].T) <= 1+1e-14))
            a[0] = np.nan
            self.assertTrue(np.isfinite(samples(key, 16)).all())
        for name, count in [('nxe00', 10), ('nxe23', 10), ('nxe12', 0), ('nxe12', 65537)]:
            with self.assertRaises(ValueError):
                samples(name, count)


if __name__ == "__main__":
    unittest.main()
