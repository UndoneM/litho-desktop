"""散点面形回归测试。使用已换算的 mm、mm、nm 数据。"""
import unittest

import numpy as np

from litho.scanning.scatter_surface import build


def cloud(n):
    rng = np.random.default_rng(81)
    r = np.sqrt(rng.random(n))*150
    t = rng.uniform(-np.pi, np.pi, n)
    return np.column_stack((r*np.cos(t), r*np.sin(t), rng.normal(size=n)))


class ScatterTests(unittest.TestCase):
    def test_web_eight_neighbors(self):
        a = cloud(63)
        model = build(a, "direct", None)
        self.assertIsNone(model.coeff)
        self.assertFalse(model.square)
        self.assertEqual(model.rms, 0.)
        self.assertEqual(model.pv, np.ptp(a[:, 2]))
        x = np.array([-200., 0., 67.])[:, None]
        y = np.array([0., 86.])
        expected = []
        for u, v in zip(*[b.ravel() for b in np.broadcast_arrays(x, y)]):
            d = (u-a[:, 0])**2+(v-a[:, 1])**2
            k = np.argsort(d)[:8]
            expected.append(np.average(a[k, 2], weights=1/d[k]))
        np.testing.assert_allclose(model(x, y), np.reshape(expected, (3, 2)), atol=1e-14)
        np.testing.assert_array_equal(model(*a[:, :2].T), a[:, 2])

    def test_boundary_and_measurement_hits(self):
        a = np.array([[0, 0, 2], [150, 0, 5], [0, -150-1e-9, 7],
                      [150+1e-8, 0, 100], [np.nan, 0, 4], [0, 0, np.inf]])
        m = build(a, "direct", 3)
        self.assertEqual(m.count, 3)
        self.assertEqual(m.pv, 5)
        a[:] = 0
        self.assertEqual(float(m(150, 0)), 5)
        self.assertAlmostEqual(float(m(75, 0)), (2+5+7/5)/2.2, places=10)
        self.assertTrue(np.isnan(m([0, np.nan], 0)[1]))
        self.assertEqual(m([], 0).shape, (0,))
        close = build([[0, 0, 0], [2e-10, 0, 10], [0, 1, 0]], "direct", 2)
        self.assertEqual(float(close(9e-11, 0)), 0.)
        self.assertAlmostEqual(float(close(1e-10, 0)), 5.)

    def test_block_qr_large_datum(self):
        a = cloud(35001)
        u, v = a[:, :2].T/150
        a[:, 2] = 99999980 + .003*u**4*v**2 - .02*v + .00001*a[:, 2]
        terms = [(d-j, j) for d in range(7) for j in range(d+1)]
        design = np.column_stack([u**i*v**j for i, j in terms])
        z = a[:, 2]-a[0, 2]
        c = np.linalg.lstsq(design, z, rcond=None)[0]
        rms = np.mean((design @ c-z)**2)**.5
        c[0] += a[0, 2]
        m = build(np.vstack((a, [151, 0, 0], [0, np.nan, 0])), "fit", 6)
        self.assertEqual(m.count, len(a))
        self.assertFalse(m.square)
        self.assertAlmostEqual(m.rms, rms, places=14)
        self.assertEqual(m.pv, np.ptp(a[:, 2]))
        np.testing.assert_allclose(m.coeff[tuple(np.array(terms).T)], c, atol=1e-13)
        np.testing.assert_allclose(m(a[:10, 0], a[:10, 1]), design[:10] @ c,
                                   rtol=0, atol=1e-7)

    def test_validation(self):
        for a in (cloud(5), np.zeros((20, 3)), np.column_stack([np.arange(40)]*3)):
            with self.assertRaisesRegex(ValueError, "片内测点不足或分布退化"):
                build(a, "fit", 2)
        for a, method, degree in ((cloud(2), "direct", 2), (cloud(50), "fit", 7),
                                  (cloud(3), "unknown", 2), (np.zeros((4, 2)), "fit", 2),
                                  (np.full((3, 3), [0, 0, 1e9]), "direct", 2)):
            with self.assertRaises(ValueError):
                build(a, method, degree)

    def test_progress_and_cancel(self):
        a = cloud(40000)
        for method in ("fit", "direct"):
            steps = []

            def report(fraction, message):
                self.assertTrue(message)
                steps.append(fraction)

            with self.assertRaises(InterruptedError):
                build(a, method, 3, lambda: len(steps) >= 2, report)
            steps.clear()
            model = build(a, method, 3, progress=report)
            self.assertEqual((steps[0], steps[-1]), (0., 1.))
            self.assertEqual(steps, sorted(steps))
            steps.clear()
            with self.assertRaises(InterruptedError):
                model(a[:, 0], 0, cancel=lambda: len(steps) >= 2, progress=report)
            self.assertLess(steps[-1], 1.)

    def test_600k(self):
        a = cloud(600000)
        m = build(a, "direct", 6)
        self.assertEqual(m.count, len(a))
        sample = a[::11]
        np.testing.assert_array_equal(m(*sample[:, :2].T), sample[:, 2])
        fit = build(a, "fit", 6)
        self.assertEqual(fit.count, len(a))
        self.assertAlmostEqual(fit.rms, 1., delta=.01)


if __name__ == "__main__":
    unittest.main()
