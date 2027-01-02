"""python -m unittest tests.scanning.test_scan_dense_xyz
python -m tests.scanning.test_scan_dense_xyz --bench [54fc04a]
"""
import hashlib
from pathlib import Path
import sys
from time import perf_counter
import unittest
from unittest.mock import patch

import numpy as np

from tests._paths import temporary_directory


def points(n):
    rng = np.random.default_rng(187)
    r = 149*np.sqrt(rng.random(n))
    t = rng.uniform(-np.pi, np.pi, n)
    x, y = r*np.cos(t), r*np.sin(t)
    return np.c_[x, y, 9e7 + np.sin(x/20)*80 + y*.04]


class DenseXYZTests(unittest.TestCase):
    def test_evaluate_promotes_before_horner(self):
        import litho.scanning.scan as scan
        curves = np.random.default_rng(187).normal(size=(10, 7, 3)).astype(np.float32)
        for dtype in (np.float32, np.float64):
            u = np.linspace(-.1, 1.1, 5525, dtype=dtype).reshape(65, 85)
            t = np.clip(u*len(curves), 0, len(curves))
            segment = np.minimum(t.astype(int), len(curves)-1)
            r = (t-segment)[..., None]
            expected = curves[segment, 6]
            for i in range(5, -1, -1):
                expected = expected*r + curves[segment, i]
            actual = scan._evaluate(curves, u)
            self.assertEqual(actual.dtype, expected.dtype)
            np.testing.assert_array_equal(actual, expected)

    def test_direct_cache_readonly_views(self):
        import litho.scanning.scan as scan
        import litho.scanning.wafer_inputs as w
        a = points(10002)
        p = dict(scan.DEFAULTS, surface="xyz", xyz=w._pack_xyz(a))
        first = scan.surface(p)
        x, y = a[:20, :2].T
        expected = first(x, y)
        tree = first._tree
        for array in (first._z, tree.data, tree.indices, tree.mins, tree.maxes):
            self.assertFalse(array.flags.writeable)
            with self.assertRaises(ValueError):
                array.flat[0] = 0
            with self.assertRaises(ValueError):
                array.setflags(write=True)
            array.shape = (1, -1)
        second = scan.surface(p)
        self.assertTrue(np.shares_memory(first._z, second._z))
        self.assertTrue(np.shares_memory(tree.indices, second._tree.indices))
        self.assertEqual(second._tree.indices.shape, (len(a),))
        self.assertEqual(second._tree.data.shape, (len(a), 2))
        self.assertEqual(second._z.shape, (len(a),))
        np.testing.assert_array_equal(second(x, y), expected)

    def test_cache_inputs_and_isolation(self):
        import litho.scanning.scan as scan
        import litho.scanning.scatter_surface as scatter_surface
        import litho.scanning.wafer_inputs as w
        a = points(10001)
        a[0, :2] = 0
        p = dict(scan.DEFAULTS, surface="xyz", xyz=w._pack_xyz(a))
        v = w.xyz_array(p["xyz"])
        self.assertFalse(v.flags.writeable)
        v.shape = (-1,)
        np.testing.assert_array_equal(w.xyz_array(p["xyz"]), a)
        with patch.object(scatter_surface, "build", wraps=scatter_surface.build) as build:
            stopped = False
            first = scan.surface(p, cancel=lambda: stopped)
            stopped = True
            second = scan.surface(p)
            self.assertEqual(second(0, 0), a[0, 2])
            with self.assertRaises(InterruptedError):
                first(0, 0)
            self.assertIsNot(first, second)
            self.assertEqual(build.call_count, 1)
            with self.assertRaises(InterruptedError):
                scan.surface(p, cancel=lambda: True)
            sig = scan._signature({}, p)
            a[0, 2] = np.nextafter(a[0, 2], np.inf)
            p["xyz"].update(w._pack_xyz(a))
            self.assertNotEqual(sig, scan._signature({}, p))
            self.assertEqual(scan.surface(p)(0, 0), a[0, 2])
            self.assertNotEqual(second(0, 0), a[0, 2])
            p["xyz_method"] = "fit"
            fit = scan.surface(p)
            expected = fit.coeff.copy()
            fit.coeff[:] = 0
            np.testing.assert_array_equal(scan.surface(p).coeff, expected)
            p["degree"] = 6
            self.assertEqual(scan.surface(p).coeff.shape, (7, 7))
            self.assertEqual(build.call_count, 4)
            p["xyz"]["count"] -= 1
            with self.assertRaises(ValueError):
                scan.surface(p)

    def test_parallel_matches_scalar_and_ties(self):
        import litho.scanning.scatter_surface as scatter_surface
        a = points(12000)
        a[:10, :2] = 0
        model = scatter_surface.build(a, "direct", None)
        xy = points(5000)[:, :2].copy()
        xy[:10] = 0
        xy[10:] += .000001
        np.testing.assert_array_equal(model(*xy.T),
                                      np.concatenate([model(*part.T) for part in np.array_split(xy, 5)]))
        for i in (0, 17, 4999):
            self.assertEqual(model(*xy[i]), model(*xy.T)[i])

    def test_full_fields_match_independent_designs(self):
        import litho.scanning.scan as scan
        config = dict(extent="custom", centers=[[-52, 0], [-26, 0], [0, 0], [26, 0], [52, 0]],
                      route="alternate", surface="poly", samples=7, pre=.5)
        original = scan._fit

        def independent(*args, **kwargs):
            return original(*args[:-1], **kwargs)  # disable design cache, keep the MA/MSD ratio

        for sub in (1, 3):
            c = {"scan12c": dict(config, sub=sub)}
            actual = scan.run(c)
            with patch.object(scan, "_fit", independent):
                expected = scan.run(c)
            for key in ("trajectory", "curves", "ma", "msd", "nce"):
                np.testing.assert_array_equal(actual[key], expected[key])


def benchmark(directory):
    import litho.scanning.scan as scan
    import litho.scanning.wafer_inputs as w

    def timed(label, func, n=3):
        elapsed = []
        for _ in range(n):
            start = perf_counter()
            result = func()
            elapsed.append(round(1000*(perf_counter()-start), 4))
        print(label, elapsed, "ms", flush=True)
        return result

    path = directory/"points.csv"
    np.savetxt(path, points(640000), fmt="%.12f", delimiter=",", header="x_mm,y_mm,z_nm", comments="")
    p = timed("CSV", lambda: w.load_surface(path))
    a = timed("decode", lambda: w.xyz_array(p["xyz"]), 4)
    print(a.shape, hashlib.sha256(a).hexdigest())
    c = {"scan12c": p}
    timed("signature", lambda: scan._signature(c, scan.options(c)))
    for method in ("direct", "fit"):
        p["xyz_method"] = method
        plan = timed(method, lambda: scan.run(c), 4)
        exposure = timed("exposure", lambda: scan.run(c, grid="exposure", planned=plan))
        for res in (plan, exposure):
            h = hashlib.sha256()
            for key in ("height", "nce", "ma", "msd", "focus_ma", "focus_msd", "time"):
                h.update(res[key])
            for key in ("curves", "trajectory", "stage_commands"):
                for array in res[key]:
                    h.update(array)
            print(res["grid"], len(res["fields"]), res["model"].count, h.hexdigest())


if __name__ == "__main__":
    if sys.argv[1:2] == ["--bench"]:
        with temporary_directory() as folder:
            if len(sys.argv) > 2:
                from tests._legacy import legacy_modules
                with legacy_modules(sys.argv[2], "wafer_inputs", "scatter_surface", "scan"):
                    benchmark(Path(folder))
            else:
                benchmark(Path(folder))
    else:
        unittest.main()
