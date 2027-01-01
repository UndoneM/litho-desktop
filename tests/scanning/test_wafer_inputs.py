"""python -m unittest tests.scanning.test_wafer_inputs"""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.io import savemat

import litho.scanning.scan as scan
import litho.scanning.wafer_inputs as inputs


class ImportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def csv(self, text):
        path = self.root / "实测.csv"
        path.write_text(text, encoding="utf-8-sig")
        return path

    def mat(self, **data):
        path = self.root / "测点.mat"
        savemat(str(path), data)
        return path

    def test_templates_scan(self):
        settings = {"slit": 3., "sub": 3}
        for kind in ("layout", "slit", "grid"):
            settings.update(getattr(inputs, "load_" + kind)(self.csv(inputs.template_csv(kind))))
        for kind in ("poly", "matrix", "xyz"):
            with self.subTest(kind=kind):
                settings.update(inputs.load_surface(self.csv(inputs.template_csv(kind))))
                self.assertEqual(settings["surface"], kind)
                c = json.loads(json.dumps({"scan12c": settings}, allow_nan=False))
                r = scan.run(c)
                self.assertEqual(r["height"].shape, (6, 65, 17))
                if kind == "xyz":
                    exposure = scan.run(c, grid="exposure")
                    self.assertEqual(exposure["height"].shape, (6, 19, 13))
                self.assertTrue(np.isfinite(r["ma"]).all())
                self.assertEqual(len(r["weights"]), 15)
                self.assertAlmostEqual(sum(r["weights"]), 1.)
                np.testing.assert_allclose(r["grid_dx"], [f.x/45 for f in r["fields"]], atol=1e-10)
                if kind == "xyz":
                    self.assertAlmostEqual(r["model"](50, 0), 6.)
                if kind == "matrix":
                    self.assertEqual(settings["bow"], 0.)

    def test_xyz_units_and_legacy_text(self):
        path = self.csv(".012,-.025,3e-9\n")
        for mode in ("auto", "xyz"):
            result = inputs.load_surface(path, mode=mode)
            self.assertEqual(result, {"surface": "xyz", "xyz": "12.0,-25.0,3.0"})
        result = inputs.load_surface(path, xy_unit="mm", z_unit="nm")
        self.assertEqual(result["xyz"], "0.012,-0.025,3e-09")
        value = "x,y,z\n1，2，3\n\n4 5 6"
        self.assertEqual(inputs.xyz_count(value), 2)
        np.testing.assert_array_equal(inputs.xyz_array(value), [[1, 2, 3], [4, 5, 6]])

    def test_text_fallback_and_validation(self):
        path = self.csv('x_mm,y_mm,z_nm\n"1","2","3"\n# 注释\n4，5，6\n')
        value = inputs.load_surface(path)["xyz"]
        np.testing.assert_array_equal(inputs.xyz_array(value), [[1, 2, 3], [4, 5, 6]])
        for text in ("1,2", "1,2,nan", "1,2,3\nx,y,z", "1,,3"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                inputs.xyz_array(text)
        with self.assertRaises(ValueError):
            inputs.load_surface(self.csv("1,2,3"), mode="xyz")

    def test_xyz_binary_boundary(self):
        points = np.random.default_rng(17).normal(size=(2001, 3))
        for n in (2000, 2001):
            result = inputs.load_surface(self.mat(xyz=points[:n]), mode="xyz",
                                         xy_unit="mm", z_unit="nm")
            self.assertEqual(set(result), {"surface", "xyz"})
            value = json.loads(json.dumps(result))["xyz"]
            self.assertIsInstance(value, str if n == 2000 else dict)
            self.assertEqual(inputs.xyz_count(value), n)
            a = inputs.xyz_array(value)
            self.assertEqual(a.dtype, np.float64)
            np.testing.assert_array_equal(a, points[:n])
        with self.assertRaises(ValueError):
            inputs.xyz_array(dict(value, count=2000))
        with self.assertRaises(ValueError):
            inputs.xyz_array(dict(value, data="!" * len(value["data"])))

    def test_large_xyz(self):
        n = 600_000
        points = np.arange(n * 3, dtype=float).reshape(n, 3)
        points[:, :2] *= 1e-8
        points[:, 2] *= 1e-14
        expected = points * [1e3, 1e3, 1e9]
        for ext, sep in (("csv", ","), ("txt", " "), ("mat", None)):
            with self.subTest(ext=ext):
                path = self.root / ("points." + ext)
                if sep:
                    np.savetxt(path, points, delimiter=sep, fmt="%.17g")
                else:
                    savemat(str(path), {"xyz": points})
                events = []
                result = inputs.load_surface(path, progress=lambda f, m: events.append((f, m)))
                self.assertEqual(result["surface"], "xyz")
                self.assertEqual(set(result), {"surface", "xyz"})
                fractions = [f for f, m in events if m]
                self.assertEqual(fractions, sorted(fractions))
                self.assertEqual((fractions[0], fractions[-1]), (0., 1.))
                self.assertGreater(len(fractions), 2)
                encoded = json.dumps({"scan12c": result}, allow_nan=False)
                self.assertLess(len(encoded), 33 * n)
                value = json.loads(encoded)["scan12c"]["xyz"]
                self.assertEqual(inputs.xyz_count(value), n)
                np.testing.assert_array_equal(inputs.xyz_array(value), expected)

    def test_cancel(self):
        path = self.csv(".001 .002 3e-9\n" * 100000)
        seen = []
        with self.assertRaises(InterruptedError):
            inputs.load_surface(path, cancel=lambda: len(seen) >= 2,
                                progress=lambda f, m: seen.append(f))
        self.assertLess(seen[-1], 1.)
        with self.assertRaises(InterruptedError):
            inputs.load_surface(self.mat(xyz=[[1, 2, 3]]), cancel=lambda: True)

    def test_mixed_units(self):
        path = self.csv("# 测量\nZ [μm],x_m,y(µm)\n0.025,0.05,-1000\n")
        self.assertEqual(inputs.load_surface(path)["xyz"], "50.0,-1.0,25.0")
        path = self.csv("dy_um;x_mm;dx_nm;y_mm\n.002;1;3;4")
        self.assertEqual(inputs.load_grid(path)["grid"], [[1., 4., 3., 2.]])
        self.assertEqual(inputs.load_layout(self.csv("0 0\n26000 0"), xy_unit="um")
                         ["centers"][1], [26, 0])

    def test_three_columns(self):
        path = self.csv("1,2,3\n4,5,6")
        self.assertEqual(inputs.load_surface(path)["surface"], "xyz")
        self.assertEqual(inputs.load_surface(path, mode="matrix")["surface"], "matrix")
        path = self.mat(Z_um=[[.001, .002, .003], [.004, .005, .006]])
        self.assertEqual(inputs.load_surface(path)["matrix"], "1.0,2.0,3.0\n4.0,5.0,6.0")

    def test_mat_vectors_and_mesh(self):
        path = self.mat(X_um=[2000, 3000], Y=[[1], [2]], Z_nm=[1, 3])
        self.assertEqual(inputs.load_surface(path)["xyz"], "2.0,1.0,1.0\n3.0,2.0,3.0")
        path = self.mat(x=[2, 4, 6], y=[5, -5], z=[[11, 12, 13], [14, 15, 16]])
        self.assertEqual(inputs.load_surface(path)["xyz"].splitlines()[3], "2.0,-5.0,14.0")
        self.assertEqual(inputs.load_slit(self.mat(weights=[0, 3, 0]))["samples"], 3)

    def test_mat_tables(self):
        path = self.mat(measured=[[0, 1, 2], [3, 4, 5]])
        self.assertEqual(inputs.load_surface(path)["surface"], "xyz")
        path = self.mat(x=[0, 1], y=[1, 0], dx_um=[[.001, .002], [.003, .004]],
                        dy_nm=[[1, 2], [3, 4]])
        self.assertEqual(inputs.load_grid(path)["grid"][-1], [1, 0, 4, 4])
        path = self.mat(cx_m=[0, .026], cy_m=[0, 0])
        self.assertEqual(inputs.load_layout(path)["centers"], [[0, 0], [26, 0]])

    def test_hdf_dimensions(self):
        try:
            import h5py
        except ImportError:
            self.skipTest("h5py")
        path = self.root / "v73.mat"
        with h5py.File(path, "w") as f:
            f["Z"] = np.arange(6).reshape(3, 2)
        self.assertEqual(inputs.load_surface(path)["matrix"], "0.0,2.0,4.0\n1.0,3.0,5.0")

    def test_interpolation(self):
        grid = [[0, 0, 1, 0], [1, 0, 3, -1], [0, 1, 5, 1]]
        dx, dy = inputs.grid_offsets(grid, [.25, 2], [[.25], [0.]])
        np.testing.assert_allclose(dx, [[2.5, 3], [1.5, 3]])
        np.testing.assert_allclose(dy, [[0, -1], [-.25, -1]])
        np.testing.assert_allclose(inputs.grid_offsets(grid[:1], 10, -5), [1, 0])
        grid[2][:2] = [2, 0]
        np.testing.assert_allclose(inputs.grid_offsets(grid, 1.8, 0), [5, 1])

    def test_invalid(self):
        for loader, data in (
            (inputs.load_surface, "x_cm,y,z\n1,2,3"),
            (inputs.load_surface, "x,y,z\n0,1,nan"),
            (inputs.load_surface, "0,1,2\n1,2"),
            (inputs.load_surface, "i,j,c\n2,5,1"),
            (inputs.load_surface, "matrix_um\n1,2\n3,4"),
            (inputs.load_grid, "1,2,3,4\n1,2,5,6"),
            (inputs.load_layout, "0,0\n0,0"),
            (inputs.load_slit, "0,0"),
            (inputs.load_slit, "1,-1"),
            (inputs.load_slit, "1\n"*42),
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                loader(self.csv(data))


if __name__ == "__main__":
    unittest.main()

