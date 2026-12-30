"""python -m unittest test_wafer_inputs"""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.io import savemat

import scan
import wafer_inputs as inputs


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
        settings = {"mesh": 3, "slit": 3., "sub": 3}
        for kind in ("layout", "slit", "grid"):
            settings.update(getattr(inputs, "load_" + kind)(self.csv(inputs.template_csv(kind))))
        for kind in ("poly", "matrix", "xyz"):
            with self.subTest(kind=kind):
                settings.update(inputs.load_surface(self.csv(inputs.template_csv(kind))))
                self.assertEqual(settings["surface"], kind)
                c = json.loads(json.dumps({"scan12c": settings}, allow_nan=False))
                r = scan.run(c)
                self.assertEqual(r["height"].shape, (6, 3, 13))
                self.assertTrue(np.isfinite(r["ma"]).all())
                self.assertEqual(len(r["weights"]), 15)
                self.assertAlmostEqual(sum(r["weights"]), 1.)
                np.testing.assert_allclose(r["grid_dx"], [f.x/45 for f in r["fields"]], atol=1e-10)
                if kind == "xyz":
                    self.assertAlmostEqual(r["model"](50, 0), 6.)
                if kind == "matrix":
                    self.assertEqual(settings["bow"], 0.)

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

