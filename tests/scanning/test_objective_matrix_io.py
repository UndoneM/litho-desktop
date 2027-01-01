"""在项目根目录运行 python -B -m unittest tests.scanning.test_objective_matrix_io。"""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import loadmat, savemat

from tests._paths import temporary_directory
import litho.scanning.objective_matrix as om
import litho.scanning.objective_matrix_io as mio


class ObjectiveMatrixIO(unittest.TestCase):
    def setUp(self):
        tmp = temporary_directory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a = np.arange(64 * 30, dtype=float).reshape(64, 30) / 7

    def check(self, path, expected, units="normalized", fallback="normalized"):
        spec = mio.load(path, fallback)
        self.assertEqual(spec["units"], units)
        np.testing.assert_array_equal(om.matrix(spec), expected)

    def test_round_trip(self):
        rng = np.random.default_rng(184)
        for shape in [(64, 30), (5, 13, 64, 46)]:
            a = rng.standard_normal(shape)
            spec = om.make(a, "physical")
            for ext in ("CSV", "tsv", "txt", "npy", "mat"):
                with self.subTest(shape=shape, ext=ext):
                    path = self.root / ("响应." + ext)
                    mio.save(path, spec)
                    if ext == "npy":
                        np.testing.assert_array_equal(np.load(path, allow_pickle=False), a)
                    elif ext == "mat":
                        np.testing.assert_array_equal(loadmat(path)["S"], a)
                    else:
                        self.assertTrue(path.read_bytes().startswith(b"\xef\xbb\xbf# units=physical"))
                    self.check(path, a, "physical", "physical" if ext == "npy" else "normalized")

    def test_bare_and_missing_piston(self):
        a = np.arange(5 * 13 * 64 * 30).reshape(5, 13, 64, 30)
        a[:, :, 0] = 0
        for data in (a[0, 0], a):
            short = data[..., 1:, :]
            for ext in ("txt", "npy", "mat"):
                with self.subTest(shape=data.shape, ext=ext):
                    path = self.root / ("裸." + ext)
                    if ext == "npy":
                        np.save(path, short, allow_pickle=False)
                    elif ext == "mat":
                        savemat(path, {"S": short}, do_compression=True)
                    else:
                        np.savetxt(path, short.reshape(-1, 30), fmt="%d")
                    self.check(path, data, "physical", "physical")

    def test_labeled_z2(self):
        path = self.root / "z.csv"
        mio.save(path, om.make(self.a))
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        self.assertEqual(lines[1], "Z," + ",".join(om.CHANNELS[:30]))
        del lines[2]
        path.write_text("\n".join(lines), encoding="utf8")
        expected = self.a.copy()
        expected[0] = 0
        self.check(path, expected, fallback="physical")
        path.write_text("\n".join(lines[2:]), encoding="utf8")
        self.check(path, expected)

    def test_field_order(self):
        path = self.root / "grid.tsv"
        mio.save(path, om.make(np.zeros((5, 13, 64, 30))))
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        self.assertTrue(lines[2].startswith("-0.8\t-12\tZ1\t"))
        self.assertTrue(lines[66].startswith("-0.8\t-10\tZ1\t"))
        self.assertTrue(lines[-1].startswith("0.8\t12\tZ64\t"))
        lines[2], lines[66] = lines[66], lines[2]
        path.write_text("\n".join(lines), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "坐标"):
            mio.load(path)

    def test_invalid_text(self):
        path = self.root / "bad.csv"
        mio.save(path, om.make(self.a))
        source = path.read_text(encoding="utf-8-sig")
        for old, new in [("normalized", "nm"), ("M1_Tx", "M1_Ty"), ("Z3,", "Z2,"),
                         ("Z1,0.0,", "Z1,,"), ("Z1,0.0,", "Z1,1j,"),
                         ("Z1,0.0,", "Z1,NaN,"), ("Z1,0.0,", "Z1,1e999,"),
                         ("Z1,0.0,", "Z1,")]:
            with self.subTest(old=old, new=new):
                path.write_text(source.replace(old, new, 1), encoding="utf8")
                with self.assertRaises(ValueError):
                    mio.load(path)

    def test_invalid_binary(self):
        for ext in ("mat", "npy"):
            path = self.root / ("bad." + ext)
            for a in (self.a.astype(complex), self.a.astype(bool), self.a.T, self.a[:-2],
                      np.full_like(self.a, np.inf), np.full(self.a.shape, "1")):
                with self.subTest(ext=ext, dtype=a.dtype, shape=a.shape):
                    if ext == "mat":
                        savemat(path, {"S": a})
                    else:
                        np.save(path, a, allow_pickle=False)
                    with self.assertRaises(ValueError):
                        mio.load(path)
        path = self.root / "missing.mat"
        savemat(path, {"matrix": self.a})
        with self.assertRaisesRegex(ValueError, "S"):
            mio.load(path)

    def test_limits_before_loading(self):
        path = self.root / "bad.npy"
        for shape, dtype in [((64, 30), "|O"), ((10**10, 30), "<f8")]:
            with path.open("wb") as stream:
                np.lib.format.write_array_header_1_0(
                    stream, dict(shape=shape, descr=dtype, fortran_order=False))
            with patch.object(np, "load") as reader, self.assertRaises(ValueError):
                mio.load(path)
            reader.assert_not_called()
        with path.open("wb") as stream:
            stream.truncate(16 * 1024**2 + 1)
        with self.assertRaisesRegex(ValueError, "过大"):
            mio.load(path)

    def test_compressed_mat_limit(self):
        path = self.root / "large.mat"
        savemat(path, {"S": self.a, "extra": np.zeros(17000000, dtype="u1")},
                do_compression=True)
        with self.assertRaisesRegex(ValueError, "16 MiB"):
            mio.load(path)

    def test_excel_and_channel_only_header(self):
        path = self.root / "excel.csv"
        np.savetxt(path, self.a, delimiter=",", comments="",
                   header="# units=physical" + "," * 29 + "\n" + ",".join(om.CHANNELS[:30]))
        self.check(path, self.a, "physical")

    def test_mat73(self):
        import h5py
        path = self.root / "grid.mat"
        a = np.arange(5 * 13 * 64 * 46).reshape(5, 13, 64, 46)
        with h5py.File(path, "w") as f:
            f["S"] = a.T
            f["units"] = np.array([ord(c) for c in "physical"], dtype="u2")[:, None]
        self.check(path, a, "physical")

    def test_invalid_options(self):
        with self.assertRaises(ValueError):
            mio.save(self.root / "bad.xls", om.make(self.a))
        with self.assertRaises(ValueError):
            mio.load(self.root / "bad.npy", units="other")


if __name__ == "__main__":
    unittest.main()
