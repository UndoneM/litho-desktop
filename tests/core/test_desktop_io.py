"""python -B -m unittest tests.core.test_desktop_io"""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PySide6.QtGui import QImage

import litho.core.config as config
import litho.core.desktop_io as io
import litho.core.project_io as project_io
from litho.core.version import VERSION


def running():
    return False


class DesktopIO(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "曝光配置.json"
        self.c = dict(config.defaults(), n=128)
        self.events = []
        self.image = QImage(12, 10, QImage.Format.Format_ARGB32)
        self.image.fill(0xff225588)
        a = np.arange(128**2, dtype=np.float64).reshape(128, 128) / 16384
        values = np.array([[1., 2.], [np.nan, -0.]])
        result = dict(images=np.stack([a, a.T]), focus=np.array([-1e5, 1e5]),
                      dose=np.array([29.3, 38.9]), best=(np.int64(1), 0), found=True,
                      limits=(-1e5, 1e5), limits_interp=(-99999.99, 99999.9),
                      clipped=np.bool_(True), cd=values, ler=values, lwr=values,
                      epe=values, passed=values > 0, sraf_peak=values / 10)
        self.rec = dict(original=self.c, c=dict(self.c), log="完成\n", kind="process",
                        seconds=2.125, result=result, mask=a.T, goal=a[:, ::-1],
                        sraf=a > .8, opt=None)
        self.dev = dict(latent=a[::2, ::-2], binary=a > .5, threshold=0.12345678901234567,
                        empty=np.empty((0, 2)), other=values.astype(">f8"))

    def report(self, f, msg):
        self.assertTrue(msg)
        self.events.append(f)

    def check_progress(self):
        self.assertEqual(self.events, sorted(self.events))
        self.assertEqual((self.events[0], self.events[-1]), (0., 1.))
        self.events.clear()

    def export(self, stop=running):
        return io.export_results(self.root, self.rec, self.dev, 1e5, 29.3, self.image,
                                 self.report, stop)

    def test_save_load(self):
        self.path.write_bytes(b"old")
        self.c["pupil_map"] = np.random.default_rng(1).random((18, 1024)).tolist()
        self.c["scan12c"] = {"surface": "flat", "xyz": '测"\n\\' * 150000}
        self.assertEqual(io.save_config(self.path, self.c, self.report, running), self.path)
        self.check_progress()
        self.assertEqual(json.loads(self.path.read_bytes()), self.c)
        with patch.object(project_io, "load_config", wraps=project_io.load_config) as loader:
            self.assertEqual(io.load_config(self.path, {}, self.report, running), config.validate(self.c))
            loader.assert_called_once_with(self.path, {})
        self.check_progress()
        self.path.write_bytes(b'{"n":128,"n":256}')
        with self.assertRaises(ValueError):
            io.load_config(self.path, {}, self.report, running)

    def test_save_cancel_failure(self):
        self.path.write_bytes(b"original")
        with self.assertRaises(InterruptedError):
            io.save_config(self.path, self.c, self.report, lambda: bool(self.events and self.events[-1] > 0))
        with self.assertRaises(ValueError):
            io.save_config(self.path, dict(self.c, dose=np.nan), self.report, running)
        with patch.object(io.os, "replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                io.save_config(self.path, self.c, self.report, running)
        self.assertEqual(self.path.read_bytes(), b"original")
        self.assertEqual(list(self.root.iterdir()), [self.path])
        with self.assertRaises(InterruptedError):
            io.load_config(self.path, {}, self.report, lambda: True)

    def test_cancel_during_validation(self):
        cancelled = False

        def validate(path, current):
            nonlocal cancelled
            cancelled = True
            return self.c

        with patch.object(project_io, "load_config", side_effect=validate):
            with self.assertRaises(InterruptedError):
                io.load_config(self.path, {}, self.report, lambda: cancelled)
        self.assertEqual(self.events, [0.])

    def test_multiple_chunks(self):
        a = np.random.default_rng(187).random((513, 517))
        self.c["pupil_map"] = a
        io.save_config(self.path, self.c, self.report, running)
        loaded = io.load_config(self.path, {}, self.report, running)
        self.assertEqual(np.asarray(loaded["pupil_map"]).tobytes(), a.tobytes())
        self.rec["result"]["images"] = np.stack([a, a.T.reshape(a.shape)])
        self.dev["strided"] = a[::-1, ::2]
        self.dev["fortran"] = a.T
        self.events.clear()
        out = self.export()
        self.check_progress()
        with np.load(out / "arrays.npz") as f:
            self.assertEqual(f["images"].tobytes(), self.rec["result"]["images"].tobytes())
            for key in ("strided", "fortran"):
                self.assertEqual(f[key].tobytes(), self.dev[key].tobytes())
            self.assertTrue(f["fortran"].flags.f_contiguous)

    def test_pupil_energy_export(self):
        from litho.imaging import pupil_energy
        report = pupil_energy.calculate(self.c, self.rec["mask"])
        report.update(closure_error=1.e-14, origin="exposure")
        self.rec["result"]["pupil_energy"] = report
        out = self.export()
        self.check_progress()
        meta = json.loads((out / "summary.json").read_bytes())["pupil_energy"]
        self.assertEqual(meta["closure_error"], report["closure_error"])
        self.assertNotIn("source", meta)
        with np.load(out / meta["file"], allow_pickle=False) as data:
            np.testing.assert_equal(data["axis"], report["axis"])
            for k in ("source","entrance","exit"):
                np.testing.assert_equal(data[k], report[k])
                self.assertAlmostEqual(data[k].sum(), meta[k+"_power"])

    def test_export(self):
        out = self.export()
        self.check_progress()
        self.assertEqual(out.parent, self.root)
        self.assertTrue(out.name.startswith("Litho_"))
        self.assertEqual({p.name for p in out.iterdir()}, {"window.csv", "arrays.npz",
                         "settings.json", "exposure.json", "summary.json", "overview.png", "run.log"})
        summary = json.loads((out / "summary.json").read_bytes())
        self.assertEqual(summary, dict(version=VERSION, mode="process", seconds=2.125,
                         selected_focus_nm=1e5, selected_dose=29.3, best_indices=[1, 0],
                         limits_nm=[-1e5, 1e5], interpolated_nm=[-99999.99, 99999.9],
                         clipped=True, settings_sha256=hashlib.sha256((out / "settings.json").read_bytes()).hexdigest()))
        self.assertEqual((out / "run.log").read_text("utf8"), self.rec["log"])
        self.assertEqual(QImage(str(out / "overview.png")), self.image)
        r = self.rec["result"]
        expected = dict(images=r["images"], focus_nm=r["focus"], dose=r["dose"],
                        selected_nm=1e5, selected_dose=29.3, **self.dev)
        expected.update({k: self.rec[k] for k in ("mask", "goal", "sraf")})
        with np.load(out / "arrays.npz", allow_pickle=False) as f:
            self.assertEqual(set(f.files), set(expected))
            for key, value in expected.items():
                a = np.asarray(value)
                b = f[key]
                self.assertEqual((b.shape, b.dtype, b.tobytes()), (a.shape, a.dtype, a.tobytes()), key)
        with zipfile.ZipFile(out / "arrays.npz") as archive:
            self.assertTrue(all(x.compress_type == zipfile.ZIP_DEFLATED for x in archive.infolist()))
        with (out / "window.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[2]["best"], "True")
        self.assertEqual(rows[1]["sraf_peak_ratio"], "0.2")
        for name in ("cd", "ler", "lwr", "epe"):
            np.testing.assert_array_equal([float(row[name]) for row in rows], r[name].ravel())

    def test_optimization(self):
        self.rec.update(kind="opt", opt=dict(initial_source_points=[[0., 0., 1.]],
                        source_points=np.array([[.1, .2, 1.]]), history=[dict(score=np.float64(.12))]))
        self.rec["result"]["found"] = False
        out = self.export()
        self.assertIsNone(json.loads((out / "summary.json").read_bytes())["best_indices"])
        self.assertEqual((out / "exposure.json").read_bytes(), (out / "optimized_layout.json").read_bytes())
        self.assertEqual(project_io.load_config(out / "exposure.json", {})["pattern"], "custom")
        self.assertEqual(json.loads((out / "optimization.json").read_bytes()), [{"score": .12}])
        self.assertEqual(len((out / "illumination.csv").read_text("utf-8-sig").splitlines()), 3)
        self.assertNotIn("mask_reference", self.rec["c"])

    def test_cancel_during_compression_and_before_commit(self):
        self.rec["result"]["images"] = np.zeros((2, 1024, 1024))
        for limit in (.4, .99):
            self.events.clear()
            with self.assertRaises(InterruptedError):
                self.export(lambda: bool(self.events and self.events[-1] >= limit))
            self.assertLess(self.events[-1], limit + .05)
            self.assertEqual(list(self.root.iterdir()), [])

    def test_image_failure_and_collision(self):
        with patch.object(io.time, "strftime", return_value="Litho_collision_"), patch.object(io.time, "time_ns", return_value=1):
            first = self.export()
            sentinel = first / "existing"
            sentinel.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                self.export()
        self.image = QImage()
        with self.assertRaises(OSError):
            self.export()
        self.assertEqual(sentinel.read_bytes(), b"keep")
        self.assertEqual(list(self.root.iterdir()), [first])


if __name__ == "__main__":
    unittest.main()
