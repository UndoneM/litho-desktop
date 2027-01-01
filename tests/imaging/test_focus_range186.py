"""V1.86 focus limits, propagation, point selection and desktop export."""
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

import litho.core.config as config
import main
import litho.core.project_io as project_io


class FocusRangeTests(unittest.TestCase):
    def test_defaults_and_limits(self):
        defaults = config.defaults()
        self.assertEqual((defaults["focus"], defaults["focus_span"], defaults["focus_steps"]),
                         (0., 80., 9))
        for center in (-1_000_000., 1_000_000.):
            c = config.validate(dict(focus=center, focus_span=100_000.))
            self.assertEqual((c["focus"], c["focus_span"]), (center, 100_000.))

    def test_reload_center_limits(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            for center in (-1_000_000., 1_000_000.):
                c = dict(config.defaults(), focus=center, focus_span=100_000.)
                path.write_text(main.dump(c), encoding="utf8")
                self.assertEqual(project_io.load_config(path, config.defaults()), c)

    def test_invalid_ranges_rejected_on_input_and_reload(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            for changes in (dict(focus_span=-.01), dict(focus_span=100_000.01),
                            dict(focus=-1_000_000.01), dict(focus=1_000_000.01)):
                with self.subTest(**changes):
                    c = dict(config.defaults(), **changes)
                    with self.assertRaises(ValueError):
                        config.validate(c)
                    path.write_text(json.dumps(c), encoding="utf8")
                    with self.assertRaises(ValueError):
                        project_io.load_config(path, config.defaults())


class FocusScanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = main.W.QApplication.instance() or main.W.QApplication([])
        c = config.validate(dict(n=128, source="point", focus_span=100_000.,
                                 focus_steps=3, dose_mode="fixed", stochastic_on=False))
        cls.record = main.calculate(c, "process", lambda *_: None, lambda: False)

    def test_full_span_propagation(self):
        r = self.record["result"]
        np.testing.assert_array_equal(r["focus"], [-100_000., 0., 100_000.])
        images = r["images"]
        self.assertEqual(images.shape, (3, 128, 128))
        self.assertTrue(np.isfinite(images).all())
        engine = main.optics.Optics(self.record["c"], self.record["mask"])
        for i, z in ((0, -100_000.), (2, 100_000.)):
            np.testing.assert_allclose(images[i], engine.image(z))
            self.assertFalse(np.allclose(images[i], images[1]))

    def test_single_exposure_axial_stack(self):
        single = main.calculate(self.record["original"].copy(), "single",
                                lambda *_: None, lambda: False)
        z, images = main.axial_stack(single, lambda *_: None, lambda: False)
        np.testing.assert_array_equal(z, [-100_000., 0., 100_000.])
        np.testing.assert_allclose(images, self.record["result"]["images"])

    def test_apply_endpoints_and_export(self):
        w = main.Window()
        self.addCleanup(w.deleteLater)
        self.addCleanup(w.close)
        w.error = self.fail
        w.settings.load(self.record["original"])
        w.present(self.record)
        for i, z in ((0, -100_000.), (2, 100_000.)):
            w.pick(i, 0)
            w.apply_point()
            c = w.settings.get()
            self.assertEqual((c["focus"], c["focus_span"]), (z, 100_000.))

        with TemporaryDirectory() as folder:
            with patch.object(main.W.QFileDialog, "getExistingDirectory", return_value=folder):
                w.export()
            self.assertTrue(w.file_task.wait(15000))
            self.app.processEvents()
            out, = Path(folder).glob("Litho_*")
            for name in ("settings.json", "exposure.json"):
                saved = project_io.load_config(out / name, config.defaults())
                self.assertEqual((saved["focus"], saved["focus_span"]), (0., 100_000.))
            summary = json.loads((out / "summary.json").read_text(encoding="utf8"))
            self.assertEqual(summary["selected_focus_nm"], 100_000.)
            with np.load(out / "arrays.npz") as arrays:
                np.testing.assert_array_equal(arrays["focus_nm"], [-100_000., 0., 100_000.])
                self.assertEqual(arrays["selected_nm"].item(), 100_000.)
            with (out / "window.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual([float(row["focus_nm"]) for row in csv.DictReader(stream)],
                                 [-100_000., 0., 100_000.])


if __name__ == "__main__":
    unittest.main()
