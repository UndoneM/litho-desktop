"""Integrated V2.1 electromagnetic results, cache, and export guards."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtGui import QImage

from litho.core import config, desktop_io, precision
from litho.imaging import compute_backend, em_response, layout, optics, process, resist


class RCWA21Pipeline(unittest.TestCase):
    def setUp(self):
        self.c = dict(precision.benchmark(), trace_on=False, tmm_on=False,
                      focus_steps=1, focus_span=0., dose_mode="fixed")
        self.mask = layout.raster(self.c)
        compute_backend.clear_response_cache()

    def test_window_and_local_order_are_distinct(self):
        c = dict(self.c, size=1024., n=512, rcwa_tile_nm=128., rcwa_overlap=.25)
        self.assertEqual(precision.required_order(c), 25)
        mask = np.tile(((np.arange(512)//16)%2).astype(float), (512, 1))
        with self.assertRaisesRegex(ValueError, "通光"):
            optics.Optics(dict(c, rcwa_order=20), mask)
        for method in ("tiles", "hybrid"):
            cfg = dict(c, rcwa_method=method)
            self.assertEqual(precision.required_order(cfg), 3)
            op = optics.Optics(cfg, mask)
            a = op.image()
            row = op.electromagnetic.reports[0]
            self.assertEqual(row["spectrum_order"], 25)
            self.assertEqual(row["order"], 5)
            self.assertEqual(row["reused"], row["strict_tiles"] - 1)
            self.assertLess(float(np.max(np.ptp(a, axis=0))), 1e-10)
            self.assertGreater(np.ptp(a), .01)

    def test_method_order_budget_and_warning_survive_cache(self):
        for method in ("full", "tiles", "hybrid"):
            c = dict(self.c, rcwa_method=method, rcwa_tile_nm=64.,
                     rcwa_order=2, rcwa_adaptive=True)
            a = optics.Optics(c, self.mask)
            first = a.image()
            info = a.electromagnetic.reports
            self.assertFalse(info[0]["converged"])
            self.assertIn("未确认收敛", em_response.format_reports(info))
            with patch.object(em_response, "_solve", side_effect=AssertionError):
                b = optics.Optics(c, self.mask)
                np.testing.assert_array_equal(first, b.image())
                self.assertEqual(info, b.electromagnetic.reports)
            before = compute_backend.response_cache_info()["misses"]
            optics.Optics(dict(c, rcwa_tol=.002), self.mask).image()
            self.assertGreater(compute_backend.response_cache_info()["misses"], before)

    def test_progress_and_export(self):
        import main
        log = []
        cfg = dict(self.c, rcwa_adaptive=True, rcwa_order=2)
        rec = main.calculate(cfg, "single", lambda f, t: log.append((f, t)), lambda: False)
        self.assertTrue(any("未确认收敛" in t for _, t in log))
        self.assertTrue(np.all(np.diff([f for f, _ in log]) >= 0))
        r = rec["result"]
        dev = resist.develop(cfg, r["images"][0], cfg["dose"])
        with tempfile.TemporaryDirectory() as folder:
            image = QImage(10, 10, QImage.Format_RGB32)
            image.fill(0)
            out = desktop_io.export_results(Path(folder), rec, dev, 0., cfg["dose"],
                                             image, lambda *_: None, lambda: False)
            meta = json.loads((out / "summary.json").read_text("utf8"))
            item = json.loads((out / meta["rcwa"]).read_text("utf8"))["0"]
            self.assertFalse(item["converged"])
            self.assertEqual(item["history"][-1]["order"], 2)

    def test_brewster_null_cannot_normalize(self):
        c = dict(self.c, angle=float(np.rad2deg(np.arctan(1.5))),
                 polarization="x", ml_layers=[], ml_substrate=1.5)
        with self.assertRaisesRegex(ValueError, "归一化"):
            optics.Optics(c, self.mask)

    def test_opc_input_snapshot(self):
        original = self.mask.copy()
        expected = optics.Optics(self.c, original).image()
        def mutate(*args):
            self.mask.fill(1)
        result = process.run(self.c, self.mask, progress=mutate, target_mask=original)
        np.testing.assert_allclose(result["images"][0], expected, atol=1e-13)

    def test_invalid_inputs(self):
        for key, value in (("rcwa_method", "other"), ("rcwa_adaptive", 1),
                           ("rcwa_overlap", 0.), ("rcwa_fraction", 2.),
                           ("rcwa_tile_nm", 0.), ("rcwa_order", 21),
                           ("rcwa_tol", float("nan"))):
            with self.assertRaises(ValueError, msg=key):
                config.validate(dict(self.c, **{key: value}))
