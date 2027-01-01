import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from litho.core import config, desktop_io, precision
from litho.imaging import exposure, focus_drift, layout, optics


class DriftTests(unittest.TestCase):
    def test_pixel_center_y_sign_and_dark(self):
        im = np.zeros((6, 6))
        im[1, 4] = 2.
        np.testing.assert_array_equal(focus_drift.centroid_nm(im, 12.), [3., -3.])
        self.assertTrue(np.isnan(focus_drift.centroid_nm(im*0, 12.)).all())
        with self.assertRaises(InterruptedError):
            focus_drift.measure([im], 12., lambda: True)

    def test_mask_retained_and_actual_table_exported(self):
        cfg = dict(precision.benchmark(), n=128, size=64., pattern="H", length=64.,
                   source="point", cd=32., gap=32., focus_span=40., focus_steps=3,
                   tmm_on=True, dose_mode="fixed", target="H", trace_on=False)
        record=exposure.calculate(cfg,"process",lambda *_:None,lambda:False)
        r=record["result"]
        before=r["images"].copy()
        z, raw = r["focus"], r["centroid_nm"]
        self.assertLess(raw[-1,1] - raw[0,1], -1.)
        report = focus_drift.compare(cfg, record["mask"], z, progress=lambda *_:None,
                                     cancel=lambda:False)
        check=report["centroid_no_tmm_nm"]
        np.testing.assert_allclose(check[:,1], 0., atol=1e-9)
        self.assertTrue(cfg["tmm_on"] and cfg["em_on"])
        np.testing.assert_array_equal(before, r["images"])
        self.assertTrue(r["rcwa_reports"])
        r["centroid_no_tmm_nm"] = check
        with tempfile.TemporaryDirectory() as folder:
            desktop_io._write_tables(Path(folder), r, None, lambda:False)
            with (Path(folder)/"focus_centroids.csv").open(encoding="utf-8-sig") as file:
                rows = list(csv.reader(file))
            self.assertEqual(len(rows), 4)
            np.testing.assert_allclose(np.array([row[:5] for row in rows[1:]],float),np.column_stack((z,raw,check)))

    def test_no_comparison_for_measured_or_disabled_pupil(self):
        for c in (dict(tmm_on=True,jones_map=[1]),dict(tmm_on=False)):
            with self.assertRaises(ValueError):
                focus_drift.compare(c, None, [0], progress=None, cancel=None)

    def test_flipping_projection_pupil_reverses_drift(self):
        cfg=dict(config.defaults(), size=64., n=128, pattern="H", cd=32., length=64.,
                 count=1, source="point", mask3d_on=False, em_on=False,
                 tmm_on=False, pupil_on=True, scan_on=False, trace_on=False)
        mask=layout.raster(cfg)
        def shifts(pupil):
            op = optics.Optics(dict(cfg,pupil_map=pupil),mask)
            a,b=focus_drift.measure([op.image(-40.),op.image(40.)],64.,lambda:False)
            return b[1]-a[1]
        pupil=[[.45,.45],[.72,.72],[1.,1.]]
        self.assertGreater(abs(shifts(pupil)),.1)
        self.assertAlmostEqual(shifts(pupil),-shifts(pupil[::-1]),places=8)
