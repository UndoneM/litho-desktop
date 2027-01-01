"""V2.2 integration checks for exposure and wafer reporting."""
import unittest
from unittest.mock import patch
import warnings
import numpy as np

from litho.core import config, precision
from litho.imaging import compute_backend, layout, optics, rcwa_linalg, zernike
from litho.scanning import scan, wafer_imaging


class ResearchPipeline(unittest.TestCase):
    def test_same_weighted_slit_as_independent_field_normalization(self):
        for use_rcwa in (True, False):
            c = dict(precision.benchmark(), tmm_on=True, dynamic_coating=True,
                     em_on=use_rcwa, source="ring", source_count=4, scan_on=True,
                     scan_count=3, profile="gauss", rcwa_order=4, drift_x=2.,
                     drift_y=.3, scan_tilt=20., trace_on=False, _field_x_mm=4.)
            mask = layout.raster(c)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                integrated = optics.Optics(c, mask).image()
                reference = 0.
                for pos, w, coeff in zernike.fields(c):
                    a = np.array(coeff)
                    a[1:3] += pos*np.array([2., .3])*c["na"]/2
                    single = dict(c, _slit_pos=pos, scan_on=False, coeff=a.tolist())
                    reference += w*optics.Optics(single, mask).image(20.*pos)
                np.testing.assert_allclose(integrated, reference, atol=2e-12, rtol=0.)

    def test_mask_errors_and_cached_reference(self):
        for em in (False, True):
            c = dict(precision.benchmark(), em_on=em, trace_on=False, tmm_on=False,
                     rcwa_order=3, edge_rms_nm=1.7, defect_radius_nm=14.)
            mask = layout.raster(c)
            untouched = mask.copy()
            def run(**opts):
                return optics.Optics(dict(c, **opts), mask).image()
            base = run()
            edge = run(edge_roughness_on=True)
            self.assertGreater(np.max(abs(base-edge)), .00001)
            defect = run(defect_on=True)
            self.assertGreater(np.max(abs(base-defect)), 1e-8)
            self.assertGreater(np.max(abs(defect-run(defect_on=True, defect_x_nm=10.))), 1e-8)
            np.testing.assert_allclose(run(defect_on=True, defect_height_nm=0.), base, atol=1e-12)
            np.testing.assert_array_equal(run(), base)
            np.testing.assert_array_equal(mask, untouched)

    def test_default_wafer_and_old_project(self):
        c = precision.engineering_example()
        self.assertEqual(config.validate(c), c)
        p = scan.run(c, grid="exposure")
        r = wafer_imaging.run(c, p)
        self.assertEqual(r["valid"].sum(), 20272)
        for data in [r, r["directional"]["V"], r["directional"]["H"]]:
            for key in ("cd", "ler", "lwr"):
                self.assertTrue(np.isfinite(data[key][p["valid"].ravel()]).all())
        old = precision.preset(config.defaults(), "engineering")
        self.assertEqual((old["dose"], old["cd"]), (40., 20.))
        self.assertFalse(wafer_imaging.run(old, p)["valid"].any())
        good = dict(old, source="quad45", focus=-40.)
        exposure = scan.run(good, grid="exposure")
        self.assertEqual(wafer_imaging.run(good, exposure)["valid"].sum(), 20272)

    def test_explicit_eig_failure_is_visible_and_auto_can_retry(self):
        from litho.imaging import rcwa_eig, rcwa_cuda
        a = np.array([[.3j, 1.], [2, 3.]], complex)
        op = lambda alg: alg.eig(a.copy())
        with patch.object(rcwa_cuda, "get_backend", return_value=rcwa_linalg._CPU), \
                patch.object(rcwa_eig, "get_backend", side_effect=RuntimeError("absent")):
            with self.assertRaisesRegex(RuntimeError, "absent"):
                rcwa_linalg.run_backend(dict(compute_backend="auto", rcwa_eig="gpu"), 2, op)
            w, v = rcwa_linalg.run_backend(dict(compute_backend="cpu", rcwa_eig="gpu"), 2, op)
            np.testing.assert_allclose(a @ v, v*w, atol=1e-13)

    def test_real_gpu_when_available(self):
        from litho.imaging import rcwa_eig, rcwa_cuda
        try:
            rcwa_cuda.get_backend()
            rcwa_eig.get_backend()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        c = dict(precision.benchmark(), pattern="H", length=54., rcwa_order=4,
                 tmm_on=False, trace_on=False, compute_backend="gpu", rcwa_eig="gpu")
        mask = layout.raster(c)
        op = optics.Optics(c, mask)
        np.testing.assert_allclose(op.image(28), optics.Optics(dict(c, compute_backend="cpu"),
                                   mask).image(28), atol=2.e-10)
        self.assertIn("Xgeev", op.electromagnetic.reports[0]["backend"])
