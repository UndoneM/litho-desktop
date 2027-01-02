"""逐源瞳面功率与曝光光路、独立频谱和逐场参考值的对照。"""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from litho.imaging import compute_backend, em_response, layout, process, pupil_energy, rcwa, slit_fields
from litho.imaging.optics import Optics


class PupilEnergy(unittest.TestCase):
    def setUp(self):
        self.c = dict(n=32, size=64., na=.5, wavelength=16., source="point",
                      mask3d_on=False, apo_on=False, compute_backend="cpu")
        self.mask = np.zeros((32, 32))
        self.mask[4:19, 6:16] = 1.
        self.mask[11:16, 9:25] = 1.

    def check_report(self, r):
        axis = r["axis"]
        assert_array_equal(axis, np.linspace(-1., 1., 513))
        outside = axis[:, None]**2 + axis**2 > 1.
        for name in ("source", "entrance", "exit"):
            a = r[name]
            self.assertEqual(a.shape, outside.shape)
            self.assertEqual(a.dtype, np.float64)
            self.assertTrue(np.isfinite(a).all() and a.min() >= 0)
            self.assertFalse(a[outside].any())
            self.assertEqual(r[name+"_power"], a.sum())
        self.assertAlmostEqual(r["source_power"], 1.)
        self.assertTrue(r["notes"])
        self.assertFalse(r["preview"])

    def test_preview_no_optics_and_boundary_conservation(self):
        c = dict(self.c, source="custom", source_points=[
            [1, 0, 1], [.6, .8, 2], [.6, .8, 3], [-.2, .3, 0], [-.5, -.25, 2]])
        with patch.object(pupil_energy, "Optics", side_effect=AssertionError), \
                patch.object(layout, "raster", side_effect=AssertionError):
            preview = pupil_energy.source_preview(dict(c, em_on=True, rcwa_order=0))
        self.assertTrue(preview["preview"])
        self.assertEqual(preview["origin"], "preview")
        self.assertNotIn("entrance", preview)
        self.assertEqual(preview["source_count"], 4)
        self.assertEqual(preview["source"][256, 512], .125)
        self.assertEqual(preview["source"][192, 128], .25)
        self.assertAlmostEqual(preview["source"][400:, 400:].sum(), .625)
        r = pupil_energy.calculate(c, np.ones_like(self.mask))
        self.check_report(r)
        for name in ("source", "entrance", "exit"):
            assert_allclose(r[name], preview["source"], atol=1e-16)

    def test_signed_complex_orders_clipping_and_apodization(self):
        # F=2，零级在 (1/4,0)，(+1,-1) 在 (3/4,-1/2)，(+2,0) 被裁掉。
        y, x = np.mgrid[:32, :32]*(-2j*np.pi/32)
        mask = .4 + .3j*np.exp(x-y) + .2*np.exp(2*x)
        c = dict(self.c, source="custom", source_points=[[.25, 0, 1]],
                 apo_on=True, apo_edge=.5, pupil_map=[[.2, .6], [.4, .8]])
        r = pupil_energy.calculate(c, mask)
        self.check_report(r)
        self.assertEqual(r["origin"], "calculate")
        self.assertAlmostEqual(r["entrance_power"], .25)
        for u, v, power in [(.25, 0, .16), (.75, -.5, .09)]:
            cell = int(256*(1+v)), int(256*(1+u))
            amp = (1-.5*(u*u+v*v))*(.5+.2*u+.1*v)
            self.assertAlmostEqual(r["entrance"][cell], power)
            self.assertAlmostEqual(r["exit"][cell], power*amp**2)
        self.assertAlmostEqual(r["mean_image"], Optics(c, mask).image().mean())

    def test_layout_and_explicit_final_mask(self):
        c = dict(self.c, pattern="custom", layout=[[0, 0, 12, 24], [14, -5, 8, 5]],
                 source="custom", source_points=[[.22, -.31, 1], [-.22, .31, 2]])
        raster = layout.raster(c)
        initial = pupil_energy.calculate(c)
        self.assertAlmostEqual(initial["mean_image"], Optics(c, raster).image().mean())
        with patch.object(layout, "raster", side_effect=AssertionError), \
                patch.object(Optics, "_power", side_effect=AssertionError):
            final = pupil_energy.calculate(c, self.mask)
        self.assertNotAlmostEqual(initial["entrance_power"], final["entrance_power"])
        self.assertAlmostEqual(final["mean_image"], Optics(c, self.mask).image().mean())

    def test_source_polarization_and_singular_projection(self):
        table = np.zeros((1, 1, 2, 2, 2))
        table[0, 0, 0, 0, 1] = .5
        c = dict(self.c, source="custom", source_points=[[-.5, 0, 3], [.5, 0, 1]],
                 jones_on=True, source_jones=[[[1, 0], [0, 0]], [[0, 0], [0, 1]]],
                 tmm_on=True, dynamic_coating=True, jones_map=table)
        r = pupil_energy.calculate(c, np.ones_like(self.mask))
        self.assertAlmostEqual(r["entrance"][256, 384], .25)
        self.assertEqual(r["exit"][256, 384], 0.)
        self.assertAlmostEqual(r["exit"][256, 128], .75*.25)
        self.assertAlmostEqual(r["mean_image"], 1.)

    def test_first_focus_only_with_uncached_paths_and_thin_defect(self):
        c = dict(self.c, polarization="unpolarized", scan_count=3, drift_y=13.,
                 scan_tilt=-24., jitter=1., mask3d_on=True, edge_roughness_on=True,
                 defect_on=True, defect_height_nm=.2, edge_seed=8,
                 source="custom", source_points=[[-.5, .1, 1], [0, -.25, 2]])
        op = Optics(c, self.mask)
        op._remaining = 0
        capture = pupil_energy.collect(op)
        with self.assertRaises(RuntimeError):
            capture.finish()
        actual = op.images([7., -9.])
        assert_array_equal(actual, Optics(c, self.mask).images([7., -9.]))
        with self.assertRaises(ValueError):
            pupil_energy.collect(op)
        del op
        r = capture.finish()
        self.check_report(r)
        self.assertIs(capture.finish(), r)
        self.assertEqual(r["origin"], "exposure")
        assert_allclose(actual.mean(axis=(1, 2)), r["mean_image"], atol=1e-14, rtol=0)
        standalone = pupil_energy.calculate(c, self.mask)
        for key in ("source", "entrance", "exit"):
            assert_array_equal(r[key], standalone[key])

    def test_rcwa_polarized_orders_prefetched_once(self):
        compute_backend.clear_response_cache()
        self.addCleanup(compute_backend.clear_response_cache)
        c = dict(self.c, em_on=True, rcwa_order=2, rcwa_workers=2, rcwa_eig="cpu",
                 source="custom", source_points=[[0, 0, 1], [.25, 0, 3]],
                 jones_on=True, source_jones=[[[1, 0], [0, 1]], [[0, 1], [1, 0]]])
        op = Optics(c, self.mask)
        capture = pupil_energy.collect(op)
        seen = []
        op.electromagnetic.on_source = lambda index, *_: seen.append(index)
        with patch.object(em_response, "_solve", wraps=em_response._solve) as solve:
            image = op.image()
            r = capture.finish()
            self.assertEqual(solve.call_count, 2)
        self.assertEqual(seen, [0, 1])
        self.assertIn("RCWA", " ".join(r["notes"]))
        expected = np.zeros_like(r["entrance"])
        for sx, w, state in [(0, .25, [1, 1j]), (.25, .75, [1j, 1])]:
            matrix = rcwa.solve(c, self.mask, sx, 0.)
            for i in range(-2, 3):
                for j in range(-2, 3):
                    u, v = sx+i/2, j/2
                    if u*u+v*v <= 1.:
                        field = matrix[j+2, i+2] @ state
                        expected[int(256*(1+v)), int(256*(1+u))] += w*sum(abs(field)**2)/2
        for name in ("entrance", "exit"):
            assert_allclose(r[name], expected, atol=2e-14, rtol=0)
        self.assertAlmostEqual(r["mean_image"], image.mean(), places=13)

    def test_dynamic_six_mirrors_physical_and_calibrated_weights(self):
        slit = np.ones((3, 13))
        slit[:, 6] = [1, 0, 3]
        c = dict(self.c, wavelength=13.5, na=.33, tmm_on=True, dynamic_coating=True,
                 slit_map_on=True, slit_map=slit, scan_count=3, slit_column=7,
                 em_on=True, rcwa_order=2, rcwa_eig="cpu", rcwa_workers=1)
        op = Optics(c, self.mask)
        capture = pupil_energy.collect(op)
        em = op.electromagnetic
        with patch.object(em, "response", wraps=em.response) as response:
            observed = op.image(-3.)
            r = capture.finish()
            self.assertEqual(response.call_count, 1)
        self.check_report(r)
        self.assertAlmostEqual(r["mean_image"], observed.mean(), places=13)
        refs = [pupil_energy.calculate(slit_fields.field_config(c, i), self.mask) for i in (0, 2)]
        for name in ("entrance", "exit", "mean_image"):
            assert_allclose(r[name], .25*refs[0][name]+.75*refs[1][name], rtol=2e-13)
        self.assertNotAlmostEqual(r["exit_power"]/op.clear, r["mean_image"])
        assert_array_equal(observed, Optics(c, self.mask).image(-3.))

    def test_global_center_for_tiled_and_hybrid_spectra(self):
        for method in ("tiles", "hybrid"):
            with self.subTest(method=method):
                c = dict(self.c, size=128., wavelength=13.5, na=.33, em_on=True,
                         rcwa_method=method, rcwa_tile_nm=32., rcwa_fraction=.25,
                         rcwa_overlap=.2, rcwa_order=1, rcwa_workers=1, rcwa_eig="cpu")
                r = pupil_energy.calculate(c, self.mask)
                op = Optics(c, self.mask)
                self.assertAlmostEqual(r["mean_image"], op.image().mean(), places=13)
                self.assertGreater(op.electromagnetic.reports[0]["spectrum_order"], 1)
                self.assertAlmostEqual(r["entrance_power"], r["exit_power"], places=13)

    def test_evanescent_order_inside_geometric_pupil(self):
        c = dict(self.c, em_on=True, rcwa_order=2, angle=45., mag=1.,
                 rcwa_workers=1, rcwa_eig="cpu")
        # (-2,0) 几何上在单位瞳左端，但掩模侧横向波矢模大于 1。
        matrix = rcwa.solve(c, self.mask, 0., 0.)
        self.assertGreater(np.sum(abs(matrix[2, 0])**2), 1e-10)
        r = pupil_energy.calculate(c, self.mask)
        self.assertEqual(r["entrance"][256, 0], 0.)
        self.assertEqual(r["exit"][256, 0], 0.)

    def test_many_coincident_beams_cross_batch_boundary(self):
        c = dict(self.c, source="custom", source_points=[[.125, -.25, 1.]]*257)
        r = pupil_energy.calculate(c, np.ones_like(self.mask))
        self.check_report(r)
        for name in ("source", "entrance", "exit"):
            self.assertAlmostEqual(r[name][192, 288], 1., places=13)

    def test_process_collects_actual_mask_once_for_whole_window(self):
        c = dict(self.c, pattern="custom", focus_span=12., focus_steps=3,
                 dose_mode="range", dose_min=25., dose_max=45., dose_steps=3,
                 source="custom", source_points=[[-.25, 0., 2], [0., .25, 1]])
        goal = np.roll(self.mask, 2, axis=1)
        goal[11:16, 17:] = 0.
        progress = []
        # 保留既有的六个位置参数。只用实际掩模传播，目标掩模仅参与计量。
        with patch.object(pupil_energy, "collect", wraps=pupil_energy.collect) as collect, \
                patch.object(pupil_energy, "calculate", side_effect=AssertionError):
            out = process.run(c, self.mask, lambda f, _: progress.append(f), None, goal, None,
                              collect_pupil=True)
            collect.assert_called_once()
        report = out["pupil_energy"]
        self.check_report(report)
        self.assertEqual(report["origin"], "exposure")
        self.assertEqual(progress, sorted(progress))
        self.assertEqual(out["images"].shape, (3, 32, 32))
        self.assertEqual(out["passed"].shape, (3, 3))
        actual = float(out["images"][0].mean(dtype=np.float64))
        self.assertEqual(report["closure_error"], abs(report["mean_image"]-actual))
        self.assertLess(report["closure_error"], 1e-13)
        reference = pupil_energy.calculate(c, self.mask)
        for key in ("source", "entrance", "exit"):
            assert_array_equal(report[key], reference[key])
        with patch.object(pupil_energy, "collect", side_effect=AssertionError):
            plain = process.run(c, self.mask, target_mask=goal)
        self.assertEqual(set(out)-set(plain), {"pupil_energy"})
        for key in ("images", "cd", "passed", "best", "dose", "focus"):
            assert_array_equal(plain[key], out[key])

    def test_process_single_dynamic_rcwa_no_extra_solve(self):
        compute_backend.clear_response_cache()
        self.addCleanup(compute_backend.clear_response_cache)
        c = dict(self.c, pattern="custom", wavelength=13.5, na=.33, tmm_on=True,
                 dynamic_coating=True, profile="custom", scan_count=3, weights=[1, 0, 3],
                 em_on=True, rcwa_order=2, rcwa_eig="cpu", rcwa_workers=1,
                 focus_span=0., dose_mode="fixed", dose=40.)
        with patch.object(em_response, "_solve", wraps=em_response._solve) as solve:
            out = process.run(c, self.mask, collect_pupil=True)
            self.assertEqual(solve.call_count, 1)
        self.assertEqual(list(out["rcwa_reports"]), [0])
        report = out["pupil_energy"]
        self.assertLess(report["closure_error"], 1e-13)
        self.assertAlmostEqual(report["mean_image"], out["images"][0].mean(), places=13)
        self.assertNotAlmostEqual(report["mean_image"], report["exit_power"])

    def test_exposure_enables_collection(self):
        from litho.core import config
        from litho.imaging import exposure

        c = dict(config.defaults(), compute_backend="cpu", source="point", em_on=False,
                 scan_on=False, trace_on=False, tmm_on=False, focus_steps=3, focus_span=12.,
                 dose_mode="fixed")
        for kind in ("single", "sweep"):
            with self.subTest(kind=kind):
                record = exposure.calculate(c, kind, lambda *_: None, lambda: False)
                result = record["result"]
                report = result["pupil_energy"]
                self.assertEqual(report["origin"], "exposure")
                self.assertEqual(len(result["images"]), 1 if kind == "single" else 3)
                self.assertLess(report["closure_error"], 1e-13)
                self.assertAlmostEqual(report["mean_image"], result["images"][0].mean(), places=13)

    def test_progress_cancel_and_dark_mask(self):
        log = []
        def progress(f, text):
            self.assertTrue(text)
            log.append(f)

        c = dict(self.c, source="disk", source_count=8)
        with self.assertRaises(InterruptedError):
            pupil_energy.calculate(c, self.mask, progress=progress, cancel=lambda: len(log) > 1)
        self.assertLess(log[-1], 1.)
        log.clear()
        r = pupil_energy.calculate(c, self.mask*0., progress=progress)
        self.assertEqual(log, sorted(log))
        self.assertEqual((log[0], log[-1]), (0., 1.))
        self.assertEqual(r["entrance_power"], 0.)
        self.assertEqual(r["exit_power"], 0.)
        self.assertEqual(r["mean_image"], 0.)


if __name__ == "__main__":
    unittest.main()
