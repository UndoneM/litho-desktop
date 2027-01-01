"""六镜追迹在静态拟合、动态指令和曝光积分之间的单位及位姿约定。"""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose as close

from litho.imaging import compute_backend, em_response, layout, mirror_trace, optics
from litho.scanning import etc_optics, scan, wafer_imaging


X = np.arange(-12., 13., 2.)
STROKES = np.tile([100., 100., 50., 2., 2., 5.], 5)


class TraceETC(unittest.TestCase):
    def test_zero_regularization_dark_frames_and_inactive_columns(self):
        # 两列执行器分别只在缝的两端响应。全暗帧保持上一指令并满足回零约束。
        matrix = np.zeros((5, 13, 64, 30))
        matrix[0, :, 3, 0] = matrix[4, :, 3, 1] = .2
        p = dict(scheme="3", mirror_reg=0., objective_matrix=dict(
            values=matrix, units="normalized"))
        model = etc_optics.prepare({}, p, [0.], [-.8, .8], [1., 1.])
        lit = np.zeros((7, 1, 2))
        residual = np.full_like(lit, np.nan)
        with np.errstate(divide="raise", invalid="raise"):
            close(model.solve(residual, lit, 1.), 0.)
            lit[1, 0, 0] = lit[3, 0, 1] = 1.
            residual[1, 0, 0], residual[3, 0, 1] = 10., -10.
            cmd = model.solve(residual, lit, 1.)
        close(cmd[:, 0], [0., -.02, -.02, -.02, -.02, -.02, 0.])
        close(cmd[:, 1], [0., 0., 0., .02, .02, .02, 0.])
        close(cmd[:, 2:], 0.)

    def test_relative_pose_and_relinearization(self):
        # M1_Rx 的二次响应可区分基准、静态修正后位姿和线性外推。
        c = dict(dynamic_jacobian=True, mirror_pose=[0., 0., 0., .5]+[0.]*26,
                 coeff=.12*np.eye(64)[3])

        def angle(c, q):
            return c["mirror_pose"][3] + (0. if q is None else q[3])

        def wave(c, x, slit, q):
            a = angle(c, q)
            return (.2*a+.01*a*a)*np.eye(64)[3]

        def jacobian(c, x, slit, q):
            j = np.zeros((64, 30))
            j[3, 3] = .2+.02*angle(c, q)
            return j

        with patch.object(mirror_trace, "jacobian", jacobian), \
                patch.object(mirror_trace, "wave_delta", wave):
            for enabled in (False, True):
                c["trace_on"] = enabled
                result = etc_optics.prepare(c, dict(scheme="3"), X, [0.], [1.])
                g = 2*.21
                base = .1025
                command = -g*(.12+enabled*base)/(g*g+.002)
                a = .5+2*command
                close(result.static, np.eye(30)[3]*command, atol=1e-13)
                close(result.wave[..., 3], .12+.2*a+.01*a*a-(not enabled)*base)
                close(result.sensitivity[..., 3, 3], 2*(.2+.02*a))
                self.assertEqual(c["mirror_pose"][3], .5)

    def test_sampling_units_and_cancel(self):
        pos = np.linspace(-1., 1., 7)
        x = np.linspace(-12., 12., 17)
        raw = np.zeros((64, 30))
        raw[0] = 1.
        raw[1:31] = np.eye(30)

        def jacobian(c, x, slit, q):
            return raw*(1.+.01*x+.03*slit+.005*x*slit)

        field = 1.+.01*x[:, None]+.03*pos+.005*x[:, None]*pos
        for mode, count in [("fast", 9), ("engineering", 25), ("high", 17*7)]:
            c = dict(dynamic_jacobian=True, precision_mode=mode)
            with self.subTest(mode=mode), patch.object(
                    mirror_trace, "jacobian", side_effect=jacobian) as calls:
                result = etc_optics.prepare(c, dict(scheme="4"), x, pos, np.ones(7))
                self.assertEqual(calls.call_count, count)
                close(result.sensitivity[..., 0, :], 0.)
                close(result.sensitivity[..., 1:31, :30],
                      field[..., None, None]*np.diag(STROKES), atol=1e-13)
                with self.assertRaises(InterruptedError):
                    etc_optics.prepare(c, dict(scheme="3"), X, pos, np.ones(7),
                                       cancel=lambda: True)

    def test_custom_matrix_overrides_jacobian_but_keeps_base(self):
        matrix = np.zeros((64, 46))
        matrix[3, 2], matrix[8, 45] = .01, .7
        p = dict(scheme="4", objective_matrix=dict(values=matrix, units="physical"))
        c = dict(trace_on=True, dynamic_jacobian=True, aberration_on=False)
        with patch.object(mirror_trace, "jacobian", side_effect=AssertionError), \
                patch.object(mirror_trace, "wave_delta", return_value=.2*np.eye(64)[3]):
            result = etc_optics.prepare(c, p, X, [0.], [1.])
        q = -.2*.5/(.5**2+.002)
        close(result.static, np.eye(30)[2]*q)
        close(result.wave[..., 3], .2+.5*q, atol=1e-14)
        close(result.sensitivity[..., 3, 2], .5)
        close(result.sensitivity[..., 8, 45], .7)


class ScanExposure(unittest.TestCase):
    def setUp(self):
        self.c = dict(n=64, source="point", pattern="V", size=64., length=48.,
                      count=1, cd=16., mask3d_on=False, na=.33, focus=15.,
                      scan_tilt=6., drift_x=2., trace_on=True, aberration_on=False,
                      mirror_pose=[1., -.8, 1., .01]+[0.]*26,
                      scan12c=dict(extent="single", surface="flat", scheme="3",
                                   samples=2, z_limit=0., x_limit=0., y_limit=0.))
        self.mask = layout.raster(self.c)

    def test_no_etc_uses_actual_field_once(self):
        c = self.c
        c["scan12c"]["scheme"] = "0"
        exp = scan.run(c, grid="exposure")
        ref = [mirror_trace.wave_delta(c, 8., slit) for slit in (-.5, .5)]
        cfg = dict(c, trace_on=False, aberration_on=True, scan_count=2,
                   scan_on=True, field_coeff=ref)
        expected = optics.Optics(cfg, self.mask).image(15.)
        local = wafer_imaging.local(c, exp, 10)
        close(local["image"], expected, atol=1e-12, rtol=0)
        close(local["effective_focus"], exp["focus_ma"][0, 0, 10], atol=1e-11)
        c["mirror_pose"][0] += 1.
        with self.assertRaisesRegex(ValueError, "不匹配"):
            wafer_imaging.local(c, exp, 10)

    def test_real_trace_and_dynamic_images(self):
        c = dict(self.c, dynamic_jacobian=True, precision_mode="high")
        plan = scan.run(c)
        exp = scan.run(c, grid="exposure", planned=plan)
        close(plan["etc"].static, exp["etc"].static, atol=1e-13)
        q = exp["etc"].static*STROKES
        self.assertTrue(q.any())
        cmd = plan["commands"][0][:, :30]
        self.assertTrue(cmd.any())
        t = plan["trajectory"][0][:, 0]
        coeff = []
        for j, slit in enumerate((-.5, .5)):
            wave = mirror_trace.wave_delta(c, -6., slit, q=q)
            jac = mirror_trace.jacobian(c, -6., slit, q=q)
            close(exp["etc"].wave[3, j], wave, atol=1e-12)
            close(exp["etc"].sensitivity[3, j, :, :30], jac*STROKES, atol=1e-12)
            time = exp["time"][0, 10, 3, j]
            delta = np.array([np.interp(time, t, channel) for channel in cmd.T])
            coeff.append(wave+jac @ (delta*STROKES))

        options = [{}, dict(jones_on=True, source_jones=[[[.2, 0], [.3, .1]]]),
                   dict(tmm_on=True), dict(em_on=True, rcwa_order=2, rcwa_adaptive=False, ml_pairs=4),
                   dict(em_on=True, jones_on=True, tmm_on=True, rcwa_order=2, rcwa_adaptive=False,
                        source_jones=[[[1., 0.], [.2, .4]]], ml_pairs=4),
                   dict(compute_backend="auto")]
        if compute_backend.backend_status(dict(compute_backend="gpu"))["available"]:
            options.append(dict(compute_backend="gpu"))
        for opt in options:
            with self.subTest(opt=opt), patch.object(
                    mirror_trace, "wave_delta", side_effect=AssertionError):
                actual = wafer_imaging.local(dict(c, **opt), exp, 133)
                # 两个样本的几何残差均为零，常规成像器独立完成倾斜和漂移积分。
                ref = dict(c, **opt, trace_on=False, scan_on=True, scan_count=2,
                           aberration_on=True, field_coeff=coeff)
                expected = optics.Optics(ref, self.mask).image(15.)
                close(actual["image"], expected, atol=2e-12, rtol=0)
                close(actual["effective_focus"], exp["focus_ma"][0, 10, 3], atol=1e-10)

        # 全片传播复用规划后已求得的场响应，不再逐点计算 Jacobian。
        with patch.object(mirror_trace, "jacobian", side_effect=AssertionError), \
                patch.object(mirror_trace, "wave_delta", side_effect=AssertionError):
            result = wafer_imaging.run(c, exp)
        close(result["effective_focus"], exp["focus_ma"].ravel(), atol=1e-10)
        close(result["effective_blur"], exp["focus_msd"].ravel(), atol=1e-10)

    def test_rcwa_paths_shared_across_slit_and_dynamic_commands(self):
        for scheme in ("0", "3"):
            c = dict(self.c, trace_on=False, aberration_on=True, coeff=.25*np.eye(64)[3],
                     source="custom", source_points=[[0., 0., 1.], [.4, 0., 2.]],
                     em_on=True, rcwa_order=2, rcwa_adaptive=False, ml_pairs=4,
                     scan12c=dict(self.c["scan12c"], scheme=scheme, samples=3))
            with self.subTest(scheme=scheme), patch.object(etc_optics, "_static",
                                                          wraps=etc_optics._static) as fit:
                grid = scan.run(c, grid="exposure")
                self.assertEqual(fit.call_count, int(scheme == "3"))
                with patch.object(optics, "Optics", wraps=optics.Optics) as models, \
                        patch.object(em_response.Electromagnetic, "vectors", autospec=True,
                                     side_effect=em_response.Electromagnetic.vectors) as vectors:
                    result = wafer_imaging.run(c, grid)
                self.assertGreaterEqual(result["stats"]["images"], 3)
                self.assertEqual(models.call_count, 1)
                self.assertEqual(vectors.call_count, 2)

    def test_rcwa_manual_limit_and_adaptive_early_stop(self):
        # 贯穿周期的线条只激励一维衍射级次，适合实测 20 阶上限。
        c = dict(self.c, trace_on=False, size=96., n=128, length=96., cd=28., ml_pairs=4,
                 image_etc_on=True, image_etc_steps=3, em_on=True,
                 rcwa_order=20, rcwa_adaptive=False, rcwa_tol=.2,
                 scan12c=dict(self.c["scan12c"], scheme="2"))
        mask = layout.raster(c)
        self.assertTrue(np.all(mask == mask[:1]))
        plan = scan.run(c)
        for adaptive in (False, True):
            cfg = dict(c, rcwa_adaptive=adaptive)
            grid = scan.run(cfg, grid="exposure", planned=plan)
            self.assertEqual(grid["planning"] is plan, not adaptive)
            point = wafer_imaging.local(cfg, grid, 123)
            direct = optics.Optics(cfg, mask)
            direct.image()
            record = direct.electromagnetic.reports[0]
            if adaptive:
                self.assertTrue(record["converged"])
                self.assertLess(record["order"], 20)
            else:
                self.assertEqual(record["order"], 20)
            self.assertEqual(point["rcwa_report"], em_response.format_reports(direct.electromagnetic.reports))
            self.assertEqual(grid["image_etc"]["rcwa_report"], point["rcwa_report"])

    def test_rcwa_modes_match_direct_propagation_and_log_nonconvergence(self):
        self.addCleanup(compute_backend.clear_response_cache)
        for method in ("full", "tiles", "hybrid"):
            local = method != "full"
            c = dict(self.c, trace_on=False, aberration_on=True, size=128. if local else 64.,
                     em_on=True, rcwa_order=1, rcwa_method=method, rcwa_adaptive=True,
                     rcwa_tile_nm=64., rcwa_overlap=.25, rcwa_fraction=.5, rcwa_tol=1e-6,
                     image_etc_on=True, image_etc_steps=3, ml_pairs=4,
                     scan12c=dict(self.c["scan12c"], scheme="0"))
            events = []

            def progress(fraction, message):
                if fraction == 1.:
                    events.append(message)

            compute_backend.clear_response_cache()
            with self.subTest(method=method), self.assertLogs("litho.scanning", level="INFO") as logs, \
                    patch.object(em_response, "_solve", wraps=em_response._solve) as solve:
                plan = scan.run(c, progress)
                grid = scan.run(c, grid="exposure", planned=plan)
                self.assertIs(grid["planning"], plan)
                result = wafer_imaging.run(c, grid, progress)
                point = wafer_imaging.local(c, grid, 123, progress)
                direct = optics.Optics(dict(c, scan_count=2, scan_on=True), layout.raster(c))
                close(point["image"], direct.image(c["focus"]), atol=2e-12, rtol=0)
                # 查表、全片、精算、直接成像复用同一源点的完整掩模响应及诊断。
                self.assertEqual(solve.call_count, 1)
                report = em_response.format_reports(direct.electromagnetic.reports)
                self.assertFalse(direct.electromagnetic.reports[0]["converged"])
                self.assertRegex(report, "未(确认)?收敛")
                for item in (plan["image_etc"], result, point):
                    self.assertEqual(item["rcwa_report"], report)
                self.assertEqual(len(events), 3)
                self.assertTrue(all(report in msg for msg in events))
                self.assertGreaterEqual(sum(report in msg for msg in logs.output), 3)
                with self.assertRaisesRegex(ValueError, "不匹配"):
                    wafer_imaging.local(dict(c, rcwa_tol=.02), grid, 123)

    def test_forced_backend_errors_propagate(self):
        c = dict(self.c, compute_backend="gpu")
        c["scan12c"]["scheme"] = "2"
        exp = scan.run(c, grid="exposure")
        with patch.object(compute_backend, "fft2", side_effect=RuntimeError("GPU")) as fft:
            with self.assertRaisesRegex(RuntimeError, "GPU"):
                wafer_imaging.local(c, exp, 3)
            self.assertEqual(fft.call_args.args[1]["compute_backend"], "gpu")


if __name__ == "__main__":
    unittest.main()
