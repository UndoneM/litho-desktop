"""逐场动态镀膜的扫描曝光、镜姿换算和缓存隔离。"""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from litho.imaging import compute_backend, em_response, layout, optics, resist
from litho.scanning import image_etc, scan, wafer_imaging as wafer


_SCALE = np.array([100., 100., 50., 2., 2., 5.]*5)


def _config(**options):
    c = dict(n=64, size=64., source="point", pattern="V", count=1, length=48., cd=16.,
             na=.33, tmm_on=True, dynamic_coating=True, polarization="x", mask3d_on=False,
             mirror_pose=np.linspace(-.7, .9, 30).tolist(), scan_on=True, compute_backend="cpu",
             scan12c=dict(extent="single", scheme="4", surface="flat", samples=2,
                          z_limit=0., x_limit=0., y_limit=0., focus_step=0.))
    return dict(c, **options)


def _single(c, mask, x, slit, pose, coeff, focus):
    # 逐点独立实例。把漂移换成两项单位 RMS 倾斜，直接用 Optics.image 传播。
    wave = np.array(coeff, float)
    wave[1:3] += .5*c["na"]*slit*np.array([c.get("drift_x", 0.), c.get("drift_y", 0.)])
    cfg = dict(c, _field_x_mm=x, _slit_pos=slit, mirror_pose=pose.tolist(),
               scan_on=False, trace_on=False, aberration_on=True, coeff=wave, field_coeff=[])
    return optics.Optics(cfg, mask).image(focus)


class DynamicCoatingScan(unittest.TestCase):
    def test_real_plan_single_point_wave_and_pose(self):
        c = _config(focus=15., scan_tilt=6., drift_x=2., drift_y=-.7, trace_on=True,
                    coeff=(.25*np.eye(64)[3]).tolist())
        mask = layout.raster(c)
        plan = scan.run(c, grid="exposure")
        etc = plan["etc"]
        self.assertTrue(etc.static.any())
        self.assertTrue(plan["commands"][0][:, :30].any())
        self.assertTrue(plan["commands"][0][:, 30:].any())
        # 非中心列，真实时刻。分别插值 46 个通道，DM 不应进入镜姿。
        row, col = 10, 3
        t = plan["trajectory"][0][:, 0]
        expected = np.zeros_like(mask, float)
        poses = []
        for k, slit in enumerate(plan["pos"]):
            time = plan["time"][0, row, col, k]
            cmd = np.array([np.interp(time, t, channel) for channel in plan["commands"][0].T])
            pose = c["mirror_pose"] + _SCALE*(etc.static+cmd[:30])
            poses.append(pose)
            coeff = etc.wave[col, k] + etc.sensitivity[col, k] @ cmd
            z = c["focus"] + slit*c["scan_tilt"] + plan["nce"][0, row, col, k]
            expected += plan["weights_by_x"][col, k]*_single(c, mask, -6., slit, pose, coeff, z)
        with patch.object(optics, "Optics", wraps=optics.Optics) as models, patch(
                "litho.imaging.mirror_trace.wave_delta", side_effect=AssertionError):
            point = wafer.local(c, plan, row*13+col, mask=mask)
        self.assertEqual(models.call_count, 2)
        for k, call in enumerate(models.call_args_list):
            cfg = call.args[0]
            self.assertFalse(cfg["scan_on"])
            self.assertTrue(cfg["_trace_applied"])
            self.assertEqual(cfg["_field_x_mm"], -6.)
            self.assertEqual(cfg["_slit_pos"], plan["pos"][k])
            assert_allclose(cfg["mirror_pose"], poses[k], atol=1e-12, rtol=0)
        assert_allclose(point["image"], expected, atol=2e-12, rtol=0)
        self.assertAlmostEqual(point["effective_focus"], plan["focus_ma"][0, row, col])

    def test_identical_wave_different_pose_and_column(self):
        # 仅一个正权点。波前、离焦和权重完全相同，按镜姿及场内 X 区分工况。
        c = _config()
        mask = layout.raster(c)
        active = np.zeros((1, 3, 13), bool)
        active[0, :, 2] = active[0, 0, 10] = True
        etc = SimpleNamespace(static=np.linspace(-.2, .2, 30), wave=np.zeros((13, 2, 64)),
                              sensitivity=np.zeros((13, 2, 64, 46)))
        times = np.full(active.shape+(2,), np.nan)
        times[0, :, :, 1] = np.array([12., 10.5, 12.])[:, None]
        q = np.zeros((2, 46))
        q[1, 9] = 1.
        plan = dict(valid=active, pos=[-.6, .32], weights=[0., 1.], time=times,
                    nce=np.zeros_like(times), trajectory=[np.array([[10.], [12.]])],
                    etc=etc, commands=[q])
        with self.assertLogs(wafer.__name__, level="INFO") as logs, patch.object(
                resist, "develop", wraps=resist.develop) as develop:
            grid = wafer.run(c, plan, mask=mask)
        self.assertIn("动态镀膜", logs.output[0])
        self.assertEqual(grid["stats"]["unique"], 3)
        self.assertEqual(grid["stats"]["images"], 3)
        self.assertEqual(develop.call_count, 3)
        for call, (x, fraction) in zip(develop.call_args_list, [(-8., 1.), (8., 1.), (-8., .25)]):
            pose = c["mirror_pose"] + _SCALE*(etc.static+fraction*q[1, :30])
            expected = _single(c, mask, x, .32, pose, np.zeros(64), 0.)
            assert_allclose(call.args[1], expected, atol=2e-12, rtol=0)
        self.assertIn("动态镀膜", grid["note"])
        # 固定的实测瞳或关闭 TMM 时退回共用一条光路。
        table = np.zeros((1, 1, 2, 2, 2))
        table[0, 0, :, :, 0] = np.eye(2)
        for overrides in (dict(jones_on=True, jones_map=table), dict(tmm_on=False),
                          dict(dynamic_coating=False)):
            with patch.object(optics, "Optics", wraps=optics.Optics) as models:
                fixed = wafer.run(dict(c, **overrides), plan, mask=mask)
            self.assertEqual(models.call_count, 1)
            self.assertEqual(fixed["stats"]["unique"], 1)

    def test_no_commands_and_static_map(self):
        for scheme in ("0", "2"):
            c = _config(coeff=(.25*np.eye(64)[3]).tolist())
            c["scan12c"].update(scheme=scheme, samples=1)
            plan = scan.run(c, grid="exposure")
            # 同列各行无残差，静态姿态只建 13 条光路。
            with self.assertLogs(wafer.__name__, level="WARNING") as logs, patch.object(
                    optics, "Optics", wraps=optics.Optics) as models:
                result = wafer.run(c, plan)
            self.assertIn("耗时较长", logs.output[0])
            self.assertEqual(models.call_count, 13)
            self.assertEqual(result["stats"]["unique"], 13)
            pose = np.array(c["mirror_pose"])
            if scheme == "2":
                pose += _SCALE*plan["etc"].static
            for col, call in enumerate(models.call_args_list):
                cfg = call.args[0]
                self.assertEqual(cfg["_field_x_mm"], 2.*col-12.)
                self.assertEqual(cfg["_slit_pos"], 0.)
                assert_array_equal(cfg["mirror_pose"], pose)

    def test_real_static_lookup_matches_center_exposure(self):
        c = _config(image_etc_on=True, image_etc_steps=3, image_etc_span=18.,
                    dose=70., target="V", length=64., cd=24., coeff=(.05*np.eye(64)[3]).tolist())
        c["scan12c"].update(scheme="2", samples=1, z_limit=1e3, x_limit=100., y_limit=100.)
        with patch.object(optics, "Optics", wraps=optics.Optics) as models:
            plan = scan.run(c, grid="exposure")
        cfg = models.call_args.args[0]
        self.assertTrue(plan["etc"].static.any())
        assert_array_equal(cfg["mirror_pose"], c["mirror_pose"] + _SCALE*plan["etc"].static)
        point = wafer.local(c, plan, 123)
        table = plan["image_etc"]
        best = np.argmin(table["loss"])
        self.assertTrue(point["valid"] and table["valid"][best])
        self.assertAlmostEqual(point["effective_focus"], table["focus_nm"][best], places=6)
        self.assertAlmostEqual(point["cd"], table["cd_nm"][best], places=8)
        self.assertAlmostEqual(point["epe"], table["epe_nm"][best], places=8)

    def test_rcwa_shared_across_reverse_scan_and_dark_sample(self):
        c = _config(em_on=True, rcwa_order=2, rcwa_adaptive=False, ml_pairs=4,
                    target="V", length=64., cd=24.)
        mask = layout.raster(c)
        valid = np.zeros((1, 1, 13), bool)
        valid[0, 0, 11] = True
        times = np.full(valid.shape+(3,), np.nan)
        times[0, 0, 11] = [13., np.nan, 10.5]
        etc = SimpleNamespace(static=np.zeros(30), wave=np.zeros((13, 3, 64)),
                              sensitivity=np.zeros((13, 3, 64, 46)))
        q = np.zeros((2, 46))
        q[1, 9] = 1.
        plan = dict(valid=valid, pos=[-.5, .1, .5], weights=[1., 0., 3.], time=times,
                    nce=np.zeros_like(times), trajectory=[np.array([[10.], [14.]])],
                    etc=etc, commands=[q])
        compute_backend.clear_response_cache()
        self.addCleanup(compute_backend.clear_response_cache)
        with patch.object(em_response, "_solve", wraps=em_response._solve) as solve:
            point = wafer.local(c, plan, 11, mask=mask)
        self.assertEqual(solve.call_count, 1)
        self.assertIn("RCWA", point["rcwa_report"])
        expected = np.zeros_like(mask, float)
        for weight, slit, fraction in [(.25, -.5, .75), (.75, .5, .125)]:
            pose = c["mirror_pose"] + fraction*q[1, :30]*_SCALE
            expected += weight*_single(c, mask, 10., slit, pose, np.zeros(64), 0.)
        assert_allclose(point["image"], expected, atol=2e-12, rtol=0)

    def test_static_lookup_center_preserves_base(self):
        c = _config(image_etc_on=True, image_etc_steps=3, _field_x_mm=12., _slit_pos=.5)
        base = np.array(c["mirror_pose"])
        cmd = np.linspace(-.2, .2, 30)
        with patch.object(optics, "Optics", wraps=optics.Optics) as models:
            obj = image_etc.Objective(c, np.zeros((2, 64)), 0., np.array([.3, .7]),
                                      lambda *args: None, None, static=cmd)
        cfg = models.call_args.args[0]
        self.assertEqual(cfg["_field_x_mm"], 0.)
        self.assertNotIn("_slit_pos", cfg)
        self.assertTrue(cfg["scan_on"] and cfg["_trace_applied"])
        assert_array_equal(cfg["mirror_pose"], base+cmd*_SCALE)
        assert_array_equal(c["mirror_pose"], base)
        self.assertEqual(c["_slit_pos"], .5)
        self.assertIn("静态镜姿", obj.table["note"])


if __name__ == "__main__":
    unittest.main()
