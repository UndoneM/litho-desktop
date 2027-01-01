"""小型纯 CPU 算例，覆盖真实后台进程、散点复用和窗口工作线程。"""
import os
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import QObject
from PySide6.QtWidgets import QApplication

from litho.core import simulation_host
from litho.scanning import wafer_imaging, wafer_inputs
from litho.ui.scanning import scan_ui, wafer_ui


def config():
    points = np.array([[0, 0, 0], [10, 0, 1], [0, 10, 2], [-10, -10, -1]])
    return dict(
        n=64, size=96., pattern="H", count=1, length=84., dose=40.,
        source="custom", source_points=[[0., 0., 1.], [.3, 0., 1.]],
        compute_backend="cpu", em_on=True, rcwa_eig="cpu", rcwa_workers=2,
        rcwa_order=3, rcwa_adaptive=False, ml_pairs=4,
        image_etc_on=True, image_etc_steps=3,
        scan12c=dict(extent="single", samples=1, scheme="3", focus_step=10.,
                     surface="xyz", xyz_method="direct", xyz=wafer_inputs._pack_xyz(points)))


class IsolatedUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.parent = QObject()
        self.c = config()

    def run_job(self, job):
        job.start()
        if not job.wait(30000):
            job.stop.set()
            job.wait()
            self.fail("工作线程未按时结束")
        self.assertFalse(job.error, job.error)

    def execute(self, job):
        self.run_job(job)
        self.assertFalse(job.stop.is_set())
        return job.data

    def test_process_scatter_reuse_and_local(self):
        with patch.object(simulation_host, "should_isolate", return_value=True), \
                patch.object(simulation_host, "run", wraps=simulation_host.run) as host:
            job = scan_ui.Job(self.parent, scan_ui._plan, (self.c,))
            plan, preview = self.execute(job)
            self.assertIn("CPU", job.backend)
            self.assertEqual(preview[2].shape, (121, 121))
            self.assertFalse(plan["model"]._tree.data.flags.writeable)
            self.assertEqual(float(plan["model"](10., 0.)), 1.)
            exposure = wafer_ui.Exposure(self.parent, self.c)
            exposure.planned = plan
            data = self.execute(exposure)
            self.assertNotIn("nce", host.call_args.args[1][1])
            self.assertNotIn("time", host.call_args.args[1][1])
            self.assertIs(data.plan["planning"], plan)
            self.assertIs(data.plan["model"], plan["model"])
            self.assertIs(data.plan["image_etc"], plan["image_etc"])
            self.assertEqual(data.total, 13*19)
            self.assertGreater(data.measurable["目标"], 0)
            self.assertIn("CPU", data.backend)
            point = wafer_ui.Exposure(self.parent, self.c)
            point.point = (data.plan, 124)
            local = self.execute(point)
            self.assertEqual(host.call_count, 3)
            self.assertNotIn("planning", host.call_args.args[1][1])
            self.assertNotIn("model", host.call_args.args[1][1])
        expected = wafer_ui.calculate(self.c, lambda *args: None, lambda: False, planned=plan)
        np.testing.assert_allclose(data.grid["cd"], expected.grid["cd"], equal_nan=True)
        np.testing.assert_allclose(data.plan["nce"], expected.plan["nce"])
        exact = wafer_imaging.local(self.c, expected.plan, 124)
        np.testing.assert_allclose(local["image"], exact["image"])
        np.testing.assert_allclose(local["focuses"], exact["focuses"])
        self.assertEqual(local["error"], 0.)

    def test_stale_plan_rebuilt_in_process(self):
        old = scan_ui._plan(dict(self.c, image_etc_on=False))[0]
        exposure = wafer_ui.Exposure(self.parent, self.c)
        exposure.planned = old
        with patch.object(simulation_host, "should_isolate", return_value=True):
            data = self.execute(exposure)
        self.assertIsNot(data.plan["planning"], old)
        self.assertIn("image_etc", data.plan["planning"])
        self.assertIs(data.plan["model"], data.plan["planning"]["model"])
        self.assertFalse(data.plan["model"]._tree.indices.flags.writeable)
        self.assertNotIn("image_etc", old)

    def test_cancel_on_process_progress(self):
        job = wafer_ui.Exposure(self.parent, self.c)
        reports = []

        def cancel_on_progress(fraction, message):
            reports.append((fraction, message))
            job.stop.set()

        job.report = cancel_on_progress
        with patch.object(simulation_host, "should_isolate", return_value=True):
            self.run_job(job)
        self.assertTrue(reports)
        self.assertTrue(job.stop.is_set())
        self.assertIsNone(job.data)

    def test_geometry_export_and_light_jobs_bypass_transport(self):
        with patch.object(simulation_host, "run") as host, \
                patch.object(simulation_host, "should_isolate", return_value=False) as policy, \
                patch.object(scan_ui.pickle, "dumps", side_effect=AssertionError):
            c = dict(self.c, image_etc_on=False)
            self.execute(scan_ui.Job(self.parent, scan_ui._plan, (c,)))
            export = wafer_ui.Exposure(self.parent, c)
            export.export_path = "unused.csv"
            export.data = Mock()
            self.execute(export).export.assert_called_once()
            policy.assert_not_called()
            light = dict(self.c, em_on=False)
            self.execute(scan_ui.Job(self.parent, scan_ui._plan, (light,)))
            data = self.execute(wafer_ui.Exposure(self.parent, light))
            point = wafer_ui.Exposure(self.parent, light)
            point.point = (data.plan, 123)
            self.execute(point)
            host.assert_not_called()

    def test_unpicklable_input_stays_in_thread(self):
        c = dict(self.c, em_on=False, extra=lambda: None)
        with patch.object(simulation_host, "should_isolate", return_value=True), \
                patch.object(simulation_host, "run") as host:
            plan, _ = self.execute(scan_ui.Job(self.parent, scan_ui._plan, (c,)))
            exposure = wafer_ui.Exposure(self.parent, c)
            exposure.planned = plan
            data = self.execute(exposure)
            self.assertIs(data.plan["planning"], plan)
            point = wafer_ui.Exposure(self.parent, c)
            point.point = (data.plan, 123)
            self.assertEqual(self.execute(point)["error"], 0.)
            host.assert_not_called()

    def test_interruption_and_solver_error_are_not_retried(self):
        with patch.object(simulation_host, "should_isolate", return_value=True), \
                patch.object(simulation_host, "run", side_effect=[InterruptedError, RuntimeError("求解失败")]) as host:
            plan = scan_ui.Job(self.parent, scan_ui._plan, (self.c,))
            plan.run()
            self.assertTrue(plan.stop.is_set())
            self.assertIsNone(plan.data)
            exposure = wafer_ui.Exposure(self.parent, self.c)
            exposure.run()
            self.assertEqual(exposure.error, "求解失败")
            self.assertIsNone(exposure.data)
            self.assertEqual(host.call_count, 2)


if __name__ == "__main__":
    unittest.main()
