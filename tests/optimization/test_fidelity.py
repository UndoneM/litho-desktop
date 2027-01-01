"""数值收敛对比与离屏对话框测试。"""
import json
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QDialog

import litho.optimization.fidelity as f


class ComparisonTests(unittest.TestCase):
    def test_roundoff_preview(self):
        delta = np.array([[-1e-16, 1e-16]])
        self.assertTrue((f._preview(delta, 1e-16) == 248).all())

    def test_pixel_centers(self):
        def wave(n):
            x = (np.arange(n) + .5) / n
            return .5 + .3 * np.sin(2*np.pi*(3*x[:, None] - 7*x))
        np.testing.assert_allclose(f._aligned(wave(256), 128), wave(128), atol=2e-14)

    def test_local_period_after_refinement(self):
        c = dict(n=128, size=96., pattern="V", count=1, cd=20., length=64.,
                 source="point", scan_on=False, em_on=True, rcwa_order=1, rcwa_adaptive=False,
                 rcwa_method="tiles", rcwa_tile_nm=48., compute_backend="cpu")
        with self.assertRaises(ValueError):
            f.compare(dict(c, rcwa_method="full"))
        rows = f.compare(c)
        self.assertEqual(rows[1]["change"], {"n": 256})
        self.assertTrue(np.isfinite(rows[1]["rms"]))
        self.assertIn("RCWA", rows[1]["reason"])

        # 局部周期从 81.25 nm 增至 82.03125 nm，加密后超出 1 阶覆盖范围。
        c.update(size=200., rcwa_tile_nm=82.5)
        self.assertEqual(f.precision.required_order(c), 1)
        self.assertEqual(f.precision.required_order(dict(c, n=256)), 2)
        with patch.object(f, "_simulate", wraps=f._simulate) as simulate:
            rows = f.compare(c)
        self.assertEqual(simulate.call_count, 1)
        self.assertTrue(rows[1]["skip"])
        self.assertFalse(rows[1]["change"])

    def test_independent_trials(self):
        c = dict(n=128, focus=7, dose=42, drift_x=5, stochastic_on=True,
                 profile="custom", weights=[1, 3], scan_count=2,
                 field_coeff=[[v] * 64 for v in (0., .01)])
        before = json.dumps(c)
        progress = []
        with patch.object(f, "_simulate", wraps=f._simulate) as simulate:
            rows = f.compare(c, lambda p, msg: progress.append(p))
        self.assertEqual(progress, [0, .25, .5, .75, 1])
        self.assertEqual(len(simulate.call_args_list), 4)
        for call, row in zip(simulate.call_args_list, rows):
            expected = dict(c, stochastic_on=False, **row["change"])
            self.assertEqual(call.args[0], expected)
        self.assertEqual(rows[1]["change"], {"n": 256})
        self.assertEqual(set(rows[2]["change"]), {"source_count"})
        self.assertGreater(rows[2]["counts"][1], rows[0]["counts"][1])
        self.assertEqual(rows[3]["change"], dict(scan_count=4, weights=[1, 1.5, 2.5, 3]))
        for row in rows[1:]:
            self.assertAlmostEqual(row["dcd"], row["cd"] - rows[0]["cd"])
            self.assertGreater(row["rms"], 0)
            self.assertGreaterEqual(row["peak"], row["rms"])
        self.assertEqual(json.dumps(c), before)

    def test_fixed_source_and_invalid_cd(self):
        for mode in ("point", "custom"):
            rows = f.compare(dict(n=128, source=mode, source_points=[[0, 0, 1]],
                                  scan_on=False, dose=0))
            self.assertTrue(rows[2]["skip"])
            self.assertTrue(rows[3]["skip"])
            self.assertTrue(np.isnan(rows[1]["dcd"]))
            self.assertTrue(np.isfinite(rows[1]["rms"]))

    def test_limits(self):
        with patch.object(f.layout, "raster") as raster:
            for config in (dict(n=2048), dict(scan_count=100), dict(source_count=4096),
                           dict(source_count=200, scan_count=50)):
                with self.assertRaises(ValueError):
                    f.compare(config)
            raster.assert_not_called()
        rows = f.compare(dict(n=128, scan_count=40, source="quad", source_count=1))
        self.assertGreater(rows[2]["counts"][1], rows[0]["counts"][1])
        self.assertTrue(rows[3]["skip"])

    def test_cancel(self):
        with patch.object(f.layout, "raster") as raster:
            with self.assertRaises(InterruptedError):
                f.compare({}, cancel=lambda: True)
            raster.assert_not_called()
        stopped = []
        with self.assertRaises(InterruptedError):
            f.compare(dict(n=128), lambda p, msg: stopped.append(p), lambda: .25 in stopped)


class DialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_apply(self):
        c = dict(n=128, source="point", stochastic_on=True, other={"a": [1]})
        def start():
            d = self.app.activeModalWidget()
            d.start.click()
            d.worker.finished.connect(d.apply.click)
            QTimer.singleShot(5000, d.reject)
        QTimer.singleShot(0, start)
        result = f.edit(None, c)
        self.assertEqual(result, dict(c, n=256))
        self.assertEqual(c["n"], 128)
        self.assertIsNot(result["other"], c["other"])
        json.dumps(result)

    def test_close_running(self):
        d = f.Editor(None, dict(n=128))
        def start():
            d.start.click()
            d.close()
        QTimer.singleShot(0, start)
        self.assertEqual(d.exec(), QDialog.Rejected)
        self.assertIsNone(d.worker)
        self.assertFalse(d.apply.isEnabled())

    def test_cancel_edit(self):
        QTimer.singleShot(0, lambda: self.app.activeModalWidget().reject())
        self.assertIsNone(f.edit(None, {}))


if __name__ == "__main__":
    unittest.main()
