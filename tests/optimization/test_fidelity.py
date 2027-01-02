"""数值收敛对比与离屏对话框测试。"""
import json
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QWidget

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

    def _run_review(self, dialog):
        dialog.start.click()
        self.assertIsNotNone(dialog.worker)
        self.assertFalse(dialog.mode.isEnabled())
        self.assertFalse(dialog.orders.isEnabled())
        loop = QEventLoop()
        dialog.worker.finished.connect(loop.quit)
        QTimer.singleShot(10000, loop.quit)
        loop.exec()
        if dialog.worker:
            dialog.reject()
            dialog.worker.wait()
            self.fail("复核超时")
        self.assertEqual(len(dialog.rows), 2, dialog.detail.text())
        self.assertTrue(dialog.start.isEnabled())
        self.assertFalse(dialog.apply.isEnabled())
        self.assertFalse(dialog.preview.pixmap().isNull())

    def test_review_opt_in_and_preflight(self):
        with patch.object(f.rcwa_compare, "compare") as review, patch.object(f.layout, "raster") as raster:
            d = f.Editor(None, dict(f.precision.benchmark(), rcwa_order=20))
            self.assertEqual(d.mode.currentIndex(), 0)
            self.assertTrue(d.start.isEnabled())
            d.mode.setCurrentIndex(1)
            self.assertEqual(d.mode.tabText(1), "RCWA 增阶复核")
            self.assertTrue(d.apply.isHidden())
            self.assertIn("上限", d.detail.text())
            self.assertFalse(d.start.isEnabled())
            d.low.setValue(1)
            self.assertIn("至少需要 h=2", d.detail.text())
            self.assertFalse(d.start.isEnabled())
            d.low.setValue(3)
            self.assertTrue(d.start.isEnabled())
            d.show()
            d.high.setFocus()
            self.app.processEvents()
            QTest.keyClick(d.high, Qt.Key_Return)
            self.assertIsNone(d.worker)
            self.assertTrue(d.isVisible())
            d.high.setValue(3)
            self.assertFalse(d.start.isEnabled())
            d.mode.setCurrentIndex(0)
            self.assertTrue(d.start.isEnabled())
            self.assertEqual(d.table.rowCount(), 4)
            d.close()
            for c, expected in (({}, "启用 RCWA"), (dict(f.precision.benchmark(), n=2048), "网格")):
                d = f.Editor(None, c)
                d.mode.setCurrentIndex(1)
                self.assertFalse(d.start.isEnabled())
                self.assertIn(expected, d.detail.text())
                d.close()
            review.assert_not_called()
            raster.assert_not_called()

    def test_review_result_and_reset(self):
        c = dict(f.precision.benchmark(), rcwa_order=3, rcwa_adaptive=True)
        d = f.Editor(None, c)
        d.mode.setCurrentIndex(1)
        with patch.object(f, "compare", side_effect=AssertionError):
            self._run_review(d)
        self.assertEqual(d.config, c)
        self.assertEqual(d.table.item(0, 0).text(), "基准 h=3")
        self.assertEqual(d.table.item(1, 0).text(), "复核 h=5")
        self.assertEqual(d.table.item(1, 1).text(), "合格")
        self.assertIn("超差 → 合格", d.detail.text())
        for j, key in enumerate(("cd", "dcd", "epe", "depe", "rms", "peak"), 2):
            self.assertEqual(d.table.item(1, j).text(), f"{d.rows[1][key]:.6g}")
        d.high.setValue(6)
        self.assertFalse(d.rows)
        self.assertIsNone(d.table.item(1, 0))
        d.mode.setCurrentIndex(0)
        self.assertFalse(d.apply.isHidden())
        self.assertEqual(d.table.columnCount(), 7)
        d.close()

    def test_review_selected_optimized_point_and_stale(self):
        c = dict(f.precision.benchmark(), rcwa_order=3, rcwa_method="hybrid", rcwa_tile_nm=64.)
        cfg = dict(c, source="custom", source_points=[[0., 0., 1.]])
        parent = QWidget()
        goal = f.layout.raster(c)
        actual = np.roll(goal, 1, axis=1)
        parent.record = dict(c=cfg, mask=actual, goal=goal, sraf=np.zeros_like(goal), opt={},
                             result=dict(focus=[0., 13.], dose=[30., 0., 65.]))
        parent.displayed = (1, 1)
        d = f.Editor(parent, c)
        d.mode.setCurrentIndex(1)
        self.assertIn("优化光源", d.heading.text())
        self.assertIn("离焦 +13 nm", d.heading.text())
        self.assertIn("剂量 0 mJ", d.heading.text())
        self.assertIn("未选区", d.order_note.text())
        self.assertIs(d.inputs["mask"], actual)
        self.assertIs(d.inputs["target_mask"], goal)
        self.assertEqual(d.point["source"], "custom")
        with patch.object(f.layout, "raster", side_effect=AssertionError):
            self._run_review(d)
        self.assertIn("失印", d.detail.text())
        self.assertIn("未曝光", d.detail.text())
        self.assertEqual(d.table.item(1, 3).text(), "—")
        self.assertEqual(d.table.item(1, 5).text(), "—")
        self.assertGreater(float(d.table.item(1, 6).text()), 0.)
        self.assertEqual(cfg["dose"], 65.)
        d.close()
        parent.stale = True
        d = f.Editor(parent, c)
        d.mode.setCurrentIndex(1)
        self.assertFalse(d.inputs)
        self.assertIn("未使用上次结果", d.heading.text())
        self.assertEqual(d.point, c)
        d.close()

    def test_close_review_in_progress(self):
        d = f.Editor(None, f.precision.benchmark())
        d.mode.setCurrentIndex(1)
        def start():
            d.start.click()
            d.close_button.click()
        QTimer.singleShot(0, start)
        self.assertEqual(d.exec(), QDialog.Rejected)
        self.assertIsNone(d.worker)
        self.assertFalse(d.rows)

    def test_cancel_edit(self):
        QTimer.singleShot(0, lambda: self.app.activeModalWidget().reject())
        self.assertIsNone(f.edit(None, {}))


if __name__ == "__main__":
    unittest.main()
