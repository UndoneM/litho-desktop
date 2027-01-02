"""光学诊断与实际电磁、参考处方结果的离屏对照。"""
import csv
import os
import tempfile
import time
import unittest
from copy import deepcopy
from pathlib import Path
from threading import Event, get_ident
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6 import QtCore as C, QtWidgets as Q

from litho.core import precision
from litho.imaging import em_response, mirror_trace, optics, rcwa
from litho.ui.imaging import orders_ui, wave_ui
from litho.ui.imaging.order_modes_ui import _rcwa_orders, _write_orders


def case(**changes):
    c = dict(n=32, size=48., source="custom", source_points=[[0, 0, 1], [0, .5, 3]],
             compute_backend="cpu", precision_mode="fast", em_on=True, rcwa_order=2, rcwa_adaptive=False,
             jones_on=True, source_jones=[[[1, 0], [0, 0]], [[1, 0], [0, 1]]],
             mask3d_on=True, tmm_on=True, scan_count=1)
    c.update(changes)
    mask = np.zeros((32, 32))
    mask[5:23, 3:16] = 1.
    return c, mask


class PowerTests(unittest.TestCase):
    def test_scalar_snapshot_and_source_power_against_abbe(self):
        c, mask = case(trace_on=True, mirror_pose=[.1]+[0.]*29)
        original = deepcopy(c)
        with patch.object(em_response, "solve_mask", side_effect=AssertionError), \
                patch.object(mirror_trace, "wave_delta", side_effect=AssertionError):
            data = orders_ui.Spectrum(c, mask)
        self.assertEqual(c, original)
        reference = optics.Optics(dict(c, em_on=False, jones_on=False, trace_on=False,
                                       tmm_on=False, polarization="scalar"), mask)
        np.testing.assert_allclose(data.op.spec, reference.spec)
        self.assertAlmostEqual(data.average_total, reference.image().mean())
        op = optics.Optics(c, mask)
        mean = op.components().mean(axis=(1, 2))
        mask.fill(0)
        c["source_jones"][1][0][0] = 0
        for i in range(2):
            rows = _rcwa_orders(data, i, lambda: False)
            self.assertEqual(len(rows), 25)
            self.assertAlmostEqual(sum(row[-1] for row in rows)/op.clear, mean[i], places=11)
            for mx, my, u, v, prop, inside, x, y, total, out in rows:
                self.assertAlmostEqual(total, x+y)
                if not (prop and inside):
                    self.assertEqual(out, 0.)
        self.assertNotAlmostEqual(data.average_total, op.image().mean())

    def test_tiles_and_hybrid_use_global_spectrum_and_match_abbe(self):
        for method in ("tiles", "hybrid"):
            with self.subTest(method=method):
                c, mask = case(size=160., rcwa_method=method, rcwa_tile_nm=60.,
                               rcwa_fraction=.3, rcwa_overlap=.2, tmm_on=False)
                data = orders_ui.Spectrum(c, mask)
                self.assertGreater(precision.required_orders(c, data.op.beams).max(), c["rcwa_order"])
                self.assertLessEqual(precision.required_order(c), c["rcwa_order"])
                op = optics.Optics(c, mask)
                means = op.components().mean(axis=(1, 2))
                for i, mean in enumerate(means):
                    rows = _rcwa_orders(data, i, lambda: False)
                    self.assertEqual(rows.info["method"], method)
                    self.assertGreater(rows.h, rows.info["order"])
                    self.assertEqual(rows[len(rows)//2][:2], (0, 0))
                    self.assertAlmostEqual(rows.exit/op.clear, mean, places=11)
                    # 逐个瞳内级次对比，避免仅凭总功率漏掉轴交换、符号或移位错误。
                    _, _, mx, my, _, _, _, vec, amp = op._path(i)
                    actual = rows.out[my+rows.h, mx+rows.h]/op.clear
                    np.testing.assert_allclose(actual, (abs(vec*amp)**2).sum(axis=0), atol=1e-13)

    def test_full_order_limit_uniform_layer_is_analytic(self):
        c, mask = case(rcwa_order=precision.MAX_ORDER, tmm_on=False)
        mask.fill(1.)
        for adaptive in (False, True):
            with self.subTest(adaptive=adaptive):
                c.update(rcwa_adaptive=adaptive)
                data = orders_ui.Spectrum(c, mask)
                rows = _rcwa_orders(data, 0, lambda: False)
                self.assertEqual(rows.h, rows.info["order"])
                self.assertEqual(len(rows), (2*rows.h+1)**2)
                self.assertIsNone(rows.info["converged"])
                self.assertEqual(rows.info["checked"], 0)
                self.assertEqual(rows.info["status"], "analytic")
                self.assertEqual(rows.h, 20)
                # 轴上 X 偏振入射的清场只含零级。
                expected = (abs(rcwa.clear(c, 0., 0.)[:, 0])**2).sum()
                self.assertAlmostEqual(rows.exit, expected)

    def test_cancel_during_large_spectrum_reduction(self):
        data = orders_ui.Spectrum(*case(tmm_on=False))
        matrix = np.zeros((257, 257, 2, 2), complex)
        checks = iter([False, False, True])
        with patch.object(em_response, "solve_mask", return_value=(matrix, {})):
            with self.assertRaises(InterruptedError):
                _rcwa_orders(data, 0, lambda: next(checks, True))

    def test_cancel_large_export_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "orders.csv"
            path.write_bytes(b"original")
            cancelled = Event()

            def rows():
                for i in range(2000):
                    if i == 100:
                        cancelled.set()
                    yield (i,)

            with self.assertRaises(InterruptedError):
                _write_orders(str(path), rows(), cancelled.is_set)
            self.assertEqual(path.read_bytes(), b"original")

    def test_coherent_source_cross_terms_and_nonpropagating_orders(self):
        c, mask = case(size=4., angle=0, mag=4, wavelength=16., apo_on=False,
                       tmm_on=False, rcwa_order=1, source_points=[[0, 0, 1]],
                       source_jones=[[[1, 0], [0, 1]]],
                       jones_map=[[[[[.25, 0], [0, 0]], [[0, 0], [.5, 0]]]]])
        data = orders_ui.Spectrum(c, mask)
        matrix = np.ones((3, 3, 2, 2), complex)
        matrix[1, 1] = [[.5, .5j], [.5, -.5j]]
        with patch.object(em_response, "solve_mask", return_value=(matrix, {})):
            rows = _rcwa_orders(data, 0, lambda: False)
        self.assertEqual(sum(row[4] for row in rows), 1)
        np.testing.assert_allclose(rows[4][-4:], [0, .5, .5, .125], atol=1e-14)
        self.assertAlmostEqual(sum(row[-2] for row in rows), .5)

    def test_bad_coverage_and_source_count_are_rejected_before_solving(self):
        for change in (dict(size=160), dict(rcwa_order=1.5), dict(rcwa_order=21),
                       dict(source_jones=[[[1, 0], [0, 0]]])):
            with self.subTest(change=change), patch.object(em_response, "solve_mask") as solve:
                data = orders_ui.Spectrum(*case(**change))
                with self.assertRaises(ValueError):
                    _rcwa_orders(data, 0, lambda: False)
                solve.assert_not_called()

    def test_disabled_jones_uses_unpolarized_power(self):
        c, mask = case(source="point", jones_on=False, polarization="scalar",
                       tmm_on=False, apo_on=False)
        data = orders_ui.Spectrum(c, mask)
        matrix = rcwa.solve(c, mask, 0., 0.)
        rows = _rcwa_orders(data, 0, lambda: False)
        actual = np.array([row[6:8] for row in rows]).reshape(5, 5, 2)
        np.testing.assert_allclose(actual, (abs(matrix)**2).sum(axis=-1)/2, atol=1e-14)


class InspectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = Q.QApplication.instance() or Q.QApplication([])

    def wait(self, ready):
        end = time.monotonic()+6
        while not ready():
            self.app.processEvents()
            time.sleep(.005)
            self.assertLess(time.monotonic(), end)

    def window(self, widget):
        self.addCleanup(C.QCoreApplication.sendPostedEvents, None, C.QEvent.DeferredDelete)
        self.addCleanup(widget.deleteLater)
        self.addCleanup(widget.close)
        widget.show()
        return widget

    def test_old_config_and_disabled_overrides(self):
        for c in (dict(n=32, size=48, source="point"),
                  dict(n=32, size=48, source="point", precision_mode="high", em_on=False)):
            w = self.window(orders_ui.OrdersDialog(None, c, np.eye(32)))
            self.assertEqual(w.reader.count(), 3)
            self.assertIsNone(w.data.rcwa_input)
            self.assertEqual(w.reader.currentWidget(), w.strict)
            self.assertIn("标量 FFT", w.reader_buttons[1].text())
            self.assertEqual(self.window(wave_ui.Editor(None, c)).tabs.count(), 3)

    def test_async_switch_discards_stale_result_and_exports_selected_source(self):
        c, mask = case()
        data = orders_ui.Spectrum(c, mask)
        started, cancelled = Event(), Event()
        original = em_response.solve_mask
        threads = []

        def solve(cfg, a, sx, sy, cancel):
            threads.append(get_ident())
            if not sy:
                started.set()
                end = time.monotonic()+3
                while not cancel() and time.monotonic() < end:
                    time.sleep(.005)
                if cancel():
                    cancelled.set()
                raise InterruptedError
            return original(cfg, a, sx, sy, cancel=cancel)

        with patch.object(em_response, "solve_mask", solve):
            w = self.window(orders_ui.OrdersDialog(None, c, None, data))
            self.assertFalse(threads)
            w.reader_buttons[3].click()
            panel = w.rcwa
            self.wait(started.is_set)
            panel.beam.setCurrentIndex(1)
            self.assertFalse(panel.export.isEnabled())
            self.wait(lambda: panel.result is not None)
            self.assertTrue(cancelled.is_set())
            self.assertNotIn(get_ident(), threads)
            self.assertEqual(panel.table.model().rowCount(), 25)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "orders.csv"
                with patch.object(Q.QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                    panel.export.click()
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    rows = list(csv.DictReader(stream))
            self.assertEqual({row["source"] for row in rows}, {"2"})
            self.assertEqual({row["weight"] for row in rows}, {"0.75"})
            self.assertEqual(len(rows), 25)
            self.assertAlmostEqual(float(rows[12]["exit"]), panel.result[12][-1])

    def test_large_hybrid_spectrum_table_and_export_follow_solver_info(self):
        c, mask = case(rcwa_method="hybrid", rcwa_tile_nm=24., rcwa_adaptive=True,
                       rcwa_order=20, tmm_on=False, apo_on=False)
        info = dict(method="hybrid", order=3, adaptive=True, converged=False, error=.012,
                    backend="cpu", strict_tiles=3, total_tiles=9)
        h = 64
        matrix = np.zeros((2*h+1, 2*h+1, 2, 2), complex)
        matrix[h, h+1, 0, 0] = .5
        with patch.object(em_response, "solve_mask", return_value=(matrix, info)):
            w = self.window(orders_ui.OrdersDialog(None, c, mask))
            w.set_reader(3)
            panel = w.rcwa
            self.wait(lambda: panel.result is not None)
            for phrase in ("混合", "局部求解 ±3", "严格块 3/9", "全域合成谱 ±64", "自适应",
                           "未收敛", "0.012", "cpu"):
                self.assertIn(phrase, panel.status.text())
            model = panel.table.model()
            self.assertIsInstance(model, C.QAbstractTableModel)
            self.assertEqual(model.rowCount(), (2*h+1)**2)
            center = model.rowCount()//2
            self.assertEqual(panel.table.currentIndex().row(), center)
            self.assertEqual(model.index(center+1, 0).data(), "+1")
            self.assertEqual(model.index(center+1, 8).data(), "25%")
            self.assertEqual(model.index(0, 0).data(), "-64")
            self.assertEqual(model.index(model.rowCount()-1, 1).data(), "+64")
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "hybrid.csv"
                with patch.object(Q.QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                    panel.export.click()
                self.assertIsNotNone(panel.saving)
                panel.beam.setCurrentIndex(1)
                self.assertEqual(model.rowCount(), 0)
                self.wait(lambda: panel.saving is None and panel.result is not None)
                self.assertTrue(panel.export.isEnabled())
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    for count, row in enumerate(csv.DictReader(stream), 1):
                        self.assertEqual(row["source"], "1")
                        if count == center+2:
                            self.assertEqual(float(row["exit"]), .25)
                            self.assertEqual(row["method"], "hybrid")
                            self.assertEqual(row["order"], "3")
                            self.assertEqual(row["spectrum_half_width"], "64")
                            self.assertEqual(row["converged"], "False")
                            self.assertEqual(row["strict_tiles"], "3")
                self.assertEqual(count, len(panel.result))

    def test_uniform_hybrid_has_no_strict_order(self):
        c, mask = case(size=160., rcwa_method="hybrid", rcwa_tile_nm=60.,
                       rcwa_adaptive=True, tmm_on=False)
        mask.fill(1.)
        w = self.window(orders_ui.OrdersDialog(None, c, mask))
        w.set_reader(3)
        panel = w.rcwa
        self.wait(lambda: panel.result is not None)
        self.assertIn("仅用解析解", panel.status.text())
        self.assertIn("严格块 0/", panel.status.text())
        self.assertNotIn("±0 阶", panel.status.text())
        self.assertNotIn("已收敛", panel.status.text())

    def test_adaptive_status_uses_current_beam_and_handles_missing_error(self):
        c, mask = case(rcwa_adaptive=True, rcwa_order=5)
        w = self.window(orders_ui.OrdersDialog(None, c, mask))
        panel = w.rcwa

        def solve(cfg, a, sx, sy, cancel):
            h = 5 if sy else 3
            return np.zeros((2*h+1, 2*h+1, 2, 2), complex), dict(
                method="full", order=h, adaptive=True, converged=None if sy else True,
                error=None if sy else 0., backend="cpu")

        with patch.object(em_response, "solve_mask", solve):
            w.set_reader(3)
            self.wait(lambda: panel.result is not None)
            for phrase in ("全域求解 ±3", "已收敛", "相对误差估计 0"):
                self.assertIn(phrase, panel.status.text())
            panel.beam.setCurrentIndex(1)
            self.wait(lambda: panel.result is not None)
            self.assertIn("未判定收敛", panel.status.text())
            self.assertNotIn("相对误差", panel.status.text())
            self.assertEqual(panel.table.model().rowCount(), 121)

    def test_close_does_not_wait_for_native_solver(self):
        started, release, stopped = Event(), Event(), Event()

        def slow(*args, cancel):
            started.set()
            release.wait(3)
            if cancel():
                stopped.set()
            raise InterruptedError

        with patch.object(em_response, "solve_mask", slow):
            w = self.window(orders_ui.OrdersDialog(None, *case()))
            w.set_reader(3)
            self.wait(started.is_set)
            try:
                w.close()
                self.assertFalse(stopped.is_set())
            finally:
                release.set()
            self.wait(stopped.is_set)

    def test_reference_wave_matches_field_and_is_never_written_back(self):
        rows = np.zeros((2, 64))
        rows[:, 3] = [.1, .3]
        c = dict(trace_on=True, mirror_pose=[0., 1., 1.]+[0.]*27, scan_count=2,
                 slit_map_on=True, slit_column=11, slit_map=np.ones((2, 13)).tolist(),
                 field_coeff=rows.tolist(), coeff=[.05]*64)
        before = deepcopy(c)
        w = self.window(wave_ui.Editor(None, c))
        w.tabs.setCurrentIndex(3)

        def check(h, base):
            delta = mirror_trace.wave_delta(c, x_mm=8., slit=h)
            values = [[float(w.trace_table.item(i, j).text()) for i in range(64)] for j in range(3)]
            np.testing.assert_allclose(values, [base, delta, base+delta], rtol=1e-6, atol=1e-13)

        check(.5, .05+rows[1])
        w.trace_pick.activated.emit(0)
        check(-.5, .05+rows[0])
        w.scan.setChecked(False)
        check(0., .05+rows.mean(axis=0))
        w.on.setChecked(False)
        check(0., np.zeros(64))
        with patch.object(mirror_trace, "wave_delta", side_effect=ValueError("无效射线")):
            w.preview()
            self.assertEqual(w.trace_table.rowCount(), 0)
            self.assertIn("无效射线", w.trace_stats.text())
        w.save()
        for key in ("field_coeff", "coeff", "trace_on", "mirror_pose"):
            self.assertEqual(w.result_config[key], before[key])
        self.assertEqual(c, before)


if __name__ == "__main__":
    unittest.main()
