"""实际 RCWA、扫描和 SMO 共用的有界逐源预取。"""
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from litho.imaging import compute_backend, em_response, optics, rcwa, source_pool


class SourcePoolTests(unittest.TestCase):
    def setUp(self):
        compute_backend.clear_response_cache()
        self.addCleanup(compute_backend.clear_response_cache)
        self.c = dict(n=48, size=48., em_on=True, rcwa_order=2, rcwa_adaptive=False, rcwa_workers=2,
                      rcwa_eig="cpu", compute_backend="cpu", ml_pairs=4,
                      scan_on=False, source="custom",
                      source_points=[[-.4, .1, 1], [.1, .2, 2], [.3, -.4, 1], [0, 0, 3]])
        self.mask = np.zeros((48, 48))
        self.mask[8:36, 18:30] = 1
        self.mask[24:36, 22:42] = 1

    def test_parallel_solve_and_ordered_callbacks(self):
        owner = threading.get_ident()
        reports = []
        second = threading.Event()
        solve = em_response._solve
        previous = rcwa._BLAS[0]() if rcwa._BLAS else None

        def check():
            self.assertEqual(threading.get_ident(), owner)
            return False

        def progress(i, count, info):
            check()
            self.assertEqual(count, 4)
            reports.append(i)

        def observed(c, mask, sx, sy, cancel):
            self.assertNotEqual(threading.get_ident(), owner)
            if rcwa._BLAS:
                self.assertEqual(rcwa._BLAS[0](), 1)
            if sx == -.4:
                self.assertTrue(second.wait(5), "第二个照明点未并行求解")
            result = solve(c, mask, sx, sy, cancel)
            if sx == .1:
                second.set()
            return result

        op = optics.Optics(self.c, self.mask, cancel=check)
        op.electromagnetic.on_source = progress
        with patch.object(em_response, "_solve", observed):
            images = op.images([0., -10., 10.])
        self.assertEqual(reports, list(range(4)))
        self.assertEqual(list(op.electromagnetic.reports), reports)
        if rcwa._BLAS:
            self.assertEqual(rcwa._BLAS[0](), previous)
        compute_backend.clear_response_cache()
        with patch.object(source_pool, "ThreadPoolExecutor", side_effect=AssertionError):
            serial = optics.Optics(dict(self.c, rcwa_workers=1), self.mask)
            np.testing.assert_array_equal(images, serial.images([0., -10., 10.]))
        self.assertEqual(op.electromagnetic.reports, serial.electromagnetic.reports)

    def test_components_tiles_and_cache_keys(self):
        for method in ("full", "tiles", "hybrid"):
            with self.subTest(method=method):
                c = dict(self.c, rcwa_method=method, rcwa_tile_nm=32., rcwa_adaptive=True,
                         source_jones=[[[1., 0.], [0., float(i)]] for i in range(4)])
                serial = optics.Optics(dict(c, rcwa_workers=1), self.mask)
                expected = serial.components(5.)
                compute_backend.clear_response_cache()
                op = optics.Optics(c, self.mask)
                np.testing.assert_array_equal(op.components(5.), expected)
                self.assertEqual(serial.electromagnetic.reports, op.electromagnetic.reports)
                with patch.object(em_response, "_solve", side_effect=AssertionError):
                    warm = optics.Optics(dict(c, rcwa_workers=3), self.mask)
                    np.testing.assert_array_equal(warm.components(5.), expected)
                    self.assertEqual(warm.electromagnetic.reports, op.electromagnetic.reports)
                with patch.object(em_response, "_solve", wraps=em_response._solve) as solve:
                    optics.Optics(dict(c, rcwa_eig="auto"), self.mask).image()
                    self.assertEqual(solve.call_count, 4)

    def test_direct_paths_and_missing_cache_entries(self):
        serial = optics.Optics(dict(self.c, rcwa_workers=1), self.mask)
        expected = serial.image(12.)
        for direct in ("_path", "_power"):
            compute_backend.clear_response_cache()
            op = optics.Optics(self.c, self.mask)
            with patch.object(em_response, "_solve", wraps=em_response._solve) as solve:
                if direct == "_path":
                    op._path(1)
                else:
                    op._power(1, 12.)
                self.assertEqual(list(op.electromagnetic.reports), [1, 2])
                self.assertEqual(solve.call_count, 2)
                np.testing.assert_array_equal(op.image(12.), expected)
                self.assertEqual(solve.call_count, 4)
        op = optics.Optics(self.c, self.mask)
        op._remaining = 0
        np.testing.assert_array_equal(op.image(12.), expected)
        self.assertFalse(op._cache)

    def test_scan_and_smo_paths(self):
        from litho.scanning.wafer_imaging import _corrected_engine
        from litho.optimization import optimize

        def simulate(workers):
            c = dict(self.c, rcwa_workers=workers, smo_mode="locked", mask_rule="free",
                     rounds=1, smo_on=True, opc_on=False, sraf_on=False, dose=60.)
            results = []
            for batch in (True, False):
                compute_backend.clear_response_cache()
                power, model = _corrected_engine(c, self.mask, None, batch=batch)
                results.append(power(np.zeros(63).tobytes(), .1, .3, -11.))
                self.assertEqual(list(model.electromagnetic.reports), list(range(4)))
            compute_backend.clear_response_cache()
            history = []
            result = optimize.run(c, self.mask, lambda f, msg: history.append(f), None)
            self.assertTrue(np.all(np.diff(history) >= 0))
            return [*results, result["source_points"], result["after"]["loss"]]

        for serial, parallel in zip(simulate(1), simulate(2)):
            np.testing.assert_array_equal(serial, parallel)

    def test_worker_and_memory_limits(self):
        beams = np.zeros((32, 3))

        def workers(**options):
            return source_pool.worker_count(dict(self.c, **options), self.mask, beams)

        self.assertEqual(workers(rcwa_workers=16), 16)
        with patch.object(source_pool, "_host_available", return_value=32 << 30), \
                patch.object(compute_backend, "free_device_bytes", return_value=16 << 30):
            self.assertEqual(workers(rcwa_workers=16, compute_backend="gpu"), 16)
            self.assertEqual(workers(rcwa_workers=20, compute_backend="gpu", rcwa_order=10), 20)
            self.assertEqual(workers(rcwa_workers=64, compute_backend="gpu", rcwa_order=10), 32)
        self.assertEqual(workers(rcwa_workers=1, compute_backend="gpu"), 1)
        with patch.object(source_pool, "_host_available", return_value=3 << 30):
            self.assertEqual(workers(rcwa_workers=16, rcwa_order=20), 1)
        self.assertEqual(workers(rcwa_workers=0, rcwa_order=2), 1)
        with patch.object(source_pool.os, "process_cpu_count", return_value=8, create=True):
            self.assertGreater(workers(rcwa_workers=0, rcwa_order=6), 1)
            c = dict(self.c, rcwa_workers=0, rcwa_order=6)
            stripes = np.tile(self.mask[12], (48, 1))
            for mask in (stripes, stripes.T):
                self.assertEqual(source_pool.worker_count(c, mask, beams), 1)
        with patch.object(source_pool, "_WORK_BYTES", 1):
            self.assertEqual(workers(rcwa_workers=4, rcwa_method="tiles"), 1)
        for value in (-1, 65, 1.5, True):
            with self.assertRaises(ValueError):
                optics.Optics(dict(self.c, rcwa_workers=value), self.mask)

    def test_default_manual_auto_and_resource_reports(self):
        from litho.core import precision
        cfg = precision.preset(precision.engineering_example(), "high")
        self.assertEqual(cfg["rcwa_workers"], 20)
        cfg["compute_backend"] = "gpu"
        beams = np.zeros((48, 3))
        mask = np.zeros((256, 256), np.uint8)
        mask[12:32, 40:80] = 1

        def planned(**opts):
            return source_pool.worker_plan(dict(cfg, **opts), mask, beams)

        with patch.object(source_pool, "_host_available", return_value=40 << 30), \
                patch.object(compute_backend, "free_device_bytes", return_value=20 << 30):
            self.assertEqual(planned()[0], 20)
            self.assertEqual(planned(rcwa_workers=48)[0], 48)
            self.assertEqual(planned(rcwa_workers=64)[0], 48)
            self.assertIn("有效光源限制", planned(rcwa_workers=64)[2])
            self.assertLess(planned(rcwa_order=20)[0], 20)
            with patch.object(source_pool.os, "process_cpu_count", return_value=32, create=True):
                self.assertEqual(planned(rcwa_workers=0)[0], 20)
            with patch.object(compute_backend, "free_device_bytes", return_value=512 << 20):
                workers, _, report = planned()
                self.assertLess(workers, 20)
                self.assertIn("显存预算限制", report)
            with patch.object(source_pool, "_host_available", return_value=512 << 20):
                self.assertEqual(planned()[0], 1)
                self.assertIn("内存预算限制", planned()[2])
            with patch.object(compute_backend, "free_device_bytes", side_effect=AssertionError):
                self.assertEqual(planned(compute_backend="cpu")[0], 20)

    def test_all_worker_slots_are_independent_and_return_in_source_order(self):
        workers = 64
        barrier = threading.Barrier(workers, timeout=15)
        def solve(index, cancel):
            barrier.wait()
            return index, source_pool.gpu_lane()
        with source_pool.prefetch(range(workers), workers, solve, None) as take:
            pairs = [take(k) for k in range(workers)]
        self.assertEqual([k for k, _ in pairs], list(range(workers)))
        self.assertEqual({v for _, v in pairs}, set(range(1, workers+1)))
        self.assertEqual(source_pool.gpu_lane(), 0)

    def test_scheduling_budget_released_on_failure_and_cancel(self):
        def nested():
            with source_pool.reserve_source(1, lambda: True):
                self.fail("cancelled")
        with self.assertRaises(InterruptedError):
            with source_pool.reserve_source(source_pool._WORK_BYTES, None):
                nested()
        self.assertEqual(source_pool._reserved, 0)
        with self.assertRaisesRegex(RuntimeError, "solver"):
            with source_pool.reserve_source(1, None):
                raise RuntimeError("solver")
        self.assertEqual(source_pool._reserved, 0)

    def test_cancel_during_wait_joins_workers(self):
        owner = threading.get_ident()
        barrier = threading.Barrier(2, timeout=5)
        started = threading.Event()
        exited = []

        def check():
            self.assertEqual(threading.get_ident(), owner)
            return started.is_set()

        def slow(c, mask, sx, sy, cancel):
            barrier.wait()
            started.set()
            try:
                deadline = time.monotonic()+5
                while not cancel():
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.005)
                raise InterruptedError()
            finally:
                exited.append(sx)

        op = optics.Optics(self.c, self.mask, cancel=check)
        with patch.object(em_response, "_solve", slow), self.assertRaises(InterruptedError):
            op.image()
        self.assertCountEqual(exited, [-.4, .1])
        self.assertFalse(op.electromagnetic.reports)
        started.clear()
        self.assertTrue(np.isfinite(op.image()).all())

    def test_error_order_window_and_callback_failure(self):
        started = []

        def solve(index, stop):
            started.append(index)
            if index == 1:
                raise TimeoutError("源 1")
            if index > 1:
                raise ValueError("后续源")
            return index

        with self.assertRaisesRegex(TimeoutError, "源 1"):
            with source_pool.prefetch(range(100), 2, solve, lambda: False) as take:
                self.assertEqual(take(0), 0)
                take(1)
        self.assertTrue(set(started) <= {0, 1, 2})

        op = optics.Optics(self.c, self.mask)

        def fail(*args):
            raise RuntimeError("进度回调")

        op.electromagnetic.on_source = fail
        with self.assertRaisesRegex(RuntimeError, "进度回调"):
            op.image()
        self.assertEqual(list(op.electromagnetic.reports), [0])
        op.electromagnetic.on_source = None
        self.assertTrue(np.isfinite(op.image()).all())
