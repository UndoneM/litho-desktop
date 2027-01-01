"""CPU 调度和 RCWA 界面让行回归，不初始化 CUDA。"""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import os
import sys
from time import monotonic
from threading import Barrier, BoundedSemaphore, Event
import unittest
from unittest.mock import patch

import numpy as np
from scipy import linalg

from litho.core.compute_priority import compute_priority, cpu_budget
from litho.imaging import compute_backend, em_response, rcwa, rcwa_cpu, rcwa_cuda
from litho.imaging import rcwa_eig, rcwa_linalg, source_pool


class PoolResponsiveTests(unittest.TestCase):
    def test_budget_scales_without_truncating_prefetch(self):
        mask = np.eye(16)
        beams = np.zeros((64, 3))
        for cpus, budget in ((None, 1), (1, 1), (4, 3), (8, 6), (32, 24), (96, 72)):
            with patch.object(os, "process_cpu_count", return_value=cpus, create=True):
                self.assertEqual(cpu_budget(), budget)
                with patch.object(source_pool, "_host_available", return_value=32 << 30):
                    self.assertEqual(source_pool.worker_count({}, mask, beams), 20)
                    workers, _, log = source_pool.worker_plan(dict(rcwa_workers=64), mask, beams)
                    self.assertEqual(workers, 64)
                    self.assertEqual("CPU 预算" in log, budget < workers)
                    auto = source_pool.worker_count(dict(rcwa_workers=0, rcwa_order=6), mask, beams)
                    self.assertLessEqual(auto, budget)

    def test_48_gpu_sources_can_reach_solver_while_cpu_budget_is_full(self):
        count = 48
        beams = np.ones((count, 3))
        beams[:, 0], beams[:, 1] = np.linspace(-.5, .5, count), 0
        cfg = dict(em_on=True, compute_backend="gpu", rcwa_workers=64, rcwa_order=10,
                   size=48., rcwa_eig="gpu")
        rendezvous = Barrier(count, timeout=5)

        class FakeGPU:
            @staticmethod
            def eig(a):
                rendezvous.wait()
                return source_pool.gpu_lane()

        def solve(c, mask, sx, sy, cancel):
            def operation(alg):
                lane = alg.eig(np.eye(2))
                return np.array([lane]), {"backend": alg.name}
            return rcwa_linalg.run_backend(c, 2, operation)

        with (patch.object(source_pool, "_host_available", return_value=48 << 30),
              patch.object(compute_backend, "free_device_bytes", return_value=32 << 30),
              patch.object(rcwa_cuda, "get_backend", return_value=rcwa_linalg._CPU),
              patch.object(source_pool, "cpu_budget", return_value=1),
              patch.object(rcwa_linalg, "_blas_slots", BoundedSemaphore(1)),
              patch.object(rcwa_eig, "get_backend", return_value=FakeGPU),
              patch.object(em_response, "_solve", solve),
              patch.object(em_response, "cached_response", lambda key, compute, cancel: compute())):
            em = em_response.Electromagnetic(cfg, np.eye(48), beams, None)
            self.assertEqual(em.workers, count)
            self.assertNotIn("CPU 预算", em.schedule)
            with source_pool.reserve_source(1, None):
                deadline = monotonic() + 8
                with source_pool.prefetch(range(count), em.workers, em.response,
                                          lambda: monotonic() > deadline) as take:
                    lanes = [take(i)[0].item() for i in range(count)]
                self.assertEqual(set(lanes), set(range(1, count+1)))
                self.assertEqual((source_pool._cpu_solving, source_pool._reserved), (1, 1))
        self.assertEqual((source_pool._cpu_solving, source_pool._reserved), (0, 0))

    def test_auto_backend_uses_the_same_cutoff_for_scheduling_and_dispatch(self):
        for order, eig, cpu in ((7, "auto", 1), (8, "auto", 0), (3, "gpu", 0)):
            c = dict(compute_backend="auto", rcwa_order=order, rcwa_eig=eig)
            with source_pool.reserve_source(1, None, c):
                self.assertEqual(source_pool._cpu_solving, cpu)
        self.assertEqual(source_pool._cpu_solving, 0)

    def test_cpu_and_memory_reservations_are_shared_and_cancellable(self):
        waiting, stop = Event(), Event()
        wait = source_pool._condition.wait

        def observed_wait(timeout):
            waiting.set()
            return wait(timeout)

        def another_job():
            with source_pool.reserve_source(1, stop.is_set):
                self.fail("超过进程 CPU 预算")

        with (patch.object(source_pool, "cpu_budget", return_value=1),
              patch.object(source_pool._condition, "wait", observed_wait),
              ThreadPoolExecutor(1) as pool):
            with source_pool.reserve_source(1, None):
                future = pool.submit(another_job)
                self.assertTrue(waiting.wait(3))
                stop.set()
                with self.assertRaises(InterruptedError):
                    future.result(timeout=3)
            with source_pool.reserve_source(1, None):
                self.assertEqual((source_pool._cpu_solving, source_pool._reserved), (1, 1))
        self.assertEqual((source_pool._cpu_solving, source_pool._reserved), (0, 0))

    def test_cancel_while_waiting_for_blas(self):
        slots = BoundedSemaphore(1)
        stop = Event()
        ready = Event()

        def job():
            with source_pool.reserve_source(1, stop.is_set):
                ready.set()
                rcwa_linalg._CPU.eig(np.eye(2, dtype=complex))

        with (patch.object(rcwa_linalg, "_blas_slots", slots),
              patch.object(rcwa_cpu, "eig", side_effect=AssertionError),
              ThreadPoolExecutor(1) as pool, slots):
            future = pool.submit(job)
            self.assertTrue(ready.wait(3))
            stop.set()
            with self.assertRaises(InterruptedError):
                future.result(timeout=3)
        self.assertTrue(slots.acquire(blocking=False))
        slots.release()

    def test_overlapping_pools_restore_process_settings_after_error(self):
        def settings():
            return (sys.getswitchinterval(), rcwa._BLAS[0]() if rcwa._BLAS else 1,
                    rcwa_cpu._NUMPY_BLAS[0]() if rcwa_cpu._NUMPY_BLAS else 1)

        before = settings()
        expected = (min(before[0], .001), 1, 1)
        ready, finish = Event(), Event()

        def solve(index, cancel):
            return settings()

        def overlapping():
            with source_pool.prefetch(range(2), 2, solve, None) as take:
                ready.set()
                self.assertTrue(finish.wait(5))
                self.assertEqual(settings(), expected)
                self.assertEqual(take(0), expected)
                raise RuntimeError("test failure")

        with ThreadPoolExecutor(1) as pool:
            try:
                with source_pool.prefetch(range(2), 2, solve, None) as take:
                    self.assertEqual(take(0), expected)
                    future = pool.submit(overlapping)
                    self.assertTrue(ready.wait(3))
                self.assertEqual(settings(), expected)
            finally:
                finish.set()
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                future.result(timeout=3)
        self.assertEqual(settings(), before)

    def test_pool_respects_shorter_or_externally_changed_interval(self):
        self.addCleanup(sys.setswitchinterval, sys.getswitchinterval())
        sys.setswitchinterval(.0005)
        with source_pool._pool_settings():
            self.assertEqual(sys.getswitchinterval(), .0005)
        sys.setswitchinterval(.005)
        with source_pool._pool_settings():
            sys.setswitchinterval(.002)
        self.assertEqual(sys.getswitchinterval(), .002)

    @unittest.skipUnless(os.name == "nt", "Windows 线程优先级")
    def test_background_priority_is_scoped(self):
        def priority():
            return ct.windll.kernel32.GetThreadPriority(ct.c_void_p(-2))

        before = priority()
        with compute_priority():
            self.assertEqual(priority(), before)
        with source_pool.prefetch(range(2), 2, lambda i, stop: priority(), None) as take:
            self.assertLess(take(0), 0)
            self.assertEqual(priority(), before)

        def background():
            original = priority()
            with self.assertRaises(RuntimeError), compute_priority(), compute_priority():
                self.assertEqual(priority(), min(-1, original))
                raise RuntimeError()
            self.assertEqual(priority(), original)

        with ThreadPoolExecutor(1) as pool:
            pool.submit(background).result(timeout=3)

    def test_dense_kernels_preserve_inputs_and_do_not_use_gil_holding_wrappers(self):
        rng = np.random.default_rng(224)
        a = rng.normal(size=(36, 36)) + 1j*np.eye(36)
        b = (a + 2j)[::-1, ::3]
        a.setflags(write=False)
        b.setflags(write=False)
        original = a.copy(), b.copy()
        with rcwa._single_thread(), rcwa_cpu.numpy_single_thread():
            expected = linalg.solve(a, b, assume_a="gen")
            product = linalg.blas.zgemm(1., a, b)
            with patch.object(linalg, "solve", side_effect=AssertionError):
                result = rcwa_linalg._CPU.solve(a, b)
            np.testing.assert_array_equal(result, expected)
            if rcwa_cpu._NUMPY_BLAS is not None:
                with patch.object(linalg.blas, "zgemm", side_effect=AssertionError):
                    actual = rcwa_linalg._CPU.gemm(a, b)
                np.testing.assert_allclose(actual, product, atol=1e-13, rtol=1e-13)
        np.testing.assert_array_equal(a, original[0])
        np.testing.assert_array_equal(b, original[1])

    def test_solver_diagnostics_and_fallback(self):
        solve = rcwa_linalg._CPU.solve
        b = np.eye(2, dtype=complex)
        with self.assertRaises(np.linalg.LinAlgError):
            solve(b*0, b)
        with self.assertRaises(ValueError):
            solve(b, b*np.nan)
        with self.assertWarns(linalg.LinAlgWarning):
            solve(np.diag([1., 1e-25]).astype(complex), b)
        np.testing.assert_array_equal(solve(b.real, b[:, 0]), b[:, 0])
        with (patch.object(rcwa_cpu, "_NUMPY_BLAS", None),
              patch.object(np, "matmul", side_effect=AssertionError)):
            np.testing.assert_array_equal(rcwa_cpu.gemm(b, b), b)

    def test_serial_hybrid_eig_guards_numpy_without_gpu(self):
        threads = [12]

        def eig(a):
            self.assertEqual(threads, [1])
            raise RuntimeError("simulated GPU failure")

        control = (lambda: threads[0], lambda value: threads.__setitem__(0, value))
        with (patch.object(rcwa_cpu, "_NUMPY_BLAS", control),
              patch.object(rcwa_eig, "get_backend") as get):
            get.return_value.eig.side_effect = eig
            with self.assertRaisesRegex(RuntimeError, "simulated GPU failure"):
                rcwa_linalg._Accelerated(rcwa_linalg._CPU, "gpu").eig(np.eye(2))
        self.assertEqual(threads, [12])
