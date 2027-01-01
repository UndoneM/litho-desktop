"""python -m unittest -v tests.imaging.test_compute_backend"""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
import unittest
from unittest.mock import Mock, patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from litho.imaging import compute_backend as backend


CPU = {"compute_backend": "cpu"}
GPU = {"compute_backend": "gpu"}


class BackendTests(unittest.TestCase):
    def test_cpu_independent_of_cuda(self):
        with patch.object(backend, "_get_gpu", side_effect=AssertionError):
            status = backend.backend_status(CPU)
            self.assertEqual(status["active"], "cpu")
            self.assertTrue(status["available"])
            x = np.arange(120).reshape(3, 8, 5)[:, ::-1]
            assert_allclose(backend.fft2(x, CPU), np.fft.fft2(x), atol=1e-12)
            assert_allclose(backend.fft2(x, CPU, True), np.fft.ifft2(x), atol=1e-14)

    def test_invalid_config_and_input(self):
        bad = {"compute_backend": "cuda"}
        with self.assertRaises(ValueError):
            backend.backend_status(bad)
        with self.assertRaises(ValueError):
            backend.fft2([[0]], bad)
        for x in (np.ones(8), np.ones((2, 0, 3))):
            with self.assertRaises(ValueError):
                backend.fft2(x, GPU)
        with self.assertRaises(TypeError):
            backend.fft2([["abc"]], CPU)

    def test_no_cuda(self):
        with patch.multiple(backend, _gpu=None, _gpu_error=""), \
                patch.object(backend, "_cuda_bins", return_value=()):
            status = backend.backend_status(GPU)
            self.assertFalse(status["available"])
            self.assertFalse(status["gpu_available"])
            self.assertTrue(status["reason"])
            self.assertEqual(status["active"], "unavailable")
            with self.assertRaisesRegex(RuntimeError, "GPU"):
                backend.fft2([[1]], GPU)
            self.assertEqual(backend.backend_status({})["active"], "cpu")
            assert_array_equal(backend.fft2([[1]], {}), [[1]])

    def test_failure_during_execution(self):
        for mode in ("auto", "gpu"):
            gpu = Mock(device="test")
            gpu.transform.side_effect = RuntimeError("cudaMemcpy")
            with patch.multiple(backend, _gpu=gpu, _gpu_error=""):
                c = dict(compute_backend=mode)
                self.assertEqual(backend.backend_status(c)["active"], "gpu")
                if mode == "auto":
                    assert_array_equal(backend.fft2([[1, 2]], c), [[3, -1]])
                else:
                    with self.assertRaisesRegex(RuntimeError, "cudaMemcpy"):
                        backend.fft2([[1]], c)
                gpu.close.assert_called_once()
                self.assertIn("cudaMemcpy", backend.backend_status(c)["reason"])
                self.assertFalse(backend.backend_status(GPU)["available"])

    def test_auto_dispatch(self):
        gpu = Mock(device="test")
        with patch.multiple(backend, _gpu=gpu, _gpu_error=""):
            self.assertEqual(backend.backend_status({})["active"], "gpu")
            self.assertIs(backend.fft2([[1]], {}), gpu.transform.return_value)
            gpu.transform.assert_called_once()


class CuFFTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        status = backend.backend_status(GPU)
        if not status["available"]:
            raise unittest.SkipTest(status["reason"])

    def test_real_device(self):
        self.assertTrue(backend.backend_status(GPU)["device"])
        self.assertEqual(backend.backend_status({})["active"], "gpu")
        rng = np.random.default_rng(4090)
        for dtype in (np.complex128, np.complex64, np.float32, np.float64, np.int16):
            with self.subTest(dtype=dtype):
                x = rng.normal(size=(2, 3, 13, 34))
                if np.issubdtype(dtype, np.complexfloating):
                    x = x + 1j*rng.normal(size=x.shape)
                x = x.astype(dtype).swapaxes(-1, -2)[:, :, ::-2]
                x.setflags(write=False)
                saved = x.copy()
                atol = 3e-5 if dtype in (np.float32, np.complex64) else 1e-12
                for inv in (False, True):
                    y = backend.fft2(x, GPU, inv)
                    expected = backend.fft2(x, CPU, inv)
                    self.assertIsInstance(y, np.ndarray)
                    self.assertEqual(y.dtype, expected.dtype)
                    assert_allclose(y, expected, atol=atol, rtol=atol)
                    assert_allclose(backend.fft2(y, GPU, not inv), saved, atol=atol, rtol=atol)
                assert_array_equal(x, saved)
        self.assertEqual(backend.fft2(np.empty((0, 4, 5)), GPU).shape, (0, 4, 5))

    def test_shared_workspace_and_plan_eviction(self):
        def run(n):
            x = np.random.default_rng(n).normal(size=(2, n, n+1))
            y = backend.fft2(x, GPU)
            assert_allclose(y, np.fft.fft2(x), atol=1e-10)
            assert_allclose(backend.fft2(y, GPU, True), x, atol=1e-12)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(run, [16, 31, 64, 97, 256, 48, 64, 13, 47, 128, 31, 512, 16]*2))
        self.assertLessEqual(len(backend._gpu.plans), 8)


class ResponseTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(backend, "_responses", backend._ResponseCache(1 << 20))
        self.addCleanup(patcher.stop)
        patcher.start()

    def test_sources_and_immutable_snapshot(self):
        raw = np.arange(1000, dtype=complex).reshape(10, 10, 2, 5)
        sliced = raw[::2, ::-2, :, :2]
        expected = sliced.copy()
        factory = Mock(return_value=(sliced, raw[0, 0, :, :2]))
        key = ("mask", .2, .3, 13.5, 2)
        a, clear = backend.cached_response(key, factory)
        raw[:] = 0
        self.assertFalse(clear.flags.writeable)
        with self.assertRaises(ValueError):
            a.setflags(write=True)
        with self.assertRaises(ValueError):
            clear[:] = 0
        a.shape = (-1,)
        assert_array_equal(backend.cached_response(key, factory)[0], expected)
        factory.assert_called_once()
        b, _ = backend.cached_response(("mask", -.2, .3, 13.5, 2), factory)
        assert_array_equal(b, 0)
        info = backend.response_cache_info()
        self.assertEqual((info["hits"], info["misses"], info["entries"]), (1, 2, 2))
        backend.clear_response_cache()
        self.assertEqual(backend.response_cache_info()["bytes"], 0)

    def test_lru_byte_limit_and_oversize(self):
        cache = backend._ResponseCache(4096)
        build = Mock(side_effect=lambda: np.zeros(64, complex))
        for k in "abaca":
            cache.get(k, build)
        self.assertEqual(build.call_count, 3)
        cache.get("b", build)
        self.assertEqual(build.call_count, 4)
        before = cache.info()
        self.assertEqual(before["entries"], 2)
        self.assertLessEqual(before["bytes"], before["max_bytes"])
        for k in ("big", "k"*8192):
            data = np.ones(8192 if k == "big" else 2, np.uint8)
            assert_array_equal(cache.get(k, lambda: data), data)
            self.assertEqual(cache.info()["bytes"], before["bytes"])

    def test_distinct_keys_run_concurrently(self):
        ready = Barrier(2, timeout=5)

        def run(key):
            def solve():
                ready.wait()
                return np.array([key])
            return backend.cached_response(key, solve)

        with ThreadPoolExecutor(2) as pool:
            assert_array_equal(list(pool.map(run, [1, 2])), [[1], [2]])

    def test_same_key_runs_once(self):
        ready = Barrier(8, timeout=5)
        build = Mock(return_value=np.ones((5, 5, 2, 2), complex))

        def run(_):
            ready.wait()
            return backend.cached_response("shared", build)

        with ThreadPoolExecutor(8) as pool:
            values = list(pool.map(run, range(8)))
        build.assert_called_once()
        self.assertTrue(all(np.shares_memory(values[0], v) for v in values))

    def test_waiter_cancels_while_owner_is_running(self):
        started, finish, polling, stop = Event(), Event(), Event(), Event()

        def solve():
            started.set()
            self.assertTrue(finish.wait(5))
            return np.array([7])

        def cancel():
            # 回调可重入查询缓存，且只有加入等待后才通知主线程。
            if backend.response_cache_info()["hits"]:
                polling.set()
            return stop.is_set()

        with ThreadPoolExecutor(3) as pool:
            owner = pool.submit(backend.cached_response, 1, solve)
            try:
                self.assertTrue(started.wait(5))
                waiter = pool.submit(backend.cached_response, 1, self.fail, cancel=cancel)
                self.assertTrue(polling.wait(2))
                other = pool.submit(backend.cached_response, 1, self.fail)
                stop.set()
                with self.assertRaises(InterruptedError):
                    waiter.result(timeout=2)
                self.assertFalse(owner.done())
            finally:
                finish.set()
            value = owner.result(timeout=5)
            self.assertTrue(np.shares_memory(value, other.result(timeout=5)))
        assert_array_equal(backend.cached_response(1, self.fail), [7])

    def test_waiters_share_retry_after_owner_cancel(self):
        started, stop = Event(), Event()
        joined = Barrier(4, timeout=5)
        retry = Mock(return_value=np.array([2]))
        wait_response = backend._wait_response

        def wait(future, cancel):
            if not stop.is_set():
                joined.wait()
            return wait_response(future, cancel)

        def solve():
            started.set()
            self.assertTrue(stop.wait(5))
            raise InterruptedError("owner cancelled")

        with patch.object(backend, "_wait_response", wait), ThreadPoolExecutor(4) as pool:
            owner = pool.submit(backend.cached_response, 1, solve)
            self.assertTrue(started.wait(5))
            first = pool.submit(backend.cached_response, 1, retry)
            second = pool.submit(backend.cached_response, 1, retry, lambda: False)
            cancelled = pool.submit(backend.cached_response, 1, self.fail, stop.is_set)
            joined.wait()
            stop.set()
            with self.assertRaisesRegex(InterruptedError, "owner cancelled"):
                owner.result(timeout=5)
            with self.assertRaisesRegex(InterruptedError, "电磁响应"):
                cancelled.result(timeout=5)
            a, b = first.result(timeout=5), second.result(timeout=5)
        retry.assert_called_once()
        self.assertTrue(np.shares_memory(a, b))
        self.assertFalse(a.flags.writeable)
        assert_array_equal(backend.cached_response(1, self.fail), [2])

    def test_waiter_receives_factory_timeout(self):
        started, waiter = Event(), Event()

        def solve():
            started.set()
            self.assertTrue(waiter.wait(5))
            raise TimeoutError("factory timeout")

        class WaitingFuture(backend.Future):
            def exception(self, timeout=None):
                waiter.set()
                return super().exception(timeout=timeout)

        with patch.object(backend, "Future", WaitingFuture), ThreadPoolExecutor(2) as pool:
            first = pool.submit(backend.cached_response, 1, solve)
            self.assertTrue(started.wait(5))
            second = pool.submit(backend.cached_response, 1, self.fail, lambda: False)
            for job in (first, second):
                with self.assertRaisesRegex(TimeoutError, "factory timeout"):
                    job.result(timeout=5)
        assert_array_equal(backend.cached_response(1, lambda: np.eye(2)), np.eye(2))

    def test_cancel_before_hit_and_during_factory(self):
        stop = Event()

        def solve():
            stop.set()
            return np.array([1])

        with self.assertRaises(InterruptedError):
            backend.cached_response(1, solve, stop.is_set)
        self.assertEqual(backend.response_cache_info()["entries"], 0)
        backend.cached_response(1, lambda: np.array([2]))
        with self.assertRaises(InterruptedError):
            backend.cached_response(1, self.fail, cancel=stop.is_set)
        assert_array_equal(backend.cached_response(1, self.fail), [2])

    def test_clear_during_solve(self):
        started, finish = Event(), Event()

        def solve():
            started.set()
            self.assertTrue(finish.wait(5))
            return np.array([1])

        with ThreadPoolExecutor(1) as pool:
            old = pool.submit(backend.cached_response, "key", solve)
            self.assertTrue(started.wait(5))
            backend.clear_response_cache()
            backend.cached_response("key", lambda: np.array([2]))
            finish.set()
            assert_array_equal(old.result(timeout=5), [1])
        assert_array_equal(backend.cached_response("key", self.fail), [2])

    def test_failed_or_recursive_factory_can_retry(self):
        with self.assertRaises(InterruptedError):
            backend.cached_response(0, Mock(side_effect=InterruptedError))
        with self.assertRaises(RuntimeError):
            backend.cached_response(0, lambda: backend.cached_response(0, self.fail))
        with self.assertRaises(TypeError):
            backend.cached_response(0, lambda: np.array([None]))
        self.assertEqual(backend.response_cache_info()["entries"], 0)
        assert_array_equal(backend.cached_response(0, lambda: np.eye(2)), np.eye(2))


if __name__ == "__main__":
    unittest.main()
