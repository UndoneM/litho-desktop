"""python -B -m unittest -v tests.imaging.test_rcwa_cuda"""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import sys
from threading import Barrier, RLock
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from litho.imaging import compute_backend, optics, rcwa_cuda, source_pool


class CudaFailureTests(unittest.TestCase):
    def test_stale_reference_and_failed_stream_never_resubmit(self):
        gpu = object.__new__(rcwa_cuda._StreamCuda)
        gpu._guard, gpu._select = RLock(), Mock()
        gpu._closed, gpu._fault = False, ""
        gpu._pending, gpu._stream = False, ct.c_void_p(1)
        gpu._sync = Mock(side_effect=RuntimeError("cudaStreamSynchronize 700"))
        gpu._resources = Mock()
        free = Mock()
        with self.assertRaisesRegex(RuntimeError, "700"):
            with gpu._operation() as stack:
                stack.callback(free)
                gpu._pending = True
        self.assertIsNone(gpu._stack)
        with self.assertRaisesRegex(RuntimeError, "停用.*700"):
            gpu.gemm([[1]], [[1]])
        gpu._sync.assert_called_once()
        gpu._select.assert_called_once()
        gpu._release()
        free.assert_not_called()
        gpu._buffers = {}
        gpu._sync.side_effect = None
        gpu._release()
        free.assert_called_once()
        gpu.close()
        gpu.close()
        gpu._resources.close.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "已关闭"):
            gpu.solve([[1]], [2])

    def test_no_toolkit(self):
        with patch.object(rcwa_cuda, "_backend", None), \
                patch.object(compute_backend, "_cuda_bins", return_value=()):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                rcwa_cuda.get_backend()

    def test_failed_probe_releases_resources(self):
        released = Mock()

        def create(folder, stack):
            stack.callback(released)
            gpu = Mock()
            gpu._probe.side_effect = RuntimeError("probe failed")
            return gpu

        with patch.object(rcwa_cuda, "_backend", None), \
                patch.object(sys, "platform", "win32"), \
                patch.object(compute_backend, "_cuda_bins", return_value=[MagicMock()]), \
                patch.object(rcwa_cuda, "_Cuda", side_effect=create):
            with self.assertRaisesRegex(RuntimeError, "probe failed"):
                rcwa_cuda.get_backend()
            released.assert_called_once()
            self.assertIsNone(rcwa_cuda._backend)

    def test_oversized_output(self):
        gpu = object.__new__(rcwa_cuda._Cuda)
        # 两个输入均不占数据空间，但输出共有 2**64 字节。
        a = np.empty((2**30, 0), complex)
        with self.assertRaisesRegex(RuntimeError, "输出矩阵"):
            gpu.gemm(a, a.T)

    def test_invalid_inputs(self):
        gpu = object.__new__(rcwa_cuda._Cuda)
        for method, a, b in [
            (gpu.gemm, [1], [[1]]),
            (gpu.gemm, [[1, 2]], [[1]]),
            (gpu.gemm, [["x"]], [[1]]),
            (gpu.solve, [[1, 2]], [1]),
            (gpu.solve, [[1]], [1, 2]),
            (gpu.solve, [[np.inf]], [1]),
            (gpu.solve, [[1]], [[[1]]]),
        ]:
            with self.subTest(method=method.__name__, a=a, b=b), self.assertRaises(RuntimeError):
                method(a, b)


def _complex(rng, *shape):
    return rng.normal(size=shape) + 1j*rng.normal(size=shape)


class RealCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 只跳过缺少运行环境的机器。有设备时让绑定或运算自检失败直接报错。
        if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
            raise unittest.SkipTest("需要 64 位 Windows")
        for folder in compute_backend._cuda_bins():
            if all((folder / name).is_file() for name in rcwa_cuda._DLLS):
                rt = ct.WinDLL(str(folder / "cudart64_12.dll"))
                count = ct.c_int()
                if rt.cudaGetDeviceCount(ct.byref(count)) == 0 and count.value:
                    break
        else:
            raise unittest.SkipTest("需要 CUDA 12 和可用的 GPU")
        cls.gpu = rcwa_cuda.get_backend()

    def test_per_source_handles_and_recovery(self):
        barrier = Barrier(4, timeout=20)

        def solve(index, cancel):
            backend = rcwa_cuda.get_backend()
            rt, blas, solver = backend._libs
            p = ct.c_void_p
            flags = ct.c_uint()
            rcwa_cuda._bind(rt, "cudaStreamGetFlags", p, ct.POINTER(ct.c_uint))(
                backend._stream, ct.byref(flags))
            self.assertEqual(flags.value, 1)
            for lib, fn, handle in ((blas, "cublasGetStream_v2", backend._blas),
                                    (solver, "cusolverDnGetStream", backend._solver)):
                actual = p()
                rcwa_cuda._bind(lib, fn, p, ct.POINTER(p))(handle, ct.byref(actual))
                self.assertEqual(actual.value, backend._stream.value)
            barrier.wait()
            rng = np.random.default_rng(index)
            for n in (12, 64, 48, 24):
                a = _complex(rng, n, n) + n*np.eye(n)
                x = _complex(rng, n, 5)[:, ::-1]
                y = backend.gemm(a, x)
                assert_allclose(y, a @ x, rtol=1e-12, atol=1e-12)
                assert_allclose(backend.solve(a, y), x, rtol=1e-12, atol=1e-12)
            if not index:
                with self.assertRaisesRegex(RuntimeError, "奇异"):
                    backend.solve([[0., 0.], [1., 1.]], [2., 3.])
                with patch.object(backend, "_zgemm", side_effect=RuntimeError("injected")):
                    with self.assertRaisesRegex(RuntimeError, "injected"):
                        backend.gemm(a, x)
                assert_allclose(backend.gemm(a, x), y, atol=1e-12)
            return (source_pool.gpu_lane(), backend._stream.value,
                    backend._blas.value, backend._solver.value)

        with source_pool.prefetch(range(4), 4, solve, None) as take:
            rows = [take(k) for k in range(4)]
        self.assertEqual(set(r[0] for r in rows), {1, 2, 3, 4})
        for column in zip(*rows):
            self.assertEqual(len(set(column)), 4)
        self.assertIs(rcwa_cuda.get_backend(), self.gpu)
        self.assertEqual(source_pool.gpu_lane(), 0)

    def test_parallel_rcwa_order_image_and_cache_diagnostics(self):
        c = dict(n=48, size=48., em_on=True, rcwa_order=4, rcwa_adaptive=True,
                 rcwa_eig="cpu", compute_backend="gpu", ml_pairs=4,
                 scan_on=False, source="custom",
                 source_points=[[-.4,.1,1], [.1,.2,2], [.3,-.4,1], [0,0,3]])
        mask = np.zeros((48, 48))
        mask[8:36, 18:30] = mask[24:36, 22:42] = 1
        self.addCleanup(compute_backend.clear_response_cache)
        for workers in (1, 4):
            compute_backend.clear_response_cache()
            op = optics.Optics(dict(c, rcwa_workers=workers), mask)
            actual = op.images([-10., 0., 10.])
            report = op.electromagnetic.execution_summary()
            if workers == 1:
                self.assertIn("CUDA 串行", report)
                reference = actual
                reports = op.electromagnetic.reports
            else:
                self.assertIn("4 条独立 CUDA 流", report)
                assert_allclose(actual, reference, rtol=1e-11, atol=1e-12)
                self.assertEqual(list(op.electromagnetic.reports), list(reports))
                self.assertEqual([r["order"] for r in op.electromagnetic.reports.values()],
                                 [r["order"] for r in reports.values()])
        warm = optics.Optics(dict(c, rcwa_workers=2), mask)
        assert_allclose(warm.image(), reference[1], atol=1e-12)
        report = warm.electromagnetic.execution_summary()
        self.assertIn("复用响应 4 个源", report)
        self.assertNotIn("独立 CUDA 流", report)

    def test_rectangular_gemm(self):
        self.assertIn("CUDA", self.gpu.name)
        rng = np.random.default_rng(4090)
        a = _complex(rng, 37, 54)[::-1, ::2]
        b = _complex(rng, 27, 11)
        for left in (a, a.copy(), a.copy(order="F")):
            for right in (b, b.copy(order="F"), b.astype(np.complex64)):
                left.setflags(write=False)
                right.setflags(write=False)
                product = self.gpu.gemm(left, right)
                self.assertEqual(product.dtype, np.complex128)
                ref = a @ right.astype(complex)
                assert_allclose(product, ref, rtol=2e-13, atol=2e-13)
        assert_array_equal(self.gpu.gemm(np.empty((3, 0)), np.empty((0, 2))), np.zeros((3, 2)))

    def test_pivoted_solve(self):
        rng = np.random.default_rng(12)
        n = 98
        a = _complex(rng, n, n) + n*np.eye(n)
        a[[0, 1]] = a[[1, 0]]
        a[0, 0] = 0
        a = np.asfortranarray(a)
        a.setflags(write=False)
        original = a.copy()
        rhs = _complex(rng, n, 4)
        for b in (rhs[:, 0], rhs[:, ::-2], rhs[:, :1], np.eye(n), np.empty((n, 0))):
            saved = b.copy()
            b.setflags(write=False)
            x = self.gpu.solve(a, b)
            self.assertEqual(x.shape, b.shape)
            self.assertEqual(x.dtype, np.complex128)
            assert_allclose(x, np.linalg.solve(original, saved), rtol=2e-13, atol=2e-14)
            assert_allclose(original @ x, saved, rtol=2e-13, atol=2e-13)
            assert_array_equal(a, original)
            assert_array_equal(b, saved)

    def test_singular_and_recovery(self):
        with patch.object(self.gpu, "_getrs", side_effect=AssertionError), \
                patch.object(self.gpu, "_free", wraps=self.gpu._free) as free:
            with self.assertRaisesRegex(RuntimeError, "Zgetrf.*奇异"):
                self.gpu.solve([[1, 2], [0, 0]], [3, 4])
            self.assertEqual(len({call.args[0].value for call in free.call_args_list}), 4)
        assert_array_equal(self.gpu.solve([[1j]], [1]), [-1j])

    def test_release_after_error(self):
        with patch.object(self.gpu, "_free", wraps=self.gpu._free) as free, \
                patch.object(self.gpu, "_zgemm", side_effect=RuntimeError("Zgemm")):
            with self.assertRaisesRegex(RuntimeError, "Zgemm"):
                self.gpu.gemm(np.eye(2), np.eye(2))
            self.assertEqual(len({call.args[0].value for call in free.call_args_list}), 3)

    def test_threaded_use(self):
        def run(n):
            gpu = rcwa_cuda.get_backend()
            self.assertIs(gpu, self.gpu)
            rng = np.random.default_rng(n)
            a = _complex(rng, n, n) + n*np.eye(n)
            x = _complex(rng, n, 2)
            b = gpu.gemm(a, x)
            assert_allclose(b, a @ x, rtol=2e-13, atol=2e-13)
            assert_allclose(gpu.solve(a, b), x, rtol=2e-13, atol=2e-13)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(run, [2, 13, 49, 98, 128, 37, 242, 8]*2))


if __name__ == "__main__":
    unittest.main()
