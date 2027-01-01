"""python -B -m unittest -v tests.imaging.test_eig_streams222"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as ct
from itertools import count
import os
import sys
from threading import Barrier, Event
import unittest
from unittest.mock import Mock, patch

import numpy as np

from litho.imaging import rcwa_eig, source_pool


class StreamTests(unittest.TestCase):
    """用一阶矩阵模拟 CUDA，下载延迟到对应流同步才可见。"""

    def setUp(self):
        self.rt, self.lib = Mock(), Mock()
        self.live = {}
        self.pending = {}
        self.pools = 1
        ids = count(1)

        def attribute(out, attr, device):
            self.assertEqual((attr, device), (115, 0))
            out._obj.value = self.pools

        def create(out, *args):
            out._obj.value = next(ids)

        def alloc(out, size, *args):
            buf = ct.create_string_buffer(size)
            out._obj.value = ct.addressof(buf)
            self.live[out._obj.value] = buf

        def free(ptr, *args):
            self.live.pop(ptr.value)

        def copy(dst, src, size, direction, stream):
            if direction == 1:
                ct.memmove(dst, src, size)
            else:
                self.pending.setdefault(stream.value, []).append((dst, src, size))

        def sync(stream):
            for dst, src, size in self.pending.pop(stream.value, []):
                ct.memmove(dst, src, size)

        def sizes(*args):
            args[-2]._obj.value, args[-1]._obj.value = 32, 64

        def geev(*args):
            self.assertEqual(args[4], 1)
            ct.memmove(args[9], args[6], 16)
            ct.memmove(args[14], (ct.c_double * 2)(1, 0), 16)
            ct.c_int.from_address(args[-1].value).value = 0

        self.rt.cudaStreamCreateWithFlags.side_effect = create
        self.rt.cudaDeviceGetAttribute.side_effect = attribute
        self.rt.cudaMalloc.side_effect = alloc
        self.rt.cudaFree.side_effect = free
        self.rt.cudaMallocAsync.side_effect = self.rt.cudaMallocHost.side_effect = alloc
        self.rt.cudaFreeAsync.side_effect = self.rt.cudaFreeHost.side_effect = free
        self.rt.cudaMemcpyAsync.side_effect = copy
        self.rt.cudaStreamSynchronize.side_effect = sync
        self.lib.cusolverDnCreate.side_effect = self.lib.cusolverDnCreateParams.side_effect = create
        self.lib.cusolverDnXgeev_bufferSize.side_effect = sizes
        self.lib.cusolverDnXgeev.side_effect = geev
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(ct, "WinDLL", create=True, side_effect=[self.rt, self.lib]))
        stack.enter_context(patch.object(rcwa_eig, "_bind", lambda dll, name, *a: getattr(dll, name)))
        self.resources = stack.enter_context(ExitStack())
        self.gpu = rcwa_eig._Eig(*rcwa_eig._DLLS[0], self.resources)

    def test_independent_reused_streams(self):
        self.rt.cudaStreamCreateWithFlags.assert_not_called()
        for number in (1, 4):
            with patch.object(source_pool, "gpu_lane", return_value=number):
                for z in (2j, 5-3j):
                    w, v = self.gpu.eig([[z]])
                    self.assertEqual((w.item(), v.item()), (z, 1))
        self.assertEqual([c.args[1] for c in self.rt.cudaStreamCreateWithFlags.call_args_list],
                         [1, 1])
        bindings = {h.value: s.value for h, s in
                    (c.args for c in self.lib.cusolverDnSetStream.call_args_list)}
        self.assertEqual(len(bindings), 2)
        self.assertEqual(len(set(bindings.values())), 2)
        self.assertNotIn(self.gpu._handle.value, bindings)
        calls = self.lib.cusolverDnXgeev.call_args_list
        pointers = []
        for index, call in enumerate(calls):
            args = call.args
            stream = bindings[args[0].value]
            pointers.append(tuple(args[k].value for k in (0, 1, 6, 9, 14, -5, -3, -1)))
            copies = self.rt.cudaMemcpyAsync.call_args_list[4*index:4*index+4]
            self.assertEqual([c.args[3] for c in copies], [1, 2, 2, 2])
            self.assertTrue(all(c.args[4].value == stream for c in copies))
            self.assertEqual(self.rt.cudaStreamSynchronize.call_args_list[index].args[0].value,
                             stream)
        self.assertEqual(pointers[0], pointers[1])
        self.assertEqual(pointers[2], pointers[3])
        self.assertTrue(set(pointers[0]).isdisjoint(pointers[2]))
        self.assertEqual(self.rt.cudaMallocAsync.call_count, 10)
        self.assertEqual(self.rt.cudaMallocHost.call_count, 4)
        self.rt.cudaDeviceSynchronize.assert_not_called()
        self.rt.cudaMemcpy.assert_not_called()
        self.rt.cudaMalloc.assert_not_called()
        self.gpu._resources = self.resources
        with patch.object(rcwa_eig, "_backend", self.gpu):
            rcwa_eig._shutdown()
            rcwa_eig._shutdown()
            self.assertIsNone(rcwa_eig._backend)
        self.assertFalse(self.live)
        self.assertEqual(self.rt.cudaStreamDestroy.call_count, 2)
        self.assertEqual(self.lib.cusolverDnDestroy.call_count, 3)
        self.assertEqual(self.lib.cusolverDnDestroyParams.call_count, 3)
        with self.assertRaisesRegex(RuntimeError, "已关闭"):
            self.gpu.eig([[1]])
        with patch.object(source_pool, "gpu_lane", return_value=1), \
                self.assertRaisesRegex(RuntimeError, "已关闭"):
            self.gpu.eig([[1]])

    def test_no_memory_pools_keeps_independent_streams(self):
        self.pools = 0
        for number in (1, 2, 1):
            with patch.object(source_pool, "gpu_lane", return_value=number):
                w, _ = self.gpu.eig([[number + 1j]])
                self.assertEqual(w.item(), number + 1j)
        self.assertEqual(self.rt.cudaDeviceGetAttribute.call_count, 2)
        streams = {c.args[1].value for c in self.lib.cusolverDnSetStream.call_args_list}
        self.assertEqual(len(streams), 2)
        self.assertEqual({c.args[-1].value for c in self.rt.cudaMemcpyAsync.call_args_list},
                         streams)
        self.assertEqual(self.rt.cudaMalloc.call_count, 10)
        self.assertTrue(all(len(c.args) == 2 for c in self.rt.cudaMalloc.call_args_list))
        self.resources.close()
        self.assertEqual(self.rt.cudaFree.call_count, 10)
        self.assertTrue(all(len(c.args) == 1 for c in self.rt.cudaFree.call_args_list))
        self.rt.cudaMallocAsync.assert_not_called()
        self.rt.cudaFreeAsync.assert_not_called()
        self.assertFalse(self.live)
        with self.assertRaisesRegex(RuntimeError, "已关闭"):
            self.gpu.eig([[1]])
        with self.assertRaisesRegex(RuntimeError, "已关闭"):
            self.gpu.eig(np.empty((0, 0)))

    def test_failed_sync_quarantines_only_one_slot_and_defers_free(self):
        sync = self.rt.cudaStreamSynchronize.side_effect
        self.rt.cudaStreamSynchronize.side_effect = RuntimeError("sync error 700")
        with patch.object(source_pool, "gpu_lane", return_value=1), \
                patch.object(rcwa_eig, "_CACHE_BYTES", 32):
            with self.assertRaisesRegex(RuntimeError, "sync error 700"):
                self.gpu.eig([[2j]])
            self.assertEqual(len(self.live), 7)
            self.assertTrue(self.pending)
            self.rt.cudaStreamSynchronize.side_effect = sync
            calls = len(self.rt.method_calls), len(self.lib.method_calls)
            with self.assertRaisesRegex(RuntimeError, "隔离.*sync error 700"):
                self.gpu.eig([[5]])
            self.assertEqual(calls, (len(self.rt.method_calls), len(self.lib.method_calls)))
        with patch.object(source_pool, "gpu_lane", return_value=2):
            self.gpu.eig([[4j]])
        self.resources.close()
        self.assertFalse(self.pending)
        self.assertFalse(self.live)
        self.assertEqual(self.rt.cudaStreamDestroy.call_count, 2)
        self.rt.cudaDeviceReset.assert_not_called()
        self.rt.cudaDeviceSynchronize.assert_not_called()

    def test_nonconvergence_does_not_quarantine(self):
        def fail(*args):
            ct.c_int.from_address(args[-1].value).value = 1

        with patch.object(source_pool, "gpu_lane", return_value=1):
            with patch.object(self.gpu, "_geev", fail), self.assertRaisesRegex(
                    RuntimeError, "info=1"):
                self.gpu.eig([[1]])
            self.gpu.eig([[2j]])
            self.rt.cudaStreamCreateWithFlags.assert_called_once()

    def test_persistent_sync_failure_never_frees_inflight_memory(self):
        self.pools = 0
        self.rt.cudaStreamSynchronize.side_effect = RuntimeError("sync failed")
        with patch.object(source_pool, "gpu_lane", return_value=1), \
                self.assertRaisesRegex(RuntimeError, "sync failed"):
            self.gpu.eig([[2]])
        self.resources.close()
        self.assertTrue(self.pending)
        self.rt.cudaFreeHost.assert_not_called()
        self.rt.cudaFree.assert_not_called()
        self.rt.cudaDeviceReset.assert_not_called()
        self.rt.cudaStreamDestroy.assert_not_called()
        self.lib.cusolverDnDestroy.assert_called_once_with(self.gpu._handle)

    def test_same_slot_waits_for_previous_download(self):
        entered, contender = Event(), Event()
        sync = self.rt.cudaStreamSynchronize.side_effect

        def lane():
            if entered.is_set():
                contender.set()
            return 1

        def wait_for_contender(stream):
            if not entered.is_set():
                entered.set()
                self.assertTrue(contender.wait(5))
                self.assertTrue(self.gpu._lanes[0]._guard.locked())
                self.assertEqual(self.lib.cusolverDnXgeev.call_count, 1)
            sync(stream)

        self.rt.cudaStreamSynchronize.side_effect = wait_for_contender
        with patch.object(source_pool, "gpu_lane", lane), ThreadPoolExecutor(2) as pool:
            first = pool.submit(self.gpu.eig, [[2j]])
            self.assertTrue(entered.wait(5))
            second = pool.submit(self.gpu.eig, [[4-1j]])
            self.assertEqual(first.result()[0].item(), 2j)
            self.assertEqual(second.result()[0].item(), 4-1j)
        self.rt.cudaStreamCreateWithFlags.assert_called_once()

    def test_partial_creation_rolls_back_and_retries(self):
        with patch.object(source_pool, "gpu_lane", return_value=3):
            self.lib.cusolverDnSetStream.side_effect = RuntimeError("bind failed")
            with self.assertRaisesRegex(RuntimeError, "bind failed"):
                self.gpu.eig([[1]])
            self.rt.cudaStreamDestroy.assert_called_once()
            self.lib.cusolverDnDestroy.assert_called_once()
            self.lib.cusolverDnDestroyParams.assert_called_once()
            self.lib.cusolverDnSetStream.side_effect = None
            self.gpu.eig([[1]])

    def test_solver_error_drains_before_free_and_unlocks_lane(self):
        def fail(*args):
            raise RuntimeError("solver failed")

        with patch.object(source_pool, "gpu_lane", return_value=2), \
                patch.object(rcwa_eig, "_CACHE_BYTES", 0):
            with patch.object(self.gpu, "_geev", fail), self.assertRaisesRegex(
                    RuntimeError, "solver failed"):
                self.gpu.eig([[2]])
            names = [call[0] for call in self.rt.method_calls]
            self.assertLess(names.index("cudaStreamSynchronize"), names.index("cudaFreeHost"))
            self.assertLess(names.index("cudaStreamSynchronize"), names.index("cudaFreeAsync"))
            self.assertFalse(self.live)
            self.gpu.eig([[3j]])
            self.assertFalse(self.live)
            self.rt.cudaStreamCreateWithFlags.assert_called_once()


@unittest.skipUnless(sys.platform == "win32" and ct.sizeof(ct.c_void_p) == 8, "需要 64 位 Windows")
class RealStreamTests(unittest.TestCase):
    def test_two_sources_reach_xgeev_together(self):
        if not os.environ.get("LITHO_CUDA_EIG_PATH"):
            for runtime, solver in rcwa_eig._libraries():
                rt = ct.WinDLL(str(runtime), winmode=rcwa_eig._WINMODE)
                lib = ct.WinDLL(str(solver), winmode=rcwa_eig._WINMODE)
                devices = ct.c_int()
                if (hasattr(lib, "cusolverDnXgeev") and
                        rt.cudaGetDeviceCount(ct.byref(devices)) == 0 and devices.value):
                    break
            else:
                self.skipTest("需要支持 Xgeev 的 CUDA 和 GPU")
        gpu = rcwa_eig.get_backend()
        geev = gpu._geev
        barrier = Barrier(2, timeout=15)

        def concurrent_geev(*args):
            # 在求解入口会合，若有跨槽串行锁，两次调用就无法同时到达。
            barrier.wait()
            return geev(*args)

        def solve(index, cancel):
            rng = np.random.default_rng(222 + index)
            for n in (17, 32, 32, 9):
                a = rng.normal(size=(n, 2*n)) + 1j*rng.normal(size=(n, 2*n))
                a = a[::-1, ::2]
                before = a.copy()
                w, v = rcwa_eig.get_backend().eig(a)
                np.testing.assert_array_equal(a, before)
                np.testing.assert_allclose(a @ v, v*w, rtol=2e-12, atol=2e-12)
            return source_pool.gpu_lane()

        with patch.object(gpu, "_geev", concurrent_geev), \
                source_pool.prefetch(range(2), 2, solve, None) as take:
            self.assertEqual({take(0), take(1)}, {1, 2})
        self.assertEqual(source_pool.gpu_lane(), 0)
        rt, lib = gpu._libs
        p = ct.c_void_p
        get_stream = rcwa_eig._bind(lib, "cusolverDnGetStream", p, ct.POINTER(p))
        get_flags = rcwa_eig._bind(rt, "cudaStreamGetFlags", p, ct.POINTER(ct.c_uint))
        streams = set()
        for lane in gpu._lanes[:2]:
            stream, flags = p(), ct.c_uint()
            get_stream(lane._handle, ct.byref(stream))
            get_flags(stream, ct.byref(flags))
            self.assertEqual(stream.value, lane._stream.value)
            self.assertEqual(flags.value, 1)
            streams.add(stream.value)
        self.assertEqual(len(streams), 2)


if __name__ == "__main__":
    unittest.main()
