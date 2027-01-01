"""RCWA 复双精度稠密矩阵运算。首次调用 get_backend 时加载本机 CUDA 12。"""
import atexit
from contextlib import ExitStack, contextmanager
import ctypes as ct
import os
import sys
from threading import RLock

import numpy as np

from . import compute_backend


_DLLS = ("cudart64_12.dll", "cublas64_12.dll", "cusolver64_11.dll")
_lock = RLock()
_backend = None
_streams = {}


def _bind(lib, name, *args):
    fn = compute_backend._bind(lib, name, *args)

    def call(*values):
        try:
            compute_backend._check(fn(*values), name)
        except OSError as exc:
            raise RuntimeError(f"{name} 失败：{exc}") from exc

    return call


def _array(x, *, vector=False, allow_c=False):
    try:
        x = np.asarray(x)
        if x.ndim != 2 and not (vector and x.ndim == 1):
            raise RuntimeError("RCWA 需要二维矩阵，求解右端也可为一维向量")
        if x.dtype.kind not in "buifc" or max(x.shape) > 2**31 - 1:
            raise RuntimeError("RCWA 需要维度在 32 位范围内的数值数组")
        # order="A" 可能直接保留负步长或跨列切片，不能按 nbytes 连续上传。
        order = "C" if allow_c and x.flags.c_contiguous else "F"
        x = np.asarray(x, dtype=np.complex128, order=order)
        if not np.isfinite(x).all():
            raise RuntimeError("RCWA 输入含非有限值")
        return x
    except (TypeError, ValueError, OverflowError, MemoryError, FloatingPointError) as exc:
        raise RuntimeError(f"RCWA 数组转换失败：{exc}") from exc


def _output(shape):
    # 先由 NumPy 检查输出字节数，避免巨大外积在转成 c_size_t 时溢出。
    try:
        return np.empty(shape, dtype=np.complex128, order="F")
    except (MemoryError, ValueError, OverflowError) as exc:
        raise RuntimeError(f"RCWA 无法分配输出矩阵 {shape}：{exc}") from exc


class _Cuda:
    name = "CUDA 0 (cuBLAS + cuSOLVER, complex128)"

    def __init__(self, folder, resources):
        self._guard = RLock()
        self._closed = False
        self._fault = ""
        # CUDA 库在首次运算时还可能延迟加载依赖项。
        resources.enter_context(os.add_dll_directory(str(folder)))
        rt, blas, solver = (ct.WinDLL(str(folder / dll)) for dll in _DLLS)
        self._libs = rt, blas, solver
        p, i, size = ct.c_void_p, ct.c_int, ct.c_size_t
        self._select = _bind(rt, "cudaSetDevice", i)
        self._malloc = _bind(rt, "cudaMalloc", ct.POINTER(p), size)
        self._free = _bind(rt, "cudaFree", p)
        self._copy = _bind(rt, "cudaMemcpy", p, p, size, i)
        self._zgemm = _bind(blas, "cublasZgemm_v2", p, i, i, i, i, i, p, p, i, p, i, p, p, i)
        self._work_size = _bind(solver, "cusolverDnZgetrf_bufferSize", p, i, i, p, i, ct.POINTER(i))
        self._getrf = _bind(solver, "cusolverDnZgetrf", p, i, i, p, i, p, p, p)
        self._getrs = _bind(solver, "cusolverDnZgetrs", p, i, i, i, p, i, p, p, i, p)

        # cuDoubleComplex 要求 16 字节对齐，ctypes 的 double 数组只保证 8 字节。
        self._scalars = (ct.c_double * 5)()
        self._one = (ct.addressof(self._scalars) + 15) & ~15
        self._zero = self._one + 16
        ct.c_double.from_address(self._one).value = 1.

        self._select(0)
        self._blas, self._solver = p(), p()
        destroy = _bind(blas, "cublasDestroy_v2", p)
        _bind(blas, "cublasCreate_v2", ct.POINTER(p))(ct.byref(self._blas))
        resources.callback(destroy, self._blas)
        destroy = _bind(solver, "cusolverDnDestroy", p)
        _bind(solver, "cusolverDnCreate", ct.POINTER(p))(ct.byref(self._solver))
        resources.callback(destroy, self._solver)

    def _alloc(self, stack, nbytes):
        ptr = ct.c_void_p()
        self._malloc(ct.byref(ptr), nbytes)
        stack.callback(self._free, ptr)
        return ptr

    @contextmanager
    def _operation(self):
        with self._guard, ExitStack() as stack:
            if self._closed:
                raise RuntimeError("RCWA CUDA 后端已关闭")
            if self._fault:
                raise RuntimeError(f"RCWA CUDA 流同步失败，已停用该流，请重新启动软件。{self._fault}")
            self._select(0)
            yield stack

    def close(self):
        # 等待在途操作完成，在锁内销毁整个资源栈。已持有旧引用的线程也须检查 _closed。
        with self._guard:
            if self._closed:
                return
            self._closed = True
            try:
                self._select(0)
            finally:
                self._resources.close()

    def _upload(self, stack, x):
        ptr = self._alloc(stack, x.nbytes)
        self._copy(ptr, x.ctypes.data, x.nbytes, 1)  # HostToDevice
        return ptr

    def _download(self, ptr, out):
        self._copy(out.ctypes.data, ptr, out.nbytes, 2)  # DeviceToHost
        if not np.isfinite(out).all():
            raise RuntimeError("RCWA CUDA 结果含非有限值")
        return out

    def gemm(self, a, b):
        """计算二维 A @ B。行主序输入按转置视图传入，不做共轭。"""
        a, b = _array(a, allow_c=True), _array(b, allow_c=True)
        m, k = a.shape
        if b.shape[0] != k:
            raise RuntimeError("gemm 矩阵内维不匹配")
        n = b.shape[1]
        out = _output((m, n))
        if not out.size or not k:
            out.fill(0)
            return out
        ta, tb = int(not a.flags.f_contiguous), int(not b.flags.f_contiguous)
        with self._operation() as stack:
            da, db = self._upload(stack, a), self._upload(stack, b)
            dc = self._alloc(stack, out.nbytes)
            self._zgemm(self._blas, ta, tb, m, n, k, self._one, da, k if ta else m,
                        db, n if tb else k, self._zero, dc, m)
            return self._download(dc, out)

    def _check_info(self, info, operation):
        value = ct.c_int()
        self._copy(ct.byref(value), info, ct.sizeof(value), 2)
        if value.value < 0:
            raise RuntimeError(f"{operation} 参数 {-value.value} 无效")
        if value.value > 0:
            raise RuntimeError(f"{operation} 矩阵奇异，主元 {value.value} 为零")

    def solve(self, a, b):
        """用带主元的 LU 求解 A X = B，保留右端的向量或矩阵形状。"""
        a, b = _array(a), _array(b, vector=True)
        n = a.shape[0]
        if a.shape[1] != n or b.shape[0] != n:
            raise RuntimeError("solve 需要方阵和行数相同的右端")
        out = _output(b.shape)
        if not out.size:
            return out
        nrhs = 1 if b.ndim == 1 else b.shape[1]
        with self._operation() as stack:
            da = self._upload(stack, a)
            count = ct.c_int()
            self._work_size(self._solver, n, n, da, n, ct.byref(count))
            # 旧版 Zgetrf 返回复双精度元素数，不是字节数。
            if count.value <= 0:
                raise RuntimeError("cusolverDnZgetrf 工作区大小无效")
            work = self._alloc(stack, count.value*a.itemsize)
            piv = self._alloc(stack, n*ct.sizeof(ct.c_int))
            info = self._alloc(stack, ct.sizeof(ct.c_int))
            self._getrf(self._solver, n, n, da, n, work, piv, info)
            self._check_info(info, "cusolverDnZgetrf")
            db = self._upload(stack, b)
            self._getrs(self._solver, 0, n, nrhs, da, n, piv, db, n, info)
            self._check_info(info, "cusolverDnZgetrs")
            return self._download(db, out)

    def _probe(self):
        a = np.array([[0, 1j], [1, 0]])
        x = np.array([[1.], [2.]])
        b = np.array([[2j], [1]])
        if not np.array_equal(self.gemm(a, x), b) or not np.array_equal(self.solve(a, b), x):
            raise RuntimeError("RCWA CUDA 自检失败")


class _StreamCuda(_Cuda):
    """每个工作槽有独立流、cuBLAS / cuSOLVER 句柄和可复用的传输空间。"""

    def __init__(self, folder, resources):
        super().__init__(folder, resources)
        rt, blas, solver = self._libs
        p, i, size = ct.c_void_p, ct.c_int, ct.c_size_t
        self._stream = p()
        destroy = _bind(rt, "cudaStreamDestroy", p)
        self._sync = _bind(rt, "cudaStreamSynchronize", p)
        self._async = _bind(rt, "cudaMemcpyAsync", p, p, size, i, p)
        self._host_alloc = _bind(rt, "cudaMallocHost", ct.POINTER(p), size)
        self._host_free = _bind(rt, "cudaFreeHost", p)
        _bind(rt, "cudaStreamCreateWithFlags", ct.POINTER(p), ct.c_uint)(
            ct.byref(self._stream), 1)  # cudaStreamNonBlocking
        resources.callback(destroy, self._stream)
        _bind(blas, "cublasSetStream_v2", p, p)(self._blas, self._stream)
        _bind(solver, "cusolverDnSetStream", p, p)(self._solver, self._stream)
        self._buffers = {}
        self._deferred = ExitStack()
        self._pending = False
        resources.callback(self._release)
        self._copy = self._stream_copy

    def _release(self):
        with self._guard:
            try:
                self._sync(self._stream)
            except (RuntimeError, OSError, ct.ArgumentError):
                # 已在关闭或回滚初始化。仍无法确认完成时，不能释放在途的页锁定地址。
                return
            with ExitStack() as cleanup:
                cleanup.callback(self._deferred.close)
                for (host, _), (ptr, _) in self._buffers.items():
                    cleanup.callback(self._host_free if host else self._free, ptr)
                self._buffers.clear()

    @contextmanager
    def _operation(self):
        with super()._operation() as stack:
            self._stack = stack
            self._next = [0, 0]
            try:
                yield stack
            finally:
                # 出错时也须等本流结束，随后才可释放临时空间或在下一轮覆写。
                try:
                    if self._pending:
                        self._finish()
                finally:
                    if self._fault:
                        self._deferred = stack.pop_all()
                    self._stack = None

    def _finish(self):
        try:
            self._sync(self._stream)
        except (RuntimeError, OSError, ct.ArgumentError) as exc:
            # 同步失败后不能确定该流是否仍在访问旧缓冲区，后续禁止复用。
            self._fault = str(exc) or type(exc).__name__
            raise
        finally:
            self._pending = False

    def _buffer(self, host, nbytes):
        # 按本次运算的申请顺序复用。固定上限避免大掩模长期占用页锁定内存。
        key = host, self._next[host]
        self._next[host] += 1
        old, capacity = self._buffers.get(key, (None, 0))
        if nbytes <= capacity and old is not None:
            return old
        malloc, free = (self._host_alloc, self._host_free) if host else (self._malloc, self._free)
        # 槽按需创建。h=10 的双精度矩阵约 12 MiB，足以复用三份矩阵，
        # 更高阶的临时缓冲在当前操作结束释放，避免降档后大量常驻。
        limit = (48 if host else 96) << 20
        reserved = sum(n for (kind, _), (_, n) in self._buffers.items() if kind == host)
        if old is not None:
            free(old)
            del self._buffers[key]
        ptr = ct.c_void_p()
        malloc(ct.byref(ptr), nbytes)
        if reserved - capacity + nbytes <= limit:
            self._buffers[key] = ptr, nbytes
        else:
            self._stack.callback(free, ptr)
        return ptr

    def _alloc(self, stack, nbytes):
        return self._buffer(False, nbytes)

    def _stream_copy(self, dest, src, nbytes, direction):
        # 所有主机数组都先经独立页锁定区。流内顺序保证计算不会先于上传。
        host = self._buffer(True, nbytes)
        self._pending = True
        if direction == 1:
            ct.memmove(host, src, nbytes)
            self._async(dest, host, nbytes, 1, self._stream)
        else:
            self._async(host, src, nbytes, 2, self._stream)
            self._finish()
            ct.memmove(dest, host, nbytes)


def get_backend():
    """只串行化首次创建。求值和同步只占用当前照明点使用的句柄。"""
    from .source_pool import gpu_lane
    global _backend
    lane = gpu_lane()
    with _lock:
        cached = _streams.get(lane) if lane else _backend
        if cached is not None:
            return cached
        if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
            raise RuntimeError("RCWA CUDA 需要 64 位 Windows")
        errors = []
        for folder in dict.fromkeys(compute_backend._cuda_bins()):
            if not all((folder / dll).is_file() for dll in _DLLS):
                continue
            try:
                with ExitStack() as stack:
                    gpu = (_StreamCuda if lane else _Cuda)(folder, stack)
                    gpu._probe()
                    gpu._resources = stack.pop_all()
                if lane:
                    _streams[lane] = gpu
                else:
                    _backend = gpu
                return gpu
            except (OSError, AttributeError, RuntimeError) as exc:
                errors.append(f"{folder}：{exc}")
        reason = "；".join(errors) or "未找到 CUDA 12 的 cudart、cuBLAS 和 cuSOLVER"
        raise RuntimeError(f"RCWA CUDA 不可用：{reason}")


@atexit.register
def _shutdown():
    global _backend
    with _lock, ExitStack() as cleanup:
        for gpu in [*_streams.values(), _backend]:
            if gpu is not None:
                cleanup.callback(gpu.close)
        _streams.clear()
        _backend = None
