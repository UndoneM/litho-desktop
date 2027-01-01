"""RCWA 复双精度稠密矩阵运算。首次调用 get_backend 时加载本机 CUDA 12。"""
import atexit
from contextlib import ExitStack
import ctypes as ct
import os
import sys
from threading import RLock

import numpy as np

from . import compute_backend


_DLLS = ("cudart64_12.dll", "cublas64_12.dll", "cusolver64_11.dll")
_lock = RLock()
_backend = None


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
        # CUDA 库在首次运算时还可能延迟加载依赖项。
        resources.enter_context(os.add_dll_directory(str(folder)))
        rt, blas, solver = (ct.WinDLL(str(folder / dll)) for dll in _DLLS)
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
        with _lock, ExitStack() as stack:
            self._select(0)  # CUDA 当前设备由各工作线程独立选择。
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
        with _lock, ExitStack() as stack:
            self._select(0)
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


def get_backend():
    """共享经实际运算自检的 GPU 后端，失败时抛出 RuntimeError。"""
    global _backend
    with _lock:
        if _backend is not None:
            return _backend
        if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
            raise RuntimeError("RCWA CUDA 需要 64 位 Windows")
        errors = []
        for folder in dict.fromkeys(compute_backend._cuda_bins()):
            if not all((folder / dll).is_file() for dll in _DLLS):
                continue
            try:
                with ExitStack() as stack:
                    gpu = _Cuda(folder, stack)
                    gpu._probe()
                    gpu._resources = stack.pop_all()
                _backend = gpu
                return gpu
            except (OSError, AttributeError, RuntimeError) as exc:
                errors.append(f"{folder}：{exc}")
        reason = "；".join(errors) or "未找到 CUDA 12 的 cudart、cuBLAS 和 cuSOLVER"
        raise RuntimeError(f"RCWA CUDA 不可用：{reason}")


@atexit.register
def _shutdown():
    global _backend
    with _lock:
        if _backend is not None:
            gpu, _backend = _backend, None
            try:
                gpu._select(0)
            finally:
                gpu._resources.close()
