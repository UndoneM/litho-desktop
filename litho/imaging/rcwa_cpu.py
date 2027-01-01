"""RCWA 复双精度稠密运算。长时间的原生运算须让出 GIL。"""
from contextlib import contextmanager
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import sys
from threading import Lock
import warnings

import numpy as np
from scipy import linalg


def _numpy_blas():
    """发行包里 NumPy 的 ILP64 OpenBLAS 与 rcwa._BLAS 是两个独立 DLL。"""
    if sys.platform == "win32":
        try:
            get = ct.WinDLL("kernel32").GetModuleHandleW
            get.argtypes = [ct.c_wchar_p]
            get.restype = ct.c_void_p
            folder = Path(np.__file__).parent.parent / "numpy.libs"
            for dll in folder.glob("*openblas*.dll"):
                # 只访问 NumPy 已加载的模块，不搜索或加载其他 BLAS。
                handle = get(str(dll))
                if handle:
                    lib = ct.CDLL(dll.name, handle=handle)
                    try:
                        read = lib.scipy_openblas_get_num_threads64_
                        write = lib.scipy_openblas_set_num_threads64_
                    except AttributeError:
                        continue
                    read.argtypes = []
                    write.argtypes = [ct.c_int]
                    write.restype = None
                    return read, write
        except (AttributeError, OSError):
            pass
    return None


_NUMPY_BLAS = _numpy_blas()
_lock = Lock()
_active = 0
_previous = 1


@contextmanager
def numpy_single_thread():
    """预取、单源和 Xgeev 残差检查可重叠，只在最后一次退出时恢复。"""
    global _active, _previous
    if _NUMPY_BLAS is None:
        yield
        return
    get, set_threads = _NUMPY_BLAS
    with _lock:
        if not _active:
            _previous = get()
            if _previous != 1:
                set_threads(1)
        _active += 1
    try:
        yield
    finally:
        with _lock:
            _active -= 1
            if not _active and _previous != 1:
                set_threads(_previous)


def gemm(a, b):
    # 发行包的 scipy.linalg.blas.zgemm 整次调用持有 GIL。NumPy matmul
    # 在 BLAS 调用中释放 GIL，沿用列主序输出，避免下一步分解再转置。
    a, b = np.asarray(a), np.asarray(b)
    if (_NUMPY_BLAS is not None and a.ndim == b.ndim == 2
            and a.dtype == b.dtype == np.complex128 and min(a.shape + b.shape) > 1):
        with numpy_single_thread():
            return np.matmul(a, b, order="F")
    return linalg.blas.zgemm(1., a, b)


def solve(a, b):
    """与 SciPy 1.17 一般复矩阵求解相同的 LU 步骤，分开调用以释放 GIL。"""
    a, b = np.asarray(a), np.asarray(b)
    if not (a.ndim == b.ndim == 2 and a.dtype == b.dtype == np.complex128
            and 1 < len(a) == a.shape[1] == len(b) and b.size):
        return linalg.solve(a, b, assume_a="gen")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("array must not contain infs or NaNs")

    # _batched_linalg._solve 和 zgesv 均长时间持有 GIL。zgetrf、zgetrs
    # 和 zgecon 独立入口释放 GIL。只覆盖私有列主序副本，保留后端重试输入。
    # 与发行版 SciPy 1.17 的一般矩阵分支保持相同的范数和病态警告阈值。
    anorm = np.linalg.norm(a, ord=np.inf)
    lu, piv, info = linalg.lapack.zgetrf(a.copy(order="F"), overwrite_a=True)
    if info > 0:
        raise np.linalg.LinAlgError("Matrix is singular.")
    if info < 0:
        raise ValueError(f"ZGETRF 参数 {-info} 无效")
    x, info = linalg.lapack.zgetrs(lu, piv, b.copy(order="F"), overwrite_b=True)
    if info:
        raise ValueError(f"ZGETRS 参数 {-info} 无效")
    rcond, info = linalg.lapack.zgecon(lu, anorm, norm="I")
    if info < 0:
        raise ValueError(f"ZGECON 参数 {-info} 无效")
    if info or not np.isfinite(rcond) or rcond < np.finfo(float).eps:
        warnings.warn(f"Ill-conditioned matrix (rcond={rcond}): result may not be accurate.",
                      linalg.LinAlgWarning, stacklevel=2)
    return x


# 仅接受已验证的 SciPy LP64 Cython 接口。绝不直接调用 Fortran 导出符号
# （字符参数的隐藏长度、整数宽度和调用约定可能不同）。
_SIGNATURE = (
    b"void (char *, char *, int *, __pyx_t_double_complex *, int *, "
    b"__pyx_t_double_complex *, __pyx_t_double_complex *, int *, "
    b"__pyx_t_double_complex *, int *, __pyx_t_double_complex *, int *, "
    b"__pyx_t_5scipy_6linalg_13cython_lapack_d *, int *)"
)


def _bind(capsule):
    # 用 [] 获取独立的 ctypes 函数对象，避免修改其他扩展的 Python API 绑定。
    valid = ct.pythonapi["PyCapsule_IsValid"]
    valid.argtypes = [ct.py_object, ct.c_char_p]
    valid.restype = ct.c_int
    if not valid(capsule, _SIGNATURE):
        return None
    pointer = ct.pythonapi["PyCapsule_GetPointer"]
    pointer.argtypes = valid.argtypes
    pointer.restype = ct.c_void_p
    address = pointer(capsule, _SIGNATURE)
    if not address:
        return None
    # CFUNCTYPE 在调用期间释放 GIL。仅指向数值缓冲区，所有数组保持强引用。
    char = ct.POINTER(ct.c_char)
    integer = ct.POINTER(ct.c_int)
    array = ct.c_void_p
    return ct.CFUNCTYPE(None, char, char, integer, array, integer, array, array,
                        integer, array, integer, array, integer, array, integer)(address)


def _solve(geev, a):
    n = len(a)
    size, status = linalg.lapack.zgeev_lwork(n, compute_vl=0, compute_vr=1)
    if status or not 2*n <= size.real <= np.iinfo(np.int32).max or int(size.real) != size.real:
        return None

    # ZGEEV 覆盖输入。独立副本兼容只读、非连续和未对齐数组，也允许失败后重试。
    matrix = np.array(a, dtype=np.complex128, order="F", copy=True)
    values = np.empty(n, complex)
    left = np.empty(1, complex)
    vectors = np.empty_like(matrix)
    work = np.empty(int(size.real), complex)
    rwork = np.empty(2*n, float)
    dim, info = ct.c_int(n), ct.c_int()
    geev(b"N", b"V", dim, matrix.ctypes.data, dim, values.ctypes.data,
         left.ctypes.data, ct.c_int(1), vectors.ctypes.data, dim, work.ctypes.data,
         ct.c_int(len(work)), rwork.ctypes.data, info)
    if info.value < 0:
        return None
    if info.value > 0:
        raise np.linalg.LinAlgError(f"ZGEEV 未收敛，info={info.value}")
    return values, vectors


@lru_cache(maxsize=1)
def _driver():
    if (sys.platform != "win32" or sys.implementation.name != "cpython"
            or sys.byteorder != "little" or ct.sizeof(ct.c_void_p) != 8
            or ct.sizeof(ct.c_int) != 4 or ct.sizeof(ct.c_double) != 8
            or np.dtype(np.complex128).itemsize != 16):
        return None
    try:
        from scipy.linalg import cython_lapack
        if (linalg.lapack.HAS_ILP64 or linalg.get_lapack_funcs(
                "geev", dtype=np.complex128).int_dtype != np.dtype("int32")):
            return None
        geev = _bind(cython_lapack.__pyx_capi__["zgeev"])
        if geev is None:
            return None
        # 验证复数布局、右特征向量和工作区。仅缓存函数指针。
        a = np.array([[1j, 2.], [1., 3.-1j]])
        pair = _solve(geev, a)
        if pair is None:
            return None
        w, v = pair
        if (np.isclose(w.sum(), np.trace(a), rtol=1e-12, atol=1e-12)
                and np.allclose(np.linalg.norm(v, axis=0), 1., rtol=1e-12, atol=0.)
                and np.allclose(a @ v, v*w, atol=1e-12, rtol=1e-12)):
            return geev
    except (ImportError, AttributeError, KeyError, TypeError, ValueError,
            OSError, RuntimeError, ct.ArgumentError):
        pass
    return None


def eig(a):
    """返回一般矩阵的特征值和按列排列的右特征向量，保持输入不变。"""
    a = np.asarray(a)
    if (a.ndim == 2 and a.dtype == np.complex128 and 0 < len(a) == a.shape[1]
            and a.size <= np.iinfo(np.int32).max):
        geev = _driver()
        if geev is not None:
            if not np.isfinite(a).all():
                raise ValueError("array must not contain infs or NaNs")
            try:
                result = _solve(geev, a)
            except (AttributeError, ct.ArgumentError):
                # 接口不可用才回退。数值不收敛由上层的逐阶诊断处理。
                result = None
            if result is not None:
                return result
    return linalg.eig(a)
