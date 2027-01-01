"""通过 SciPy 的 Cython LAPACK 包装器释放 GIL，供多照明点并行求解。"""
import ctypes as ct
from functools import lru_cache
import sys

import numpy as np
from scipy import linalg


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
