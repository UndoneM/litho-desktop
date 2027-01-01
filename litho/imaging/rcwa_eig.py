"""RCWA 一般复矩阵的右特征向量。首次 get_backend() 时才加载 CUDA。

可在启动前设置 LITHO_CUDA_EIG_PATH 为私有包绝对路径或 DLL 目录。
其次读取 %LOCALAPPDATA%/LithoDesktop/rcwa_cuda_path.txt 中的本地安装根目录。
可选安装命令见 python -B tools/install_rcwa_cuda.py --help。
从 NVIDIA 清单取 cuda_cudart、libcublas、libcusolver、libcusparse
的 windows-x86_64 压缩包，校验 SHA-256 后合并各包的 bin/x64。
无需修改 PATH 或系统 Toolkit。
https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.4.1.json
https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdnxgeev
"""
import atexit
from contextlib import ExitStack
import ctypes as ct
import os
from pathlib import Path
import sys
from threading import RLock

import numpy as np

from . import compute_backend
from .rcwa_cuda import _array, _bind, _output


_DLLS = (("cudart64_13.dll", "cusolver64_12.dll"),
         ("cudart64_12.dll", "cusolver64_11.dll"))
_CUDA_C_64F = 5
_PRIVATE_BIN = Path("13.4.1") / "bin" / "x64"
# LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32
_WINMODE = 0x00000100 | 0x00000800
_lock = RLock()
_backend = None


def _local_path(value):
    path = Path(value)
    return (path.is_absolute() and not str(path).startswith("\\\\")
            and ".." not in path.parts and not any(c in value for c in "\0\r\n"))


def _configured_bin():
    local = os.environ.get("LOCALAPPDATA", "")
    if not _local_path(local):
        return None
    config = Path(local) / "LithoDesktop" / "rcwa_cuda_path.txt"
    try:
        root = config.read_text(encoding="utf-8-sig").strip()
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError) as exc:
        raise RuntimeError(f"无法读取 CUDA 路径配置 {config}，{exc}") from exc
    if not _local_path(root):
        raise RuntimeError(f"{config} 需要一行本地绝对路径")
    return Path(root) / "bin" / "x64"


def _folders():
    override = os.environ.get("LITHO_CUDA_EIG_PATH")
    if override:
        root = Path(override)
        if not _local_path(override):
            raise RuntimeError("LITHO_CUDA_EIG_PATH 需要本地绝对路径")
        yield from (root, root / "bin" / "x64", root / "bin", root / "x64", root / _PRIVATE_BIN)
        return
    configured = _configured_bin()
    if configured:
        yield configured
    if getattr(sys, "frozen", False):
        # 安装位置、启动目录及 _MEIPASS 均不作为私有 DLL 的来源。
        base = os.environ.get("ProgramFiles", "")
        if _local_path(base):
            toolkit = Path(base) / "NVIDIA GPU Computing Toolkit" / "CUDA"
            for root in sorted(toolkit.glob("v*"), reverse=True):
                yield root / "bin" / "x64"
                yield root / "bin"
    else:
        repo = Path(__file__).resolve().parents[2]
        yield repo.parent / "CUDA-RCWA" / _PRIVATE_BIN
        yield from compute_backend._cuda_bins()


def _libraries():
    for folder in dict.fromkeys(_folders()):
        for runtime, solver in _DLLS:
            if (folder / runtime).is_file() and (folder / solver).is_file():
                yield folder / runtime, folder / solver


def _check_info(info):
    if info < 0:
        raise RuntimeError(f"cusolverDnXgeev 参数 {-info} 无效")
    if info > 0:
        raise RuntimeError(f"cusolverDnXgeev QR 未收敛，info={info}")


def _check_residual(a, values, vectors):
    """分块检查每列的相对后向误差，不假设非正规矩阵的特征向量正交。"""
    if not np.isfinite(values).all() or not np.isfinite(vectors).all():
        raise RuntimeError("cusolverDnXgeev 输出含非有限值")
    norm_a = np.linalg.norm(a, ord=np.inf)
    for start in range(0, len(values), 256):
        w = values[start:start+256]
        v = vectors[:, start:start+256]
        norm_v = np.max(np.abs(v), axis=0)
        if np.any(norm_v == 0):
            raise RuntimeError("cusolverDnXgeev 返回零特征向量")
        scale = (norm_a + np.abs(w)) * norm_v
        error = np.max(np.abs(a @ v - v*w), axis=0)
        bad = ~np.isfinite(scale) | ~np.isfinite(error) | (error > 1e-10 * scale)
        if bad.any():
            j = int(np.argmax(bad))
            raise RuntimeError(f"cusolverDnXgeev 第 {start+j+1} 列残差过大，"
                               f"误差 {error[j]:.3g}，尺度 {scale[j]:.3g}")


class _Eig:
    name = "CUDA 0 (cuSOLVER cusolverDnXgeev, complex128)"

    def __init__(self, runtime, solver, resources):
        self.library_path = solver
        # 只从指定 DLL 所在目录及 System32 解析依赖，不改进程搜索路径。
        rt = ct.WinDLL(str(runtime), winmode=_WINMODE)
        lib = ct.WinDLL(str(solver), winmode=_WINMODE)
        p, i, dim, size = ct.c_void_p, ct.c_int, ct.c_int64, ct.c_size_t
        # handle, params, jobvl, jobvr, n, A, W, VL, VR, computeType。
        common = (p, p, i, i, dim, i, p, dim, i, p, i, p, dim, i, p, dim, i)
        self._sizes = _bind(lib, "cusolverDnXgeev_bufferSize", *common,
                            ct.POINTER(size), ct.POINTER(size))
        self._geev = _bind(lib, "cusolverDnXgeev", *common, p, size, p, size, p)
        self._select = _bind(rt, "cudaSetDevice", i)
        self._malloc = _bind(rt, "cudaMalloc", ct.POINTER(p), size)
        self._free = _bind(rt, "cudaFree", p)
        self._malloc_host = _bind(rt, "cudaMallocHost", ct.POINTER(p), size)
        self._free_host = _bind(rt, "cudaFreeHost", p)
        self._copy = _bind(rt, "cudaMemcpy", p, p, size, i)
        self._select(0)
        self._handle, self._params = p(), p()
        destroy = _bind(lib, "cusolverDnDestroy", p)
        _bind(lib, "cusolverDnCreate", ct.POINTER(p))(ct.byref(self._handle))
        resources.callback(destroy, self._handle)
        destroy_params = _bind(lib, "cusolverDnDestroyParams", p)
        _bind(lib, "cusolverDnCreateParams", ct.POINTER(p))(ct.byref(self._params))
        resources.callback(destroy_params, self._params)

    def _alloc(self, stack, nbytes, *, host=False):
        ptr = ct.c_void_p()
        if nbytes:
            malloc, free = (self._malloc_host, self._free_host) if host else (self._malloc, self._free)
            malloc(ct.byref(ptr), nbytes)
            stack.callback(free, ptr)
        return ptr

    def _compute(self, a, values, vectors):
        n = len(a)
        with _lock, ExitStack() as stack:
            self._select(0)
            da = self._alloc(stack, a.nbytes)
            dw = self._alloc(stack, values.nbytes)
            dv = self._alloc(stack, vectors.nbytes)
            info = ct.c_int()
            di = self._alloc(stack, ct.sizeof(info))
            self._copy(da, a.ctypes.data, a.nbytes, 1)  # 仅覆盖设备副本
            # jobvl=NOVECTOR，jobvr=VECTOR。保留默认双精度算法，禁用混合精度。
            z = _CUDA_C_64F
            args = (self._handle, self._params, 0, 1, n, z, da, n,
                    z, dw, z, None, 1, z, dv, n, z)
            device, host = ct.c_size_t(), ct.c_size_t()
            self._sizes(*args, ct.byref(device), ct.byref(host))
            work = self._alloc(stack, device.value)
            pinned = self._alloc(stack, host.value, host=True)
            self._geev(*args, work, device.value, pinned, host.value, di)
            self._copy(ct.byref(info), di, ct.sizeof(info), 2)
            _check_info(info.value)
            self._copy(values.ctypes.data, dw, values.nbytes, 2)
            self._copy(vectors.ctypes.data, dv, vectors.nbytes, 2)

    def eig(self, a):
        """返回 complex128 的 (w, V)，V 的第 j 列对应 w[j]，不修改输入。"""
        a = _array(a)
        if a.shape[0] != a.shape[1]:
            raise RuntimeError("cusolverDnXgeev 需要方阵")
        values, vectors = _output(len(a)), _output(a.shape)
        if a.size:
            try:
                self._compute(a, values, vectors)
                with np.errstate(under="ignore", over="raise", invalid="raise"):
                    _check_residual(a, values, vectors)
            except (MemoryError, OverflowError, FloatingPointError, ct.ArgumentError) as exc:
                raise RuntimeError(f"cusolverDnXgeev 失败，{exc}") from exc
        return values, vectors

    def _probe(self):
        w, _ = self.eig([[0, 1j], [1, 0]])
        if not np.allclose(np.sort_complex(w), [-np.sqrt(1j), np.sqrt(1j)], rtol=1e-12, atol=0):
            raise RuntimeError("cusolverDnXgeev 自检失败")


def get_backend():
    """返回通过非厄米矩阵自检的共享后端。失败抛出 RuntimeError，供上层回退。"""
    global _backend
    with _lock:
        if _backend is not None:
            return _backend
        if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
            raise RuntimeError("CUDA Xgeev 需要 64 位 Windows")
        errors = []
        for runtime, solver in _libraries():
            try:
                with ExitStack() as stack:
                    gpu = _Eig(runtime, solver, stack)
                    gpu._probe()
                    gpu._resources = stack.pop_all()
                _backend = gpu
                return gpu
            except (OSError, AttributeError, RuntimeError, ct.ArgumentError) as exc:
                errors.append(f"{solver}（{exc}）")
        reason = "，".join(errors) or "未找到配套的 cudart 和 cuSOLVER"
        root = os.environ.get("LITHO_CUDA_EIG_PATH", "自动搜索")
        raise RuntimeError(f"CUDA cusolverDnXgeev 不可用，LITHO_CUDA_EIG_PATH={root}，{reason}")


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
