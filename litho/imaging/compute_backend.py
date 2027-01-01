"""成像 FFT 和按源点复用的电磁响应。CUDA 仅从本机 Toolkit 按需加载。"""
import atexit
from collections import OrderedDict
from concurrent.futures import Future
import ctypes as ct
import os
from pathlib import Path
import sys
from threading import Lock, get_ident

import numpy as np
from scipy import fft


def _cuda_bins():
    # 冻结程序的 DLL 搜索目录通常指向 _MEIPASS。直接定位用户的 Toolkit，
    # 不依赖当前目录、打包目录或开发机 PATH。
    roots = [os.environ.get("CUDA_PATH"), os.environ.get("CUDA_HOME")]
    roots.extend(os.environ[k] for k in sorted(os.environ, reverse=True)
                 if k.startswith("CUDA_PATH_V"))
    base = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    base = base / "NVIDIA GPU Computing Toolkit" / "CUDA"
    roots.extend(sorted(base.glob("v*"), reverse=True))
    for root in roots:
        if root and Path(root).is_absolute():
            yield Path(root) / "bin"
            yield Path(root) / "bin" / "x64"


def _load_cuda():
    if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
        raise RuntimeError("cuFFT 后端需要 64 位 Windows")
    errors = []
    for folder in dict.fromkeys(_cuda_bins()):
        if not folder.is_dir():
            continue
        for runtime in sorted(folder.glob("cudart64_*.dll"), reverse=True):
            for library in sorted(folder.glob("cufft64_*.dll"), reverse=True):
                try:
                    return ct.WinDLL(str(runtime)), ct.WinDLL(str(library)), folder
                except OSError as exc:
                    errors.append(str(exc))
    raise RuntimeError(errors[0] if errors else "未找到本机 cudart 和 cuFFT，请检查 CUDA_PATH")


def _bind(dll, name, *args):
    fn = getattr(dll, name)
    fn.argtypes = args
    fn.restype = ct.c_int
    return fn


def _check(code, operation):
    if code:
        raise RuntimeError(f"{operation} 失败，错误码 {code}")


class _CuFFT:
    """每进程一组计划，共享原位缓冲区及工作区。所有操作由 _gpu_lock 串行化。"""

    def __init__(self):
        self.rt, self.lib, folder = _load_cuda()
        i, p, size = ct.c_int, ct.c_void_p, ct.c_size_t
        ip = ct.POINTER(i)
        self.select = _bind(self.rt, "cudaSetDevice", i)
        self.alloc = _bind(self.rt, "cudaMalloc", ct.POINTER(p), size)
        self.free = _bind(self.rt, "cudaFree", p)
        self.copy = _bind(self.rt, "cudaMemcpy", p, p, size, i)
        self.create = _bind(self.lib, "cufftCreate", ip)
        self.auto_alloc = _bind(self.lib, "cufftSetAutoAllocation", i, i)
        self.make = _bind(self.lib, "cufftMakePlanMany", i, i, ip, ip, i, i, ip, i, i,
                          i, i, ct.POINTER(size))
        self.set_work = _bind(self.lib, "cufftSetWorkArea", i, p)
        self.destroy = _bind(self.lib, "cufftDestroy", i)
        self.exec32 = _bind(self.lib, "cufftExecC2C", i, p, p, i)
        self.exec64 = _bind(self.lib, "cufftExecZ2Z", i, p, p, i)
        self.plans = OrderedDict()
        self.buffer = p()
        self.capacity = 0
        self.device = "CUDA 0"
        # 部分 cuFFT 依赖项在首次建特定尺寸计划时延迟加载。
        self.directory = os.add_dll_directory(str(folder))

    def probe(self):
        # 必须能建计划并完成运算，不能仅凭驱动或 DLL 存在就报告可用。
        result = self.transform(np.ones((4, 4), complex), False)
        if result[0, 0] != 16 or np.count_nonzero(result) != 1:
            raise RuntimeError("cuFFT 自检失败")
        try:
            driver = ct.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32" / "nvcuda.dll"))
            name = ct.create_string_buffer(256)
            get_name = _bind(driver, "cuDeviceGetName", ct.c_char_p, ct.c_int, ct.c_int)
            if get_name(name, len(name), 0) == 0:
                self.device = name.value.decode("utf-8", errors="replace")
        except (AttributeError, KeyError, OSError):
            pass  # 设备名称仅供显示，不影响已通过自检的 FFT。

    def close(self):
        if self.select(0) == 0:
            for handle, _ in self.plans.values():
                self.destroy(handle)
            if self.buffer.value:
                self.free(self.buffer)
        self.directory.close()
        self.plans.clear()
        self.buffer = ct.c_void_p()
        self.capacity = 0

    def _plan(self, rows, cols, batch, single):
        key = rows, cols, batch, single
        if key in self.plans:
            self.plans.move_to_end(key)
            return self.plans[key]
        handle = ct.c_int()
        work = ct.c_size_t()
        dims = (ct.c_int * 2)(rows, cols)
        _check(self.create(ct.byref(handle)), "cufftCreate")
        try:
            _check(self.auto_alloc(handle, 0), "cufftSetAutoAllocation")
            # CUFFT_C2C / CUFFT_Z2Z，空 embed 选择紧凑行主序批布局。
            _check(self.make(handle, 2, dims, None, 1, rows*cols, None, 1, rows*cols,
                             0x29 if single else 0x69, batch, ct.byref(work)),
                   "cufftMakePlanMany")
        except BaseException:
            self.destroy(handle)
            raise
        if len(self.plans) >= 8:
            self.destroy(self.plans.popitem(last=False)[1][0])
        self.plans[key] = handle.value, work.value
        return self.plans[key]

    def _release_buffer(self):
        if self.buffer.value:
            _check(self.free(self.buffer), "cudaFree")
            self.buffer = ct.c_void_p()
            self.capacity = 0

    def transform(self, a, inverse):
        # CUDA 当前设备是线程局部的，调用方可能来自不同的成像工作线程。
        _check(self.select(0), "cudaSetDevice")
        rows, cols = a.shape[-2:]
        if a.size > 2**31 - 1:
            raise RuntimeError("cuFFT 元素数超过 32 位计划上限")
        single = a.dtype.char in "efF"  # float16、float32、complex64
        src = np.ascontiguousarray(a, dtype=np.complex64 if single else np.complex128)
        out = np.empty_like(src)
        if not src.size:
            return out
        handle, work = self._plan(rows, cols, src.size // (rows*cols), single)
        offset = (src.nbytes + 255) & ~255
        if self.capacity < offset + work:
            self._release_buffer()
            _check(self.alloc(ct.byref(self.buffer), offset + work), "cudaMalloc")
            self.capacity = offset + work
        ptr = self.buffer.value
        if work:
            _check(self.set_work(handle, ptr + offset), "cufftSetWorkArea")
        _check(self.copy(ptr, src.ctypes.data, src.nbytes, 1), "cudaMemcpy H2D")
        execute = self.exec32 if single else self.exec64
        _check(execute(handle, ptr, ptr, 1 if inverse else -1), "cufftExec")
        _check(self.copy(out.ctypes.data, ptr, out.nbytes, 2), "cudaMemcpy D2H")
        if self.capacity > (512 << 20):
            self._release_buffer()
        if inverse:
            out *= 1.0 / (rows*cols)
        return out


_gpu_lock = Lock()
_gpu = None
_gpu_error = ""


def _disable_gpu(exc):
    global _gpu, _gpu_error
    _gpu_error = str(exc) or type(exc).__name__
    if _gpu is not None:
        _gpu.close()
        _gpu = None


def _get_gpu():
    global _gpu
    if _gpu is None and not _gpu_error:
        try:
            _gpu = _CuFFT()
            _gpu.probe()
        except (OSError, RuntimeError, AttributeError) as exc:
            _disable_gpu(exc)
    return _gpu


@atexit.register
def _shutdown():
    with _gpu_lock:
        if _gpu is not None:
            _gpu.close()


def _mode(c):
    mode = c.get("compute_backend", "auto")
    if mode not in ("cpu", "gpu", "auto"):
        raise ValueError("compute_backend 必须为 auto、cpu 或 gpu")
    return mode


def backend_status(c):
    """返回可序列化的后端状态。强制 CPU 时完全跳过 CUDA 探测。"""
    mode = _mode(c)
    active, device, reason, available = "cpu", "", "", None
    if mode != "cpu":
        with _gpu_lock:
            gpu = _get_gpu()
            available = gpu is not None
            reason = _gpu_error
            if available:
                active, device = "gpu", gpu.device
            elif mode == "gpu":
                active = "unavailable"
    return dict(requested=mode, backend=active, active=active, device=device,
                reason=reason, available=active != "unavailable", gpu_available=available)


def free_device_bytes():
    """读取当前成像设备的剩余显存。无 CUDA 时不为预算估计初始化新设备。"""
    with _gpu_lock:
        if _gpu is None:
            return None
        size = ct.c_size_t
        free, total = size(), size()
        try:
            query = _bind(_gpu.rt, "cudaMemGetInfo", ct.POINTER(size), ct.POINTER(size))
            if _gpu.select(0) or query(ct.byref(free), ct.byref(total)):
                return None
        except (AttributeError, OSError, ct.ArgumentError):
            return None
        return free.value if total.value and free.value <= total.value else None


def fft2(a, c, inverse=False):
    """末两轴的正/逆变换，逆变换除以平面面积，输入始终保留。"""
    mode = _mode(c)
    a = np.asarray(a)
    if a.ndim < 2 or 0 in a.shape[-2:]:
        raise ValueError("FFT 需要非空的末两轴")
    if a.dtype.kind not in "buifc":
        raise TypeError("FFT 输入必须为数值数组")
    if mode != "cpu":
        with _gpu_lock:
            gpu = _get_gpu()
            if gpu is not None:
                try:
                    return gpu.transform(a, inverse)
                except (RuntimeError, OSError) as exc:
                    _disable_gpu(exc)
            if mode == "gpu":
                raise RuntimeError(f"GPU 不可用：{_gpu_error}")
    return (fft.ifft2 if inverse else fft.fft2)(a)


def _snapshot(value):
    """用不可写的紧凑副本脱离原始数组，避免小切片留住整个掩模。"""
    if isinstance(value, tuple):
        return tuple(_snapshot(v) for v in value)
    if not isinstance(value, np.ndarray) or value.dtype.kind not in "buifc":
        raise TypeError("电磁响应须为数值 ndarray 或其元组")
    return np.ndarray(value.shape, dtype=value.dtype, buffer=value.tobytes())


def _view(value):
    # 调用方修改 shape/dtype 元数据也不会改变其他线程拿到的视图。
    if isinstance(value, tuple):
        return tuple(_view(v) for v in value)
    return value.view()


def _cost(value):
    if isinstance(value, (tuple, frozenset)):
        return sys.getsizeof(value) + sum(_cost(v) for v in value)
    if isinstance(value, np.ndarray):
        return sys.getsizeof(value) + sys.getsizeof(value.base)
    return sys.getsizeof(value)


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("电磁响应计算已取消")


def _wait_response(future, cancel):
    """仅轮询自己的取消状态。计算方取消时返回 None，交给调用方重新竞争。"""
    timeout = None if cancel is None else 0.05
    while True:
        try:
            # exception() 返回工厂抛出的 TimeoutError，只有等待超时才会抛出它。
            error = future.exception(timeout=timeout)
        except TimeoutError:
            _check_cancel(cancel)
            continue
        _check_cancel(cancel)
        if isinstance(error, InterruptedError):
            return None
        return future.result()


class _ResponseCache:
    """按字节淘汰，计算和等待都在锁外。清空后旧任务仍可返回，但不会重新入库。"""

    def __init__(self, max_bytes):
        self.max_bytes = max_bytes
        self.lock = Lock()
        self.entries = OrderedDict()
        self.pending = {}
        self.used = self.hits = self.misses = 0

    def clear(self):
        with self.lock:
            self.entries.clear()
            self.pending.clear()
            self.used = self.hits = self.misses = 0

    def info(self):
        with self.lock:
            return dict(entries=len(self.entries), bytes=self.used, max_bytes=self.max_bytes,
                        hits=self.hits, misses=self.misses)

    def get(self, key, factory, cancel=None):
        while True:
            _check_cancel(cancel)
            with self.lock:
                if key in self.entries:
                    self.hits += 1
                    self.entries.move_to_end(key)
                    return self.entries[key][0]
                job = self.pending.get(key)
                if job is None:
                    self.misses += 1
                    future = Future()
                    owner = self.pending[key] = (get_ident(), future)
                    break
                if job[0] == get_ident():
                    raise RuntimeError("不能递归计算同一响应")
                self.hits += 1
            value = _wait_response(job[1], cancel)
            if value is not None:
                return value

        try:
            value = factory()
            _check_cancel(cancel)
            value = _snapshot(value)
            # 键建议用物理参数元组和掩模摘要。另为映射、数组视图等预留开销。
            cost = _cost(key) + _cost(value) + 512
            with self.lock:
                if self.pending.get(key) is owner:
                    del self.pending[key]
                    if cost <= self.max_bytes:
                        while self.used + cost > self.max_bytes:
                            self.used -= self.entries.popitem(last=False)[1][1]
                        self.entries[key] = value, cost
                        self.used += cost
        except BaseException as exc:
            with self.lock:
                if self.pending.get(key) is owner:
                    del self.pending[key]
            future.set_exception(exc)
            raise
        future.set_result(value)
        return value


_responses = _ResponseCache(128 << 20)


def cached_response(key, factory, cancel=None):
    """按含源点及完整物理参数的可哈希键复用只读响应。

    cancel() 为真时仅中止本次调用。计算方取消后，其余调用可用自己的
    无参 factory 重试。长时间计算需在 factory 内自行检查取消。
    """
    return _view(_responses.get(key, factory, cancel))


def clear_response_cache():
    _responses.clear()


def response_cache_info():
    return _responses.info()
