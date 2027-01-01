"""稠密模态求解后端。GPU 的一般复数特征求解单独探测与验证。"""
from contextlib import contextmanager
from contextvars import ContextVar
from threading import BoundedSemaphore

from litho.core.compute_priority import cpu_budget
from . import rcwa_cpu

# 仅记录本次求解实际运行的算子。任务并发、嵌套和取消时互不串用。
_trace = ContextVar("rcwa_ops", default=None)
# 发行包两套 OpenBLAS 各支持 24 个并发线程。还要给其他数值任务留余量。
_blas_slots = BoundedSemaphore(min(20, cpu_budget()))
_cancel = ContextVar("rcwa_source_cancel", default=None)


@contextmanager
def source_context(cancel):
    token = _cancel.set(cancel)
    try:
        with rcwa_cpu.numpy_single_thread():
            yield
    finally:
        _cancel.reset(token)


@contextmanager
def _blas_slot():
    # 等待中的源被取消后，不能再排队进入耗时且无法中断的原生调用。
    cancel = _cancel.get()
    while not _blas_slots.acquire(timeout=.05):
        if cancel is not None and cancel():
            raise InterruptedError("RCWA 计算已取消")
    try:
        if cancel is not None and cancel():
            raise InterruptedError("RCWA 计算已取消")
        yield
    finally:
        _blas_slots.release()


@contextmanager
def capture_backends():
    labels = set()
    token = _trace.set(labels)
    try:
        yield labels
    finally:
        _trace.reset(token)


class _CPU:
    name = "CPU"

    @staticmethod
    def eig(a):
        # PQ 含损耗，不能换成仅适用于 Hermitian 矩阵的 eigh。
        with _blas_slot():
            return rcwa_cpu.eig(a)

    @staticmethod
    def solve(a, b):
        with _blas_slot():
            return rcwa_cpu.solve(a, b)

    @staticmethod
    def gemm(a, b):
        with _blas_slot():
            return rcwa_cpu.gemm(a, b)


class _Accelerated(_CPU):
    name = "GPU 矩阵乘与 LU + CPU 特征分解"

    def __init__(self, backend, choice="auto"):
        self.solve = backend.solve
        self.gemm = backend.gemm
        self.choice = choice

    def eig(self, a):
        if self.choice == "gpu" or (self.choice == "auto" and len(a) >= 1024):
            from . import rcwa_eig
            try:
                # 混合求解内部的 A @ V 用单线程 NumPy。GPU 流本身不占 SciPy 名额。
                with rcwa_cpu.numpy_single_thread():
                    pair = rcwa_eig.get_backend().eig(a)
            except InterruptedError:
                raise
            except (RuntimeError, AttributeError, OSError) as exc:
                if self.choice == "gpu":
                    raise RuntimeError(f"强制 GPU 特征分解失败，{exc}") from exc
                self.name += f"（Xgeev 回退，{str(exc)[:100]}）"
            else:
                self.name = "GPU 矩阵乘与 LU + cuSOLVER Xgeev 混合特征分解"
                return pair
        return _CPU.eig(a)


def uses_gpu(c, dim):
    """按实际模态维度选择后端。调度器用最高阶估计，自动回退另受 CPU 算子限制。"""
    mode = c.get("compute_backend", "cpu")
    return mode == "gpu" or (mode == "auto" and (dim >= 512 or c.get("rcwa_eig") == "gpu"))


def run_backend(c, dim, operation):
    """自动模式下小矩阵在 CPU 上算，GPU 失败后从原始介电矩阵重新开始。"""
    mode = c.get("compute_backend", "cpu")
    if mode not in ("auto", "cpu", "gpu"):
        raise ValueError("未知的 RCWA 计算后端")
    trace = _trace.get()
    label = _CPU.name
    choice = c.get("rcwa_eig", "auto")
    if choice not in ("auto", "cpu", "gpu"):
        raise ValueError("未知的特征分解后端")
    if uses_gpu(c, dim):
        try:
            from .rcwa_cuda import get_backend
            backend = _Accelerated(get_backend(), choice)
            out = operation(backend)
        except InterruptedError:
            raise
        except (RuntimeError, OSError, AttributeError) as exc:
            if mode == "gpu" or choice == "gpu":
                raise RuntimeError(f"RCWA 无法使用指定的 GPU，{exc}") from exc
            label = f"CPU（CUDA 回退，{str(exc)[:140]}）"
        else:
            if trace is not None:
                trace.add(backend.name)
            return out
    result = operation(_CPU)
    if trace is not None:
        trace.add(label)
    return result
