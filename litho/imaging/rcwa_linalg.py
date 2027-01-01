"""稠密模态求解后端。GPU 的一般复数特征求解单独探测与验证。"""
from contextlib import contextmanager
from contextvars import ContextVar
from threading import BoundedSemaphore

from scipy import linalg

# 仅记录本次求解实际运行的算子。任务并发、嵌套和取消时互不串用。
_trace = ContextVar("rcwa_ops", default=None)
# Windows 发行包中的 SciPy OpenBLAS 支持 24 个并发线程。独立照明点可有更多，
# 只在进入 CPU 稠密运算时限流，给界面以外的其他数值任务保留余量。
_blas_slots = BoundedSemaphore(20)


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
        from .rcwa_cpu import eig
        with _blas_slots:
            return eig(a)

    @staticmethod
    def solve(a, b):
        with _blas_slots:
            return linalg.solve(a, b, assume_a="gen")

    @staticmethod
    def gemm(a, b):
        with _blas_slots:
            return linalg.blas.zgemm(1., a, b)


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
    if mode == "gpu" or (mode == "auto" and (dim >= 512 or choice == "gpu")):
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
