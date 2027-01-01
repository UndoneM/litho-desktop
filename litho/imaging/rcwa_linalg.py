"""稠密模态求解后端。仅在需要时加载 CUDA，CPU 处理一般复数特征问题。"""
from contextlib import contextmanager
from contextvars import ContextVar

from scipy import linalg

# 仅记录本次求解实际运行的算子。任务并发、嵌套和取消时互不串用。
_trace = ContextVar("rcwa_ops", default=None)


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
        return linalg.eig(a, overwrite_a=True)

    @staticmethod
    def solve(a, b):
        return linalg.solve(a, b, assume_a="gen")

    @staticmethod
    def gemm(a, b):
        return linalg.blas.zgemm(1., a, b)


class _Accelerated(_CPU):
    name = "GPU 矩阵乘与 LU + CPU 特征分解"

    def __init__(self, backend):
        self.solve = backend.solve
        self.gemm = backend.gemm


def run_backend(c, dim, operation):
    """自动模式下小矩阵在 CPU 上算，GPU 失败后从原始介电矩阵重新开始。"""
    mode = c.get("compute_backend", "cpu")
    if mode not in ("auto", "cpu", "gpu"):
        raise ValueError("未知的 RCWA 计算后端")
    trace = _trace.get()
    label = _CPU.name
    if mode == "gpu" or (mode == "auto" and dim >= 512):
        try:
            from .rcwa_cuda import get_backend
            out = operation(_Accelerated(get_backend()))
        except InterruptedError:
            raise
        except (RuntimeError, OSError, AttributeError) as exc:
            if mode == "gpu":
                raise RuntimeError(f"RCWA 无法使用指定的 GPU，{exc}") from exc
            label = f"CPU（CUDA 回退，{str(exc)[:140]}）"
        else:
            if trace is not None:
                trace.add(_Accelerated.name)
            return out
    result = operation(_CPU)
    if trace is not None:
        trace.add(label)
    return result
