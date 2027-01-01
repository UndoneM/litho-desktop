"""按源序消费的有界 RCWA 预取。光路、传播和进度回调始终在调用线程。"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
import ctypes as ct
from itertools import count, islice
import os
from threading import Condition, Event, local

import numpy as np

from litho.core import precision
from . import compute_backend, rcwa

# 进程内共享上限。按设备空闲量进一步收紧，至少保留一条原有串行路径。
_WORK_BYTES = 12 << 30
MAX_GPU_LANES = precision.MAX_RCWA_WORKERS
_worker = local()
_condition = Condition()
_reserved = 0


def _host_available():
    """Windows 物理可用量与可提交量取小值，取不到时保留旧预算。"""
    if os.name == "nt":
        class MemoryStatus(ct.Structure):
            _fields_ = [("length", ct.c_uint32), ("load", ct.c_uint32)] + [
                (k, ct.c_uint64) for k in ("phys", "free", "page", "commit", "virt", "address", "ext")]
        state = MemoryStatus()
        state.length = ct.sizeof(state)
        try:
            if ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(state)):
                return min(state.free, state.commit)
        except (OSError, AttributeError):
            pass
    elif hasattr(os, "sysconf"):
        try:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError):
            pass
    return 3 << 30


@contextmanager
def reserve_source(cost, cancel):
    """仅真正求解时取得预算。命中缓存或等待另一任务的相同响应时不占份额。"""
    global _reserved
    charge = min(cost, _WORK_BYTES)
    while True:
        rcwa._check(cancel)
        with _condition:
            if not _reserved or _reserved + charge <= _WORK_BYTES:
                _reserved += charge
                break
            _condition.wait(.05)
    try:
        rcwa._check(cancel)
        yield
    finally:
        with _condition:
            _reserved -= charge
            _condition.notify_all()


def gpu_lane():
    """0 为串行调用。多源线程在一次计算中固定使用同一组独立 CUDA 句柄。"""
    return getattr(_worker, "lane", 0)


def _init_worker(numbers):
    # 只在专用线程池内设置。不同计算可能复用同一编号，后端在对应流内互斥。
    _worker.lane = next(numbers) % MAX_GPU_LANES + 1


def _workspace(c, n, beams):
    """按自适应上限估算。计入模态/边界矩阵、LAPACK 副本和像素 FFT。"""
    side = 2*int(c.get("rcwa_order", 3)) + 1
    dim = 2*side**2
    dense = 10*16*dim**2 + (4 << 20)
    if c.get("rcwa_method", "full") == "full":
        return dense + 40*n*n

    from litho.core.precision import required_orders
    from .rcwa_tiles import tile_geometry
    patch, _, count = tile_geometry(c, n)
    width = 2*max(1, int(required_orders(c, beams).max())) + 1
    # 全域行谱、输出快照、每行局部模态、重复块和 FFT 行带。
    return (dense + 40*patch**2 + 4*n*n + 24*count**2
            + 64*(n*width + 2*width**2 + count*patch*side + 256*side**2)
            + (64 << 20))


def worker_plan(c, mask, beams):
    """返回本次并行数上限、单源预计工作区字节数和调度说明。"""
    choice = c.get("rcwa_workers", precision.DEFAULT_RCWA_WORKERS)
    requested = choice
    gpu = c.get("compute_backend", "cpu") in ("gpu", "auto")
    h = int(c.get("rcwa_order", 3))
    dim = 2*(2*h+1)**2
    use_eig = gpu and (c.get("rcwa_eig") == "gpu" or
                       (c.get("rcwa_eig", "auto") == "auto" and dim >= 1024))
    use_gpu = gpu and (c.get("compute_backend") == "gpu" or dim >= 512 or use_eig)
    if not choice:
        requested = _automatic(c, mask, use_gpu, use_eig) if len(beams)>1 else 1
    # 二维最高阶复矩阵的保守预算。CPU 含卷积、分解临时量；GPU 另计页锁定区和句柄。
    cost = _workspace(c, len(mask), beams)
    matrix = 16*dim**2
    if use_gpu:
        cost += min(96 << 20, 4*matrix) + (min(128 << 20, 3*matrix) if use_eig else 0)
    host_budget = min(_WORK_BYTES, _host_available()//3)
    limits = [("有效光源", len(beams)), ("内存预算", host_budget//cost)]
    if use_gpu:
        free = compute_backend.free_device_bytes()
        device_budget = free*3//5 if free is not None else 1 << 30
        device_cost = (64 << 20) + 6*matrix
        if use_eig:
            device_cost += (96 << 20) + 6*matrix
        limits.append(("显存预算" if free is not None else "显存未知，保守预算",
                       device_budget//device_cost))
    workers = max(1, min(requested, *(n for _, n in limits)))
    text = f"请求 {choice}" if choice else f"自动选择 {requested}"
    if workers < requested:
        text += " · " + "、".join(name for name,n in limits if max(1,n)==workers) + "限制"
    return workers, cost, f"{text} · 有效光源 {len(beams)} · 并行上限 {workers}"


def _automatic(c, mask, gpu, use_eig):
    if c.get("rcwa_order", 3) < 5 and not gpu:
        return 1
    # 一维线栅或常量掩模的自动策略。手动模式仍允许用户指定并行数。
    rows = max(1, (1 << 20)//len(mask))
    invariant_x = invariant_y = True
    for start in range(0, len(mask), rows):
        block = mask[start:start+rows]
        invariant_x = invariant_x and np.all(block == block[:, :1])
        invariant_y = invariant_y and np.all(block == mask[:1])
        if not (invariant_x or invariant_y):
            break
    else:
        return 1
    cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    return min(cpus, 8 if not gpu or use_eig else precision.DEFAULT_RCWA_WORKERS)


def worker_count(c, mask, beams):
    return worker_plan(c, mask, beams)[0]


@contextmanager
def prefetch(indices, workers, solve, cancel):
    """仅保留一窗 future。按 indices 顺序调用 take，异常也按该顺序传播。"""
    indices = iter(indices)
    first = list(islice(indices, workers))
    if len(first) < 2:
        yield lambda index: solve(index, cancel)
        return

    stopped = Event()
    pending = deque()
    # 与 rcwa.solve 共享引用计数，避免不同线程分别恢复进程级 OpenBLAS 设置。
    with rcwa._single_thread(), ThreadPoolExecutor(
            max_workers=len(first), thread_name_prefix="rcwa-source",
            initializer=_init_worker, initargs=(count(),)) as pool:
        def submit(index):
            pending.append((index, pool.submit(solve, index, stopped.is_set)))

        def take(index):
            expected, future = pending.popleft()
            if expected != index:
                raise RuntimeError("RCWA 预取与光路顺序不符")
            # cancel 可能包含界面心跳，只能由调用线程轮询。wait 不会吞掉求解器的 TimeoutError。
            if cancel is not None:
                while not future.done():
                    rcwa._check(cancel)
                    wait((future,), timeout=.05)
            rcwa._check(cancel)
            result = future.result()
            # 后面的源已失败时，仍先交付前序结果，但不再追加工作。
            if not any(f.done() and f.exception() is not None for _, f in pending):
                nxt = next(indices, None)
                if nxt is not None:
                    submit(nxt)
            return result

        try:
            rcwa._check(cancel)
            for index in first:
                submit(index)
            yield take
        finally:
            stopped.set()
            for _, future in pending:
                future.cancel()
