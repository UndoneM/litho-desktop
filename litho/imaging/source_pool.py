"""按源序消费的有界 RCWA 预取。光路、传播和进度回调始终在调用线程。"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from itertools import count, islice
import os
from threading import Event, local

import numpy as np

from . import rcwa

# 每次成像并行工作区的估算上限，至少允许原有串行解。缓存仍使用原有预算。
_WORK_BYTES = 1 << 30
MAX_GPU_LANES = 4
_worker = local()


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


def worker_count(c, mask, beams):
    """precision.validate_rcwa 已检查配置。手动并发度仍受源数和内存限制。"""
    requested = c.get("rcwa_workers", 0)
    if len(beams) < 2 or requested == 1:
        return 1
    gpu = c.get("compute_backend", "cpu") in ("gpu", "auto")
    if not requested:
        # 一维图形会消去不变轴。小规模求解以 Python 调度和膜系计算为主。
        if c.get("rcwa_order", 3) < 5 and c.get("compute_backend") != "gpu":
            return 1
        # 分行判断，避免只为调度就创建 n×n 临时布尔图。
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
        requested = min(8, cpus)
        if gpu and c.get("rcwa_eig") == "gpu":
            requested = min(requested, 2)
    if gpu:
        requested = min(requested, MAX_GPU_LANES)
    limit = _WORK_BYTES // _workspace(c, len(mask), beams)
    return max(1, min(int(requested), len(beams), limit))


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
