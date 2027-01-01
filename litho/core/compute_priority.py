"""给界面和系统保留 CPU 调度余量，不调整进程或主线程优先级。"""
from contextlib import contextmanager
import ctypes as ct
import os
import threading


def cpu_budget():
    """按进程可用逻辑处理器留出约四分之一，至少允许一项计算。"""
    cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    return max(1, cpus * 3 // 4)


@contextmanager
def compute_priority():
    """在后台线程内临时使用 Windows BELOW_NORMAL，已有更低优先级则保留。"""
    restore = None
    if os.name == "nt" and threading.current_thread() is not threading.main_thread():
        try:
            kernel = ct.windll.kernel32
            # GetCurrentThread 返回伪句柄，只在本线程使用，无需关闭。
            current = kernel["GetCurrentThread"]
            current.restype = ct.c_void_p
            handle = ct.c_void_p(current())
            previous = kernel.GetThreadPriority(handle)
            if 0 <= previous < 0x7fffffff and kernel.SetThreadPriority(handle, -1):
                restore = previous
        except (AttributeError, OSError):
            pass
    try:
        yield
    finally:
        if restore is not None:
            kernel.SetThreadPriority(handle, restore)
