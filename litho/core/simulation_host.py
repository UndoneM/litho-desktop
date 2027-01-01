"""计算进程复用光学缓存。只在工作线程调用 run，不经磁盘中转数值结果。"""
import atexit
import multiprocessing as mp
import os
import pickle
import threading
import time
import traceback

_CHUNK = 2 << 20
_lock = threading.Lock()
_host = None


def should_isolate(config, *, scanning=False):
    """重型光学任务隔离计算。轻量计算继续使用原工作线程。"""
    return (bool(config.get("em_on")) or config.get("n", 0) >= 1024 or
            (scanning and config.get("scan12c", {}).get("extent","96") != "single"))


def _send(conn, value):
    # 协议 5 的连续数值数组分块直接从原缓冲区发送，避免把整套焦面复制成 bytes。
    buffers = []

    def extract(buffer):
        view = buffer.raw()
        if view.nbytes < 65536:
            return True
        buffers.append(view)
        return False

    meta = pickle.dumps(value, protocol=5, buffer_callback=extract)
    parts = [memoryview(meta), *buffers]
    conn.send(("packet", [len(part) for part in parts]))
    for part in parts:
        for offset in range(0, len(part), _CHUNK):
            conn.send_bytes(part, offset, min(_CHUNK, len(part)-offset))


def _receive(conn, sizes):
    # 仅反序列化本进程通过私有 Pipe 启动的子进程消息，绝不接受文件或网络数据。
    import numpy as np
    parts = []
    for size in sizes:
        # np.empty 避免在 UI 所在的解释器内长时间持锁清零整套光强栈。
        part = memoryview(np.empty(size, dtype=np.uint8))
        for offset in range(0, size, _CHUNK):
            if conn.recv_bytes_into(part, offset) != min(_CHUNK, size-offset):
                raise EOFError("计算进程的数组传输不完整")
        parts.append(part)
    return pickle.loads(parts[0], buffers=parts[1:])


def _serve(conn, stopped):
    # 独立进程的线程均低于桌面前台。仅改变自己的优先级，无需绑定内核。
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)  # BELOW_NORMAL_PRIORITY_CLASS
    def progress(f, message):
        if stopped.is_set():
            raise InterruptedError
        conn.send(("progress", (float(f), str(message))))

    with conn:
        while True:
            try:
                kind, sizes = conn.recv()
                if kind != "packet":
                    return
                try:
                    operation, args = _receive(conn, sizes)
                    try:
                        result = operation(*args, progress=progress, cancel=stopped.is_set)
                        if stopped.is_set():
                            raise InterruptedError
                        _send(conn, result)
                    finally:
                        # 空闲进程只保留求解器自身的有界缓存。
                        args = result = None
                except InterruptedError:
                    conn.send(("cancelled", None))
                except Exception:
                    conn.send(("error", traceback.format_exc()))
            except (EOFError, OSError):
                return


def _start():
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    stopped = ctx.Event()
    proc = ctx.Process(target=_serve, args=(child, stopped), name="LithoSolver", daemon=True)
    try:
        proc.start()
    except BaseException:
        parent.close()
        raise
    finally:
        child.close()
    return proc, parent, stopped


def _discard():
    global _host
    if _host is not None:
        proc, conn, _ = _host
        _host = None
        conn.close()
        proc.join(.3)
        if proc.is_alive():
            proc.terminate()
            proc.join(2.)
        if not proc.is_alive():
            proc.close()


def shutdown():
    with _lock:
        _discard()


atexit.register(shutdown)


def run(operation, args, progress, cancel):
    """后台线程串行提交。完成后复用子进程，取消或意外中断不会交付残缺结果。"""
    global _host
    while not _lock.acquire(timeout=.05):
        if cancel():
            raise InterruptedError
    try:
        if cancel():
            raise InterruptedError
        if _host is None or not _host[0].is_alive():
            _discard()
            _host = _start()
        proc, conn, stopped = _host
        stopped.clear()
        cancel_at = None
        try:
            _send(conn, (operation, args))
            while True:
                if cancel():
                    if cancel_at is None:
                        stopped.set()
                        cancel_at = time.monotonic()
                    elif time.monotonic()-cancel_at >= 2.:
                        # 长时间阻塞在本机算子里时只回收无文件写入的求解进程。
                        raise InterruptedError
                if not conn.poll(.04):
                    if not proc.is_alive():
                        raise EOFError
                    continue
                kind, data = conn.recv()
                if kind == "progress":
                    if cancel_at is None:
                        progress(*data)
                elif kind == "packet":
                    value = _receive(conn, data)
                    break
                elif kind in ("error", "cancelled"):
                    break
                else:
                    raise EOFError
        except (EOFError, BrokenPipeError, OSError) as exc:
            _discard()
            if cancel():
                raise InterruptedError from exc
            raise RuntimeError("后台求解进程通信中断。请检查可用内存，重试时将自动重建进程。") from exc
        except BaseException:
            _discard()
            raise
        if kind == "cancelled" or cancel():
            raise InterruptedError
        if kind == "error":
            raise RuntimeError(data)
        return value
    finally:
        _lock.release()
