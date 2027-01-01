"""共享文件系统协议。要求跨主机文件锁、目录一致性和同目录原子发布。"""
from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
from uuid import uuid4

if os.name == "nt":
    import msvcrt
else:
    import fcntl


@contextmanager
def claim(root, number):
    """非阻塞。Windows/SMB 每块锁一个字节，文件无需实际扩展。

    锁从复查结果一直持有到发布。永不删除锁文件，操作系统在句柄关闭
    或进程退出后释放锁。POSIX 用独立文件的 flock 兼容同进程多线程。
    """
    path = root / "batch.lock"
    if os.name != "nt":
        path = path.with_name(f".lock-{number}")
    with path.open("a+b", buffering=0) as handle:
        try:
            if os.name == "nt":
                handle.seek(number)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            yield False
        else:
            yield True


@contextmanager
def publish(path):
    """只发布已关闭的完整文件。即使连接中断丢锁，迟到的写入也不能覆盖。"""
    path = Path(path)
    temp = path.with_name(f".{uuid4().hex}.tmp")
    try:
        with temp.open("xb") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        if os.name == "nt":
            os.rename(temp, path)  # Windows rename 拒绝已存在的目标
        else:
            os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save_json(path, obj):
    with publish(path) as stream:
        stream.write(json.dumps(obj, ensure_ascii=False, allow_nan=False,
                                indent=2).encode("utf-8"))


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))
