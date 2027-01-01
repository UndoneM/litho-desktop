"""按需安装 RCWA 的 CUDA 13.4.1 私有运行库，仅使用 Python 标准库。

示例：python -B tools/install_rcwa_cuda.py --install D:\\LithoCUDA\\13.4.1
下载约 852 MB。选用当前用户信任、其他用户不可写的新目录。
不修改 PATH 或系统 Toolkit。重启应用后生效，LITHO_CUDA_EIG_PATH 优先。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from urllib.request import urlopen
import zipfile


_BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"
_MANIFEST = "redistrib_13.4.1.json"
_MANIFEST_SHA256 = "e24677584a7161a69f370271fc638b252a0e77e48bdf5fccf1862bae028c08d5"
_COMPONENTS = {
    "cuda_cudart": ("cudart64_13.dll",),
    "libcublas": ("cublas64_13.dll", "cublasLt64_13.dll"),
    "libcusolver": ("cusolver64_12.dll",),
    "libcusparse": ("cusparse64_12.dll",),
}


def _download(relative, dest, expected, size):
    digest = hashlib.sha256()
    with urlopen(_BASE + relative, timeout=120) as response, dest.open("xb") as out:
        while chunk := response.read(1024 * 1024):
            if out.tell() + len(chunk) > size:
                raise RuntimeError(f"{relative} 超出预期大小")
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != expected:
        raise RuntimeError(f"{relative} SHA-256 校验失败")


def _prepare(work, package):
    dll_dir = package / "bin" / "x64"
    dll_dir.mkdir(parents=True)
    manifest = package / _MANIFEST
    _download(_MANIFEST, manifest, _MANIFEST_SHA256, 1024 * 1024)
    data = json.loads(manifest.read_bytes())
    for component, names in _COMPONENTS.items():
        entry = data[component]["windows-x86_64"]
        relative = entry["relative_path"]
        archive = work / Path(relative).name
        print(f"正在下载并校验 {component}（{entry['size']} 字节）", flush=True)
        _download(relative, archive, entry["sha256"], int(entry["size"]))
        # 只读取固定的成员名，输出路径不由压缩包决定。
        files = {"LICENSE": package / f"{component}-LICENSE.txt"}
        files.update({f"bin/x64/{name}": dll_dir / name for name in names})
        with zipfile.ZipFile(archive) as z:
            for member, output in files.items():
                with z.open(f"{archive.stem}/{member}") as src, output.open("xb") as dest:
                    shutil.copyfileobj(src, dest, length=1024 * 1024)
        archive.unlink()


def _config_path():
    local = Path(os.environ.get("LOCALAPPDATA", ""))
    if not local.is_absolute() or str(local).startswith("\\\\"):
        raise RuntimeError("需要本机 LOCALAPPDATA 绝对路径")
    return local / "LithoDesktop" / "rcwa_cuda_path.txt"


def _configure(root):
    config = _config_path()
    config.parent.mkdir(parents=True, exist_ok=True)
    # 同目录替换，运行中的程序不会读到只写了一半的路径。
    with tempfile.TemporaryDirectory(dir=config.parent) as tmp:
        new = Path(tmp) / config.name
        new.write_text(str(root) + "\n", encoding="utf-8")
        new.replace(config)
    return config


def install(root):
    if sys.platform != "win32" or sys.maxsize <= 2**32:
        raise RuntimeError("需要 64 位 Windows")
    if not root.is_absolute() or str(root).startswith("\\\\") or ".." in root.parts:
        raise RuntimeError("请指定本地绝对路径")
    if root.exists():
        raise RuntimeError(f"目录已存在，请另选新目录以免覆盖已有文件。{root}")
    _config_path()
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".rcwa-") as tmp:
        work = Path(tmp)
        package = work / "package"
        _prepare(work, package)
        # Windows 可能在写入 DLL 后短暂占用文件，仍保持整目录原子改名。
        for delay in (0.1, 0.3, 0.6, 1.0, None):
            try:
                package.rename(root)
                break
            except PermissionError:
                if delay is None or root.exists():
                    raise
                time.sleep(delay)
    print(f"已安装到 {root}")
    print(f"已更新 {_configure(root)}，请重启应用。")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--install", type=Path, metavar="DIR",
                        help="从 NVIDIA 下载并校验，安装到指定新目录并更新当前用户的路径配置")
    args = parser.parse_args(argv)
    if args.install is None:
        parser.print_help()
        return 0
    try:
        install(args.install)
    except (OSError, RuntimeError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        print(f"安装失败，{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
