"""手动更新。仅使用官方 latest 和同一发布中的 Windows x64 安装包。"""
from dataclasses import dataclass
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from litho.core.version import VERSION


REPO = "UndoneM/litho-desktop"
_API = f"https://api.github.com/repos/{REPO}/releases"
_WEB = f"https://github.com/{REPO}/releases"
INSTALLER = "LithoDesktop-Setup-x64.exe"
_CHUNK = 256 * 1024
_MAX_JSON = 2 * 1024 * 1024


class UpdateError(Exception):
    """可以直接向用户显示的更新错误。"""


class Cancelled(UpdateError):
    def __init__(self):
        super().__init__("已取消。")


def version_key(value):
    """按整数分段比较，忽略可选的 v/V 和末尾补零，拒绝预发布及非数字后缀。"""
    if not isinstance(value, str) or not re.fullmatch(r"[vV]?[0-9]{1,9}(?:\.[0-9]{1,9}){1,3}", value):
        raise UpdateError("版本号格式无效，无法确认正式版。")
    parts = value.lstrip("vV").split(".")
    return tuple(map(int, parts)) + (0,) * (4 - len(parts))


@dataclass(frozen=True)
class Release:
    tag: str
    asset_id: int
    size: int
    sha256: str

    @property
    def newer(self):
        return version_key(self.tag) > version_key(VERSION)


def parse_release(data):
    if not isinstance(data, dict) or data.get("draft") is not False or data.get("prerelease") is not False:
        raise UpdateError("未找到已发布的正式版。")
    tag = data.get("tag_name")
    version_key(tag)
    if data.get("html_url") != f"{_WEB}/tag/{tag}":
        raise UpdateError("发布页与官方仓库或版本不符。")
    assets = data.get("assets")
    if not isinstance(assets, list):
        raise UpdateError("发布信息缺少安装包列表。")
    matches = [a for a in assets if isinstance(a, dict) and a.get("name") == INSTALLER]
    if len(matches) != 1 or matches[0].get("state") != "uploaded":
        raise UpdateError("未找到唯一且已上传的 Windows x64 安装包。")
    asset = matches[0]
    ident, size, digest = asset.get("id"), asset.get("size"), asset.get("digest")
    if (type(ident) is not int or ident <= 0 or asset.get("url") != f"{_API}/assets/{ident}"
            or asset.get("browser_download_url") != f"{_WEB}/download/{tag}/{INSTALLER}"):
        raise UpdateError("安装包地址与官方仓库或版本不符。")
    if (type(size) is not int or not 0 < size <= 2**31
            or not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-fA-F]{64}", digest)):
        raise UpdateError("官方安装包缺少有效的 SHA-256 或文件大小，无法安全下载。")
    return Release(tag, ident, size, digest[7:].lower())


class _GitHubRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # 禁止 latest 重定向。仅允许资产 API 一次跳转至 GitHub 的下载服务。
        url = urlsplit(newurl)
        if (not re.fullmatch(re.escape(_API) + r"/assets/[0-9]+", req.full_url)
                or url.scheme != "https" or url.netloc != "release-assets.githubusercontent.com"
                or not url.path.startswith("/github-production-release-asset/")):
            raise UpdateError("已拒绝非官方的下载跳转。")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url, accept):
    req = Request(url, headers={"User-Agent": "LithoDesktop-Updater", "Accept": accept})
    try:
        response = build_opener(_GitHubRedirect()).open(req, timeout=12)
    except HTTPError as exc:
        exc.close()
        if exc.code in (403, 429):
            raise UpdateError("GitHub 拒绝访问或请求过于频繁，请稍后重试。") from exc
        raise UpdateError(f"GitHub 请求失败（HTTP {exc.code}），请稍后重试。") from exc
    except (URLError, OSError, HTTPException, ValueError) as exc:
        raise UpdateError("无法安全连接 GitHub，请检查网络后重试。") from exc
    if response.status != 200:
        response.close()
        raise UpdateError("GitHub 未返回完整的响应。")
    return response


def _check(cancel):
    if cancel and cancel():
        raise Cancelled()


def _chunks(response, cancel):
    while True:
        _check(cancel)
        try:
            block = response.read1(_CHUNK)
        except (OSError, HTTPException) as exc:
            raise UpdateError("网络超时或连接中断，请重试。") from exc
        if not block:
            return
        yield block


def check_latest(cancel=None):
    _check(cancel)
    raw = bytearray()
    with _open(f"{_API}/latest", "application/vnd.github+json") as response:
        for block in _chunks(response, cancel):
            raw.extend(block)
            if len(raw) > _MAX_JSON:
                raise UpdateError("GitHub 发布信息过大。")
    _check(cancel)
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise UpdateError("无法解析 GitHub 发布信息，请稍后重试。") from exc
    return parse_release(data)


def _verify(stream, release, cancel):
    digest = hashlib.sha256()
    total = 0
    while True:
        _check(cancel)
        block = stream.read(_CHUNK)
        if not block:
            break
        total += len(block)
        if total > release.size:
            break
        digest.update(block)
    if total != release.size:
        raise UpdateError("安装包大小与官方记录不符，请重新下载。")
    if digest.hexdigest() != release.sha256:
        raise UpdateError("安装包 SHA-256 校验失败，请重新下载。")


def download(release, progress=None, cancel=None):
    """进度回调接收已写入字节数和总字节数。只在落盘校验成功后生成 .exe。"""
    _check(cancel)
    folder = Path(tempfile.mkdtemp(prefix="LithoDesktop-"))
    part = folder / (INSTALLER + ".part")
    target = folder / INSTALLER
    try:
        with _open(f"{_API}/assets/{release.asset_id}", "application/octet-stream") as response:
            length = response.headers.get("Content-Length")
            if length is not None and length != str(release.size):
                raise UpdateError("下载响应大小与官方记录不符。")
            total = 0
            with part.open("xb") as out:
                for block in _chunks(response, cancel):
                    total += len(block)
                    if total > release.size:
                        raise UpdateError("下载内容超过官方记录的大小。")
                    out.write(block)
                    if progress:
                        progress(total, release.size)
        with part.open("rb") as stream:
            _verify(stream, release, cancel)
        _check(cancel)
        return part.rename(target)
    except Exception:
        part.unlink(missing_ok=True)
        folder.rmdir()
        raise


def open_verified(path, release, cancel=None):
    """用户确认后复核。调用者须持有返回的只读文件直至启动完成，再关闭它。"""
    _check(cancel)
    if os.name == "nt":
        import _winapi
        import msvcrt

        # FILE_SHARE_READ，复核至创建进程期间禁止写入、删除和替换安装包。
        handle = _winapi.CreateFile(str(path), _winapi.GENERIC_READ, 1, 0, _winapi.OPEN_EXISTING, 0, 0)
        try:
            fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
        except OSError:
            _winapi.CloseHandle(handle)
            raise
        stream = open(fd, "rb")
    else:
        stream = path.open("rb")
    try:
        _verify(stream, release, cancel)
        return stream
    except Exception:
        stream.close()
        raise
