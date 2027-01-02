"""离线验证官方更新源、分段版本号与安装包完整性。"""
import hashlib
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request
import json

from litho.core import updater as u


API = "https://api.github.com/repos/UndoneM/litho-desktop/releases"
WEB = "https://github.com/UndoneM/litho-desktop/releases"
PAYLOAD = b"test fixture, not executable"
SHA = hashlib.sha256(PAYLOAD).hexdigest()


def metadata(tag="v2.27"):
    asset = dict(name="LithoDesktop-Setup-x64.exe", state="uploaded", size=len(PAYLOAD),
                 digest="sha256:" + SHA, id=123, url=API + "/assets/123",
                 browser_download_url=f"{WEB}/download/{tag}/LithoDesktop-Setup-x64.exe")
    return dict(tag_name=tag, draft=False, prerelease=False, html_url=f"{WEB}/tag/{tag}",
                assets=[{"name": "source.zip"}, asset])


class Response(io.BytesIO):
    status = 200

    def __init__(self, data, **headers):
        super().__init__(data)
        self.headers = headers


class UpdateTests(unittest.TestCase):
    def setUp(self):
        self.release = u.parse_release(metadata())
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(u.tempfile, "tempdir", str(self.tmp)))
        self.opener = self.enterContext(patch.object(u, "build_opener")).return_value

    def test_version(self):
        key = u.version_key
        self.assertLess(key("v2.9"), key("V2.10"))
        self.assertLess(key("2.25.99"), key("2.26"))
        self.assertLess(key("2.26"), key("2.26.0.1"))
        self.assertLess(key("2.100"), key("3.0"))
        self.assertEqual(key("V2.26.0.0"), key("v2.26"))
        for invalid in (None, True, 2.26, "", "v2", "vv2.27", "2.-1", "2.27rc1", "2.27-beta",
                        "2.27\n", "2.27+dev", "2.27.0.0.0", "2.９", "2.27/../3.0", "9"*5000 + ".0"):
            with self.subTest(value=str(invalid)[:30]), self.assertRaises(u.UpdateError):
                key(invalid)
        with patch.object(u, "VERSION", "2.26"):
            for tag, newer in (("v2.25", False), ("2.26.0", False), ("V2.26.1", True)):
                self.assertEqual(u.parse_release(metadata(tag)).newer, newer)

    def test_requires_official_stable_release(self):
        for invalid in (None, [], {}, {"draft": True}, {"prerelease": True}, {"prerelease": 0},
                        {"draft": None}, {"html_url": WEB + "/tag/v2.28"}, {"assets": None},
                        {"assets": []}, {"assets": metadata()["assets"] * 2}, {"tag_name": "v2.28-rc"}):
            data = {**metadata(), **invalid} if invalid else invalid
            with self.subTest(data=invalid), self.assertRaises(u.UpdateError):
                u.parse_release(data)

    def test_requires_exact_asset_and_digest(self):
        for field, values in (
            ("id", [True, 0, "123", 456]),
            ("url", ["https://api.github.com/repos/other/repo/releases/assets/123", None]),
            ("browser_download_url", [WEB + "/download/v2.25/" + u.INSTALLER, "http://github.com",
                                      WEB + "/download/v2.27/" + u.INSTALLER + "?q=1"]),
            ("state", ["new", None]),
            ("name", ["another.exe", "../" + u.INSTALLER, "LithoDesktop-Windows-x64.zip"]),
            ("size", [None, False, -1, 0, "27", 2.5, 2**31 + 1]),
            ("digest", [None, "", SHA, "sha1:" + SHA, "sha256:" + "z"*64, "sha256:" + SHA[:-1]]),
        ):
            for value in values:
                data = metadata()
                data["assets"][1][field] = value
                with self.subTest(field=field, value=value), self.assertRaises(u.UpdateError):
                    u.parse_release(data)

    def test_redirect_boundary(self):
        handler = u._GitHubRedirect()
        asset = Request(API + "/assets/123")
        cdn = "https://release-assets.githubusercontent.com/github-production-release-asset/1/id?x=1"
        redirect = handler.redirect_request(asset, None, 302, "", {}, cdn)
        self.assertEqual(redirect.full_url, cdn)
        for req, url in ((Request(API + "/latest"), cdn), (redirect, cdn),
                         (asset, cdn.replace("https:", "http:")),
                         (asset, cdn.replace(".com/", ".com.example/")),
                         (asset, cdn.replace(".com/", ".com@other.org/")),
                         (asset, cdn.replace("github-production-release-asset", "unrelated")),
                         (asset, "file:///C:/temp/file.exe")):
            with self.subTest(url=url), self.assertRaises(u.UpdateError):
                handler.redirect_request(req, None, 302, "", {}, url)

    def test_official_requests_and_readback(self):
        self.opener.open.side_effect = [Response(json.dumps(metadata()).encode()),
                                        Response(PAYLOAD, **{"Content-Length": str(len(PAYLOAD))})]
        release = u.check_latest()
        self.assertEqual(release, self.release)
        progress = []
        path = u.download(release, lambda done, size: progress.append((done, size)))
        self.assertEqual(progress[-1], (len(PAYLOAD), len(PAYLOAD)))
        self.assertEqual(path.name, u.INSTALLER)
        self.assertEqual(list(path.parent.iterdir()), [path])
        self.assertEqual(path.read_bytes(), PAYLOAD)
        first, second = self.opener.open.call_args_list
        self.assertEqual(first.args[0].full_url, API + "/latest")
        self.assertEqual(second.args[0].full_url, API + "/assets/123")
        self.assertEqual(second.args[0].get_header("Accept"), "application/octet-stream")
        self.assertGreater(first.kwargs["timeout"], 0)
        with u.open_verified(path, release):
            if os.name == "nt":
                with self.assertRaises(PermissionError):
                    path.write_bytes(b"changed")
        path.write_bytes(b"x" * release.size)
        with self.assertRaisesRegex(u.UpdateError, "SHA-256"):
            u.open_verified(path, release)
        path.unlink()

    def test_connection_errors_and_invalid_responses(self):
        for code in (403, 429, 500):
            self.opener.open.side_effect = HTTPError(API, code, "error", {}, None)
            with self.assertRaises(u.UpdateError):
                u.check_latest()
        self.opener.open.side_effect = TimeoutError()
        with self.assertRaises(u.UpdateError):
            u.check_latest()
        self.opener.open.side_effect = None
        for raw in (b"not JSON", b"\x80", b" "*(u._MAX_JSON + 1)):
            self.opener.open.return_value = Response(raw)
            with self.assertRaises(u.UpdateError):
                u.check_latest()
        partial = Response(PAYLOAD)
        partial.status = 206
        self.opener.open.return_value = partial
        with self.assertRaises(u.UpdateError):
            u.download(self.release)
        self.assertTrue(partial.closed)
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_reject_and_clean_partial_download(self):
        for raw in (Response(PAYLOAD[:-1]), Response(PAYLOAD + b"!"), Response(b"x"*len(PAYLOAD)),
                    Response(PAYLOAD, **{"Content-Length": "1"})):
            self.opener.open.return_value = raw
            with self.assertRaises(u.UpdateError):
                u.download(self.release)
            self.assertTrue(raw.closed)
            self.assertEqual(list(self.tmp.iterdir()), [])

    def test_cancellation_and_timeout_cleanup(self):
        with self.assertRaises(u.Cancelled):
            u.check_latest(lambda: True)
        self.opener.open.assert_not_called()
        self.opener.open.return_value = Response(PAYLOAD)
        seen = []
        with patch.object(u, "_CHUNK", 4), self.assertRaises(u.Cancelled):
            u.download(self.release, lambda n, total: seen.append(n), lambda: bool(seen))
        self.assertEqual(seen, [4])
        self.opener.open.return_value = Response(PAYLOAD)
        with patch.object(Response, "read1", side_effect=TimeoutError()), self.assertRaises(u.UpdateError):
            u.download(self.release)
        self.assertEqual(list(self.tmp.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
