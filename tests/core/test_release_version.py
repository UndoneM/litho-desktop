"""发布输入回归，在源码树运行，无需构建产物。"""
import json
import re
import unittest

import package_release as release
from litho.core import precision
from litho.imaging.rcwa_tiles import tile_geometry


class ReleaseVersion(unittest.TestCase):
    def test_windows_paths(self):
        root = release.ROOT
        installer = (root / "installer.iss").read_text("utf-8-sig")
        fields = dict(re.findall(r'^#define (Product|Version) "([^"]+)"', installer, re.M))
        version = fields["Version"]
        product = fields["Product"]
        self.assertEqual(version, "2.25")
        self.assertEqual(product, "计算光刻研究工具")
        self.assertIn("AppVersion={#Version}", installer.splitlines())
        self.assertIn("VersionInfoVersion={#Version}.0.0", installer.splitlines())
        self.assertIn("VersionInfoProductName={#Product}", installer.splitlines())
        self.assertIn('#define ExeName Product + ".exe"', installer.splitlines())
        # 签名脚本用同样的规则从 installer.iss 推导目录名。
        tag = "v" + version.replace(".", "").ljust(3, "0")
        self.assertEqual(release.APP, root / f"dist-{tag}" / product)
        self.assertEqual(release.WORK, root / "tmp" / tag)
        self.assertEqual(release.licenses.WORK, release.WORK / "build/work/LithoDesktop")
        self.assertEqual(release.OUTPUT, root.parent / f"{product}-{version}")
        self.assertIn(f"dist-{tag}", installer)
        self.assertIn(f"LithoDesktop-{tag}", installer)
        for name, folder in (
            ("build.ps1", "build"),
            ("build-installer.ps1", "installer"),
            ("scripts/build-preview.ps1", "native"),
            ("LithoDesktop.spec", "native"),
            ("signing/stage.ps1", "signing-input"),
            ("signing/check_verifier.py", "signing-input"),
            (".github/workflows/windows-sign.yml", "signing-input"),
        ):
            with self.subTest(file=name):
                script = (root / name).read_text("utf-8-sig").replace("\\", "/")
                self.assertIn(f"tmp/{tag}/{folder}", script)
                self.assertEqual(set(re.findall(r"(?:tmp/|dist-)(v[0-9]+)", script)), {tag})

    def test_window_titles(self):
        title = f"{release.APP.name} V2.25"
        main = (release.ROOT / "main.py").read_text("utf-8")
        self.assertEqual(main.count(f"setWindowTitle('{title}"), 2)
        cad = (release.ROOT / "litho/cad/reticle_cad.py").read_text("utf-8")
        self.assertIn(f'TITLE = "{title}  ·  GDS 整版 CAD"', cad)

    def test_old_version_markers(self):
        for version in ("V1.96", "V2.0", "V2.1", "V2.2", "V2.21", "v2.21", "V2.22", "v2.22", "V2.23", "v2.23", "V2.24", "v2.24"):
            with self.subTest(version=version):
                self.assertIsNotNone(release.OLD_VERSION.search(f"{release.APP.name} {version} · Windows"))
        for version in ("V2.25", "V2.240", "V2.24.1", "V2.24a", "XV2.24"):
            with self.subTest(version=version):
                self.assertIsNone(release.OLD_VERSION.search(version))

    def test_distribution_names(self):
        root = release.ROOT
        installer = (root / "installer.iss").read_text("utf-8-sig").splitlines()
        self.assertIn("AppId={{1EED47D0-101A-4B9E-8AE4-460EE471C321}", installer)
        self.assertIn(r"OutputDir=..\{#Product}-{#Version}", installer)
        self.assertIn("OutputBaseFilename=LithoDesktop-Setup-x64", installer)
        setup = "LithoDesktop-Setup-x64.exe"
        self.assertEqual(release.ARCHIVE, release.OUTPUT / "LithoDesktop-Windows-x64.zip")
        exe = release.APP.name + ".exe"
        for name in ("build.ps1", "build-installer.ps1"):
            with self.subTest(file=name):
                script = (root / name).read_text("utf-8-sig").replace("\\", "/")
                self.assertIn((release.APP / exe).relative_to(root).as_posix(), script)
                if name == "build-installer.ps1":
                    self.assertIn("ProductVersion).TrimEnd(' ') -cne '2.25'", script)
                    self.assertIn(f"../{release.OUTPUT.name}/{setup}", script)
        for name in ("signing/stage.ps1", "signing/accept-signed.ps1"):
            with self.subTest(file=name):
                script = (root / name).read_text("utf-8-sig")
                self.assertIn(f"$product = '{release.APP.name}'", script)
                self.assertIn(setup, script)
        self.assertIn(release.ARCHIVE.name, (root / "signing/stage.ps1").read_text("utf-8-sig"))
        self.assertIn(exe, (root / "signing/check_verifier.py").read_text("utf-8"))

    def test_required_docs(self):
        spec = (release.ROOT / "LithoDesktop.spec").read_text("utf-8")
        main = (release.ROOT / "main.py").read_text("utf-8")
        self.assertIn("('使用说明','README.md')", main)
        self.assertIn("('V2.25 研究功能','docs/RESEARCH_22.md')", main)
        for name in ("README.md", "docs/ENGINEERING_GAPS.md", "docs/RCWA_21.md", "docs/RESEARCH_22.md"):
            self.assertIn(name, release.HELP)
            self.assertIn(name, spec)
            src = release.ROOT / name
            self.assertEqual(set(release.document_copies([src])), {
                (src, release.APP / name), (src, release.APP / "_internal" / name),
            })

    def test_example_orders(self):
        samples = {dest.stem: json.loads(text) for dest, text in release.examples()}
        expected = {
            "20 V2.25 快速标量": (10, True),
            "21 V2.25 工程矢量": (10, True),
            "22 V2.25 高精度小窗口": (5, False),
            "23 V2.25 RCWA 全域自适应": (10, True),
            "24 V2.25 RCWA 重叠分区": (2, False),
            "25 V2.25 RCWA 混合": (2, False),
        }
        self.assertLessEqual(expected.keys(), samples.keys())
        for name, c in samples.items():
            with self.subTest(name=name):
                self.assertEqual((c["rcwa_order"], c["rcwa_adaptive"]),
                                 expected.get(name, (10, True)))

    def test_rcwa_examples(self):
        from main import calculate

        samples = [json.loads(text) for dest, text in release.examples()
                   if "V2.25 RCWA" in dest.stem]
        self.assertCountEqual([c["rcwa_method"] for c in samples], ["full", "tiles", "hybrid"])
        for c in samples:
            with self.subTest(method=c["rcwa_method"]):
                self.assertTrue(c["em_on"])
                self.assertEqual(c["compute_backend"], "cpu")
                self.assertEqual((c["n"], c["source"]), (128, "point"))
                self.assertEqual(c["rcwa_adaptive"], c["rcwa_method"] == "full")
                self.assertLessEqual(precision.required_order(c), c["rcwa_order"])
                if c["rcwa_method"] != "full":
                    side, margin, across = tile_geometry(c, c["n"])
                    self.assertGreater(across, 1)
                    self.assertGreater(margin, 0)
                    self.assertLessEqual(side * c["size"] / c["n"], c["rcwa_tile_nm"])
                if c["rcwa_method"] == "hybrid":
                    self.assertTrue(0 < c["rcwa_fraction"] < 1)
                result = calculate(c, "single", lambda *_: None, lambda: False)["result"]
                images = result["images"]
                self.assertEqual(images.shape, (1, c["n"], c["n"]))
                self.assertGreater(images.max(), images.min())
