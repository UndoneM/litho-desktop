"""发布输入回归，在源码树运行，无需构建产物。"""
import json
import re
import unittest

import package_release as release
from litho.core import precision
from litho.core.version import VERSION
from litho.imaging.rcwa_tiles import tile_geometry


class ReleaseVersion(unittest.TestCase):
    def test_windows_paths(self):
        root = release.ROOT
        installer = (root / "installer.iss").read_text("utf-8-sig")
        fields = dict(re.findall(r'^#define (Product|Version) "([^"]+)"', installer, re.M))
        version = fields["Version"]
        product = fields["Product"]
        self.assertEqual(version, VERSION)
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
        self.assertIn(rf"DefaultDirName={{localappdata}}\Programs\LithoDesktop-{tag}", installer.splitlines())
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

    def test_upgrade_reuses_registered_installation(self):
        installer = (release.ROOT / "installer.iss").read_text("utf-8-sig")
        setup = installer.split("[Setup]", 1)[1].split("\n[", 1)[0].splitlines()
        # V2.25 和 V2.26 按当前用户以 64 位模式登记。升级须保留同一安装标识和模式。
        for field in ("AppId={{1EED47D0-101A-4B9E-8AE4-460EE471C321}",
                      "PrivilegesRequired=lowest", "ArchitecturesInstallIn64BitMode=x64compatible",
                      "UsePreviousAppDir=yes", "UsePreviousTasks=yes", "AlwaysShowDirOnReadyPage=yes"):
            with self.subTest(field=field):
                self.assertIn(field, setup)
        self.assertIn('Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked',
                      installer.splitlines())

    def test_upgrade_shortcuts(self):
        installer = (release.ROOT / "installer.iss").read_text("utf-8-sig")
        icons = installer.split("[Icons]", 1)[1].split("\n[", 1)[0]
        target = r'Filename: "{app}\{#ExeName}"; WorkingDir: "{app}"'
        self.assertCountEqual([line for line in icons.splitlines() if line.startswith("Name:")], [
            r'Name: "{userprograms}\{#Product}"; ' + target,
            r'Name: "{userdesktop}\{#Product}"; ' + target + "; Tasks: desktopicon",
        ])
        code = installer.split("[Code]", 1)[1]
        self.assertIn("if CurStep <> ssPostInstall then Exit;", code)
        self.assertCountEqual(re.findall(r"RemoveOldShortcut\(ExpandConstant\('([^']+)'\)\)", code), [
            r"{userprograms}\{#Product} V2.25.lnk",
            r"{userdesktop}\{#Product} V2.25.lnk",
            r"{userdesktop}\{#Product}.lnk",
        ])
        self.assertIn("if not WizardIsTaskSelected('desktopicon') then "
                      r"RemoveOldShortcut(ExpandConstant('{userdesktop}\{#Product}.lnk'));",
                      " ".join(code.split()))
        self.assertIn(r"if CompareText(Link.TargetPath, ExpandConstant('{app}\{#ExeName}')) = 0 then "
                      "if not DeleteFile(LinkPath)", " ".join(code.split()))
        self.assertNotRegex(installer, r'(?im)^Type:.*\{user(?:desktop|programs)\}')

    def test_window_titles(self):
        import main
        from litho.cad import reticle_cad

        title = f"{release.APP.name} V{VERSION}"
        self.assertEqual(main.APP_TITLE, title)
        self.assertEqual(reticle_cad.TITLE, f"{title}  ·  GDS 整版 CAD")
        source = (release.ROOT / "main.py").read_text("utf-8")
        self.assertEqual(source.count("setWindowTitle(APP_TITLE"), 2)

    def test_old_version_markers(self):
        for number in ("1.95", "1.96", "2.0", "2.1", "2.2", "2.21", "2.22", "2.23", "2.24", "2.25", "2.26"):
            for version in (f"V{number}", f"v{number}"):
                with self.subTest(version=version):
                    self.assertIsNotNone(release.OLD_VERSION.search(f"{release.APP.name} {version} · Windows"))
        for version in (f"V{VERSION}", "V2.260", "V2.26.1", "V2.26a", "XV2.26"):
            with self.subTest(version=version):
                self.assertIsNone(release.OLD_VERSION.search(version))

    def test_release_document_versions(self):
        for name in ("README.md", "THIRD_PARTY.md", "docs/HANDBOOK.md", "docs/ENGINEERING_GAPS.md",
                     "docs/RESEARCH_22.md", "docs/V2_MODELS.md", "docs/SCAN_API.md",
                     "CODE_SIGNING.md", "signing/README.md"):
            with self.subTest(file=name):
                lines = (release.ROOT / name).read_text("utf-8-sig").splitlines()
                header = "\n".join(lines[:3])
                self.assertIn(f"V{VERSION}", header)
                self.assertIsNone(release.OLD_VERSION.search(header))

    def test_distribution_names(self):
        root = release.ROOT
        installer = (root / "installer.iss").read_text("utf-8-sig").splitlines()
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
                    self.assertIn(f"ProductVersion).TrimEnd(' ') -cne '{VERSION}'", script)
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
        self.assertIn("(f'V{VERSION} 研究功能','docs/RESEARCH_22.md')", main)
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
            f"20 V{VERSION} 快速标量": (10, True),
            f"21 V{VERSION} 工程矢量": (10, True),
            f"22 V{VERSION} 高精度小窗口": (5, False),
            f"23 V{VERSION} RCWA 全域自适应": (10, True),
            f"24 V{VERSION} RCWA 重叠分区": (2, False),
            f"25 V{VERSION} RCWA 混合": (2, False),
        }
        self.assertLessEqual(expected.keys(), samples.keys())
        for name, c in samples.items():
            with self.subTest(name=name):
                self.assertEqual((c["rcwa_order"], c["rcwa_adaptive"]),
                                 expected.get(name, (10, True)))

    def test_rcwa_examples(self):
        from main import calculate

        samples = [json.loads(text) for dest, text in release.examples()
                   if f"V{VERSION} RCWA" in dest.stem]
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
