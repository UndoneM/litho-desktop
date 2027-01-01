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
        self.assertEqual(version, "2.1")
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

    def test_required_docs(self):
        spec = (release.ROOT / "LithoDesktop.spec").read_text("utf-8")
        for name in ("docs/ENGINEERING_GAPS.md", "docs/RCWA_21.md"):
            self.assertIn(name, release.HELP)
            self.assertIn(name, spec)
            src = release.ROOT / name
            self.assertEqual(set(release.document_copies([src])), {
                (src, release.APP / name), (src, release.APP / "_internal" / name),
            })

    def test_rcwa_examples(self):
        from main import calculate

        samples = [json.loads(text) for dest, text in release.examples()
                   if "V2.1 RCWA" in dest.stem]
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
