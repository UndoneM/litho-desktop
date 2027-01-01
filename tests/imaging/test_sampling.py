"""采样预检的解析算例与实际光学引擎边界对照。"""
import unittest
from copy import deepcopy

import numpy as np

import litho.core.config as config
import litho.imaging.layout as layout
from litho.imaging.optics import Optics
from litho.imaging.sampling import diagnostics


class Sampling(unittest.TestCase):
    def report(self, **c):
        result = diagnostics(c)
        self.assertIsInstance(result, list)
        self.assertTrue(all(isinstance(row, str) and row for row in result))
        return "\n".join(result)

    def test_default_and_immutable(self):
        c = config.defaults()
        before = deepcopy(c)
        report = self.report(**c)
        self.assertEqual(c, before)
        for item in ("像素间距 1 nm", "最小留白 9 nm", "9 个焦面共 4.5 MiB",
                     "实际 48 个方向", "需 24 MiB"):
            self.assertIn(item, report)

    def test_strict_nyquist(self):
        for n in (31, 32, 33):
            c = dict(n=n, size=160, na=.5, wavelength=10, source="point",
                     pattern="V", mag=8)
            report = self.report(**c)
            self.assertIn("至少 n=33", report)
            self.assertIn("0.1 nm⁻¹", report)
            mask = np.ones((n, n))
            if n <= 32:
                self.assertIn("混叠", report)
                with self.assertRaises(ValueError):
                    Optics(c, mask)
            else:
                self.assertNotIn("混叠", report)
                Optics(c, mask)

    def test_cd_gap_and_count(self):
        c = dict(n=128, size=256, cd=4, gap=1, pattern="H")
        report = self.report(**c)
        self.assertIn("CD 4 nm 对应 2 像素", report)
        self.assertIn("n ≥ 512", report)
        self.assertIn("间隙 1 nm 对应 0.5 像素", report)
        self.assertIn("可能漏绘", report)
        self.assertNotIn("间隙", self.report(**c, count=1))

    def test_memory_actual_sources(self):
        report = self.report(n=1024, focus_span=0, focus_steps=301, scan_count=23,
                             source="custom", source_points=[[0,0,0], [.5,0,1]])
        self.assertIn("1 个焦面共 8 MiB", report)
        self.assertIn("实际 1 个方向", report)
        self.assertIn("需 8 MiB", report)

    def test_custom_geometry(self):
        shapes = [[-113, 0, 10, 5, "ellipse"],
                  {"points": [[0, 125], [10, 12], [0, 0]]}]
        report = self.report(pattern="custom", layout=shapes)
        self.assertIn("最小留白 3 nm", report)
        self.assertIn("图元短边 5 nm", report)
        self.assertIn("触边", self.report(pattern="custom", layout=[[123, 0, 10, 3]]))
        self.assertIn("裁切", self.report(pattern="custom", layout=[[124, 0, 10, 3]]))
        self.assertIn("为空", self.report(pattern="custom"))

    def test_ink_original_extent(self):
        bits = np.zeros((8, 8), bool)
        bits[0, 2] = True
        report = self.report(pattern="custom", layout={"ink": layout.pack_ink(bits, 320)})
        self.assertIn("最小留白 -32 nm", report)

    def test_gaussian_switches(self):
        c = dict(pattern="dot", count=1, cd=20, jitter=50, flare_on=False)
        self.assertIn("留白偏小", self.report(**c))
        self.assertIn("达到参考尺度", self.report(**c, jitter_on=False))
        self.assertIn("留白偏小", self.report(**(c | dict(jitter_on=False, flare_on=True))))

    def test_oversize_preserves_sampling(self):
        report = self.report(pattern="H", size=64, cd=1, n=128)
        self.assertIn("CD 1 nm 对应 2 像素", report)
        self.assertIn("最小留白 -23 nm", report)
        self.assertIn("越界", report)

    def test_bad_inputs(self):
        for c in (dict(n=0), dict(size=np.nan), dict(na=2), dict(wavelength=0)):
            self.assertIn("请检查", self.report(**c))
        self.assertIn("超限", self.report(size=64))
        self.assertIn("光源配置异常", self.report(source="custom"))
        self.assertIn("格式错误", self.report(pattern="custom", layout={"ink": {}}))


if __name__ == "__main__":
    unittest.main()
