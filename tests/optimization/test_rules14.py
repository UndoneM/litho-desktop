"""V1.4 掩模规则。项目根目录运行 python -B -m unittest tests.optimization.test_rules14。"""
import unittest
from inspect import signature
from unittest.mock import patch

import numpy as np

import litho.optimization.mask_rules as mask_rules
import litho.optimization.optimize as optimize


class PixelRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not callable(getattr(mask_rules, "valid", None)):
            raise AssertionError("缺少 mask_rules.valid(main, bars, width, gap, bar)")

    def setUp(self):
        self.main = np.zeros((64, 64), dtype=bool)
        self.bars = np.zeros_like(self.main)

    def check_geometry(self, expected):
        # 沿两个方向检查同一图形，尺寸和净空均为整像素。
        for transpose in (False, True):
            with self.subTest(transpose=transpose):
                a, b = self.main.copy(), self.bars.copy()
                if transpose:
                    a, b = a.T, b.T
                self.assertEqual(bool(mask_rules.valid(a, b, 5, 4, 3)), expected)

    def test_minimum_width(self):
        for width in (4, 5, 6):
            with self.subTest(width=width):
                self.main.fill(False)
                self.main[12:52, 24:24+width] = True
                self.check_geometry(width >= 5)

    def test_gap_interior_and_periodic(self):
        for gap in (3, 4, 5):
            for shift in (0, -15):
                with self.subTest(gap=gap, shift=shift):
                    self.main.fill(False)
                    self.main[12:52, 8:14] = True
                    self.main[12:52, 14+gap:20+gap] = True
                    # 平移后两条线分处对边，跨周期净空仍为 gap。
                    self.main = np.roll(self.main, shift, axis=1)
                    self.check_geometry(gap >= 4)

    def test_independent_assist(self):
        self.main[10:54, 16:22] = True
        for width, gap, ok in ((3, 4, True), (2, 4, False), (3, 3, False),
                               (3, 0, False), (3, -1, False)):
            with self.subTest(width=width, gap=gap):
                self.bars.fill(False)
                x = 22+gap
                self.bars[16:48, x:x+width] = True
                self.check_geometry(ok)

    def test_assist_to_assist_gap(self):
        self.main[10:54, 12:18] = True
        for gap in (3, 4):
            with self.subTest(gap=gap):
                self.bars.fill(False)
                self.bars[16:48, 28:31] = True
                self.bars[16:48, 31+gap:34+gap] = True
                self.check_geometry(gap >= 4)

    def test_hammerhead_neck(self):
        self.main[8:14, 22:36] = True
        self.main[50:56, 22:36] = True
        self.main[14:50, 26:32] = True
        self.check_geometry(True)
        self.main[14:50, 30:32] = False
        self.check_geometry(False)


class StructuredCandidates(unittest.TestCase):
    def test_regular_heads_and_strict_rectangles(self):
        line = np.zeros((64, 64), dtype=bool)
        line[12:52, 28:36] = True
        for goal in (line, line.T):
            for mode in ("regular", "strict"):
                with self.subTest(mode=mode, vertical=goal is line):
                    trials = mask_rules.structured(goal.copy(), goal, np.zeros_like(goal),
                                                   np.s_[:, :], 2., 40., mode)
                    heads = 0
                    count = 0
                    for _, trial in trials:
                        count += 1
                        rows = (trial if goal is line else trial.T).sum(axis=1)
                        rows = rows[rows > 0]
                        if np.ptp(rows):
                            heads += 1
                            self.assertGreater(rows[0], rows[len(rows)//2])
                            np.testing.assert_array_equal(rows, rows[::-1])
                    self.assertGreater(count, 0)
                    self.assertEqual(heads > 0, mode == "regular")


class OptimizerRules(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((128, 128))
        self.mask[30:98, 59:69] = 1
        self.cfg = dict(n=128, size=256, mag=4, source="point", rounds=1,
                        opc_on=True, sraf_on=True, mask_min_width=40,
                        mask_min_gap=32, mask_min_bar=20)

    def optimize(self, **changes):
        log = []
        result = optimize.run(dict(self.cfg, **changes), self.mask.copy(),
                              lambda _, msg: log.append(msg), None)
        return result, log

    def test_default_regular(self):
        default, _ = self.optimize()
        regular, _ = self.optimize(mask_rule="regular")
        for key in ("mask", "sraf"):
            np.testing.assert_array_equal(default[key], regular[key])
        self.assertEqual(default["history"], regular["history"])

    def test_strict_excludes_heads(self):
        _, log = self.optimize(mask_rule="regular")
        strict, strict_log = self.optimize(mask_rule="strict")
        self.assertTrue(any("锤头" in msg for msg in log))
        self.assertFalse(any("锤头" in msg for msg in strict_log))
        self.assertGreater(strict["after"]["tested"] + strict["history"][1]["tested"], 0)

    def test_constrained_outputs(self):
        for mode in ("regular", "strict"):
            result, _ = self.optimize(mask_rule=mode)
            bars = result["sraf"]
            main = (result["mask"] >= .5) & ~bars
            self.assertTrue(mask_rules.valid(main, bars, 5, 4, 3))

    def test_mask_nm_to_pixels(self):
        # 晶圆侧 2 nm/像素，掩模侧分别为 8 和 6 nm/像素，最小值向上取整。
        self.assertTrue(callable(getattr(mask_rules, "valid", None)), "缺少 mask_rules.valid")
        validate = mask_rules.valid
        params = signature(validate)
        owner = optimize if getattr(optimize, "valid", None) is validate else mask_rules
        for mode in ("regular", "strict"):
            for mag, pixels in ((4, (5, 4, 3)), (3, (7, 6, 4))):
                with self.subTest(mode=mode, mag=mag):
                    with patch.object(owner, "valid", wraps=validate) as valid:
                        self.optimize(mask_rule=mode, mag=mag)
                    self.assertTrue(valid.called)
                    for call in valid.call_args_list:
                        args = params.bind(*call.args, **call.kwargs)
                        sizes = args.args[2:]
                        self.assertEqual(sizes, pixels)
                        for value in sizes:
                            self.assertIsInstance(value, (int, np.integer))

    def test_free_accepts_unrestricted_opc(self):
        result, _ = self.optimize(mask_rule="free", sraf_on=False,
                                  mask_min_width=160)
        self.assertTrue(result["after"]["accepted"])
        self.assertFalse(np.array_equal(result["mask"], self.mask))


if __name__ == "__main__":
    unittest.main()
