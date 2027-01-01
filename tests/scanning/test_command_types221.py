"""与独立端点 Hermite 解对照，不把负方向扫描误判成减速。"""
import csv
from pathlib import Path
import unittest

import numpy as np
from scipy.interpolate import BPoly

from litho.scanning import scan, stage_sampling
from tests._paths import temporary_directory
from tests.scanning.test_stage_path import _plan


class CommandTypes(unittest.TestCase):
    def test_transfer_with_reversal_or_same_direction(self):
        for route in ("dp", "up", "alternate"):
            plan = _plan(route=route)
            for i in (1, 2):
                prev, f = plan["fields"][i-1:i+1]
                v = plan["settings"]["speed"]/1000
                controls = ([prev.y+prev.exit, prev.sign*v, 0., 0., 0.],
                            [f.y+f.settle, f.sign*v, 0., 0., 0.])
                y = BPoly.from_derivatives([0., f.transfer], controls)
                t = np.linspace(0.001, 0.999, 374)*f.transfer
                expected = np.where(y(t, 1)*y(t, 2) < 0, 1, 2)
                labels = stage_sampling.command_types(plan, i, "transfer", t+prev.end)
                np.testing.assert_array_equal(labels, expected)
                self.assertEqual(set(labels), {1, 2})
                for phase, code in (("scan", 0), ("settle", 3)):
                    np.testing.assert_array_equal(
                        stage_sampling.command_types(plan, i, phase, t), code)

    def test_symmetric_turn_at_exact_midpoint(self):
        # 前一场 +Y 到达出口，下一场反向进入同高的入口。中点换向归加速。
        plan = _plan(centers=[[0, 0], [26, 0]], wait=0., pre=1., post=1.)
        a, b = plan["fields"]
        t = a.end + b.transfer*np.array([0., .2, .4999, .5, .5001, .8, 1.])
        codes = stage_sampling.command_types(plan, 1, "transfer", t)
        np.testing.assert_array_equal(codes, [1, 1, 1, 2, 2, 2, 2])

    def test_clock_independent_and_export_only(self):
        plan = _plan(command_hz=12000)
        c = dict(mag=5., scan12c=plan["settings"] | {"command_hz": 48000})
        self.assertEqual(scan._signature(c, scan.options(c)), plan["_signature"])
        self.assertIs(scan.run(c, grid="exposure", planned=plan)["planning"], plan)
        with temporary_directory() as temp:
            p = Path(temp) / "commands.csv"
            def load(hz):
                count = stage_sampling.write_commands(p, plan, hz)
                with p.open(encoding="utf-8-sig") as f:
                    data = csv.DictReader(f)
                    self.assertEqual(data.fieldnames[-1], "类型")
                    rows = list(data)
                self.assertEqual(len(rows), count)
                self.assertEqual(set(d["类型"] for d in rows), {"0", "1", "2", "3"})
                for d in rows:
                    self.assertEqual(int(d["frequency_hz"]), hz or 12000)
                    self.assertEqual(d["类型"] == "0", d["phase"] == "scan")
                    self.assertEqual(d["类型"] == "3", d["phase"] == "settle")
                for i in range(len(plan["fields"])):
                    block = [d for d in rows if int(d["field_id"]) == i+1]
                    n = sum(d["phase"] == "scan" for d in block)
                    for d in block:
                        self.assertEqual(int(d["扫描标识计数器"]), 0 if d["phase"] == "transfer" else n)
                        n -= d["phase"] == "scan"
                    self.assertEqual(n, 0)
                return rows
            low, high = load(None), load(24000)
            for a, b in zip(low, high[::2], strict=True):
                for k in a:
                    # 频率翻倍，剩余扫描拍数也随之变化。逐表核对计数，再比对同一时刻的物理指令。
                    if k not in ("sample_id", "frequency_hz", "扫描标识计数器"):
                        self.assertEqual(a[k], b[k], k)
