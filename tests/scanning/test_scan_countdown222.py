"""按落盘定频指令的场号和阶段，独立复核每一拍的扫描标识计数器。"""
import csv
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from litho.scanning import stage_sampling
from tests._paths import TMP
from tests.scanning.test_stage_path import _plan


_COUNTDOWN = "扫描标识计数器"


class ScanCountdown222(unittest.TestCase):
    def _check_csv(self, plan, hz):
        root = TMP / "v222"
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as temp:
            path = Path(temp) / "双台指令.csv"
            stage_sampling.write_commands(path, plan, hz)
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames[-3:], ["frequency_hz", _COUNTDOWN, "类型"])
                self.assertEqual(reader.fieldnames.count(_COUNTDOWN), 1)
                rows = list(reader)

        # 先数全场实际扫描拍，再按文件顺序逐拍扣减，不按场长或分块长度推算。
        counts = Counter((int(r["field_id"]), r["phase"]) for r in rows)
        seen = Counter()
        for tick, row in enumerate(rows):
            field, phase = int(row["field_id"]), row["phase"]
            self.assertNotIn(None, row)
            self.assertIsNotNone(row["类型"])
            self.assertEqual(row["sample_id"], str(tick))
            self.assertAlmostEqual(float(row["time_ms"]), tick * 1000 / hz, delta=1e-11)
            self.assertEqual(row["frequency_hz"], str(hz))
            n = counts[field, "scan"]
            expected = {"transfer": 0, "settle": n, "scan": n - seen[field]}[phase]
            self.assertEqual(row[_COUNTDOWN], str(expected), f"第 {field} 场 {phase}，拍号 {tick}")
            if phase == "scan":
                seen[field] += 1
        return rows, counts

    def test_clipped_reverse_scan_across_blocks(self):
        # 正扫 80 ms，反扫裁边后 61 ms。非整拍的起止时刻使两场不能统一向上取整。
        plan = _plan(centers=[[-13, 133.5], [13, 143]], pre=.75, speed=500., wait=55.)
        rows, counts = self._check_csv(plan, 40007)
        self.assertGreater(counts[2, "transfer"], 2048)
        self.assertGreater(counts[1, "scan"], counts[2, "scan"])
        for field, sign in ((1, 1), (2, -1)):
            self.assertGreater(counts[field, "settle"], 2048)
            self.assertGreater(counts[field, "scan"], 2048)
            y = [float(r["Y_ws_mm"]) for r in rows
                 if int(r["field_id"]) == field and r["phase"] == "scan"]
            self.assertGreater(sign * (y[-1] - y[0]), 0.)

    def test_zero_wait_exact_block_join(self):
        # 80 ms × 25.6 kHz 恰好一块。共用端点归下一场转场，不能再给首场多算一拍。
        plan = _plan(centers=[[-26, 0], [0, 0]], pre=.75, speed=500., wait=0.)
        rows, counts = self._check_csv(plan, 25600)
        self.assertEqual(counts[1, "scan"], 2048)
        self.assertEqual(counts[1, "settle"] + counts[2, "settle"], 0)
        self.assertGreater(counts[2, "scan"], 0)
        self.assertEqual([(r["field_id"], r["phase"], r[_COUNTDOWN]) for r in rows[2047:2049]],
                         [("1", "scan", "1"), ("2", "transfer", "0")])

    def test_zero_wait_exact_and_fractional_end(self):
        # 从第 0 拍开始。全片终点恰好落拍时计入末场，略早于该拍时不补点。
        for pre, n in ((.75, 81), (.75 - 1e-9, 80)):
            with self.subTest(pre=pre):
                plan = _plan(centers=[[0, 0]], pre=pre, speed=500., wait=0.)
                _, counts = self._check_csv(plan, 1000)
                self.assertEqual(counts, {(1, "scan"): n})

    def test_short_field_without_scan_ticks(self):
        # 首场扫描在 3～6 ms，夹在 0 和 10 ms 两拍之间。首拍稳定段不能借用下一场的计数。
        plan = _plan(centers=[[0, 165.5], [0, 0]], speed=500., wait=3.,
                     pre=0., post=0., sag=0., slit=.5)
        _, counts = self._check_csv(plan, 100)
        self.assertEqual(counts[1, "settle"], 1)
        self.assertEqual(counts[1, "scan"], 0)
        self.assertGreater(counts[2, "scan"], 0)


if __name__ == "__main__":
    unittest.main()
