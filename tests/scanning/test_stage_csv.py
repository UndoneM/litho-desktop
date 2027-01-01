"""从落盘长表还原匀速段，与规划的逐点双台指令和名义位置独立核对。"""
import codecs
import csv
from math import ceil
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from litho.scanning import scan, stage_csv
from tests._paths import temporary_directory


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header, *rows = csv.reader(stream)
    return header, rows


class StageCSV(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 第二场被晶圆边缘截短且反扫。非零场心、非默认倍率和不对称缓冲可检出坐标混用。
        cls.plan = scan.run(dict(mag=5., scan12c=dict(
            extent="custom", centers=[[26, 33], [-26, 142]], route="alternate",
            pre=4.25, post=2.75, speed=485., segment_mm=4., share_z=31., surface="poly")))

    def setUp(self):
        temp = temporary_directory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "双台系数.csv"

    def test_restore_commands_from_csv(self):
        plan = self.plan
        progress = []
        stage_csv.write_coefficients(self.path, plan, lambda v, msg: progress.append(v))
        self.assertEqual((progress[0], progress[-1]), (0., 1.))
        self.assertEqual(progress, sorted(progress))
        self.assertTrue(self.path.read_bytes().startswith(codecs.BOM_UTF8))
        header, rows = read_table(self.path)
        self.assertEqual(header, "field_id segment_id stage axis unit y_start_mm y_end_mm "
                         "t_start_ms t_end_ms c0 c1 c2 c3 c4 c5 c6 1/n".split())
        counts = [ceil(abs(f.exit-f.entry)/4.) for f in plan["fields"]]
        self.assertEqual(list(map(len, plan["curves"])), counts)
        self.assertGreater(counts[0], 10)
        self.assertGreater(counts[0], counts[1])
        self.assertEqual(len(rows), sum(counts)*12)
        axes = list(zip("X Y Z P R Yaw".split(), "mm mm nm µrad µrad µrad".split()))
        offset = 0
        for i, field in enumerate(plan["fields"]):
            n = counts[i]
            t, y, z = plan["trajectory"][i][:, :3].T
            ws, wp, wr, rs, rp, rr = plan["stage_commands"][i].T
            zero = np.zeros_like(t)
            expected = np.column_stack((zero+field.x, field.y+y, ws, wp, wr, zero,
                                        zero, 5*y, rs, rp, rr, zero))
            self.assertGreater(abs(z).max(), 0.)
            self.assertFalse(np.allclose(ws, z))
            self.assertFalse(np.allclose(rs, z))
            covered = np.zeros(len(t), bool)
            for j in range(n):
                block = rows[offset:offset+12]
                offset += 12
                self.assertEqual([row[:5] for row in block],
                                 [[str(i+1), str(j+1), stage, axis, unit]
                                  for stage in ("WS", "RS") for axis, unit in axes])
                data = np.asarray([row[5:] for row in block], float)
                assert_array_equal(data[:, -1], 1/n)
                y0, y1, t0, t1 = data[0, :4]
                assert_array_equal(data[:, :4], np.tile([y0, y1, t0, t1], (12, 1)))
                self.assertGreater(t1, t0)
                self.assertGreater((y1-y0) * (1 if i == 0 else -1), 0)
                u = np.array([j, j+1])/n
                assert_allclose([y0, y1], field.entry+(field.exit-field.entry)*u,
                                atol=1e-13, rtol=0)
                assert_allclose([t0, t1], field.start+field.duration*u, atol=1e-12, rtol=0)

                # 用文件段界计算 τ，覆盖缓冲、段内点及公共端点，不调用轨迹求值函数。
                use = (t >= t0-1e-11) & (t <= t1+1e-11)
                covered |= use
                tau = (y[use]-y0)/(y1-y0)
                self.assertTrue(np.any((tau > .01) & (tau < .99)))
                assert_allclose(tau, (t[use]-t0)/(t1-t0), atol=1e-12, rtol=0)
                assert_allclose((j+tau)*data[0, -1], (t[use]-field.start)/field.duration,
                                atol=1e-13, rtol=0)
                q = np.vander(tau, 7, increasing=True) @ data[:, 4:11].T
                assert_allclose(q, expected[use], atol=1e-10, rtol=1e-12)
                # 折回晶圆侧应恢复合成平面，绘图的 -Z 会破坏该关系。
                plane = np.column_stack((q[:, 8]/25-q[:, 2], q[:, 4]-q[:, 10]/5,
                                         q[:, 9]/5-q[:, 3]))
                assert_allclose(plane, plan["trajectory"][i][use, 2:], atol=1e-10, rtol=1e-12)
            self.assertTrue(covered.all())

    def test_unloaded_stage_keeps_nominal_motion(self):
        # 关闭任一台的补偿时，该台仍有名义行程。即使合成面非零，Z、P、R 也应全零。
        for share, stage in ((0., "RS"), (100., "WS")):
            with self.subTest(share=share):
                plan = scan.run(dict(scan12c=dict(
                    extent="single", share_z=share, surface="poly", datum="zero")))
                self.assertTrue(plan["curves"][0].any())
                stage_csv.write_coefficients(self.path, plan)
                _, rows = read_table(self.path)
                idle = [row for row in rows if row[2] == stage]
                dy = [float(row[10]) for row in idle if row[3] == "Y"]
                self.assertEqual(len(dy), len(plan["curves"][0]))
                self.assertTrue(all(v > 0 for v in dy))
                rest = [row[9:16] for row in idle if row[3] in ("Z", "P", "R", "Yaw")]
                self.assertEqual(len(rest), 4*len(plan["curves"][0]))
                assert_array_equal(np.asarray(rest, float), 0.)

    def test_exact_float_round_trip_and_variable_segment_count(self):
        # 独立给定各阶、各轴不同的双精度数，避免零系数掩盖转置或截断。
        rng = np.random.default_rng(11)
        blocks = [rng.normal(size=(n, 7, 12)) * np.logspace(-20, 8, 7)[:, None]
                  for n in (13, 1)]
        plan = dict(self.plan, curves=[np.zeros((len(b), 7, 3)) for b in blocks])
        with patch.object(stage_csv, "stage_coefficients", side_effect=blocks):
            stage_csv.write_coefficients(self.path, plan)
        _, rows = read_table(self.path)
        for i, b in enumerate(blocks, 1):
            group = [row for row in rows if int(row[0]) == i]
            self.assertEqual(len(group), 12*len(b))
            assert_array_equal([int(row[1]) for row in group], np.repeat(np.arange(1, len(b)+1), 12))
            assert_array_equal([float(row[-1]) for row in group], 1/len(b))
            assert_array_equal(np.asarray([row[9:16] for row in group], float),
                               b.transpose(0, 2, 1).reshape(-1, 7))

    def test_cancel_or_invalid_coefficients_preserve_destination(self):
        self.path.write_bytes(b"original")
        progress = []
        with self.assertRaises(InterruptedError):
            stage_csv.write_coefficients(self.path, self.plan, lambda v, msg: progress.append(v),
                                         lambda: bool(progress) and progress[-1] > 0)
        self.assertEqual(self.path.read_bytes(), b"original")
        n = len(self.plan["curves"][0])
        for bad in (np.zeros((n-1, 7, 12)), np.full((n, 7, 12), np.nan)):
            with patch.object(stage_csv, "stage_coefficients", return_value=bad):
                with self.assertRaises(ValueError):
                    stage_csv.write_coefficients(self.path, self.plan)
            self.assertEqual(self.path.read_bytes(), b"original")
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])


if __name__ == "__main__":
    unittest.main()
