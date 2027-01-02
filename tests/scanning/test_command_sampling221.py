"""V2.21 全片定频指令。按绝对时钟验归属，从系数 CSV 独立还原双台位置。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.interpolate import BPoly

from litho.scanning import stage_csv, stage_path, stage_sampling
from tests._paths import TMP
from tests.scanning.test_stage_csv import read_table
from tests.scanning.test_stage_edges22 import curved_fields
from tests.scanning.test_stage_path import _plan, _power


_HEADER = ("sample_id time_ms field_id phase segment_id tau "
           "X_ws_mm Y_ws_mm z_ws_nm P_ws_urad R_ws_urad Yaw_ws_urad "
           "X_rs_mm Y_rs_mm z_rs_nm P_rs_urad R_rs_urad Yaw_rs_urad frequency_hz 扫描标识计数器 类型").split()


class CommandSampling221(unittest.TestCase):
    def setUp(self):
        root = TMP / "v228"
        root.mkdir(parents=True, exist_ok=True)
        temp = TemporaryDirectory(dir=root)
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "双台指令.csv"

    def _export(self, plan, hz):
        progress = []
        stage_sampling.write_commands(self.path, plan, hz, lambda v, msg: progress.append(v))
        self.assertEqual((progress[0], progress[-1]), (0., 1.))
        self.assertEqual(progress, sorted(progress))
        header, rows = read_table(self.path)
        self.assertEqual(header, _HEADER)
        n = stage_sampling.sample_count(plan, hz)
        data = np.asarray(rows, dtype=object)
        self.assertEqual(data.shape, (n, len(header)))
        assert_array_equal(data[:, 0].astype(int), np.arange(n))
        freq = header.index("frequency_hz")
        assert_array_equal(data[:, freq].astype(int), hz)
        t = np.arange(n) * 1000 / hz
        self.assertLessEqual(t[-1], np.nextafter(plan["total"], np.inf))
        self.assertGreater(n * 1000 / hz, plan["total"])
        assert_allclose(data[:, 1].astype(float), t, rtol=0, atol=1e-11)
        values = data[:, header.index("X_ws_mm"):freq].astype(float)
        self.assertTrue(np.isfinite(values).all())

        # 公共端点取右侧阶段，只有全片终点留在最后一场。短阶段可以没有采样。
        fields = plan["fields"]
        index = np.searchsorted([f.end for f in fields[:-1]], t, side="right")
        start = np.array([f.start for f in fields])[index]
        phase = np.where(t >= start, "scan",
                         np.where(t >= start-plan["settings"]["wait"], "settle", "transfer"))
        assert_array_equal(data[:, 2].astype(int), index+1)
        assert_array_equal(data[:, 3], phase)
        assert_array_equal(data[phase != "scan", 4:6], "")
        self._check_scans(plan, t, index, phase, data, values)
        return t, values

    def _check_scans(self, plan, t, index, phase, data, values):
        # 只用另一份落盘长表的段界、升幂系数和全片时钟，不拿指令表的 τ 作真值。
        path = self.path.with_name("系数.csv")
        stage_csv.write_coefficients(path, plan)
        _, rows = read_table(path)
        for i in range(len(plan["fields"])):
            use = (index == i) & (phase == "scan")
            block = np.array([r[7:16] for r in rows if int(r[0]) == i+1], float).reshape(-1, 12, 9)
            j = np.searchsorted(block[:, 0, 0], t[use], side="right") - 1
            start, end = block[j, 0, :2].T
            tau = (t[use]-start)/(end-start)
            assert_array_equal(data[use, 4].astype(int), j+1)
            assert_allclose(data[use, 5].astype(float), tau, atol=1e-11, rtol=0)
            q = np.einsum("ij,ikj->ik", np.vander(tau, 7, increasing=True), block[j, :, 2:])
            assert_allclose(values[use], q, atol=1e-8, rtol=0)

    def test_nonintegral_clock_reverse_scan_and_limits(self):
        plan, _ = curved_fields(smooth=1.5, z_limit=500.)
        t, q = self._export(plan, 7919)
        self.assertLess(t[-1], plan["total"])
        reverse = plan["fields"][1]
        y = q[(t >= reverse.start) & (t < reverse.end), 7]
        self.assertGreater(len(y), 1)
        self.assertTrue(np.all(np.diff(y) < 0))
        # 包括第 4 场前受限的长转场，Z 按倍率平方，P、R 按一次方折回。
        ws, rs = q[:, 2:5], q[:, 8:11] / [25., 5., 5.]
        assert_allclose(ws/.63, -rs/.37, atol=1e-8, rtol=0)
        self.assertTrue(np.all(abs(rs-ws) <= np.array([500., 1e4, 1e4])+1e-8))
        assert_array_equal(q[:, [5, 6, 11]], 0.)

    def _check_settles(self, plan, t, q):
        wait = plan["settings"]["wait"]
        for i, field in enumerate(plan["fields"]):
            step = field.duration / len(plan["curves"][i])
            entry = _power(stage_path.stage_coefficients(plan, i)[0], 0., step)
            # 从入口向前倒推，九次曲线后五个控制点重复第五点，Y 始终匀速。
            back = entry * (-1.)**np.arange(5)[:, None]
            ref = BPoly.from_derivatives([0., step], [back, np.zeros_like(back)])
            ref.c[5:] = ref.c[4]
            use = (t >= field.start-wait) & (t < field.start)
            dt = field.start-t[use]
            expected = ref(np.minimum(dt, step))
            expected[:, [1, 7]] = entry[0, [1, 7]] - dt[:, None]*entry[1, [1, 7]]
            assert_allclose(q[use], expected, atol=1e-9, rtol=0)

    def test_exact_joins_and_final_tick(self):
        for wait in (0., 3., 20.):
            with self.subTest(wait=wait):
                # 仅固定路由耗时。扫描 80 ms、每段 16 ms，转场两端恰好落拍。
                with patch("litho.scanning.scan._linker", return_value=lambda *args: 128.):
                    plan = _plan(centers=[[-26, 0], [0, 0]], pre=.75, segment_mm=8.,
                                 speed=500., wait=wait)
                t, q = self._export(plan, 16000)
                self.assertEqual(t[-1], plan["total"])
                prev, f = plan["fields"]
                if wait:
                    self._check_settles(plan, t, q)
                if 0 < wait < 16.:
                    # 短等待使部分轴缩短导数作用时间，核对已有路径测试覆盖的转场节点。
                    a = stage_path.segments(plan, 1)["transfer"]
                    ids = np.rint(a[:, 0]*16).astype(int)
                    assert_array_equal(t[ids], a[:, 0])
                    assert_allclose(q[ids], a[:, 1:], atol=1e-9, rtol=0)
                else:
                    # 无缩短时用两端四阶导数还原整段九次转场，覆盖路由节点之间的每拍。
                    left = _power(stage_path.stage_coefficients(plan, 0)[-1], 1., 16.)
                    right = _power(stage_path.stage_coefficients(plan, 1)[0], 0., 16.)
                    if wait:
                        right[0] = q[np.searchsorted(t, f.start-wait)]
                        right[1:, [2, 3, 4, 8, 9, 10]] = 0.
                    route = BPoly.from_derivatives([0., f.transfer], [left, right])
                    use = (t >= prev.end) & (t < f.start-wait)
                    assert_allclose(q[use], route(t[use]-prev.end), atol=1e-8, rtol=0)

    def test_roundoff_vs_true_fractional_end(self):
        # 39.9 mm / 1995 mm/s 正好 20 ms，浮点除法却差一个 ULP。真短一截则不能补拍。
        for pre, n in ((.65, 21), (.65-1e-9, 20)):
            with self.subTest(pre=pre):
                plan = _plan(centers=[[0, 0]], pre=pre, segment_mm=40., speed=1995.,
                             vmax=5000., wait=0.)
                t, _ = self._export(plan, 1000)
                self.assertEqual(len(t), n)

    def test_frequency_extremes_and_sub_tick_field(self):
        # 低频下首场整段扫描都夹在前两拍之间，不得为其单独补点。
        self._export(_plan(wait=3.), 10)
        # 裁边后全程 0.75 ms。最低频仅有第 0 拍，最高频恰好落在最后一段末端。
        plan = _plan(centers=[[0, 165.5]], speed=2000., vmax=5000., wait=0.,
                     pre=0., post=0., sag=0., slit=.5, segment_mm=.5)
        for hz, n in ((10, 1), (1_000_000, 751)):
            with self.subTest(hz=hz):
                t, _ = self._export(plan, hz)
                self.assertEqual(len(t), n)

    def test_invalid_frequency_and_cancellation_preserve_file(self):
        plan = _plan()
        self.path.write_bytes(b"original")
        for hz in (9, 1_000_001, 10.5):
            with self.subTest(hz=hz):
                with self.assertRaises(ValueError):
                    stage_sampling.sample_count(plan, hz)
                with self.assertRaises(ValueError):
                    stage_sampling.write_commands(self.path, plan, hz)
                self.assertEqual(self.path.read_bytes(), b"original")
        progress = []
        with self.assertRaises(InterruptedError):
            stage_sampling.write_commands(self.path, plan, 10000, lambda v, msg: progress.append(v),
                                          lambda: bool(progress) and progress[-1] > 0)
        self.assertEqual(self.path.read_bytes(), b"original")
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])


if __name__ == "__main__":
    unittest.main()
