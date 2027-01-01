"""实际规划、原镜组指令图及物理单位的交叉验证。"""
import codecs
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import scan
from mirror_series import build_series, sample_at, save_csv


# 独立列出标称行程，避免与被测代码共用换算表。
SCALE = np.array([100., 100., 50., 2., 2., 5.] * 5 + [1.] * 16)


def _config(scheme):
    coeff = np.zeros(64)
    coeff[[3, 7]] = [.1, .05]
    return dict(coeff=coeff.tolist(), focus=11., scan_tilt=8., scan12c=dict(
        scheme=scheme, surface="poly", extent="custom", route="alternate",
        centers=[[0, 0], [26, 0], [0, 145]]))


class MirrorSeries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans = {code: scan.run(_config(code)) for code in "01234"}

    def test_disabled_and_static_only(self):
        for code in "01":
            plan = self.plans[code]
            for component in ("static", "dynamic", "total"):
                times, values = build_series(plan, 1, component)
                assert_array_equal(times, plan["trajectory"][1][:, 0])
                self.assertEqual(values.shape, (len(times), 46))
                assert_array_equal(values, 0.)

        plan = self.plans["2"]
        times, total = build_series(plan, 0)
        expected = np.r_[plan["etc"].static, np.zeros(16)] * SCALE
        self.assertTrue(expected.any())
        assert_array_equal(total, np.tile(expected, (len(times), 1)))
        assert_array_equal(build_series(plan, 0, "static")[1], total)
        assert_array_equal(build_series(plan, 0, "dynamic")[1], 0.)

    def test_forward_reverse_and_clipped_field(self):
        for code in "34":
            plan = self.plans[code]
            self.assertEqual([f.sign for f in plan["fields"]], [1, -1, 1])
            self.assertLess(len(plan["trajectory"][2]), len(plan["trajectory"][0]))
            for i, field in enumerate(plan["fields"]):
                with self.subTest(scheme=code, field=i):
                    times, total = build_series(plan, i)
                    ts, static = build_series(plan, i, "static")
                    td, dynamic = build_series(plan, i, "dynamic")
                    assert_array_equal(times, plan["trajectory"][i][:, 0])
                    assert_array_equal(times[[0, -1]], [field.start, field.end])
                    self.assertTrue((np.diff(times) > 0).all())
                    assert_array_equal(ts, times)
                    assert_array_equal(td, times)
                    assert_array_equal(total, static + dynamic)
                    assert_array_equal(dynamic, plan["commands"][i] * SCALE)
                    assert_array_equal(dynamic[[0, -1]], 0.)
                    assert_array_equal(static[:, 30:], 0.)
                    self.assertTrue(dynamic[:, :30].any())
                    self.assertEqual(dynamic[:, 30:].any(), code == "4")

    def test_samples_against_original_plot_data(self):
        # 原图的静态柱为标称行程，动态折线以场内时间为横轴。直接以原数据为基准，
        # 不依赖编辑器的页签、控件或绘图后端。
        for code, count in (("3", 30), ("4", 46)):
            plan = self.plans[code]
            field = plan["fields"][1]
            x = plan["trajectory"][1][:, 0] - field.start
            lines = plan["commands"][1][:, :count].T
            bars = plan["etc"].static
            times, static = build_series(plan, 1, "static")
            _, dynamic = build_series(plan, 1, "dynamic")
            assert_array_equal(static[:, :30], np.broadcast_to(bars * SCALE[:30], (len(x), 30)))
            for local in (-1., 0., .237 * field.duration, field.duration, field.duration + 1.):
                expected = np.array([np.interp(local, x, y) for y in lines])
                actual = sample_at(times, dynamic, field.start + local)
                assert_allclose(actual[:count], expected * SCALE[:count], rtol=0, atol=1e-12)

    def test_physical_matrix_reproduces_focus_on_both_grids(self):
        # 只有 M6_Rz 和 DM16 影响 Z4。关闭双台，过缝只采一点，直接还原离焦。
        g = np.zeros((64, 46))
        g[3, 29], g[3, 45] = .08, .25
        c = dict(na=.33, focus=10., coeff=(.12 * np.eye(64)[3]).tolist(), scan12c=dict(
            scheme="4", surface="flat", extent="single", samples=1, mirror_gain=4.,
            dm_gain=0., z_limit=0., x_limit=0., y_limit=0.,
            objective_matrix=dict(units="physical", values=g.tolist())))
        plan = scan.run(c)
        exposure = scan.run(c, grid="exposure", planned=plan)
        times, total = build_series(plan, 0)
        self.assertTrue(total[:, 45].any())
        assert_array_equal(total[:, 45], plan["commands"][0][:, 45])
        for result, point in ((plan, (0, 31, 4)), (exposure, (0, 3, 4))):
            t, values = build_series(result, 0)
            assert_array_equal(t, times)
            assert_allclose(values, total, rtol=0, atol=1e-13)
            ms = result["time"][point][0]
            self.assertNotIn(ms, t)
            q = sample_at(t, values, ms)
            z4 = .12 + .08 * q[29] + .25 * q[45]
            focus = 10. - 4 * np.sqrt(3) / .33**2 * z4
            self.assertAlmostEqual(focus, result["focus_ma"][point], places=11)

    def test_interpolation_clamping_and_independent_arrays(self):
        times = np.array([5., 7., 15.])
        values = np.arange(3 * 46.).reshape(3, 46)
        for ms, i in ((-1., 0), (5., 0), (7., 1), (15., 2), (100., 2)):
            sample = sample_at(times, values, ms)
            assert_array_equal(sample, values[i])
            self.assertFalse(np.shares_memory(sample, values))
        assert_array_equal(sample_at(times, values, 9.), .75 * values[1] + .25 * values[2])
        assert_array_equal(sample_at(times[:1], values[:1], 42.), values[0])
        plan = self.plans["4"]
        t, q = build_series(plan, 1)
        self.assertFalse(np.shares_memory(t, plan["trajectory"][1]))
        self.assertFalse(np.shares_memory(q, plan["commands"][1]))

    def test_csv_round_trip(self):
        tmp = Path(__file__).parent / "tmp"
        tmp.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=tmp) as folder:
            path = Path(folder) / "镜组.csv"
            for component in ("static", "dynamic", "total"):
                times, values = build_series(self.plans["4"], 1, component)
                save_csv(path, times, values, component)
                self.assertTrue(path.read_bytes().startswith(codecs.BOM_UTF8))
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    header, *rows = csv.reader(stream)
                names = [f"M{m}_{axis}_{unit}_{component}" for m in (1, 2, 3, 4, 6)
                         for unit, axes in (("nm", "Tx Ty Tz"), ("µrad", "Rx Ry Rz"))
                         for axis in axes.split()]
                names += [f"DM{j:02d}_单位指令_{component}" for j in range(1, 17)]
                self.assertEqual(header, ["absolute_time_ms", *names])
                assert_array_equal(np.asarray(rows, float), np.column_stack((times, values)))
            with self.assertRaises(ValueError):
                save_csv(path, times, values, "other")

    def test_invalid_inputs(self):
        plan = self.plans["4"]
        for i in (-1, len(plan["fields"])):
            with self.assertRaises(IndexError):
                build_series(plan, i)
        with self.assertRaises(TypeError):
            build_series(plan, 1.5)
        with self.assertRaises(ValueError):
            build_series(plan, 0, "other")
        with self.assertRaises(ValueError):
            build_series(dict(plan, commands=[plan["commands"][0][:1]]), 0)
        values = np.zeros((2, 46))
        for times in ([], [1.], [1., 1.], [2., 1.], [0., np.nan], [[0., 1.]]):
            with self.assertRaises(ValueError):
                sample_at(times, values, 1.)
        with self.assertRaises(ValueError):
            sample_at([0., 1.], values[:, :30], .5)
        with self.assertRaises(ValueError):
            sample_at([0., 1.], values, np.nan)


if __name__ == "__main__":
    unittest.main()
