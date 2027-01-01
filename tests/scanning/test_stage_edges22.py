"""V2.2 极窄场调平、无光区外拓及双台实际指令的端到端回归。"""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from litho.scanning import scan, stage_path


# 片内 PV 1000 nm，u=(.8X+.6Y)/150，v=(-.6X+.8Y)/150，Z=500u³+250v²。
CURVED = "3,0,256\n2,1,576\n1,2,432\n0,3,108\n2,0,90\n1,1,-240\n0,2,160"
PLANE = "0,0,42\n1,0,180\n0,1,-300"  # Z=42+1.2X-2Y nm


def run_fields(centers, poly, **options):
    p = dict(extent="custom", centers=centers, route="alternate", edge="clip",
             surface="poly", poly=poly, datum="zero", scheme="1", **options)
    c = dict(mag=5., scan12c=p)
    plan = scan.run(c)
    grid = scan.run(c, grid="exposure", planned=plan)
    return plan, grid


def curved_fields(**options):
    return run_fields([[-26, 0], [0, 0], [65, 148.5], [-65, -148.5]], CURVED,
                      segment_mm=.5, pre=4., post=6., speed=640., wait=3., share_z=37.,
                      profile="custom", samples=3, weights="2,1,5", **options)


class StageEdges22(unittest.TestCase):
    def test_flat_wafer_loses_one_row(self):
        # 场心移动 10 µm 后只剩一行。曾在 500 nm 常量面上产生 -31 µrad 的 Sy，
        # 规划点残差近零，换到曝光点阵却偏离 11.47 nm。
        for y, count, rows in ((165.50, 18, 2), (165.51, 17, 1)):
            with self.subTest(y=y):
                plan, grid = run_fields([[0, 0], [0, y]], "0,0,500")
                self.assertIs(grid["planning"], plan)
                use = plan["valid"][1]
                self.assertEqual(use.sum(), count)
                self.assertEqual(np.unique(plan["y"][1, use]).size, rows)
                self.assertEqual(grid["valid"][1].sum(), 7)
                for r in (plan, grid):
                    for key in ("nce", "ma", "msd"):
                        assert_allclose(r[key][1, r["valid"][1]], 0., atol=1e-8)
                assert_allclose(plan["trajectory"][1][:, 2], 500., rtol=0, atol=1e-8)
                assert_allclose(plan["trajectory"][1][:, 3:], 0., atol=1e-8)
                for part in stage_path.segments(plan, 1).values():
                    assert_allclose(part[:, 9]/25-part[:, 3], 500., rtol=0, atol=1e-7)
                    assert_allclose(part[:, [4, 5, 10, 11]], 0., atol=1e-7)

    def test_single_row_keeps_x_slope(self):
        plan, grid = run_fields([[0, 0], [0, 165.51]], PLANE, segment_mm=.5, smooth=0.)
        # 一行无法确定 Y 斜率，按实测行延续高度。曝光行不同，应保留真实高度差。
        y0, = np.unique(plan["y"][1, plan["valid"][1]])
        _, _, z, sx, sy = plan["trajectory"][1].T
        assert_allclose(z, 42-2*y0, rtol=0, atol=1e-7)
        assert_allclose(sx, 1.2, rtol=0, atol=1e-7)
        assert_array_equal(sy, 0.)
        use = grid["valid"][1]
        self.assertEqual(use.sum(), 7)
        assert_allclose(grid["ma"][1, use], -2*(grid["y"][1, use]-y0), atol=1e-7)

    def test_single_column_with_two_y_samples(self):
        # Y 基线仅 0.5 mm，X 仅一列。正反扫均须保留可辨识的 Sy，
        # 未知的 Sx 置零，常量项应按实测列而非场中心换算。
        plan, grid = run_fields([[0, 0], [161.98, 17.5], [-161.98, -17.5]],
                                PLANE, segment_mm=.5, smooth=0.)
        for i, sign in ((1, -1), (2, 1)):
            with self.subTest(field=i):
                f = plan["fields"][i]
                self.assertEqual(f.sign, sign)
                use = plan["valid"][i]
                self.assertEqual(use.sum(), 2)
                x0, = np.unique(plan["x"][i, use])
                self.assertEqual(np.ptp(plan["y"][i, use]), .5)
                self.assertEqual(grid["valid"][i].sum(), 1)
                _, y, z, sx, sy = plan["trajectory"][i].T
                assert_array_equal(sx, 0.)
                assert_allclose(sy, -2., rtol=0, atol=1e-7)
                assert_allclose(z, 42+1.2*x0-2*(f.y+y), rtol=0, atol=1e-7)
                for r in (plan, grid):
                    assert_allclose(r["nce"][i, r["valid"][i]], 0., atol=1e-7)
                rows = stage_path.segments(plan, i)["scan"]
                assert_array_equal(rows[:, [5, 11]], 0.)
                assert_allclose(rows[:, 10]/5-rows[:, 4], -2., rtol=0, atol=1e-7)

    def test_one_point_without_exposure_samples(self):
        plan, grid = run_fields([[0, 0], [0, 165.999]], PLANE, segment_mm=.5, smooth=0.)
        use = plan["valid"][1]
        self.assertEqual(use.sum(), 1)
        self.assertFalse(grid["valid"][1].any())
        self.assertTrue(np.isnan(grid["nce"][1]).all())
        height, = plan["height"][1, use]
        path = plan["trajectory"][1]
        assert_allclose(path[:, 2], height, rtol=0, atol=1e-7)
        assert_array_equal(path[:, 3:], 0.)

    def test_unlimited_edge_extension(self):
        # 不用行程裁剪掩盖外拓发散。旧解第 4 场出口约 -1715 nm，速度 -119 nm/ms。
        plan, grid = curved_fields(smooth=0.)
        for i in (2, 3):
            with self.subTest(field=i):
                f = plan["fields"][i]
                self.assertFalse(f.limited)
                self.assertEqual(plan["valid"][i].sum(), 109)
                self.assertTrue(grid["valid"][i].any())
                for r in (plan, grid):
                    self.assertLess(np.max(abs(r["nce"][i, r["valid"][i]])), 5.)
                # 独立按升幂系数加密匀速轨迹，检查两端无受光样本的缓冲区。
                c = plan["curves"][i][:, :, 0]
                tau = np.linspace(0., 1., 33)
                z = (c @ np.vander(tau, 7, increasing=True).T).ravel()
                t = f.start+(np.arange(len(c))[:, None]+tau).ravel()*f.duration/len(c)
                exposure = plan["time"][i, plan["valid"][i]]
                self.assertLess(np.max(abs(z)), 600.)
                for tail in (z[t < exposure.min()], z[t > exposure.max()]):
                    self.assertGreater(len(tail), 1)
                    self.assertLess(np.ptp(tail), 100.)
                dz = c[:, 1:]*np.arange(1, 7)
                rates = np.array([dz[0, 0], dz[-1].sum()])*len(c)/f.duration
                self.assertLess(np.max(abs(rates)), 15.)

    def test_physical_limits_and_joins(self):
        # 同时检查合成量和拆分后的物理指令。Z 按倍率平方，P、R 按一次方。
        for smooth, zlim, xlim, ylim in ((1.5, 500., 1e4, 1e4), (0., 1000., 1e4, 1e4),
                                        (0., 500., 6., 8.)):
            with self.subTest(smooth=smooth, z_limit=zlim, x_limit=xlim):
                plan, _ = curved_fields(smooth=smooth, z_limit=zlim, x_limit=xlim, y_limit=ylim)
                limits = np.array([zlim, ylim, xlim])
                scale = np.array([25., 5., 5.])
                prev = None
                for i in range(len(plan["fields"])):
                    parts = stage_path.segments(plan, i)
                    for name in ("transfer", "settle", "scan"):
                        a = parts[name]
                        if not i and name == "transfer":
                            self.assertEqual(a.shape, (0, 13))
                            continue
                        self.assertGreater(len(a), 1)
                        self.assertTrue(np.isfinite(a).all())
                        self.assertTrue(np.all(np.diff(a[:, 0]) > 0))
                        if prev is not None:
                            assert_array_equal(a[0], prev)
                        prev = a[-1]
                        ws, rs = a[:, 3:6], a[:, 9:12]
                        self.assertTrue(np.all(abs(ws) <= .63*limits+1e-8))
                        self.assertTrue(np.all(abs(rs) <= .37*scale*limits+1e-8))
                        assert_allclose(ws/.63, -rs/(.37*scale), atol=1e-8, rtol=0)
                        self.assertTrue(np.all(abs(rs/scale-ws) <= limits+1e-8))
                self.assertEqual(prev[0], plan["total"])


if __name__ == "__main__":
    unittest.main()
