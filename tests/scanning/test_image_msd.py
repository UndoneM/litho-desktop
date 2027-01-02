"""成像 ETC 数值对照。运行 python -B -m unittest tests.scanning.test_image_msd"""
from types import SimpleNamespace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from litho.core import config
from litho.scanning import image_etc, scan, wafer_imaging


def case(scheme="1", **settings):
    """小型 CPU 工程。固定剂量，全亮三分区对应 -8、0、8 nm 的离焦。"""
    p = dict(extent="single", surface="flat", scheme=scheme, mode="z",
             samples=3, profile="flat", sag=0., slit=2.5)
    p.update(settings)
    return dict(config.defaults(), pattern="H", n=128, source="point", dose=40.,
                dose_mode="fixed", compute_backend="cpu", scan_tilt=12., image_etc_on=True,
                image_etc_steps=5, image_etc_span=40., image_cd_weight=0., image_epe_weight=0.,
                image_focus_weight=1., image_msd_weight=20., scan12c=p)


def edge_case():
    # 13 个实测列的增益不同。偶数索引列仅中心受光，插值后部分列可估 MSD。
    rows = np.zeros((3, 13))
    rows[1] = 1.
    rows[0, 1::2] = 2.
    rows[2, 1::2] = 4.
    rows *= np.arange(1., 14.)
    return case(extent="custom", centers=[[0., 0.], [137., 78.], [0., 165.999], [162.5, 0.]],
                route="alternate", edge="clip", slit_map_on=True, slit_map=rows.tolist())


def _moments(c, plan):
    """独立重建受光点离焦。逐列沿绝对时间采样动态 Z4，成对差求总体方差。"""
    mask = plan["valid"]
    idx = np.nonzero(mask)
    n = mask.shape[-1]
    p = c["scan12c"]
    if p.get("slit_map_on"):
        values = np.array(p["slit_map"])
        normalized = values/values.sum(axis=0)
        w = np.array([np.interp(np.linspace(-12., 12., n), np.arange(-12., 13., 2.), row)
                      for row in normalized]).T[idx[-1]]
    else:
        w = np.broadcast_to([1/3]*3, (len(idx[-1]), 3))
    focus = plan["nce"][mask]+c["focus"]+c["scan_tilt"]*np.array([-2/3, 0., 2/3])
    etc = plan["etc"]
    if etc is not None:
        z4 = etc.wave[idx[-1], :, 3].copy()
        for field, cmd in enumerate(plan["commands"]):
            if cmd is None:
                continue
            for x in range(n):
                use = (idx[0] == field) & (idx[-1] == x)
                for s in range(3):
                    node = cmd @ etc.sensitivity[x, s, 3]
                    z4[use, s] += np.interp(plan["time"][mask][use, s],
                                            plan["trajectory"][field][:, 0], node)
        focus += 4*np.sqrt(3)/c["na"]**2*z4
    mean = (focus*w).sum(axis=1)
    var = sum(w[:, i]*w[:, j]*(focus[:, i]-focus[:, j])**2
              for i in range(3) for j in range(i))
    resolved = (w > 0).sum(axis=1) > 1
    assert_allclose(plan["focus_ma"][mask], mean, atol=2.e-10, rtol=0)
    assert_allclose(plan["focus_msd"][mask], np.where(resolved, np.sqrt(var), np.nan),
                    equal_nan=True, atol=2.e-10, rtol=0)
    return mean, var, resolved


def _score(c, plan, report, key):
    # 只在窗内全可测的工况用这个独立公式，避免把失印处罚混进成像成本。
    mean, var, resolved = _moments(c, plan)
    span = c["image_etc_span"]
    assert_array_equal(report["valid"], True)
    np.testing.assert_array_less(np.abs(mean), span)
    lateral = (c["image_cd_weight"]*(report["cd_nm"]-c["cd"])**2
               + c["image_epe_weight"]*report["epe_nm"]**2)
    image = np.interp(mean, report["focus_nm"], lateral).mean()
    ma = c["image_focus_weight"]*np.mean(mean**2)/span**2
    msd = c["image_msd_weight"]*var.mean()/span**2
    expected = dict(image_cost=image, ma_cost=ma, msd_cost=msd, loss=image+ma+msd,
                    ma_rms_nm=np.sqrt(np.mean(mean**2)),
                    msd_rms_nm=np.sqrt(var[resolved].mean()) if resolved.any() else np.nan,
                    focus_rms_nm=np.sqrt(np.mean(mean**2+var)))
    for metric, value in expected.items():
        assert_allclose(report[key][metric], value, atol=2.e-10, rtol=1.e-10,
                        equal_nan=True, err_msg=key+" "+metric)
    return image+ma+msd


class ImageMSD(unittest.TestCase):
    def test_same_ma_selects_lower_spread_only_for_positive_weight(self):
        # 完全相同的查表、MA 和几何解，仅光学波动不同。零权样本不应贡献损失。
        w = np.array([.25, 0., .75])
        high = SimpleNamespace(geom=np.zeros((1, 3)), effective=np.array([[-3., 200., 1.]]))
        low = SimpleNamespace(geom=high.geom, effective=np.array([[0., -200., 0.]]))
        for weight in (0., 20.):
            c = dict(case(), image_msd_weight=weight, scan_tilt=0., image_cd_weight=1.)
            obj = image_etc.Objective(c, np.zeros((3, 64)), 0., w, lambda *_: None, None)
            selected = obj.select(high, None, w, extra=(low,))
            self.assertIs(selected, low if weight else high)
            info = obj.result()
            base, final = info["baseline"], info["optimized"]
            self.assertEqual(base["ma_rms_nm"], 0.)
            self.assertAlmostEqual(base["msd_rms_nm"], np.sqrt(3.))
            self.assertAlmostEqual(base["image_cost"], final["image_cost"])
            self.assertAlmostEqual(base["loss"]-final["loss"], weight*3/40**2)
            self.assertEqual(info["moment_fields"], int(weight > 0))

    def test_msd_improvement_cannot_lose_a_printable_point(self):
        w = np.array([.5, .5])
        c = dict(case(), scan_tilt=0.)
        obj = image_etc.Objective(c, np.zeros((2, 64)), 0., w, lambda *_: None, None)
        # 即使 MSD 大幅降低，第二个点也不能从 0 移到窗外或失印区间。
        high = SimpleNamespace(geom=np.zeros((2, 2)), effective=np.array([[-30., 30.]]*2))
        outside = SimpleNamespace(geom=high.geom, effective=np.array([[0., 0.], [42., 42.]]))
        self.assertIs(obj.select(high, None, w, extra=(outside,)), high)
        obj.table["valid"][-1] = False
        crossing = SimpleNamespace(geom=high.geom, effective=np.array([[0., 0.], [22., 22.]]))
        self.assertIs(obj.select(high, None, w, extra=(crossing,)), high)
        self.assertEqual(obj.result()["protected_fields"], 2)

    def test_stage_and_mirrors_change_at_same_target(self):
        for scheme in ("1", "3", "4"):
            with self.subTest(scheme=scheme):
                c = case(scheme)
                if scheme != "1":
                    c.update(image_cd_weight=.01, image_epe_weight=.01)
                zero = scan.run(dict(c, image_msd_weight=0.))
                plan = scan.run(c)
                info = plan["image_etc"]
                before = zero["image_etc"]
                self.assertEqual(before["target_focus_nm"], 0.)
                self.assertEqual(info["target_focus_nm"], 0.)
                for k in ("focus_nm", "valid", "cd_nm", "epe_nm", "loss"):
                    assert_array_equal(info[k], before[k])
                self.assertEqual(before["changed_fields"], 0)
                self.assertEqual(info["moment_fields"], 1)
                self.assertGreater(abs(plan["trajectory"][0][:, 2]-zero["trajectory"][0][:, 2]).max(), .1)
                # 两条轨迹用同一组新权重重算，避免跨权重直接比较 loss。
                old_loss = _score(c, zero, info, "baseline")
                new_loss = _score(c, plan, info, "optimized")
                self.assertLess(new_loss, old_loss)
                self.assertLess(info["optimized"]["msd_rms_nm"], info["baseline"]["msd_rms_nm"])
                if scheme == "1":
                    self.assertAlmostEqual(info["baseline"]["msd_rms_nm"], np.sqrt(128/3))
                else:
                    diff = plan["commands"][0]-zero["commands"][0]
                    self.assertGreater(abs(diff[:, :30]).max(), 1.e-5)
                    self.assertEqual(bool(diff[:, 30:].any()), scheme == "4")
                    assert_array_equal(plan["commands"][0][[0, -1]], 0.)
                grid = scan.run(c, grid="exposure", planned=plan)
                self.assertIs(grid["planning"], plan)
                self.assertIs(grid["image_etc"], info)
                _moments(c, grid)
                point = wafer_imaging.local(c, grid, 123)
                self.assertAlmostEqual(point["effective_blur"], grid["focus_msd"][0, 9, 6], places=9)
                self.assertAlmostEqual(point["effective_focus"], grid["focus_ma"][0, 9, 6], places=9)

    def test_legacy_missing_is_explicit_zero_and_invalidates_on_change(self):
        # 缺项和显式零在当前版本应等价。V2.25 对非节点 MA 插值整个损失，
        # 这里只检验迁移，不假设新旧版本在 0.65 nm 处会选中同一条轨迹。
        legacy = dict(case(), focus=.65)
        del legacy["image_msd_weight"]
        migrated = config.validate(legacy)
        self.assertNotIn("image_msd_weight", legacy)
        self.assertEqual(migrated["image_msd_weight"], 0.)
        old = scan.run(legacy)
        zero = scan.run(migrated)
        self.assertEqual(old["image_etc"]["quality_weights"]["msd"], 0.)
        for k in ("nce", "trajectory", "focus_ma", "focus_msd"):
            assert_array_equal(old[k], zero[k])
        changed = dict(migrated, image_msd_weight=20.)
        grid = scan.run(changed, grid="exposure", planned=zero)
        self.assertIsNot(grid["planning"], zero)
        self.assertEqual(grid["image_etc"]["quality_weights"]["msd"], 20.)
        off = dict(migrated, image_etc_on=False)
        raw = scan.run(off)
        same = scan.run(dict(off, image_msd_weight=20.), grid="exposure", planned=raw)
        self.assertIs(same["planning"], raw)

    def test_legacy_at_table_node_matches_original_ma_loss(self):
        c = dict(case(), focus=20., scan_tilt=0.)
        del c["image_msd_weight"]
        plan = scan.run(config.validate(c))
        report = plan["image_etc"]
        self.assertAlmostEqual(report["baseline"]["loss"], (20./40.)**2)
        self.assertAlmostEqual(report["optimized"]["loss"], 0., places=10)
        self.assertEqual(report["moment_fields"], 0)
        assert_allclose(plan["trajectory"][0][:, 2], 20., atol=1.e-8, rtol=0)

    def test_one_lit_sample_keeps_ma_and_omits_msd(self):
        c = case(profile="custom", weights="0,0,1")
        plan = scan.run(c)
        zero = scan.run(dict(c, image_msd_weight=0.))
        assert_array_equal(plan["trajectory"], zero["trajectory"])
        self.assertTrue(np.isnan(plan["focus_msd"]).all())
        report = plan["image_etc"]
        self.assertEqual(report["points"], report["unresolved_points"])
        self.assertEqual(report["moment_fields"], 0)
        self.assertAlmostEqual(report["baseline"]["ma_rms_nm"], 8.)
        self.assertAlmostEqual(report["optimized"]["ma_rms_nm"], 0., places=8)
        for name in ("baseline", "optimized"):
            self.assertTrue(np.isnan(report[name]["msd_rms_nm"]))
            self.assertEqual(report[name]["msd_cost"], 0.)
            self.assertTrue(np.isfinite(report[name]["loss"]))

    def test_clipped_reversed_and_empty_fields_with_mixed_support(self):
        c = edge_case()
        plan = scan.run(c)
        report = plan["image_etc"]
        assert_array_equal(plan["valid"].sum(axis=(1, 2)), [1105, 197, 1, 0])
        self.assertEqual(plan["fields"][1].sign, -1)
        self.assertEqual(report["points"], 1303)
        self.assertEqual(report["unresolved_points"], 238)
        self.assertTrue(np.isnan(plan["focus_ma"][~plan["valid"]]).all())
        base = scan.run(dict(c, image_etc_on=False))
        self.assertLess(_score(c, plan, report, "optimized"), _score(c, base, report, "baseline"))
        grid = scan.run(c, grid="exposure", planned=plan)
        _moments(c, grid)
        assert_array_equal(grid["valid"].sum(axis=(1, 2)), [247, 46, 0, 0])
        empty = scan.run(case(extent="custom", centers=[[162.5, 0.]]))["image_etc"]
        self.assertEqual(empty["points"], 0)
        self.assertEqual(empty["changed_fields"], 0)
        self.assertTrue(np.isnan(empty["optimized"]["loss"]))

    def test_msd_only_validation_and_unprintable_fallback(self):
        only = config.validate(dict(case(), image_focus_weight=0.))
        info = scan.run(only)["image_etc"]
        self.assertLess(info["optimized"]["msd_cost"], info["baseline"]["msd_cost"])
        for value in (-1., np.nan, np.inf, True, 0.):
            with self.subTest(value=value), self.assertRaises(ValueError):
                scan.run(dict(only, image_msd_weight=value))
        unprintable = dict(only, dose=.001)
        p = scan.run(unprintable)
        self.assertFalse(p["image_etc"]["valid"].any())
        self.assertEqual(p["image_etc"]["changed_fields"], 0)
        assert_array_equal(p["trajectory"], scan.run(dict(unprintable, image_etc_on=False))["trajectory"])


if __name__ == "__main__":
    unittest.main()
