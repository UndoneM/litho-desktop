"""狭缝光强从桌面输入到曝光、联合优化、扫描规划和晶圆计量的数值回归。"""
import os
from pathlib import Path
import tempfile
from time import monotonic, sleep
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import main
import numpy as np
from numpy.testing import assert_allclose

import litho.core.config as config
import litho.imaging.layout as layout
import litho.ui.machine_ui as machine_ui
import litho.imaging.optics as optics
import litho.imaging.resist as resist
import litho.scanning.scan as scan
import litho.scanning.wafer_imaging as wafer_imaging
import litho.ui.scanning.wafer_ui as wafer_ui


def settings(**changes):
    # 两场的绝对离焦为 0、60 nm。对称的 ± 离焦或完全相同的场可能掩盖权重错误。
    c = dict(config.defaults(), n=128, pattern="V", focus=30., scan_tilt=60.,
             focus_span=0., focus_steps=1, dose_mode="fixed", mask3d_on=False,
             source="custom", source_points=[[0, 0, 1], [.65, 0, 1], [-.65, 0, 1]],
             smo_mode="locked", rounds=1, smo_on=True, opc_on=True, sraf_on=False)
    return dict(c, **changes)


def static_sum(c, mask, focuses, weights):
    """逐焦面单独传播再加权。期望值不读取待测链路返回的场位置和权重。"""
    engine = optics.Optics(dict(c, scan_on=False), mask)
    return sum(w * engine.image(z) for z, w in zip(focuses, weights, strict=True))


def calculate(panel, kind):
    panel.check_slit()
    return main.calculate(config.validate(panel.get()), kind, lambda *_: None, lambda: False)


class ProfileTransport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = main.W.QApplication.instance() or main.W.QApplication([])

    def window(self, c):
        w = main.Window()
        self.addCleanup(main.C.QCoreApplication.sendPostedEvents, None, main.C.QEvent.DeferredDelete)
        self.addCleanup(w.deleteLater)
        self.addCleanup(w.close)
        w._scan_timer.stop()
        w.settings.load(c)
        return w

    def test_machine_dwell_to_single_and_focus_sweep(self):
        c = settings(scan_on=False, focus_span=10., focus_steps=3)
        w = self.window(c)
        editor = machine_ui.Editor(w, c)
        page = editor.pages["scan"]
        editor.tabs.setCurrentWidget(page)
        images = []
        for rows, ratio in [("-.5,1,1\n.5,2,3", [1, 6]), ("-.5,2,3\n.5,1,1", [6, 1])]:
            page.text.setPlainText("# unit=relative\ny,intensity,dwell_ms\n" + rows)
            w.settings.load(editor.config())
            weights = np.array(ratio) / 7
            single = calculate(w.settings, "single")
            sweep = calculate(w.settings, "process")["result"]
            for image, z in zip(sweep["images"], (20, 30, 40), strict=True):
                expected = static_sum(c, single["mask"], [z-30, z+30], weights)
                assert_allclose(image, expected, atol=1e-12, rtol=0)
            images.append(single["result"]["images"][0])
            assert_allclose(images[-1], sweep["images"][1], atol=1e-12, rtol=0)
        self.assertGreater(np.max(abs(images[0] - images[1])), .05)

    def test_inline_profile_to_joint_search_and_final_exposure(self):
        w = self.window(settings(scan_count=2))
        profile = w.settings.items["profile"]
        profile.setCurrentIndex(profile.findData("custom"))
        runs = []
        for ratio in ([1, 6], [6, 1]):
            w.nav.setCurrentIndex(0)
            w.settings.slit.text.setPlainText("\t".join(map(str, ratio)))
            single = calculate(w.settings, "single")
            w.nav.setCurrentIndex(1)
            r = calculate(w.settings, "opt")
            opt = r["opt"]
            runs.append(opt)
            assert_allclose(opt["baseline"], single["result"]["images"][0], atol=1e-12, rtol=0)
            for stage, key, cfg, mask in [("before", "baseline", r["original"], r["goal"]),
                                          ("after", "after_image", r["c"], r["mask"])]:
                image = static_sum(cfg, mask, [0, 60], np.array(ratio) / 7)
                assert_allclose(opt[key], image, atol=1e-12, rtol=0)
                soft = resist.develop(cfg, image, cfg["dose"])["resist"]
                loss = np.mean(((r["goal"] >= .5) - soft)**2)
                self.assertAlmostEqual(opt[stage]["loss"], loss, places=12)
            assert_allclose(r["result"]["images"][0], opt["after_image"], atol=1e-12, rtol=0)
        a, b = runs
        self.assertGreater(abs(a["before"]["loss"] - b["before"]["loss"]), .001)
        self.assertFalse(np.allclose(a["source_points"], b["source_points"]))
        self.assertFalse(np.array_equal(a["mask"], b["mask"]))

    def test_weighted_stage_fit_and_replanning(self):
        # 斜面只允许 Z 补偿。对各自的权重，自己的轨迹应比另一条轨迹残差更小。
        p = dict(extent="single", scheme="1", mode="z", surface="poly", poly="0,1,1500",
                 samples=2, sub=3, profile="custom")
        configs = [settings(scan12c=dict(p, weights=text)) for text in ("1,6", "6,1")]
        a, b = [scan.run(c) for c in configs]
        for own, other, ratio in [(a, b, [1, 6]), (b, a, [6, 1])]:
            weights = np.repeat(ratio, 3) / 21
            assert_allclose(own["ma"], own["nce"] @ weights, atol=1e-12)
            self.assertLess(np.mean(own["nce"]**2 @ weights), np.mean(other["nce"]**2 @ weights))
        updated = scan.run(configs[1], grid="exposure", planned=a)
        assert_allclose(updated["trajectory"][0], b["trajectory"][0], atol=1e-10)

    def test_slit_file_to_full_wafer_and_local_image(self):
        # 顶层固定为第三种分布。平面关闭补偿，整片正反扫都可用同一组静态像核对。
        p = dict(extent="96", route="alternate", scheme="0", surface="flat", sub=3, focus_step=0.)
        c = settings(profile="custom", scan_count=2, weights=[5, 1], scan12c=p)
        w = self.window(c)
        w.nav.setCurrentIndex(2)
        w.plan.kind.setCurrentIndex(w.plan.kind.findData("slit"))
        mask = layout.raster(c)
        cds = []
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "slit.csv"
            for ratio in ([1, 6], [6, 1]):
                w.scanTabs.setCurrentIndex(0)
                path.write_text("weight\n%d\n%d\n" % tuple(ratio), encoding="utf-8")
                self.assertTrue(w.plan.load_file(path))
                self.assertTrue(w.plan.calculate(), w.plan.summary.text())
                w.scanTabs.setCurrentIndex(1)
                cfg = w.wafer.config()
                data = wafer_ui.calculate(cfg, lambda *_: None, lambda: False, planned=w.wafer.planned)
                self.assertIs(data.plan["planning"], w.plan.result)
                weights = np.repeat(ratio, 3) / 21
                focuses = [-20, 0, 20, 40, 60, 80]
                expected = static_sum(c, mask, focuses, weights)
                assert_allclose(data.plan["weights"], weights)
                assert_allclose(data.grid["focus"][data.inside], weights @ focuses, atol=1e-12)
                local = wafer_imaging.local(cfg, data.plan, np.flatnonzero(data.inside)[0])
                assert_allclose(local["image"], expected, atol=1e-12, rtol=0)
                dev = resist.develop(c, expected, c["dose"])
                cd = resist.measure(c, mask, dev)["all"]["cd"]
                self.assertTrue(data.grid["valid"][data.inside].all())
                assert_allclose(data.grid["cd"][data.inside], cd, atol=1e-10, rtol=0)
                cds.append(local["cd"])
        self.assertGreater(abs(cds[0] - cds[1]), .5)

    def test_local_column_and_joint_search_are_independent_of_scan_map(self):
        # 局部选列、扫描按列和一维备用值同时存在，三套输入故意不同。
        local = np.ones((2, 13))
        local[:, 0], local[:, -1] = [1, 6], [6, 1]
        other = np.eye(3)[:, np.arange(13) % 3]
        p = dict(samples=3, slit_map_on=True, slit_map=other.tolist())
        c = settings(scan_count=2, profile="custom", weights=[5, 1], slit_map_on=True,
                     slit_map=local.tolist(), scan12c=p)
        w = self.window(c)
        runs = []
        for j in (0, 12):
            w.nav.setCurrentIndex(0)
            w.settings.slit_column.setCurrentIndex(j)
            image = calculate(w.settings, "single")["result"]["images"][0]
            w.nav.setCurrentIndex(1)
            r = calculate(w.settings, "opt")
            ratio = local[:, j] / 7
            assert_allclose(image, static_sum(c, r["goal"], [0, 60], ratio), atol=1e-12, rtol=0)
            assert_allclose(r["opt"]["baseline"], image, atol=1e-12, rtol=0)
            expected = static_sum(r["c"], r["mask"], [0, 60], ratio)
            assert_allclose(r["opt"]["after_image"], expected, atol=1e-12, rtol=0)
            runs.append(r["opt"])
        self.assertFalse(np.allclose(runs[0]["source_points"], runs[1]["source_points"]))
        w.nav.setCurrentIndex(2)
        assert_allclose(w.plan.map_panel.rows, other)
        w.plan.map_panel.set_data(other[::-1].tolist(), 2.5, 1., True, column=None)
        w.plan.map_panel.changed.emit()
        w.nav.setCurrentIndex(1)
        assert_allclose(w.settings.get()["scan12c"]["slit_map"], other[::-1])
        again = calculate(w.settings, "opt")["opt"]
        for key in ("baseline", "source_points", "after_image"):
            assert_allclose(again[key], runs[1][key], atol=1e-12, rtol=0)

    def test_clipped_fields_use_physical_x_and_expire_only_on_scan_edit(self):
        # 片外点会打断列序。首末场被裁切，中间完整场反扫，逐列检查所有片内 CD。
        x = np.arange(13)
        rows = np.stack([12-x, x])
        p = dict(scheme="0", extent="custom", centers=[[-144, 0], [0, 0], [144, 0]],
                 route="alternate", samples=2, sub=3, surface="flat", focus_step=0.,
                 slit_map_on=True, slit_map=rows.tolist())
        c = settings(slit_map_on=True, slit_map=np.arange(1, 66).reshape(5, 13).tolist(), scan12c=p)
        w = self.window(c)
        w.nav.setCurrentIndex(2)
        self.assertTrue(w.plan.calculate(), w.plan.summary.text())
        planned = w.plan.result
        assert_allclose(planned["focus_ma"][1, 0], np.linspace(0, 60, 17), atol=1e-12)
        w.scanTabs.setCurrentIndex(1)
        page = w.wafer
        page.start(False)
        deadline = monotonic() + 30
        while page.job and monotonic() < deadline:
            self.app.processEvents()
            sleep(.005)
        self.assertIsNone(page.job, page.status.text())
        data = page.data
        self.assertIsNotNone(data, page.status.text())
        self.assertIs(data.plan["planning"], planned)
        self.assertTrue(data.inside[1].all())
        self.assertFalse(data.inside[[0, 2]].all())
        mask = layout.raster(c)
        for j in x:
            weights = np.repeat(rows[:, j], 3) / 36
            expected = static_sum(c, mask, [-20, 0, 20, 40, 60, 80], weights)
            cd = resist.measure(c, mask, resist.develop(c, expected, c["dose"]))["all"]["cd"]
            inside = data.inside[:, :, j]
            assert_allclose(data.grid["focus"][:, :, j][inside], 5*j, atol=1e-12)
            assert_allclose(data.grid["cd"][:, :, j][inside], cd, atol=1e-10, rtol=0)
            index = np.ravel_multi_index((1, 0, j), data.inside.shape)
            point = wafer_imaging.local(page.config(), data.plan, index)
            assert_allclose(point["image"], expected, atol=1e-12, rtol=0)
        self.assertGreater(np.ptp(data.grid["cd"][1, 0]), .5)

        w.nav.setCurrentIndex(0)
        w.settings.slit_column.setCurrentIndex(0)
        w.settings.map_panel.set_data(c["slit_map"][::-1], 2.5, None, True, column=0)
        w.settings.map_panel.changed.emit()
        w.nav.setCurrentIndex(2)
        self.assertEqual(page.config()["slit_map"], c["slit_map"][::-1])
        self.assertFalse(page.stale)
        self.assertTrue(page.exact.isEnabled() and page.csv.isEnabled())
        self.assertIs(scan.run(page.config(), grid="exposure", planned=planned)["planning"], planned)
        w.scanTabs.setCurrentIndex(0)
        rows[:, 0] = [0, 12]  # 只改非中心列，光强总和与中心列不变。
        w.plan.map_panel.set_data(rows.tolist(), 2.5, 1., True, column=None)
        w.plan.map_panel.changed.emit()
        w.scanTabs.setCurrentIndex(1)
        self.assertTrue(page.stale)
        self.assertFalse(page.exact.isEnabled() or page.csv.isEnabled())
        changed = page.config()
        index = np.ravel_multi_index((1, 0, 0), data.inside.shape)
        with self.assertRaises(ValueError):
            wafer_imaging.local(changed, data.plan, index)
        updated = scan.run(changed, grid="exposure", planned=planned)
        self.assertIsNot(updated["planning"], planned)
        local = wafer_imaging.local(changed, updated, index)
        self.assertAlmostEqual(local["cd"], data.grid["cd"][1, 0, -1], places=10)
        self.assertGreater(abs(local["cd"] - data.grid["cd"][1, 0, 0]), .5)

    def test_cache_distinguishes_position_of_only_lit_sample(self):
        # 去掉暗点后每列权重均为 [1]，波前和离焦也相同。仅漂移随亮点位置变化。
        rows = np.eye(3)[:, np.arange(13) % 3]
        p = dict(extent="single", surface="flat", samples=3, sub=1, focus_step=0.,
                 x_limit=0., y_limit=0., z_limit=0., mirror_gain=0.,
                 slit_map_on=True, slit_map=rows.tolist())
        # 无 ETC 的非零漂移路径内部使用双点光学模型，不能再叠加顶层五点矩阵。
        base = settings(size=256., scan_tilt=0., drift_x=9., scan_count=5,
                        slit_map_on=True, slit_map=np.ones((5, 13)).tolist())
        mask = layout.raster(base)
        image = optics.Optics(dict(base, scan_on=False), mask).image(30.)
        for scheme in ("0", "2"):
            with self.subTest(scheme=scheme):
                c = dict(base, scan12c=dict(p, scheme=scheme))
                plan = scan.run(c, grid="exposure")
                grid = wafer_imaging.run(c, plan)
                for j in range(3):
                    # H = −2/3、0、2/3，2 nm/格，对应 −3、0、3 格。
                    expected = np.roll(image, 3*(j-1), axis=1)
                    actual = wafer_imaging.local(c, plan, j)["image"]
                    assert_allclose(actual, expected, atol=1e-12, rtol=0)
                    dev = resist.develop(c, expected, c["dose"])
                    epe = resist.measure(c, mask, dev)["all"]["epe"]
                    assert_allclose(grid["epe"].reshape(-1, 13)[:, j::3], epe, atol=1e-10, rtol=0)
                self.assertGreater(np.ptp(grid["epe"]), 5.)

    def test_etc_weighted_z4_fit_and_corrected_image(self):
        # 只有一个执行器对 Z4 有单位响应，固定双台后静态正则最小二乘有解析解。
        matrix = np.zeros((64, 30))
        matrix[3, 0] = 1.
        rows = np.zeros((2, 64))
        rows[:, 3] = [-.2, .4]
        p = dict(extent="single", scheme="2", surface="flat", samples=2, profile="custom",
                 z_limit=0., x_limit=0., y_limit=0.,
                 objective_matrix=dict(units="normalized", values=matrix.tolist()))
        for text, ratio in [("1,6", [1, 6]), ("6,1", [6, 1])]:
            c = settings(field_coeff=rows.tolist(), scan12c=dict(p, weights=text))
            plan = scan.run(c, grid="exposure")
            weights = np.array(ratio) / 7
            shift = -(weights @ rows[:, 3]) / (1 + .002)
            self.assertAlmostEqual(plan["etc"].static[0], shift, places=12)
            mask = layout.raster(c)
            expected = np.zeros_like(mask, dtype=float)
            for row, z, weight in zip(rows, [0, 60], weights):
                cfg = dict(c, scan_on=False, field_coeff=[], coeff=row + shift*matrix[:, 0])
                expected += weight * optics.Optics(cfg, mask).image(z)
            local = wafer_imaging.local(c, plan, 0)
            assert_allclose(local["image"], expected, atol=1e-12, rtol=0)


if __name__ == "__main__":
    unittest.main()
