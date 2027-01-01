"""曝光成像 / 光源与掩模优化 小规模联调与计时。项目根目录 PowerShell 下运行
$env:PYTHONPATH=".deps"; $env:QT_QPA_PLATFORM="offscreen"; python -B -m tools.regression
只在内存中构建样本。计时不设跨机器阈值，失败返回非零退出码。
"""
import json
import os
import unittest
from itertools import product
from statistics import median
from time import perf_counter

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import litho.cad.cad_ui as cad_ui
import litho.imaging.layout as layout
import litho.imaging.optics as optics
import litho.optimization.optimize as optimize
import litho.imaging.process as process
import litho.imaging.resist as resist
import litho.imaging.source as source
import litho.ui.imaging.source_ui as source_ui


def config(**kwargs):
    return dict(n=128, size=256, pattern="HV", target="both", cd=20, gap=24,
                count=3, length=110, source="disk", source_count=8, scan_count=3,
                focus=0, focus_span=40, focus_steps=3, dose=40, dose_mode="range",
                dose_min=30, dose_max=50, dose_steps=5, tolerance=.1, threshold=12,
                blur=2, resist_on=True, rounds=1, stochastic_on=False) | kwargs


def saved(c):
    return json.dumps(c, allow_nan=False, sort_keys=True)


class Regression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def edited(self):
        c = config(pattern="custom", layout=[], dose_mode="fixed", focus_span=0)
        original = saved(c)
        cad = cad_ui.Editor(None, c)
        try:
            cad.add([-36, 0, 16, 112, "rect"])
            cad.fields[2].setValue(24)
            cad.apply_box()
            cad.add([0, -44, 96, 24, "rect"])
            target = cad.config()
            cad.undo()
            self.assertEqual(len(cad.config()["layout"]["shapes"]), 1)
            self.assertEqual(saved(c), original)
        finally:
            cad.close()
        old = saved(target)
        editor = source_ui.Editor(None, target)
        try:
            editor.show()
            self.app.processEvents()
            editor.clear()
            self.assertFalse(editor.ok.isEnabled())
            w = editor.canvas
            mid = QPoint(w.width() // 2, w.height() // 2)
            r = round(.62*w.scale())
            for dx, dy in [(0, 0), (r, 0), (-r, 0), (0, r), (0, -r)]:
                QTest.mouseClick(w, Qt.LeftButton, pos=mid+QPoint(dx, dy))
            QTest.mouseClick(w, Qt.RightButton, pos=mid)
            self.assertEqual(len(editor.points), 4)
            editor.undo()
            self.assertTrue(editor.ok.isEnabled())
            result = json.loads(saved(editor.config()))
            self.assertEqual(saved(target), old)
        finally:
            editor.close()
        self.assertEqual(source.samples(result).shape, (5, 3))
        self.assertEqual(layout.raster(result).sum(), (112+96-24)*24/4)
        return result

    def check_image(self, a, n, bounded=False):
        self.assertEqual(a.shape, (n, n))
        self.assertEqual(a.dtype, np.float64)
        self.assertTrue(np.isfinite(a).all())
        self.assertGreaterEqual(a.min(), -1e-12)
        if bounded:
            self.assertLessEqual(a.max(), 1+1e-12)

    def test_12a(self):
        for opts in [dict(dose_steps=11, focus_span=20), dict(n=256, size=320, source="ring", target="H",
                                  wavelength=13.6, coeff=[0]*4+[.25]+[0]*59),
                     dict(target="V", source="quad", radius=0, dose_mode="auto"),
                     dict(pattern="H", dose_mode="fixed", focus_span=0, focus=-15)]:
            with self.subTest(**opts):
                c = config(**opts)
                old = saved(c)
                mask = layout.raster(c)
                self.check_image(mask, c["n"], True)
                progress = []
                start = perf_counter()
                out = process.run(c, mask, lambda f, msg: progress.append(f), lambda: False)
                elapsed = perf_counter()-start
                self.assertEqual(saved(c), old)
                self.assertEqual(progress, sorted(progress))
                self.assertEqual(progress[-1], 1)
                self.assertTrue(all(0 <= x <= 1 for x in progress))
                f, d = out["focus"], out["dose"]
                expected = np.linspace(-c["focus_span"], c["focus_span"], 3) if c["focus_span"] else [c["focus"]]
                np.testing.assert_allclose(f, expected)
                if c["dose_mode"] != "auto":
                    np.testing.assert_allclose(d, [40] if c["dose_mode"] == "fixed"
                                               else np.linspace(30, 50, c["dose_steps"]))
                self.assertTrue(np.isfinite(d).all() and (d > 0).all() and (np.diff(d) > 0).all())
                shape = len(f), len(d)
                for key in ("cd", "ler", "lwr", "epe", "error", "passed"):
                    self.assertEqual(out[key].shape, shape)
                self.assertEqual(out["images"].shape, (len(f), c["n"], c["n"]))
                engine = optics.Optics(c, mask)
                errors = np.full(shape, np.inf)
                passed = np.zeros(shape, dtype=bool)
                lower = c["cd"] * (1 - c["tolerance"])
                upper = c["cd"] * (1 + c["tolerance"])
                dirs = "HV" if c["target"] == "both" and c["pattern"] == "HV" else (
                    c["pattern"] if c["pattern"] != "HV" else c["target"])
                for i, z in enumerate(f):
                    image = engine.image(z)
                    self.check_image(image, c["n"])
                    np.testing.assert_allclose(out["images"][i], image, atol=1e-12)
                    for j, dose in enumerate(d):
                        m = resist.measure(c, mask, resist.develop(c, image, dose))
                        if not all(m[k]["valid"] for k in dirs):
                            for key in ("cd", "ler", "lwr", "epe"):
                                self.assertTrue(np.isnan(out[key][i, j]), (i, j, key))
                            continue
                        # 由独立显影的单线极值计算期望误差，不从待测矩阵反推。
                        widths = [m[k][key] for k in dirs for key in ("cd_min", "cd_max")]
                        self.assertTrue(np.isfinite(widths).all(), (i, j, widths))
                        worst = max(widths, key=lambda w: abs(w - c["cd"]))
                        self.assertAlmostEqual(out["cd"][i, j], worst)
                        errors[i, j] = abs(worst - c["cd"]) / c["cd"]
                        passed[i, j] = all(lower <= w <= upper for w in widths)
                        for key in ("ler", "lwr", "epe"):
                            value = max((m[k][key] for k in dirs), key=abs)
                            self.assertTrue(np.isfinite(value))
                            self.assertAlmostEqual(out[key][i, j], value)
                np.testing.assert_allclose(out["error"], errors, rtol=1e-11, atol=1e-12)
                np.testing.assert_array_equal(out["passed"], passed)
                self.assertEqual(out["found"], np.isfinite(errors).any())
                i, j = out["best"]
                self.assertTrue(np.isfinite(errors[i, j]))
                self.assertAlmostEqual(errors[i, j], errors.min())
                if passed[i, j]:
                    ids = np.flatnonzero(passed[:, j])
                    block = next(b for b in np.split(ids, np.where(np.diff(ids)>1)[0]+1) if i in b)
                    self.assertAlmostEqual(out["dof"], f[block[-1]]-f[block[0]])
                else:
                    self.assertEqual(out["dof"], 0.)
                print(f"曝光成像 {dirs} {c['n']} {shape} {elapsed*1000:.1f} ms "
                      f"最佳 CD {out['cd'][i,j]:.3f} nm，焦深 {out['dof']} nm", flush=True)

    def test_12a_single_line_failure(self):
        """同一焦面下分别覆盖单向失效和双向均值合格但单线超差。"""
        c = config(focus_span=0, dose_min=34, dose_max=44, dose_steps=2)
        mask = layout.raster(c)
        image = optics.Optics(c, mask).image(0.)
        weak = resist.measure(c, mask, resist.develop(c, image, 34))
        self.assertTrue(weak["H"]["valid"])
        self.assertFalse(weak["V"]["valid"])
        strong = resist.measure(c, mask, resist.develop(c, image, 44))
        for k in "HV":
            self.assertTrue(strong[k]["valid"])
            self.assertTrue(18 <= strong[k]["cd"] <= 22)
        self.assertGreater(strong["H"]["cd_max"], 22)
        out = process.run(c, mask)
        self.assertFalse(out["passed"].any())
        self.assertTrue(np.isnan(out["cd"][0, 0]))
        self.assertEqual(out["error"][0, 0], np.inf)
        self.assertAlmostEqual(out["cd"][0, 1], strong["H"]["cd_max"])
        self.assertTrue(out["found"])
        self.assertEqual(out["best"], (0, 1))
        self.assertEqual(out["dof"], 0.)

    def test_12b(self):
        edited = self.edited()
        cases = [(128, *flags) for flags in product((False, True), repeat=3)]
        for n, smo, opc, sraf in cases + [(256, True, True, True)]:
            with self.subTest(n=n, smo=smo, opc=opc, sraf=sraf):
                c = dict(edited, smo_on=smo, opc_on=opc, sraf_on=sraf)
                if n == 256:
                    c.update(n=256, opt_df=20, opt_de=.08)
                old = saved(c)
                goal = layout.raster(c)
                log = []
                start = perf_counter()
                r = optimize.run(c, goal, lambda f, msg: log.append(f), lambda: False)
                elapsed = perf_counter()-start
                self.assertEqual(log, sorted(log))
                self.assertEqual((log[0], log[-1]), (0, 1))
                self.assertEqual(saved(c), old)
                np.testing.assert_array_equal(goal, layout.raster(c))
                self.check_image(r["mask"], c["n"], True)
                points = np.asarray(r["source_points"])
                self.assertAlmostEqual(points[:, 2].sum(), 1)
                self.assertTrue((points[:, 2] >= 0).all())
                if not smo:
                    np.testing.assert_allclose(points, source.samples(c))
                if not opc:
                    np.testing.assert_array_equal(r["mask"], np.maximum(goal, r["sraf"]))
                if not sraf:
                    self.assertFalse(r["sraf"].any())
                saved(r["history"])
                self.assertEqual(len(r["history"]), 1+sum((smo, opc, sraf)))
                for key in ("loss", "full_error_nm2", "full_worst_nm2"):
                    self.assertTrue((np.diff([x[key] for x in r["history"]]) <= 0).all())
                before = optics.Optics(c, goal).image(c["focus"])
                printed = resist.develop(c, before, c["dose"])["binary"]
                pixel_area = (c["size"]/n)**2
                self.assertEqual(np.count_nonzero(printed != (goal >= .5))*pixel_area,
                                 r["before"]["full_error_nm2"])
                cfg = json.loads(saved(dict(c, source="custom", source_points=r["source_points"])))
                engine = optics.Optics(cfg, r["mask"])
                conditions = r["after"]["conditions"]
                self.assertEqual(len(conditions), 9 if "opt_df" in c else 1)
                for item in conditions:
                    image = engine.image(item["focus"])
                    dev = resist.develop(cfg, image, item["dose"])
                    self.check_image(dev["resist"], c["n"], True)
                    self.assertEqual(dev["binary"].dtype, np.bool_)
                    self.assertFalse(dev["binary"][r["sraf"]].any())
                    area = np.count_nonzero(dev["binary"] != (goal >= .5))*pixel_area
                    self.assertEqual(area, item["full_error_nm2"])
                out = process.run(cfg, r["mask"], target_mask=goal)
                np.testing.assert_allclose(out["images"][0], engine.image(c["focus"]), atol=1e-12)
                nominal = resist.develop(cfg, out["images"][0], cfg["dose"])
                measured = resist.measure(cfg, goal, nominal)["all"]
                if measured["valid"]:
                    self.assertAlmostEqual(out["epe"][0, 0], measured["epe"])
                else:
                    self.assertFalse(out["passed"].any())
                print(f"光源与掩模优化 {int(smo)}{int(opc)}{int(sraf)} {c['n']} {elapsed*1000:.1f} ms "
                      f"错印 {r['before']['error_nm2']:g} -> {r['after']['error_nm2']:g} nm^2", flush=True)

    def test_boundaries(self):
        c = config(source="point")
        a = layout.raster(c)
        for key, action in [
            ("HV 超宽", lambda: layout.raster(dict(c, length=116))),
            ("零总权", lambda: source.samples(dict(source="custom", source_points=[[0, 0, 0]]))),
            ("越瞳", lambda: source.samples(dict(source="custom", source_points=[[1.001, 0, 1]]))),
            ("非有限光强", lambda: resist.develop(c, a*np.nan, 40)),
            ("负剂量", lambda: resist.develop(c, a, -1)),
            ("反向剂量", lambda: process.run(dict(c, dose_max=29), a)),
            ("无限离焦", lambda: optimize.run(dict(c, focus=np.inf), a, None, None)),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                action()
        for module in (process, optimize):
            with self.subTest(module=module.__name__), self.assertRaises(InterruptedError):
                module.run(c, a, lambda *_: None, lambda: True)
        p = source.samples(dict(source="custom", source_points=[[1, 0, 1e308], [-1, 0, 1e308]]))
        np.testing.assert_allclose(p[:, 2], [.5, .5])
        dark = process.run(dict(c, dose_mode="auto"), a*0)
        self.assertFalse(dark["found"])
        self.assertEqual(dark["dof"], 0.)
        self.assertFalse(dark["passed"].any())
        self.assertFalse(resist.develop(c, a, 0)["binary"].any())

    def test_process_defaults(self):
        c = dict(n=128, focus_steps=1, dose_mode="fixed")
        process.run(c, layout.raster(c), lambda *_: None, lambda: False)

    def test_dof_type(self):
        for opts in [dict(focus_span=0), dict(dose_mode="fixed", dose=.1)]:
            with self.subTest(**opts):
                c = config(**opts)
                self.assertIsInstance(process.run(c, layout.raster(c))["dof"], float)

    def test_timing(self):
        for n in (128, 256, 512):
            with self.subTest(n=n):
                c = config(n=n)
                a = layout.raster(c)
                cold, warm = [], []
                for _ in range(3):
                    start = perf_counter()
                    engine = optics.Optics(c, a)
                    first = engine.image(0)
                    split = perf_counter()
                    again = engine.image(0)
                    end = perf_counter()
                    cold.append((split-start)*1000)
                    warm.append((end-split)*1000)
                    np.testing.assert_allclose(first, again, atol=1e-12)
                weights = source.samples(c)[:, 2]
                ref = np.einsum("i,ijk->jk", weights, engine.components(0))
                np.testing.assert_allclose(first, ref, atol=1e-12)
                print(f"{n}^2 {len(weights)} 源，3 次中位数，构建及首图 {median(cold):.2f} ms，"
                      f"同焦复算 {median(warm):.2f} ms", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
