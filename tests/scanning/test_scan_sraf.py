"""扫描 ETC 和曝光共用原目标与仍存在的辅助层。"""
import csv
from io import StringIO
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from litho.imaging import layout, optics, resist
from litho.optimization import sraf_check
from litho.scanning import image_etc, scan, wafer_imaging
from litho.ui.scanning.wafer_ui import Results


def replay(**changes):
    c = dict(n=128, size=256., pattern="V", length=110., cd=20., count=1,
             dose=66.54, focus=-33.49, source="point", target="V",
             image_etc_on=True, image_etc_steps=9, image_epe_weight=0.,
             scan12c=dict(extent="single", scheme="1", surface="flat", samples=1))
    c.update(changes)
    goal = layout.raster(c)
    bars = layout.raster(dict(c, pattern="custom", layout=[[40, 0, 10, 110]]))
    return layout.replay(dict(c=c, goal=goal, sraf=bars, mask=np.maximum(goal, bars)))


class ScanSRAF(unittest.TestCase):
    def test_no_unsafe_focus_even_when_cd_improves(self):
        c = replay()
        mask = layout.raster(c)
        _, bars = layout.reference(c, mask)
        model = optics.Optics(c, mask)
        with patch.object(resist, "develop", wraps=resist.develop) as develop:
            grid = scan.run(c, grid="exposure")
            self.assertEqual(develop.call_count, 9)
        table = grid["image_etc"]
        peaks = sraf_check.check_window(c, model.images(table["focus_nm"]), [c["dose"]], bars, None)[:, 0]
        assert_allclose(table["sraf_peak"], peaks, atol=2e-15)
        assert_array_equal(table["valid"], peaks <= .9)
        self.assertEqual(np.argmin(abs(table["cd_nm"]-c["cd"])), 4)
        self.assertAlmostEqual(peaks[4], 1.035, places=3)
        self.assertEqual(table["target_focus_nm"], -45.)
        self.assertIn("SRAF", table["note"])
        old = dict(c, image_etc_on=False)
        base = wafer_imaging.local(old, scan.run(old, grid="exposure"), 123)
        self.assertAlmostEqual(base["sraf_peak"], .889, places=3)
        point = wafer_imaging.local(c, grid, 123)
        self.assertTrue(point["valid"])
        self.assertAlmostEqual(point["sraf_peak"], peaks[1])
        self.assertLess(point["sraf_peak"], .9)

    def test_z4_shifts_physical_focus_but_guard_uses_propagated_image(self):
        # 非零 Z4 打破正负物理离焦的对称性。查表横轴 − Z4 焦移才是实际传播离焦。
        for z4 in (.2, -.2):
            shift = 4*np.sqrt(3)*z4/.33**2
            c = replay(focus=-33.49-shift, coeff=(z4*np.eye(64)[3]).tolist())
            grid = scan.run(c, grid="exposure")
            table = grid["image_etc"]
            mask = layout.raster(c)
            _, bars = layout.reference(c, mask)
            images = optics.Optics(c, mask).images(table["focus_nm"]-shift)
            peaks = sraf_check.check_window(c, images, [c["dose"]], bars, None)[:, 0]
            assert_allclose(table["sraf_peak"], peaks, atol=1e-13, rtol=0)
            assert_array_equal(table["valid"], peaks <= .9)
            self.assertGreater(peaks[4], 1.)
            self.assertEqual(table["target_focus_nm"], np.copysign(45., z4))
            point = wafer_imaging.local(c, grid, 123)
            self.assertAlmostEqual(point["focus"]+shift, table["target_focus_nm"])
            self.assertAlmostEqual(point["effective_focus"], table["target_focus_nm"])
            self.assertAlmostEqual(point["sraf_peak"], .78590, places=4)
            self.assertTrue(point["valid"])
            self.assertEqual(wafer_imaging.run(c, grid)["stats"]["sraf_unsafe"], 0)

    def test_limited_stage_rejects_unsafe_interpolated_candidate(self):
        c = replay(focus=-25.)
        c["scan12c"].update(mode="z", z_limit=7.)
        plan = scan.run(c)
        table = plan["image_etc"]
        self.assertEqual(table["target_focus_nm"], -45.)
        # 行程限幅后只能到 -32 nm。直接插值得 0.89887，实际为 0.90115。
        self.assertLess(np.interp(-32., table["focus_nm"], table["sraf_peak"]), .9)
        limited = dict(c, focus=-32., image_etc_on=False)
        grid = scan.run(limited, grid="exposure")
        self.assertGreater(wafer_imaging.local(limited, grid, 123)["sraf_peak"], .9)
        self.assertEqual(table["sraf_rejected_fields"], 1)
        self.assertEqual(table["changed_fields"], 0)
        assert_allclose(plan["focus_ma"], -25.)

    def test_all_unsafe_fallback_map_cache_local_and_csv(self):
        c = replay(focus=0., dose=100.)
        events = []

        def progress(fraction, text):
            if fraction == 1.:
                events.append(text)

        plan = scan.run(c, progress)
        grid = scan.run(c, grid="exposure", planned=plan)
        table = plan["image_etc"]
        self.assertFalse(table["valid"].any())
        self.assertTrue(np.isnan(table["target_focus_nm"]))
        self.assertEqual(table["changed_fields"], 0)
        self.assertIn("保留几何", table["note"])
        with patch.object(resist, "develop", wraps=resist.develop) as develop:
            result = wafer_imaging.run(c, grid, progress)
            self.assertEqual(develop.call_count, 1)
        point = wafer_imaging.local(c, grid, 123, progress)
        self.assertEqual(len(events), 3)
        self.assertTrue(all("SRAF" in text for text in events))
        self.assertGreater(point["sraf_peak"], .9)
        self.assertFalse(point["valid"] or point["metrics"]["V"]["valid"])
        self.assertIn("SRAF", point["reason"])
        self.assertFalse(result["valid"].any())
        self.assertEqual(result["stats"]["sraf_unsafe"], 247)
        assert_allclose(result["sraf_peak"], point["sraf_peak"])
        data = Results(grid, result)
        self.assertTrue(np.isnan(data.values("cd")).all())
        stream = StringIO()
        data._write_csv(stream, None, None)
        row = next(csv.DictReader(stream.getvalue().splitlines()))
        self.assertEqual(row["测量有效"], "0")
        self.assertIn("SRAF", row["原因"])
        self.assertAlmostEqual(float(row["sraf_peak"]), point["sraf_peak"])

    def test_periodic_guard_exact_limit_and_stochastic_reference(self):
        c = replay(image_etc_on=False, focus=0., stochastic_on=True, seed=17)
        mask = layout.raster(c)
        bars = np.zeros_like(mask, bool)
        bars[0, 0] = True
        c["mask_reference"]["sraf"] = layout.pack_ink(bars, c["size"])
        grid = scan.run(c, grid="exposure")
        # 掩模中已删除的辅助条不需要检查。
        point = wafer_imaging.local(c, grid, 123)
        self.assertNotIn("sraf_peak", point)
        mask[0, 0] = 1.
        _, _, _, guard = image_etc.measurement_inputs(c, mask)
        self.assertEqual(guard.sum(), 9)
        self.assertTrue(guard[-1, -1])
        ref = np.zeros_like(mask)
        ref[-1, -1] = 9.
        dev = dict(reference=ref, latent=np.full_like(mask, 50.), threshold=10.)
        with patch.object(resist, "develop", return_value=dev), patch.object(
                resist, "measure", side_effect=lambda *_: {"V": dict(valid=True, cd=20., epe=0., ler=0., lwr=0.)}):
            self.assertTrue(wafer_imaging.local(c, grid, 123, mask=mask)["valid"])
            ref[-1, -1] = np.nextafter(9., 10.)
            self.assertFalse(wafer_imaging.local(c, grid, 123, mask=mask)["valid"])

    def test_etc_direction_follows_original_pattern(self):
        for c in (replay(target="H"), dict(replay(target="H"), pattern="V", mask_reference=None)):
            grid = scan.run(c, grid="exposure")
            table = grid["image_etc"]
            self.assertEqual(table["direction"], "V")
            self.assertTrue(table["valid"].any())
            point = wafer_imaging.local(c, grid, 123)
            self.assertTrue(point["valid"], point["reason"])
            self.assertEqual(point["cd"], point["metrics"]["V"]["cd"])
        c = dict(replay(), mask_reference=None, pattern="custom", target="H")
        self.assertEqual(scan.run(c)["image_etc"]["direction"], "all")


if __name__ == "__main__":
    unittest.main()
