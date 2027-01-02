"""python -B -m unittest tests.core.test_budget_export"""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtGui import QImage

from litho.core import desktop_io


def report(method, focus):
    # 末点为暗点。前两点的光强权重为 1:4，单轴运动抖动为 2 nm。
    best = np.array([-8., 2., np.nan])
    xyz = np.column_stack(([-3., 4.5, np.nan], [-4., 6., np.nan], focus - best))
    mean = np.array([3., 4., focus])
    sigma = np.array([3., 4., 4.])
    base = dict(name="波前", mean_nm=mean, sigma_nm=sigma, variance_nm2=sigma**2, xyz_nm=xyz)
    jitter = dict(name="运动抖动", mean_nm=np.zeros(3), sigma_nm=np.array([2., 2., 0.]),
                  variance_nm2=np.array([4., 4., 0.]), xyz_nm=np.zeros_like(xyz))
    r = dict(method=method, focus_nm=focus, y_mm=np.array([-1., 0., 1.]),
             weights=np.array([.2, .8, 0.]), xyz_nm=xyz, best_nm=best,
             status=["有效", "有效", "暗点"], mean_nm=mean, sigma_nm=sigma,
             combined_nm=np.sqrt(sigma**2 + jitter["variance_nm2"]),
             cov_nm2=np.outer(sigma, sigma), parts=[base, jitter],
             notes=["预算说明"], kernel_notes=["核说明"])
    if method == "geometry":
        r["modes"] = [dict(base, name="Z4")]
    else:
        coating = dict(name="镀膜, Y 漂移", mean_nm=np.array([0., -1.25, 0.]),
                       sigma_nm=np.array([0., .5, 0.]), variance_nm2=np.array([0., -2., 0.]),
                       xyz_nm=np.array([[0., -.25, 0.], [0., -1.5, 0.], [0., np.nan, 0.]]))
        r["parts"] = [dict(base, mean_nm=mean - coating["mean_nm"],
                           sigma_nm=sigma + coating["sigma_nm"], xyz_nm=xyz - coating["xyz_nm"],
                           variance_nm2=sigma**2 - coating["variance_nm2"]), coating, jitter]
        r.update(span_nm=40., steps=np.int64(9))
    return r


def rows(folder, filename):
    with (folder / filename).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class BudgetExport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        a = np.zeros((1, 1))
        self.result = dict(images=a[None], focus=[10.], dose=[30.], best=(0, 0), found=True,
                           limits=[10., 10.], clipped=False, cd=a, ler=a, lwr=a, epe=a, passed=a > 0)
        self.record = dict(original={}, c={}, result=self.result, opt=None, kind="single",
                           seconds=1., mask=a, goal=a, sraf=a)
        self.image = QImage(1, 1, QImage.Format.Format_ARGB32)
        self.image.fill(0)

    def export(self):
        return desktop_io.export_results(self.folder, self.record, {}, 10., 30., self.image,
                                         lambda *_: None, lambda: False)

    def read(self, out, filename):
        return json.loads((out / filename).read_bytes(), parse_constant=self.fail)

    def test_changed_focus_and_separate_methods(self):
        nominal = report("geometry", 0.)
        optical = report("optical", -5.)
        self.result.update(slit_budget=nominal, slit_optical=optical)
        budget = Mock()
        budget.at_focus.return_value = report("geometry", 10.)
        with patch.dict("sys.modules", {"litho.imaging.slit_budget": budget}):
            out = self.export()
        budget.at_focus.assert_called_once_with(nominal, 10.)
        self.assertEqual(nominal["focus_nm"], 0.)
        self.assertNotIn("is_current_focus", optical)
        self.assertTrue(np.isnan(optical["xyz_nm"][-1, 1]))

        full = self.read(out, "slit_budget.json")
        self.assertEqual(full["selected_focus_nm"], 10.)
        self.assertEqual(full["geometry"]["xyz_nm"][0], [-3., -4., 18.])
        self.assertEqual(full["geometry"]["modes"][0]["xyz_nm"][-1], [None]*3)
        self.assertEqual(full["optical"]["parts"][1]["xyz_nm"][1][1], -1.5)
        self.assertEqual(full["optical"]["kernel_notes"], ["核说明"])
        self.assertEqual(full["optical"]["notes"], ["预算说明"])
        self.assertEqual(full["optical"]["cov_nm2"][0][1], 12.)
        summary = self.read(out, "summary.json")["slit_budget"]
        g, o = summary["geometry"], summary["optical"]
        self.assertEqual(g["mean_nm"], [3., 4., 10.])
        self.assertEqual(g["sigma_nm"], [3., 4., 4.])
        self.assertEqual((g["overlay_xy_nm"], g["sigma_xy_nm"]), (5., 5.))
        self.assertAlmostEqual(g["horizontal_blur_nm"], np.sqrt(33.))
        self.assertEqual((g["defocus_nm"], g["vertical_blur_nm"]), (10., 4.))
        self.assertTrue(g["is_current_focus"])
        self.assertFalse(o["is_current_focus"])
        self.assertEqual((o["focus_nm"], o["defocus_nm"], o["span_nm"], o["steps"]), (-5., -5., 40., 9))
        self.assertNotIn("parts", o)

        points = rows(out, "slit_points.csv")
        self.assertEqual(len(points), 6)
        self.assertEqual([p["weight"] for p in points[:3]], ["0.2", "0.8", "0.0"])
        self.assertEqual((points[0]["defocus_z_nm"], points[3]["defocus_z_nm"]), ("18.0", "3.0"))
        self.assertEqual((points[2]["status"], points[2]["best_focus_nm"]), ("暗点", ""))
        self.assertEqual((points[3]["focus_nm"], points[3]["is_current_focus"]), ("-5.0", "False"))
        parts = rows(out, "slit_contributions.csv")
        self.assertEqual([(p["group"], p["name"]) for p in parts[:3]],
                         [("parts", "波前"), ("parts", "运动抖动"), ("modes", "Z4")])
        self.assertEqual([p["name"] for p in parts[3:]], ["波前", "镀膜, Y 漂移", "运动抖动"])
        self.assertEqual((parts[4]["method"], parts[4]["mean_y_nm"], parts[4]["sigma_y_nm"],
                          parts[4]["variance_y_nm2"]), ("optical", "-1.25", "0.5", "-2.0"))
        self.assertAlmostEqual(sum(float(p["variance_y_nm2"]) for p in parts[3:]), o["combined_nm"][1]**2)

    def test_current_optical_with_unmeasurable_axis(self):
        optical = report("optical", 10.)
        for key in ("mean_nm", "sigma_nm", "combined_nm"):
            optical[key][0] = np.nan
        optical["parts"][1]["variance_nm2"][0] = np.nan
        optical["cov_nm2"][0, :] = np.nan
        self.result["slit_optical"] = optical
        out = self.export()
        full = self.read(out, "slit_budget.json")
        self.assertNotIn("geometry", full)
        self.assertEqual(full["optical"]["cov_nm2"][0], [None]*3)
        self.assertIsNone(full["optical"]["parts"][1]["variance_nm2"][0])
        o = self.read(out, "summary.json")["slit_budget"]["optical"]
        self.assertTrue(o["is_current_focus"])
        self.assertEqual(o["mean_nm"], [None, 4., 10.])
        for key in ("overlay_xy_nm", "sigma_xy_nm", "horizontal_blur_nm"):
            self.assertIsNone(o[key])
        self.assertEqual(rows(out, "slit_contributions.csv")[1]["variance_x_nm2"], "")

    def test_geometry_only(self):
        self.result["slit_budget"] = report("geometry", 10.)
        out = self.export()
        self.assertEqual(set(self.read(out, "summary.json")["slit_budget"]), {"geometry"})
        self.assertNotIn("optical", self.read(out, "slit_budget.json"))
        self.assertEqual(len(rows(out, "slit_points.csv")), 3)

    def test_mismatched_points_abort_export(self):
        self.result["slit_budget"] = dict(report("geometry", 10.), status=["有效"])
        with self.assertRaises(ValueError):
            self.export()
        self.assertEqual(list(self.folder.iterdir()), [])
