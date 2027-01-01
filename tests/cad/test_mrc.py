"""有限窗口 MRC 的解析图形、二值输入、报告与 CAD 交互回归。"""
import csv
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication, QFileDialog
from scipy import ndimage as ndi

from litho.cad import drc_ui
from litho.cad.mrc import Rules, check_layout, check_mask, export_report
from litho.imaging import layout
from tests._paths import temporary_directory


def custom(*rows):
    return dict(n=64, size=64, pattern="custom", layout=list(rows))


def sites(result, kind):
    return [s for s in result["sites"] if s.kind == kind]


class MaskTests(unittest.TestCase):
    def test_optimized_mask_rectangular_and_read_only(self):
        a = np.zeros((12, 20), float)
        a[1:9, 3:5] = 1
        a[1:9, 8:11] = 1
        a.setflags(write=False)
        result = check_mask(a, .1, Rules(width=.2, gap=.3, island=.16, margin=.1))
        self.assertAlmostEqual(result["width"], .2)
        self.assertAlmostEqual(result["gap"], .3)
        self.assertAlmostEqual(result["margin"], .1)
        self.assertEqual(sum(result["counts"].values()), 0)
        self.assertAlmostEqual(result["area"], .4)
        self.assertAlmostEqual(result["perimeter"], 4.2)
        self.assertFalse(np.shares_memory(a, result["mask"]))
        self.assertIn("矢量尖角", result["skipped"])
        self.assertIn("裁切", result["skipped"])
        result = check_mask(a, .1, Rules(width=.21, gap=.31))
        line, = sites(result, "线宽")
        self.assertAlmostEqual(line.x, -.65)
        self.assertAlmostEqual(line.y, -.45)
        self.assertEqual(result["counts"]["间距"], 1)
        self.assertEqual(result["counts"]["内凹缺口"], 0)

    def test_hole_notch_spur(self):
        a = np.zeros((36, 42), bool)
        a[6:28, 6:32] = True
        a[28:31, 13:15] = True
        a[6:12, 17:19] = False
        a[16:19, 11:14] = False
        for mask in (a, a.T, a[::-1, ::-1]):
            r = check_mask(mask, .5, Rules(hole=3, notch=1.1, burr=2))
            self.assertEqual(r["holes"], 1)
            self.assertEqual(r["counts"]["间距"], 2)
            for name, value in (("孔洞", 2.25), ("内凹缺口", 1), ("毛刺", 1)):
                site, = sites(r, name)
                self.assertEqual(site.value, value)
                self.assertEqual(site.unit, "nm²" if name == "孔洞" else "nm")
            r = check_mask(mask, .5, Rules(hole=2.25, notch=1, burr=1))
            for name in ("孔洞", "毛刺", "内凹缺口"):
                self.assertEqual(r["counts"][name], 0)

    def test_no_hole_with_diagonal_escape_or_virtual_seam(self):
        a = np.ones((5, 5), bool)
        a[0, 0] = a[1, 1] = a[2, 2] = False
        r = check_mask(a, 1, Rules(margin=0))
        self.assertEqual(r["holes"], 0)
        self.assertEqual(r["counts"]["点接触"], 2)
        self.assertEqual(r["counts"]["边界"], 1)
        a.fill(False)
        a[2, 0] = a[2, -1] = True
        self.assertEqual(check_mask(a, 1)["components"], 2)
        self.assertEqual(check_mask([[0]], 1)["sites"], [])
        self.assertEqual(check_mask([[1]], 1)["perimeter"], 4)

    def test_corners_radius_and_grid(self):
        a = np.zeros((32, 32), bool)
        a[8:24, 8:24] = True
        r = check_mask(a, .5, Rules(angle=90, radius=1, grid=1))
        for kind in ("尖角", "曲率半径", "格点"):
            self.assertEqual(r["counts"][kind], 0)
        r = check_mask(a, .5, Rules(angle=91, radius=1.1, grid=3))
        self.assertEqual(r["counts"]["曲率半径"], 4)
        self.assertEqual(r["counts"]["尖角"], 4)
        self.assertEqual(r["counts"]["格点"], 4)
        self.assertEqual({s.value for s in sites(r, "尖角")}, {90})
        self.assertEqual({s.unit for s in sites(r, "尖角")}, {"°"})
        self.assertAlmostEqual(sites(r, "曲率半径")[0].value, 1.5/np.sqrt(2), places=6)
        self.assertEqual({abs(s.x) for s in sites(r, "格点")}, {4})
        self.assertEqual({s.value for s in sites(r, "格点")}, {1})
        self.assertEqual(check_mask([[1]], 1, Rules(grid=1))["counts"]["格点"], 4)

    def test_random_transpose_holes_and_run_minima(self):
        rng = np.random.default_rng(220)
        rules = Rules(grid=.6, radius=1, angle=110, burr=2)
        for _ in range(24):
            mask = rng.random(rng.integers(1, 35, 2)) < rng.random()
            r = check_mask(mask, .5, rules)
            self.assertEqual(r["counts"], check_mask(mask.T, .5, rules)["counts"])
            eight = np.ones((3, 3), bool)
            filled = ndi.binary_fill_holes(mask, structure=eight)
            self.assertEqual(r["holes"], ndi.label(filled & ~mask, eight)[1])
            widths, gaps = [], []
            for view in (mask, mask.T):
                for row in view:
                    cuts = np.r_[0, np.flatnonzero(row[1:] != row[:-1])+1, len(row)]
                    for left, right in zip(cuts[:-1], cuts[1:]):
                        if row[left]:
                            widths.append((right-left)*.5)
                        elif left and right < len(row):
                            gaps.append((right-left)*.5)
            self.assertEqual(r["width"], min(widths, default=None))
            self.assertEqual(r["gap"], min(gaps, default=None))

    def test_reject_invalid(self):
        for a in ([], [1], [[-1]], [[.5]], [[np.nan]], np.ones((4097, 1)), [["0"]]):
            with self.assertRaises(ValueError):
                check_mask(a, 1)
        for dx in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                check_mask([[1]], dx)
        for kw in (dict(width=-1), dict(grid=np.nan), dict(angle=181)):
            with self.assertRaises(ValueError):
                Rules(**kw)
        with self.assertRaises(ValueError):
            check_mask([[1]], 1, limit=0)


class VectorTests(unittest.TestCase):
    def test_diagonal_and_subpixel(self):
        c = custom([-4, -4, 8, 8], {"points": [[3, 4], [9, 4], [9, 8], [3, 8]]})
        self.assertIsNone(check_layout(c)["gap"])
        self.assertEqual(check_layout(c, Rules(gap=5))["counts"]["矩形间距"], 0)
        r = check_layout(c, Rules(gap=5.1))
        s, = sites(r, "矩形间距")
        self.assertEqual((s.x, s.y, s.value, s.source), (1.5, 2, 5, "矢量"))
        r = check_layout(custom([0, 0, .2, 12]), Rules(grid=1))
        self.assertIsNone(r["width"])
        self.assertEqual(r["counts"]["矢量最小尺寸"], 1)
        self.assertEqual(r["counts"]["矢量格点"], 4)
        self.assertEqual(r["counts"]["格点"], 0)

    def test_curvature_degeneracy_short_edges_and_winding(self):
        pts = [[-6, -4], [6, -4], [6, 6], [1, 6], [0, 0], [-1, 6], [-6, 6]]
        for points in (pts, pts[::-1]):
            c = custom({"points": points+[points[0]]}, [18, 0, 16, 4, "ellipse"],
                       {"points": [[0, 0], [1, 0], [2, 0]]})
            r = check_layout(c, Rules(edge=2, radius=1, angle=45))
            self.assertEqual(r["counts"]["退化图元"], 1)
            self.assertEqual(r["counts"]["短边"], 2)
            s, = sites(r, "矢量尖角")
            self.assertIn("内凹", s.detail)
            self.assertAlmostEqual(s.value, np.degrees(2*np.arctan(1/6)))
            e, = sites(r, "椭圆曲率半径")
            self.assertEqual((e.x, e.y, e.value), (26, 0, .5))

    def test_dense_pair_skip_is_explicit(self):
        c = custom(*([[0, 0, 2, 4]]*4500))
        r = check_layout(c, Rules(angle=0))
        self.assertIn("候选", r["skipped"]["矩形间距"])
        self.assertEqual(r["counts"]["矢量最小尺寸"], 4500)
        self.assertEqual(r["truncated"]["矢量最小尺寸"], 4400)
        self.assertEqual(r["components"], 1)

    def test_mixed_and_reference(self):
        ink = np.zeros((64, 64), bool)
        ink[26:33, 32:44] = True
        c = dict(custom(), layout=dict(shapes=[[0, 0, 10, 16], [3, 0, 2, 9]],
                                       ink=layout.pack_ink(ink, 64)))
        original = json.dumps(c)
        r = check_layout(c)
        self.assertEqual(r["input"], "矢量与位图")
        self.assertEqual(r["counts"]["矩形间距"], 0)
        self.assertEqual(r["counts"]["矢量最小尺寸"], 1)
        np.testing.assert_array_equal(r["mask"], layout.raster(c))
        self.assertEqual(json.dumps(c), original)


class ReportTests(unittest.TestCase):
    def test_truncation_csv_json(self):
        a = np.indices((24, 24)).sum(axis=0) % 2
        r = check_mask(a, 1, Rules(grid=5), limit=2)
        self.assertEqual(r["counts"]["孤岛"], 288)
        self.assertEqual(r["truncated"]["孤岛"], 286)
        self.assertEqual(len(sites(r, "格点")), 2)
        with temporary_directory() as folder:
            path = Path(folder)/"检查.json"
            export_report(r, path)
            doc = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn("mask", doc)
            self.assertEqual(doc["shape"], [24, 24])
            self.assertEqual(doc["counts"], r["counts"])
            self.assertEqual(doc["rules"]["grid"], 5)
            path = path.with_suffix(".csv")
            export_report(r, path)
            with path.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual({row["规则"] for row in rows}, set(r["counts"]))
            islands = [row for row in rows if row["规则"] == "孤岛"]
            self.assertEqual(len(islands), 2)
            self.assertEqual(islands[0]["省略"], "286")
            self.assertEqual(islands[0]["单位"], "nm²")
            with self.assertRaises(ValueError):
                export_report(r, path.with_suffix(".txt"))

    def test_filter_locate_dirty_and_export_all(self):
        app = QApplication.instance() or QApplication([])
        d = drc_ui.Dialog(None, custom([0, 0, 8, 16], [14, 0, 4, 20]))
        self.addCleanup(d.close)
        d.show()
        app.processEvents()
        self.assertIn("计算光刻研究工具", d.windowTitle())
        d.filter.setCurrentIndex(d.filter.findData("矩形间距"))
        self.assertEqual(d.table.rowCount(), 1)
        d.select(0)
        self.assertEqual(d.view.zoom, 4)
        self.assertIn("矢量", d.detail.text())
        self.assertEqual(d.table.item(0, 5).text(), "矢量")
        d.fields["gap"].setValue(8)
        self.assertFalse(d.export.isEnabled())
        self.assertFalse(d.export_one.isEnabled())
        d.run.click()
        self.assertEqual(d.filter.currentData(), "矩形间距")
        self.assertEqual(d.table.rowCount(), 0)
        self.assertTrue(d.export.isEnabled())
        with temporary_directory() as folder:
            path = Path(folder)/"选中.json"
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "JSON")):
                d.export.click()
            doc = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(doc["rules"]["gap"], 8)
            self.assertIn("线宽", {s["kind"] for s in doc["sites"]})
            self.assertTrue(d.export_one.isEnabled())
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "JSON")):
                d.export_one.click()
            doc = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(doc["counts"], {"矩形间距": 0})
            self.assertEqual(doc["sites"], [])


if __name__ == "__main__":
    unittest.main()
