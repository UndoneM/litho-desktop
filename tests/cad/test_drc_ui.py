"""离屏验证 CAD 栅格计量和定位。"""
import json
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import litho.cad.drc_ui as drc
import litho.imaging.layout as layout


def custom(*rows):
    return dict(n=128, size=128, pattern="custom", layout=list(rows))


class GeometryTests(unittest.TestCase):
    def test_parallel_lines(self):
        for rotate in (False, True):
            shapes = [[-4, 12, 6, 24], [5, 12, 6, 24]]
            if rotate:
                shapes = [[y, x, h, w] for x, y, w, h in shapes]
            c = custom(*shapes)
            r = drc.analyze(c, width=7, gap=4)
            self.assertEqual((r["width"], r["gap"], r["margin"]), (6, 3, 40))
            self.assertEqual((r["area"], r["perimeter"], r["components"]), (288, 120, 2))
            self.assertEqual(r["counts"]["间距"], 1)
            self.assertEqual(r["counts"]["线宽"], 2)
            self.assertFalse(sum(drc.analyze(c, width=6, gap=3)["counts"].values()))

    def test_edge_and_clip(self):
        c = custom([62, 0, 4, 10], [-63, 20, 6, 8],
                   {"points": [[80, 20], [90, 30], [85, 25]]})
        r = drc.analyze(c, margin=0)
        self.assertEqual(r["counts"]["边界"], 2)
        self.assertEqual(r["counts"]["裁切"], 2)
        self.assertEqual(r["margin"], 0)
        self.assertEqual([(s.x, s.value) for s in r["sites"] if s.kind == "裁切"],
                         [(-64, 2), (64, 26)])

    def test_bitmap_and_four_neighbors(self):
        bits = np.zeros((256, 256), bool)
        bits[128, 128] = bits[129, 129] = bits[0, 0] = True
        c = custom()
        c["layout"] = {"ink": layout.pack_ink(bits, 256)}
        r = drc.analyze(c, island=2)
        self.assertEqual(r["components"], 2)
        self.assertEqual(r["counts"]["裁切"], 1)
        self.assertEqual([(s.x, s.y) for s in r["sites"] if s.kind == "孤岛"],
                         [(.5, .5), (1.5, 1.5)])
        self.assertIsNone(r["gap"])

    def test_scale_and_hole(self):
        bits = np.zeros((128, 128), bool)
        bits[10:20, 10:20] = True
        bits[13:17, 13:17] = False
        c = dict(custom(), size=64, layout={"ink": layout.pack_ink(bits, 64)})
        r = drc.analyze(c)
        self.assertEqual((r["width"], r["gap"], r["area"], r["perimeter"]),
                         (1.5, 2, 21, 28))

    def test_empty_and_standard(self):
        r = drc.analyze(custom())
        self.assertEqual(r["sites"], [])
        self.assertIsNone(r["width"])
        self.assertIsNone(r["margin"])
        self.assertEqual(drc.analyze({"pattern": "V"})["gap"], 24)

    def test_limited_sites(self):
        bits = np.indices((128, 128)).sum(axis=0) % 2
        r = drc.analyze(dict(custom(), layout={"ink": layout.pack_ink(bits, 128)}))
        self.assertEqual(r["counts"]["孤岛"], 8192)
        self.assertEqual(sum(s.kind == "孤岛" for s in r["sites"]), 100)


class DialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_measurement_labels(self):
        d = drc.Dialog(None, custom([-4, 12, 6, 24], [5, 12, 6, 24]))
        self.addCleanup(d.close)
        summary = d.summary.text()
        for term in ("像素步长 1 nm", f"亮区面积占比 {2*6*24/128**2:.2%}",
                     "最小线宽（CD） 6 nm", "最小净间距（Space） 3 nm"):
            self.assertIn(term, summary)
        for term in ("占空比", "Pitch", "Duty Cycle"):
            self.assertNotIn(term, summary)
        for i, (short, term) in enumerate((("线宽", "线宽（CD）"), ("净间距", "净间距（Space）"))):
            self.assertIn(term, d.inputs[i].toolTip())
            cells = d.table.findItems(short, Qt.MatchExactly)
            self.assertTrue(cells, short)
            cell = cells[0]
            self.assertIn(term, cell.toolTip())
            d.select(cell.row())
            self.assertIn(term, d.detail.text())

    def test_locate(self):
        d = drc.Dialog(None, custom([28, 32, 6, 30]))
        self.addCleanup(d.close)
        d.show()
        self.app.processEvents()
        point = d.view.project(d.view.sites[0]).toPoint()
        self.assertLess(point.y(), d.view.height()/2)
        self.assertGreater(point.x(), d.view.width()/2)
        QTest.mouseClick(d.view, Qt.LeftButton, pos=point)
        self.assertEqual(d.table.currentRow(), 0)
        self.assertEqual(d.view.zoom, 4)
        d.home()
        self.assertEqual(d.view.zoom, 1)
        cell = d.table.visualItemRect(d.table.item(0, 1))
        QTest.mouseClick(d.table.viewport(), Qt.LeftButton, pos=cell.center())
        self.assertEqual(d.view.zoom, 4)
        d.inputs[0].setValue(6)
        d.run.click()
        self.assertEqual(d.view.zoom, 1)
        self.assertEqual(d.table.item(0, 0).text(), "亮区")

    def test_modal(self):
        c = custom([2, 8, 12, 18])
        saved = json.dumps(c)
        QTimer.singleShot(0, lambda: self.app.activeModalWidget().reject())
        self.assertIsNone(drc.show_drc(None, c))
        self.assertEqual(json.dumps(c), saved)


if __name__ == "__main__":
    unittest.main()
