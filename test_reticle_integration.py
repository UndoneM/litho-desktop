"""Round-trip local edits on the hierarchical 104 x 132 mm benchmark."""
from pathlib import Path
import tempfile
import unittest

import gdstk
import numpy as np

import bench_reticle
import layout
from reticle_worker import Document


L1, L2 = (1, 0), (2, 0)
CORNER = bench_reticle.FIRST
NEIGHBOR = (CORNER[0] + 4000, CORNER[1])
ORIGIN = (0, 0)

# Local mask bounds in nm. Asymmetric edits expose axis and sign errors.
PIXEL = (-40, -80, 40, 80)
SECOND = (80, -30, 140, 30)
MARK = (-60, -40, 60, 40)
MOVED = (-120, 12, -24, 68)
NEW_MARK = (8, -92, 72, 4)


class ReticleIntegrationTests(unittest.TestCase):
    def setUp(self):
        tmp = Path(__file__).resolve().parent / "tmp"
        tmp.mkdir(exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=tmp)
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / "original.gds"
        bench_reticle.generate(self.source)
        bench_reticle.verify(self.source)
        self.original = self.source.read_bytes()
        self.doc = self.open_document(self.source)

    def open_document(self, path):
        doc = Document(path)
        bounds = doc.dispatch("cell", ("RETICLE18",))
        self.assertEqual(bounds, ((-52_000_000, -66_000_000), (52_000_000, 66_000_000)))
        return doc

    def check_geometry(self, cfg, boxes, mag=1):
        size = 400 / mag
        self.assertEqual(cfg["size"], size)
        self.assertEqual(cfg["n"], 200)
        # Independent pixel-center reference for both vector and packed ink.
        axis = (np.arange(200) - 99.5) * (size / 200)
        expected = np.zeros((200, 200), dtype=bool)
        rectangles = []
        for box in boxes:
            x0, y0, x1, y1 = np.array(box) / mag
            rectangles.append(gdstk.rectangle((x0, y0), (x1, y1)))
            expected |= np.outer((axis > y0) & (axis < y1), (axis > x0) & (axis < x1))
        if "ink" not in cfg["layout"]:
            actual = [gdstk.Polygon(row["points"]) for row in cfg["layout"]["shapes"]]
            self.assertFalse(gdstk.boolean(actual, rectangles, "xor", precision=1e-6))
        np.testing.assert_array_equal(layout.raster(cfg), expected)

    def replace(self, center, before, after):
        cfg, spec, pos = self.doc.dispatch("edit", (L1, center, 400, 200))
        self.assertEqual((spec, pos), (L1, center))
        self.check_geometry(cfg, [before])
        x0, y0, x1, y1 = after
        cfg["layout"]["shapes"] = [[(x0+x1)/2, (y0+y1)/2, x1-x0, y1-y0, "rect"]]
        self.doc.dispatch("commit", (cfg, spec, pos))

    def check_windows(self, stage, doc, corner, origin):
        for center, layers, boxes in (
            (CORNER, [L1], [corner]),
            (CORNER, [L2], [SECOND]),
            (CORNER, [L1, L2], [corner, SECOND]),
            (NEIGHBOR, [L1], [PIXEL]),
            (NEIGHBOR, [L2], [SECOND]),
            (ORIGIN, [L1], [origin]),
        ):
            for mag, ink in ((1, False), (4, False), (4, True)):
                with self.subTest(stage=stage, center=center, layers=layers, mag=mag, ink=ink):
                    cfg = doc.dispatch("extract", (layers, center, 400/mag, mag, 200, ink))
                    self.assertEqual("ink" in cfg["layout"], ink)
                    self.check_geometry(cfg, boxes, mag)
        with self.assertRaises(ValueError):
            doc.dispatch("extract", ([L2], ORIGIN, 100, 4, 200, False))

    def test_edit_save_reopen_extract(self):
        self.check_windows("before", self.doc, PIXEL, MARK)
        self.replace(CORNER, PIXEL, MOVED)
        self.replace(ORIGIN, MARK, NEW_MARK)
        self.check_windows("committed", self.doc, MOVED, NEW_MARK)

        with self.assertRaises(ValueError):
            self.doc.dispatch("save", (self.source,))
        dest = self.source.with_name("edited.gds")
        self.doc.dispatch("save", (dest,))
        self.assertEqual(self.source.read_bytes(), self.original)
        self.check_windows("saved", self.open_document(dest), MOVED, NEW_MARK)
        self.check_windows("original", self.open_document(self.source), PIXEL, MARK)

    def test_rectangular_wafer_roi(self):
        # A 60 x 20 nm wafer ROI clips mask Y at +/-40 and X at +/-120.
        for ink in (False, True):
            with self.subTest(ink=ink):
                args = ([L1, L2], CORNER, 100, 4, 200, ink, 60, 20)
                cfg = self.doc.dispatch("extract", args)
                self.assertEqual("ink" in cfg["layout"], ink)
                self.check_geometry(cfg, [(-40, -40, 40, 40), (80, -30, 120, 30)], 4)


if __name__ == "__main__":
    unittest.main()
