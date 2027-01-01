"""Dense edited GDS preview and undo snapshot regressions."""
import unittest
import weakref
from unittest.mock import Mock

import gdstk
import numpy as np
from PySide6 import QtGui as G, QtWidgets as W

import litho.cad.reticle_worker as worker
from litho.cad.reticle_cad import Editor
from litho.cad.gds_window import WindowIndex

BOX = (0, 0, 1000, 1000)
SPEC = (1, 0)
COLORS = {SPEC: worker.COLORS[0]}
CLEAR = dict(box=(400, 400, 600, 600), spec=SPEC, polys=[])
BG = G.QColor(worker.BACKGROUND).rgb()


class EditedPreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cell = gdstk.Cell("DENSE")
        for y in range(0, 1000, 10):
            cell.add(*(gdstk.rectangle((x, y), (x+4, y+4), layer=1)
                       for x in range(0, 1000, 10)))
        cls.index = WindowIndex(cell)

    def frame(self, patches, size=256, colors=COLORS, **kwargs):
        raw, caption = worker.render(self.index, colors, BOX, size, size, patches, **kwargs)
        return np.frombuffer(raw, np.uint32).reshape(size, size), caption

    def test_clear_center(self):
        before, _ = self.frame([])
        after, caption = self.frame([CLEAR])
        middle = np.s_[106:150, 106:150]
        self.assertEqual(np.count_nonzero(before[middle] != BG), 1156)
        self.assertEqual(np.count_nonzero(after[middle] != BG), 0, caption)
        np.testing.assert_array_equal(before[:90], after[:90])
        restored, _ = self.frame([])
        np.testing.assert_array_equal(before, restored)


    def test_small_view_and_overlapping_patches(self):
        square = [(470,470), (530,470), (530,530), (470,530)]
        add = dict(CLEAR, polys=[square])
        second = dict(add, spec=(2, 0))
        for size in (128, 256):
            middle = np.s_[size//2-2:size//2+2, size//2-2:size//2+2]
            for patches, colors, expected in [
                    ([add, CLEAR], COLORS, BG),
                    ([CLEAR, add], COLORS, G.QColor(worker.COLORS[0]).rgb()),
                    ([second, CLEAR], COLORS, BG),
                    ([second, CLEAR], {**COLORS, (2,0): worker.COLORS[1]},
                     G.QColor(worker.COLORS[1]).rgb())]:
                pixels, caption = self.frame(patches, size, colors)
                self.assertTrue(np.all(pixels[middle] == expected), caption)
                self.assertNotIn("遮罩", caption)

    def test_overlap_keeps_visible_layer_order_after_edit(self):
        cell = gdstk.Cell("OVERLAP")
        cell.add(*(gdstk.rectangle((100,100), (300,300), layer=k) for k in (1, 2)))
        self.index = WindowIndex(cell)
        upper = (2, 0)
        colors = {**COLORS, upper: worker.COLORS[1]}
        shift = dict(box=(0,0,400,400), spec=upper,
                     polys=[[(105,100), (305,100), (305,300), (105,300)]])
        before, _ = self.frame([], size=1000, colors=colors)
        after, _ = self.frame([shift], size=1000, colors=colors)
        self.assertEqual(before[800,200], G.QColor(worker.COLORS[1]).rgb())
        self.assertEqual(after[800,200], before[800,200])
        self.assertEqual(after[800,102], G.QColor(worker.COLORS[0]).rgb())

    def test_mask_when_patch_too_dense(self):
        square = [(470,470), (530,470), (530,530), (470,530)]
        # Two valid layers can together exceed the local repair budget.
        patches = [dict(CLEAR, spec=(layer, 0), polys=[square]*10001) for layer in (1, 2)]
        pixels, caption = self.frame(patches, colors={**COLORS, (2,0): worker.COLORS[1]})
        self.assertIn("遮罩", caption)
        self.assertTrue(np.all(pixels[106:150,106:150] == BG))
        self.assertTrue(np.any(pixels[:90] != BG))

    def test_partial_tiles_are_already_repaired(self):
        # A single tile cannot trigger partial delivery.
        tiles = []
        size = 512
        cell = gdstk.Cell("TILES")
        for y in range(0, 1000, 5):
            cell.add(*(gdstk.rectangle((x, y), (x+2, y+2), layer=1)
                       for x in range(0, 1000, 5)))
        self.index = WindowIndex(cell)
        pixels, caption = self.frame([CLEAR], size,
            partial=lambda l,t,data: tiles.append((l,t,data.copy())))
        self.assertTrue(tiles)
        self.assertIn("重绘", caption)
        self.assertTrue(np.all(pixels[215:297,215:297] == BG))
        for l,t,data in tiles:
            h,w = data.shape
            np.testing.assert_array_equal(data, pixels[t:t+h,l:l+w])


class HistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.editor = d = Editor(None, {})
        self.addCleanup(d.deleteLater)
        self.addCleanup(d.shutdown)
        d.pipe = Mock()
        d.history.append(CLEAR)
        d.change_history(False)

    def test_success(self):
        d = self.editor
        d.pipe.recv.return_value = ("history", None)
        d.poll()
        self.assertEqual(d.redo_stack, [CLEAR])
        self.assertIsNone(d.previous)

    def test_discarded_redo_payload_is_collectible(self):
        d = self.editor
        d.pipe.recv.return_value = ("history", None)
        d.poll()
        d.change_history(True)
        d.poll()
        payload = np.zeros((1000, 2))
        ref = weakref.ref(payload)
        d.history[0] = dict(CLEAR, polys=[payload])
        del payload
        d.change_history(False)
        d.poll()
        self.assertIsNotNone(ref())
        d.busy = "commit"
        d.pipe.recv.return_value = ("commit", CLEAR)
        d.poll()
        self.assertIsNone(ref())

    def test_clear(self):
        d = self.editor
        d.clear_document("reset")
        self.assertIsNone(d.previous)

    def test_failure_restores_stacks_and_releases_snapshot(self):
        d = self.editor
        d.pipe.recv.return_value = ("error", "failed")
        d.poll()
        self.assertEqual(d.history, [CLEAR])
        self.assertFalse(d.redo_stack)
        self.assertIsNone(d.previous)

    def test_redo_and_commit_discard_stale_pixels(self):
        d = self.editor
        d.pipe.recv.return_value = ("history", None)
        d.poll()
        d.change_history(True)
        for op, payload in (("history", None), ("commit", CLEAR)):
            d.canvas.image = G.QImage(5, 5, G.QImage.Format_RGB32)
            d.canvas.beacons = [(1, 2)]
            d.ink_pixels = 25
            d.pipe.recv.return_value = (op, payload)
            d.poll()
            self.assertIsNone(d.previous)
            self.assertIsNone(d.canvas.image)
            self.assertEqual(d.ink_pixels, 0)
            self.assertFalse(d.canvas.beacons)
            self.assertTrue(d.history)


if __name__ == "__main__":
    unittest.main()
