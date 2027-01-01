"""Local mask redraw regressions. Run with python -B -m unittest tests.cad.test_cad_preview_speed."""
import os
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

import litho.cad.cad_ui as cad_ui


class MaskPreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        rows = [[x,y,4,5,"rect"] for x in range(-120,121,8) for y in range(-120,121,8)]
        rows.extend([[11,-9,24,13,"ellipse"], [-20,9,22,16,"triangle"],
                     {"points":[[-95,-5],[91,3],[83,12],[-90,6]]}])
        self.d = cad_ui.Editor(None,dict(n=128,size=256,layout=rows),mask=True)
        self.addCleanup(self.d.close)
        self.w = self.d.canvas
        self.w.setFixedSize(600,480)

    def frame(self):
        return self.w.grab().toImage()

    def check_frame(self):
        # Reference: draw all paths in model order, including offscreen shapes.
        d,w = self.d,self.w
        actual = self.frame()
        paths = [cad_ui.path(r) for r in d.rows]
        with patch.object(w,"visible_mask_indices",return_value=range(len(paths))), \
             patch.object(w,"_mask_paths",paths), \
             patch.object(d,"selection_box",cad_ui.bounds(d.chosen()) if d.selection else None), \
             patch.object(d,"selected_indices",set(d.selection)):
            self.assertEqual(actual,self.frame())
        return actual

    def test_zoom_pan_selection_and_preview(self):
        d,w = self.d,self.w
        d.select(range(len(d.rows)))
        original = self.check_frame()
        w.zoom_at(12,QPointF(305,235))
        self.check_frame()
        # No timing thresholds: verify the work skipped on a warm paint.
        with patch.object(cad_ui,"path",wraps=cad_ui.path) as build:
            w.offset = QPointF(306,-182)
            self.frame()
            build.assert_not_called()
        visible = w.visible_mask_indices(w.scale(),w.origin())
        self.assertGreater(len(visible),0)
        self.assertLess(len(visible),len(d.rows)//10)
        self.check_frame()
        w.fit()
        self.assertEqual(original,self.frame())
        d.select([len(d.rows)-1])
        selected = self.check_frame()
        w.preview = [cad_ui.shifted(d.rows[-1],0,24)]
        self.assertNotEqual(selected,self.check_frame())
        w.reset()
        self.assertEqual(selected,self.frame())

    def test_edit_undo_redo_and_replace_document(self):
        d,w = self.d,self.w
        w.zoom_at(5)
        d.select([len(d.rows)-2])
        before = self.check_frame()
        d.move_by(20,-12)
        after = self.check_frame()
        self.assertNotEqual(before,after)
        d.undo()
        self.assertEqual(before,self.check_frame())
        d.redo()
        self.assertEqual(after,self.check_frame())
        d.remove()
        self.check_frame()
        d.add([0,0,12,16,"ellipse"])
        self.check_frame()
        source = Mock()
        source.edit.return_value = dict(n=64,size=128,layout=[[0,0,18,18]])
        d._import_gds(source)
        self.assertEqual(len(d.rows),1)
        self.check_frame()
        d.erase(True)
        self.check_frame()
        d.undo()
        self.check_frame()
        d.undo()
        self.assertGreater(len(d.rows),900)
        self.check_frame()

    def test_ink_and_mode_switch(self):
        d,w = self.d,self.w
        before = self.frame()
        d.tool.setCurrentIndex(6)
        w.start = QPointF(-35,0)
        with patch.object(cad_ui,"path",wraps=cad_ui.path) as build:
            w.stroke(QPointF(35,0))
            self.assertNotEqual(before,self.frame())
            build.assert_not_called()
        w.reset()
        mask = self.check_frame()
        d.mask = False
        w.refresh()
        self.assertNotEqual(mask,self.frame())
        d.mask = True
        w.refresh()
        self.assertEqual(mask,self.check_frame())


if __name__ == "__main__":
    unittest.main()
