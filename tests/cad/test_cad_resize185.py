"""晶圆侧 CAD 物理范围、采样及原始位图往返。"""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QDialog, QDialogButtonBox, QLineEdit

import litho.cad.cad_ui as cad_ui
import litho.core.config as config
import litho.imaging.layout as layout


class ResizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def editor(self, mask=False, **kwargs):
        c = dict(n=128, size=128., pattern="custom")
        c.update(kwargs)
        d = cad_ui.Editor(None, c, mask=mask)
        self.addCleanup(d.deleteLater)
        self.addCleanup(d.close)
        return d

    def test_dialog_returns_precise_grid(self):
        size = 8192.123456789
        c = dict(n=128, size=128., mag=4, layout=[[2, 3, .25, 8]])

        def interact(d):
            if isinstance(d, cad_ui.Editor):
                d.resize_button.click()
            else:
                grid = d.findChild(QComboBox)
                self.assertEqual(tuple(grid.itemData(i) for i in range(grid.count())),
                                 config.GRID_SIZES)
                side = d.findChild(QLineEdit)
                side.setText(str(size))
                ok = d.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok)
                self.assertFalse(ok.isEnabled())
                grid.setCurrentIndex(grid.findData(1024))
                self.assertTrue(ok.isEnabled())
                ok.click()
            return QDialog.Accepted

        with patch.object(QDialog, "exec", interact):
            result = cad_ui.edit(None, c)
        self.assertEqual((result["size"], result["n"], result["mag"]), (size, 1024, 4))
        self.assertEqual(result["layout"]["shapes"], [[2, 3, .25, 8, "rect"]])
        self.assertEqual(c["size"], 128.)

    def test_maximum_and_view_zoom(self):
        d = self.editor(layout=[[30.125, -5, .25, 2]])
        original = d.config()
        d.resize_layout(32768, 4096)
        self.assertEqual((d.dx, d.ink.shape), (8, (4096, 4096)))
        self.assertEqual(d.fields[0].maximum(), 32768)
        self.assertEqual(d.config()["layout"], original["layout"])
        d.show()
        self.app.processEvents()
        d.canvas.zoom_selection()
        self.assertGreater(d.canvas.zoom, 128)
        self.assertFalse(d.canvas.grab().isNull())
        self.assertEqual(len(d.history), 1)
        d.undo()
        self.assertEqual(d.config(), original)
        self.assertEqual(d.selection, [0])
        d.redo()
        self.assertEqual((d.size, d.n), (32768, 4096))

    def test_atomic_limits_and_crop(self):
        d = self.editor(layout=[{"points": [[-45, 0], [0, 1], [0, 0]]}],
                        na=.5, wavelength=16.)
        original = d.config()
        for size, n in [(31, 128), (32769, 4096), (256, 192), (1024, 128),
                        (32768, 4096), (89.999, 128), (float("nan"), 128)]:
            with self.subTest(size=size, n=n), self.assertRaises(ValueError):
                d.resize_layout(size, n)
        self.assertEqual(d.config(), original)
        self.assertFalse(d.history)
        d.resize_layout(90., 128)
        d.resize_layout(90., 128)
        self.assertEqual(len(d.history), 1)
        d.undo()
        self.assertEqual(d.extent.value(), 96.)

    def test_hidden_ink_direct_accept_and_gds(self):
        bits = np.zeros((512, 512), bool)
        bits[1, 500] = True
        layer = layout.pack_ink(bits, 1024.)
        c = dict(pattern="custom", n=128, size=128., layout=dict(ink=layer))
        with patch.object(cad_ui.Editor, "exec", return_value=QDialog.Accepted):
            result = cad_ui.edit(None, c)
        self.assertEqual(result["layout"]["ink"], layer)
        d = self.editor(**result)
        self.assertFalse(d.ink.any())
        imported = bits[::-1].copy()
        new_layer = layout.pack_ink(imported, 1024.)
        import litho.cad.gds_ui as gds_ui
        import litho.cad.reticle_cad as reticle_cad
        for module, load in [(gds_ui, d.load_gds), (reticle_cad, d.load_reticle)]:
            edited = dict(c, n=256, size=160.123456789, layout=dict(ink=new_layer))
            with patch.object(module, "edit", return_value=edited) as edit:
                load()
            self.assertEqual(edit.call_args.args[1]["layout"]["ink"], layer)
            self.assertEqual((d.n, d.size), (256, 160.123456789))
            self.assertEqual(d.config()["layout"]["ink"], new_layer)
            d.undo()
            self.assertEqual(d.config(), result)
            d.redo()
            self.assertEqual(d.config()["layout"]["ink"], new_layer)
            d.resize_layout(1024, 512)
            np.testing.assert_array_equal(d.ink, imported)
            d.undo()
            d.undo()

    def test_pixel_edges_and_lossy_preview(self):
        d = self.editor()
        d.ink[64, 96] = True
        original = d.config()
        d.resize_layout(512, 128)
        self.assertFalse(d.ink.any())
        with self.assertRaisesRegex(ValueError, "位图"):
            d.resize_layout(65.5, 128)
        d.add([0, 0, 4, 4])
        d.tool.setCurrentIndex(6)
        d.show()
        self.app.processEvents()
        QTest.mouseClick(d.canvas, Qt.LeftButton, pos=d.canvas.rect().center())
        self.assertEqual(d.config()["layout"]["ink"], original["layout"]["ink"])
        d.erase()
        self.assertNotIn("ink", d.config()["layout"])
        d.undo()
        d.resize_layout(66, 128)
        d.resize_layout(128, 128)
        self.assertTrue(d.ink[64, 96])
        d.resize_layout(256, 256)
        self.assertTrue(d.can_edit_ink())
        self.assertTrue(d.ink[128, 160])

    def test_finer_grid_paint_and_undo(self):
        d = self.editor()
        d.ink[2, 5] = True
        original = d.config()
        d.resize_layout(128, 256)
        d.tool.setCurrentIndex(6)
        d.show()
        self.app.processEvents()
        QTest.mouseClick(d.canvas, Qt.LeftButton, pos=d.canvas.rect().center())
        self.assertTrue(d.ink[4:6, 10:12].all())
        self.assertTrue(d.ink[128, 128])
        edited = d.config()
        self.assertEqual(edited["layout"]["ink"]["n"], 256)
        d.undo()
        self.assertEqual(d.config()["layout"], original["layout"])
        d.redo()
        self.assertEqual(d.config(), edited)

    def test_fixed_reference_crop(self):
        layer = layout.pack_ink(np.eye(128, dtype=bool), 128.)
        for name in ("ink", "sraf"):
            d = self.editor(mask_reference={name: layer})
            with self.assertRaisesRegex(ValueError, "固定目标"):
                d.resize_layout(127.9, 128)
            self.assertFalse(d.history)

    def test_mask_editor_unchanged(self):
        d = self.editor(mask=True)
        self.assertFalse(hasattr(d, "resize_button"))
        with self.assertRaises(ValueError):
            d.resize_layout(256, 256)
        d.canvas.zoom_at(512)
        self.assertEqual(d.canvas.zoom, 128)
        self.assertFalse(d.history)


if __name__ == "__main__":
    unittest.main()
