"""离屏验证 GDS 物理单位、层次、裁切与 CAD 往返。"""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import gdstk
import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QApplication

import litho.cad.cad_ui as cad_ui
import litho.cad.gds_ui as ui
import litho.imaging.layout as layout


class GdsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/"光刻测试.gds"
        self.c = dict(size=256, n=128, pattern="HV", mag=4, other={"keep": [1]})

    def wait(self, dialog):
        deadline = time.monotonic() + 25
        while dialog.busy and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.005)
        self.assertFalse(dialog.busy, dialog.status.text())

    def make_file(self):
        lib = gdstk.Library(unit=1e-6, precision=1e-10)
        child = lib.new_cell("UNIT")
        child.add(gdstk.rectangle((-.08, -.04), (.08, .04), layer=3, datatype=2),
                  gdstk.FlexPath([(-.1, .12), (.1, .12)], .04, layer=3, datatype=7,
                                simple_path=True),
                  gdstk.Label("ignore", (0, 0), layer=8))
        lib.new_cell("TOP").add(gdstk.Reference(child, origin=(1, -2), columns=2,
                                                rows=1, spacing=(.24, 0)))
        lib.write_gds(self.path)

    def test_array_crop_and_units(self):
        self.make_file()
        lib = ui.read_library(self.path)
        top, = lib.top_level()
        self.assertEqual(lib.layers_and_datatypes(), {(3, 2), (3, 7)})
        before = json.dumps(self.c)
        cfg = ui.import_config(self.c, top, [(3, 2)], (1000, -2000), 96, 4)
        self.assertEqual(cfg["other"], self.c["other"])
        self.assertEqual(cfg["mag"], 4)
        self.assertEqual(cfg["size"], 96)
        self.assertEqual(json.dumps(self.c), before)
        self.assertEqual(json.loads(json.dumps(cfg)), cfg)
        shapes = cfg["layout"]["shapes"]
        self.assertEqual(len(shapes), 2)
        pts = np.vstack([s["points"] for s in shapes])
        np.testing.assert_allclose(pts.min(0), [-20, -10])
        np.testing.assert_allclose(pts.max(0), [48, 10])
        both = ui.import_config(self.c, top, [(3, 2), (3, 7)], (1000, -2000), 96, 4)
        self.assertGreater(layout.raster(both).sum(), layout.raster(cfg).sum())
        self.assertEqual(len(both["layout"]["shapes"]), 4)
        self.assertEqual(len(ui.import_config(self.c, lib["UNIT"], [(3, 2)])["layout"]["shapes"]), 1)

    def round_trip(self, c):
        ui.write_gds(self.path, c, 41, 2, 4)
        lib = ui.read_library(self.path)
        self.assertEqual(lib.layers_and_datatypes(), {(41, 2)})
        cell, = lib.top_level()
        return ui.import_config(c, cell, [(41, 2)], mag=4)

    def test_standard_and_cad(self):
        dst = self.round_trip(self.c)
        editor = cad_ui.Editor(None, dst)
        np.testing.assert_array_equal(layout.raster(editor.config()), layout.raster(self.c))
        editor.deleteLater()

    def test_custom_ink_vector(self):
        bits = np.zeros((128, 128), bool)
        bits[5:10, 80:100] = True
        bits[7, 95] = False
        rows = [[-40, 50, 16, 18], [20, 55, 28, 16, "triangle"],
                [90, -15, 25, 16, "ellipse"], {"points": [[-60, -5], [-90, -6], [-64, -25]]}]
        c = dict(self.c, pattern="custom", layout=dict(shapes=rows, ink=layout.pack_ink(bits, 256)))
        dst = self.round_trip(c)
        self.assertLess(len(dst["layout"]["shapes"]), 12)
        np.testing.assert_array_equal(layout.raster(dst), layout.raster(c))

    def test_hole_and_clipping(self):
        ring, = gdstk.boolean(gdstk.rectangle((-40, -40), (40, 40)),
                              gdstk.rectangle((-20, -20), (20, 20)), "not")
        cell = gdstk.Cell("A").add(ring)
        cfg = ui.import_config(self.c, cell, [(0, 0)], size=64)
        mask = layout.raster(cfg)
        self.assertEqual(mask[64, 64], 0)
        self.assertEqual(mask[0, 0], 1)
        np.testing.assert_array_equal(layout.raster(self.round_trip(cfg)), mask)

    def test_guard_and_bad_file(self):
        self.path.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            ui.read_library(self.path)
        with self.assertRaises(ValueError):
            ui.write_gds(self.path, dict(self.c, pattern="custom", layout=[]))
        self.assertEqual(self.path.read_bytes(), b"invalid")
        child = gdstk.Cell("X").add(gdstk.rectangle((0, 0), (1, 1)))
        parent = gdstk.Cell("Y").add(gdstk.Reference(child, columns=30000, rows=5, spacing=(2, 2)))
        cfg = ui.import_config(self.c, parent, [(0, 0)])
        self.assertEqual(len(cfg["layout"]["shapes"]), 64*5)
        with self.assertRaisesRegex(ValueError, "裁窗内"):
            ui.import_config(self.c, parent, [(0, 0)], size=100000)
        for specs, center, mag in [([], (0, 0), 1), ([(0, 0)], (900, 900), 1),
                                    ([(0, 0)], (0, 0), 0)]:
            with self.assertRaises(ValueError):
                ui.import_config(self.c, child, specs, center, mag=mag)

    def test_dialog(self):
        self.make_file()
        dialog = ui.GdsDialog(None, self.c)
        self.addCleanup(dialog.reject)
        dialog.load_file(self.path)
        self.wait(dialog)
        self.assertFalse(dialog.apply.isEnabled())
        dialog.mag.setValue(4)
        dialog._center()
        self.wait(dialog)
        self.assertTrue(dialog.apply.isEnabled(), dialog.status.text())
        self.assertAlmostEqual(dialog.x.value(), 1120)
        dialog.layers.item(1).setCheckState(Qt.Unchecked)
        self.assertIsNone(dialog.result_config)
        dialog.refresh.click()
        self.wait(dialog)
        self.assertEqual(len(dialog.result_config["layout"]["shapes"]), 2)
        dialog.size.setValue(64)
        self.assertFalse(dialog.apply.isEnabled())
        dialog.cell.setCurrentIndex(1)
        dialog._center()
        self.wait(dialog)
        self.assertTrue(dialog.apply.isEnabled())
        dialog.reject()

    def test_preview_cancel_reopen_and_ink(self):
        self.make_file()
        d = ui.GdsDialog(None, self.c)
        self.addCleanup(d.reject)
        d.load_file(self.path)
        d.stop.click()
        self.assertIsNone(d.process)
        self.assertFalse(d.apply.isEnabled())
        d.load_file(self.path)
        self.wait(d)
        self.assertFalse(d.apply.isEnabled())
        d.layers.setCurrentRow(0)
        d._select(True)
        d._preview(locate="first")
        self.wait(d)
        self.assertTrue(d.apply.isEnabled(), d.status.text())
        self.assertAlmostEqual(d.x.value(), 1000)
        self.assertAlmostEqual(d.y.value(), -2000)
        before = layout.raster(d.result_config)
        self.assertIn("像素步长 2 nm/格", d.extent.text())
        self.assertIn(f"亮区面积占比 {before.mean():.2%}", d.status.text())
        self.assertNotIn("占空比", d.status.text())
        d.mode.setCurrentIndex(1)
        self.assertFalse(d.apply.isEnabled())
        d.refresh.click()
        self.wait(d)
        self.assertIn("ink", d.result_config["layout"])
        np.testing.assert_array_equal(layout.raster(d.result_config), before)
        self.path.write_bytes(b"invalid")
        d.load_file(self.path)
        self.wait(d)
        self.assertFalse(d.apply.isEnabled())
        self.assertIsNone(d.result_config)
        self.assertIsNone(d.process)

    def test_dense_grid(self):
        cell = gdstk.Cell("DENSE")
        unit = gdstk.Cell("PIXEL").add(gdstk.rectangle((0, 0), (1, 1)))
        cell.add(gdstk.Reference(unit, (-150, -150), columns=150, rows=150, spacing=(2, 2)))
        with self.assertRaisesRegex(ValueError, "栅格"):
            ui.import_config(self.c, cell, [(0, 0)], size=300)
        cfg = ui.import_config(dict(self.c, n=300), cell, [(0, 0)], size=300, raster=True)
        expect = np.zeros((300, 300))
        expect[::2, ::2] = 1
        np.testing.assert_array_equal(layout.raster(cfg), expect)

    def test_export_dialog(self):
        d = ui.GdsDialog(None, self.c)
        d.mag.setValue(4)
        d.layer.setValue(23)
        d.datatype.setValue(5)
        with patch.object(ui.QFileDialog, "getSaveFileName", return_value=(str(self.path), "")),              patch.object(ui.QMessageBox, "information") as saved:
            d._save()
            saved.assert_called_once()
        lib = ui.read_library(self.path)
        self.assertEqual(lib.layers_and_datatypes(), {(23, 5)})
        restored = ui.import_config(self.c, lib.cells[0], [(23, 5)], mag=4)
        np.testing.assert_array_equal(layout.raster(restored), layout.raster(self.c))
        d.deleteLater()

    def test_edit(self):
        ui.write_gds(self.path, self.c)
        QTimer.singleShot(0, lambda: self.app.activeModalWidget().reject())
        self.assertIsNone(ui.edit(None, self.c))
        def apply():
            d = self.app.activeModalWidget()
            d.load_file(self.path)
            self.wait(d)
            d.accept()
        QTimer.singleShot(0, apply)
        result = ui.edit(None, self.c)
        self.assertEqual(result["pattern"], "custom")
        np.testing.assert_array_equal(layout.raster(result), layout.raster(self.c))
        self.assertEqual(self.c["pattern"], "HV")


if __name__ == "__main__":
    unittest.main()
