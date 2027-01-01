"""晶圆大窗口的选档、后台提取和 CAD 往返。"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import gdstk
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

import litho.cad.cad_ui as cad_ui
import litho.core.config as config
import litho.cad.gds_ui as gds_ui
import litho.imaging.layout as layout
import litho.cad.reticle_cad as reticle_cad


class LargeRegion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.c = dict(config.defaults(), n=256, mag=4, mask_reference={"pattern": "HV"})
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "large.gds"
        lib = gdstk.Library(unit=1e-9, precision=1e-12)
        cell = lib.new_cell("TOP")
        # 第二个图形在旧窗口外，第三个在矩形选区外、方形计算域内。
        for x, y in [(0, 0), (3200, 0), (0, 3200)]:
            cell.add(gdstk.rectangle((x-64, y-64), (x+64, y+64)))
        lib.write_gds(self.path)

    def wait(self, d):
        deadline = monotonic() + 35
        while d.busy or (isinstance(d, reticle_cad.Editor) and
                         (d.pending or d.delay.isActive())):
            self.app.processEvents()
            sleep(.005)
            self.assertLess(monotonic(), deadline, d.status.text())

    def test_limits(self):
        # λ=16、NA=.5 时，8192 nm 恰好要求 n > 1024。
        c = dict(self.c, wavelength=16, na=.5)
        self.assertEqual(gds_ui.exposure_grid(c, 8192)[0], 2048)
        self.assertIsNone(gds_ui.exposure_grid(c, 32768)[0])
        self.assertEqual(gds_ui.exposure_grid(dict(c, n=4096), 8192)[0], 4096)
        d = reticle_cad.Editor(None, c)
        self.addCleanup(d.deleteLater)
        self.addCleanup(d.shutdown)
        d.wafer.setValue(4096)
        self.assertFalse(d.roi_valid)
        d.roi_h.setValue(4096.001)
        self.assertEqual(d.roi_n, 1024)
        d.roi_h.setValue(32768.001)
        self.assertFalse(d.roi_valid)
        self.assertIn("32768", d.roi_info.text())

    def test_ordinary_import_and_reopen(self):
        d = gds_ui.GdsDialog(None, self.c)
        self.addCleanup(d.reject)
        d.load_file(self.path)
        self.wait(d)
        d.size.setValue(4096)
        d.refresh.click()
        self.wait(d)
        self.assertEqual(d.result_config["n"], 256)
        self.assertIn("512", d.status.text())
        d.size.setValue(32768)
        self.assertEqual(d.size.value(), 32768)
        self.assertIn("自动", d.extent.text())
        for mode in (0, 1):
            d.mode.setCurrentIndex(mode)
            self.assertFalse(d.apply.isEnabled())
            d.refresh.click()
            self.wait(d)
            self.assertTrue(d.apply.isEnabled(), d.status.text())
            cfg = config.validate(d.result_config)
            self.assertNotIn("mask_reference", cfg)
            self.assertEqual((cfg["size"], cfg["n"], cfg["mag"]), (32768, 4096, 4))
            self.assertIn("4096 × 4096", d.status.text())
            if mode:
                self.assertEqual(cfg["layout"]["ink"]["n"], 4096)
            else:
                self.assertEqual(len(cfg["layout"]["shapes"]), 3)
            cad = cad_ui.Editor(None, cfg)
            self.assertEqual((cad.size, cad.n), (32768, 4096))
            self.assertEqual(cad.config()["layout"], cfg["layout"])
            cad.deleteLater()
        d.size.setValue(256)
        self.assertIsNone(d.result_config)
        self.assertEqual(d.n, 256)
        self.assertEqual(self.c["n"], 256)
        d.refresh.click()
        self.wait(d)
        d.apply.click()
        self.assertNotIn("mask_reference", d.result_config)
        self.assertIn("mask_reference", self.c)

    def test_export_native_ink_and_vector(self):
        bits = np.zeros((256, 256), bool)
        bits[126, 129] = True
        data = dict(ink=layout.pack_ink(bits, 256), shapes=[[100, 0, 20, 10, "rect"]])
        cfg = dict(pattern="custom", layout=data, size=8192, n=1024)
        gds_ui.write_gds(self.path, cfg)
        polys = gds_ui.read_library(self.path).cells[0].polygons
        self.assertCountEqual([p.bounding_box() for p in polys],
                              [((1, -2), (2, -1)), ((90, -5), (110, 5))])

        # 缩窗时按像素外沿裁切，保留跨越右边界的半个像素。
        bits[128, 144] = True
        data["ink"] = layout.pack_ink(bits, 256)
        gds_ui.write_gds(self.path, dict(cfg, size=33))
        polys = gds_ui.read_library(self.path).cells[0].polygons
        self.assertCountEqual([p.bounding_box() for p in polys],
                              [((1, -2), (2, -1)), ((16, 0), (16.5, 1))])

    def test_explicit_retest(self):
        bits = np.zeros((256, 256), bool)
        bits[128, 128] = True
        center = layout.pack_ink(bits, 256)
        bits[128, 191] = True
        edge = layout.pack_ink(bits, 256)
        for key, label in (("ink", "目标"), ("sraf", "SRAF")):
            with self.subTest(layer=key):
                ref = dict(pattern="custom", ink=center, sraf=center)
                ref[key] = edge
                d = gds_ui.GdsDialog(None, dict(self.c, mask_reference=ref))
                self.addCleanup(d.reject)
                d.load_file(self.path)
                self.wait(d)
                d.size.setValue(127.999)
                d.refresh.click()
                self.wait(d)
                d.keep_reference.setChecked(True)
                with patch.object(gds_ui.QMessageBox, "warning") as warning:
                    d.apply.click()
                    warning.assert_called_once()
                    message = warning.call_args.args[2]
                    for word in (label, "扩大窗口", "取消保留"):
                        self.assertIn(word, message)
                self.assertFalse(d.result())
                self.assertNotIn("mask_reference", d.result_config)
                if key == "ink":
                    d.size.setValue(128)
                    d.refresh.click()
                    self.wait(d)
                else:
                    d.keep_reference.setChecked(False)
                d.apply.click()
                self.assertTrue(d.result())
                self.assertEqual(d.result_config.get("mask_reference"), ref if key == "ink" else None)

    def test_impossible_large_preview(self):
        d = gds_ui.GdsDialog(None, dict(self.c, wavelength=16, na=.5))
        self.addCleanup(d.reject)
        d.load_file(self.path)
        self.wait(d)
        d.size.setValue(32768)
        d.refresh.click()
        self.wait(d)
        self.assertIn("4096", d.status.text())
        self.assertIsNone(d.result_config)
        self.assertFalse(d.apply.isEnabled())

    def test_rectangular_extraction_and_history(self):
        for mode in (0, 1):
            d = reticle_cad.Editor(None, self.c)
            self.addCleanup(d.deleteLater)
            self.addCleanup(d.shutdown)
            d.setAttribute(Qt.WA_DontShowOnScreen)
            d.show()
            self.app.processEvents()
            d.load_file(self.path)
            self.wait(d)
            d.mag.setValue(1)
            d.mode.setCurrentIndex(mode)
            d.set_roi((-4096, -512, 4096, 512))
            self.assertIn("自动", d.roi_info.text())
            self.assertTrue(d.extract.isEnabled(), d.status.text())
            d.extract.click()
            self.wait(d)
            cfg = d.result_config
            self.assertNotIn("mask_reference", cfg)
            self.assertEqual((cfg["size"], cfg["n"], cfg["mag"]), (8192, 1024, 4))
            cad = cad_ui.Editor(None, self.c)
            self.addCleanup(cad.deleteLater)
            with patch.object(reticle_cad, "edit", return_value=cfg):
                cad.load_reticle()
            self.assertEqual((cad.size, cad.n), (8192, 1024))
            if mode:
                self.assertTrue(cad.ink[512, 912])
                self.assertFalse(cad.ink[912, 512])
            else:
                self.assertEqual(len(cad.rows), 2)
            cad.undo()
            self.assertEqual((cad.size, cad.n), (256, 256))
            cad.redo()
            self.assertEqual(cad.config()["layout"], cfg["layout"])


if __name__ == "__main__":
    unittest.main()
