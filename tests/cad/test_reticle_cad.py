"""在 Qt 事件循环内核对整版浏览、局部修改、框选曝光与图层。"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QDialog
from PySide6.QtCore import Qt, QPointF
from PySide6.QtTest import QTest
import numpy as np

import tools.bench_reticle as bench_reticle
import litho.cad.cad_ui as cad_ui
import litho.core.config as config
import litho.imaging.layout as layout
import litho.cad.reticle_cad as reticle_cad


class ReticleUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def wait(self):
        d = self.d
        deadline = monotonic()+35
        while d.busy or d.pending or d.delay.isActive():
            self.app.processEvents()
            sleep(.006)
            self.assertLess(monotonic(),deadline, d.status.text())

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/"掩模.gds"
        bench_reticle.generate(self.path)
        self.d = d = reticle_cad.Editor(None, config.defaults())
        self.addCleanup(d.deleteLater)
        self.addCleanup(d.shutdown)
        d.setAttribute(Qt.WA_DontShowOnScreen)
        d.show()
        self.app.processEvents()
        d.load_file(self.path)
        self.wait()
        self.assertIsNotNone(d.canvas.image,d.status.text())

    def test_navigation_and_rectangular_exposure(self):
        d = self.d
        cvs = d.canvas
        self.assertEqual(d.bounds,(-52e6,-66e6,52e6,66e6))
        self.assertIn("示意",cvs.caption)
        a = QPointF(327,168)
        original = cvs.world(a)
        cvs.zoom(3,a)
        np.testing.assert_allclose(cvs.world(a),original,atol=1e-7)
        d.set_roi(d.bounds)
        self.assertFalse(d.extract.isEnabled())
        d.side.setValue(400)
        d.locate(bench_reticle.FIRST)
        d.focus_edit()
        self.wait()
        self.assertIn("轮廓",cvs.caption)
        x,y = bench_reticle.FIRST
        d.draw_roi.click()
        a,b = cvs.pixel(x-200,y+120).toPoint(), cvs.pixel(x+200,y-120).toPoint()
        QTest.mousePress(cvs,Qt.LeftButton,pos=b)
        QTest.mouseMove(cvs,a)
        QTest.mouseRelease(cvs,Qt.LeftButton,pos=a)
        self.assertFalse(d.draw_roi.isChecked())
        self.assertAlmostEqual(d.wafer.value(),100,delta=.5)
        self.assertAlmostEqual(d.roi_h.value(),60,delta=.5)
        self.assertTrue(d.extract.isEnabled(),d.status.text())
        d.set_roi((x-120,y-40,x+120,y+40))
        d.extract.click()
        self.wait()
        cfg = d.result_config
        self.assertEqual(cfg["size"],60)
        self.assertEqual(len(cfg["layout"]["shapes"]),2)
        axis,_ = layout.grid(cfg)
        bits = layout.raster(cfg)
        self.assertFalse(bits[np.abs(axis)>10].any())
        self.assertTrue(bits.any())
        self.assertIsNone(d.process)

    def test_history_and_save(self):
        d = self.d
        d.locate(bench_reticle.FIRST)
        d.side.setValue(400)
        d.focus_edit()
        self.wait()

        def shift(editor):
            editor.select([0])
            editor.move_by(8,0)
            return QDialog.Accepted

        with patch.object(cad_ui.Editor,"exec",shift):
            d.edit.click()
            self.wait()
        self.assertEqual(len(d.history),1,d.status.text())
        self.assertTrue(d.dirty())
        self.assertFalse(d.cells.isEnabled())
        d.undo.click()
        self.wait()
        self.assertFalse(d.dirty())
        d.redo.click()
        self.wait()
        self.assertTrue(d.dirty())
        target = self.path.with_name("副本.gds")
        d.request("save",str(target))
        self.wait()
        self.assertTrue(target.exists(),d.status.text())
        self.assertFalse(d.dirty())
        d.load_file(target)
        self.wait()
        d.locate(bench_reticle.FIRST)
        d.wafer.setValue(100)
        d.roi_h.setValue(100)
        d.select(False)
        self.wait()
        d.extract.click()
        self.wait()
        shapes = d.result_config["layout"]["shapes"]
        self.assertEqual(len(shapes),1)
        np.testing.assert_allclose(np.mean(shapes[0]["points"],axis=0),[2,0],atol=1e-8)


if __name__=="__main__":
    unittest.main()
