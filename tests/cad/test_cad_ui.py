"""python -m unittest tests.cad.test_cad_ui"""
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import json
import unittest
from unittest.mock import patch
import numpy as np
from PySide6.QtCore import Qt, QPointF, QPoint, QTimer, QRectF
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
import litho.cad.cad_ui as cad_ui
import litho.imaging.layout as layout


class EditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.d = cad_ui.Editor(None,{"n":128,"size":128})
        self.addCleanup(self.d.close)

    def test_modal(self):
        c = {"other":[1],"layout":[[4,5,10,20]]}
        saved = json.dumps(c)
        for accept in (False,True):
            def finish():
                d = self.app.activeModalWidget()
                d.duplicate()
                d.accept() if accept else d.reject()
            QTimer.singleShot(0,finish)
            result = cad_ui.edit(None,c)
            self.assertEqual(json.dumps(c),saved)
            if accept:
                self.assertEqual(len(result["layout"]["shapes"]),2)
                self.assertEqual(result["other"],[1])
                json.dumps(result)
            else:
                self.assertIsNone(result)

    def test_image(self):
        im = QImage(2,2,QImage.Format_RGB32)
        im.fill(Qt.white)
        im.setPixelColor(0,0,Qt.black)
        d = self.d
        d.extent.setValue(2)
        d.insert_image(im)
        self.assertTrue(d.ink[64,63])
        self.assertEqual(d.ink.sum(),1)
        np.testing.assert_array_equal(layout.raster(d.config()),d.ink)
        d.undo()
        self.assertFalse(d.ink.any())
        d.insert_image(im,True)
        self.assertEqual(d.ink.sum(),3)
        d.extent.setValue(120)
        d.replace.setChecked(True)
        d.insert_image(cad_ui.text_image("光刻 ABC"))
        self.assertGreater(d.ink.sum(),100)

    def test_drag(self):
        d = self.d
        d.show()
        self.app.processEvents()
        w = d.canvas
        mid = QPoint(w.width()//2,w.height()//2)
        def drag(tool,a,b):
            d.tool.setCurrentIndex(tool)
            QTest.mousePress(w,Qt.LeftButton,pos=mid+a)
            QTest.mouseMove(w,mid+b)
            QTest.mouseRelease(w,Qt.LeftButton,pos=mid+b)
        drag(1,QPoint(10,-10),QPoint(85,-85))
        self.assertEqual(len(d.rows),1)
        self.assertGreater(d.rows[0][1],0)
        self.assertEqual(w.grab().toImage().pixelColor(mid+QPoint(41,-41)).green()>150,True)
        drag(0,QPoint(40,-40),QPoint(-60,60))
        self.assertLess(d.rows[0][0],0)
        d.undo()
        self.assertGreater(d.rows[0][0],0)
        d.fields[2].setValue(8)
        d.apply_box()
        self.assertEqual(d.rows[0][2],8)
        drag(6,QPoint(-70,0),QPoint(70,0))
        self.assertTrue(d.ink[64,64])
        drag(7,QPoint(-70,0),QPoint(70,0))
        self.assertFalse(d.ink.any())
        d.undo()
        self.assertTrue(d.ink.any())

    def test_selection_drag_snap_and_keys(self):
        d = self.d
        d.add([-20,0,12,12])
        d.add([20,0,12,12])
        d.show()
        self.app.processEvents()
        w = d.canvas

        def at(x,y):
            return w.origin().toPoint()+QPoint(round(x*w.scale()),round(-y*w.scale()))

        QTest.mouseClick(w,Qt.LeftButton,pos=at(-20,0))
        QTest.mouseClick(w,Qt.LeftButton,Qt.ControlModifier,pos=at(20,0))
        self.assertEqual(d.selection,[0,1])
        QTest.mouseClick(w,Qt.LeftButton,Qt.ShiftModifier,pos=at(-20,0))
        self.assertEqual(d.selection,[1])
        QTest.mousePress(w,Qt.LeftButton,pos=at(-32,16))
        QTest.mouseRelease(w,Qt.LeftButton,pos=at(32,-16))
        self.assertEqual(d.selection,[0,1])
        d.snap.setChecked(True)
        QTest.mousePress(w,Qt.LeftButton,pos=at(-20,0))
        QTest.mouseMove(w,at(-13,9))
        QTest.mouseRelease(w,Qt.LeftButton,pos=at(-13,9))
        self.assertEqual([r[:2] for r in d.rows],[[-12,8],[28,8]])
        QTest.keyClick(w,Qt.Key_Up)
        self.assertEqual(d.rows[1][1],12)
        QTest.keyClick(w,Qt.Key_Delete)
        self.assertEqual(d.rows,[])
        QTest.keyClick(w,Qt.Key_Z,Qt.ControlModifier)
        self.assertEqual(d.selection,[0,1])
        QTest.keyClick(w,Qt.Key_Y,Qt.ControlModifier)
        self.assertEqual(d.rows,[])

    def test_precision_and_group_bounds(self):
        d = self.d
        for f,v in zip(d.fields,[-12.125,1.0625,8.25,4.125]):
            f.setValue(v)
        d.create_box()
        self.assertEqual(d.rows[0],[-12.125,1.0625,8.25,4.125,"rect"])
        d.add({"points":[[12,0],[16,0],[16,5]]})
        d.select([0,1])
        for f,v in zip(d.fields,[1,-2,40,18]):
            f.setValue(v)
        d.apply_box()
        actual = cad_ui.bounds(d.rows)
        np.testing.assert_allclose(actual.getCoords(),[-19,-11,21,7],atol=1e-12)
        d.align("top")
        for row in d.rows:
            self.assertAlmostEqual(cad_ui.path(row).boundingRect().bottom(),7)
        d.align("cx")
        for row in d.rows:
            self.assertAlmostEqual(cad_ui.path(row).boundingRect().center().x(),1)
        d.duplicate()
        self.assertEqual(d.selection,[2,3])
        d.undo()
        self.assertEqual(d.selection,[0,1])
        d.remove()
        self.assertFalse(d.future)
        d.undo()
        self.assertEqual(len(d.rows),2)

    def test_array_atomic(self):
        d = self.d
        d.add([-20,15,6,6])
        d.add([-10,15,4,4])
        d.select([0,1])
        d.columns.setValue(3)
        d.lines.setValue(2)
        d.pitch_x.setValue(40)
        d.pitch_y.setValue(-16)
        d.array()
        self.assertEqual(len(d.rows),2)
        self.assertEqual(len(d.history),2)
        d.pitch_x.setValue(22)
        d.array()
        self.assertEqual(len(d.rows),12)
        self.assertEqual(d.rows[-1][:2],[34,-1])
        mask = layout.raster(d.config())
        self.assertEqual(mask.sum(),6*(36+16))
        self.assertIn(f"亮区面积占比 {mask.mean():.2%}",d.info.text())
        self.assertIn("像素步长 1 nm",d.info.text())
        for field in (d.pitch_x,d.pitch_y):
            self.assertIn("阵列",field.toolTip())
            self.assertNotIn("Pitch",field.toolTip())
        d.undo()
        self.assertEqual(len(d.rows),2)
        d.redo()
        old = d.config()
        d.move_by(33,0)
        self.assertEqual(old,d.config())

    def test_orientation(self):
        d = self.d
        d.add([-12,0,8,4,"ellipse"])
        d.add([12,0,8,4,"triangle"])
        d.select([0,1])
        original = layout.raster(d.config())
        d.rotate(90)
        self.assertEqual(d.rows[0],[0,-12,4,8,"ellipse"])
        self.assertEqual(d.rows[1]["points"],[[2,8],[2,16],[-2,12]])
        np.testing.assert_array_equal(layout.raster(d.config()),np.rot90(original,-1))
        d.mirror("y")
        np.testing.assert_array_equal(layout.raster(d.config()),np.rot90(original,-1)[::-1])
        d.undo()
        d.undo()
        d.rotate(45)
        self.assertEqual(len(d.rows[0]["points"]),512)
        np.testing.assert_allclose(d.rows[1]["points"][0],[10/np.sqrt(2),6/np.sqrt(2)])
        json.dumps(d.config(),allow_nan=False)

    def test_pan_zoom_measure(self):
        d = self.d
        d.show()
        self.app.processEvents()
        w = d.canvas
        a = w.origin().toPoint()+QPoint(32,-12)
        before = (QPointF(a)-w.origin())/w.scale()
        w.zoom_at(2,a)
        np.testing.assert_allclose(((QPointF(a)-w.origin())/w.scale()).toTuple(),before.toTuple())
        old = w.origin()
        QTest.mousePress(w,Qt.MiddleButton,pos=a)
        QTest.mouseRelease(w,Qt.MiddleButton,pos=a+QPoint(43,-9))
        self.assertEqual(w.origin(),old+QPoint(43,-9))
        d.snap.setChecked(True)
        d.tool.setCurrentIndex(8)
        start = w.origin().toPoint()
        end = start+QPoint(round(12*w.scale()),round(-16*w.scale()))
        QTest.mousePress(w,Qt.LeftButton,pos=start)
        QTest.mouseRelease(w,Qt.LeftButton,pos=end)
        self.assertEqual((w.measure[1]-w.measure[0]).toTuple(),(12,16))
        self.assertFalse(w.grab().isNull())
        self.assertFalse(d.history)
        w.fit()
        self.assertEqual(w.zoom,1)
        self.assertTrue(w.offset.isNull())

    def test_external_tools(self):
        d = self.d
        d.add([0,0,20,8])
        d.ink[7,9] = True
        original = d.config()
        import litho.cad.drc_ui as drc
        import litho.cad.gds_ui as gds
        with patch.object(gds, "edit"), patch.object(drc, "show_drc"):
            gds.edit.return_value = None
            d.gds.click()
            gds.edit.assert_called_once_with(d,original)
            self.assertEqual(len(d.history),1)
            result = dict(original,n=256,size=512,layout=[[90,0,10,10]],other=12)
            gds.edit.return_value = result
            d.gds.click()
            self.assertEqual((d.n,d.size,d.dx),(256,512,2))
            self.assertEqual(d.config()["other"],12)
            np.testing.assert_array_equal(layout.raster(d.config()),layout.raster(result))
            d.drc.click()
            drc.show_drc.assert_called_once_with(d,d.config())
            d.undo()
            self.assertEqual(d.config(),original)
            self.assertEqual(d.ink.shape,(128,128))
            d.redo()
            self.assertEqual(d.rows[0][0],90)

    def test_polygon(self):
        row = {"points":[[0,0],[2,0],[0,2]]}
        result = cad_ui.transform(row,QRectF(-5,-3,10,6))
        self.assertEqual(result["points"],[[-5,-3],[5,-3],[-5,3]])


if __name__=="__main__":
    unittest.main()
