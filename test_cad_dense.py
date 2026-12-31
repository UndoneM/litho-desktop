"""Run python -B test_cad_dense.py bench [54fc04a] for the offscreen benchmark."""
import os
import statistics
import subprocess
import sys
import time
import types
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer
from PySide6.QtWidgets import QApplication, QWidget
import cad_ui
import layout


class Mouse:
    def __init__(self, w, x, y):
        self.pos = w.origin()+QPointF(x,-y)*w.scale()

    def position(self):
        return self.pos

    def button(self):
        return Qt.LeftButton

    def modifiers(self):
        return Qt.NoModifier


class DenseCadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def editor(self,mask=False):
        rows = [[x,y,2.5,3.5,("rect","triangle","ellipse")[j%3]]
                for j,x in enumerate(range(-60,61,5)) for y in range(-60,61,5)]
        rows += [{"points":[[-2.5,-2],[2.25,-2],[0,2.375]]}]
        d = cad_ui.Editor(None,dict(n=131,size=131,layout=rows),mask=mask)
        self.addCleanup(d.close)
        d.canvas.setFixedSize(588,588)
        d.snap.setChecked(False)
        return d

    def test_edit_releases_dialog_on_accept_cancel_and_error(self):
        parent = QWidget()
        self.addCleanup(parent.deleteLater)
        cfg = dict(n=128,size=128,layout=[[1,2,3,4,"rect"]])

        def check_deleted():
            self.app.sendPostedEvents(None,QEvent.DeferredDelete)
            self.assertEqual(parent.findChildren(cad_ui.Editor),[])

        QTimer.singleShot(0,lambda: parent.findChild(cad_ui.Editor).accept())
        result = cad_ui.edit(parent,cfg)
        check_deleted()
        self.assertEqual(result["layout"]["shapes"],cfg["layout"])

        QTimer.singleShot(0,lambda: parent.findChild(cad_ui.Editor).reject())
        self.assertIsNone(cad_ui.edit(parent,cfg))
        check_deleted()

        with patch.object(cad_ui.Editor,"config",side_effect=RuntimeError("export")):
            QTimer.singleShot(0,lambda: parent.findChild(cad_ui.Editor).accept())
            with self.assertRaisesRegex(RuntimeError,"export"):
                cad_ui.edit(parent,cfg)
        check_deleted()

    def test_dense_raster_matches_reference(self):
        rng = np.random.default_rng(187)
        for n,size in [(131,131),(256,193.7),(4096,4096)]:
            axis,_ = layout.grid(dict(n=n,size=size))
            rows = [{"points":[[-12,-2],[0,7],[18,6],[-8,-2]]}]
            for kind in ("rect","ellipse","triangle"):
                for x,y in rng.choice(axis,(300,2)):
                    rows.append([float(x),float(y),8.,12.,kind])
                for x,y,w,h in rng.uniform(-20,20,(100,4)):
                    rows.append([float(x),float(y),abs(float(w)),abs(float(h)),kind])
                if n==4096:
                    rows.append([900,900,270,270,kind])
            expected = np.zeros((n,n),bool)
            for row in rows:
                layout.paint(expected,axis,row)
            actual = np.zeros_like(expected)
            cad_ui.paint_vectors(actual,axis,rows)
            np.testing.assert_array_equal(actual,expected)

    def test_ink_regions_overlap_and_undo(self):
        for mask in (False,True):
            d = self.editor(mask)
            w = d.canvas
            vectors = np.zeros_like(d.ink)
            if not mask:
                for row in d.rows:
                    layout.paint(vectors,d.axis,row)
            for tool in (6,7):
                d.tool.setCurrentIndex(tool)
                d.remember()
                w.start = QPointF(-65.5,-65.5)
                with patch.object(layout,"paint",side_effect=AssertionError):
                    for pos in [(0,0),(1.5,0),(65.5,65.5),(-65.5,65.5)]:
                        w.stroke(QPointF(*pos))
                        expected = d.ink | vectors
                        np.testing.assert_array_equal(w.pixels(),expected)
                        if not mask:
                            self.assertIn(f"{expected.mean():.2%}",d.info.text())
            d.undo()
            self.assertTrue(d.ink.any())
            np.testing.assert_array_equal(w.pixels(),d.ink | vectors)
            d.redo()
            self.assertFalse(d.ink.any())
            np.testing.assert_array_equal(w.pixels(),vectors)

    def test_drag_translation_history_and_no_rebuild(self):
        for mask in (False,True):
            d = self.editor(mask)
            w = d.canvas
            w.zoom_at(8)
            w.mousePressEvent(Mouse(w,0,0))
            self.assertEqual(d.selection,[len(d.rows)-1])
            w.reset()
            d.select(range(len(d.rows)))
            original = d.rows.copy()
            before = w.grab().toImage()
            w.mousePressEvent(Mouse(w,0,0))
            end = Mouse(w,1.125,-0.625)
            with patch.object(cad_ui,"path",side_effect=AssertionError), \
                 patch.object(cad_ui,"shifted",side_effect=AssertionError):
                w.mouseMoveEvent(end)
                preview = w.grab().toImage()
            self.assertEqual(d.rows,original)
            self.assertFalse(d.history)
            expected = [cad_ui.shifted(r,1.125,-0.625) for r in original]
            with patch.object(w,"preview",expected):
                self.assertEqual(preview,w.grab().toImage())
            w.mouseReleaseEvent(end)
            self.assertEqual(d.rows,expected)
            self.assertEqual(d.selection_box,cad_ui.bounds(expected))
            self.assertEqual(len(d.history),1)
            after = w.grab().toImage()
            d.move_by(80,0)
            self.assertEqual(len(d.history),1)
            self.assertEqual(d.rows,expected)
            d.undo()
            self.assertEqual(d.rows,original)
            self.assertEqual(before,w.grab().toImage())
            d.redo()
            self.assertEqual(d.selection,list(range(len(expected))))
            self.assertEqual(after,w.grab().toImage())

    def test_measure_releases_background_and_keeps_annotation(self):
        rows = [[x,y,2,2,"rect"] for x in range(-60,61,3) for y in range(-60,61,3)]
        d = cad_ui.Editor(None,dict(n=128,size=128,layout=rows),mask=True)
        self.addCleanup(d.deleteLater)
        d.tool.setCurrentIndex(8)
        d.snap.setChecked(False)
        w = d.canvas
        w.setFixedSize(576,576)
        w.mousePressEvent(Mouse(w,0,0))
        end = Mouse(w,12.125,-6.25)
        w.mouseMoveEvent(end)
        frame = w.grab().toImage()
        self.assertIsNotNone(w._background)
        w.mouseReleaseEvent(end)
        self.assertIsNone(w._background)
        self.assertIsNone(w.start)
        self.assertEqual(w.measure,(QPointF(),QPointF(12.125,-6.25)))
        self.assertEqual(w.grab().toImage(),frame)
        self.assertIsNone(w._background)

    def test_mask_background_tracks_view(self):
        rows = [[x,y,2,2,"ellipse"] for x in range(-60,61,3) for y in range(-60,61,3)]
        d = cad_ui.Editor(None,dict(n=128,size=128,layout=rows),mask=True)
        self.addCleanup(d.close)
        w = d.canvas
        w.setFixedSize(600,600)
        w.mousePressEvent(Mouse(w,0,0))
        w.mouseMoveEvent(Mouse(w,3,3))
        for factor in (1,1.1):
            w.zoom_at(factor)
            cached = w.grab().toImage()
            with patch.object(w,"draw_base",side_effect=AssertionError):
                self.assertEqual(w.grab().toImage(),cached)
            with patch.object(w,"start",None):
                self.assertEqual(w.grab().toImage(),cached)
        w.reset()
        self.assertIsNone(w._background)

    def test_marquee_and_changed_kind(self):
        d = self.editor()
        w = d.canvas
        for x,y in [(12,12),(-38,-12),(3,3)]:
            a,b = Mouse(w,2,2),Mouse(w,x,y)
            w.mousePressEvent(a)
            rect = QRectF(w.pos_nm(a,False),w.pos_nm(b,False)).normalized()
            w.mouseReleaseEvent(b)
            self.assertEqual(d.selection,[i for i,r in enumerate(d.rows)
                                         if cad_ui.path(r).intersects(rect)])
        d.select([0])
        d.commit([[3,3,2,2,"ellipse"]])
        self.assertIn("椭圆",d.pick.itemText(1))
        self.assertEqual(w.shape(0),cad_ui.path(d.rows[0]))
        self.assertIn(0,w.candidates(3,3,3,3))
        self.assertNotIn(0,w.candidates(-60,-60,-60,-60))
        d.undo()
        self.assertIn("矩形",d.pick.itemText(1))


def benchmark(ui):
    app = QApplication.instance() or QApplication([])
    rows = [[x,y,12,20,("rect","ellipse","triangle")[i%3]]
            for i,x in enumerate(range(-1990,2000,20)) for y in range(-1980,2000,40)]
    ink = np.zeros((4096,4096),bool)
    ink[::7,::3] = True
    cfg = dict(n=4096,size=4096,layout=dict(shapes=rows,ink=layout.pack_ink(ink,4096)))
    for mask in (False,True):
        d = ui.Editor(None,cfg,mask=mask)
        w = d.canvas
        w.setFixedSize(900,760)
        d.snap.setChecked(False)
        print("mask",mask,"median ms",flush=True)

        def measure(name,action):
            samples = []
            for i in range(6):
                t = time.perf_counter()
                action(i)
                samples.append((time.perf_counter()-t)*1000)
            print(name,round(statistics.median(samples[1:]),3),flush=True)

        w.grab()
        t = time.perf_counter()
        w.mousePressEvent(Mouse(w,0,0))
        w.reset()
        print("firstMiss",round((time.perf_counter()-t)*1000,3),flush=True)
        measure("miss",lambda i:(w.mousePressEvent(Mouse(w,0,0)),w.reset()))
        measure("box",lambda i:(w.mousePressEvent(Mouse(w,0,0)),w.mouseReleaseEvent(Mouse(w,100,100))))
        d.select([])
        w.mousePressEvent(Mouse(w,10,20))
        measure("dragSingle",lambda i:(w.mouseMoveEvent(Mouse(w,11+i,22)),w.grab()))
        w.reset()
        measure("select",lambda i:d.select(range(len(rows))))
        measure("pan",lambda i:(setattr(w,"offset",QPointF(i*3,0)),w.grab()))
        w.fit()
        measure("zoom",lambda i:(w.zoom_at(1.25),w.grab()))
        w.zoom_at(8/w.zoom)
        w.mousePressEvent(Mouse(w,10,20))
        measure("drag8",lambda i:(w.mouseMoveEvent(Mouse(w,11+i,22)),w.grab()))
        w.reset()
        w.fit()
        w.mousePressEvent(Mouse(w,10,20))
        measure("drag1",lambda i:(w.mouseMoveEvent(Mouse(w,11+i,22)),w.grab()))
        w.reset()
        measure("move",lambda i:d.move_by(0.125,-0.25))
        measure("undo",lambda i:d.undo())
        d.select([])
        d.tool.setCurrentIndex(6)
        w.start = QPointF()
        measure("stroke",lambda i:w.stroke(QPointF(3*i,2*i)))
        measure("strokeFrame",lambda i:(w.stroke(QPointF(3*i,2*i)),w.grab()))
        d.close()


if __name__ == "__main__":
    if sys.argv[1:2] == ["bench"]:
        ui = cad_ui
        if len(sys.argv)>2:
            ui = types.ModuleType("baseline")
            exec(subprocess.check_output(["git","show",sys.argv[2]+":cad_ui.py"]),ui.__dict__)
        benchmark(ui)
    else:
        unittest.main()
