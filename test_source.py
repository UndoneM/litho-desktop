"""运行 python -m unittest test_source，Qt 需要 PYTHONPATH=.deps。"""
import json
import os
import tempfile
import unittest
from pathlib import Path
import numpy as np
import source


class Integration(unittest.TestCase):
    def test_moments(self):
        for mode in source.MODES:
            if mode == "custom":
                continue
            for n in (1, 21, 100, 1024):
                x, y, w = source.samples(dict(source=mode, source_count=n)).T
                r2 = x*x+y*y
                self.assertTrue((r2 <= 1+1e-14).all())
                self.assertTrue((w > 0).all())
                np.testing.assert_allclose([w.sum(), w@x, w@y, w@(x*y)], [1,0,0,0], atol=1e-14)
                if mode in ("ring", "disk"):
                    a, b = (.45**2 if mode == "ring" else 0), .8**2
                    self.assertAlmostEqual(w@r2, (a+b)/2)
                    if n >= 21:
                        self.assertAlmostEqual(w@(r2**2), (a*a+a*b+b*b)/3)
                elif mode != "point":
                    self.assertAlmostEqual(w@r2, .65**2+.18**2/2)
                    split = {"x": 1., "y": 0.}.get(mode, .5)
                    self.assertAlmostEqual(w@(x*x), .65**2*split+.18**2/4)
                else:
                    self.assertEqual(len(w), 1)
                    self.assertEqual(r2[0], 0)

    def test_edges(self):
        p = source.samples(dict(source="ring", inner=np.nextafter(1., 0), outer=1))
        np.testing.assert_allclose(np.hypot(*p[:, :2].T), 1, atol=1e-15, rtol=0)
        self.assertEqual(len(source.samples(dict(source="quad45", pole=1, radius=0))), 4)
        self.assertEqual(len(source.samples(dict(source="x", pole=0, radius=0))), 1)
        p = source.samples(dict(source="x", pole=.8, radius=.2, source_count=65536))
        self.assertTrue(np.max(np.hypot(*p[:, :2].T)) <= 1)
        self.assertTrue(np.any(source.samples(dict(outer=1e-200))[:, 0]))
        for cfg in [dict(source="invalid"), dict(source="ring", inner=.8),
                    dict(source="quad", pole=.9), dict(outer=float("nan")),
                    *[dict(source_count=n) for n in (0, -1, 1.2, 65537, None, np.inf)]]:
            with self.assertRaises(ValueError):
                source.samples(cfg)

    def test_custom(self):
        c = dict(source="custom", source_points=[[1,0,1e308],[0,-1,1e308],[0,0,0]])
        before = json.dumps(c)
        np.testing.assert_array_equal(source.samples(c), [[1,0,.5],[0,-1,.5]])
        self.assertEqual(json.dumps(c), before)
        for points in ([], [[1,1,1]], [[0,0,-1]], [[0,0,0]], [[np.nan,0,1]],
                       [[0,0,np.inf]], [[0,1]], [[1,2], [1,2,3]]):
            with self.assertRaises(ValueError):
                source.samples(dict(source="custom", source_points=points))

    def test_facets(self):
        a = source.facets()
        self.assertEqual(a.shape, (253,3))
        np.testing.assert_allclose(np.sum(a[:, :2]**2, axis=1), .04+.77*(np.arange(253)+.5)/253)
        for left, right in [("双极 X","双极 Y"), ("环形","低 σ"), ("轴向四极","对角四极")]:
            self.assertEqual(len(source.facets(left))+len(source.facets(right)), 253)


class Window(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_files(self):
        from source_ui import load_points
        from PySide6.QtGui import QImage
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder)/"瞳.png")
            im = QImage(3, 3, QImage.Format_ARGB32)
            im.fill(0)
            im.setPixel(2, 0, 0xffffffff)
            self.assertTrue(im.save(path))
            p = load_points(path, 3)
            np.testing.assert_allclose(p, [[2/3,2/3,1]])
            path += ".csv"
            np.savetxt(path, p, delimiter=",", header="x,y,w", comments="")
            np.testing.assert_array_equal(source.read_csv(path), p)

    def test_dialog(self):
        from source_ui import edit
        from PySide6.QtCore import Qt, QTimer, QPoint
        from PySide6.QtTest import QTest
        c = dict(source="custom", source_points=[[0,0,1]], other=[42])
        def draw():
            d = self.app.activeModalWidget()
            d.preset()
            d.undo()
            v = d.canvas
            QTest.mouseClick(v, Qt.RightButton, pos=v.rect().center())
            QTest.mouseClick(v, Qt.LeftButton, pos=v.rect().center()+QPoint(40,-50))
            d.ok.click()
        QTimer.singleShot(0, draw)
        result = edit(None, c)
        self.assertEqual(result["other"], [42])
        self.assertEqual(len(result["source_points"]), 1)
        self.assertTrue((source.samples(result)[0,:2] > 0).all())
        self.assertEqual(c["source_points"], [[0,0,1]])
        QTimer.singleShot(0, lambda: self.app.activeModalWidget().reject())
        self.assertIsNone(edit(None, c))


if __name__ == "__main__":
    unittest.main()

