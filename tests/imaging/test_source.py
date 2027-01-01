"""运行 python -m unittest tests.imaging.test_source，Qt 需要 PYTHONPATH=.deps。"""
import json
import os
import tempfile
import unittest
from pathlib import Path
import numpy as np
import litho.imaging.source as source


class Integration(unittest.TestCase):
    def test_moments(self):
        # 以下解析矩仅适用于均匀圆盘、圆环、圆形极区和轴上点。
        for mode in ("disk", "ring", "x", "y", "quad", "quad45", "point"):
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

    def test_reference_sources(self):
        for mode in (f"nxe{i:02}" for i in range(1, 23)):
            for count in (1, 21, 100, 1024):
                with self.subTest(mode=mode, count=count):
                    cfg = dict(source=mode, source_count=count)
                    points = source.samples(cfg)
                    self.assertEqual(points.dtype, np.float64)
                    x, y, w = points.T
                    self.assertTrue((np.hypot(x, y) <= 1+1e-12).all())
                    self.assertTrue((w > 0).all())
                    self.assertAlmostEqual(w.sum(), 1.)
                    np.testing.assert_array_equal(points, source.samples(dict(
                        cfg, inner=.9, outer=.1, pole=1., radius=1., source_points=[[0, 0, 1]])))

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
        from litho.ui.imaging.source_ui import load_points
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

    def test_mode_tooltips_preserve_options(self):
        from litho.ui.imaging.source_ui import Editor
        editor = Editor(None, dict(source="ring"))
        self.addCleanup(editor.close)
        for mode, term in (("ring", "Annular"), ("x", "Dipole"), ("quad45", "Quadrupole"), ("point", "轴上点")):
            editor.mode.setCurrentIndex(editor.mode.findData(mode))
            self.assertEqual(editor.mode.currentText(), source.MODES[mode])
            self.assertEqual(editor.config()["source"], mode)
            self.assertIn(term, editor.mode.toolTip())

    def test_editor_pupil_reference_and_normalization(self):
        import litho.ui.imaging.pupil_view as pupil_view
        from litho.ui.imaging.source_ui import Editor
        points = source.facets()[[2, 55]]
        points[:, 2] = [3, 9]
        editor = Editor(None, dict(source="custom", source_points=points.tolist()))
        self.addCleanup(editor.close)
        self.assertIn("复眼参考 253", editor.status.text())
        self.assertIn("75.000%", editor.status.text())
        np.testing.assert_array_equal(editor.points, points)
        expected = pupil_view.pupil(source.samples(editor.config()), .75, source.facets()[:, :2])
        self.assertEqual(editor.canvas.image, expected)
        editor.replace(np.array([[.13, -.15, 1.]]))
        self.assertNotIn("复眼", editor.status.text())
        editor.clear()
        self.assertFalse(editor.ok.isEnabled())
        self.assertFalse(editor.canvas.image.isNull())

    def test_grid_subset_and_center(self):
        import litho.optimization.illumination_solve as illumination_solve
        import litho.ui.imaging.pupil_view as pupil_view
        from litho.ui.imaging.source_ui import Editor
        xy = illumination_solve.basis("grid")
        weights = np.zeros(len(xy))
        weights[[0, 126, 191]] = [2, 1, 3]
        points = illumination_solve.rows(xy, weights)
        editor = Editor(None, dict(source="custom", source_points=points.tolist()))
        self.addCleanup(editor.close)
        self.assertIn("全瞳方格 253 点", editor.status.text())
        self.assertIn("点亮 3 个方向", editor.status.text())
        self.assertNotIn("0.2–0.9", editor.status.text())
        np.testing.assert_array_equal(editor.points, points)
        for (x, y), w in zip(xy, weights):
            pos = round(384+318*x), round(384-318*y)
            self.assertEqual(editor.canvas.image.pixelColor(*pos), pupil_view.color(w/3))
        editor.replace(np.array([[0., 0., 1.]]))
        self.assertNotIn("方格", editor.status.text())
        self.assertNotEqual(editor.canvas.image.pixelColor(384, 702), pupil_view.color(0))
        editor.replace(np.vstack((points, [.123, .4, 1.])))
        self.assertNotIn("方格", editor.status.text())
        editor.mode.setCurrentIndex(editor.mode.findData("point"))
        self.assertNotIn("方格", editor.status.text())

    def test_empty_source_preset_recovery_and_count_limits(self):
        import litho.core.config as config
        import litho.optimization.illumination_solve as illumination_solve
        from litho.ui.imaging.source_ui import Editor
        for empty in ([], [[0, 0, 0]]):
            editor = Editor(None, dict(source="custom", source_points=empty, source_count=65536))
            self.addCleanup(editor.close)
            count = editor.inputs["source_count"]
            self.assertEqual((count.minimum(), count.maximum()), (1, 4096))
            self.assertFalse(editor.ok.isEnabled())
            editor.kind.setCurrentIndex(editor.kind.count()-1)
            self.assertEqual(editor.kind.currentText(), "全瞳方格 253 点")
            editor.preset()
            self.assertTrue(editor.ok.isEnabled())
            saved = config.validate(editor.config())
            self.assertEqual(saved["source_count"], 4096)
            points = source.samples(saved)
            np.testing.assert_array_equal(points[:, :2], illumination_solve.basis("grid"))
            np.testing.assert_allclose(points[:, 2], 1/253)
            editor.undo()
            self.assertFalse(editor.ok.isEnabled())
            self.assertEqual(editor.config()["source_points"], empty)
            editor.kind.setCurrentIndex(0)
            editor.preset()
            self.assertTrue(editor.ok.isEnabled())
            self.assertIn("复眼参考 253", editor.status.text())

    def test_dialog(self):
        from litho.ui.imaging.source_ui import edit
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

