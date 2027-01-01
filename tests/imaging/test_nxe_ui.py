"""离屏检查 3400B 图谱、照明瞳预览及成像入口。"""
import os
import unittest

import numpy as np

import litho.core.config as config
import litho.imaging.source as source


class ReferenceEditor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_modes_preview_and_imaging(self):
        import litho.imaging.nxe3400 as nxe3400
        from litho.imaging.optics import Optics
        from litho.ui.imaging.source_ui import Editor
        import litho.ui.imaging.pupil_view as pupil_view

        keys = [f"nxe{i:02}" for i in range(1, 23)]
        self.assertEqual(list(source.MODES), [
            "disk", "ring", "x", "y", "quad", "quad45", "point", "custom", *keys])
        editor = Editor(None, dict(source="disk", source_count=49))
        self.addCleanup(editor.close)
        for key in keys:
            with self.subTest(mode=key):
                editor.mode.setCurrentIndex(editor.mode.findData(key))
                self.assertIn("3400B", editor.mode.currentText())
                self.assertIn("非实机标定", editor.status.text())
                self.assertTrue(editor.ok.isEnabled())
                for name, box in editor.inputs.items():
                    self.assertEqual(box.isEnabled(), name == "source_count")
                saved = config.validate(editor.config())
                self.assertEqual(saved["source"], key)
                expected = nxe3400.samples(key, 49)
                np.testing.assert_allclose(source.samples(saved), expected[expected[:, 2] > 0])
                display = pupil_view.directions(expected[expected[:, 2] > 0])
                self.assertEqual(editor.canvas.image, pupil_view.pupil(display, display[:, 2].max()))
        editor.inputs["source_count"].setValue(17)
        cfg = dict(editor.config(), n=32)
        engine = Optics(cfg, np.ones((32, 32)))
        np.testing.assert_allclose(engine.beams, source.samples(cfg))
        np.testing.assert_allclose(engine.image(0), 1, atol=1e-12)
        np.testing.assert_allclose(pupil_view.directions(editor.points),
                                   pupil_view.directions(engine.beams))
        for count in (0, 1.5, 65537):
            with self.assertRaises(ValueError):
                source.samples(dict(cfg, source_count=count))

    def test_wafer_source_dependencies(self):
        import litho.scanning.scan as scan
        from litho.ui.scanning.wafer_ui import _exposure_inputs, _same_inputs

        plan = scan.options({})

        def inputs(mode, **changes):
            cfg = dict(source=mode, source_count=49, inner=.3, outer=.8, pole=.6, radius=.1)
            return _exposure_inputs(cfg | changes, plan, .25)

        for mode in source.NXE_MODES:
            with self.subTest(mode=mode):
                original = inputs(mode)
                self.assertTrue(_same_inputs(original, inputs(
                    mode, inner=.4, outer=.9, pole=.5, radius=.2, source_points=[[0, 0, 1]])))
                self.assertFalse(_same_inputs(original, inputs(mode, source_count=50)))
                self.assertFalse(_same_inputs(original, inputs("nxe02" if mode == "nxe01" else "nxe01")))
        for mode, key in (("ring", "inner"), ("disk", "outer"), ("x", "pole"), ("quad45", "radius")):
            self.assertFalse(_same_inputs(inputs(mode), inputs(mode, **{key: .25})))

    def test_gallery_from_sidebar(self):
        from PySide6.QtWidgets import QWidget
        from litho.ui.imaging.nxe_gallery import Gallery

        sidebar = QWidget()
        sidebar.resize(317, 520)
        self.addCleanup(sidebar.close)
        gallery = Gallery(sidebar, "nxe22")
        self.addCleanup(gallery.close)
        gallery.show()
        self.app.processEvents()
        self.assertGreater(gallery.width(), sidebar.width())
        self.assertLessEqual(gallery.width(), sidebar.screen().availableGeometry().width())
        gallery.resize(420, 450)
        self.app.processEvents()
        tiles = gallery.tiles
        self.assertEqual(gallery.selected_mode(), "nxe22")
        self.assertEqual(tiles.horizontalScrollBar().maximum(), 0)
        self.assertTrue(tiles.viewport().rect().contains(tiles.visualItemRect(tiles.currentItem())))

    def test_gallery_click_and_cancel(self):
        from PySide6.QtCore import Qt, QTimer
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QScrollArea
        from litho.ui.imaging.source_ui import Editor

        editor = Editor(None, dict(source="ring", source_count=37))
        self.addCleanup(editor.close)
        editor.resize(660, 540)
        editor.show()
        self.app.processEvents()
        self.assertLessEqual(editor.width(), 680)
        self.assertEqual(editor.findChild(QScrollArea).horizontalScrollBar().maximum(), 0)
        seen = []

        def select_last():
            gallery = self.app.activeModalWidget()
            tiles = gallery.tiles
            seen.extend(tiles.item(i).data(Qt.UserRole) for i in range(tiles.count()))
            item = tiles.item(tiles.count()-1)
            tiles.scrollToItem(item)
            QTest.mouseClick(tiles.viewport(), Qt.LeftButton,
                             pos=tiles.visualItemRect(item).center())
            if gallery.isVisible():
                gallery.reject()

        QTimer.singleShot(0, select_last)
        editor.gallery_btn.click()
        self.assertEqual(seen, [f"nxe{i:02}" for i in range(1, 23)])
        self.assertEqual(editor.config()["source"], "nxe22")
        self.assertEqual(editor.config()["source_count"], 37)
        QTimer.singleShot(0, lambda: self.app.activeModalWidget().reject())
        editor.gallery_btn.click()
        self.assertEqual(editor.config()["source"], "nxe22")
        editor.clear()
        editor.undo()
        self.assertEqual(editor.config()["source"], "nxe22")


if __name__ == "__main__":
    unittest.main()
