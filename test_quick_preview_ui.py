"""整版 CAD 快速概览与正式帧交接。用真实读取进程，按阶段领取结果。"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import gdstk
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QImage, QWheelEvent
from PySide6.QtWidgets import QApplication

import config
import gds_preview_ui
from reticle_cad import Editor


class QuickPreviewUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        root = Path(__file__).resolve().parent / "tmp"
        root.mkdir(exist_ok=True)
        folder = TemporaryDirectory(dir=root)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.write("第一版.gds")
        self.d = d = Editor(None, config.defaults())
        self.addCleanup(d.deleteLater)
        self.addCleanup(d.shutdown)
        d.setAttribute(Qt.WA_DontShowOnScreen)
        d.show()
        self.app.processEvents()

    def write(self, filename, split=600, missing=False):
        lib = gdstk.Library(unit=1e-9, precision=1e-9)
        cell = lib.new_cell("TOP")
        cell.add(gdstk.rectangle((0, 0), (split, 1000), 1, 0),
                 gdstk.rectangle((800, 0), (1000, 1000), 2, 0))
        if missing:
            cell.add(gdstk.Reference("MISSING"))
        path = self.folder / filename
        lib.write_gds(path)
        return path

    def wait(self, done):
        deadline = monotonic() + 20
        while not done():
            self.app.processEvents()
            if monotonic() > deadline:
                self.fail(f"{self.d.busy=}, {self.d.pending=}, {self.d.status.text()}")
            sleep(.005)

    def idle(self):
        d = self.d
        self.wait(lambda: not (d.busy or d.pending or d.delay.isActive()))
        self.assertIsNotNone(d.canvas.image, d.status.text())
        self.assertGreater(d.ink_pixels, 0)

    def preview(self):
        d = self.d
        d.quick.min_bytes = 1
        d.load_file(self.path)
        # 暂停正式结果轮询，让小文件也能稳定停在概览阶段。
        d.timer.stop()
        self.assertEqual(d.busy, "open")
        if gds_preview_ui.executable().is_file():
            self.wait(lambda: d.quick.worker is None)
        else:
            image = QImage(64, 64, QImage.Format_RGB32)
            image.fill(Qt.cyan)
            d._quick_ready("TOP", (0., 0., 1000., 1000.), image)
        self.assertEqual(d.preview_name, "TOP")
        self.assertIsNotNone(d.first_preview)
        self.assertIsNone(d.first_frame)
        self.assertIsNotNone(d.canvas.image)
        return d.canvas.image.copy()

    def receive(self, stage):
        d = self.d
        self.wait(lambda: d.pipe.poll())
        d.poll()
        self.assertEqual(d.busy, stage, d.status.text())

    def test_wheel_and_first_frame_handoff(self):
        d = self.d
        canvas = d.canvas
        quick = self.preview()
        self.assertTrue(canvas.isEnabled())
        self.assertTrue(d.zoom_in.isEnabled())
        pitch = canvas.pitch
        pos = QPointF(canvas.width()*.4, canvas.height()*.55)
        anchor = canvas.world(pos)
        event = QWheelEvent(pos, canvas.mapToGlobal(pos), QPoint(), QPoint(0, 120),
                            Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
        self.app.sendEvent(canvas, event)
        self.assertLess(canvas.pitch, pitch)
        for actual, expected in zip(canvas.world(pos), anchor):
            self.assertAlmostEqual(actual, expected)
        d.locate((200., 450.))
        self.receive("inspect")
        self.assertEqual(canvas.image, quick)
        pitch = canvas.pitch
        d.zoom_in.click()
        self.assertLess(canvas.pitch, pitch)
        view = canvas.limits()
        self.assertFalse(d.pending)
        self.assertFalse(d.frames.entries)
        self.receive("frame")
        self.assertIsNone(d.preview_name)
        self.assertEqual(canvas.image, quick)
        self.assertEqual(canvas.limits(), view)
        self.assertIsNone(d.first_frame)
        d.timer.start()
        self.idle()
        self.assertGreaterEqual(d.first_frame, d.first_preview)
        self.assertNotEqual(canvas.image, quick)
        self.assertEqual(d.center(), (200., 450.))
        self.assertEqual(canvas.image_box, view)
        self.assertEqual(canvas.limits(), view)
        self.assertTrue(d.extract.isEnabled())

    def test_preview_cannot_expose(self):
        d = self.d
        self.preview()
        for stage in ("open", "inspect"):
            self.assertEqual(d.busy, stage)
            d.wafer.setValue(d.wafer.value()+1)
            with patch.object(d, "request") as request:
                for button in (d.extract, d.edit, d.save):
                    self.assertFalse(button.isEnabled(), button.text())
                    button.click()
                d.to_wafer()
                request.assert_not_called()
            self.assertIsNone(d.result_config)
            if stage == "open":
                self.receive("inspect")

    def test_switch_file_clears_preview_and_cached_frames(self):
        d = self.d
        other = self.write("第二版.gds", split=200)
        self.preview()
        d.quick.min_bytes = 1 << 30
        d.load_file(other)
        self.assertIsNone(d.canvas.image)
        self.assertIsNone(d.preview_name)
        self.assertIsNone(d.first_preview)
        self.idle()
        old = d.canvas.image.copy()
        key = d._key()
        self.assertTrue(d.frames.entries)
        # 两文件同名顶层、同范围、同图层，只有几何不同。
        d.load_file(self.path)
        self.assertIsNone(d.canvas.image)
        self.assertFalse(d.frames.entries)
        self.assertEqual(d.ink_pixels, 0)
        self.idle()
        self.assertEqual(d._key(), key)
        self.assertNotEqual(d.canvas.image, old)

    def test_visible_layer_cache(self):
        d = self.d
        d.load_file(self.path)
        self.idle()
        full = d.canvas.image.copy()
        total = d.ink_pixels
        item = d.layers.item(1)
        item.setCheckState(Qt.Unchecked)
        self.assertIsNone(d.canvas.image)
        self.idle()
        single = d.canvas.image.copy()
        count = d.ink_pixels
        self.assertNotEqual(single, full)
        self.assertLess(count, total)
        with patch.object(d, "request") as request:
            for state, image, ink in ((Qt.Checked, full, total), (Qt.Unchecked, single, count)):
                item.setCheckState(state)
                self.assertFalse(d.pending)
                self.assertFalse(d.delay.isActive())
                self.assertEqual(d.canvas.image, image)
                self.assertEqual(d.ink_pixels, ink)
                self.assertEqual(set(d.visible_specs), {(1, 0), (2, 0)} if state == Qt.Checked else {(1, 0)})
            request.assert_not_called()

    def test_read_only_frame_cannot_expose_after_cache_hit(self):
        d = self.d
        d.load_file(self.write("只读.gds", missing=True))
        self.idle()
        self.assertTrue(d.notice)
        d.layers.item(1).setCheckState(Qt.Unchecked)
        self.idle()
        d.layers.item(1).setCheckState(Qt.Checked)
        self.assertFalse(d.pending)
        self.assertTrue(d.visible_specs)
        self.assertTrue(d.roi_valid)
        self.assertFalse(d.extract.isEnabled())
        d.extract.click()
        self.assertIsNone(d.busy)
        self.assertIsNone(d.result_config)


if __name__ == "__main__":
    unittest.main()
