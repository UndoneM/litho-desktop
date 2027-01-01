"""整版 CAD 的高 DPI、分区绘图与进度回归。以可控消息替代读取子进程。"""
from collections import deque
import os
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtGui as G, QtWidgets as W
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from litho.cad.reticle_cad import Editor


def pixels(color, width, height):
    return color.to_bytes(4, "little") * (width * height)


def tile(left, top, color):
    return left, top, (3, 7), pixels(color, 7, 3)


class ReticleProgressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.d = d = Editor(None, {})
        self.addCleanup(d.deleteLater)
        self.addCleanup(d.shutdown)
        self.addCleanup(d.hide)
        d.show()
        self.app.processEvents()
        self.messages = deque()
        self.pipe = d.pipe = Mock(spec=["send", "poll", "recv", "close"])
        self.pipe.poll.side_effect = lambda *args: bool(self.messages)
        self.pipe.recv.side_effect = self.messages.popleft
        d.generation = SimpleNamespace(value=0)
        d.meter = SimpleNamespace(value=0)
        d.started = perf_counter()
        d.name = "TOP"
        d.bounds = (0, 0, 1000, 1000)
        layer = W.QListWidgetItem("1 / 0", d.layers)
        layer.setData(Qt.UserRole, (1, 0))
        layer.setCheckState(Qt.Checked)
        d.schedule()
        d.delay.stop()

    def start_frame(self):
        d = self.d
        d.delay.stop()
        d.render()
        self.assertEqual(d.busy, "frame")
        self.assertEqual(d.requested[0], d.revision)
        return d.revision

    def deliver(self, op, data):
        self.messages.append((op, data))
        self.d.poll()
        self.assertFalse(self.messages)

    def finish_frame(self):
        _, _, w, h = self.d.requested
        self.deliver("frame", (pixels(0xff125678, w, h), "完成", w*h))
        self.assertIsNone(self.d.busy)

    def test_dpi_changes_raster_size_without_changing_world_box(self):
        d = self.d
        canvas = d.canvas
        box = canvas.limits()
        with patch.object(canvas, "devicePixelRatioF", return_value=1.0):
            key = d._key()
        with patch.object(canvas, "devicePixelRatioF", return_value=2.0):
            self.start_frame()
            _, requested_box, w, h = d.requested
            self.assertEqual(requested_box, box)
            self.assertEqual((w, h), (canvas.width()*2, canvas.height()*2))
            self.assertNotEqual(d._frame_key, key)
            self.assertEqual(self.pipe.send.call_args.args[0][1][1:4], (box, w, h))

    def test_dpi_limit_preserves_aspect_ratio(self):
        d = self.d
        canvas = d.canvas
        with patch.object(canvas, "devicePixelRatioF", return_value=8.0):
            self.start_frame()
        _, box, w, h = d.requested
        self.assertEqual(max(w, h), 4096)
        scale = 4096 / max(canvas.width(), canvas.height())
        self.assertEqual((w, h), (round(canvas.width()*scale), round(canvas.height()*scale)))
        self.assertEqual(box, canvas.limits())

    def test_mode_separates_cached_frames(self):
        d = self.d
        self.assertIsInstance(d.display_mode, W.QComboBox)
        self.assertGreaterEqual(d.display_mode.count(), 2)
        original = d.display_mode.currentIndex()
        self.start_frame()
        key = d._frame_key
        self.finish_frame()
        self.assertIsNotNone(d.frames.get(key))
        other = (original + 1) % d.display_mode.count()
        d.display_mode.setCurrentIndex(other)
        self.assertNotEqual(d._key(), key)
        self.assertFalse(d._reuse(d._key()))
        self.start_frame()
        op, args = self.pipe.send.call_args.args[0]
        self.assertEqual((op, args[4:]), ("frame", (other, d.revision)))
        self.finish_frame()
        d.display_mode.setCurrentIndex(original)
        self.assertEqual(d._key(), key)
        self.assertTrue(d._reuse(key))
        self.assertEqual(self.pipe.send.call_count, 2)

    def test_batch_composes_tiles_without_finishing_frame(self):
        d = self.d
        rev = self.start_frame()
        a, b = 0xff123456, 0xffabcdef
        self.deliver("tile", (rev, [tile(11, 17, a), tile(31, 7, b)]))
        self.assertEqual(d.busy, "frame")
        self.assertIsNone(d.frames.get(d._frame_key))
        img = d.canvas.image
        self.assertIsInstance(img, G.QImage)
        self.assertEqual((img.width(), img.height()), d.requested[2:4])
        self.assertEqual(d.canvas.image_box, d.requested[1])
        self.assertEqual(img.pixel(17, 19), a)
        self.assertEqual(img.pixel(31, 7), b)
        d._tile((rev, [tile(31, 7, a)]))
        self.assertEqual(d.canvas.image.pixel(11, 17), a)
        self.assertEqual(d.canvas.image.pixel(31, 7), a)
        self.finish_frame()
        self.assertEqual(d.canvas.image.pixel(11, 17), 0xff125678)

    def test_invalid_tiles_do_not_overwrite_valid_pixels(self):
        d = self.d
        rev = self.start_frame()
        w, h = d.requested[2:4]
        d._tile((rev, [tile(0, 0, 0xff00ff00)]))
        before = d.canvas.image.copy()
        d._tile((rev, [tile(-1, 0, 0xffff0000), tile(w-1, h-1, 0xffff0000),
                       (0, 0, (3, 7), b"short")]))
        self.assertEqual(d.canvas.image, before)

    def test_superseded_tiles_while_waiting_and_after_restart(self):
        d = self.d
        old = self.start_frame()
        d._tile((old, [tile(3, 9, 0xff778899)]))
        d.canvas.zoom(2)
        d.delay.stop()
        self.assertNotEqual(d.revision, old)
        self.assertEqual(d.generation.value, d.revision)
        stale = (old, [tile(3, 9, 0xffff0000)])
        before = d.canvas.image.copy() if d.canvas.image is not None else None
        self.deliver("tile", stale)
        self.assertEqual(d.canvas.image, before)
        self.assertEqual(d.busy, "frame")
        self.deliver("superseded", None)
        if not d.busy:
            self.start_frame()
        self.assertEqual(d.requested[0], d.revision)
        d._tile((d.revision, [tile(3, 9, 0xff001122)]))
        d._tile(stale)
        self.assertEqual(d.canvas.image.pixel(3, 9), 0xff001122)

    def test_open_and_index_progress(self):
        d = self.d
        d.busy = "open"
        d.poll()
        self.assertEqual((d.progress.minimum(), d.progress.maximum()), (0, 0))
        opening = d.stage.text()
        d.busy = None
        d.request("inspect", d.name)
        d.meter.value = 47
        d.poll()
        self.assertEqual((d.progress.maximum(), d.progress.value()), (100, 47))
        self.assertNotEqual(d.stage.text(), opening)
        self.assertIn("47%", d.stage.text())

    def test_meter_advances_before_final_reply(self):
        d = self.d
        self.assertIsInstance(d.progress, W.QProgressBar)
        self.assertIsInstance(d.stage, W.QLabel)
        self.start_frame()
        for value in (35, 99):
            d.meter.value = value
            d.poll()
            self.assertTrue(d.progress.isVisible())
            self.assertTrue(d.stage.isVisible())
            self.assertIn(f"{value}%", d.stage.text())
            self.assertEqual(d.progress.value(), value)
            self.assertLess(d.progress.value(), d.progress.maximum())
        self.assertEqual(d.busy, "frame")
        self.finish_frame()
        self.assertEqual(d.progress.value(), 100)

    def test_cancel_discards_partial_frame_and_late_tiles(self):
        d = self.d
        rev = self.start_frame()
        batch = (rev, [tile(3, 9, 0xff123456)])
        d._tile(batch)
        self.assertIsNotNone(d.canvas.image)
        d.meter.value = 63
        d.poll()
        self.assertEqual(d.progress.value(), 63)
        self.assertTrue(d.cancel.isVisible())
        QTest.mouseClick(d.cancel, Qt.LeftButton)
        self.pipe.close.assert_called_once_with()
        self.assertIsNone(d.pipe)
        self.assertIsNone(d.busy)
        self.assertFalse(d.pending)
        self.assertFalse(d.delay.isActive())
        self.assertFalse(d.timer.isActive())
        self.assertFalse(d.frames.entries)
        d._tile(batch)
        self.assertIsNone(d.canvas.image)
        self.assertTrue(d.progress.isHidden() or d.progress.value() <= d.progress.minimum())


if __name__ == "__main__":
    unittest.main()
