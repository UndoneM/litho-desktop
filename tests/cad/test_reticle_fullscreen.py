"""整版 CAD 全屏回归测试。"""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from litho.cad.reticle_cad import Editor
from litho.cad.reticle_fullscreen import FullScreen


class FullScreenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.d = d = Editor(None, {})
        self.addCleanup(d.deleteLater)
        self.addCleanup(d.shutdown)
        self.addCleanup(d.hide)
        self.bar = d.layout().itemAt(0).layout()
        if not hasattr(d, "fullscreen"):
            d.fullscreen = FullScreen(d, self.bar)
        self.button = d.fullscreen.button
        d.setGeometry(34, 51, 980, 610)
        d.show()
        d.activateWindow()
        self.app.processEvents()

    def key(self, target, key):
        QTest.keyClick(target, key)
        self.app.processEvents()

    def test_toolbar_and_normal_geometry(self):
        d = self.d
        self.assertIs(self.bar.itemAt(self.bar.count()-1).widget(), self.button)
        self.assertFalse(self.button.autoDefault())
        self.assertEqual(self.button.text(), "全屏")
        for flag in (Qt.WindowMinimizeButtonHint, Qt.WindowMaximizeButtonHint,
                     Qt.WindowCloseButtonHint):
            self.assertTrue(d.windowFlags() & flag)
        d.meta.setText("123.456789 mm × 987.654321 mm   ·   DBU 0.000123456 nm")
        d.resize(800, 600)
        self.app.processEvents()
        original = d.geometry()
        for full in (True, False):
            QTest.mouseClick(self.button, Qt.LeftButton)
            self.app.processEvents()
            self.assertEqual(d.isFullScreen(), full)
            self.assertEqual(self.button.text(), "退出全屏" if full else "全屏")
            self.assertLessEqual(d.minimumSizeHint().width(), 800)
            self.assertTrue(d.rect().contains(self.button.geometry()))
            self.assertTrue(d.fields.isVisible())
        self.assertEqual(d.geometry(), original)

    def test_maximized_round_trip(self):
        d = self.d
        original = d.geometry()
        d.showMaximized()
        self.app.processEvents()
        self.key(d, Qt.Key_F11)
        self.assertTrue(d.isFullScreen())
        self.key(d, Qt.Key_F11)
        self.assertFalse(d.isFullScreen())
        self.assertTrue(d.isMaximized())
        d.showNormal()
        self.app.processEvents()
        self.assertEqual(d.geometry(), original)

    def test_child_dialog_handles_its_own_escape(self):
        d = self.d
        self.key(d, Qt.Key_F11)
        child = W.QDialog(d)
        child.open()
        self.app.processEvents()
        self.key(child, Qt.Key_Escape)
        self.assertFalse(child.isVisible())
        self.assertTrue(d.isFullScreen())
        d.showNormal()
        self.app.processEvents()
        self.assertFalse(d.fullscreen.escape.isEnabled())

    def test_escape_with_unsaved_edits(self):
        d = self.d
        d.canvas.cx, d.canvas.cy, d.canvas.pitch = view = (125.75, -351.5, .001)
        d.history.append("edit")
        d.redo_stack.append("redo")
        d.x.setFocus()
        with patch.object(d, "discard", return_value=False) as discard:
            self.key(d.x, Qt.Key_F11)
            self.assertTrue(d.isFullScreen())
            self.key(d.x, Qt.Key_Escape)
            self.assertFalse(d.isFullScreen())
            self.app.sendEvent(d.x, G.QKeyEvent(C.QEvent.KeyPress, Qt.Key_Escape,
                                               Qt.NoModifier, "", True))
            discard.assert_not_called()
            self.assertTrue(d.isVisible())
            self.assertEqual((d.canvas.cx, d.canvas.cy, d.canvas.pitch), view)
            self.assertEqual(d.history, ["edit"])
            self.assertEqual(d.redo_stack, ["redo"])
            self.key(d, Qt.Key_Escape)
            discard.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
