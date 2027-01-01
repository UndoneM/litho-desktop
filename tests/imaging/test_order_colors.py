"""桌面全源级次色、缩图吸附和原始功率读数。"""
import os
from time import monotonic, sleep
from types import SimpleNamespace
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import Qt, QPointF, QEvent, QCoreApplication
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import litho.ui.imaging.all_orders_ui as ui


class OrderColorsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def panel(self, points, powers, amplitude=None):
        # 直接给出光源、频率和功率，使用真实投射、Qt 工作线程和反查。
        beams = np.array(points, dtype=float)
        beams[:, 2] /= beams[:, 2].sum()
        op = SimpleNamespace(beams=beams, size=128., F=8., freq=np.arange(-64, 64),
                             pupil=None, clear=1., edge=1.,
                             _amp=amplitude or (lambda u, v: np.ones_like(u)))
        data = SimpleNamespace(op=op, incident=np.zeros((128, 128)))
        for i, j, power in powers:
            data.incident[64+j, 64+i] = power
        w = self.w = ui.AllOrders(data)
        self.addCleanup(self.close_panel)
        w.set_reference(0, 128)
        w.resize(540, 600)
        w.show()
        w.activate()
        self.wait()
        return w

    def close_panel(self):
        self.w.close()
        self.w.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)

    def wait(self, ready=None):
        ready = ready or (lambda: self.w.result is not None)
        deadline = monotonic()+8
        while not ready() and monotonic() < deadline:
            self.app.processEvents()
            sleep(.004)
        self.app.processEvents()
        self.assertTrue(ready(), self.w.summary.text())

    def test_sparse_diagonal_peaks_and_mouse(self):
        w = self.panel([(0, 0, 1)], [(-m, m, 1) for m in range(-2, 3)])
        w.set_reference(2, 128/np.sqrt(2))
        self.wait()
        w.resize(1100, 820)
        self.app.processEvents()
        for view in w.views:
            view.grab()
            self.assertEqual(len(view.hit_markers), 5)
            r = view.transform()[1]
            w.inspect(-.125 + 3/r, .125, view.index)
            self.assertEqual(w.cell, (350, 450))
            self.assertIn("m = +1", w.breakdown.text())
        w.mode.setCurrentIndex(1)
        self.app.processEvents()
        self.assertFalse(w.views[0].hit_markers)

    def test_reference_source_dialog(self):
        import litho.core.config as config
        import litho.ui.imaging.orders_ui as orders_ui

        c = config.validate(dict(config.defaults(), n=128, size=512, na=.33, wavelength=13.5,
                                 source="nxe19", source_count=121, mask3d_on=False))
        mask = np.tile((np.arange(128) % 16 < 6).astype(float), (128, 1))
        dialog = orders_ui.show_orders(None, c, mask, combined=True)
        self.addCleanup(QCoreApplication.sendPostedEvents, None, QEvent.DeferredDelete)
        self.addCleanup(dialog.close)
        w = self.w = dialog.all_orders
        dialog.reader_buttons[1].click()
        self.assertIs(dialog.tabs.currentWidget(), w)
        w.set_reference(0, 64.)
        self.wait()
        self.assertEqual(dialog.tabs.currentIndex(), 1)
        self.assertEqual(w.key, ("all", 0, 64.))
        result = w.result
        np.testing.assert_allclose(result["groups"].sum(axis=1),
                                   [result["before"], result["after"]], rtol=1e-12)
        self.assertAlmostEqual(result["after"].sum()/result["clear"], dialog.data.average.sum())
        row, col = np.unravel_index(result["after"].argmax(), result["after"].shape)
        w.inspect(2*col/(ui.SIDE-1)-1, 2*row/(ui.SIDE-1)-1, 1)
        self.wait(lambda: bool(w.details.toolTip()))
        self.assertIn("FFT 索引", w.details.text())
        self.assertIn("m = ", w.details.text())

    def test_colors_click_and_axis(self):
        w = self.panel([[0, 0, 1]], [(i, 1, 1) for i in range(-2, 4)])
        self.assertEqual(w.key, ("all", 0, 128.))
        self.assertEqual(w.width(), 540)
        self.assertEqual(w.views[0].height(), w.views[1].height())
        colors = ["#76a6ff", "#41e5ce", "#ffd16b", "#ff868c", "#c99aff", "#acbec9"]
        for view in w.views:
            for m, color in enumerate(colors, -2):
                self.assertEqual(view.image.pixelColor(400+50*m, 350).name(), color)
        view = w.views[1]
        center, r = view.transform()
        target = (center + QPointF(-.25, -.125)*r).toPoint()
        QTest.mouseClick(view, Qt.LeftButton, pos=target)
        self.wait(lambda: bool(w.details.toolTip()))
        self.assertTrue(w.pinned)
        self.assertIn("m = -2", w.details.text())
        self.assertIn("FFT 索引 (-2, +1)", w.details.text())
        for code in ("-2", "+2"):
            QTest.mouseClick(w.chips[code], Qt.LeftButton)
            self.wait()
            self.assertEqual(w.key[0], code)
            self.assertEqual(w.result["counts"].sum(), 1)
            self.assertFalse(w.pinned)
        w.chips["+2"].click()
        w.set_reference(1, 128.)
        self.wait()
        self.assertEqual(w.key, ("all", 1, 128.))
        self.assertEqual(view.image.pixelColor(300, 350).name(), "#ff868c")
        w.inspect(-.25, .125)
        self.wait(lambda: "m = +1" in w.details.text())

    def test_mixed_and_dominant(self):
        w = self.panel([[-.25, 0, 1], [.25, 0, 1]],
                       [(-2, 0, 1), (2, 0, 1), (-1, 0, 1), (3, 0, 3)])
        for view in w.views:
            self.assertEqual(view.image.pixelColor(400, 400).name(), "#ffffff")
            self.assertEqual(view.image.pixelColor(450, 400).name(), "#acbec9")
        w.inspect(0, 0)
        self.wait(lambda: bool(w.details.toolTip()))
        for text in ("混合格", "无过半带", "−2\u00a00.5/", "+2\u00a00.5/"):
            self.assertIn(text, w.breakdown.text())
        for m in ("-2", "+2"):
            self.assertIn("m = "+m, w.details.toolTip())
        w.inspect(.125, 0)
        self.assertIn("主导", w.breakdown.text())
        self.assertIn("其余", w.breakdown.text())

    def test_different_dominant_orders(self):
        # 两个落点量化到同一格，但经过瞳面后的主导带不同。
        w = self.panel([[-.2505, 0, 2], [.2505, 0, 1]],
                       [(-2, 0, 1), (2, 0, 1)], lambda u, v: np.where(u < 0, .25, 1.))
        self.assertEqual(w.views[0].image.pixelColor(400, 400).name(), "#c99aff")
        self.assertEqual(w.views[1].image.pixelColor(400, 400).name(), "#76a6ff")
        w.inspect(0, 0)
        self.assertIn("入瞳 m = +2 主导，出瞳 m = −2 主导", w.breakdown.text())

    def test_db_and_peak_selection(self):
        # 相隔一格的两点在粗视图中重叠，最强格与原格的级次不同。
        w = self.panel([[0, 0, 1], [-.1225, 0, 1]],
                       [(0, 0, 1), (1, 0, .9999), (2, 0, 1e-6), (3, 0, 1e-8)])
        result = w.result
        self.assertEqual(w.views[0].image.pixelColor(401, 400).name(), "#ffd16b")
        w.inspect(.0025, 0)
        self.assertEqual(w.cell, (400, 400))
        self.assertIn("吸附", w.readout.text())
        self.assertIn("m = 0", w.breakdown.text())
        w.zoom_to(32)
        self.app.processEvents()
        w.inspect(.0025, 0)
        self.assertEqual(w.cell, (401, 400))
        self.assertIn("m = +1", w.breakdown.text())
        image = w.views[0].image
        self.assertEqual(image.pixelColor(500, 400).name(), "#c99aff")
        self.assertEqual(image.pixelIndex(550, 400), 0)
        w.inspect(.375, 0)
        self.assertIn("弱点", w.readout.text())
        w.range_db.setValue(80)
        self.assertNotIn("弱点", w.readout.text())
        self.app.processEvents()
        self.assertEqual(w.views[0].image.pixelColor(550, 400).name(), "#acbec9")
        w.mode.setCurrentIndex(1)
        self.app.processEvents()
        self.assertTrue(w.gradient.isVisible())
        self.assertGreater(w.views[0].image.pixelIndex(400, 400),
                           w.views[0].image.pixelIndex(550, 400))
        self.assertIs(w.result, result)
        self.assertFalse(w.delay.isActive())


if __name__ == "__main__":
    unittest.main()
