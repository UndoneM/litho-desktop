"""Offscreen integration of the three diffraction readers on one exposure."""
import os
import time
import unittest
from threading import Event
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6 import QtCore as C, QtWidgets as Q
from PySide6.QtTest import QTest

import litho.imaging.layout as layout
import litho.ui.imaging.orders_ui as orders_ui


class OrderModesUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = Q.QApplication.instance() or Q.QApplication([])

    def setUp(self):
        # Four periods, six pupil radii per field. +Y first order passes only
        # the first beam. Both beams pass DC with different apodization.
        c = dict(n=128, size=192, pattern="dot", count=4, cd=16, gap=32,
                 na=.5, wavelength=16, mask3d_on=False, apo_edge=.8,
                 source="custom", source_points=[[0, 0, 1], [0, .5, 3]])
        self.mask = layout.raster(c)
        self.w = orders_ui.show_orders(None, c, self.mask, combined=True)
        self.addCleanup(self.close_dialog)
        self.s, self.g = self.w.strict, self.w.grid

    def wait(self, ready):
        deadline = time.monotonic()+10
        while True:
            self.app.processEvents()
            if ready():
                return
            if time.monotonic() > deadline:
                self.fail(f"Reader timeout: {self.s.status.text()} / {self.g.status.text()}")
            time.sleep(.005)

    def close_dialog(self):
        if self.w in orders_ui._windows:
            self.w.close()
            C.QCoreApplication.sendPostedEvents(None, C.QEvent.DeferredDelete)
            self.app.processEvents()
        self.assertNotIn(self.w, orders_ui._windows)

    def switch(self, index):
        self.w.reader_buttons[index].click()
        self.assertEqual(self.w.reader.currentIndex(), index)
        self.assertTrue(self.w.reader_buttons[index].isChecked())

    def click_cell(self, table, row, col):
        cell = table.item(row, col)
        table.scrollToItem(cell)
        self.app.processEvents()
        point = table.visualItemRect(cell).center()
        self.assertIs(table.itemAt(point), cell)
        QTest.mouseClick(table.viewport(), C.Qt.LeftButton, pos=point)

    def exported(self, panel):
        self.assertTrue(panel.export.isEnabled())
        header, *rows = panel.rows()
        self.assertEqual(len(header), len(set(header)))
        return [dict(zip(header, row, strict=True)) for row in rows]

    def test_parameter_labels_at_narrow_width(self):
        w, s, g = self.w, self.s, self.g
        w.resize(800, 720)

        def check_field(widget, name, help_text):
            self.app.processEvents()
            self.assertEqual(w.width(), 800)
            label, = [t for t in w.findChildren(Q.QLabel) if t.buddy() is widget]
            self.assertTrue(label.isVisible() and widget.isVisible())
            self.assertIn(name, label.text())
            self.assertEqual(label.toolTip(), widget.toolTip())
            self.assertIn(help_text, widget.toolTip())
            self.assertGreaterEqual(label.width(), label.sizeHint().width())
            self.assertFalse(label.geometry().intersects(widget.geometry()))

        check_field(s.pitch, "节距（Pitch）", "中心距")
        check_field(s.cd, "亮线宽（CD）", "Critical Dimension")
        duty, = [t for t in s.findChildren(Q.QLabel) if "Duty Cycle" in t.text()]
        self.assertIn("亮线宽", duty.toolTip())
        self.assertGreaterEqual(duty.width(), duty.sizeHint().width())
        self.switch(1)
        check_field(w.all_orders.pitch, "参考节距（Pitch）", "分带")
        w.tabs.setCurrentIndex(0)
        check_field(w.pitch, "参考节距（Pitch）", "分带")
        self.assertEqual(w.pitch.toolTip(), w.all_orders.pitch.toolTip())
        self.switch(2)
        check_field(g.px, "X 节距", "X Pitch")
        check_field(g.py, "Y 节距", "Y Pitch")
        self.wait(lambda: g.result is not None)
        for col in range(g.matrix.columnCount()):
            self.assertGreaterEqual(g.matrix.columnWidth(col), g.matrix.sizeHintForColumn(col))

    def test_strict_default_and_probe_survive_switches(self):
        w, s = self.w, self.s
        self.assertIs(w.reader.currentWidget(), s)
        self.assertTrue(w.reader_buttons[0].isChecked())
        self.wait(lambda: s.result is not None)
        self.assertEqual(s.key[1:3], (48, 16))
        s.axis.setCurrentIndex(2)
        s.pitch.setValue(60)
        s.cd.setValue(24)
        s.beam.setCurrentIndex(2)
        self.wait(lambda: s.result is not None)
        strict_key = s.key
        self.assertEqual(strict_key, (2, 60, 24, s.limit.value(), 1))
        panel = w.all_orders
        self.assertFalse(panel.active)
        self.assertFalse(panel.delay.isActive())
        self.assertIsNone(panel.job)
        self.assertIsNone(panel.result)

        self.switch(1)
        self.assertIs(w.reader.currentWidget(), w.tabs)
        self.assertEqual([w.tabs.tabText(i) for i in range(w.tabs.count())],
                         ["单照明点与频谱", "全照明点 · 入瞳与出瞳"])
        self.assertIs(w.tabs.currentWidget(), panel)
        self.wait(lambda: panel.result is not None)
        self.assertAlmostEqual(w.all_orders.result["after"].sum(),
                               w.data.average_total*w.data.op.clear)
        w.tabs.setCurrentIndex(0)
        w.axis.setCurrentIndex(1)
        w.pitch.setValue(56)
        w.move_probe(.2, -.3)
        original = w.current.copy()
        self.switch(0)
        self.wait(lambda: self.s.result is not None)
        self.assertEqual(s.key, strict_key)
        self.assertEqual((s.axis.currentIndex(), s.pitch.value(), s.cd.value(),
                          s.beam.currentIndex()), (2, 60, 24, 2))
        self.switch(2)
        self.assertEqual(self.g.key[:2], (56, 56))
        self.switch(1)
        self.assertEqual(w.tabs.currentIndex(), 0)
        self.assertEqual((w.axis.currentIndex(), w.pitch.value()), (1, 56))
        self.assertEqual(w.source, (.2, -.3))
        np.testing.assert_array_equal(w.current, original)

    def test_strict_filter_extinction_and_export(self):
        s = self.s
        s.axis.setCurrentIndex(1)  # +2 at 2/3 and 7/6 along Y.
        s.pitch.setValue(96)  # +/-2 inside on axis, so extinction is not clipping.
        half = next(b for b in s.findChildren(Q.QPushButton) if "50%" in b.text())
        half.click()
        self.wait(lambda: s.result is not None)
        k = s.limit.value()
        self.assertEqual(s.cd.value(), 48)
        self.click_cell(s.table, k+2, 0)
        self.assertEqual(s.filter.currentData(), 2)
        self.assertEqual([len(p._x) for p in s.plots], [2, 0])
        s.outside.click()
        self.assertEqual([len(p._x) for p in s.plots], [1, 0])
        rows = self.exported(s)
        self.assertEqual([r["m"] for r in rows], list(range(-k, k+1)))
        for m in (-2, 2):
            r = rows[k+m]
            self.assertEqual(r["source"], "all")
            self.assertGreater(r["inside_count"], 0)
            self.assertEqual((r["incident"], r["exit"], r["state"]), (0, 0, "消光"))
            self.assertEqual(s.table.item(k+m, 6).text(), "消光")
        self.assertAlmostEqual(rows[k+1]["incident"], 1/np.pi**2)
        self.click_cell(s.table, k+2, 0)
        self.assertIsNone(s.filter.currentData())
        self.assertGreater(len(s.plots[1]._x), 0)

    def test_strict_invalid_recovery_direction_single_beam(self):
        s = self.s
        self.wait(lambda: s.result is not None)
        s.cd.setValue(49)
        self.wait(lambda: not s.delay.isActive() and not s.job and not s.pending)
        self.assertIsNone(s.result)
        self.assertFalse(s.export.isEnabled())
        self.assertEqual(s.table.rowCount(), 0)
        self.assertIn("周期", s.status.text())
        s.cd.setValue(24)
        s.beam.setCurrentIndex(2)
        h = np.sqrt(.5)
        for axis, (dx, dy) in enumerate(((1, 0), (0, 1), (-h, h), (h, h))):
            with self.subTest(axis=axis):
                s.axis.setCurrentIndex(axis)
                self.wait(lambda: s.result is not None)
                d = s.result
                np.testing.assert_array_equal(d["beam"], 1)
                np.testing.assert_allclose(d["u"], dx*d["mx"]*2/3, atol=1e-14)
                np.testing.assert_allclose(d["v"], .5+dy*d["mx"]*2/3, atol=1e-14)
                dc = self.exported(s)[s.limit.value()]
                self.assertEqual((dc["beam_count"], dc["source"]), (1, 2))
                self.assertAlmostEqual(dc["incident"], .25)
                self.assertAlmostEqual(dc["exit"], .25*.95**2)

    def test_grid_selection_alignment_and_export(self):
        g = self.g
        self.switch(2)
        self.wait(lambda: g.projected is not None)
        k = g.limit.value()
        self.click_cell(g.matrix, k-1, k)
        self.wait(lambda: g.projected is not None)
        self.assertEqual((g.mx, g.my), (0, 1))
        self.assertIn("X 零级带", g.compare.text())
        self.assertTrue(g.result["aligned"].all())
        first = abs(np.fft.fft2(self.mask)[4, 0]/self.mask.size)**2
        for name, power in (("before", first/4), ("after", first/4*(1-.2*4/9)**2)):
            self.assertAlmostEqual(g.projected[name].sum(), power)
            self.assertAlmostEqual(g.result[name][k+1, k], power)
        rows = self.exported(g)
        self.assertEqual(len(rows), (2*k+1)**2)
        r = next(t for t in rows if (t["mx"], t["my"]) == (0, 1))
        self.assertEqual((r["statistic"], r["source"], r["pairs"]), ("cell", "all", 1))
        self.assertAlmostEqual(r["in_pupil"], first/4)
        self.assertAlmostEqual(r["exit"], g.projected["after"].sum())
        self.assertAlmostEqual(r["dc_in_pupil"], self.mask.mean()**2)
        self.assertAlmostEqual(sum(t["exit"] for t in rows)+r["rest_exit"],
                               self.w.data.average_total*self.w.data.op.clear)
        g.beam.setCurrentIndex(1)
        g.py.setValue(47)
        self.wait(lambda: g.projected is not None)
        self.assertFalse(g.result["aligned"][k+1, k])
        self.assertAlmostEqual(g.projected["before"].sum(), first)
        g.exact.setCurrentIndex(1)
        self.wait(lambda: g.result is not None)
        self.assertIsNone(g.projected)
        self.assertEqual(g.matrix.item(k-1, k).text(), "—")
        self.assertEqual(g.result["pairs"][k+1, k], 0)
        self.assertGreaterEqual(g.result["rest_before"], first*.99)
        g.align.click()
        self.wait(lambda: g.projected is not None)
        self.assertEqual(g.key, (48, 48, k, 0, True))
        self.assertAlmostEqual(g.projected["before"].sum(), first)
        r = next(t for t in self.exported(g) if (t["mx"], t["my"]) == (0, 1))
        self.assertEqual((r["statistic"], r["fft_aligned"], r["source"]), ("center", 1, 1))
        g.reset.click()
        self.wait(lambda: g.projected is not None)
        self.assertEqual((g.mx, g.my), (0, 0))
        self.assertAlmostEqual(g.projected["after"].sum(), self.mask.mean()**2)

    def test_rapid_changes_and_close_during_projection(self):
        s, g = self.s, self.g
        for i in range(3):
            self.switch(2)
            g.limit.setValue(i+1)
            self.switch(1)
            self.switch(0)
            s.limit.setValue(i+3)
        self.wait(lambda: s.result is not None)
        self.assertEqual(len(self.exported(s)), 11)
        self.assertIsNone(g.pending)
        self.assertFalse(g.delay.isActive())
        # Hold an actual Qt worker until shutdown signals cancellation. Bound
        # the wait so a regression in cancellation cannot hang the test run.
        started, stopped = Event(), Event()

        def projection(*args, cancel, **kwargs):
            started.set()
            deadline = time.monotonic()+4
            while not cancel() and time.monotonic() < deadline:
                time.sleep(.002)
            if cancel():
                stopped.set()
            raise InterruptedError

        with patch("litho.ui.imaging.order_modes_ui.grid_orders.project_cell", projection):
            self.switch(2)
            self.wait(started.is_set)
            self.assertEqual(g.matrix.rowCount(), 7)
            self.assertTrue(g.job.isRunning())
            self.close_dialog()
            self.assertTrue(stopped.is_set())


if __name__ == "__main__":
    unittest.main()
