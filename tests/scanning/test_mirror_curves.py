"""离屏验证镜组通道、时间取样、绘图与鼠标联动。"""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import litho.ui.scanning.mirror_curves as curves


class MirrorCurvesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.w = curves.MirrorCurves()
        self.addCleanup(self.w.deleteLater)
        self.addCleanup(self.w.close)
        self.w.resize(360, 300)
        self.w.show()
        self.t = np.array([1240., 1240.5, 1245., 1260.])
        self.data = np.arange(46.) + np.array([0., 10., -30., 90.])[:, None]
        self.w.set_data(self.t, self.data)
        self.app.processEvents()

    def test_overview_each_axis_and_single_mirror_columns(self):
        w = self.w
        names = ['M1', 'M2', 'M3', 'M4', 'M6']
        self.assertEqual([ch.name for ch in w._channels], names)
        np.testing.assert_array_equal(w._current, [2, 8, 14, 20, 26])
        w.set_time(1245.)
        for axis, name in enumerate(('Tx', 'Ty', 'Tz', 'Rx', 'Ry', 'Rz')):
            w.set_data(self.t, self.data, axis=axis)
            np.testing.assert_array_equal(w._current, self.data[2, axis:30:6])
            self.assertEqual(w._channels[0].unit, name+' / '+('nm' if axis < 3 else 'µrad'))
        for j, mirror in enumerate((1, 2, 3, 4, 6)):
            w.set_data(self.t, self.data, mirror)
            self.assertEqual([ch.name for ch in w._channels], ['Tx', 'Ty', 'Tz', 'Rx', 'Ry', 'Rz'])
            self.assertEqual([ch.unit for ch in w._channels], ['nm']*3 + ['µrad']*3)
            np.testing.assert_array_equal(w._current, self.data[2, 6*j:6*j+6])
        w.set_data(self.t, self.data, -1)
        self.assertEqual([ch.name for ch in w._channels], [f'DM{i:02d}' for i in range(1, 17)])
        np.testing.assert_array_equal(w._current, self.data[2, 30:])

    def test_fixed_m5_draws_six_zero_traces_even_with_nonzero_input(self):
        w = self.w
        w.set_data(self.t, self.data+100, 5)
        self.assertIn('M5 固定', w.accessibleDescription())
        for ms in (1240, 1243.125, 1260):
            w.set_time(ms)
            np.testing.assert_array_equal(w._current, np.zeros(6))
        with patch.object(curves, '_text', wraps=curves._text) as text:
            image = w.grab().toImage()
            self.assertIn('M5 固定', [call.args[-1] for call in text.call_args_list])
        g, dpr = w._layout, image.devicePixelRatioF()
        for row in range(6):
            y = int((row+.5)*g.step*dpr)
            for f in (.1, .5, .9):
                x = int((g.left+g.span*f)*dpr)
                self.assertLess(image.pixelColor(x, y).red(), 145)
        w.set_data(self.t, self.data, 6)
        self.assertNotIn('固定', w.accessibleDescription())
        np.testing.assert_array_equal(w._current, self.data[-1, 24:30])

    def test_irregular_absolute_time_clamp_and_no_seek_feedback(self):
        w, emitted = self.w, []
        w.seek.connect(emitted.append)
        for ms, offset in [(0, 0), (1240.125, 2.5), (1240.5, 10), (1242.75, -10),
                           (1245, -30), (1250, 10), (1260, 90), (9999, 90)]:
            w.set_time(ms)
            self.assertEqual(w._time, max(1240, min(ms, 1260)))
            np.testing.assert_allclose(w._current, np.arange(2., 30., 6)+offset)
        self.assertEqual(emitted, [])
        self.t[:] = 0
        self.data[:] = 0
        w.set_time(1240.5)
        self.assertEqual(w._current[0], 12.)

    def test_empty_single_and_coincident_times(self):
        w, emitted = self.w, []
        w.seek.connect(emitted.append)
        w.set_data([], np.empty((0, 46)))
        w.set_time(1.)
        QTest.mouseClick(w, Qt.LeftButton, pos=QPoint(240, 100))
        self.assertFalse(w.grab().isNull())
        self.assertEqual(emitted, [])
        for n in (1, 4):
            w.set_data([91.75]*n, self.data[:n], 6)
            w.set_time(-10.)
            np.testing.assert_array_equal(w._current, self.data[n-1, 24:30])
            self.assertFalse(w.grab().isNull())
            QTest.mouseClick(w, Qt.LeftButton, pos=QPoint(260, 100))
            self.assertEqual(emitted[-1], 91.75)
        w.set_data([1, 2, 2, 3], self.data)
        w.set_time(2.)
        self.assertEqual(w._current[0], -28)

    def test_double_click_mirror_number_not_row_index(self):
        w, chosen = self.w, []
        w.choose.connect(chosen.append)
        for row in range(5):
            QTest.mouseDClick(w, Qt.LeftButton, pos=QPoint(20 if row%2 else 240, int((row+.5)*w._layout.step)))
        QTest.mouseDClick(w, Qt.LeftButton, pos=QPoint(20, 296))
        for mirror in (1, 5, -1):
            w.set_data(self.t, self.data, mirror)
            QTest.mouseDClick(w, Qt.LeftButton, pos=QPoint(20, 35))
        self.assertEqual(chosen, [1, 2, 3, 4, 6])

    def test_seek_click_and_drag_stay_with_starting_column(self):
        w, emitted = self.w, []
        w.seek.connect(emitted.append)
        for mirror in (0, 5, -1):
            w.set_data(self.t, self.data, mirror)
            g = w._layout
            for col in range(g.cols):
                x = col*g.width + g.left
                click = QPoint(round(x + g.span*.25), 40)
                QTest.mouseClick(w, Qt.LeftButton, pos=click)
                self.assertAlmostEqual(emitted[-1], 1245., delta=10.1/g.span)
                QTest.mousePress(w, Qt.LeftButton, pos=click)
                QTest.mouseMove(w, QPoint(359, 70))
                self.assertEqual(emitted[-1], 1260.)
                QTest.mouseMove(w, QPoint(2, 90))
                QTest.mouseRelease(w, Qt.LeftButton, pos=QPoint(2, 90))
                self.assertEqual(emitted[-1], 1240.)
                self.assertEqual(w._time, emitted[-1])
                QTest.mouseMove(w, click)
                self.assertEqual(emitted[-1], 1240.)

    def test_release_updates_final_position_without_duplicate_click(self):
        w, emitted = self.w, []
        w.seek.connect(emitted.append)
        g = w._layout
        start, end = QPoint(round(g.left), 35), QPoint(round(g.right), 35)
        QTest.mouseClick(w, Qt.LeftButton, pos=start)
        self.assertEqual(emitted, [1240.])
        QTest.mousePress(w, Qt.LeftButton, pos=start)
        QTest.mouseRelease(w, Qt.LeftButton, pos=end)
        self.assertEqual(emitted, [1240., 1240., 1260.])

    def test_time_labels_stay_distinct_in_narrow_absolute_windows(self):
        w = self.w
        for width in (360, 550, 1200):
            w.resize(width, 300)
            for span in (0.000003, 62.5):
                times = np.linspace(10341.123456, 10341.123456+span, 4)
                w.set_data(times, self.data)
                with patch.object(curves, '_text', wraps=curves._text) as draw:
                    w.grab()
                ticks = [(call.args[1], float(call.args[3])) for call in draw.call_args_list
                         if call.args[2] == Qt.AlignCenter]
                self.assertGreaterEqual(len(ticks), 2)
                for (a, t1), (b, t2) in zip(ticks, ticks[1:]):
                    self.assertGreater(b.left()-a.right(), 2)
                    self.assertLess(t1, t2)
                self.assertAlmostEqual(ticks[0][1], times[0], delta=min(.005, span/10))
                self.assertAlmostEqual(ticks[-1][1], times[-1], delta=min(.005, span/10))

    def test_constant_ranges_gaps_and_signed_labels(self):
        w = self.w
        data = self.data.copy()
        data[:, :6] = [0, 1e-9, -.031, 1.25e3, np.nan, 2]
        data[1, 5] = np.nan
        w.set_data(self.t, data, 1)
        for peak, limit in zip((0, 1e-9, .031, 1250, 0, 2), w._limits):
            self.assertGreater(limit, 0)
            self.assertGreaterEqual(limit, peak)
            self.assertLessEqual(limit, peak*2 if peak else 1)
        self.assertEqual(curves._signed(-0.), '0')
        self.assertEqual(curves._signed(1.25), '+1.25')
        self.assertEqual(curves._signed(-.031), '−0.031')
        w.set_time(1240.25)
        self.assertEqual(curves._signed(w._current[-1]), '—')
        self.assertFalse(w.grab().isNull())
        w.set_time(1245.)
        self.assertEqual(w._current[-1], 2)

    def test_responsive_rows_ticks_and_cursor_cache(self):
        w = self.w
        for width, height in [(360, 300), (550, 300), (552, 701), (821, 485), (1200, 750)]:
            w.resize(width, height)
            for mirror, count in [(0, 5), (6, 6), (-1, 16)]:
                with self.subTest(width=width, height=height, mirror=mirror):
                    w.set_data(self.t, self.data, mirror)
                    w.set_time(1240.)
                    a = w.grab().toImage()
                    background, g = w._background, w._layout
                    self.assertEqual(g.cols*g.rows, count)
                    self.assertGreater(g.span, 45)
                    self.assertGreater(g.amplitude, 6)
                    w.set_time(1250.)
                    b = w.grab().toImage()
                    self.assertIs(w._background, background)
                    self.assertNotEqual(a, b)
                    x = int((g.left+g.span/2)*b.devicePixelRatioF())
                    self.assertNotEqual(b.pixelColor(x, 2), QColor('white'))
            old = w._background
            w.resize(width+1, height)
            w.grab()
            self.assertIsNot(old, w._background)

    def test_dense_trace_preserves_peaks_and_full_resolution_sampling(self):
        t = np.linspace(100., 200., 20001)
        data = np.zeros((len(t), 46))
        data[508:510, 2] = [2., -1.]
        x, y = curves._envelope(t, data[:, 2], 1)
        self.assertLessEqual(len(x), 404)
        self.assertTrue(np.all(np.diff(x) > 0))
        np.testing.assert_array_equal(y[y != 0], [2., -1.])
        self.w.set_data(t, data)
        self.w.grab()
        self.w.set_time((t[508]+t[509])/2)
        self.assertAlmostEqual(self.w._current[0], .5)

    def test_invalid_data_does_not_replace_last_plot(self):
        w = self.w
        for times, data in [(self.t[::-1], self.data), (self.t[:, None], self.data),
                            ([1, 2, np.nan, 4], self.data), (self.t, self.data[:, :-1]),
                            (self.t, self.data[:-1])]:
            with self.assertRaises(ValueError):
                w.set_data(times, data)
        for mirror, axis in [(7, 0), (-2, 0), (0, -1), (0, 6)]:
            with self.assertRaises(ValueError):
                w.set_data(self.t, self.data, mirror, axis)
        np.testing.assert_array_equal(w._current, [2, 8, 14, 20, 26])


if __name__ == '__main__':
    unittest.main()
