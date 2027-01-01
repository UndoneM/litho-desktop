"""Offscreen rendering, readout and edit transactions for the XY slit map."""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from PySide6.QtCore import Qt
from PySide6.QtTest import QSignalSpy, QTest

from litho.ui.imaging.slit_map_ui import SlitMapPanel, _Editor, _percent
from litho.imaging.slit_profile import preset_weights


def shared(values):
    return [[v]*13 for v in values]


class SlitMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.panel = SlitMapPanel()
        self.addCleanup(self.panel.deleteLater)
        self.addCleanup(self.panel.close)
        self.panel.show()
        self.app.processEvents()
        self.changed = QSignalSpy(self.panel.changed)

    def editor(self):
        dialog = _Editor(self.panel)
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        dialog.show()
        self.app.processEvents()
        return dialog

    def run_modal(self, edit):
        # A failed interaction must close the nested event loop before raising.
        errors = []
        def interact():
            dialog = self.app.activeModalWidget()
            try:
                self.assertIsInstance(dialog, _Editor)
                edit(dialog)
                self.assertFalse(dialog.isVisible())
            except Exception as exc:
                errors.append(exc)
                if dialog:
                    dialog.reject()
        C.QTimer.singleShot(0, interact)
        self.panel.edit_button.click()
        if errors:
            raise errors[0]

    def test_refresh_is_silent_and_copies_input(self):
        p = self.panel
        self.assertEqual(len(p.rows), 5)
        self.assertFalse(p.map_on)
        rows = shared([1, 2, 3, 2, 1])
        p.set_data(rows, 2.5, None, False, column=None)
        rows[0][0] = 99
        self.assertEqual(p.rows[0][0], 1)
        self.assertEqual(p.info.text(), '归一化光强 · 同分布 13×5')
        self.assertIn('X 列 × Y 行', p.info.toolTip())
        self.assertIn('5 行、13 列', p.info.toolTip())
        self.assertIsNone(p.plot.column)
        self.assertIsNotNone(p.plot.values)
        p.set_data(rows, 2.5, 0., True)
        self.assertIs(p.map_on, True)
        self.assertEqual(p.plot.column, 6)
        self.assertEqual(self.changed.count(), 0)

    def test_invalid_and_recovery(self):
        p = self.panel
        for rows in ([], [[1]*12], shared([1]*258), shared([0]), shared([-1]),
                     shared([float('nan')]), shared([float('inf')]), [[1]*12+[0]]):
            p.set_data(rows, 2.5, None, False)
            self.assertEqual(p.rows, [])
            self.assertFalse(p.edit_button.isEnabled())
            self.assertIsNone(p.plot._cell(C.QPointF(100, 50)))
            self.assertFalse(p.grab().isNull())
        p.set_data(shared([1]), 2.5, 0, False)
        self.assertTrue(p.edit_button.isEnabled())
        self.assertEqual(self.changed.count(), 0)

    def test_curves_bin_centres_and_hits(self):
        for sag in (None, 0., 1.7):
            for n in (1, 5, 257):
                self.panel.set_data(shared(range(1, n+1)), 2.5, sag, True)
                plot = self.panel.plot
                tr = plot._transform()
                for j, x in enumerate(range(-12, 13, 2)):
                    mid = 32-(32**2-x*x)**.5 if sag is None else sag*(x/13)**2
                    for i in (0, n//2, n-1):
                        dy = (i+.5)*2.5/n-1.25
                        self.assertAlmostEqual(plot.offsets[i], dy)
                        self.assertEqual(plot._cell(tr.map(C.QPointF(x, mid+dy))), (i, j))
                    for outside in (-1.26, 1.26):
                        self.assertIsNone(plot._cell(tr.map(C.QPointF(x, mid+outside))))
                self.assertIsNone(plot._cell(tr.map(C.QPointF(-14, 0))))
                self.assertFalse(plot.grab().isNull())

    def test_single_row_has_full_weight_in_every_column(self):
        p = self.panel
        p.set_data([[1]+[4]*12], 2.5, 0, True, None)
        self.assertEqual(p.plot.scale_max, 1.)
        np.testing.assert_array_equal(p.plot.weights, np.ones((1, 13)))
        for width in (275, 400):
            p.resize(width, p.sizeHint().height())
            self.app.processEvents()
            self.assertEqual(p.width(), width)
            self.assertLessEqual(p.plot.height(), 110)
            self.assertGreaterEqual(p.info.width(), p.info.fontMetrics().horizontalAdvance(p.info.text()))
            image = p.plot.grab().toImage()
            def color(x):
                pt = p.plot._transform().map(C.QPointF(x, 0))*image.devicePixelRatio()
                return image.pixelColor(pt.toPoint())
            self.assertEqual(color(0), color(12))
            self.assertEqual(color(0), color(-12))
            before = image
            p.set_data(p.rows, 2.5, 0, True, 1)
            self.assertNotEqual(p.plot.grab().toImage(), before)
            p.set_data(p.rows, 2.5, 0, True, None)
        p.set_data(shared([1e308, 1e308]), 2.5, 0, False)
        np.testing.assert_allclose(p.plot.weights, .5)

    def test_default_gaussian_legend_and_shared_scale(self):
        p = self.panel
        p.set_data(shared(preset_weights('gauss', 5)), 2.5, None, False, None)
        for plot in (p.plot, self.editor().plot):
            np.testing.assert_allclose(plot.weights[2], .3324056252379458)
            np.testing.assert_allclose(plot.weights.sum(axis=0), 1.)
            self.assertAlmostEqual(plot.scale_max, .3324056252379458)
            self.assertEqual(_percent(plot.scale_max), '33.24%')
            self.assertEqual(_percent(0), '0%')
        # The same share must have the same color even when it is the maximum
        # in one column but not in the other. Both first cells carry 1/3.
        rows = shared([1, 1, 1])
        rows[0][0], rows[1][0], rows[2][0] = 2, 4, 0
        p.set_data(rows, 3., 0., True, None)
        self.assertAlmostEqual(p.plot.scale_max, 2/3)
        image = p.plot.grab().toImage()
        def color(x, y):
            pos = p.plot._transform().map(C.QPointF(x, y))*image.devicePixelRatio()
            return image.pixelColor(pos.toPoint())
        self.assertEqual(color(-12, -1), color(0, -1))
        self.assertNotEqual(color(-12, 0), color(0, 0))
        self.assertNotEqual(color(-12, 1), color(0, 1))

    def test_independent_scaling_leaves_pixels_and_weights_unchanged(self):
        # Different shapes, zero bins and non-binary scale factors in the same 65 samples.
        rows = np.array(shared([0., 1., 2., 3., 1.]))
        rows[:, 1::2] = np.array([4., 1., 0., 3., 2.])[:, None]
        rows[:, 2] = [.1, .3, 1., .7, .9]
        factors = np.array([.1, 3., .2, 1e-160, 1e150, .007, 17.3, 1., 8., 1.9, .25, 5., 1e-8])
        for sag in (None, 1.):
            self.panel.set_data(rows.tolist(), 2.5, sag, True, 6)
            dialog = self.editor()
            self.assertEqual((dialog.table.rowCount(), dialog.table.columnCount()), (5, 13))
            for plot in (self.panel.plot, dialog.plot):
                before = plot.grab().toImage()
                scaled = rows * factors
                if plot is self.panel.plot:
                    self.panel.set_data(scaled.tolist(), 2.5, sag, True, 6)
                else:
                    self.app.clipboard().setText('\n'.join('\t'.join(map(str, r)) for r in scaled))
                    dialog.paste_button.click()
                    self.assertEqual(dialog.rows, scaled.tolist())
                self.assertAlmostEqual(plot.scale_max, (rows / rows.sum(axis=0)).max())
                np.testing.assert_allclose(plot.weights, rows / rows.sum(axis=0), rtol=1e-14)
                self.assertEqual(plot.grab().toImage(), before)
            dialog.close()

    def test_column_shape_change_only_affects_its_own_column(self):
        p = self.panel
        rows = shared([1, 2, 3, 2, 1])
        p.set_data(rows, 2.5, None, True, None)
        weights = p.plot.weights.copy()
        self.assertAlmostEqual(p.plot.scale_max, 3/9)
        rows[0][7] = 9000
        p.set_data(rows, 2.5, None, True, None)
        other = np.arange(13) != 7
        np.testing.assert_array_equal(p.plot.weights[:, other], weights[:, other])
        self.assertAlmostEqual(p.plot.scale_max, 9000/9008)
        self.assertAlmostEqual(p.plot.weights[0, 7], 9000/9008)
        d = self.editor()
        captions = ' '.join(label.text() for label in d.findChildren(W.QLabel))
        for text in (p.info.toolTip(), p.plot.accessibleDescription(), captions):
            self.assertIn('列内占比', text)
            self.assertIn('I / 本列总和', text)

    def test_hover_reports_actual_sample_and_column_fraction(self):
        self.panel.set_data([[1]+[4]*12, [3]+[4]*12], 2., None, True, 0)
        plot = self.panel.plot
        y = 32-(32**2-12**2)**.5-.5
        pt = plot._transform().map(C.QPointF(-12, y))
        with patch.object(W.QToolTip, 'showText'):
            for pos in (pt, C.QPointF(0, 0)):
                event = G.QMouseEvent(C.QEvent.MouseMove, pos, plot.mapToGlobal(pos), Qt.NoButton,
                                      Qt.NoButton, Qt.NoModifier)
                self.app.sendEvent(plot, event)
                if pos == pt:
                    for label in ('X = -12 mm', f'Y = {y:.6g} mm', 'I = 1', '列内占比 = 0.25', '25%'):
                        self.assertIn(label, plot.toolTip())
                else:
                    self.assertEqual(plot.toolTip(), '')

    def test_cancel_apply_reset_and_host_refresh(self):
        p = self.panel
        rows = shared([.1, .9])
        p.set_data(rows, 2.5, None, False)
        original = p.rows
        def cancel(d):
            d.table.item(0, 6).setText('9')
            d.cancel_button.click()
        self.run_modal(cancel)
        self.assertIs(p.rows, original)
        self.assertFalse(p.map_on)
        self.assertEqual(self.changed.count(), 0)
        def apply(d):
            d.table.item(0, 6).setText('2.1234567891234567')
            d.apply_button.click()
        self.run_modal(apply)
        self.assertEqual(self.changed.count(), 1)
        self.assertIs(p.map_on, True)
        self.assertEqual(p.rows[0][6], 2.1234567891234567)
        self.assertIsNot(p.rows[0], original[0])
        self.assertEqual(original, rows)
        def reset(d):
            d.reset_button.click()
            self.assertFalse(d.table.isEnabled())
            self.assertTrue(p.map_on)
            d.apply_button.click()
        p.changed.connect(lambda: p.set_data(rows, 2.5, None, False, None) if not p.map_on else None)
        self.run_modal(reset)
        self.assertIs(p.map_on, False)
        self.assertEqual(p.rows, rows)
        self.assertEqual(self.changed.count(), 2)

    def test_keyboard_edit_and_invalid_columns_block_apply(self):
        self.panel.set_data(shared([1]), 2., 1., True)
        d = self.editor()
        t = d.table
        t.setCurrentCell(0, 3)
        for value in ('', '-2', 'nan', 'inf', 'abc', '0'):
            t.item(0, 3).setText(value)
            self.assertFalse(d.apply_button.isEnabled())
            self.assertIn('第 4 列', d.note.text())
            d.accept()
            self.assertTrue(d.isVisible())
        d.reset_button.click()
        self.assertTrue(d.apply_button.isEnabled())
        d.reset_button.click()
        self.assertFalse(d.apply_button.isEnabled())
        QTest.keyClick(t, Qt.Key_F2)
        line = self.app.focusWidget()
        self.assertIsInstance(line, W.QLineEdit)
        line.selectAll()
        QTest.keyClicks(line, '1.27e-4')
        QTest.keyClick(line, Qt.Key_Return)
        self.app.processEvents()
        self.assertTrue(d.apply_button.isEnabled())
        self.assertEqual(d.rows[0][3], .000127)
        self.assertEqual(self.changed.count(), 0)

    def test_tsv_full_matrix_and_partial_paste(self):
        d = self.editor()
        t = d.table
        t.setCurrentCell(4, 12)
        matrix = np.arange(65).reshape(5, 13).tolist()
        text = '\r\n'.join('\t'.join(map(str, row)) for row in matrix)
        self.app.clipboard().setText(text+'\r\n')
        QTest.keyClick(t, Qt.Key_V, Qt.ControlModifier)
        self.assertEqual(d.rows, matrix)
        t.setCurrentCell(2, 4)
        self.app.clipboard().setText('0.001\t2.123456789\r\n3\t4')
        d.paste_button.click()
        self.assertEqual(d.rows[2][4:6], [.001, 2.123456789])
        self.assertEqual(d.rows[3][4:6], [3., 4.])
        self.assertEqual(d.rows[4], matrix[4])
        t.setRangeSelected(W.QTableWidgetSelectionRange(2, 4, 3, 5), True)
        QTest.keyClick(t, Qt.Key_C, Qt.ControlModifier)
        self.assertEqual(self.app.clipboard().text(), '0.001\t2.123456789\n3\t4')
        self.assertEqual(self.panel.rows, shared([1.]*5))

    def test_bad_paste_never_truncates_or_shifts_cells(self):
        d = self.editor()
        d.table.setCurrentCell(4, 12)
        for text in ('', '2\t3', '1\t\t2', '2\t3\n4', '1\n2', '1,', '-3', 'nan', '1e400'):
            self.app.clipboard().setText(text)
            d.paste_button.click()
            self.assertIn('未粘贴', d.note.text())
            self.assertEqual(d._read(), shared([1]*5))
        d.table.setCurrentCell(0, 0)
        self.app.clipboard().setText('0\n'*5)
        d.paste_button.click()
        self.assertFalse(d.apply_button.isEnabled())
        self.assertIn('第 1 列', d.note.text())

    def test_257_rows_and_small_screen_navigation(self):
        self.panel.set_data(shared([1]*257), 2.5, 1., True, 12)
        d = self.editor()
        self.assertLessEqual(d.width(), d.screen().availableGeometry().width())
        self.assertLessEqual(d.height(), d.screen().availableGeometry().height())
        d.resize(560, 410)
        self.app.processEvents()
        self.assertEqual(d.table.rowCount(), 257)
        self.assertEqual(d.table.columnCount(), 13)
        self.assertLess(float(d.table.verticalHeaderItem(0).text()), 0)
        self.assertGreater(float(d.table.verticalHeaderItem(256).text()), 0)
        for b in (d.apply_button, d.cancel_button, d.reset_button, d.paste_button):
            self.assertTrue(d.rect().contains(b.geometry()))
        self.assertGreater(d.table.verticalScrollBar().maximum(), 0)
        self.assertGreater(d.table.horizontalScrollBar().maximum(), 0)
        pt = d.plot._transform().map(C.QPointF(12, (12/13)**2))
        QTest.mouseClick(d.plot, Qt.LeftButton, pos=pt.toPoint())
        self.app.processEvents()
        self.assertEqual(d.table.currentColumn(), 12)
        self.assertLess(abs(d.table.currentRow()-128), 4)
        self.assertTrue(d.table.viewport().rect().intersects(d.table.visualItemRect(d.table.currentItem())))
        self.assertFalse(d.grab().isNull())


if __name__ == '__main__':
    unittest.main()
