"""Offscreen regression checks. Run python -m tests.ui.test_viewer_speed --bench for 4096² timings."""
import gc
import weakref
import os
import sys
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore as C, QtWidgets as W
from PySide6.QtTest import QSignalSpy

from litho.ui.viewer import Panel, Viewer, _half, _content_key


def dense(n):
    x = np.arange(n)
    return ((x[:, None]//5 + x//7) % 2).astype(float)


class ViewerSpeed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def widget(self, w):
        self.addCleanup(w.deleteLater)
        self.addCleanup(w.close)
        w.resize(1020, 650)
        w.show()
        self.app.processEvents()
        return w

    def test_dense_paint_and_zoom(self):
        v = self.widget(Viewer())
        goal = dense(1024)
        a = np.zeros_like(goal)
        a[512, 512] = .987654321
        with patch.object(pg.IsocurveItem, 'generatePath', side_effect=AssertionError):
            v.update_data({'size': 1024}, goal, goal, a, {'resist': a}, {})
            self.app.processEvents()
            p = v.views[2]
            p.view.grab()
            self.assertIs(p.data, a)
            self.assertIs(p.ref, goal)
            self.assertGreater(max(p.im.levels_cache), 1)
            self.assertGreater(max(p.contour.levels_cache), 1)
            self.assertEqual(p.im._level(1).data[512, 512], int(255*a[512, 512]))
            p.view.setRange(C.QRectF(-5, -5, 10, 10), padding=0)
            self.app.processEvents()
            shot = p.view.grab().toImage()
            def color(x, y):
                pos = p.view.getViewBox().mapViewToScene(C.QPointF(x, y))
                return shot.pixelColor(p.view.mapFromScene(pos)*shot.devicePixelRatio())
            self.assertGreater(color(.5, .5).red(), 230)
            self.assertLess(color(-.5, .5).red(), 30)
            # Column 511 starts a new stripe. The outline must be thin.
            self.assertTrue(any(color(-1+k/100, .5).getRgb()[:3] == (255, 183, 86)
                                for k in range(-15, 16)))
            p.mark(.5, .5)
            self.assertIn('0.98765', p.readout.text())

    def test_dose_and_mutable_views(self):
        v = self.widget(Viewer())
        mask = dense(256)
        goal = mask.copy()
        stack = np.stack([mask*.75, mask*.25])
        dev = mask.copy()
        def update(i=0):
            v.set_stack([0, 1], stack, i)
            v.update_data({'size': 256}, mask, goal, stack[i], {'resist': dev}, {})
        update()
        items = [p.im for p in v.views] + [v.views[2].contour]
        changes = [QSignalSpy(item.sigImageChanged) for item in items]
        curves = v.trace.listDataItems()
        signals = [QSignalSpy(item.sigPlotChanged) for item in curves]
        dev[128, 2] = .123
        update()
        self.assertEqual([s.count() for s in changes], [0, 0, 1, 0])
        self.assertEqual([s.count() for s in signals], [0, 0, 1])
        mask[9, 16] = .123
        goal[128, 2] = 1-goal[128, 2]
        stack[0, 128, 17] = 2
        update()
        self.assertEqual([s.count() for s in changes], [1, 1, 1, 1])
        self.assertEqual(curves[1].getData()[1][17], 2)
        self.assertEqual(v.views[1].im.getLevels()[1], 2)
        update(1)
        self.assertEqual([s.count() for s in changes], [1, 2, 1, 1])

    def test_preview_restores_full_image_and_transform(self):
        p = self.widget(Panel('preview'))
        a = dense(1024)
        p.set_data(a, 80, a, fixed=1.)
        self.app.processEvents()
        p.view.grab()
        self.assertIsInstance(p.im, pg.ImageItem)
        full = p.im._level(1)
        ref = p.contour.image
        p.view.setRange(C.QRectF(-10, -10, 20, 20), padding=0)
        before = p.view.viewRange()
        for direct in (False, True):
            thumb = a[::2, ::2]*.5
            if direct:
                p.im.setImage(thumb, levels=(0, .5))
                p.im.setRect(C.QRectF(-40, -40, 80, 80))
            else:
                p.preview(thumb, 80)
            self.assertEqual(p.im.image.shape, (512, 512))
            self.assertIs(p.data, a)
            self.assertIs(p.ref, a)
            self.assertIs(p.contour.image, ref)
            self.assertEqual(p.im.getLevels()[1], .5)
            p.set_data(a, 80, a, fixed=1.)
            self.assertIs(p.im._level(1), full)
            self.assertEqual(p.im.image.shape, a.shape)
            self.assertEqual(p.im.getLevels()[1], 1)
            self.assertEqual(p.im.transform(), p.contour.transform())
            np.testing.assert_allclose(p.view.viewRange(), before)
        p.preview(thumb, 80, fixed=1.)
        a[20, 20] = .4
        p.set_data(a, 160, a, fixed=1.)
        self.assertEqual(p.im._level(1).data[20, 20], 102)
        self.assertEqual(p.contour.mapToParent(C.QPointF(1024, 1024)), C.QPointF(80, 80))

    def test_section_updates_only_for_changed_samples(self):
        v = self.widget(Viewer())
        a = dense(64)
        stack = np.stack([a, a*.5])
        v.update_data({'size': 64}, a, a, a, {'resist': a}, {})
        v.direction.setCurrentIndex(2)
        v.set_stack([0, 2], stack, 0)
        v.locate(0, 0)
        spy = QSignalSpy(v.section.image.sigImageChanged)
        v.set_stack([0, 2], stack, 2)
        v.locate(5, 0)
        self.assertEqual(spy.count(), 0)
        self.assertEqual(v.section.cursor_line.value(), 5)
        self.assertEqual(v.section.focus_line.value(), 2)
        stack[0, 32, 3] = .625
        v.locate(5, 0)
        self.assertEqual(spy.count(), 1)
        self.assertEqual(v.section.image.image[0, 3], .625)

    def test_readonly_owner_and_views(self):
        stack = np.stack([dense(128), dense(128)*.5])
        stack.flags.writeable = False
        p = self.widget(Panel('immutable'))
        with patch('litho.ui.viewer.zlib.crc32', side_effect=AssertionError):
            p.set_data(stack[0], 80, stack[1])
            spy = QSignalSpy(p.im.sigImageChanged)
            p.set_data(stack[0], 80, stack[1])
            self.assertEqual(spy.count(), 0)
            p.set_data(stack[1], 80, stack[0])
            self.assertEqual(spy.count(), 1)
            self.assertNotEqual(_content_key(stack[0]), _content_key(stack[0].T))
            self.assertNotEqual(_content_key(stack[0]), _content_key(stack[0].view(np.uint64)))
            p.preview(np.zeros((32, 32)), 80)
            key = _content_key(stack[0])
            owner = weakref.ref(stack)
            del stack
        p.set_data(np.zeros((32, 32)), 80)
        gc.collect()
        self.assertIsNotNone(owner())
        del key
        gc.collect()
        self.assertIsNone(owner())

    def test_readonly_view_with_mutable_storage(self):
        for a in (dense(32), np.frombuffer(bytearray(32*32), np.uint8).reshape(32, 32)):
            alias = a.view()
            alias.flags.writeable = False
            before = _content_key(alias)
            a[1, 2] = 1-a[1, 2]
            self.assertNotEqual(_content_key(alias), before)
        raw = bytearray(16)
        view = np.frombuffer(memoryview(raw).toreadonly(), np.uint8)
        before = _content_key(view)
        raw[3] = 1
        self.assertNotEqual(_content_key(view), before)

    def test_transposed_goal_and_replacement_before_paint(self):
        p = self.widget(Panel('strides'))
        goal = dense(1024).T
        a = goal.copy()
        b = a.copy()
        p.set_data(a, 80, goal)
        p.set_data(b, 80, goal)
        a.fill(0)
        np.testing.assert_array_equal(p.im._level(1).data, b*255)
        edge = p.contour._level(1)
        self.assertTrue(edge.data.flags.c_contiguous)
        self.assertEqual(edge.pixelColor(5, 2).alpha(), 255)
        self.assertEqual(edge.pixelColor(6, 2).alpha(), 0)

    def test_partial_blocks(self):
        a = np.array([[0, 255, 255], [255, 0, 255], [0, 0, 0]], np.uint8)
        np.testing.assert_array_equal(_half(a), [[128, 255], [0, 0]])


def benchmark():
    app = W.QApplication.instance() or W.QApplication([])
    v = Viewer()
    v.resize(1350, 810)
    v.show()
    app.processEvents()
    n = 4096
    goal = dense(n)
    mask = goal.copy()
    stack = np.stack([mask*.8, mask*.6])
    dev = mask*.9
    thumb = dev[::8, ::8].copy()
    def refresh():
        v.set_stack([0, 1], stack, 0)
        v.update_data({'size': n}, mask, goal, stack[0], {'resist': dev}, {})
    def preview():
        v.views[1].preview(thumb, n)
        v.views[2].preview(thumb, n, fixed=1.)
    def measure(name, fn, count=5, prepare=None):
        times = []
        for i in range(count):
            if prepare is not None:
                prepare()
            start = time.perf_counter()
            fn()
            updated = time.perf_counter()
            app.processEvents()
            v.grab()
            times.append([(updated-start)*1000, (time.perf_counter()-start)*1000])
        print(name, 'median ms (update, through grab)', np.median(times, axis=0).round(2))
    for a in (goal, mask, stack, dev):
        a.flags.writeable = False
    measure('first', refresh, 1)
    measure('unchanged', refresh)
    def next_dose():
        nonlocal dev
        dev = dev * .98
        dev.flags.writeable = False
    measure('dose', refresh, prepare=next_dose)
    measure('preview', preview)
    measure('restore', refresh, 1)
    for p in v.views:
        p.view.setRange(C.QRectF(-40, -40, 80, 80), padding=0)
    measure('zoom', lambda: v.locate(1, 1))
    for a in (goal, mask, stack, dev):
        a.flags.writeable = True
    refresh()
    measure('writable unchanged', refresh, 3)
    v.close()


if __name__ == '__main__':
    if '--bench' in sys.argv:
        benchmark()
    else:
        unittest.main()
