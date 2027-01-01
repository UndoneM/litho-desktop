"""Windows x64 离屏回归。python test_optimization_large.py 4096 [--baseline | --verify | --worker]

基准输出每次操作的 [墙钟 ms, 进程 CPU ms] 和 [当前工作集, 峰值工作集] MiB。
--verify 另行比对基线全部源图、读数及联动视窗，避免抓图影响基准。
"""
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time
import types
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import QEventLoop, QThread, Signal, Slot
from PySide6.QtWidgets import QApplication, QStackedWidget, QTabWidget, QWidget
import optimization_ui as ui
import source


def baseline():
    module = types.ModuleType("original_ui")
    code = subprocess.check_output(["git", "show", "54fc04a:optimization_ui.py"])
    # 只同步旧版的区域名称和图像说明。保留独立的数值格式化、像素生成及完整摘要比较。
    source_text = code.decode("utf-8-sig")
    for old, new in (
        ("水平线区 H", "H 线条区"), ("竖线区 V", "V 线条区"),
        ("粉色辅助条单独计入面积。", "粉色为亚分辨率辅助图形（SRAF），面积单独统计。"),
        ("共用光强色标，峰值", "两幅空中像（Aerial Image）共用光强色标，峰值"),
    ):
        if source_text.count(old) != 1:
            raise AssertionError(f"Unexpected legacy display text: {old}")
        source_text = source_text.replace(old, new)
    exec(compile(source_text, "54fc04a/optimization_ui.py", "exec"), vars(module))
    return module


def memory():
    # PROCESS_MEMORY_COUNTERS 首两个 DWORD，随后八个 SIZE_T。
    counters = (ctypes.c_size_t * 9)()
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), counters, ctypes.sizeof(counters)):
        raise ctypes.WinError()
    return [round(counters[i] / 2**20, 1) for i in (2, 1)]


def fixture(n):
    x = np.arange(n, dtype=np.int32)
    goal = ((x // 3 + x[:, None] // 4) % 2).astype(bool)
    mask = np.roll(goal, 1, axis=1)
    bars = mask & (x % 23 == 0)
    rng = np.random.default_rng(187)
    a, b = rng.random(goal.shape), rng.random(goal.shape)
    c = dict(pattern="HV", target="V", size=513, source="ring", source_count=65536)
    points = source.samples(c)
    points[:, 2] *= 1 + .6 * points[:, 0]
    result = dict(mask=mask, sraf=bars, source_points=points)
    return c, goal, result, a, b, dict(binary=a > .47, resist=a), dict(binary=b > .53, resist=b)


def digest(panel):
    h = hashlib.sha256()
    for title, images, legend, detail in panel.pairs.values():
        h.update(repr((title, legend, detail)).encode())
        for image in images:
            h.update(repr((image.width(), image.height(), image.colorTable())).encode())
            row = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), -1)
            h.update(row[:, :image.width() * (image.depth() // 8)].tobytes())
    for cells in panel.cells.values():
        h.update(repr([(cell.text(), cell.toolTip()) for cell in cells]).encode())
    return h.hexdigest()


def bench(module, n):
    app = QApplication.instance() or QApplication([])
    p = module.Comparison()
    p.resize(1200, 800)
    p.show()
    app.processEvents()
    args = fixture(n)
    data = dict(n=n, points=len(args[2]["source_points"]), start_MiB=memory())
    def measure(name, action, count=1):
        cpu, start = time.process_time(), time.perf_counter()
        for i in range(count):
            action(i)
            app.processEvents()
            app.processEvents()
        data[name] = [round((end-begin)*1000/count, 2) for end, begin in
                      ((time.perf_counter(), start), (time.process_time(), cpu))]
    measure("enter", lambda i: p.set_result(*args))
    data["entered_MiB"] = memory()
    measure("switch", lambda i: p.mode.setCurrentIndex(1-i%2), 120)
    measure("open", lambda i: p._enlarge(1))
    view = p.dialog.findChild(module._Zoom)
    measure("zoom", lambda i: view.zoom((2, 4, 8, 16, 32, 1)[i%6]), 120)
    measure("pan", lambda i: (view.zoom(4), view._move(ui.QPointF(.35+.015*(i%12), .46))), 120)
    data["end_MiB"] = memory()
    data["digest"] = digest(p)
    print(json.dumps(data), flush=True)
    p.close()


class PrepareThread(QThread):
    ready = Signal(object)

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.error = None

    def run(self):
        try:
            start = time.perf_counter()
            prepared = ui.prepare_result(*self.args)
            self.elapsed = (time.perf_counter() - start) * 1000
            self.ready.emit(prepared)
        except Exception as exc:
            self.error = exc


class TimedComparison(ui.Comparison):
    @Slot(object)
    def set_prepared(self, prepared):
        self.gui_thread = QThread.currentThread() == self.thread()
        start = time.perf_counter()
        super().set_prepared(prepared)
        self.elapsed = (time.perf_counter() - start) * 1000
        self.start = start


def deliver(panel, args):
    worker = PrepareThread(args)
    loop = QEventLoop()
    worker.ready.connect(panel.set_prepared)
    worker.finished.connect(loop.quit)
    worker.start()
    loop.exec()
    worker.wait()
    if worker.error is not None:
        raise worker.error
    QApplication.processEvents()
    QApplication.processEvents()
    if not panel.gui_thread:
        raise AssertionError("显示未在 GUI 线程执行")
    return worker.elapsed, panel.elapsed, (time.perf_counter() - panel.start) * 1000


def bench_worker(n):
    app = QApplication.instance() or QApplication([])
    panel = TimedComparison()
    panel.resize(1200, 800)
    panel.show()
    app.processEvents()
    args = fixture(n)
    data = dict(n=n, start_MiB=memory())
    for name in ("first", "replace"):
        wall, cpu = time.perf_counter(), time.process_time()
        prepare, install, display = deliver(panel, args)
        data[name] = dict(prepare_ms=round(prepare, 2), install_ms=round(install, 2),
                          display_ms=round(display, 2), total_ms=round((time.perf_counter()-wall)*1000, 2),
                          cpu_ms=round((time.process_time()-cpu)*1000, 2), memory_MiB=memory())
    data["digest"] = digest(panel)
    print(json.dumps(data))
    panel.close()


def verify(n):
    app = QApplication.instance() or QApplication([])
    args = fixture(n)
    original = baseline()
    panels = [original.Comparison(), ui.Comparison()]
    for panel in panels:
        panel.resize(1200, 800)
        panel.show()
        panel.set_result(*args)
        app.processEvents()
    if digest(panels[0]) != digest(panels[1]):
        raise AssertionError("图像或读数不同")
    frames = 0
    for column, mode in ((0, 0), (1, 0), (2, 0), (2, 1), (3, 1)):
        views = []
        for panel, module in zip(panels, (original, ui)):
            panel.mode.setCurrentIndex(mode)
            panel._enlarge(column)
            app.processEvents()
            views.append(panel.dialog.findChild(module._Zoom))
        for factor in (1, 2**.5, 2, 4, 8, 16, 32):
            for x in (.5, .35, .65):
                for view in views:
                    view.zoom(factor)
                    view._move(ui.QPointF(x, 1-x))
                if views[0].grab().toImage() != views[1].grab().toImage():
                    raise AssertionError((column, mode, factor, x))
                frames += 1
        for panel in panels:
            panel.dialog.close()
    for panel in panels:
        panel.close()
    print(f"{n}² 图像和读数一致，联动视窗 {frames} 帧一致")


class ComparisonDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.pages = QStackedWidget()
        self.addCleanup(self.pages.deleteLater)
        self.addCleanup(self.pages.close)
        self.tabs = QTabWidget()
        self.pages.addWidget(self.tabs)
        self.pages.addWidget(QWidget())
        self.panel = ui.Comparison()
        self.tabs.addTab(self.panel, "优化前后对照")
        self.tabs.addTab(QWidget(), "成像")
        a = np.eye(32)
        self.panel.set_result(dict(source="point"), a, {}, a, a, a*.8, a*.9)
        self.pages.show()
        self.app.processEvents()

    def test_switch_development_both_ways(self):
        panel = self.panel
        panel.mode.setCurrentIndex(1)
        for mode in (0, 1):
            panel.tiles[2][0].click()
            old = panel.dialog
            self.assertTrue(old.isVisible())
            panel.mode.setCurrentIndex(mode)
            self.assertFalse(old.isVisible())
            self.assertIsNone(panel.dialog)
            panel.tiles[2][1].click()
            self.app.processEvents()
            title, images, _, _ = panel.pairs["response" if mode else "error"]
            self.assertIn(title, panel.dialog.windowTitle())
            self.assertIs(panel.dialog.findChild(ui._Zoom).images, images)
            panel.dialog.close()

    def test_leave_tab_and_function_page(self):
        for container, button in ((self.tabs, self.panel.tiles[2][0]),
                                  (self.pages, self.panel.tiles[1][0]),
                                  (self.pages, self.panel.details)):
            button.click()
            old = self.panel.dialog
            self.assertTrue(old.isVisible())
            container.setCurrentIndex(1)
            self.assertFalse(old.isVisible())
            self.assertIsNone(self.panel.dialog)
            container.setCurrentIndex(0)
            self.app.processEvents()
            self.assertIsNone(self.panel.dialog)

    def test_unrelated_dialog_stays_on_mode_change(self):
        for button in (self.panel.tiles[0][0], self.panel.details):
            button.click()
            old = self.panel.dialog
            self.panel.mode.setCurrentIndex(1 - self.panel.mode.currentIndex())
            self.assertIs(self.panel.dialog, old)
            self.assertTrue(old.isVisible())
            old.close()


class LargeComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.ref = baseline()

    def test_worker_delivery_and_reuse(self):
        args = fixture(129)
        args[0].update(opc_on=False)
        args[2].update(history=[dict(loss=.7), dict(loss=.3)])
        panel = TimedComparison()
        reference = self.ref.Comparison()
        reference.set_result(*args)
        panel.mode.setCurrentIndex(1)
        deliver(panel, args)
        self.assertEqual(digest(panel), digest(reference))
        self.assertEqual(panel.curve.key, "loss")
        self.assertEqual(panel.stage_note, reference.stage_note)
        self.assertEqual(panel.keys[2], "response")
        panel._enlarge(1)
        prepared = ui.prepare_result(*args)
        args[2]["history"][0]["loss"] = 99
        args[3].fill(0)
        panel.set_prepared(prepared)
        self.assertIsNone(panel.dialog)
        self.assertEqual(panel.curve.history, reference.curve.history)
        self.assertEqual(digest(panel), digest(reference))
        with self.assertRaises(ValueError):
            deliver(panel, (args[0], args[1][:-1], *args[2:]))
        self.assertEqual(digest(panel), digest(reference))
        panel.close()
        reference.close()

    def test_full_pixels_and_snapshot(self):
        # 非对齐行、跨分块尾行、只读反向视图、量化半刻度、显影与二值不一致。
        rng = np.random.default_rng(187)
        for n in (1, 2, 3, 513):
            goal = rng.random((n, n)) > .4
            mask = np.ones_like(goal)
            bars = rng.random(goal.shape) < .1
            a = (rng.integers(-10, 270, goal.shape) + .5) / 255
            a.setflags(write=False)
            b = a[::-1, ::-1]
            dev = dict(binary=~goal, resist=b)
            result = dict(mask=mask, sraf=bars)
            args = (dict(source="point", pattern="HV", target="H"), goal,
                    result, a, b, dev, a)
            old, new = self.ref.Comparison(), ui.Comparison()
            old.set_result(*args)
            new.set_result(*args)
            expected = digest(old)
            goal.fill(False)
            mask.fill(False)
            bars.fill(False)
            dev["binary"].fill(False)
            self.assertEqual(digest(new), expected)
            self.assertEqual(new.pairs["source"][1][0], new.pairs["source"][1][1])
            old.close()
            new.close()

    def test_source_rounding_and_ties(self):
        points = np.array([[.1, .3, .1], [.1+1e-14, .3, .3], [.4, .2, .6]])
        for after in (points[::-1], np.array([[.1, .3, .6], [.4, .2, .4]]),
                      np.array([[.2, .3, .5], [.4, .2, .5]])):
            self.assertEqual(ui._source_change(points, after),
                             self.ref._source_change(points, after))

    def test_switch_and_linked_zoom(self):
        args = fixture(257)
        panels = [self.ref.Comparison(), ui.Comparison()]
        for panel in panels:
            panel.resize(1200, 800)
            panel.show()
            panel.set_result(*args)
            self.app.processEvents()
        for mode in (1, 0):
            for panel in panels:
                panel.mode.setCurrentIndex(mode)
                self.app.processEvents()
            for first, second in zip(panels[0].tiles[2], panels[1].tiles[2]):
                self.assertEqual(first.image, second.image)
        views = []
        for panel, module in zip(panels, (self.ref, ui)):
            panel._enlarge(0)
            views.append(panel.dialog.findChild(module._Zoom))
        for factor in (1, 2**.5, 4, 32):
            for view in views:
                view.zoom(factor)
                view._move(ui.QPointF(.35, .61))
            self.assertEqual(views[0].grab().toImage(), views[1].grab().toImage())
        for panel in panels:
            panel.dialog.close()
            panel.close()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        if "--worker" in sys.argv:
            bench_worker(int(sys.argv[1]))
        elif "--verify" in sys.argv:
            verify(int(sys.argv[1]))
        else:
            bench(baseline() if "--baseline" in sys.argv else ui, int(sys.argv[1]))
    else:
        unittest.main()
