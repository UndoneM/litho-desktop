"""96 场扫描交互回归。Windows 离屏对比用 --bench baseline 或 --bench current。"""
import os
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from matplotlib.backend_bases import MouseEvent
from PySide6.QtWidgets import QApplication

CONFIG = {"scan12c": {"extent": "96", "surface": "poly"}}


class DenseScan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import litho.ui.scanning.scan_ui as scan_ui
        cls.app = QApplication.instance() or QApplication([])
        cls.d = scan_ui.Editor(None, CONFIG)
        cls.d.calculate()
        cls.d.show()
        cls.app.processEvents()

    @classmethod
    def tearDownClass(cls):
        cls.d.close()
        cls.d.deleteLater()

    def draw(self):
        self.d.draw()
        self.app.processEvents()
        self.app.processEvents()
        return self.d.canvas.figure.axes[0]

    def test_scan_params_independent(self):
        import litho.ui.scanning.scan_ui as scan_ui

        class Unrelated:
            def __deepcopy__(self, memo):
                raise AssertionError("不应访问非扫描参数")

        d = scan_ui.Editor(None, {"other": [[1]], "scan12c": {"grid": [[1, 2, 3, 4]]}})
        self.addCleanup(d.deleteLater)
        self.addCleanup(d.close)
        d.inputs["speed"].setValue(420)
        config = d.config()
        d.base["unrelated"] = Unrelated()
        params = d.scan_params()
        self.assertEqual(params, config["scan12c"])
        self.assertEqual(params["speed"], 420)
        params["grid"][0][0] = 99
        config["other"][0][0] = 23
        self.assertEqual(d.scan_params()["grid"][0][0], 1)
        self.assertEqual(d.base["other"], [[1]])

    def test_2d_updates_match_rebuild(self):
        d = self.d
        d.tabs.setCurrentIndex(0)
        d.nce_view.setCurrentIndex(0)
        d.field.setValue(46)
        ax = self.draw()
        d.field.setValue(1)
        self.assertIs(self.draw(), ax)
        d.point = np.unravel_index(d.result["valid"][0].argmax(), (65, 17))
        self.assertIs(self.draw(), ax)
        fast = np.asarray(d.canvas.buffer_rgba()).copy()
        text = d.detail.text()
        d._point_artists = None
        self.draw()
        self.assertEqual(d.detail.text(), text)
        np.testing.assert_array_equal(fast, np.asarray(d.canvas.buffer_rgba()))

    def test_reset_during_field_switch(self):
        d = self.d
        c = d.canvas
        for tab, selector, box in ((0, d.nce_view, d.nce_box), (2, d.track_view, d.track_box)):
            with self.subTest(tab=tab):
                d.tabs.setCurrentIndex(tab)
                selector.setCurrentIndex(1)
                box.setCurrentIndex(0)
                d.field.setValue(46)
                ax = self.draw()
                home = ax.get_proj().copy()
                x, y = ax.transAxes.transform((.5, .5))
                MouseEvent("scroll_event", c, x, y, step=2)._process()
                self.app.processEvents()
                self.assertFalse(np.allclose(home, ax.get_proj()))
                d.field.setValue(47)
                self.assertTrue(d.redraw.isActive())
                d.reset_view.click()
                self.app.processEvents()
                self.assertFalse(d.redraw.isActive())
                self.assertEqual(d.field.value(), 47)
                np.testing.assert_array_equal(c.figure.axes[0].get_proj(), home)

    def test_rapid_picks_and_coordinate_changes(self):
        d = self.d
        c = d.canvas
        d.nce_view.setCurrentIndex(0)
        d.tabs.setCurrentIndex(0)
        d.field.setValue(46)
        self.draw()

        def press(j, k):
            idx = d.field.value()-1, j, k
            ax = c.figure.axes[1-d.tabs.currentIndex()]
            xy = ax.transData.transform((d.result["x"][idx], d.result["y"][idx]))
            return MouseEvent("button_press_event", c, *xy, button=1)

        for change in (lambda: d.field.setValue(47),
                       lambda: d.metric_box.setCurrentIndex(1),
                       lambda: d.tabs.setCurrentIndex(1),
                       lambda: d.section_box.setCurrentIndex(1),
                       lambda: d.tabs.setCurrentIndex(0)):
            press(10, 3)._process()
            self.assertEqual(d.point, (10, 3))
            self.assertTrue(d.redraw.isActive())
            press(37, 12)._process()
            self.assertEqual(d.point, (37, 12))
            old = press(8, 4)
            change()
            expected = d.point
            old._process()
            self.assertEqual(d.point, expected)
            d.draw()
            # draw_idle 尚未完成时，屏幕位置仍属于上一张图。
            press(11, 6)._process()
            self.assertEqual(d.point, expected)
            self.app.processEvents()
            self.app.processEvents()
            # 即使新画面已完成，也不能重放上一个场或旧坐标轴的点击。
            old._process()
            self.assertEqual(d.point, expected)
            press(21, 9)._process()
            self.assertEqual(d.point, (21, 9))
            self.draw()
        d.metric_box.setCurrentIndex(0)
        d.section_box.setCurrentIndex(0)
        self.draw()

    def test_full_rotation_and_blit(self):
        d = self.d
        c = d.canvas
        r = d.result
        self.assertEqual(r["valid"].shape, (96, 65, 17))
        d.tabs.setCurrentIndex(0)
        d.nce_view.setCurrentIndex(1)
        d.all_nce.setChecked(True)
        for index, key in enumerate(("ma", "msd")):
            d.nce_box.setCurrentIndex(index)
            d.field.setValue(46)
            original = r[key].copy()
            ax = self.draw()
            full, preview = ax._nce_layers
            x, y = ax.transAxes.transform((.5, .5))
            MouseEvent("button_press_event", c, x, y, button=1)._process()
            MouseEvent("motion_notify_event", c, x+24, y, button=1)._process()
            self.app.processEvents()
            self.assertTrue(preview.get_visible())
            self.assertFalse(full.get_visible())
            self.assertLess(len(preview.get_array()), 3000)
            self.assertEqual(preview.get_clim(), full.get_clim())
            for z, mask in zip(original, r["valid"]):
                if mask.any():
                    self.assertIn(z[mask].max(), preview.get_array())
                    self.assertIn(z[mask].min(), preview.get_array())
            MouseEvent("button_release_event", c, -10, -10, button=1)._process()
            self.app.processEvents()
            self.assertTrue(full.get_visible())
            self.assertFalse(preview.get_visible())
            for values, name in zip(full._offsets3d, ("x", "y", key)):
                np.testing.assert_array_equal(values, r[name][r["valid"]])
            projection = ax.get_proj()
            d.field.setValue(1)
            self.assertIs(self.draw(), ax)
            np.testing.assert_array_equal(ax.get_proj(), projection)
            fast = np.asarray(c.buffer_rgba()).copy()
            c.draw()
            np.testing.assert_array_equal(fast, np.asarray(c.buffer_rgba()))
            np.testing.assert_array_equal(original, r[key])
        d.all_nce.setChecked(False)
        d.field.setValue(3)
        self.assertIsNot(self.draw(), ax)

    def test_stage_field_and_plan_change(self):
        d = self.d
        d.tabs.setCurrentIndex(2)
        d.track_view.setCurrentIndex(0)
        ax = self.draw()
        for stage in (1, 2):
            d.stage_box.setCurrentIndex(stage)
            d.field.setValue(stage+5)
            self.assertIs(self.draw(), ax)
            expected = d.result["stage_commands"][stage+4][:, 3*(stage-1):3*stage]
            for plot, values in zip(d.canvas.figure.axes[1:], (expected * (-1, 1, 1)).T):
                lines = {line.get_label(): line for line in plot.lines}
                self.assertEqual(set(lines), {"转场", "稳定", "扫描"})
                np.testing.assert_array_equal(lines["扫描"].get_ydata(), values)
                for left, right in (("转场", "稳定"), ("稳定", "扫描")):
                    self.assertAlmostEqual(lines[left].get_ydata()[-1], lines[right].get_ydata()[0])
                    self.assertAlmostEqual(lines[left].get_xdata()[-1], lines[right].get_xdata()[0])
        d.track_view.setCurrentIndex(1)
        for mode in (0, 1):
            d.track_box.setCurrentIndex(mode)
            ax = self.draw()
            for i in (45, 0, 95):
                d.field.setValue(i+1)
                self.assertIs(self.draw(), ax)
                path = ax.lines[0].get_data_3d()
                np.testing.assert_array_equal(path[2], -d.result["stage_commands"][i][:, 3*mode])
                self.assertEqual(len(ax.collections[0]._segments3d), 95)
                self.assertEqual(d.canvas.figure.legends[0].get_texts()[-3].get_text(), f"第 {i+1} 场")
        d.inputs["speed"].setValue(400)
        self.assertTrue(d.calculate())
        self.assertIsNot(d.canvas.figure.axes[0], ax)


def benchmark(version):
    """两版界面都使用同一份历史规划和输入模块。"""
    from tests._legacy import legacy_modules

    files = ["scan", "wafer_inputs"]
    if version == "baseline":
        files.extend(("scan_track3d", "scan_nce3d", "scan_ui"))
    elif version != "current":
        raise ValueError(version)
    with legacy_modules("54fc04a", *files):
        _benchmark(version)


def _benchmark(version):
    import ctypes
    import gc
    import hashlib
    import statistics
    import time

    import litho.ui.scanning.scan_ui as scan_ui
    import litho.ui.scanning.scan_track3d as scan_track3d
    import litho.ui.scanning.scan_nce3d as scan_nce3d

    def memory():
        counters = (ctypes.c_size_t * 12)()
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(counters), ctypes.sizeof(counters))
        if not ok:
            raise ctypes.WinError()
        return [round(counters[i]/2**20, 1) for i in (2, 1)]

    app = QApplication.instance() or QApplication([])
    d = scan_ui.Editor(None, CONFIG)
    if not d.calculate():
        raise RuntimeError(d.summary.text())
    d.show()
    app.processEvents()
    c = d.canvas
    r = d.result

    def render():
        # 跳过 45 ms 合并定时器，包含 Qt 的 draw_idle 和画布刷新。
        d.draw()
        app.processEvents()
        app.processEvents()

    def measure(name, fn, n=6):
        wall = []
        proc = time.process_time()
        for j in range(n):
            start = time.perf_counter()
            fn(j)
            wall.append((time.perf_counter()-start)*1000)
        cpu = (time.process_time()-proc)*1000/n
        print(name, round(statistics.median(wall), 2), round(cpu, 2), memory(), flush=True)

    def field(j):
        d.field.setValue(47 if d.field.value() == 46 else 46)
        render()

    def drag(name):
        ax = c.figure.axes[0]
        x, y = ax.transAxes.transform((.5, .5))

        def event(kind, dx):
            MouseEvent(kind, c, x+dx, y, button=1)._process()
            app.processEvents()
            app.processEvents()

        event("button_press_event", 0)
        measure(name+" drag", lambda j: event("motion_notify_event", 4*(j+1)), 10)
        measure(name+" release", lambda j: event("button_release_event", 40), 1)
        print("angle", ax.azim)

    def pick(j):
        i = d.field.value()-1
        idx = i, 30+j, 8
        ax = c.figure.axes[1]
        x, y = ax.transData.transform((r["x"][idx], r["y"][idx]))
        MouseEvent("button_press_event", c, x, y, button=1)._process()
        MouseEvent("button_release_event", c, x, y, button=1)._process()
        render()

    render()
    print(version, r["valid"].shape, r["valid"].sum(), c.get_width_height())
    print("median ms / mean CPU ms / [working set, peak] MiB")
    measure("2d field", field)
    measure("2d pick", pick)
    measure("2d tab 1/0", lambda j: (d.tabs.setCurrentIndex(1-j%2), render()))
    d.tabs.setCurrentIndex(2)
    render()
    measure("trajectory field", field)
    d.track_view.setCurrentIndex(1)
    render()
    measure("ws field", field)
    drag("ws")
    d.tabs.setCurrentIndex(0)
    d.nce_view.setCurrentIndex(1)
    render()
    measure("sample field", field)
    drag("sample")
    d.all_nce.setChecked(True)
    measure("all on", lambda j: render(), 1)
    measure("all field", field)
    drag("all")
    measure("tabs ws/all", lambda j: (d.tabs.setCurrentIndex(2 if j%2 == 0 else 0), render()))
    gc.collect()
    print("end", memory())
    digest = hashlib.sha256()
    for key in ("valid", "x", "y", "height", "ma", "msd", "focus_ma", "focus_msd",
                "trajectory", "stage_commands"):
        for field_data in r[key]:
            digest.update(field_data.tobytes())
    print("result", digest.hexdigest())
    d.base["unrelated"] = [[i, i+1, i+2] for i in range(100000)]
    get_params = getattr(d, "scan_params", lambda: d.config()["scan12c"])
    measure("capture parameters", lambda j: get_params(), 5)
    d.close()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--bench"]:
        benchmark(sys.argv[2])
    else:
        unittest.main()
