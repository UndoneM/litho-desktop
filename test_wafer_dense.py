"""Dense wafer UI regression. Run directly with --bench or --config [--baseline] for timings."""
import os
import subprocess
import sys
from time import perf_counter_ns
import tempfile
from pathlib import Path
import types
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QScrollArea

import scan
import wafer_ui as ui


def fixture(module):
    plan = scan.run(dict(scan12c=dict(surface="flat", samples=1)), grid="exposure")
    inside = plan["valid"]
    assert inside.shape == (96, 19, 13)
    rng = np.random.default_rng(187)
    result = {k: rng.normal(i, 1, inside.shape) for i, k in enumerate(module.METRICS)}
    result["cd"].flat[::17] = np.nan
    result.update(valid=np.isfinite(result["cd"]), note="dense",
                  stats=dict(points=inside.sum(), unique=1, images=1, step=.1, max_error=0))
    return module.Results(plan, result)


def benchmark(module):
    app = QApplication.instance() or QApplication([])
    data = fixture(module)
    d = module.Editor(None, {})
    d.resize(1480, 920)
    d.show()
    d.show_result(data)
    d.controls()
    scroll = QScrollArea()
    scroll.resize(700, 600)
    m = module.Map()
    m.resize(1100, 1100)
    m.render_data(data, "cd", False)
    scroll.setWidget(m)
    scroll.show()
    app.processEvents()
    print(data.inside.shape, data.inside.sum(), d.wafer.size(), m.devicePixelRatioF())

    def measure(name, action):
        elapsed = []
        for i in range(121):
            start = perf_counter_ns()
            action(i)
            app.processEvents()
            elapsed.append((perf_counter_ns()-start)/1e6)
        print(name, "p50/p95 ms", np.round(np.percentile(elapsed[11:], [50, 95]), 3))

    measure("refresh", lambda i: d.refresh())
    measure("paint", lambda i: m.repaint())
    measure("pan", lambda i: scroll.horizontalScrollBar().setValue(i % 30 * 10))
    def click(i):
        j = 40 + i % 6
        QTest.mouseClick(d.wafer, Qt.LeftButton, pos=d.wafer.field_rect(j).center().toPoint())
        assert d.detail.index[0] == j
    measure("click", click)
    measure("detail", lambda i: QTest.mouseClick(
        d.detail, Qt.LeftButton, pos=d.detail.rect().center()+QPoint(i%5*12, 0)))
    cold = []
    for _ in range(6):
        d.metric_box.setCurrentIndex(0)
        d.show_result(fixture(module))
        app.processEvents()
        for i in range(1, len(module.METRICS)):
            start = perf_counter_ns()
            d.metric_box.setCurrentIndex(i)
            app.processEvents()
            cold.append((perf_counter_ns()-start)/1e6)
    print("cold metric p50/p95 ms", np.round(np.percentile(cold, [50, 95]), 3))
    measure("metric", lambda i: d.metric_box.setCurrentIndex(i % len(ui.METRICS)))
    measure("mode", lambda i: d.view.setCurrentIndex(i % 2))
    d.view.setCurrentIndex(1)
    measure("average metric", lambda i: d.metric_box.setCurrentIndex(i % len(ui.METRICS)))
    scroll.close()
    d.reject()


def large_config():
    from wafer_inputs import _pack_xyz
    axis = np.linspace(-149, 149, 800)
    x, y = np.meshgrid(axis, axis)
    xyz = _pack_xyz(np.column_stack((x.ravel(), y.ravel(), (x*y*.001).ravel())))
    pupil = np.random.default_rng(187).random((1024, 1024)).tolist()
    return dict(scan12c=dict(surface="xyz", xyz=xyz), pupil_on=True, pupil_map=pupil,
                other=dict(values=[1, 2]))


def benchmark_config(module):
    from PySide6.QtCore import QCoreApplication, QEvent
    import scan_ui
    app = QApplication.instance() or QApplication([])
    c = large_config()
    d = module.Editor(None, c)
    d.step.setValue(.25)
    print("XYZ", c["scan12c"]["xyz"]["count"], "pupil", len(c["pupil_map"]), len(c["pupil_map"][0]))

    def measure(name, action, cleanup=None):
        times = []
        for i in range(12):
            start = perf_counter_ns()
            result = action()
            times.append((perf_counter_ns()-start)/1e6)
            if cleanup:
                cleanup(result)
            del result
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        print(name, "p50/p95 ms", np.round(np.percentile(times[2:], [50, 95]), 3))

    def reset_job(_):
        d.job.deleteLater()
        d.job = None
        d.controls()

    measure("editor", lambda: module.Editor(None, c), lambda editor: editor.deleteLater())
    measure("config", d.config)
    with patch.object(scan_ui, "edit", lambda parent, cfg: None):
        measure("plan handoff", d.open_plan)
    with patch.object(module.Exposure, "start", lambda job: None):
        measure("exposure dispatch", lambda: d.start(False), reset_job)
        d.base["scan12c"].update(speed=1500, vmax=1200)
        measure("invalid dispatch", lambda: d.start(False))
    d.reject()


def baseline():
    module = types.ModuleType("baseline_wafer_ui")
    exec(compile(subprocess.check_output(["git", "show", "54fc04a:wafer_ui.py"]),
                 "baseline_wafer_ui.py", "exec"), module.__dict__)
    return module


class DenseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.data = fixture(ui)

    def test_large_config_snapshot(self):
        c = large_config()
        d = ui.Editor(None, c)
        self.addCleanup(d.reject)
        original = c["pupil_map"][0][0]
        c["pupil_map"][0][0] = -1.
        c["scan12c"]["xyz"]["count"] = 0
        self.assertEqual(d.base["pupil_map"][0][0], original)
        self.assertEqual(d.base["scan12c"]["xyz"]["count"], 640000)
        d.step.setValue(.25)
        saved = d.config()
        self.assertEqual(saved["scan12c"]["focus_step"], .25)
        self.assertNotIn("focus_step", d.base["scan12c"])
        self.assertEqual(saved["pupil_map"], d.base["pupil_map"])
        saved["pupil_map"][0][0] = -2.
        saved["other"]["values"].append(3)
        with patch.object(ui.Exposure, "start", lambda job: None):
            d.start(False)
        job, d.job = d.job, None
        self.addCleanup(job.deleteLater)
        d.base["pupil_map"][0][0] = -3.
        d.base["scan12c"]["xyz"]["count"] = 1
        d.base["other"]["values"].clear()
        self.assertEqual(job.config["other"]["values"], [1, 2])
        self.assertEqual(job.config["pupil_map"][0][0], original)
        self.assertEqual(job.inputs["pupil_map"][0][0], original)
        self.assertEqual(job.inputs["scan12c.xyz"]["count"], 640000)
        self.assertIs(job.config["scan12c"]["xyz"]["data"], c["scan12c"]["xyz"]["data"])
        self.assertEqual(job.config["scan12c"]["focus_step"], .25)
        self.assertFalse(ui._same_inputs(job.inputs, ui._exposure_inputs(
            d.base, scan.options(d.base), .25)))

    def test_plan_handoff_and_invalid_dispatch(self):
        d = ui.Editor(None, dict(scan12c=dict(speed=1500, vmax=1200)))
        self.addCleanup(d.reject)
        d.step.setValue(.25)
        with patch.object(ui, "snapshot", side_effect=AssertionError("redundant snapshot")), \
                patch("scan_ui.edit", return_value=None) as edit:
            d.open_plan()
            self.assertEqual(edit.call_args.args[1]["scan12c"]["focus_step"], .25)
            self.assertNotIn("focus_step", d.base["scan12c"])
            d.start(False)
            self.assertIsNone(d.job)

    def test_layers_and_selection(self):
        d = ui.Editor(None, {})
        self.addCleanup(d.reject)
        d.show_result(self.data)
        first = d.detail.images
        d.refresh()
        self.assertIs(first, d.wafer.images)
        for j, key in enumerate(ui.METRICS):
            d.metric_box.setCurrentIndex(j)
            values = self.data.values(key)
            self.assertEqual(d.detail.low, np.nanmin(values))
            self.assertEqual(d.detail.high, np.nanmax(values))
            self.assertIs(d.wafer.images, d.detail.images)
            d.view.setCurrentIndex(1)
            count = np.isfinite(values).sum((1, 2))
            avg = np.nansum(values, (1, 2)) / np.where(count, count, np.nan)
            self.assertEqual(d.wafer.low, np.nanmin(avg))
            self.assertEqual(d.wafer.high, np.nanmax(avg))
            d.view.setCurrentIndex(0)
        d.metric_box.setCurrentIndex(0)
        self.assertIs(first, d.wafer.images)
        for i, field in enumerate(self.data.fields):
            d.select(i, field.x, field.y)
            idx = d.detail.index
            self.assertEqual(d.wafer.index, idx)
            self.assertTrue(self.data.inside[idx])
            for key in ui.METRICS:
                self.assertEqual(d.labels[key, 1].text(), ui.number(self.data.grid[key][idx]))

    def test_resize_and_new_result(self):
        m = ui.Map()
        m.resize(800, 800)
        m.render_data(self.data, "cd", False)
        rect = m.field_rect(0)
        m.resize(520, 520)
        self.assertNotEqual(rect, m.field_rect(0))
        rect = m.field_rect(0)
        new = fixture(ui)
        new.fields = list(reversed(new.fields))
        new.grid["cd"].fill(12.5)
        new.grid["ler"].fill(np.nan)
        m.render_data(new, "cd", False)
        self.assertNotEqual(rect, m.field_rect(0))
        self.assertEqual((m.low, m.high), (12.5, 12.5))
        m.render_data(new, "ler", True)
        self.assertTrue(np.isnan(m.low) and np.isnan(m.high))


def verify():
    app = QApplication.instance() or QApplication([])
    old = baseline()
    pair = [(module.Map(), fixture(module)) for module in (old, ui)]
    a, b = (m for m, data in pair)
    for m, data in pair:
        m.resize(700, 670)
        m.show()
    for average in (False, True):
        for key in ui.METRICS:
            for m, data in pair:
                m.render_data(data, key, average)
            app.processEvents()
            assert a.low == b.low and a.high == b.high
            assert a.images == b.images
            assert a.grab().toImage() == b.grab().toImage()
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for j, (m, data) in enumerate(pair):
            path = Path(tmp) / f"{j}.csv"
            data.export(path)
            files.append(path.read_bytes())
            m.close()
        assert files[0] == files[1]
    for i, f in enumerate(pair[0][1].fields):
        for x, y in ((f.x, f.y), (f.x-13, f.y+16.5), (f.x+13, f.y-16.5)):
            assert pair[0][1].nearest(i, x, y) == pair[1][1].nearest(i, x, y)
    print("Baseline match: layers, rendered maps, ranges, nearest points and CSV")


if __name__ == "__main__":
    if "--config" in sys.argv:
        benchmark_config(baseline() if "--baseline" in sys.argv else ui)
    elif "--bench" in sys.argv:
        benchmark(baseline() if "--baseline" in sys.argv else ui)
    elif "--verify" in sys.argv:
        verify()
    else:
        unittest.main()
