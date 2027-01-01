"""双台三维轨迹的逐段坐标、场间连接、坐标轴与交互回归。"""
import unittest
from unittest.mock import patch

import numpy as np
from matplotlib.backend_bases import MouseEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from litho.scanning import scan, stage_path
import litho.ui.scanning.scan_track3d as track


class Track3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = scan.run({"mag": 8., "scan12c": dict(extent="87", route="alternate")})

    def setUp(self):
        self.fig = Figure(figsize=(7, 5))
        self.canvas = FigureCanvasAgg(self.fig)

    def test_scan_coordinates(self):
        r = self.plan
        for i in (0, 1, 43, 86):
            f = r["fields"][i]
            y = r["trajectory"][i][:, 1]
            self.assertEqual(np.sign(y[-1]-y[0]), f.sign)
            for mode in ("ws", "rs", "ws_field", "rs_field"):
                with self.subTest(mode=mode, i=i):
                    rs = mode.startswith("rs")
                    detail = track.draw(self.fig, r, i, mode)
                    self.assertIn(mode[:2].upper(), detail)
                    ax, = self.fig.axes
                    x, sy, z = ax.lines[0].get_data_3d()
                    np.testing.assert_array_equal(x, 0 if rs else f.x)
                    np.testing.assert_array_equal(sy, 8*y if rs else f.y+y)
                    np.testing.assert_array_equal(z, -r["stage_commands"][i][:, 3 if rs else 0])
                    if mode.endswith("_field"):
                        labels = [c.get_label() for c in ax.collections]
                        self.assertEqual(labels, ["转场", "稳定"] if i else ["稳定"])
                    self.check_limits(ax)

    def check_limits(self, ax):
        points = np.vstack([np.array(ax.lines[0].get_data_3d()).T,
                            *(p for c in ax.collections for p in c._segments3d)])
        limits = np.array([ax.get_xlim(), ax.get_ylim(), ax.get_zlim()])
        self.assertTrue(np.all(limits[:, 0] < points.min(axis=0)))
        self.assertTrue(np.all(limits[:, 1] > points.max(axis=0)))
        self.assertEqual((ax.get_xlabel(), ax.get_ylabel(), ax.get_zlabel()),
                         ("X / mm", "Y / mm", "−Z / nm"))

    def test_field_connections_and_buffers(self):
        # 斜面、非对称缓冲和反扫可辨别截平、方向颠倒或只画曝光区等错误。
        r = scan.run({"mag": 5., "scan12c": dict(
            extent="custom", centers=[[-26, -33], [0, 0], [26, 0]], route="alternate",
            surface="poly", poly="0,1,150\n1,0,60", pre=4., post=5., segment_mm=2.)})
        self.assertEqual([len(c) for c in r["curves"]], [24, 24, 24])
        parts = [stage_path.segments(r, j) for j in range(3)]
        for mode, first in (("ws", 1), ("rs", 7)):
            with self.subTest(mode=mode):
                note = track.draw(self.fig, r, 1, mode)
                ax, = self.fig.axes
                self.check_limits(ax)
                self.assertNotIn("投影", note)
                layers = {c.get_label(): c._segments3d for c in ax.collections}
                self.assertEqual(set(layers), {"转场", "稳定", "扫描"})
                self.assertEqual([len(layers[k]) for k in ("转场", "稳定", "扫描")], [2, 3, 2])
                scans = list(layers["扫描"])
                scans.insert(1, np.array(ax.lines[0].get_data_3d()).T)
                for j, field in enumerate(parts):
                    settle = layers["稳定"][j]
                    self.assertGreater(np.ptp(settle[:, 2]), .01)
                    paths = {"settle": settle, "scan": scans[j]}
                    if j:
                        link = layers["转场"][j-1]
                        paths["transfer"] = link
                        np.testing.assert_allclose(link[0], scans[j-1][-1], atol=1e-10, rtol=0)
                        np.testing.assert_allclose(link[-1], settle[0], atol=1e-10, rtol=0)
                        self.assertGreater(np.ptp(link[:, 2]), .01)
                    np.testing.assert_allclose(settle[-1], scans[j][0], atol=1e-10, rtol=0)
                    for name, path in paths.items():
                        x, y, z = field[name][:, first:first+3].T
                        np.testing.assert_array_equal(path, np.column_stack((x, y, -z)))
                    y = r["trajectory"][j][:, 1]
                    for mask in (abs(y-y[0]) <= 4., abs(y-y[-1]) <= 5.):
                        self.assertGreater(np.ptp(scans[j][mask, 2]), .01)

    def test_local_uses_all_xyz_samples_and_preserves_input(self):
        # 在转场、稳定段内部放置独有极值，验证坐标范围及 Z 符号，不依赖求解器。
        rows = np.arange(7*13, dtype=float).reshape(7, 13)
        rows[1, [1, 2, 3, 7, 8, 9]] *= -10
        rows[3, [1, 2, 3, 7, 8, 9]] *= 10
        original = rows.copy()
        parts = dict(transfer=rows[:3], settle=rows[2:5], scan=rows[4:])
        r = {"fields": [None, None]}
        for mode, first in (("ws_field", 1), ("rs_field", 7)):
            with patch.object(stage_path, "segments", return_value=parts) as segments:
                track.draw(self.fig, r, 1, mode)
                segments.assert_called_once_with(r, 1)
            ax, = self.fig.axes
            self.check_limits(ax)
            paths = {c.get_label(): c._segments3d[0] for c in ax.collections}
            paths["扫描"] = np.array(ax.lines[0].get_data_3d()).T
            for k, name in enumerate(("转场", "稳定", "扫描")):
                expected = original[2*k:2*k+3, first:first+3].copy()
                expected[:, 2] *= -1
                np.testing.assert_array_equal(paths[name], expected)
            np.testing.assert_array_equal(rows, original)

    def test_axes_and_legend_at_minimum_canvas_size(self):
        for mode in ("ws", "rs", "ws_field", "rs_field"):
            with self.subTest(mode=mode):
                self.fig.set_size_inches(7, 5)
                track.draw(self.fig, self.plan, 86, mode)
                self.fig.set_size_inches(3.8, 2.8)
                self.canvas.draw()
                ax, = self.fig.axes
                title = self.fig.texts[0]
                self.assertIn("−Z PV", title.get_text())
                legend, = self.fig.legends
                self.assertEqual([t.get_text() for t in legend.get_texts()],
                                 ([] if mode.endswith("_field") else ["扫描"]) +
                                 ["转场", "稳定", "第 87 场", "扫描起点", "扫描终点"])
                for item in (title, legend, ax.xaxis.label, ax.yaxis.label, ax.zaxis.label):
                    box = item.get_window_extent()
                    self.assertGreaterEqual(min(box.x0, box.y0), 0)
                    self.assertLessEqual(box.x1, self.fig.bbox.width)
                    self.assertLessEqual(box.y1, self.fig.bbox.height)
                    if item is not legend:
                        self.assertFalse(box.overlaps(legend.get_window_extent()))
                if mode.startswith("rs"):
                    np.testing.assert_array_equal(ax.get_xticks(), [0.])

    def test_no_wait_connects_directly_to_next_scan(self):
        r = scan.run({"scan12c": dict(extent="custom", centers=[[0, 0], [26, 0]], wait=0.)})
        for mode in ("ws", "rs"):
            track.draw(self.fig, r, 0, mode)
            ax, = self.fig.axes
            scans, transfers = ax.collections
            link, = transfers._segments3d
            np.testing.assert_allclose(link[0], np.array(ax.lines[0].get_data_3d())[:, -1])
            np.testing.assert_allclose(link[-1], scans._segments3d[0][0])

    def test_same_column_transfer_keeps_a_single_x_tick(self):
        r = scan.run({"scan12c": dict(extent="custom", route="alternate",
                                      centers=[[112.33, -33], [112.33, 0]])})
        track.draw(self.fig, r, 1, "ws")
        self.canvas.draw()
        ax, = self.fig.axes
        self.check_limits(ax)
        np.testing.assert_allclose(ax.get_xticks(), [112.33])
        self.assertLess(ax.get_box_aspect()[0], ax.get_box_aspect()[1])

    def test_zero_command_and_no_wait(self):
        r = scan.run({"scan12c": dict(extent="single", wait=0., share_z=0.)})
        track.draw(self.fig, r, 0, "rs")
        self.canvas.draw()
        ax, = self.fig.axes
        self.assertFalse(ax.collections)
        _, y, z = ax.lines[0].get_data_3d()
        np.testing.assert_array_equal(y, 4*r["trajectory"][0][:, 1])
        np.testing.assert_array_equal(z, 0.)
        self.assertLess(ax.get_zlim()[0], 0)
        self.assertGreater(ax.get_zlim()[1], 0)

    def test_constant_height_roundoff(self):
        r = scan.run({"scan12c": dict(extent="single", surface="poly",
                                     poly="0,0,25", datum="zero")})
        track.draw(self.fig, r, 0, "ws_field")
        self.canvas.draw()
        ax, = self.fig.axes
        a, b = ax.get_zlim()
        self.assertGreaterEqual(b-a, .00099)
        self.assertFalse(ax.zaxis.get_offset_text().get_text())
        np.testing.assert_array_equal(ax.lines[0].get_data_3d()[2],
                                      -r["stage_commands"][0][:, 0])

    def test_rotate_zoom_reset_and_reuse(self):
        for mode in ("ws_field", "rs_field", "ws", "rs"):
            track.draw(self.fig, self.plan, 1, mode)
        self.canvas.draw()
        ax, = self.fig.axes
        home = ax.get_proj().copy()

        def send(name, dx=0, **kw):
            e = MouseEvent(name, self.canvas, 350+dx, 250, **kw)
            self.canvas.callbacks.process(name, e)

        send("button_press_event", button=1)
        send("motion_notify_event", 38, buttons={1})
        send("button_release_event", 38, button=1)
        self.assertFalse(np.allclose(ax.get_proj(), home))
        rotated = ax.get_proj().copy()
        send("scroll_event", step=1)
        self.assertFalse(np.allclose(ax.get_proj(), rotated))
        self.assertAlmostEqual(ax._track_zoom, 1.13)
        zoomed = ax.get_proj().copy()
        with patch.object(stage_path, "segments") as segments:
            ax._track_select(43)
            segments.assert_not_called()
        np.testing.assert_allclose(ax.get_proj(), zoomed)
        np.testing.assert_array_equal(ax.lines[0].get_data_3d()[2],
                                      -self.plan["stage_commands"][43][:, 3])
        for marker, index in zip(ax.lines[1:], (0, -1)):
            np.testing.assert_array_equal(np.array(marker.get_data_3d()).ravel(),
                                          np.array(ax.lines[0].get_data_3d())[:, index])
        send("button_press_event", button=1, dblclick=True)
        send("button_release_event", button=1)
        np.testing.assert_allclose(ax.get_proj(), home)
        self.fig.clear()
        other = self.fig.add_subplot()
        send("scroll_event", step=1)
        self.assertEqual(other.get_xlim(), (0., 1.))


if __name__ == "__main__":
    unittest.main()
