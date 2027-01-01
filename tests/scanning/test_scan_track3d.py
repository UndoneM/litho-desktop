"""双台名义坐标、缺失转场与交互回归。"""
import unittest

import numpy as np
from matplotlib.backend_bases import MouseEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

import litho.scanning.scan as scan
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
                    a, b = ax.get_zlim()
                    self.assertLess(a, min(z))
                    self.assertGreater(b, max(z))
                    if mode.endswith("_field"):
                        self.assertEqual([c.get_label() for c in ax.collections], ["稳定示意"])
                        self.assertAlmostEqual(b-a, np.ptp(z)*1.11)

    def test_compact_title_at_minimum_canvas_width(self):
        self.fig.set_size_inches(3.8, 2.8)
        for mode in ("ws_field", "rs_field"):
            track.draw(self.fig, self.plan, 86, mode)
            self.canvas.draw()
            title = self.fig.texts[0]
            self.assertIn("−Z PV", title.get_text())
            self.assertEqual(self.fig.axes[0].get_zlabel(), "−Z / nm")
            bounds = title.get_window_extent()
            self.assertGreaterEqual(bounds.x0, 0)
            self.assertLessEqual(bounds.x1, self.fig.bbox.width)

    def test_transfer_projection(self):
        r = self.plan
        for mode in ("ws", "rs"):
            note = track.draw(self.fig, r, 43, mode)
            ax, = self.fig.axes
            layers = {c.get_label(): c._segments3d for c in ax.collections}
            self.assertEqual(len(layers["扫描"]), 86)
            if mode == "rs":
                self.assertIn("转场省略", note)
                self.assertNotIn("转场 XY 投影", layers)
            else:
                self.assertIn("投影", note)
                projected = layers["转场 XY 投影"]
                self.assertEqual(len(projected), 86)
                for f, line in zip(r["fields"][1:], projected):
                    np.testing.assert_array_equal(line[:, :2], f.path[:-3, 1:])
                    np.testing.assert_array_equal(line[:, 2], ax.get_zlim()[0])
            self.canvas.draw()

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
        np.testing.assert_array_equal(ax.lines[0].get_data_3d()[2],
                                      -r["stage_commands"][0][:, 0])

    def test_rotate_zoom_reset_and_reuse(self):
        for mode in ("ws", "rs", "ws_field"):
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
        send("button_press_event", button=1, dblclick=True)
        send("button_release_event", button=1)
        np.testing.assert_allclose(ax.get_proj(), home)
        self.fig.clear()
        other = self.fig.add_subplot()
        send("scroll_event", step=1)
        self.assertEqual(other.get_xlim(), (0., 1.))


if __name__ == "__main__":
    unittest.main()
