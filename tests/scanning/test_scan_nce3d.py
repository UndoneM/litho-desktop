"""用 Agg 验证 NCEz 三维视图及鼠标事件。"""
import unittest

import numpy as np
from matplotlib.backend_bases import MouseEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Path3DCollection

import litho.core.config as config
import litho.scanning.scan as scan
import litho.ui.scanning.scan_nce3d as scan_nce3d


class NceViewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = scan.run(config.defaults())

    def setUp(self):
        self.fig = Figure(figsize=(7, 5))
        self.canvas = FigureCanvasAgg(self.fig)

    def render(self, mode, r=None, i=1):
        note = scan_nce3d.draw(self.fig, self.plan if r is None else r, i, mode)
        self.canvas.draw()
        return note

    def dots(self):
        return next(c for c in self.fig.axes[0].collections if isinstance(c, Path3DCollection))

    def test_every_valid_point(self):
        self.fig._all_nce = True
        for name in ("ma", "msd"):
            self.render(name)
            r = self.plan
            expected = r["valid"] & np.isfinite(r[name])
            for got, field in zip(self.dots()._offsets3d, ("x","y",name)):
                np.testing.assert_array_equal(got,r[field][expected])

    def test_four_modes(self):
        r = self.plan
        for mode in ("ma", "msd", "ma_field", "msd_field"):
            with self.subTest(mode=mode):
                key = mode.split("_")[0]
                note = self.render(mode)
                self.assertIn(key.upper(), note)
                self.assertIn("光强加权均值" if key == "ma" else "光强加权标准差", note)
                self.assertEqual(len(self.fig.axes), 2)
                ax, bar = self.fig.axes
                self.assertIn("mm", ax.get_xlabel())
                self.assertEqual(ax.get_zlabel(), f"NCEz {key.upper()} / nm")
                self.assertEqual(bar.get_ylabel(), ax.get_zlabel())
                x, y, z = self.dots()._offsets3d
                if mode.endswith("_field"):
                    valid = r["valid"][1]
                    f = r["fields"][1]
                    np.testing.assert_allclose(x, r["x"][1][valid]-f.x)
                    np.testing.assert_allclose(y, r["y"][1][valid]-f.y)
                    expected = r[key][1][valid]
                    np.testing.assert_array_equal(z, expected)
                else:
                    expected = r[key][r["valid"]]
                    self.assertLess(len(z), 12000)
                    self.assertTrue(np.all(x*x + y*y <= 150**2))
                limits = (expected.min(), expected.max())
                self.assertEqual(ax.get_zlim(), limits)
                self.assertEqual(self.dots().get_clim(), limits)
                self.assertEqual((z.min(), z.max()), limits)

    def test_no_bridges_and_no_extrapolation(self):
        r = self.plan.copy()
        r["ma"] = np.full_like(r["ma"], np.nan)
        r["valid"] = r["valid"].copy()
        r["ma"][0] = 500
        r["ma"][1, -1, :5] = [-2, -1, np.nan, 1, 2]
        r["valid"][1, -1, 4] = False
        r["ma"][1, 0, 0] = 900
        r["valid"][1, 0, 0] = True
        self.render("ma_field", r)
        np.testing.assert_array_equal(self.dots().get_array(), [-2, -1, 1])
        lines = self.fig.axes[0].collections[0]._segments3d
        self.assertEqual(len(lines), 1)
        np.testing.assert_array_equal(lines[0, :, 2], [-2, -1])

    def test_constant_and_missing(self):
        r = dict(self.plan, msd=np.zeros_like(self.plan["msd"]))
        self.render("msd_field", r)
        lo, hi = self.fig.axes[0].get_zlim()
        self.assertEqual(lo, 0.)
        self.assertGreater(hi, 0.)
        r["msd"].fill(np.nan)
        self.assertIn("正权重", self.render("msd", r))
        self.assertFalse(self.fig.axes)
        self.render("ma")
        self.assertFalse(self.fig.texts)

    def test_navigation_after_redraw(self):
        for mode in ("ma", "msd_field", "ma_field"):
            self.render(mode)
        ax, bar = self.fig.axes
        x, y = ax.transAxes.transform((.5, .5))
        home = ax.get_proj().copy()
        MouseEvent("scroll_event", self.canvas, *bar.transAxes.transform((.5, .5)), step=1)._process()
        np.testing.assert_allclose(ax.get_proj(), home)
        MouseEvent("scroll_event", self.canvas, x, y, step=1)._process()
        self.assertAlmostEqual(ax._nce_zoom, 1.15)
        self.assertFalse(np.allclose(home, ax.get_proj()))
        MouseEvent("button_press_event", self.canvas, x, y, button=1)._process()
        MouseEvent("motion_notify_event", self.canvas, x+40, y+20, buttons={1})._process()
        MouseEvent("button_release_event", self.canvas, x+40, y+20, button=1)._process()
        self.assertNotEqual(ax.azim, -58)
        MouseEvent("button_press_event", self.canvas, x, y, button=1, dblclick=True)._process()
        np.testing.assert_allclose(ax.get_proj(), home, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
