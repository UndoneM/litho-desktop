"""扫描规划三维视图的离屏切换与交互测试。"""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication
from matplotlib.backend_bases import MouseEvent

import litho.ui.scanning.scan_ui as scan_ui


class Scan3DUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        config = {"scan12c": {"extent": "custom", "centers": [[0, 0], [26, 0]]}}
        d = self.d = scan_ui.Editor(None, config)
        self.addCleanup(d.deleteLater)
        self.addCleanup(d.close)
        self.assertTrue(d.calculate(), d.summary.text())
        d.show()
        self.app.processEvents()

    def test_modes_and_field(self):
        d = self.d
        plan = d.result
        fig = d.canvas.figure
        import litho.ui.scanning.scan_track3d as track
        import litho.ui.scanning.scan_nce3d as nce
        with patch.object(track, "draw"), patch.object(nce, "draw"):
            for tab, selector, box, module, modes in (
                (2, d.track_view, d.track_box, track, ("ws", "rs", "ws_field", "rs_field")),
                (0, d.nce_view, d.nce_box, nce, ("ma", "msd", "ma_field", "msd_field")),
            ):
                d.tabs.setCurrentIndex(tab)
                self.assertEqual(selector.currentIndex(), 0)
                self.assertTrue(selector.isVisible())
                selector.setCurrentIndex(1)
                self.assertTrue(box.isVisible() and d.reset_view.isVisible())
                self.assertFalse(d.metric_box.isVisible() or d.stage_box.isVisible())
                for index, mode in enumerate(modes):
                    module.draw.return_value = "说明 " + mode
                    box.setCurrentIndex(index)
                    self.assertTrue(d.redraw.isActive())
                    d.draw()
                    module.draw.assert_called_with(fig, plan, 0, mode)
                    self.assertTrue(d.detail.text().endswith("说明 " + mode))
                d.field.setValue(2)
                self.assertTrue(d.redraw.isActive())
                d.draw()
                module.draw.assert_called_with(fig, plan, 1, modes[-1])
                d.field.setValue(1)
            self.assertTrue(d.all_nce.isVisible())
            self.assertFalse(d.all_nce.isEnabled())
            d.nce_box.setCurrentIndex(0)
            d.draw()
            self.assertTrue(d.all_nce.isEnabled())
            d.all_nce.click()
            self.assertTrue(d.redraw.isActive())
            d.draw()
            self.assertTrue(fig._all_nce)
            d.tabs.setCurrentIndex(2)
            self.assertFalse(d.all_nce.isVisible())
            d.draw()
            track.draw.assert_called_with(fig, plan, 0, "rs_field")
            d.inputs["speed"].setValue(400)
            self.assertFalse(d.reset_view.isEnabled())
            self.assertTrue(d.calculate(), d.summary.text())
            self.assertIsNot(d.result, plan)
            self.assertIs(track.draw.call_args.args[1], d.result)

    def test_rotate_zoom_reset_and_return_to_2d(self):
        d = self.d
        canvas = d.canvas
        fig = canvas.figure

        def view():
            canvas.draw()
            ax = next(a for a in fig.axes if a.name == "3d")
            return ax, ax.get_proj().copy()

        self.assertEqual([d.tabs.tabText(i) for i in range(d.tabs.count())],
                         ["全片点阵", "单点曝光", "扫描轨迹", "晶圆面形", "面内栅格", "镜组指令"])
        for tab, selector, box in ((2, d.track_view, d.track_box), (0, d.nce_view, d.nce_box)):
            d.tabs.setCurrentIndex(tab)
            selector.setCurrentIndex(1)
            d.field.setValue(2)
            for index in range(box.count()):
                box.setCurrentIndex(index)
                d.draw()
                ax, initial = view()
                angles = ax.elev, ax.azim
                x, y = ax.transAxes.transform((.5, .5))
                for event, dx in (("button_press_event", 0), ("motion_notify_event", 35),
                                  ("button_release_event", 35)):
                    canvas.callbacks.process(event, MouseEvent(event, canvas, x+dx, y, button=1))
                self.assertEqual(d.field.value(), 2)
                self.assertNotEqual((ax.elev, ax.azim), angles)
                before = ax.get_proj()
                canvas.callbacks.process("scroll_event", MouseEvent("scroll_event", canvas, x, y, step=1))
                self.assertFalse((before == ax.get_proj()).all())
                d.reset_view.click()
                self.assertTrue((view()[1] == initial).all())
            selector.setCurrentIndex(0)
            d.draw()
            canvas.draw()
            self.assertTrue((d.stage_box if tab == 2 else d.metric_box).isVisible())
            self.assertFalse(box.isVisible() or d.reset_view.isVisible())
            self.assertTrue(all(a.name == "rectilinear" for a in fig.axes))
            d.tabs.setCurrentIndex(0)
            d.draw()
            self.assertTrue(d.metric_box.isVisible())


if __name__ == "__main__":
    unittest.main()
