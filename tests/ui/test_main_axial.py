"""Non-scanning axial sections from exposure records through the Qt viewer."""
import os
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import main


def calculate(kind="single", **changes):
    cfg = dict(main.config.defaults(), n=128, focus=13.5, focus_span=40.,
               focus_steps=4, dose_mode="fixed", stochastic_on=False)
    cfg.update(changes)
    return main.calculate(cfg, kind, lambda *_: None, lambda: False)


class AxialStackTests(unittest.TestCase):
    def test_single_restores_span_and_skips_original_plane(self):
        rec = calculate()
        original = rec["result"]["images"].copy()
        progress = []
        with patch.object(main.optics, "Optics") as engine:
            engine.return_value.image.side_effect = lambda z: np.full((128, 128), z+50)
            z, images = main.axial_stack(rec, lambda f, _: progress.append(f), lambda: False)
        np.testing.assert_allclose(z, [-26.5, -6.5, 13.5, 33.5, 53.5])
        self.assertEqual(images.shape, (5, 128, 128))
        calls = engine.return_value.image.call_args_list
        self.assertEqual([c.args[0] for c in calls], list(z[[0, 1, 3, 4]]))
        np.testing.assert_array_equal(images[2], original[0])
        for i in (0, 1, 3, 4):
            np.testing.assert_array_equal(images[i], z[i]+50)
        np.testing.assert_allclose(progress, np.arange(1, 6)/5)
        np.testing.assert_array_equal(rec["result"]["images"], original)
        self.assertEqual(rec["original"]["focus_steps"], 4)
        self.assertEqual(rec["c"]["focus_steps"], 1)

    def test_optimized_source_and_mask_with_default_span(self):
        points = [[.25, -.15, 1.]]
        def optimized(cfg, goal, *args):
            return dict(mask=np.roll(goal, 5, axis=1), sraf=np.zeros_like(goal),
                        source_points=points, initial_source_points=[[0., 0., 1.]])

        with patch.object(main.optimize, "run", side_effect=optimized):
            rec = calculate("opt", smo_on=True, focus_span=0., focus_steps=1)
        self.assertFalse(np.array_equal(rec["mask"], rec["goal"]))
        expected = main.optics.Optics(dict(rec["original"], source="custom",
                                          source_points=points), rec["opt"]["mask"])
        with patch.object(main.optics, "Optics", wraps=main.optics.Optics) as engine:
            z, images = main.axial_stack(rec, lambda *_: None, lambda: False)
        cfg, mask = engine.call_args.args
        self.assertEqual(cfg["source"], "custom")
        np.testing.assert_array_equal(cfg["source_points"], points)
        np.testing.assert_array_equal(mask, rec["opt"]["mask"])
        np.testing.assert_allclose(z, np.linspace(-66.5, 93.5, 9))
        for i in (0, 4, 8):
            np.testing.assert_allclose(images[i], expected.image(z[i]))

    def test_cancel_between_planes(self):
        rec = calculate()
        progress = []
        stop = lambda: bool(progress)
        with patch.object(main.optics, "Optics") as engine:
            engine.return_value.image.return_value = rec["result"]["images"][0]
            with self.assertRaises(InterruptedError):
                main.axial_stack(rec, lambda f, _: progress.append(f), stop)
            self.assertIs(engine.call_args.kwargs["cancel"], stop)
            engine.return_value.image.assert_called_once()
        self.assertNotIn("stack", rec)


class AxialWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = main.W.QApplication.instance() or main.W.QApplication([])

    def setUp(self):
        self.w = main.Window()
        self.w.error = Mock()
        self.addCleanup(self.w.deleteLater)
        self.addCleanup(self.w.close)
        self.addCleanup(self.drain)

    def drain(self):
        if self.w.worker is not None:
            self.assertTrue(self.w.worker.wait(15000))
            self.app.processEvents()
        self.assertIsNone(self.w.worker)
        self.w.error.assert_not_called()

    def test_click_switch_during_work_then_redraw(self):
        w = self.w
        rec = calculate()
        w.present(rec)
        v = w.view
        v.locate(17, -11)
        v.direction.setCurrentIndex(2)
        self.assertIsNone(w.worker)
        self.assertIs(v.pages.currentWidget(), v.compute.parentWidget())
        before = (w.current_focus, w.current_dose, w.summary.text())
        with patch.object(main, "axial_stack", wraps=main.axial_stack) as compute:
            v.compute.click()
            self.assertIsNotNone(w.worker)
            self.assertFalse(v.compute.isEnabled())
            v.direction.setCurrentIndex(3)
            self.drain()
            self.assertIs(v.pages.currentWidget(), v.section)
            self.assertIs(v.stack[1], rec["stack"][1])
            np.testing.assert_array_equal(v.xy, [17, -11])
            np.testing.assert_allclose(v.section.image.image[0], v.stack[1][0, :, 72])
            self.assertEqual(before, (w.current_focus, w.current_dose, w.summary.text()))
            v.direction.setCurrentIndex(0)
            w.draw()
            v.direction.setCurrentIndex(2)
            self.assertIs(v.stack[1], rec["stack"][1])
            np.testing.assert_array_equal(v.stack[1][2], w.current_img)
            compute.assert_called_once()

    def test_cancel_before_queued_completion_discards_finished_stack(self):
        w = self.w
        rec = calculate()
        w.present(rec)
        w.view.direction.setCurrentIndex(2)
        w.view.compute.click()
        self.assertTrue(w.worker.wait(15000))
        self.assertIsNotNone(w.worker.output)
        w.interrupt()
        self.drain()
        self.assertIs(w.record, rec)
        self.assertNotIn("stack", rec)
        self.assertIsNone(w.view.stack)
        self.assertTrue(w.view.compute.isEnabled())
        self.assertIn("取消", w.status.text())

    def test_multifocus_reuses_process_images_and_tracks_focus(self):
        w = self.w
        rec = calculate("process", focus_steps=3)
        r = rec["result"]
        with patch.object(main, "Worker") as worker:
            w.present(rec)
            for mode, i in [(2, 0), (3, 2)]:
                w.view.direction.setCurrentIndex(mode)
                w.pick(i, 0)
                w.start_section()
                self.assertIs(w.view.pages.currentWidget(), w.view.section)
                self.assertIs(w.view.stack[1], r["images"])
                self.assertEqual(w.view.section.focus_line.value(), r["focus"][i])
            worker.assert_not_called()
        self.assertNotIn("stack", rec)


if __name__ == "__main__":
    unittest.main()
