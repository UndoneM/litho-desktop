"""Main-window snapshot, coordinates, power and cancellation in the pupil viewer."""
import os
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import Qt, QPointF, QEvent, QCoreApplication
from PySide6.QtTest import QTest
import main
import litho.ui.imaging.orders_ui as orders_ui


class Combined(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = main.W.QApplication.instance() or main.W.QApplication([])

    def setUp(self):
        self.w = main.Window()
        self.errors = []
        self.w.error = self.errors.append
        self.w.setAttribute(Qt.WA_DontShowOnScreen)
        self.w.show()
        self.app.processEvents()

    def wait(self, check):
        deadline = time.monotonic()+12
        while not check():
            self.app.processEvents()
            time.sleep(.002)
            self.assertFalse(self.errors)
            self.assertLess(time.monotonic(), deadline)
        self.app.processEvents()

    def tearDown(self):
        self.w.close()
        self.wait(lambda: self.w.worker is None)
        self.w.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self.assertFalse(self.errors)

    def test_open_from_result_and_fresh_config(self):
        w = self.w
        c = dict(main.config.defaults(), n=128, source="custom",
                 source_points=[[.13, .59, 1.], [.4, -.3, 3.]], mask3d_on=False)
        # The selected result can have a different mask and source from the controls.
        rec = main.calculate(c, "single", lambda *_: None, lambda: False)
        rec["mask"] = np.roll(rec["mask"], (3, -2), axis=(0, 1))
        rec["log"] = "exposure snapshot"
        w.present(rec)
        button = next(b for b in w.editables if b.text() == "衍射级次")
        button.click()
        self.wait(lambda: w.worker is None)
        d = next(iter(orders_ui._windows))
        self.assertIs(d.reader.currentWidget(), d.strict)
        self.assertTrue(d.reader_buttons[0].isChecked())
        panel = d.all_orders
        self.assertFalse(panel.active)
        self.assertIsNone(panel.job)
        self.assertIsNone(panel.result)
        d.reader_buttons[1].click()
        self.assertIs(d.reader.currentWidget(), d.tabs)
        self.assertEqual(d.tabs.currentIndex(), 1)
        self.wait(lambda: panel.result is not None)
        np.testing.assert_allclose(d.data.op.beams, [[.13, .59, .25], [.4, -.3, .75]])
        np.testing.assert_array_equal(d.data.op.spec, main.optics.Optics(c, rec["mask"]).spec)
        self.assertAlmostEqual(panel.result["after"].sum()/panel.result["clear"],
                               d.data.op.image(-10).mean(), places=12)
        self.assertEqual(rec["log"], "exposure snapshot")
        panel.band.setCurrentIndex(panel.band.findData("first"))
        panel.axis.setCurrentIndex(1)
        panel.pitch.setValue(57.5)
        d.tabs.setCurrentIndex(0)
        self.assertEqual((d.axis.currentIndex(), d.pitch.value()), (1, 57.5))
        center, scale, _ = d.pupil.geometry_units()
        QTest.mouseClick(d.pupil, Qt.LeftButton, pos=(center+QPointF(.2, -.45)*scale).toPoint())
        self.assertAlmostEqual(d.source[1], .45, delta=1/scale)
        d.pitch.setValue(39.)
        d.tabs.setCurrentIndex(1)
        self.wait(lambda: panel.result is not None and panel.result["pitch"] == 39.)
        self.assertEqual(panel.result["band"], "first")
        d.close()
        self.wait(lambda: d not in orders_ui._windows)
        w.settings.load(dict(main.config.defaults(), source="point", n=128))
        self.assertTrue(w.stale)
        button.click()
        self.wait(lambda: w.worker is None)
        d = next(iter(orders_ui._windows))
        self.assertEqual(len(d.data.op.beams), 1)
        d.close()
        self.wait(lambda: d not in orders_ui._windows)
        self.assertIs(w.record, rec)

    def test_cancel_preparation_and_retain_log(self):
        w = self.w
        w._run_log = []
        for i in range(12000):
            w.progress_update(i/12000, str(i))
        w._flush_progress()
        self.assertEqual(len(w._run_log), 12000)
        self.assertEqual(w.logs.blockCount(), 10000)
        w._run_log = None

        def paused(c, mask, tick, stop):
            deadline = time.monotonic()+4
            while not stop() and time.monotonic() < deadline:
                time.sleep(.001)
            raise InterruptedError

        with patch.object(orders_ui, "Spectrum", side_effect=paused):
            w.orders()
            w.interrupt()
            self.wait(lambda: w.worker is None)
        self.assertFalse(orders_ui._windows)
        self.assertTrue(w.run.isEnabled())
        self.assertIsNone(w.record)


if __name__ == "__main__":
    unittest.main()
