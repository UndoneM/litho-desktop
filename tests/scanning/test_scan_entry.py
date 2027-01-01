"""First visit to scanning, preset replacement and on-demand rendering."""
import os
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import main


class ScanEntry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = main.W.QApplication.instance() or main.W.QApplication([])

    def setUp(self):
        w = self.w = main.Window()
        self.addCleanup(main.C.QCoreApplication.sendPostedEvents, None, main.C.QEvent.DeferredDelete)
        self.addCleanup(w.deleteLater)
        self.addCleanup(w.close)
        w.setAttribute(main.Qt.WA_DontShowOnScreen)
        w.show()
        w._scan_timer.stop()

    def prepare(self):
        self.w._prepare_scan()
        self.w._scan_timer.stop()

    def visit(self, tab=0):
        w = self.w
        w.nav.setCurrentIndex(2)
        self.app.processEvents()
        self.assertEqual(w.scanTabs.count(), 2)
        self.assertIs(w.scanTabs.widget(0).widget(), w.plan)
        self.assertIs(w.scanTabs.widget(1).widget(), w.wafer)
        self.assertEqual(w.scanTabs.currentIndex(), tab)
        self.assertTrue((w.plan, w.wafer)[tab].isVisible())
        self.assertIsNone(w.plan._canvas)
        self.assertFalse(w.scan_busy())
        self.assertFalse(w._scan_timer.isActive())

    def test_early_click_finishes_the_pair_without_duplicates(self):
        self.prepare()
        self.assertEqual(self.w.scanTabs.count(), 1)
        first = self.w.scanTabs.widget(0).widget()
        self.visit()
        self.prepare()
        self.assertIs(self.w.plan, first)
        self.assertEqual(self.w.scanTabs.count(), 2)

    def test_prepared_views_do_not_capture_settings_or_start_computations(self):
        w = self.w
        original = w.settings.get()
        with patch.dict(sys.modules, {"matplotlib.backends.backend_qtagg": None}), \
             patch("litho.scanning.scan.run") as run:
            self.prepare()
            self.prepare()
            self.assertEqual(w.scanTabs.count(), 2)
            self.assertIsNone(w.plan)
            self.assertIsNone(w.wafer)
            self.assertEqual(w.settings.get(), original)
            w.settings.items["dose"].setValue(31.)
            self.visit()
            self.assertEqual(w.plan.config()["dose"], 31.)
            w.plan.inputs["speed"].setValue(340)
            w.scanTabs.setCurrentIndex(1)
            self.assertEqual(w.wafer.base["dose"], 31.)
            self.assertEqual(w.wafer.base["scan12c"]["speed"], 340)
            w.wafer.step.setValue(1.75)
            w.nav.setCurrentIndex(0)
            self.visit(tab=1)
            self.assertEqual(w.wafer.step.value(), 1.75)
            self.assertEqual(w.plan.inputs["speed"].value(), 340)
            self.assertFalse(run.called)

    def test_new_project_replaces_empty_forms_and_live_forms(self):
        w = self.w
        self.prepare()
        self.prepare()
        for scheme, step in (("4", 1.25), ("2", .625)):
            settings = dict(scheme=scheme, extent="single", focus_step=step,
                            grid=[[1., 2., 3., 4.]])
            w.settings.load(dict(main.config.defaults(), scan12c=settings))
            if w.mode == 2:
                w.reset_scan()
            self.visit()
            self.assertEqual(w.plan.scheme.currentData(), scheme)
            self.assertEqual(w.wafer.step.value(), step)
            self.assertEqual(w.plan.inputs["extent"].currentData(), "single")
            w.plan.params["grid"][0][0] = -18
            self.assertEqual(w.settings.params["scan12c"]["grid"][0][0], 1.)
            w.scanTabs.setCurrentIndex(1)
            payload = w.wafer.config()
            payload["scan12c"]["grid"][0][0] = 0.
            self.assertEqual(w.plan.params["grid"][0][0], -18)

    def test_no_copy_of_large_layout_on_entry(self):
        class Probe(list):
            def __deepcopy__(self, memo):
                raise AssertionError("copied the exposure layout on entry")

        w = self.w
        w.settings.params["layout"] = Probe([[0., 0., 10., 10.]])
        w.settings.params["scan12c"] = {"surface": "xyz", "xyz": "0,0,0"}
        self.prepare()
        self.assertEqual(w.scanTabs.count(), 0)
        self.visit()
        self.assertEqual(w.plan.inputs["surface"].currentData(), "xyz")
        self.assertEqual(w.plan.inputs["xyz"].toPlainText(), "0,0,0")

    def test_close_cancels_pending_second_step(self):
        w = self.w
        w._prepare_scan()
        self.assertTrue(w._scan_timer.isActive())
        w.close()
        self.assertFalse(w._scan_timer.isActive())
        self.prepare()
        self.assertEqual(w.scanTabs.count(), 1)


if __name__ == "__main__":
    unittest.main()
