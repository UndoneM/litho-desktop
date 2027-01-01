"""Regression checks for switching global physics and retaining project drafts."""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import main


class ModelBarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=main.W.QApplication.instance() or main.W.QApplication([])

    def setUp(self):
        self.w=w=main.Window()
        self.addCleanup(main.C.QCoreApplication.sendPostedEvents,None,main.C.QEvent.DeferredDelete)
        self.addCleanup(w.deleteLater)
        self.addCleanup(w.close)
        w.error=self.fail

    def custom(self):
        s=self.w.settings
        s.items["profile"].setCurrentIndex(s.items["profile"].findData("custom"))
        s.slit.text.setPlainText("1, 2, 9, 2, 1")
        s.items["scan_count"].setValue(1)
        self.assertEqual(s.get()["weights"],[9.])
        return s

    def test_recover_profile_and_restore_with_invalid_sample(self):
        w=self.w
        s=self.custom()
        w.configure_precision('fast')
        w.configure_precision('case')
        s.items["profile"].setCurrentIndex(s.items["profile"].findData("custom"))
        s.slit.text.setPlainText("0")
        self.assertTrue(s.slit.error)
        w.configure_precision('case')
        self.assertIsNone(w.pre_case)
        self.assertEqual(s.get()["precision_mode"],"fast")
        s.items["scan_count"].setValue(5)
        self.assertEqual(s.get()["weights"],[1.,2.,9.,2.,1.])

    def test_no_op_apply_and_switch_from_scan(self):
        w=self.w
        self.assertTrue(w.settings.get()["tmm_on"])
        w.nav.setCurrentIndex(2)
        w.scanTabs.setCurrentIndex(1)
        w.plan.inputs["speed"].setValue(315.)
        w.configure_precision("fast")
        self.assertFalse(w.wafer.base["tmm_on"])
        self.assertEqual(w.wafer.config()["scan12c"]["speed"],315.)
        rev=w._revision
        with patch('litho.ui.precision_ui.edit',side_effect=lambda _,c:c), patch.object(w.plan,'changed') as changed:
            w.configure_precision('details')
        changed.assert_not_called()
        self.assertEqual(w._revision,rev)
        w.configure_precision("high")
        self.assertTrue(w.wafer.config()["em_on"])
        self.assertTrue(w.settings.items['angle'].isEnabled())
        self.assertIn("至少",w.precision_bar.note.toolTip())
        w.configure_precision("case")
        self.assertEqual(w.wafer.config()["size"],96.)
        w.configure_precision("case")
        self.assertEqual(w.plan.config()["scan12c"]["speed"],315.)

    def test_original_map_draft_survives_case(self):
        w=self.w
        s=w.settings
        rows=[[i+1.]*13 for i in range(5)]
        s.load(dict(s.get(),slit_map_on=True,slit_map=rows))
        s.items["scan_count"].setValue(1)
        w.configure_precision("case")
        w.configure_precision("case")
        self.assertEqual(len(s.get()["slit_map"]),1)
        s.items["scan_count"].setValue(5)
        self.assertEqual(s.get()["slit_map"],rows)
