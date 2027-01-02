"""桌面扫焦前后切换、取消、读数不影响原始强度。"""
import os
import time
import unittest
from unittest.mock import patch
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")

import numpy as np
import main
from litho.ui.imaging import drift_ui


class DriftWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q=main.W.QApplication.instance() or main.W.QApplication([])

    def setUp(self):
        self.w=w=main.Window()
        self.errors=[]
        w.error=self.errors.append
        w.setAttribute(main.Qt.WA_DontShowOnScreen)
        w.show()
        self.q.processEvents()
        self.cfg=dict(main.precision.engineering_example(),source="point",compute_backend="cpu",
                      focus_steps=3,dose_mode="fixed",scan_on=False)
        w.settings.load(self.cfg)
        w.start("process")
        self.finish()

    def finish(self):
        deadline=time.monotonic()+20.
        while self.w.worker or self.w.refreshing:
            self.q.processEvents()
            time.sleep(.002)
            self.assertLess(time.monotonic(),deadline)
        self.q.processEvents()
        self.assertFalse(self.errors)

    def tearDown(self):
        self.w.interrupt()
        self.finish()
        self.w.close()
        self.w.deleteLater()
        self.q.processEvents()

    def test_cancel_and_read_previous_without_editing(self):
        w=self.w
        old=w.record
        w.settings.load(dict(self.cfg,em_on=True,mask3d_on=False))
        w.start("process")
        self.assertTrue(w.stop.isEnabled() and w.settings.isEnabled())
        self.assertFalse(w.settings.items["cd"].isEnabled())
        self.assertTrue(w.settings.sections[2][0].isEnabled() and w.browse.isEnabled())
        w.pick(1,0)
        self.assertFalse(w.adopt.isEnabled() or w.export_btn.isEnabled())
        w.interrupt()
        w.progress_update(.8,"late")
        w._flush_progress()
        self.assertIn("取消",w.status.text())
        self.finish()
        self.assertIs(w.record,old)
        self.assertTrue(w.settings.items["cd"].isEnabled())
        self.assertFalse(w.settings.items["mask3d_on"].isEnabled())

    def test_pupil_preview_preserves_result_and_manual_update(self):
        from litho.ui.imaging import pupil_energy_ui
        w=self.w
        saved=w.record
        report=saved["result"]["pupil_energy"]
        self.assertLess(report["closure_error"],1e-9)
        self.assertTrue(w.pupil_btn.isVisible())
        self.assertEqual(report["source_count"],1)
        w.settings.load(dict(self.cfg,source="custom",source_points=[[-.3,0.,1.],[.3,0.,1.]]))
        with patch.object(pupil_energy_ui,"show",side_effect=[True,False,False]) as show:
            w.pupil_preview.click()
            self.finish()
            w.pupil_btn.click()
            fast,calculated,result=show.call_args_list
            self.assertEqual([x.args[2]["source_count"] for x in (fast,calculated,result)],[2,2,1])
            self.assertEqual([x.args[2]["origin"] for x in (fast,calculated,result)],
                             ["preview","calculate","exposure"])
            self.assertIs(saved,w.record)
            self.assertIs(result.args[2],report)
            self.assertTrue(result.kwargs["stale"])
            self.assertTrue(w.stale)
        with patch.object(main.update_ui,"show") as check:
            w.update_btn.click()
            check.assert_called_once_with(w)

    def test_control_fixed_exposure_and_nominal_line_section(self):
        w=self.w
        record=w.record
        r=record["result"]
        self.assertTrue(w.drift_btn.isVisible())
        old=r["images"].copy()
        before=w._point()
        with patch.object(drift_ui,"show",side_effect=[True,False]):
            w.drift_btn.click()
            self.finish()
        self.assertEqual(before,w._point())
        self.assertTrue(record["c"]["tmm_on"])
        np.testing.assert_array_equal(old,r["images"])
        np.testing.assert_allclose(r["centroid_no_tmm_nm"][:,1],0,atol=1e-6)
        for i,im in enumerate(old):
            field=main.resist.develop(record["c"],im,self.cfg["dose"])["latent"]
            profile=field[:,63:65].mean(1)
            threshold=self.cfg["threshold"]
            edge=np.flatnonzero(np.diff(profile>=threshold))
            if len(edge)==4 and np.isfinite(r["h_center_nm"][i]):
                y=edge-127.5+(threshold-profile[edge])/(profile[edge+1]-profile[edge])
                self.assertAlmostEqual(float(y[:2].mean()),float(r["h_center_nm"][i]),places=9)
        self.assertIn("h_no_tmm_nm",r)
