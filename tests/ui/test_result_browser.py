"""Selection races, full-resolution exports and drag previews."""
import os
import threading
import time
import unittest
import tempfile
import json
from pathlib import Path
from unittest.mock import patch
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import main
import litho.ui.result_browser as browse


class ResultBrowser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q=main.W.QApplication.instance() or main.W.QApplication([])

    def spin(self, condition, timeout=10.):
        end=time.monotonic()+timeout
        while not condition():
            self.q.processEvents()
            time.sleep(.002)
            self.assertLess(time.monotonic(),end)
        self.q.processEvents()

    def setUp(self):
        self.w=main.Window()
        self.errors=[]
        self.w.error=self.errors.append
        self.w.setAttribute(main.Qt.WA_DontShowOnScreen)
        self.w.show()
        self.q.processEvents()
        self.c=dict(main.config.defaults(),n=1024,pattern='V',source='point',
                    scan_on=False,polarization='scalar',focus_steps=3,dose_mode='range',
                    dose_min=30.,dose_max=50.,dose_steps=3,focus_span=40.,
                    mask3d_on=False,apo_on=False,stochastic_on=False)

    def record(self, **kwargs):
        c=dict(self.c,**kwargs)
        rec=main.calculate(c,'process',lambda *_:None,lambda:False)
        browse.prepare(rec,lambda:False)
        self.w.present(rec)
        self.assertFalse(self.w.refreshing)
        return rec

    def tearDown(self):
        self.w.close()
        self.spin(lambda: self.w.browser.job is None)
        self.w.deleteLater()
        self.q.processEvents()

    def test_preview_never_exported_and_exact_display(self):
        w=self.w
        rec=self.record()
        r=rec['result']
        key=(0,2) if tuple(r['best'])!=(0,2) else (2,0)
        w.sliders[0].setSliderDown(True)
        w.pick(*key)
        self.spin(lambda: w.view.views[2].im.image.shape==(512,512))
        self.assertEqual(w.analysis.plot.data.current,key)
        self.assertTrue(w.refreshing)
        self.assertFalse(w.adopt.isEnabled())
        self.assertFalse(w.export_btn.isEnabled())
        with patch.object(main.W.QFileDialog,'getExistingDirectory') as choose:
            w.export()
            choose.assert_not_called()
        with patch.object(main.resist,'measure',side_effect=AssertionError('duplicate metrology')):
            w.sliders[0].setSliderDown(False)
            self.spin(lambda:not w.refreshing)
        self.assertEqual(w.displayed,key)
        self.assertTrue(w.export_btn.isEnabled())
        self.assertTrue(w.adopt.isEnabled())
        self.assertEqual(w.view.views[2].im.image.shape,(1024,1024))
        self.assertIn('峰值',w.view.views[2].info.text())
        dev,v,by=main.process.evaluate(rec['c'],w.current_img,w.current_dose,rec['goal'])
        for name in ('latent','resist','binary'):
            np.testing.assert_array_equal(w.dev[name],dev[name])
        self.assertFalse(self.errors)
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(main.W.QFileDialog,'getExistingDirectory',return_value=folder):
                w.export()
            self.spin(lambda:w.file_task is None)
            out=next(Path(folder).iterdir())
            info=json.loads((out/'summary.json').read_text('utf8'))
            self.assertEqual(info['selected_focus_nm'],r['focus'][key[0]])
            with np.load(out/'arrays.npz') as f:
                self.assertEqual(f['selected_dose'],r['dose'][key[1]])
                np.testing.assert_array_equal(f['resist'],dev['resist'])
        w.best()
        self.assertEqual(w.displayed,tuple(r['best']))
        self.assertEqual(w.analysis.plot.data.current,w.displayed)

    def test_last_request_wins_after_slow_failure(self):
        w=self.w
        rec=self.record()
        choices=[ix for ix in np.ndindex((3,3)) if ix!=tuple(rec['result']['best'])]
        calls=[]
        gate=threading.Event()
        original=browse.full_frame
        def delayed(record,key,stop):
            calls.append(key)
            if len(calls)==1:
                gate.wait(3)
                raise ValueError('obsolete frame')
            return original(record,key,stop)
        with patch.object(browse,'full_frame',side_effect=delayed):
            w.pick(*choices[0])
            self.spin(lambda:bool(calls))
            for key in choices[1:]:w.pick(*key)
            gate.set()
            self.spin(lambda:not w.refreshing)
        self.assertEqual(calls,[choices[0],choices[-1]])
        self.assertEqual(w.displayed,choices[-1])
        self.assertFalse(self.errors)

    def test_cancel_on_switch_and_close(self):
        w=self.w
        rec=self.record()
        k=next(ix for ix in np.ndindex((3,3)) if ix!=tuple(rec['result']['best']))
        def delayed(record,key,stop):
            while not stop():time.sleep(.002)
            raise InterruptedError
        with patch.object(browse,'full_frame',side_effect=delayed):
            w.pick(*k)
            self.spin(lambda:w.browser.job is not None)
            w.nav.setCurrentIndex(1)
            self.spin(lambda:w.browser.job is None)
            self.assertIsNone(w.record)
            w.nav.setCurrentIndex(0)
            self.spin(lambda:w.browser.job is not None)
            self.assertEqual(w._point(),k)
            w.close()
            self.spin(lambda: not w.isVisible())
        self.assertIsNone(w.browser.job)
        self.assertFalse(self.errors)

    def test_stochastic_never_reuses_window_measurements(self):
        rec=self.record(stochastic_on=True,focus_steps=1)
        w=self.w
        self.assertIsNone(browse.preview(rec,0,0)[1])
        i,j=w.displayed
        ref,summary,_=main.process.evaluate(rec['c'],w.current_img,w.current_dose,rec['goal'],True)
        np.testing.assert_array_equal(ref['latent'],w.dev['latent'])
        self.assertIn('reference',w.dev)
        self.assertTrue(w.browser.used<=w.browser.limit)
        self.assertFalse(self.errors)

    def test_no_simulation_overlap(self):
        w=self.w
        rec=self.record()
        k=next(ix for ix in np.ndindex((3,3)) if ix!=tuple(rec['result']['best']))
        stopped=threading.Event()
        def delayed(record,key,stop):
            while not stop():time.sleep(.002)
            stopped.set()
            raise InterruptedError
        original=main.calculate
        def check(*args,**kwargs):
            self.assertTrue(stopped.is_set())
            return original(*args,**kwargs)
        with patch.object(browse,'full_frame',side_effect=delayed), patch.object(main,'calculate',side_effect=check):
            w.pick(*k)
            self.spin(lambda:w.browser.job is not None)
            w.start('single')
            self.assertFalse(w.analysis.isEnabled())
            self.spin(lambda:w.worker is None)
        self.assertEqual(w.record['kind'],'single')
        self.assertFalse(w.refreshing)
        self.assertTrue(w.export_btn.isEnabled())
        self.assertFalse(self.errors)

    def test_threshold_rounding_remeasured(self):
        c=dict(self.c,pattern="custom",cd=8.,size=1024.,resist_on=False,
               dose_min=12.,dose_max=13.,dose_steps=2,focus_steps=1)
        goal=np.zeros((1024,1024))
        goal[8:56,28:36]=1
        image=goal*np.nextafter(12/13,0.)
        with patch.object(main.process,'Optics') as model:
            model.return_value.image.return_value=image
            result=main.process.run(c,goal)
        self.assertFalse(main.process.cached_metrics(result,0,1)[0]["valid"])
        dev,v,_=browse.full_frame(dict(result=result,goal=goal,c=c),(0,1),lambda:False)
        self.assertTrue(v["valid"])
        self.assertEqual(v["cd"],main.process.evaluate(c,image,13,goal)[1]["cd"])

    def test_thin_line_preview(self):
        a=np.zeros((1024,1024))
        a[:,::8]=.6
        small=np.empty((128,128),np.float32)
        high=np.empty((2,128,128),np.float32)
        main.process._store_preview(small,a)
        main.process._preview_contrast(high,a,.3)
        record=dict(c=dict(self.c,resist_on=False),
                    result=dict(dose=[40.],latent_preview=small[None],_contrast_preview=high[None]))
        self.assertTrue(np.all(browse.preview(record,0,0)[1]==.125))


if __name__=="__main__":
    unittest.main()
