"""主面板光强、局部成像读数、老工程和 13 列矩阵回归。"""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from numpy.testing import assert_allclose
import litho.core.config as config
import litho.core.desktop_io as desktop_io
import main
import litho.core.project_io as project_io
import litho.imaging.slit_profile as slit
import litho.imaging.zernike as zernike


def mapped():
    rows = [[float(v)] * 13 for v in (1, 2, 4, 2, 1)]
    rows[0][0], rows[4][0] = 0., 12.
    return dict(config.defaults(), slit_map_on=True, slit_map=rows, slit_column=1)


class SlitProfile(unittest.TestCase):
    def test_numeric_input(self):
        self.assertEqual(slit.parse_weights(' 0，1、 2\t3\n4;5；6  ', 7), list(range(7)))
        for text in ('1,,2', '1,', '0 0', '1', '1 2 3', 'inf 1', 'NaN 1', '-1 2'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                slit.parse_weights(text, 2)
        for n in (1, 5, 254, 257):
            for name in ('gauss', 'trap', 'flat'):
                values=slit.preset_weights(name,n)
                self.assertEqual(slit.parse_weights(slit.format_weights(values),n),values)
                assert_allclose(np.array(values)/sum(values), [w for h,w,a in zernike.fields(dict(profile=name,scan_count=n))])
        self.assertEqual(slit.sample_positions(5,2.5), [-1,-.5,0,.5,1])
        self.assertGreater(slit.resample_weights([1,0,0,0,0],1)[0],0)

    def test_normalize_each_column_before_interpolation(self):
        a=np.ones((2,13));a[:,0]=[2.,0.];a[:,1]=[0.,6.]
        expected=np.array([[1,0],[.5,.5],[0,1],[.5,.5]])
        result=slit.column_weights(dict(samples=2,sub=3,slit_map=a),[-12,-11,-10,12])
        assert_allclose(result,np.repeat(expected/3,3,axis=1))
        a[:]=1.e308
        assert_allclose(slit.column_weights(dict(samples=2,slit_map=a), [0]),[[.5,.5]])
        self.assertEqual(config.validate(dict(scan_count=2,slit_map=a,slit_map_on=True))['slit_map'],a.tolist())

    def test_invalid_matrix(self):
        for value in (True, -1.,np.nan,np.inf,'1'):
            c=mapped();c['slit_map'][2][1]=value
            with self.assertRaises(ValueError):config.validate(c)
        for bad in (None, [], [1]*13, [[0]*13]*5, [[1]*12]*5, [[1]*13]*4):
            with self.assertRaises(ValueError):config.validate(dict(slit_map=bad,slit_map_on=True))
        for v in (True, 0, 14, 2.4):
            with self.assertRaises(ValueError):config.validate(dict(slit_column=v))

    def test_file_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'slit.json'
            c=mapped();c['slit_width']=3.7
            c['scan12c']=dict(slit_map_on=True,slit_map=c['slit_map'][::-1])
            desktop_io.save_config(f,c,lambda *_:None,lambda:False)
            loaded=project_io.load_config(f,{})
            self.assertEqual(loaded,c)
            old=config.defaults();old.pop('slit_width');f.write_text(json.dumps(old),encoding='utf8')
            restored=project_io.load_config(f,c)
            self.assertEqual(restored['slit_width'],2.5)
            self.assertFalse(restored.get('slit_map_on'))


class ProfileWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=main.W.QApplication.instance() or main.W.QApplication([])

    def setUp(self):
        w=self.window=main.Window();w._scan_timer.stop()
        self.addCleanup(main.C.QCoreApplication.sendPostedEvents,None,main.C.QEvent.DeferredDelete)
        self.addCleanup(w.deleteLater);self.addCleanup(w.close)
        self.s=w.settings

    def test_inline_validation_and_draft(self):
        s=self.s;box=s.items['profile'];box.setCurrentIndex(box.findData('custom'))
        s.slit.text.setPlainText('1 2 3 4 5');s.check_slit()
        box.setCurrentIndex(box.findData('flat'));box.setCurrentIndex(box.findData('custom'))
        self.assertEqual(s.get()['weights'],[1,2,3,4,5])
        s.slit.text.setPlainText('1 2')
        self.assertFalse(s.map_panel.edit_button.isEnabled())
        with patch.object(self.window,'error') as err, patch.object(main.W.QFileDialog,'getSaveFileName') as ask:
            self.window.start('single');self.window.save();self.assertEqual(err.call_count,2);ask.assert_not_called()
        s.items['scan_on'].setChecked(False);s.check_slit()
        self.assertEqual(len(zernike.fields(s.get())),1)
        s.items['scan_on'].setChecked(True)
        with self.assertRaises(ValueError):s.check_slit()

    def test_paste_before_changing_count_keeps_new_profile(self):
        s=self.s;box=s.items['profile']
        s.load(dict(config.defaults(),profile='custom',scan_count=2,weights=[6,1]))
        s.slit.text.setPlainText('1 2 8');self.assertTrue(s.slit.error)
        s.items['scan_count'].setValue(3);s.check_slit()
        box.setCurrentIndex(box.findData('flat'));box.setCurrentIndex(box.findData('custom'))
        self.assertEqual(s.get()['weights'],[1,2,8])

    def test_import_limit_diagnosed_in_machine_editor(self):
        import litho.ui.machine_ui as machine_ui
        dlg=machine_ui.Editor(self.window,config.defaults());self.addCleanup(dlg.deleteLater)
        page=dlg.pages['scan'];dlg.tabs.setCurrentWidget(page)
        for n in (257,258):
            page.text.setPlainText('# unit=relative\ny,intensity\n' + ''.join(f'{(2*i+1-n)/n},1\n' for i in range(n)))
            if n==257:self.assertEqual(dlg.config()['scan_count'],n)
            else:
                with self.assertRaisesRegex(ValueError,'257'):dlg.config()

    def test_switch_and_resize_keep_original(self):
        s=self.s;c=mapped();s.load(c)
        self.assertEqual(s.items['profile'].currentText(),'逐点光强')
        assert_allclose([w for h,w,a in zernike.fields(s.get())],np.array([0,2,4,2,12])/20)
        s.slit_column.setCurrentIndex(6);self.assertEqual(s.get()['slit_column'],7)
        assert_allclose([w for h,w,a in zernike.fields(s.get())],[.1,.2,.4,.2,.1])
        for count in (1,257,7,5):
            s.items['scan_count'].setValue(count)
            self.assertEqual(len(s.get()['slit_map']), count)
            self.assertEqual(len(zernike.fields(s.get())),count)
        self.assertEqual(s.get()['slit_map'],c['slit_map'])
        s.map_panel.map_on=False;s.map_panel.changed.emit()
        self.assertNotIn('slit_map_on',s.get());self.assertEqual(s.items['profile'].currentText(),'高斯')

    def test_result_header_stays_bound_to_computed_image(self):
        w=self.window;s=self.s
        s.load(dict(mapped(),n=128,polarization='scalar',source='point',focus=30.,scan_tilt=60.))
        r=main.calculate(s.get(),'single',lambda *_:None,lambda:False)
        w.present(r)
        summary=w.integration.text()
        for piece in ('5 点','4 点有光','第 1 列','2.5 mm','0.5 mm'):
            self.assertIn(piece,summary)
        s.slit_column.setCurrentIndex(8);s.items['scan_count'].setValue(7)
        self.assertEqual(w.integration.text(),summary)
        self.assertEqual(len(r['c']['slit_map']),5)
        self.assertTrue(w.stale)


if __name__ == "__main__":
    unittest.main()
