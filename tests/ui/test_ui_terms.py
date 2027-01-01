"""Checks for terminology that depends on the selected exposure pattern."""
import os
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import litho.core.config as config
import main
import litho.ui.ui_terms as ui_terms


class Terms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = main.W.QApplication.instance() or main.W.QApplication([])

    def setUp(self):
        self.form = main.Settings(None)
        self.addCleanup(self.form.deleteLater)

    def test_pitch_follows_design_inputs_without_new_saved_fields(self):
        form = self.form
        self.assertEqual(form.get(), config.defaults())
        self.assertIn('目标线宽（CD）', form.cd_label.text())
        self.assertIn('净间距（Space）', form.gap_label.text())
        self.assertIn('节距（Pitch） 44 nm', form.pitch_hint.text())
        self.assertIn('45.45%', form.pitch_hint.text())
        form.items['cd'].setValue(16)
        form.items['gap'].setValue(16)
        self.assertIn('32 nm', form.pitch_hint.text())
        self.assertIn('50.00%', form.pitch_hint.text())
        self.assertEqual(form.get(), dict(config.defaults(),cd=16.,gap=16.))
        form.items['count'].setValue(1)
        self.assertTrue(form.pitch_hint.isHidden())

    def test_dot_and_arbitrary_masks(self):
        form = self.form
        form.load(dict(config.defaults(),pattern='dot',cd=23,gap=11))
        self.assertIn('直径', form.cd_label.text())
        self.assertIn('34 nm', form.pitch_hint.text())
        self.assertNotIn('占空比', form.pitch_hint.text())
        self.assertIn('圆心', form.gap_label.toolTip())
        form.load(dict(config.defaults(),pattern='custom'))
        self.assertIn('参考尺寸', form.cd_label.text())
        self.assertTrue(form.pitch_hint.isHidden())
        self.assertFalse(form.items['gap'].isEnabled())
        form.load(dict(config.defaults(),pattern='H'))
        self.assertIn('线宽', form.cd_label.text())
        self.assertFalse(form.pitch_hint.isHidden())
        self.assertIn('Duty Cycle', form.items['gap'].toolTip())

    def test_abbreviations_expand_on_hover(self):
        for key, phrase in [('na','Numerical Aperture'),('epe_limit','Edge Placement Error'),
                            ('apo_on','Apodization'),('opc_on','Optical Proximity Correction'),
                            ('sraf_on','Sub-Resolution Assist Feature')]:
            self.assertIn(phrase,self.form.items[key].toolTip())
        viewer = main.Viewer()
        self.addCleanup(viewer.deleteLater)
        for col,key in enumerate(('cd','epe','ler','lwr'),1):
            header=viewer.metrics.horizontalHeaderItem(col)
            self.assertEqual(header.text(),key.upper())
            self.assertEqual(header.toolTip(),ui_terms.METRIC_TIPS[key])


if __name__ == "__main__":
    unittest.main()
