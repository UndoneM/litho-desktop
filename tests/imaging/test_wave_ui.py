"""设置 PYTHONPATH=.deps 后可独立运行，无需显示器。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import json
import unittest
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
import litho.ui.imaging.wave_ui as ui
import litho.imaging.zernike as z


class DialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_cancel_save(self):
        c = dict(other={"x":[1]},coeff=[0.1]*64)
        before = json.dumps(c)
        QTimer.singleShot(0,lambda:self.app.activeModalWidget().reject())
        self.assertIsNone(ui.edit(None,c))
        d = ui.Editor(None,c)
        d.count.setValue(4)
        d.pick.setCurrentIndex(2)
        for box,v in zip(d.inputs,[5,-3,10]):
            box.setText(str(v))
        d.solve()
        d.read_xyz()
        np.testing.assert_allclose([float(box.text()) for box in d.inputs],[5,-3,10])
        d.save()
        saved = d.result_config
        self.assertEqual(saved["scan_count"],4)
        np.testing.assert_allclose(z.xyz(z.fields(saved)[2][2]),[5,-3,10])
        saved["other"]["x"].append(2)
        json.dumps(saved,allow_nan=False)
        self.assertEqual(json.dumps(c),before)
        d.deleteLater()

    def test_views(self):
        a = np.zeros((3,13,64))
        a[:,6,1] = .15
        d = ui.Editor(None,dict(scan_count=3,arc_delta=a.tolist()))
        self.assertIn("OPD",d.plot.toolTip())
        for i,term in ((1,"Piston"),(4,"Defocus"),(9,"Spherical Aberration")):
            self.assertIn(term,d.table.verticalHeaderItem(i).toolTip())
        d.tabs.setCurrentIndex(1)
        self.assertEqual(len(d.atlas.figure.axes),64)
        d.atlas.draw()
        d.tabs.setCurrentIndex(2)
        d.fit(True)
        d.reset_controls()
        d.fit(False)
        d.arc.draw()
        d.apply_arc()
        np.testing.assert_allclose(d.current(),0,atol=1e-12)
        np.testing.assert_allclose(z.arc_grid(d.config())[-1][:,6],0,atol=1e-12)
        d.plot.draw()
        d.deleteLater()


if __name__=="__main__":
    unittest.main()
