"""python -m unittest -v tests.core.test_machine；文件和成像测试只使用合成数据。"""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from numpy.testing import assert_allclose
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox

import litho.core.machine as m
import litho.ui.machine_ui as ui
import litho.imaging.source as source
import litho.imaging.zernike as zernike
from litho.imaging.optics import Optics


def wave_row(value):
    return ",".join(["0", "0", "0", str(value)] + ["0"]*60)


class DataTests(unittest.TestCase):
    def test_template_round_trip_and_imaging(self):
        c = dict(n=128, pupil_on=False, aberration_on=False, scan_on=False,
                 coeff=[5]*64, field_coeff=[[1]*64]*5, other={"x": [11]})
        before = json.dumps(c)
        values = {k: m.parse(k, "\ufeff"+m.template(k)) for k in m.NAMES}
        out = m.apply(c, values)
        for k in m.NAMES:
            assert_allclose(m.parse(k, m.current(k, out)), values[k])
        self.assertTrue(out["pupil_on"])
        self.assertFalse(out["apo_on"])
        self.assertEqual(out["source"], "custom")
        self.assertEqual(out["profile"], "custom")
        self.assertEqual(out["coeff"], [0]*64)
        y, w, rows = zip(*zernike.fields(out))
        assert_allclose(y, [-.8, -.4, 0, .4, .8])
        assert_allclose(w, [.125, .25, .25, .25, .125])
        assert_allclose(rows, values["wave"])
        assert_allclose(source.samples(out), values["source"])
        assert_allclose(Optics(out, np.ones((128, 128))).image(), 1, atol=1e-12)
        json.dumps(out, allow_nan=False)
        out["other"]["x"].append(4)
        self.assertEqual(json.dumps(c), before)

    def test_pupil_orientation_and_units(self):
        a = m.parse("pupil", "0,0,0\n25,49,100", "intensity_pct")
        assert_allclose(a, [[0, 0, 0], [.5, .7, 1]])
        assert_allclose(m.pupil_amplitude(a, np.array([0, 1]), np.array([0, 1])), [.35, 1])
        out = m.apply({"source": "point", "apo_edge": .7}, {"pupil": a}, apo_on=True)
        self.assertTrue(out["apo_on"])
        assert_allclose(m.parse("pupil", "0\t25\n50\t100", "amplitude_pct"), [[0, .25], [.5, 1]])
        with self.assertRaisesRegex(ValueError, "遮挡"):
            m.apply(dict(source="custom", source_points=[[0, -1, 1]]), {"pupil": a})

    def test_common_wave(self):
        for unit, expected in (("nm", .5), ("pm", .0005), ("μm", 500), ("waves", 6.75)):
            a = m.parse("wave", wave_row(.5), unit, 13.5)
            self.assertEqual(a[0, 3], expected)
        c = dict(scan_count=2, field_coeff=[[1.]*64]*2, coeff=[3.]*64, profile="flat")
        out = m.apply(c, {"wave": a})
        self.assertEqual(out["field_coeff"], [])
        assert_allclose([f[2] for f in zernike.fields(out)], np.repeat(a, 2, axis=0))
        self.assertEqual(out["profile"], "flat")
        self.assertNotIn("source", out)

    def test_scan_and_source(self):
        w = m.parse("scan", "# unit=mW/cm²\ny,intensity,dwell_ms\n-.5,3,2\n.5,2,1")
        assert_allclose(w, [.75, .25])
        src = m.parse("source", "x,y,w\n0,0,0\n0,1,2\n-.6,.8,6", "relative")
        assert_allclose(src, [[0, 1, .25], [-.6, .8, .75]])
        a = m.parse("wave", wave_row(1)+"\n"+wave_row(2), "nm")
        c = m.apply({"scan_count": 5, "scan_on": False}, {"scan": w, "wave": a})
        self.assertEqual(c["scan_count"], 2)
        assert_allclose([f[1] for f in zernike.fields(c)], w)
        assert_allclose([f[2] for f in zernike.fields(c)], a)

    def test_invalid_data(self):
        for kind, value, unit in [
            ("pupil", "1,2\n3,4", "amplitude"), ("pupil", "0,0\n0,0", "amplitude"),
            ("pupil", "1,1\n1", "amplitude"), ("pupil", "1,1", "intensity"),
            ("pupil", "-1,0\n0,1", "intensity"), ("pupil", "0,1\n0,1", None),
            ("wave", wave_row(1), "mm"), ("wave", wave_row(1), "rad"),
            ("wave", wave_row(1)+",2,2", "nm"), ("wave", "1,2", "nm"),
            ("wave", m.template("wave").replace("Z2,", "Z1,"), None),
            ("wave", m.template("wave").replace("Fringe_RMS", "Noll"), None),
            ("wave", wave_row("1e308"), "um"), ("wave", m.template("wave"), "pm"),
            ("source", "sx,sy,w\n.8,.8,1", "relative"), ("source", "0,0,-1", "relative"),
            ("source", "0,0,0", "relative"), ("source", "0,0,101", "%"),
            ("source", "0,0,", "relative"), ("source", "0,0,nan", "relative"),
            ("source", "0,0,1,2", "relative"), ("source", m.template("pupil"), None),
            ("scan", "-1,1\n1,1", "relative"), ("scan", "0,1,0", "relative"),
            ("scan", "1\n-1", "W/m2"), ("scan", "inf", "relative"),
            ("scan", "", "relative"), ("scan", "1\n"*4097, "relative"),
            ("scan", "# unit=%\n# unit=relative\n100", None),
        ]:
            with self.subTest(kind=kind, value=value[:30], unit=unit):
                with self.assertRaises(ValueError):
                    m.parse(kind, value, unit)

    def test_field_conflicts(self):
        wave = m.parse("wave", m.template("wave"))
        scan = m.parse("scan", "1\n2", "relative")
        for c, data in [
            ({}, {"wave": wave, "scan": scan}),
            (dict(arc_delta=[], scan_count=3), {"scan": scan}),
            (dict(field_coeff=[[0]*64]*5), {"scan": scan}),
            (dict(profile="custom", weights=[1]*2, scan_count=2), {"wave": wave}),
        ]:
            with self.assertRaises(ValueError):
                m.apply(c, data)


class EditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def editor(self, c=None):
        d = ui.Editor(None, c or {})
        self.addCleanup(d.deleteLater)
        return d

    def test_edit_modal(self):
        c = {"dose": 45, "other": [1]}
        QTimer.singleShot(0, lambda: self.app.activeModalWidget().reject())
        self.assertIsNone(ui.edit(None, c))

        def submit():
            d = self.app.activeModalWidget()
            d.tabs.setCurrentIndex(2)
            d.pages["source"].text.setPlainText(m.template("source"))
            d.ok.click()

        QTimer.singleShot(0, submit)
        out = ui.edit(None, c)
        self.assertEqual(out["dose"], 45)
        self.assertEqual(out["source"], "custom")
        out["other"].append(2)
        self.assertEqual(c, {"dose": 45, "other": [1]})

    def test_files_preview_and_restore(self):
        d = self.editor({"dose": 33})
        with tempfile.TemporaryDirectory() as tmp:
            for i, k in enumerate(m.NAMES):
                d.tabs.setCurrentIndex(i)
                path = Path(tmp) / f"实测_{k}.csv"
                with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                    d.save_template()
                self.assertEqual(path.read_text(encoding="utf-8-sig"), m.template(k))
                with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
                    d.import_file()
                self.assertTrue(d.pages[k].use.isChecked())
                if k == "wave":
                    d.field.setValue(3)
                    self.assertIn("RMS 0 nm", d.status.text())
                d.plot.draw()
                self.assertTrue(d.plot.figure.axes)
            self.assertEqual(d.config()["scan_count"], 5)
            for i in range(4):
                d.tabs.setCurrentIndex(i)
                d.restore()
            self.assertEqual(d.config(), {"dose": 33})

    def test_invalid_import_and_edit(self):
        d = self.editor()
        p = d.pages["pupil"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pupil.tsv"
            path.write_text("0\t0\n25\t100", encoding="utf-8")
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")), \
                    patch.object(QInputDialog, "getItem", return_value=(p.unit.itemText(4), True)):
                d.import_file()
                assert_allclose(d.config()["pupil_map"], [[0, 0], [.5, 1]])
                before = p.text.toPlainText()
                path.write_text("0,0\n100,101", encoding="utf-8")
                with patch.object(QMessageBox, "warning") as warning:
                    d.import_file()
                    warning.assert_called_once()
                self.assertEqual(p.text.toPlainText(), before)
        p.text.setPlainText("0,1\n1,NaN")
        d.tabs.setCurrentIndex(2)
        with patch.object(QMessageBox, "warning") as warning:
            d.accept()
            warning.assert_called_once()
        self.assertIsNone(d.result_config)
        self.assertIs(d.tabs.currentWidget(), p)
        p.use.setChecked(False)
        self.assertEqual(d.config(), {})


if __name__ == "__main__":
    unittest.main()
