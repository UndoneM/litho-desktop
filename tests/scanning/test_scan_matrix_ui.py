"""V1.84 物镜灵敏度矩阵与扫描规划界面的离屏交互。"""
from copy import deepcopy
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtWidgets import QApplication, QMessageBox

from tests._paths import temporary_directory
import litho.core.config as config
import litho.core.project_io as project_io
import litho.ui.scanning.scan_ui as scan_ui


def matrix_spec(columns, local=False):
    shape = (5, 13, 64, columns) if local else (64, columns)
    values = np.zeros(shape)
    values[..., 3, -1] = .25
    return dict(units="physical" if local else "normalized", values=values.tolist())


class MatrixUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def editor(self, c):
        d = scan_ui.Editor(None, c)
        self.addCleanup(d.deleteLater)
        d.initial_preview = False
        d.resize(1040, 640)
        d.settings.setCurrentIndex(1)
        d.show()
        self.app.processEvents()
        return d

    def click(self, d, result):
        with patch("litho.ui.scanning.objective_matrix_ui.edit", return_value=result) as edit:
            d.matrix_btn.click()
        return edit

    def test_entry_and_gain(self):
        d = self.editor({"scan12c": {"extent": "single"}})
        self.assertIn("内置", d.matrix_info.text())
        self.assertFalse(d.mirrors.isVisible())
        d.inputs["dm_gain"].setValue(.37)
        spec = matrix_spec(46)
        self.click(d, (True, spec)).assert_called_once_with(d, None, dm_gain=.37)
        page = d.settings.currentWidget()
        for i in range(5):
            d.scheme.setCurrentIndex(i)
            self.app.processEvents()
            self.assertTrue(d.matrix_btn.isEnabled())
            self.assertFalse(d.matrix_btn.visibleRegion().isEmpty())
            self.assertEqual(page.horizontalScrollBar().maximum(), 0)
            self.assertIn("当前暂不生效" if i < 2 else "当前生效", d.matrix_info.text())
            self.assertFalse(d.inputs["dm_gain"].isEnabled())
            self.assertIn("不再乘增益", d.inputs["dm_gain"].toolTip())
            self.assertEqual(d.inputs["dm_rate"].isEnabled(), i == 4)
        d.expand.click()
        self.click(d, (True, matrix_spec(30))).assert_called_once_with(d, spec, dm_gain=.37)
        self.assertTrue(d.inputs["dm_gain"].isEnabled())
        self.assertIn("Deformable Mirror", d.inputs["dm_gain"].toolTip())
        self.assertNotIn("不再乘增益", d.inputs["dm_gain"].toolTip())
        self.assertIn("内置变形镜", d.matrix_info.text())
        self.assertIn("全场相同", d.matrix_info.text())
        self.click(d, (True, None))
        self.assertIsNone(d.config()["scan12c"].get("objective_matrix"))
        self.assertEqual(d.inputs["dm_gain"].value(), .37)

    def test_cancel_invalid_and_reset(self):
        spec = matrix_spec(30)
        c = {"scan12c": dict(extent="single", objective_matrix=spec)}
        d = self.editor(c)
        self.assertTrue(d.calculate(), d.summary.text())
        before, result = d.config(), d.result

        def cancel(parent, draft, dm_gain):
            draft["values"][3][0] = 99
            return False, None

        with patch("litho.ui.scanning.objective_matrix_ui.edit", side_effect=cancel):
            d.matrix_btn.click()
        self.click(d, (True, deepcopy(spec)))
        with patch.object(QMessageBox, "warning") as warning:
            self.click(d, (True, dict(spec, values=[[1]])))
            warning.assert_called_once()
        self.assertEqual(d.config(), before)
        self.assertIs(d.result, result)
        self.assertTrue(all(b.isEnabled() for b in d.exports))
        self.click(d, (True, None))
        self.assertIsNone(d.result)
        self.assertIsNone(d.surface_preview)
        self.assertFalse(any(b.isEnabled() for b in d.exports))
        self.assertTrue(d.canvas.isHidden())
        self.assertEqual(c["scan12c"]["objective_matrix"], matrix_spec(30))

    def test_project_round_trip(self):
        c = dict(config.defaults(), scan12c=dict(scheme="4", objective_matrix=None))
        d = self.editor(c)
        spec = matrix_spec(46, local=True)
        self.click(d, (True, spec))
        with temporary_directory() as folder:
            path = Path(folder) / "扫描配置.json"
            path.write_text(json.dumps(d.config(), allow_nan=False), encoding="utf-8")
            loaded = project_io.load_config(path, config.defaults())
        other = self.editor(loaded)
        self.assertEqual(other.config()["scan12c"]["objective_matrix"], spec)
        self.assertIn("逐场 5×13", other.matrix_info.text())
        self.assertIn("物理单位", other.matrix_info.text())
        self.assertFalse(other.inputs["dm_gain"].isEnabled())
        self.click(other, (True, None))
        self.assertTrue(other.inputs["dm_gain"].isEnabled())
        self.assertIsNone(c["scan12c"]["objective_matrix"])


if __name__ == "__main__":
    unittest.main()
