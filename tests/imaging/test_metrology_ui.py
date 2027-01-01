"""使用真实光子采样验证离屏统计窗口。"""
import csv
import os
from pathlib import Path
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtGui import QFontDatabase, QFont
from PySide6.QtWidgets import QApplication

from tests._paths import temporary_directory
import litho.imaging.layout as layout
import litho.ui.imaging.metrology_ui as ui
import litho.imaging.resist as resist


class StatsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.preview_font = None
        font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"
        if not QFontDatabase.families() and font.exists():
            fid = QFontDatabase.addApplicationFont(str(font))
            families = QFontDatabase.applicationFontFamilies(fid)
            if families:
                cls.preview_font = QFont(families[0])

    def setUp(self):
        self.c = dict(n=128, pattern="HV", seed=71, stats_trials=5)
        self.mask = layout.raster(self.c)
        self.image = self.mask * .86
        self.d = ui.StatsDialog(None, self.c, self.mask, self.image, 39)
        if self.preview_font is not None:
            self.d.setFont(self.preview_font)
        self.d.show()

    def tearDown(self):
        self.d.reject()
        self.wait_done()
        self.d.deleteLater()
        self.app.processEvents()

    def wait_done(self):
        end = time.monotonic() + 10
        while self.d.worker is not None and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(.002)
        self.assertIsNone(self.d.worker)
        self.app.processEvents()

    def test_metric_terms_follow_selection(self):
        box = self.d.metric_box
        self.assertIn("测量截面取平均", box.toolTip())
        for i, key in enumerate(("cd", "ler", "lwr", "epe")):
            box.setCurrentIndex(i)
            label = self.d.cells[i][0]
            self.assertEqual(box.currentData(), key)
            self.assertIn(f"（{key.upper()}）", label.text())
            self.assertEqual(box.toolTip(), label.toolTip())
            self.assertIn(key.upper(), box.toolTip())

    def test_sampling_matches_resist(self):
        d = self.d
        d.start.click()
        self.wait_done()
        self.assertEqual([s for s, _ in d.rows], list(range(71, 76)))
        self.assertEqual(d.group.count(), 3)
        expected = resist.statistics(self.c, self.mask, self.image, 39, trials=5)
        for j in range(3):
            d.group.setCurrentIndex(j)
            summary = expected[d.group.currentData()]
            self.assertAlmostEqual(d.hist.values.mean(), summary["cd"])
            self.assertEqual(d.cells[1][-1].text(), f"{summary['ler']:.4f}")
        d.metric_box.setCurrentIndex(2)
        self.assertGreater(np.ptp(d.hist.values), 0)
        self.assertFalse(d.grab().isNull())
        self.assertEqual(self.c["seed"], 71)
        np.testing.assert_array_equal(self.mask, layout.raster(self.c))
        np.testing.assert_array_equal(self.image, self.mask*.86)
        d.count.setValue(1)
        d.start.click()
        self.wait_done()
        self.assertEqual(d.cells[0][4].text(), "—")
        self.assertFalse(d.grab().isNull())

    def test_invalid_and_export(self):
        d = self.d
        self.image.fill(0)
        d.start.click()
        self.wait_done()
        self.assertIn("无效 5 (100.0%)", d.ratio.text())
        self.assertEqual(d.hist.values.size, 0)
        self.assertTrue(d.reason.isVisible())
        with temporary_directory() as folder:
            path = Path(folder) / "试验"
            with patch.object(ui.QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                d.export.click()
            with path.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 15)
            self.assertEqual(rows[-1]["种子"], "75")
            self.assertTrue(all(r["失效原因"] and not r["CD (nm)"] for r in rows))

    def test_empty_custom(self):
        self.d.c["pattern"] = "custom"
        self.mask.fill(0)
        self.d.start.click()
        self.wait_done()
        self.assertEqual(self.d.group.currentData(), "all")
        self.assertIn("无效 5", self.d.ratio.text())

    def test_cancel_restart_and_close(self):
        d = self.d
        d.count.setValue(10000)
        d.start.click()
        d.cancel.click()
        self.wait_done()
        self.assertIn("已取消", d.status.text())
        self.assertTrue(d.start.isEnabled())
        d.start.click()
        d.close()
        self.wait_done()
        self.assertFalse(d.isVisible())

    def test_error_and_modal(self):
        self.d.c["seed"] = -1
        self.d.start.click()
        self.wait_done()
        self.assertIn("计算中断", self.d.status.text())
        self.assertFalse(self.d.export.isEnabled())
        QTimer.singleShot(0, lambda: self.app.activeModalWidget().reject())
        ui.show_stats(None, self.c, self.mask, self.image, 39)

    def test_intervals(self):
        mean, sd, low, high = ui._summary(np.array([1., 2., 3.]))
        np.testing.assert_allclose([mean, sd, low, high], [2, 1, -.48414, 4.48414], atol=.0001)
        np.testing.assert_allclose(ui._wilson(0, 10), [0, .27754], atol=.0001)
        np.testing.assert_allclose(ui._wilson(10, 10), [.72246, 1], atol=.0001)


if __name__ == "__main__":
    unittest.main()
