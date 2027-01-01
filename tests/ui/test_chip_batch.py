"""运行 python -B -m unittest tests.ui.test_chip_batch。"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import gdstk
from PySide6 import QtCore as C, QtGui as G, QtWidgets as Q
from PySide6.QtTest import QTest

from litho.core import config
from litho.ui import chip_batch as ui


def _sample(path):
    lib = gdstk.Library(unit=1e-9, precision=1e-10)
    child = lib.new_cell("UNIT")
    child.add(gdstk.rectangle((-200, -100), (200, 100), layer=2, datatype=3))
    top = lib.new_cell("DIE")
    top.add(gdstk.Reference(child, columns=2, rows=1, spacing=(800, 0)))
    top.add(gdstk.rectangle((0, 0), (1800, 900), layer=7))
    lib.write_gds(path)


def _waiting_worker(pipe, stop, action, params):
    with pipe:
        pipe.send(("progress", (.37, "正在计算分块 3")))
        if stop.wait(10):
            pipe.send(("cancel", None))
        else:
            pipe.send(("error", "未收到取消请求"))


class ChipBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = Q.QApplication.instance() or Q.QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "掩模.gds"
        _sample(self.path)
        self.cfg = dict(config.defaults(), mag=4., n=128, source="point", scan_on=False)
        self.d = ui.ChipBatchDialog(None, self.cfg)
        self.addCleanup(self.cleanup_dialog)
        self.d.show()
        self.app.processEvents()

    def cleanup_dialog(self):
        self.d.close()
        self.wait_idle()
        self.d.deleteLater()

    def wait_until(self, predicate):
        deadline = time.monotonic() + 25
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.01)
        self.assertTrue(predicate(), self.d.log.toPlainText())

    def wait_idle(self):
        self.wait_until(lambda: self.d.job is None)

    def test_catalog_and_wafer_dimensions(self):
        d = self.d
        _sample(self.root / "备用.GDSII")
        (self.root / "ignore.txt").touch()
        with patch.object(Q.QFileDialog, "getExistingDirectory", return_value=str(self.root)):
            d._choose_directory()
        self.assertFalse(d.inputs.isEnabled())
        self.wait_idle()
        self.assertEqual(d.gds.count(), 2)
        self.assertAlmostEqual(d.extent[0], 500.)
        self.assertAlmostEqual(d.extent[1], 250.)
        d.layer.setText("2/3")
        self.assertIsNone(d.extent)
        d.inspect()
        self.wait_idle()
        self.assertAlmostEqual(d.extent[0], 300.)
        self.assertAlmostEqual(d.extent[1], 50.)
        d.core.setValue(125.)
        self.assertIn("3 × 1 = 3", d.estimate.text())
        self.assertIn("255.952 nm", d.estimate.text())
        self.assertIn("130 KiB", d.estimate.text())
        d.halo.setValue(0)
        self.assertIn("边界误差", d.warning.text())
        d.gds.setEditText("different.gds")
        self.assertIsNone(d.extent)

    def test_large_layout_is_estimate_only(self):
        d = self.d
        d.extent = 100_000_000., 100_000_000.
        d._estimate()
        self.assertIn("38,147,167,969", d.estimate.text())
        self.assertIn("PiB", d.estimate.text())
        n = 195313
        d.tiles.data = dict(total=n*n, nx=n, core_nm=512, bounds_nm=(0, 0, *d.extent))
        d.tiles.show_page(0)
        self.assertEqual(d.tiles.table.rowCount(), 100)
        d.tiles.first.setText(str(n*n-1))
        d.tiles.locate()
        self.assertEqual(d.tiles.table.rowCount(), 1)
        self.assertIn("100,000,000", d.tiles.table.item(0, 2).text())
        d.core.setValue(8192)
        self.assertIn("4096", d.warning.text())
        self.assertIsNone(d.job)

    def test_controls_snapshot_and_existing_directory(self):
        d = self.d
        self.assertFalse(d.prepare_btn.isEnabled())
        d.folder.setText(str(self.root))
        self.assertTrue(d.work_btn.isEnabled())
        self.assertTrue(d.merge_btn.isEnabled())
        self.assertFalse(d.prepare_btn.isEnabled())
        d.gds.setEditText(str(self.path))
        d.top.setText(" DIE ")
        d.layer.setText("2 / 3")
        self.cfg["coeff"][0] = 12
        with patch.object(d, "_start") as start:
            d.prepare_btn.click()
            start.assert_called_once_with("prepare", gds=str(self.path), folder=str(self.root),
                                          config=d.cfg, core_nm=512., halo_nm=64.,
                                          layer=(2, 3), top="DIE")
            self.assertEqual(d.cfg["coeff"][0], 0.)
            d.work_btn.click()
            start.assert_called_with("work", folder=str(self.root))
            d.merge_btn.click()
            start.assert_called_with("merge", folder=str(self.root))
        d.layer.setText("65536/0")
        d.prepare_btn.click()
        self.assertIn("65535", d.status.text())
        self.assertIsNone(d.job)

    def test_async_error_then_retry(self):
        d = self.d
        d.gds.setEditText(str(self.path))
        d.layer.setText("44/0")
        d.inspect()
        self.wait_idle()
        self.assertIn("没有所选图形", d.log.toPlainText())
        self.assertTrue(d.inputs.isEnabled())
        d.layer.clear()
        d.inspect()
        self.wait_idle()
        self.assertEqual(d.progress.value(), 100)
        self.assertIsNotNone(d.extent)

    def test_cancel_and_close_wait_for_worker(self):
        d = self.d
        d.folder.setText(str(self.root))
        with patch.object(ui, "_run", _waiting_worker):
            for close in (False, True):
                d.work_btn.click()
                self.wait_until(lambda: d.progress.value() == 37)
                self.assertFalse(d.merge_btn.isEnabled())
                self.assertIn("分块 3", d.status.text())
                if close:
                    QTest.keyClick(d, C.Qt.Key_Escape)
                    self.assertTrue(d.isVisible())
                else:
                    d.cancel_btn.click()
                self.assertFalse(d.cancel_btn.isEnabled())
                self.wait_idle()
                self.assertEqual(d.isVisible(), not close)
                self.assertIn("已取消", d.log.toPlainText())

    def test_real_batch_and_incomplete_merge(self):
        d = self.d
        d.gds.setEditText(str(self.path))
        d.folder.setText(str(self.root / "共享"))
        d.layer.setText("2")
        d.core.setValue(128)
        d.halo.setValue(32)
        d.prepare_btn.click()
        self.wait_idle()
        self.assertIn("3 × 1 = 3", d.summary.text(), d.log.toPlainText())
        self.assertIs(d.tabs.currentWidget(), d.tiles)
        self.assertEqual(d.tiles.table.rowCount(), 3)
        self.assertEqual(d.tiles.table.item(2, 2).text(), "206 … 250")
        d.gds.clearEditText()
        d.merge_btn.click()
        self.wait_idle()
        self.assertIn("尚缺 3 块", d.status.text(), d.log.toPlainText())
        self.assertEqual(d.progress.value(), 0)
        self.assertEqual(d.tiles.table.item(0, 4).text(), "缺块")
        self.assertFalse(d.expand.isEnabled())
        d.work_btn.click()
        self.wait_idle()
        self.assertIn("本机新增 3 块", d.summary.text(), d.log.toPlainText())
        d.merge_btn.click()
        self.wait_idle()
        self.assertIn("合并完成", d.status.text(), d.log.toPlainText())
        self.assertIn("最大 EPE", d.summary.text())
        self.assertIs(d.tabs.currentWidget(), d.preview)
        self.assertEqual(d.preview.image.size(), C.QSize(150, 25))
        self.assertTrue(d.expand.isEnabled())
        self.assertEqual(d.tiles.table.item(0, 4).text(), "已核验")
        C.QTimer.singleShot(0, lambda: self.app.activeModalWidget().reject())
        d.expand.click()
        d.folder.setText(str(self.root))
        self.assertIsNone(d.preview.image)
        self.assertFalse(d.expand.isEnabled())
        self.assertFalse(d.summary.isVisible())

    def test_partial_results_are_not_complete(self):
        d = self.d
        for state, message in (("failed", "失败"), ("pending", "占用"), ("busy", "正在合并")):
            data = dict(status=state, total=4, done=2, failed=2, busy=2)
            d._show_result("merge" if state == "busy" else "work", data, G.QImage())
            self.assertIn(message, d.status.text())
            self.assertEqual(d.progress.value(), 50)
            self.assertIsNot(d.tabs.currentWidget(), d.preview)

    def test_modeless_entry_and_parent_shutdown(self):
        parent = Q.QWidget()
        parent.show()
        self.addCleanup(parent.deleteLater)
        dialog = ui.open_dialog(parent, self.cfg)
        self.assertTrue(dialog.isVisible())
        self.assertFalse(dialog.isModal())
        dialog.folder.setText(str(self.root))
        with patch.object(ui, "_run", _waiting_worker):
            dialog.work_btn.click()
            self.wait_until(lambda: dialog.progress.value() == 37)
            self.assertFalse(parent.close())
            self.assertTrue(parent.isVisible())
            self.wait_until(lambda: not parent.isVisible())
        C.QCoreApplication.sendPostedEvents(None, C.QEvent.DeferredDelete)
        self.assertNotIn(dialog, ui._windows)

    def test_overview(self):
        image = G.QImage(80, 50, G.QImage.Format_RGB32)
        image.fill(C.Qt.green)
        self.assertTrue(image.save(str(self.root / "概览.png")))
        result = {"overview": "概览.png", "blocks": 4}
        self.assertEqual(ui._overview(self.root, result).size(), image.size())
        self.assertTrue(ui._overview(self.root, {"blocks": 0}).isNull())
