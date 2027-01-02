"""Qt 离屏更新流程。所有联网与进程启动均替换为测试桩。"""
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtWidgets as Q
from litho.ui import update_ui as ui
from litho.core import updater as u


class UpdateDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = Q.QApplication.instance() or Q.QApplication([])

    def setUp(self):
        root = self.enterContext(TemporaryDirectory())
        self.path = Path(root) / u.INSTALLER
        content = b"not executable"
        self.path.write_bytes(content)
        self.release = u.Release("v99.10", 123, len(content), hashlib.sha256(content).hexdigest())
        self.check = self.enterContext(patch.object(u, "check_latest", return_value=self.release))
        self.download = self.enterContext(patch.object(u, "download", return_value=self.path))
        self.launch = self.enterContext(patch.object(ui.C.QProcess, "startDetached", return_value=(True, 1)))
        self.parent = Q.QWidget()
        self.parent.show()
        self.addCleanup(self.cleanup_dialog)

    def cleanup_dialog(self):
        self.wait(lambda: ui.shutdown(self.parent))
        self.parent.close()
        self.parent.deleteLater()

    def wait(self, condition):
        deadline = time.monotonic() + 4
        while not condition() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.005)
        self.assertTrue(condition())

    def idle(self):
        self.wait(lambda: self.d.job is None)
        self.app.processEvents()

    def ready(self):
        self.d = ui.show(self.parent)
        self.idle()
        self.assertTrue(self.d.action.isVisible())
        self.download.assert_not_called()
        self.d.action.click()
        self.idle()
        self.assertIn("校验", self.d.status.text())
        self.assertIn(str(self.path), self.d.details.text())
        self.assertIn(self.release.sha256, self.d.details.text())
        self.launch.assert_not_called()

    def confirm(self):
        self.d.action.click()
        box = self.d.confirmation
        self.assertIn("未签名", box.text())
        self.assertEqual(box.defaultButton().text(), "取消")
        self.launch.assert_not_called()
        next(b for b in box.buttons() if box.buttonRole(b) == Q.QMessageBox.AcceptRole).click()

    def test_current_reopen_and_no_downgrade(self):
        self.check.return_value = u.Release(ui.VERSION, 1, 1, "0"*64)
        self.d = ui.show(self.parent)
        self.assertIs(self.d, ui.show(self.parent))
        self.idle()
        self.assertFalse(self.d.action.isVisible())
        self.assertIn("最新", self.d.status.text())
        self.check.assert_called_once()
        self.assertTrue(ui.shutdown(self.parent))
        self.assertFalse(self.d.isVisible())
        self.check.return_value = u.Release("v1.0", 1, 1, "0"*64)
        self.assertIs(self.d, ui.show(self.parent))
        self.idle()
        self.assertEqual(self.check.call_count, 2)
        self.assertFalse(self.d.action.isVisible())
        self.d._act()
        self.download.assert_not_called()
        self.launch.assert_not_called()

    def test_installation_notice_before_download_and_launch(self):
        self.d = ui.show(self.parent)
        self.idle()
        self.d.resize(480, self.d.minimumHeight())
        self.app.processEvents()
        notice = self.d.findChild(Q.QLabel, "notice")
        self.assertTrue(notice.isVisible())
        self.assertGreaterEqual(notice.height(), notice.heightForWidth(notice.width()))
        self.download.assert_not_called()
        self.d.action.click()
        self.idle()
        self.d.action.click()
        box = self.d.confirmation
        for text in (notice.text(), box.informativeText()):
            self.assertIn("安装版默认沿用原安装目录", text)
            self.assertIn("便携版（ZIP）需另行安装", text)
            self.assertIn("请勿选择解压目录", text)
        box.defaultButton().click()
        self.launch.assert_not_called()

    def test_cancel_and_explicit_wizard(self):
        self.ready()
        self.d.action.click()
        self.d.confirmation.defaultButton().click()
        self.assertIsNone(self.d.confirmation)
        self.assertIsNone(self.d.job)
        self.confirm()
        self.idle()
        self.launch.assert_called_once_with(str(self.path), ["/NOCLOSEAPPLICATIONS", "/NORESTART"],
                                            str(self.path.parent))
        self.assertTrue(self.parent.isVisible())
        self.assertFalse(self.d.action.isVisible())
        self.assertIn("已启动", self.d.status.text())

    def test_replaced_file_fails_before_launch(self):
        self.ready()
        self.path.write_bytes(b"x"*self.release.size)
        self.confirm()
        self.idle()
        self.launch.assert_not_called()
        self.assertIsNone(self.d.path)
        self.assertIn("SHA-256", self.d.status.text())
        self.assertEqual(self.d.action.text(), "下载安装包")

    def test_error_then_retry_and_launch_failure(self):
        self.check.side_effect = [u.UpdateError("连接失败"), self.release]
        self.d = ui.show(self.parent)
        self.idle()
        self.assertIn("连接失败", self.d.status.text())
        self.assertFalse(self.d.action.isVisible())
        self.d.retry.click()
        self.idle()
        self.download.side_effect = [OSError("磁盘已满"), self.path]
        self.d.action.click()
        self.idle()
        self.assertIn("磁盘", self.d.status.text())
        self.assertIsNone(self.d.path)
        self.d.action.click()
        self.idle()
        self.launch.return_value = (False, 0)
        self.confirm()
        self.idle()
        self.assertIn("无法启动", self.d.status.text())
        self.assertTrue(self.d.action.isEnabled())

    def test_progress_cancel_and_retry(self):
        def downloading(release, progress, cancel):
            progress(2, 5)
            while not cancel():
                time.sleep(.005)
            raise u.Cancelled()

        self.download.side_effect = downloading
        self.d = ui.show(self.parent)
        self.idle()
        self.d.action.click()
        self.wait(lambda: self.d.bar.value() == 40)
        self.assertIn("40%", self.d.status.text())
        self.assertFalse(self.d.retry.isEnabled())
        self.d.stop.click()
        self.idle()
        self.assertIn("取消", self.d.status.text())
        self.assertTrue(self.d.action.isVisible())
        self.assertTrue(self.d.retry.isEnabled())
        self.launch.assert_not_called()

    def test_shutdown_is_nonblocking_and_waits_for_worker(self):
        started, finish = threading.Event(), threading.Event()

        def checking(cancel):
            started.set()
            finish.wait(3)
            return self.release

        self.check.side_effect = checking
        self.assertTrue(ui.shutdown(self.parent))
        self.d = ui.show(self.parent)
        self.wait(started.is_set)
        try:
            self.assertFalse(ui.shutdown(self.parent))
            self.assertTrue(self.d.job.isInterruptionRequested())
            self.assertTrue(self.d.isVisible())
        finally:
            finish.set()
        self.idle()
        self.assertTrue(ui.shutdown(self.parent))
        self.assertFalse(self.d.isVisible())
        self.assertTrue(self.parent.isVisible())
        self.launch.assert_not_called()

    def test_shutdown_dismisses_confirmation(self):
        self.ready()
        self.d.action.click()
        self.assertTrue(ui.shutdown(self.parent))
        self.assertIsNone(self.d.confirmation)
        self.assertFalse(self.d.isVisible())
        self.launch.assert_not_called()

    def test_cancel_after_download_before_queued_finished(self):
        self.d = ui.show(self.parent)
        self.idle()
        self.d.action.click()
        self.assertTrue(self.d.job.wait(3000))
        self.d.stop.click()
        self.idle()
        self.assertFalse(self.path.exists())
        self.assertIsNone(self.d.path)
        self.launch.assert_not_called()

    def test_verify_keeps_digest_visible_and_cancel_stops_launch(self):
        self.ready()
        self.d.resize(480, self.d.minimumHeight())
        started = threading.Event()

        def checking(path, release, cancel):
            started.set()
            while not cancel():
                time.sleep(.005)
            raise u.Cancelled()

        with patch.object(u, "open_verified", side_effect=checking):
            self.confirm()
            self.wait(started.is_set)
            self.app.processEvents()
            details = self.d.details
            self.assertTrue(details.isVisible())
            self.assertGreaterEqual(details.height(), details.heightForWidth(details.width()))
            self.d.stop.click()
            self.idle()
            self.launch.assert_not_called()

    def test_close_after_verification_before_queued_finished(self):
        self.ready()
        self.confirm()
        job = self.d.job
        self.assertTrue(job.wait(3000))
        self.assertFalse(job.result.closed)
        self.d.close()
        self.idle()
        self.assertTrue(job.result.closed)
        self.assertFalse(self.d.isVisible())
        self.launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
