"""V1.87 主窗口文件并发回归。运行 python -B -m unittest -v tests.ui.test_main_io187。"""
import json
import os
from pathlib import Path
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from tests._paths import temporary_directory
import litho.core.desktop_io as desktop_io
import main
import litho.ui.scanning.scan_ui as scan_ui


class MainIO187(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = main.W.QApplication.instance() or main.W.QApplication([])

    def setUp(self):
        tmp = temporary_directory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "配置.json"
        self.errors = []
        self.releases = []
        self.w = main.Window()
        self.addCleanup(self.cleanup_window)
        self.w.error = self.errors.append
        self.w.setAttribute(main.Qt.WA_DontShowOnScreen)
        self.w.show()
        self.app.processEvents()

    def spin(self, condition, timeout=10):
        deadline = time.monotonic() + timeout
        while not condition():
            self.app.processEvents()
            if time.monotonic() >= deadline:
                self.fail(f"等待后台任务超时，错误记录 {self.errors}")
            time.sleep(.002)
        self.app.processEvents()

    def cleanup_window(self):
        # 断言失败时也要先释放工作线程，再销毁 Qt 父对象和临时目录。
        for release in self.releases:
            release.set()
        w = self.w
        self.spin(lambda: w.file_task is None and not w.scan_busy() and w.browser.job is None)
        w.close()
        w.deleteLater()
        self.app.processEvents()
        self.assertEqual(self.errors, [])

    def pause(self, operation):
        """仅暂停工作函数入口，保留真实 QThread、信号连接和完成处理。"""
        entered, release = threading.Event(), threading.Event()
        self.releases.append(release)

        def blocked(*args, **kwargs):
            entered.set()
            if not release.wait(15):
                raise TimeoutError("测试未释放工作线程")
            return operation(*args, **kwargs)

        return blocked, entered, release

    def begin_save(self):
        blocked, entered, release = self.pause(desktop_io.save_config)
        with patch.object(desktop_io, "save_config", blocked), patch.object(
                main.W.QFileDialog, "getSaveFileName", return_value=(str(self.path), "")):
            self.w.save()
        self.spin(entered.is_set)
        return release

    def begin_export(self):
        w = self.w
        c = dict(main.config.defaults(), n=128, source="point", focus=0., focus_steps=3,
                 focus_span=40., dose_mode="range", dose_min=30., dose_max=50., dose_steps=3)
        w.settings.load(c)
        w.present(main.calculate(c, "process", lambda *_: None, lambda: False))
        w.pick(0, 0)
        self.app.processEvents()
        blocked, entered, release = self.pause(desktop_io.export_results)
        with patch.object(desktop_io, "export_results", blocked), patch.object(
                main.W.QFileDialog, "getExistingDirectory", return_value=str(self.folder)):
            w.export()
        self.spin(entered.is_set)
        return release

    def test_web_layout_inherits_live_scan_settings(self):
        w = self.w
        w.nav.setCurrentIndex(2)
        w.scanTabs.setCurrentIndex(1)
        w.wafer.step.setValue(7.625)
        rects = [[0, 0, 10, 20]]
        self.path.write_text(json.dumps(dict(size114=256, rects=rects)), encoding="utf8")
        with patch.object(main.W.QFileDialog, "getOpenFileName", return_value=(str(self.path), "")):
            w.open()
        self.spin(lambda: w.file_task is None)
        self.assertEqual(w.mode, 2)
        current = w.settings.get()
        self.assertEqual(current["pattern"], "custom")
        self.assertEqual(current["layout"], rects)
        self.assertEqual(current["scan12c"]["focus_step"], 7.625)
        self.assertEqual(w.wafer.step.value(), 7.625)

    def test_edit_during_save_preserves_snapshot_and_warns(self):
        w = self.w
        w.settings.items["dose"].setValue(40.)
        release = self.begin_save()
        self.assertTrue(w.settings.items["dose"].isEnabled())
        w.settings.items["dose"].setValue(51.)
        release.set()
        self.spin(lambda: w.file_task is None)
        self.assertEqual(json.loads(self.path.read_bytes())["dose"], 40.)
        self.assertEqual(w.settings.get()["dose"], 51.)
        self.assertIn("当前修改尚未保存", w.status.text())

    def test_export_does_not_replace_other_page_status(self):
        w = self.w
        release = self.begin_export()
        w.nav.setCurrentIndex(1)
        self.app.processEvents()
        self.assertEqual(w.mode, 1)
        status = w.status.text()
        release.set()
        self.spin(lambda: w.file_task is None)
        self.assertEqual(len(list(self.folder.glob("Litho_*/summary.json"))), 1)
        self.assertEqual(w.mode, 1)
        self.assertEqual(w.status.text(), status)

    def test_export_keeps_selected_focus_dose_and_development(self):
        w = self.w
        release = self.begin_export()
        original = (w.current_focus, w.current_dose)
        self.assertEqual(original, (-40., 30.))
        dev = {k: np.array(v, copy=True) for k, v in w.dev.items()}
        w.pick(2, 2)
        self.assertEqual((w.current_focus, w.current_dose), (40., 50.))
        self.assertFalse(np.array_equal(dev["resist"], w.dev["resist"]))
        release.set()
        self.spin(lambda: w.file_task is None)
        out, = self.folder.glob("Litho_*")
        summary = json.loads((out / "summary.json").read_bytes())
        self.assertEqual((summary["selected_focus_nm"], summary["selected_dose"]), original)
        with np.load(out / "arrays.npz", allow_pickle=False) as arrays:
            self.assertEqual((arrays["selected_nm"].item(), arrays["selected_dose"].item()), original)
            for key, expected in dev.items():
                actual = arrays[key]
                self.assertEqual(actual.dtype, expected.dtype, key)
                np.testing.assert_array_equal(actual, expected, err_msg=key)
        self.assertEqual((w.current_focus, w.current_dose), (40., 50.))

    def check_close(self, file_first):
        w = self.w
        self.path.write_bytes(b"existing")
        release_file = self.begin_save()
        w.nav.setCurrentIndex(2)

        def cancel_plan(*args, **kwargs):
            raise InterruptedError()

        blocked, entered, release_plan = self.pause(cancel_plan)
        with patch.object(scan_ui, "_plan", blocked):
            w.plan.start()
            self.spin(entered.is_set)
            w.close()
            self.app.processEvents()
            self.assertTrue(w.file_task.stop.is_set())
            self.assertTrue(w.plan.job.stop.is_set())
            if file_first:
                release_file.set()
                self.spin(lambda: w.file_task is None)
                self.assertTrue(w.isVisible())
                release_plan.set()
            else:
                release_plan.set()
                self.spin(lambda: not w.scan_busy())
                self.assertTrue(w.isVisible())
                release_file.set()
            self.spin(lambda: not w.isVisible() and w.file_task is None and not w.scan_busy())
        self.assertEqual(self.path.read_bytes(), b"existing")
        self.assertEqual(list(self.folder.iterdir()), [self.path])

    def test_close_while_saving_and_planning_file_finishes_first(self):
        self.check_close(file_first=True)

    def test_close_while_saving_and_planning_plan_finishes_first(self):
        self.check_close(file_first=False)


if __name__ == "__main__":
    unittest.main()
