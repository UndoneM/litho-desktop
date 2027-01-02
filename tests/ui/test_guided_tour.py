"""Exercise the walkthrough against actual Qt windows, without starting a simulation."""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import main
from PySide6 import QtCore as C, QtWidgets as W
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest


class GuidedTourTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        w = self.w = main.Window()
        self.addCleanup(C.QCoreApplication.sendPostedEvents, None, C.QEvent.DeferredDelete)
        self.addCleanup(w.deleteLater)
        self.addCleanup(w.close)
        if self.app.platformName() != "offscreen":
            w.setAttribute(Qt.WA_DontShowOnScreen)
        w.resize(1030, 660)
        w.show()
        w._scan_timer.stop()
        self.settle()

    def settle(self):
        for _ in range(4):
            self.app.processEvents()

    def start(self, mode):
        w = self.w
        w.nav.setCurrentIndex(mode)
        self.settle()
        self.assertIsNone(w.tour)
        QTest.mouseClick(w.tour_btn, Qt.LeftButton)
        self.settle()
        t = w.tour
        self.assertTrue(t.isVisible())
        self.assertEqual(t.index, 0)
        self.assertFalse(t.prev.isEnabled())
        self.assertFalse(t.auto_timer.isActive())
        self.assertIn(w.nav.tabText(mode), t.section.text())
        return t

    def check_spot(self, t):
        self.settle()
        info = (t.topic, t.index, t.heading.text(), t.spot, t.card.geometry())
        self.assertTrue(t.target.isVisible(), info)
        self.assertTrue(t.spot.contains(t.target.mapTo(self.w, t.target.rect().center())), info)
        self.assertFalse(t.spot.intersects(t.card.geometry()), info)
        self.assertTrue(self.w.rect().contains(t.card.geometry()), info)
        for label in (t.heading, t.body):
            self.assertGreaterEqual(label.height(), label.heightForWidth(label.width()), info)
        # The spotlight is visual only. Even on the run button a click hits the overlay.
        self.assertIs(self.w.childAt(t.spot.center()), t, info)

    def walk(self, mode):
        """Walk real widgets, including inactive tabs. Click through the visual hole."""
        w = self.w
        t = self.start(mode)
        steps = {}
        for index, (title, body, target) in enumerate(t.steps):
            t.go(index)
            self.check_spot(t)
            self.assertIs(t.target, target, title)
            self.assertEqual(t.body.text(), body)
            self.assertEqual(t.card.accessibleDescription(), body)
            QTest.mouseClick(t, Qt.LeftButton, pos=t.spot.center())
            self.assertEqual(t.index, index)
            steps.setdefault(target, []).append(title + body)
        self.assertIs(t.target, w.update_btn)
        self.assertIn('不会联网', t.body.text())
        QTest.keyClick(t.next, Qt.Key_Escape)
        self.settle()
        self.assertIsNone(w.tour)
        return {widget: ''.join(lines) for widget, lines in steps.items()}

    def test_empty_pages_explain_conditional_controls_without_running(self):
        w = self.w
        with (patch.object(main.Worker, 'start') as solve,
              patch.object(main.pupil_energy, 'source_preview') as preview,
              patch.object(main.update_ui, 'show') as update,
              patch.object(w, 'editor') as editor,
              patch('litho.ui.scanning.scan_ui.Job.start') as plan,
              patch('litho.ui.scanning.wafer_ui.Exposure.start') as expose):
            for mode in (0, 1):
                steps = self.walk(mode)
                self.assertIn('当前快照精算', steps[w.pupil_preview])
                for btn in (w.rcwa_btn, w.pupil_btn, w.drift_btn, w.budget_btn):
                    self.assertNotIn(btn, steps)
                    self.assertTrue(btn.isHidden())
                for term in ('瞳面能量', '光学虚化', '穿焦漂移', 'RCWA 判定', '光强权重',
                             '收敛检查', '两个固定阶数', 'RCWA 增阶复核'):
                    self.assertIn(term, ''.join(steps.values()))
                self.assertTrue(w.tabs.isHidden())
                self.assertIsNone(w.record)
            steps = self.walk(2)
            for term in ('成像 ETC', 'MA', 'MSD', '至少一项', '计量诊断', '固定剂量'):
                self.assertIn(term, ''.join(steps.values()))
            for action in (solve, preview, update, editor, plan, expose):
                action.assert_not_called()
        self.assertIsNone(w.wafer.data)
        self.assertIsNone(w.plan.result)

    def present_sample(self, kind, *, adaptive=True):
        # Prepare the small CPU fixture explicitly, before opening the guide.
        c = dict(main.precision.benchmark(), compute_backend='cpu', rcwa_order=3,
                 rcwa_adaptive=adaptive, focus_steps=3, dose_mode='fixed',
                 opc_on=False, sraf_on=False)
        self.w.settings.load(c)
        record = main.calculate(c, kind, lambda *_: None, lambda: False)
        self.w.present(record)
        self.settle()
        return record

    def test_actual_exposure_and_partial_or_stale_results(self):
        w = self.w
        rec = self.present_sample('process')
        w.tabs.setCurrentIndex(1)
        w.pick(0, 0)
        self.settle()
        scroll = w.tabs.widget(1).verticalScrollBar()
        scroll.setValue(scroll.maximum())
        before = w.displayed, w.tabs.currentIndex(), scroll.value(), w._revision
        with patch.object(main.Worker, 'start') as solve, patch.object(main.update_ui, 'show') as update:
            steps = self.walk(0)
            solve.assert_not_called()
            update.assert_not_called()
        self.assertIn('首焦面', steps[w.pupil_btn])
        self.assertIn('逐点衍射复算', steps[w.budget_btn])
        self.assertIn('重心', steps[w.drift_btn])
        self.assertIn(rec['result']['rcwa_convergence']['headline'], steps[w.rcwa_btn])
        self.assertIn('连续两次', steps[w.rcwa_btn])
        self.assertIn('工艺窗口', steps[w.analysis.tabs])
        self.assertEqual((w.displayed, w.tabs.currentIndex(), scroll.value(), w._revision), before)
        self.assertIs(w.record, rec)
        self.assertFalse(w.stale)

        w.settings.items['dose'].setValue(42)
        w.pupil_btn.hide()
        w.rcwa_btn.hide()
        steps = self.walk(0)
        self.assertIn('上次计算', steps[w.view.direction])
        self.assertNotIn(w.pupil_btn, steps)
        self.assertNotIn(w.rcwa_btn, steps)
        self.assertTrue(w.stale)
        self.assertTrue(w.rcwa_btn.isHidden())
        self.assertTrue(w.pupil_btn.isHidden())
        single = self.present_sample('single', adaptive=False)
        steps = self.walk(0)
        self.assertIn('固定阶', steps[w.rcwa_btn])
        self.assertIn('未检查', steps[w.rcwa_btn])
        self.assertIn('穿焦漂移', steps[w.run])
        self.assertNotIn(w.drift_btn, steps)
        self.assertNotIn(w.analysis.tabs, steps)
        self.assertFalse(w.tabs.isTabEnabled(1))
        self.assertIs(w.record, single)

    def test_optimization_comparison_and_scroll_are_restored(self):
        w = self.w
        w.nav.setCurrentIndex(1)
        rec = self.present_sample('opt')
        w.comparison.mode.setCurrentIndex(1)
        scroll = w.tabs.widget(2).verticalScrollBar()
        scroll.setValue(scroll.maximum())
        old = scroll.value()
        w.tabs.setCurrentIndex(0)
        self.settle()
        image_scroll = w.tabs.widget(0).verticalScrollBar()
        image_scroll.setValue(image_scroll.maximum())
        image_position = image_scroll.value()
        with patch.object(w, 'check_mask_rules') as check, patch.object(w, 'edit_result') as edit:
            steps = self.walk(1)
            check.assert_not_called()
            edit.assert_not_called()
        self.assertIn('显影偏差', steps[w.comparison.mode])
        self.assertIn('逐轮明细', steps[w.comparison.details])
        self.assertIn('原目标', steps[w.use])
        self.assertIn('保留', steps[w.light_only])
        self.assertIn('瞳面能量', steps[w.pupil_btn])
        self.assertEqual(w.comparison.mode.currentIndex(), 1)
        self.assertEqual(w.tabs.currentIndex(), 0)
        self.assertEqual(scroll.value(), old)
        self.assertEqual(image_scroll.value(), image_position)
        self.assertTrue(w.browse.isVisible())
        self.assertIs(w.record, rec)
        self.assertFalse(w.stale)

    def test_wafer_map_history_and_expanded_mirrors(self):
        from litho.ui.scanning import wafer_ui
        w = self.w
        w.settings.load(dict(main.precision.engineering_example(), n=128, source='point',
                             compute_backend='cpu', scan12c=dict(extent='single', scheme='1',
                                                                surface='flat', samples=3)))
        w.nav.setCurrentIndex(2)
        w.scanTabs.setCurrentIndex(1)
        wafer, plan = w.wafer, w.plan
        cfg = wafer.map_config = wafer.config()
        wafer.map_inputs = wafer_ui._exposure_inputs(cfg, wafer_ui.scan.options(cfg), wafer.step.value())
        data = wafer_ui.calculate(cfg, lambda *_: None, lambda: False)
        wafer.show_result(data)
        wafer.settings_changed()
        self.settle()
        point = wafer.detail.index
        with patch.object(plan, 'settings_changed') as validate, patch.object(w, 'capture_scan') as sync:
            steps = self.walk(2)
            self.assertIn(wafer.exact, steps)
            self.assertNotIn(wafer.history_exact, steps)
            validate.assert_not_called()
            sync.assert_not_called()
        plan.scheme.setCurrentIndex(2)
        w.sync_scan(1)
        self.assertTrue(wafer.history_actions)
        steps = self.walk(2)
        self.assertIn('历史方案', steps[wafer.history_exact])
        self.assertNotIn(wafer.exact, steps)
        self.assertEqual(wafer.detail.index, point)
        self.assertIs(wafer.data, data)
        self.assertEqual(w.scanTabs.currentIndex(), 1)
        w.scanTabs.setCurrentIndex(0)
        plan.tabs.setCurrentIndex(5)
        plan.mirror_view.setCurrentIndex(1)
        plan._expand_mirrors(True)
        self.settle()
        steps = self.walk(2)
        self.assertIn('恢复布局', steps[plan.mirror_wide])
        self.assertTrue(plan.mirror_wide.isChecked())
        self.assertTrue(plan.settings.isHidden())
        self.assertEqual(plan.tabs.currentIndex(), 5)
        self.assertEqual(plan.mirror_view.currentIndex(), 1)
        self.assertIs(wafer.data, data)

    def test_escape_resumes_mirror_playback_and_preserves_position(self):
        from litho.ui.scanning import scan_ui
        w = self.w
        w.nav.setCurrentIndex(2)
        plan = w.plan
        extent = plan.inputs['extent']
        extent.setCurrentIndex(extent.findData('single'))
        plan.scheme.setCurrentIndex(3)
        plan._show_plan(*scan_ui._plan(plan.config()))
        plan.tabs.setCurrentIndex(5)
        plan.mirror_view.setCurrentIndex(1)
        plan.redraw.stop()
        plan.draw()
        self.settle()
        player = plan.mirror_player
        player.timer.setInterval(60000)
        player.toggle()
        self.assertTrue(player.timer.isActive())
        before = player.ms
        t = self.start(2)
        self.assertFalse(player.timer.isActive())
        t.go(next(i for i, step in enumerate(t.steps) if step[-1] is w.wafer.step))
        self.check_spot(t)
        QTest.keyClick(t.next, Qt.Key_Escape)
        self.settle()
        self.assertEqual(w.scanTabs.currentIndex(), 0)
        self.assertEqual(player.ms, before)
        self.assertTrue(player.timer.isActive())
        player.pause()

    def test_report_hidden_during_tour_and_focus_restore(self):
        w = self.w
        self.present_sample('process')
        w.activateWindow()
        w.pupil_preview.setFocus()
        self.settle()
        t = self.start(0)
        t.go(next(i for i, step in enumerate(t.steps) if step[-1] is w.rcwa_btn))
        self.check_spot(t)
        w.rcwa_btn.hide()
        self.check_spot(t)
        self.assertIs(t.target, w.once)
        t.auto.click()
        t.close()
        self.assertIsNone(w.tour)
        self.assertFalse(t.auto_timer.isActive())
        self.settle()
        self.assertIs(w.focusWidget(), w.pupil_preview)
        self.assertTrue(w.rcwa_btn.isHidden())

    def test_toolbar_and_distinct_walkthroughs(self):
        w = self.w
        bar = w.tour_btn.parentWidget().layout()
        prev = bar.itemAt(bar.indexOf(w.tour_btn)-1).widget()
        self.assertEqual(prev.text(), '使用说明')
        self.assertFalse(w.tour_btn.icon().isNull())
        first = set()
        with patch.object(w, 'start') as run, patch('litho.scanning.scan.run') as plan:
            for i in range(3):
                t = self.start(i)
                first.add(t.heading.text())
                for j in range(len(t.steps)):
                    self.assertEqual(t.index, j)
                    self.check_spot(t)
                    if j == len(t.steps)-1:
                        self.assertEqual(t.next.text(), '完成')
                    QTest.mouseClick(t.next, Qt.LeftButton)
                self.assertIsNone(w.tour)
                self.assertEqual(w.nav.currentIndex(), i)
            run.assert_not_called()
            plan.assert_not_called()
        self.assertEqual(len(first), 3)
        self.assertIsNone(w.record)
        self.assertIsNone(w.plan._canvas)
        self.assertIsNone(w.wafer.data)

    def test_keyboard_timer_resize_exit_and_reentry(self):
        w = self.w
        t = self.start(1)
        QTest.keyClick(t.next, Qt.Key_Right)
        self.assertEqual(t.index, 1)
        QTest.keyClick(t.next, Qt.Key_Left)
        self.assertEqual(t.index, 0)
        w.resize(1460, 925)
        self.check_spot(t)
        t.auto.click()
        self.assertTrue(t.auto_timer.isActive())
        t.auto_timer.start(1)
        QTest.qWait(40)
        self.assertEqual(t.index, 1)
        self.assertTrue(t.auto_timer.isActive())
        t.auto.click()
        self.assertFalse(t.auto_timer.isActive())
        t.auto.click()
        QTest.keyClick(t.auto, Qt.Key_Escape)
        self.assertIsNone(w.tour)
        self.assertFalse(t.auto_timer.isActive())
        self.assertFalse(t.isVisible())
        t = self.start(1)
        t.go(len(t.steps)-2)
        t.auto.click()
        t.advance()
        self.assertFalse(t.auto_timer.isActive())
        self.assertTrue(t.isVisible())
        QTest.mouseClick(t.leave, Qt.LeftButton)
        self.assertIsNone(w.tour)

    def test_configuration_and_custom_scroll_restored(self):
        w = self.w
        form = w.settings
        form.items['cd'].setValue(23)
        form.items['source'].setCurrentIndex(0)
        for i, (fold, _) in enumerate(form.sections):
            fold.setChecked(i in (3, 4, 5))
        self.settle()
        scroll = form.verticalScrollBar()
        scroll.setValue(scroll.maximum())
        state = lambda: (scroll.value(), [b.isChecked() for b, _ in form.sections], w._revision, form.get())
        before = state()
        t = self.start(0)
        for j in range(len(t.steps)):
            t.go(j)
            self.check_spot(t)
        t.leave.click()
        self.settle()
        self.assertEqual(state(), before)

    def test_scan_preview_never_syncs_or_discards_user_data(self):
        w = self.w
        w.nav.setCurrentIndex(2)
        w.plan.settings.setCurrentIndex(2)
        w.plan.inputs['speed'].setValue(326.)
        w.wafer.step.setValue(.75)
        w.plan.tabs.setCurrentIndex(2)
        self.settle()
        for start in (0, 1):
            w.scanTabs.setCurrentIndex(start)
            self.settle()
            before = w.settings.get()
            old_base = w.wafer.base
            with patch.object(w, 'capture_scan') as capture, patch.object(w.wafer, 'settings_changed') as refresh:
                t = self.start(2)
                for j in range(len(t.steps)):
                    t.go(j)
                    self.check_spot(t)
                self.assertEqual(w.scanTabs.currentIndex(), 1)
                t.go(1)
                self.assertEqual(w.scanTabs.currentIndex(), 0)
                t.finish()
                self.settle()
                capture.assert_not_called()
                refresh.assert_not_called()
            self.assertEqual(w.scanTabs.currentIndex(), start)
            self.assertEqual(w.plan.settings.currentIndex(), 2)
            self.assertEqual(w.plan.tabs.currentIndex(), 2)
            self.assertEqual(w.settings.get(), before)
            self.assertIs(w.wafer.base, old_base)
            self.assertEqual(w.plan.inputs['speed'].value(), 326.)
            self.assertEqual(w.wafer.step.value(), .75)

    def test_pending_scanner_input_does_not_discard_plan(self):
        w = self.w
        w.nav.setCurrentIndex(2)
        self.settle()
        w.activateWindow()
        speed = w.plan.inputs['speed']
        speed.setValue(340)
        saved = w.plan.result = object()
        speed.setFocus()
        self.settle()
        speed.selectAll()
        QTest.keyClicks(speed, '345')
        self.assertEqual(speed.value(), 340)
        with patch.object(W.QToolTip, 'showText') as notice:
            QTest.mouseClick(w.tour_btn, Qt.LeftButton)
            self.settle()
            self.assertIsNone(w.tour)
            self.assertIs(w.plan.result, saved)
            self.assertEqual(speed.value(), 340)
            self.assertEqual(speed.cleanText(), '345')
            notice.assert_called_once()
        QTest.keyClick(speed, Qt.Key_Return)
        self.assertEqual(speed.value(), 345)
        self.assertIsNone(w.plan.result)
        self.start(2).finish()

    def test_late_scroll_and_replacing_scan_pages(self):
        w = self.w
        sb = w.settings.verticalScrollBar()
        sb.setValue(140)
        old = sb.value()
        w.settings.expand(4)
        w.tour_btn.click()
        w.tour.finish()
        QTest.qWait(65)
        self.assertEqual(sb.value(), old)
        t = self.start(2)
        t.go(len(t.steps)-1)
        w.reset_scan()
        self.settle()
        self.assertIsNone(w.tour)
        self.start(2).finish()

    def test_dock_changes_and_focus_stays_in_guide(self):
        w = self.w
        w.activateWindow()
        t = self.start(0)
        t.go(next(i for i, step in enumerate(t.steps) if step[-1] is w.once))
        w.dock.show()
        self.check_spot(t)
        w.dock.hide()
        self.check_spot(t)
        t.go(len(t.steps)-2)
        t.auto.setFocus()
        t.auto.click()
        t.auto_timer.start(1)
        QTest.qWait(40)
        self.assertIs(w.focusWidget(), t.next)
        self.assertFalse(t.auto_timer.isActive())
        QTest.keyClick(t.next, Qt.Key_Tab)
        self.assertIs(w.focusWidget(), t.leave)
        QTest.keyClick(t.leave, Qt.Key_Escape)
        self.assertIsNone(w.tour)

    def test_results_unchanged_and_busy_guards(self):
        w = self.w
        record = main.calculate(dict(main.config.defaults(), n=128, source='point'),
                                'single', lambda *_: None, lambda: False)
        w.present(record)
        self.settle()
        t = self.start(0)
        t.go(4)
        t.leave.click()
        self.assertIs(w.record, record)
        self.assertFalse(w.stale)
        w.enable(False)
        self.assertFalse(w.tour_btn.isEnabled())
        w.enable(True)
        with patch.object(w, 'scan_busy', return_value=True), patch.object(W.QToolTip, 'showText'):
            w.start_tour()
            self.assertIsNone(w.tour)
        t = self.start(0)
        t.auto.click()
        w.close()
        self.assertIsNone(w.tour)
        self.assertFalse(t.auto_timer.isActive())


if __name__ == '__main__':
    unittest.main()
