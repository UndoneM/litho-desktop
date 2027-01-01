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
        self.assertGreaterEqual(t.body.height(), t.body.heightForWidth(t.body.width()), info)
        # The spotlight is visual only. Even on the run button a click hits the overlay.
        self.assertIs(self.w.childAt(t.spot.center()), t, info)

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
