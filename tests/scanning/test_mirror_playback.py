"""桌面扫描编辑器与分镜回放的离屏 Qt 集成测试。"""
import os
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionSlider, QTabWidget, QWidget

from litho.ui.scanning.mirror_playback import MirrorPlayback
from litho.ui.scanning.scan_ui import Editor


_MIRROR_TAB = 5
_OVERVIEW, _CURVES, _THREE = range(3)


def plan(scheme='4', start=1234.):
    """两场方向相反，采样间隔、时长和指令均不同，保留 scan.run 的数据单位。"""
    fields, trajectory, commands = [], [], []
    for i, offsets in enumerate(([0., 8., 30., 80., 160.], [370., 380., 396., 450.])):
        t = start + np.array(offsets)
        sign = 1 if i == 0 else -1
        y = sign * (32*(t-t[0])/(t[-1]-t[0]) - 16)
        fields.append(SimpleNamespace(start=t[0], end=t[-1], x=i*26., y=0., sign=sign,
                                      transfer=20., limited=False))
        trajectory.append(np.column_stack((t, y, np.zeros((len(t), 3)))))
        q = np.zeros((len(t), 46))
        q[:, 2] = np.array([0., .1, -.2, .15, .05])[:len(t)] + i*.25  # M1 Tz
        q[:, 29] = np.linspace(.3, -.1, len(t))                       # M6 Rz
        if scheme == '4':
            q[:, 45] = np.linspace(-.5, .75, len(t))                 # DM16
        commands.append(q if scheme in ('3', '4') else None)
    static = np.zeros(30)
    static[[2, 29]] = [.2, -.2]
    etc = SimpleNamespace(static=static) if scheme in ('2', '3', '4') else None
    valid = np.ones((2, 1, 1), dtype=bool)
    return dict(scheme=scheme, fields=fields, trajectory=trajectory, commands=commands, etc=etc,
                valid=valid, ma=np.zeros(valid.shape), msd=np.zeros(valid.shape), reference=0.,
                total=fields[-1].end, settings=dict(samples=1, sub=1), weights=np.ones(1))


class MirrorPlaybackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def player(self, result=None, component='dynamic', three=True):
        p = MirrorPlayback()
        self.addCleanup(p.deleteLater)
        self.addCleanup(p.close)
        p.resize(1180, 680)
        p.load(plan() if result is None else result, 0, component, three)
        self.app.processEvents()
        return p

    def select(self, combo, value):
        index = combo.findData(value)
        self.assertGreaterEqual(index, 0, value)
        combo.setCurrentIndex(index)

    def wait_timeout(self, timer):
        # 等待真实 Qt 事件，不直接调用 _tick 或假定一次超时恰好走一个 interval。
        self.assertTrue(timer.isActive())
        self.assertTrue(QSignalSpy(timer.timeout).wait(2500), '等待 Qt 计时器超时')

    def assert_synced(self, p):
        span = p.times[-1]-p.times[0]
        fraction = (p.ms-p.times[0])/span if span else 0.
        self.assertAlmostEqual(p.slider.value(), fraction*p.slider.maximum(), delta=.51)
        self.assertAlmostEqual(p.curves._time, p.ms)
        path = p._result['trajectory'][p.index]
        y = np.interp(p.ms, path[:, 0], path[:, 1])
        self.assertIn(f'{p.ms:.3f}', p.clock.text())
        self.assertIn(f'{y:.2f}', p.clock.text())
        expected = np.array([np.interp(p.ms, p.times, channel) for channel in p.values.T])
        if p.scene.isVisible():
            np.testing.assert_allclose(p.scene.sample, expected, atol=1e-12)
            self.assertEqual(p.scene.selected, p.mirror.currentData())
        mirror = p.mirror.currentData()
        if mirror == 0:
            rows = expected[p.axis.currentData():30:6]
        elif mirror == -1:
            rows = expected[30:]
        elif mirror == 5:
            rows = np.zeros(6)
        else:
            offset = (1, 2, 3, 4, 6).index(mirror)*6
            rows = expected[offset:offset+6]
        np.testing.assert_allclose(p.curves._current, rows, atol=1e-12)

    def test_dynamic_total_static_share_clock_and_physical_units(self):
        r = plan()
        p = self.player(r)
        ms = p.times[0]+4  # 第一段中点。Tz 行程 50 nm，Rz 行程 5 µrad。
        p.seek(ms)
        self.assert_synced(p)
        np.testing.assert_allclose(p.scene.sample[[2, 29, 45]], [2.5, 1.25, -.34375])
        p.play.click()
        self.assertTrue(p.timer.isActive())
        p.load(r, 0, 'total', True)
        self.assertTrue(p.timer.isActive())
        self.assertEqual(p.ms, ms)
        np.testing.assert_allclose(p.scene.sample[[2, 29, 45]], [12.5, .25, -.34375])
        p.load(r, 0, 'static', True)
        self.assertFalse(p.timer.isActive() or p.play.isEnabled())
        self.assertEqual(p.ms, ms)
        np.testing.assert_allclose(p.scene.sample[[2, 29, 45]], [10., -1., 0.])
        p.next.click()
        self.assertEqual(p.ms, p.times[1])
        self.assert_synced(p)
        p.load(r, 0, 'dynamic', True)
        self.assertTrue(p.play.isEnabled())
        self.assertFalse(p.timer.isActive())

    def test_no_commands_and_constant_dynamic_allow_manual_inspection(self):
        r = plan()
        r['commands'][0][:] = r['commands'][0][0]
        p = self.player(r)
        for result, component, tz in [(r, 'dynamic', 0.), (plan('2'), 'total', 10.),
                                      (plan('2'), 'dynamic', 0.), (plan('1'), 'total', 0.)]:
            with self.subTest(scheme=result['scheme'], component=component):
                p.load(result, 0, component, True)
                self.assertFalse(p.play.isEnabled())
                p.toggle()
                self.assertFalse(p.timer.isActive())
                p.slider.setValue(p.slider.maximum())
                self.assertEqual(p.ms, p.times[-1])
                self.assertEqual(p.scene.sample[2], tz)
                self.assertFalse(p.next.isEnabled())
                self.assertTrue(p.prev.isEnabled())
                self.assert_synced(p)

    def test_one_sample_shows_pose_without_play_or_step(self):
        r = plan()
        for key in ('trajectory', 'commands'):
            r[key][0] = r[key][0][1:2]
        p = self.player(r)
        self.assertFalse(p.play.isEnabled() or p.prev.isEnabled() or p.next.isEnabled())
        self.assertFalse(p.timer.isActive())
        p.seek(p.times[0]+1.)
        self.assertEqual(p.ms, r['trajectory'][0][0, 0])
        self.assertEqual(p.scene.sample[2], 5.)
        self.assert_synced(p)

    def test_replacing_plan_at_same_field_stops_clock_and_discards_old_time(self):
        p = self.player()
        p.seek(p.times[2])
        p.play.click()
        self.wait_timeout(p.timer)
        # 新旧时间范围重叠，不能仅靠把旧时刻截断到新区间来通过测试。
        replacement = plan(start=p.times[0]+1.)
        replacement['commands'][0][:, 2] += .25
        p.load(replacement, 0, 'dynamic', True)
        self.assertFalse(p.timer.isActive())
        self.assertEqual(p.ms, replacement['trajectory'][0][0, 0])
        self.assertEqual(p.scene.sample[2], 12.5)
        self.assert_synced(p)

    def test_real_timer_pause_speed_step_and_endpoint_replay(self):
        p = self.player()
        self.select(p.speed, .01)
        self.assertFalse(p.prev.isEnabled())
        p.play.click()
        self.wait_timeout(p.timer)
        self.assertGreater(p.ms, p.times[0])
        self.assertTrue(p.timer.isActive())
        self.assert_synced(p)
        p.play.click()
        self.assertFalse(p.timer.isActive())
        paused = p.ms
        QTest.qWait(2*p.timer.interval()+5)
        self.assertEqual(p.ms, paused)
        p.play.click()
        self.assertEqual(p.ms, paused)
        self.wait_timeout(p.timer)
        self.assertGreater(p.ms, paused)
        p.seek(p.times[0]+19)
        self.assertFalse(p.timer.isActive())
        p.next.click()
        self.assertEqual(p.ms, p.times[2])
        p.prev.click()
        self.assertEqual(p.ms, p.times[1])
        p.play.click()
        self.wait_timeout(p.timer)
        before = p.ms
        wall = monotonic()
        self.select(p.speed, .1)
        self.wait_timeout(p.timer)
        self.assertGreater(p.ms, before)
        self.assertLessEqual(p.ms-before, (monotonic()-wall)*100+.01)
        p.prev.click()
        self.assertFalse(p.timer.isActive())
        p.seek(p.times[-1]-.01)
        p.play.click()
        self.wait_timeout(p.timer)
        self.assertFalse(p.timer.isActive() or p.next.isEnabled())
        self.assertEqual(p.ms, p.times[-1])
        self.assert_synced(p)
        p.play.click()
        self.assertTrue(p.timer.isActive())
        self.assertEqual(p.ms, p.times[0])
        self.assert_synced(p)

    def test_real_timer_loop_wraps_in_same_field(self):
        p = self.player()
        self.select(p.speed, .01)
        p.loop.setChecked(True)
        p.seek(p.times[-1]-.01)
        p.play.click()
        self.wait_timeout(p.timer)
        self.assertTrue(p.timer.isActive())
        self.assertEqual(p.index, 0)
        self.assertTrue(p.times[0] <= p.ms < (p.times[0]+p.times[-1])/2)
        self.assert_synced(p)
        p.hide()
        self.assertFalse(p.timer.isActive())
        p.show()
        self.assertFalse(p.timer.isActive())

    def test_real_slider_drag_pauses_before_first_value_change(self):
        p = self.player()
        slider = p.slider
        slider.setValue(slider.maximum()//5)
        self.app.processEvents()
        opt = QStyleOptionSlider()
        slider.initStyleOption(opt)
        handle = slider.style().subControlRect(QStyle.CC_Slider, opt, QStyle.SC_SliderHandle, slider)
        start = handle.center()
        end = QPoint(int(.75*slider.width()), start.y())
        before = p.ms
        p.play.click()
        QTest.mousePress(slider, Qt.LeftButton, pos=start)
        self.assertTrue(slider.isSliderDown())
        self.assertFalse(p.timer.isActive())
        self.assertEqual(p.ms, before)
        QTest.mouseMove(slider, end)
        QTest.mouseRelease(slider, Qt.LeftButton, pos=end)
        self.assertFalse(slider.isSliderDown() or p.timer.isActive())
        self.assertGreater(p.ms, np.mean(p.times[[0, -1]]))
        self.assert_synced(p)

    def test_real_curve_drag_seeks_absolute_time_and_links_scene(self):
        p = self.player()
        g = p.curves._layout
        start = QPoint(round(g.left+.2*g.span), round(.5*g.step))
        end = QPoint(round(g.left+.7*g.span), round(3.5*g.step))
        spy = QSignalSpy(p.curves.seek)
        p.play.click()
        QTest.mousePress(p.curves, Qt.LeftButton, pos=start)
        self.assertFalse(p.timer.isActive())
        span = p.times[-1]-p.times[0]
        self.assertAlmostEqual(p.ms, p.times[0]+.2*span, delta=span/g.span)
        QTest.mouseMove(p.curves, end)
        QTest.mouseRelease(p.curves, Qt.LeftButton, pos=end)
        self.assertGreaterEqual(spy.count(), 2)
        self.assertAlmostEqual(p.ms, p.times[0]+.7*span, delta=span/g.span)
        self.assert_synced(p)
        QTest.mouseDClick(p.curves, Qt.LeftButton, pos=QPoint(round(g.gutter/2), round(4.5*g.step)))
        self.assertEqual(p.mirror.currentData(), 6)
        self.assertFalse(p.axis.isVisible())
        self.assert_synced(p)

    def test_mirror_selection_scale_and_dm_do_not_change_commands(self):
        p = self.player()
        p.seek(p.times[2])
        ms, values, sample = p.ms, p.values.copy(), p.scene.sample.copy()
        self.select(p.axis, 5)
        self.assert_synced(p)
        p.scene.choose.emit(5)
        self.assertEqual(p.mirror.currentData(), 5)
        self.assert_synced(p)
        self.select(p.amplify, 0.)
        self.assertEqual(p.scene.gains, (1., 1.))
        self.select(p.mirror, -1)
        self.assert_synced(p)
        self.assertEqual(len(p.curves._current), 16)
        self.assertEqual(p.ms, ms)
        np.testing.assert_array_equal(p.values, values)
        np.testing.assert_array_equal(p.scene.sample, sample)
        p.load(plan('3'), 0, 'dynamic', True)
        self.assertEqual(p.mirror.findData(-1), -1)
        self.assertEqual(p.mirror.currentData(), 0)
        self.assertTrue(p.axis.isVisible())
        self.assert_synced(p)

    def editor(self, scheme='4'):
        # 通过桌面内嵌入口和真实的重绘定时器加载规划。仅替代不参与回放的 Matplotlib 画布。
        host = QTabWidget()
        self.addCleanup(host.deleteLater)
        self.addCleanup(host.close)
        host.resize(1580, 940)
        d = Editor(host, {'scan12c': {'scheme': scheme}}, embedded=True)
        host.addTab(d, 'scan')
        host.addTab(QWidget(), 'other')
        d._canvas = QWidget(d)
        d._canvas.figure = MagicMock()
        d._canvas.draw_idle = MagicMock()
        d.tabs.setCurrentIndex(_MIRROR_TAB)
        d.mirror_view.setCurrentIndex(_CURVES)
        host.show()
        self.app.processEvents()
        d._show_plan(plan(scheme), None)
        self.wait_timeout(d.redraw)
        self.assertTrue(d.mirror_player.isVisible())
        self.assertFalse(d.canvas.isVisible())
        return host, d

    def test_editor_same_field_views_and_component_transitions(self):
        _, d = self.editor()
        p = d.mirror_player
        self.assertEqual(p.component, 'dynamic')
        self.assertFalse(p.scene.isVisible())
        p.seek(p.times[1])
        p.play.click()
        d.mirror_view.setCurrentIndex(_THREE)
        self.wait_timeout(d.redraw)
        self.assertIs(p, d.mirror_player)
        self.assertTrue(p.scene.isVisible())
        self.assertFalse(p.timer.isActive())
        self.assertEqual(p.ms, p.times[1])
        self.assert_synced(p)
        p.play.click()
        self.select(d.mirror_component, 'static')
        self.assertFalse(p.timer.isActive() or p.export.isEnabled())
        self.wait_timeout(d.redraw)
        self.assertTrue(p.export.isEnabled())
        self.assertFalse(p.timer.isActive() or p.play.isEnabled())
        self.assertEqual(p.component, 'static')
        ms = p.ms
        self.assert_synced(p)
        self.select(d.mirror_component, 'total')
        self.wait_timeout(d.redraw)
        self.assertTrue(p.play.isEnabled())
        self.assertFalse(p.timer.isActive())
        self.assertEqual(p.ms, ms)
        self.assert_synced(p)
        d.mirror_view.setCurrentIndex(_CURVES)
        self.wait_timeout(d.redraw)
        self.assertFalse(p.scene.isVisible())
        self.assertEqual(p.ms, ms)

    def test_editor_leaving_detail_or_desktop_page_pauses_without_restarting(self):
        host, d = self.editor()
        p = d.mirror_player
        p.seek(p.times[2])
        p.play.click()
        host.setCurrentIndex(1)
        self.assertFalse(p.isVisible() or p.timer.isActive())
        host.setCurrentIndex(0)
        self.assertTrue(p.isVisible())
        self.assertFalse(p.timer.isActive())
        d.mirror_wide.click()
        self.assertTrue(d.mirror_wide.isChecked())
        p.play.click()
        d.mirror_view.setCurrentIndex(_OVERVIEW)
        self.assertFalse(d.mirror_wide.isChecked())
        self.assertFalse(p.isVisible() or p.timer.isActive())
        self.wait_timeout(d.redraw)
        self.assertTrue(d.canvas.isVisible())
        self.assertFalse(d.mirror_component.isVisible())
        d.mirror_view.setCurrentIndex(_THREE)
        self.wait_timeout(d.redraw)
        self.assertTrue(p.isVisible() and p.scene.isVisible())
        self.assertFalse(p.timer.isActive())
        self.assertEqual(p.ms, p.times[2])
        p.play.click()
        d.tabs.setCurrentIndex(0)
        self.assertFalse(p.isVisible() or p.timer.isActive())
        self.assertTrue(d.canvas.isVisible())
        # 在另一页的延迟绘图触发之前切回，只有最后选择的视图应加载。
        d.tabs.setCurrentIndex(_MIRROR_TAB)
        self.wait_timeout(d.redraw)
        self.assertFalse(p.timer.isActive() or d.canvas.isVisible())
        self.assertTrue(p.isVisible())
        self.assert_synced(p)

    def test_editor_field_change_pauses_immediately_and_rebases_absolute_time(self):
        _, d = self.editor()
        p = d.mirror_player
        d.mirror_view.setCurrentIndex(_THREE)
        self.wait_timeout(d.redraw)
        p.seek(p.times[2])
        p.play.click()
        self.assertTrue(p.export.isEnabled())
        d.field.setValue(2)
        # 场号已经改变、旧曲线还在屏幕上时，不能导出上一场。
        self.assertFalse(p.timer.isActive() or p.export.isEnabled())
        self.wait_timeout(d.redraw)
        self.assertTrue(p.export.isEnabled())
        self.assertEqual(p.index, 1)
        self.assertEqual(p.ms, d.result['fields'][1].start)
        self.assertEqual(p.slider.value(), p.slider.minimum())
        self.assertEqual(p.scene.sample[2], 12.5)
        self.assert_synced(p)
        p.play.click()
        d._busy(True)
        self.assertFalse(p.timer.isActive())
        d._busy(False)
        self.assertFalse(p.timer.isActive())
        d.field.setValue(1)
        self.wait_timeout(d.redraw)
        self.assertEqual(p.index, 0)
        self.assertEqual(p.ms, d.result['fields'][0].start)
        self.assert_synced(p)

    def test_editor_invalidation_cancels_pending_draw_and_clears_playback(self):
        _, d = self.editor()
        p = d.mirror_player
        d.mirror_wide.click()
        self.select(d.mirror_component, 'total')
        self.assertTrue(d.redraw.isActive())
        d.inputs['speed'].stepUp()
        self.assertFalse(d.mirror_wide.isChecked() or d.mirror_wide.isEnabled())
        self.assertIsNone(d.result)
        self.assertIsNone(p.index)
        self.assertIsNone(p._result)
        self.assertFalse(p.isVisible() or p.timer.isActive() or d.redraw.isActive())
        p.slider.setValue(p.slider.maximum())
        p.toggle()
        QTest.qWait(2*max(d.redraw.interval(), p.timer.interval())+5)
        self.assertFalse(p.timer.isActive() or p.isVisible())
        d._show_plan(plan(start=2400.), None)
        self.wait_timeout(d.redraw)
        self.assertTrue(p.isVisible() and p.play.isEnabled())
        self.assertFalse(p.timer.isActive())
        self.assertEqual(p.component, 'dynamic')
        self.assertEqual(p.ms, 2400.)
        self.assert_synced(p)

    def test_editor_invalidates_during_playback(self):
        _, d = self.editor()
        p = d.mirror_player
        p.play.click()
        self.wait_timeout(p.timer)
        self.assertTrue(p.timer.isActive())
        d.inputs['speed'].stepUp()
        self.assertFalse(p.timer.isActive() or p.isVisible())
        self.assertIsNone(d.result)
        self.assertIsNone(p.index)
        self.assertIsNone(p._result)

    def test_editor_static_scheme_defaults_to_total(self):
        _, d = self.editor('2')
        p = d.mirror_player
        self.assertEqual(p.component, 'total')
        self.assertFalse(p.play.isEnabled() or p.timer.isActive())
        self.assertTrue(p.next.isEnabled())
        self.assertEqual(p.curves._current[0], 10.)
        self.assertEqual(p.mirror.findData(-1), -1)

    def test_late_curve_release_after_invalidation_is_ignored(self):
        _, d = self.editor()
        p = d.mirror_player
        g = p.curves._layout
        start = QPoint(round(g.left+.1*g.span), round(g.step/2))
        end = QPoint(round(g.left+.75*g.span), start.y())
        QTest.mousePress(p.curves, Qt.LeftButton, pos=start)
        d.inputs['speed'].stepUp()
        stopped = p.ms
        # PySide 会将槽函数里的异常交给 sys.excepthook，不能只检查计时器。
        with patch('sys.excepthook') as errors:
            QTest.mouseRelease(p.curves, Qt.LeftButton, pos=end)
        errors.assert_not_called()
        self.assertEqual(p.ms, stopped)
        self.assertFalse(p.timer.isActive() or p.isVisible())


if __name__ == '__main__':
    unittest.main()
