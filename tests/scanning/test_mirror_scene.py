"""六镜显示回归。以零指令位姿为基准，用 Qt 事件和公开相机状态验证交互。"""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.transform import Rotation
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from litho.ui.scanning.mirror_scene import MirrorScene, display_gains, poses, rotation


def check_frame(matrix):
    """单位正交且行列式为 +1，排除翻转。"""
    assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-12, rtol=0)
    assert_allclose(np.linalg.det(matrix), 1., atol=1e-12, rtol=0)


class MirrorTransforms(unittest.TestCase):
    def test_right_hand_rotation_in_radians(self):
        assert_array_equal(rotation(np.zeros(3)), np.eye(3))
        axes = np.eye(3)
        for i, axis in enumerate(axes):
            # 分别绕 +X、+Y、+Z 转四分之一圈，应有 Y→Z、Z→X、X→Y。
            turn = rotation(axis * (np.pi / 2))
            check_frame(turn)
            assert_allclose(turn @ axis, axis, atol=1e-14)
            assert_allclose(turn @ axes[(i + 1) % 3], axes[(i + 2) % 3], atol=1e-14)
            assert_allclose(rotation(-axis * (np.pi / 2)), turn.T, atol=1e-14)

    def test_global_nm_and_microradians_with_independent_gains(self):
        centers0, bases0 = poses(np.zeros(46))
        self.assertEqual(centers0.shape, (6, 3))
        self.assertEqual(bases0.shape, (6, 3, 3))
        for basis in bases0:
            check_frame(basis)
        sample = np.zeros(46)
        commands = sample[:30].reshape(5, 6)
        commands[:] = [[12., -5., 8., .3, -.4, .5], [-9., 0., 2., 0., 1., 0.],
                       [0., 16., -4., -1., 0., 0.], [2., 3., 0., 0., 0., -2.],
                       [-3., 11., -7., 1.1, .8, -.9]]
        sample.setflags(write=False)
        for tr, rot in ((1., 1.), (250000., 125000.)):
            centers, bases = poses(sample, (tr, rot))
            for mirror, cmd in zip((1, 2, 3, 4, 6), commands):
                with self.subTest(mirror=mirror, gains=(tr, rot)):
                    j = mirror - 1
                    # 世界坐标平移采用 mm，转角用独立的旋转向量实现，左乘零位基。
                    delta = cmd[:3] * tr / 1e6
                    turn = Rotation.from_rotvec(cmd[3:] * rot / 1e6).as_matrix()
                    assert_allclose(centers[j] - centers0[j], delta, rtol=0, atol=1e-12)
                    assert_allclose(bases[j], turn @ bases0[j], rtol=0, atol=1e-13)
                    check_frame(bases[j])
            assert_array_equal(centers[4], centers0[4])
            assert_array_equal(bases[4], bases0[4])
        # 回到零指令不累积上一帧的位姿。
        c, b = poses(np.zeros(46))
        assert_array_equal(c, centers0)
        assert_array_equal(b, bases0)

    def test_dm_is_not_a_rigid_body_and_last_block_is_m6(self):
        sample = np.zeros(46)
        sample[30:] = np.linspace(-1., 1., 16)
        c0, b0 = poses(np.zeros(46))
        c, b = poses(sample, (1e6, 1e6))
        assert_array_equal(c, c0)
        assert_array_equal(b, b0)
        sample[24], sample[29] = 1., np.pi / 2
        c, b = poses(sample, (1e6, 1e6))
        assert_array_equal(c[:5], c0[:5])
        assert_array_equal(b[:5], b0[:5])
        assert_allclose(c[5] - c0[5], [1., 0., 0.], atol=1e-12)
        quarter_z = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        assert_allclose(b[5], quarter_z @ b0[5], atol=1e-13, rtol=0)

    def test_display_gains_use_field_peaks_and_ignore_dm(self):
        data = np.zeros((3, 46))
        data[:, 30:] = 1e5
        assert_array_equal(display_gains(data, 1.), [1., 1.])
        # 两类峰值分属不同帧、不同镜。最大单轴分量和最大向量模也不相同。
        data[2, 24:27] = [3., -4., 0.]
        data[1, 3:6] = [0., 5., -12.]
        data[0, 12], data[0, 21] = 4.5, 12.5
        data.setflags(write=False)
        isolated = np.zeros((1, 46))
        isolated[0, 0], isolated[0, 3] = 5., 13.
        gains = np.array(display_gains(data, 1.))
        self.assertTrue(np.all(np.isfinite(gains) & (gains > 1.)))
        assert_array_equal(display_gains(data, 0.), [1., 1.])
        assert_allclose(display_gains(isolated, 1.), gains)
        assert_allclose(display_gains(data[::-1], .5), .5 * gains)
        assert_allclose(display_gains(data, 2.), 2. * gains)
        isolated[0, 0] *= 2.
        assert_allclose(display_gains(isolated, 1.), gains * [.5, 1.])


class MirrorInteraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.scene = w = MirrorScene()
        self.addCleanup(w.deleteLater)
        self.addCleanup(w.close)
        self.picks = []
        w.choose.connect(self.picks.append)
        w.resize(w.sizeHint())
        w.show()
        self.app.processEvents()

    def camera(self):
        w = self.scene
        return w.view.copy(), w.pivot.copy(), w.pan.copy(), w.zoom

    def assert_camera(self, snapshot):
        for actual, expected in zip(self.camera(), snapshot):
            assert_allclose(actual, expected, rtol=0, atol=1e-11)

    def drag(self, button, delta):
        w = self.scene
        start = w.rect().center()
        end = start + delta
        QTest.mousePress(w, button, pos=start)
        QTest.mouseMove(w, end)
        QTest.mouseRelease(w, button, pos=end)
        return end

    def wheel(self, pos, angle=0, pixels=0):
        w = self.scene
        event = QWheelEvent(pos, w.mapToGlobal(pos), QPoint(0, pixels), QPoint(0, angle),
                            Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
        event.ignore()
        self.app.sendEvent(w, event)
        self.assertTrue(event.isAccepted())

    def test_left_drag_rotates_without_picking_and_release_stops_drag(self):
        w = self.scene
        home = self.camera()
        check_frame(w.view)
        w.reset_view(side=True)
        check_frame(w.view)
        assert_allclose(w.view[2], [1., 0., 0.], atol=1e-12)
        w.focus_mirror(5)
        w.grab()
        for delta in (QPoint(w.width() // 10, 0), QPoint(0, w.height() // 10)):
            before = self.camera()
            self.drag(Qt.LeftButton, delta)
            check_frame(w.view)
            # 朝向观察者的向量随拖动向右或向下转动。屏幕 Y 轴与相机上方反向。
            front = w.view @ before[0][2]
            if delta.x():
                self.assertGreater(front[0], 0.)
            else:
                self.assertLess(front[1], 0.)
            self.assert_camera((w.view, *before[1:]))
            released = self.camera()
            QTest.mouseMove(w, w.rect().center())
            self.assert_camera(released)
        self.assertEqual(self.picks, [])
        w.reset_view()
        self.assert_camera(home)

    def test_right_and_middle_drag_pan_only(self):
        w = self.scene
        w.focus_mirror(6)
        delta = QPoint(w.width() // 8, -w.height() // 9)
        for button in (Qt.RightButton, Qt.MiddleButton):
            view, pivot, pan, zoom = self.camera()
            self.drag(button, delta)
            expected = pan + [delta.x(), delta.y()]
            self.assert_camera((view, pivot, expected, zoom))
            QTest.mouseClick(w, button, pos=w.rect().center())
            self.assert_camera((view, pivot, expected, zoom))
        self.assertEqual(self.picks, [])

    def test_wheel_and_touchpad_zoom_about_pointer(self):
        w = self.scene
        self.drag(Qt.RightButton, QPoint(w.width() // 8, w.height() // 9))
        a = w.rect().center()
        b = a + QPoint(w.width() // 5, -w.height() // 6)
        for angle, pixels in ((120, 0), (0, 100)):
            view, pivot, pan, zoom = self.camera()
            self.wheel(a, angle, pixels)
            ratio = w.zoom / zoom
            self.assertGreater(ratio, 1.)
            self.wheel(b, -angle, -pixels)
            # 在 a 放大 k 倍后在 b 缩回，净平移应为 (1-1/k)(b-a)，与投影中心无关。
            expected = pan + (1 - 1 / ratio) * np.array([b.x() - a.x(), b.y() - a.y()])
            self.assert_camera((view, pivot, expected, zoom))
        self.assertEqual(self.picks, [])

    def test_zoom_saturates_without_pan_drift(self):
        w = self.scene
        pos = QPoint(w.width() // 3, w.height() // 4)
        for direction in (1, -1):
            for _ in range(12):
                self.wheel(pos, angle=direction * 120 * 8)
            self.assertTrue(np.isfinite(w.zoom) and w.zoom > 0.)
            self.assertGreater(direction * (w.zoom - 1.), 0.)
            limit = self.camera()
            self.wheel(pos, angle=direction * 120)
            self.assert_camera(limit)

    def test_focus_and_click_all_six_including_fixed_m5(self):
        w = self.scene
        centers, _ = poses(np.zeros(46))
        for side in (False, True):
            w.reset_view(side=side)
            for i, center in enumerate(centers, 1):
                with self.subTest(mirror=i, side=side):
                    self.picks.clear()
                    w.focus_mirror(i)
                    assert_allclose(w.pivot, center, rtol=0, atol=1e-12)
                    before = self.camera()
                    self.assertFalse(w.grab().isNull())
                    QTest.mouseClick(w, Qt.LeftButton, pos=w.rect().center())
                    self.assertEqual(self.picks, [i])
                    self.assert_camera(before)

    def test_double_click_refocus_and_blank_reset(self):
        w = self.scene
        home = self.camera()
        w.focus_mirror(5)
        focused = self.camera()
        end = self.drag(Qt.MiddleButton, QPoint(w.width() // 6, w.height() // 8))
        w.grab()
        QTest.mouseDClick(w, Qt.LeftButton, pos=end)
        self.assertEqual(self.picks, [5])
        self.assert_camera(focused)
        # 把镜组平移出视口，再点空白，避免假定某个角落始终没有镜子或标签。
        for _ in range(6):
            self.drag(Qt.RightButton, QPoint(w.width() // 3, w.height() // 3))
        w.grab()
        offscreen = self.camera()
        QTest.mouseClick(w, Qt.LeftButton, pos=w.rect().center())
        self.assertEqual(self.picks, [5, 0])
        self.assert_camera(offscreen)
        QTest.mouseDClick(w, Qt.LeftButton, pos=w.rect().center())
        self.assertEqual(self.picks, [5, 0, 0])
        self.assert_camera(home)

    def test_sample_and_overlay_changes_preserve_camera_and_input(self):
        w = self.scene
        self.drag(Qt.LeftButton, QPoint(w.width() // 9, w.height() // 8))
        self.wheel(w.rect().center(), angle=120)
        before = self.camera()
        data = np.linspace(-1., 1., 3 * 46).reshape(3, 46)
        data.setflags(write=False)
        gains = display_gains(data, 1.)
        for sample, selected in zip(data, (5, 6, -1)):
            w.set_sample(sample, gains, selected)
            w.rays, w.ghost = not w.rays, not w.ghost
            self.assertFalse(w.grab().isNull())
            self.assertEqual(w.selected, selected)
            assert_array_equal(w.sample, sample)
            assert_array_equal(w.gains, gains)
            self.assert_camera(before)
        self.assertEqual(self.picks, [])


if __name__ == "__main__":
    unittest.main()
