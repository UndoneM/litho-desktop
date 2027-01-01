"""斜线生成器的 Qt 离屏交互、桌面配置及曝光回归。"""
import math
import os
from pathlib import Path
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtWidgets import QApplication, QDialog, QLabel

from tests._paths import temporary_directory
import litho.core.config as config
import litho.core.desktop_io as desktop_io
import litho.ui.imaging.diagonal_ui as diagonal_ui
import litho.imaging.layout as layout
import main
import litho.imaging.order_axes as order_axes
from litho.ui.imaging.orders_ui import OrdersDialog


def ignore_progress(*args):
    pass


def never_stop():
    return False


class DiagonalUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def show_dialog(self, c):
        dialog = diagonal_ui.DiagonalDialog(None, c)
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        dialog.show()
        self.app.processEvents()
        return dialog

    def test_line_pitch_and_pixel_step(self):
        d = self.show_dialog(dict(config.defaults(), cd=30, gap=70))
        labels = [label.text() for label in d.findChildren(QLabel)]
        self.assertIn("线宽（CD）", labels)
        self.assertIn("净间距（Space）", labels)
        self.assertTrue(any("占空比（Duty Cycle）" in text for text in labels))
        for n in (256, 512):
            d.grid.setCurrentIndex(d.grid.findData(n))
            self.assertIn("节距（Pitch） 100 nm", d.notes.text())
            self.assertIn(f"像素步长 {d.params['size']/n:.4g} nm/格", d.notes.text())

    def test_preview_tracks_direction_and_parameters(self):
        d = self.show_dialog(config.defaults())
        self.assertEqual(d.axis.currentIndex(), 0)
        self.assertEqual([d.axis.itemText(i) for i in range(d.axis.count())],
                         list(order_axes.LABELS[2:]))
        self.assertFalse(d.confirm.isVisible())
        self.assertTrue(d.preview.isVisible())
        self.assertTrue(d.notes.isVisible())
        d.cd.setValue(30)
        d.gap.setValue(70)
        for index, arrow, bright_y, dark_y in ((0, "↖", 88, 112), (1, "↗", 112, 88)):
            d.axis.setCurrentIndex(index)
            self.app.processEvents()
            self.assertIn(arrow, d.notes.text())
            self.assertIn("100 nm", d.notes.text())
            self.assertIn("8 条线", d.notes.text())
            # 屏幕 Y 向下。在第一条带中心和镜像位置比较亮度，检测预览翻转。
            image = d.preview.pixmap().toImage()
            self.assertFalse(image.isNull())
            self.assertGreater(image.pixelColor(88, bright_y).lightness(),
                               image.pixelColor(88, dark_y).lightness() + 50)

    def test_generate_save_reload_expose(self):
        base = dict(config.defaults(), source="point", polarization="scalar",
                    mask3d_on=False, scan_on=False, apo_on=False, jitter_on=False,
                    flare_on=False, oob_on=False)
        with temporary_directory(prefix="diagonal-ui-") as folder:
            for axis, sign in ((2, -1), (3, 1)):
                with self.subTest(axis=axis):
                    d = self.show_dialog(base)
                    d.axis.setCurrentIndex(axis - 2)
                    d.cd.setValue(30)
                    d.gap.setValue(70)
                    d.periods.setValue(3)
                    d.grid.setCurrentIndex(d.grid.findData(512))
                    self.assertTrue(d.apply_btn.isEnabled())
                    d.apply_btn.click()
                    self.assertEqual(d.result(), QDialog.Accepted)
                    c = d.params
                    self.assertEqual((c["n"], c["count"], c["pattern"]), (512, 6, "custom"))
                    self.assertAlmostEqual(c["size"], 300 * math.sqrt(2))
                    for key in base.keys() - {"pattern", "layout", "cd", "gap", "count", "size", "n"}:
                        self.assertEqual(c[key], base[key], key)
                    path = Path(folder) / f"{axis}.json"
                    desktop_io.save_config(path, c, ignore_progress, never_stop)
                    saved = desktop_io.load_config(path, config.defaults(), ignore_progress, never_stop)
                    self.assertEqual(saved, c)
                    self.assertEqual(order_axes.default_axis(saved), axis)
                    reopened = self.show_dialog(saved)
                    self.assertEqual((reopened.axis.currentIndex(), reopened.periods.value()),
                                     (axis - 2, 3))
                    record = main.calculate(saved, "single", ignore_progress, never_stop)
                    coords, _ = layout.grid(saved)
                    distance = (coords[:, None] + sign * coords) / math.sqrt(2)
                    expected = abs(distance % 100 - 50) < 15
                    np.testing.assert_array_equal(record["mask"], expected)
                    self.assertTrue(record["result"]["passed"][0, 0])
                    self.assertGreater(np.ptp(record["result"]["images"]), 1.)
                    orders = OrdersDialog(None, saved, record["mask"])
                    self.addCleanup(orders.deleteLater)
                    self.addCleanup(orders.close)
                    self.assertIs(orders.reader.currentWidget(), orders.strict)
                    self.assertTrue(orders.reader_buttons[0].isChecked())
                    orders.reader_buttons[1].click()
                    self.assertIs(orders.reader.currentWidget(), orders.tabs)
                    self.assertEqual(orders.axis.currentIndex(), axis)
                    self.assertEqual(orders.pitch.value(), 100.)

    def test_invalid_grid_and_size_recover(self):
        d = self.show_dialog(config.defaults())
        d.grid.setCurrentIndex(d.grid.findData(128))
        for cd, gap, count, message in ((50, 50, 10, "光学带宽"),
                                       (.5, 50, 4, "不足一格"),
                                       (50, .5, 4, "不足一格"),
                                       (1, 1, 1, "版图边长"),
                                       (100, 100, 128, "版图边长")):
            with self.subTest(cd=cd, gap=gap, periods=count):
                d.cd.setValue(cd)
                d.gap.setValue(gap)
                d.periods.setValue(count)
                self.assertIn(message, d.notes.text())
                self.assertFalse(d.apply_btn.isEnabled())
                self.assertIsNone(d.params)
        d.periods.setValue(5)
        self.assertFalse(d.apply_btn.isEnabled())
        d.grid.setCurrentIndex(d.grid.findData(256))
        self.assertTrue(d.apply_btn.isEnabled())
        self.assertEqual(d.params["n"], 256)

    def test_existing_cad_requires_explicit_replacement(self):
        for pattern in ("custom", "V"):
            with self.subTest(pattern=pattern):
                c = dict(config.defaults(), pattern=pattern, layout=[[0, 0, 20, 60]])
                original = config.snapshot(c)
                d = self.show_dialog(c)
                self.assertTrue(d.confirm.isVisible())
                self.assertFalse(d.apply_btn.isEnabled())
                d.confirm.click()
                self.assertTrue(d.apply_btn.isEnabled())
                d.confirm.click()
                self.assertFalse(d.apply_btn.isEnabled())
                d.reject()
                # 即使从按钮之外触发 accept，edit 也必须检查替换许可。
                with patch.object(diagonal_ui.DiagonalDialog, "exec", return_value=QDialog.Accepted):
                    self.assertIsNone(diagonal_ui.edit(None, c))
                self.assertEqual(c, original)
        with self.assertRaisesRegex(ValueError, "固定目标"):
            diagonal_ui.edit(None, dict(c, mask_reference={"pattern": "V"}))

    def test_default_axis_for_standard_and_edited_layouts(self):
        for pattern, expected in (("V", 0), ("H", 1), ("HV", 0), ("custom", 0)):
            self.assertEqual(order_axes.default_axis(dict(config.defaults(), pattern=pattern)), expected)
        d = self.show_dialog(config.defaults())
        d.axis.setCurrentIndex(1)
        edited = config.snapshot(d.params)
        edited["layout"][0]["points"][0][0] += 1
        self.assertEqual(order_axes.default_axis(edited), 0)
        self.assertEqual(self.show_dialog(edited).axis.currentIndex(), 0)


if __name__ == "__main__":
    unittest.main()
