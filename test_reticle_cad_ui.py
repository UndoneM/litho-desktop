"""整版 CAD 回归，使用真实 Qt 事件循环、GDS 文件和读取子进程。"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import gdstk
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

import config
from reticle_cad import Editor


U_LAYER = (7, 3)
FAR_LAYER = (7, 0)
OTHER_LAYER = (12, 1)


class ReticleCadUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        root = Path(__file__).resolve().parent / "tmp"
        root.mkdir(exist_ok=True)
        folder = TemporaryDirectory(dir=root)
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "多顶层.gds"
        lib = gdstk.Library(unit=1e-9, precision=1e-9)
        lib.new_cell("EMPTY")
        lib.new_cell("OTHER").add(gdstk.rectangle((-4000, 0), (-2000, 1000), *OTHER_LAYER))
        self.u = gdstk.Polygon([(0, 0), (1000, 0), (1000, 1000), (800, 1000),
                                (800, 200), (200, 200), (200, 1000), (0, 1000)], *U_LAYER)
        leaf = lib.new_cell("LEAF").add(self.u)
        # 图形最多的顶层既不排在字典序首位，也不是第一个写入的单元。
        lib.new_cell("TOP").add(gdstk.Reference(leaf, (3000, -2000)),
                                gdstk.rectangle((1e6, 0), (1.1e6, 1e5), *FAR_LAYER))
        lib.write_gds(self.path)

        self.d = d = Editor(None, config.defaults())
        self.addCleanup(d.deleteLater)
        self.addCleanup(d.shutdown)
        d.setAttribute(Qt.WA_DontShowOnScreen)
        d.show()
        self.app.processEvents()

    def wait_idle(self):
        d = self.d
        deadline = monotonic() + 35
        while True:
            self.app.processEvents()
            if not (d.busy or d.pending or d.delay.isActive()):
                return
            if monotonic() >= deadline:
                self.fail(f"{d.busy=}, {d.pending=}, {d.status.text()}")
            sleep(.006)

    def assert_rendered(self):
        d = self.d
        self.assertIsNotNone(d.process, d.status.text())
        self.assertTrue(d.process.is_alive(), d.status.text())
        self.assertIsNotNone(d.canvas.image, d.status.text())
        self.assertGreater(d.ink_pixels, 0, d.status.text())

    def load(self, path):
        self.d.load_file(path)
        self.wait_idle()
        self.assert_rendered()

    def switch(self, name):
        d = self.d
        self.assertTrue(d.cells.isEnabled(), d.status.text())
        d.cells.setCurrentIndex(d.names.index(name))
        self.wait_idle()
        self.assertEqual(d.name, name)

    def checked(self):
        layers = self.d.layers
        return {tuple(item.data(Qt.UserRole)) for i in range(layers.count())
                if (item := layers.item(i)).checkState() == Qt.Checked}

    def select_u(self):
        d = self.d
        for i in range(d.layers.count()):
            if tuple(d.layers.item(i).data(Qt.UserRole)) == U_LAYER:
                d.layers.setCurrentRow(i)
                break
        else:
            self.fail("缺少 U 形图层")
        d.select(False)
        self.wait_idle()
        self.assertEqual(self.checked(), {U_LAYER})
        self.assertEqual(set(d.visible_specs), {U_LAYER})

    def test_top_cells_disjoint_layers_and_empty(self):
        self.load(self.path)
        d = self.d
        self.assertEqual(d.name, "TOP")
        self.assertEqual(d.cells.count(), 4)
        self.assertIn("数据库单位（DBU）", d.diagnostic_text())
        self.assertIn("像素步长", d.roi_info.text())
        for i in range(d.layers.count()):
            item = d.layers.item(i)
            layer, datatype = item.data(Qt.UserRole)
            self.assertIn(f"图层（Layer） {layer} / 数据类型（Datatype） {datatype}", item.toolTip())
        self.assertCountEqual(d.names[:d.top_count], ["TOP", "OTHER", "EMPTY"])
        self.assertEqual(d.names[d.top_count:], ["LEAF"])
        self.select_u()
        self.switch("OTHER")
        self.assertIn(OTHER_LAYER, self.checked())
        self.assertIn(OTHER_LAYER, d.visible_specs)
        self.assert_rendered()

        self.switch("EMPTY")
        self.assertIsNone(d.bounds)
        self.assertIsNone(d.canvas.image)
        self.assertEqual(d.ink_pixels, 0)
        self.assertFalse(d.edit.isEnabled())
        self.assertFalse(d.extract.isEnabled())
        self.switch("LEAF")
        self.assertIn(U_LAYER, self.checked())
        self.assert_rendered()

    def test_fit_visible_layer_and_locate_concave_feature(self):
        self.load(self.path)
        d = self.d
        canvas = d.canvas
        full_pitch = canvas.pitch
        self.select_u()
        before_fit = d.ink_pixels
        d.fit_layers()
        self.wait_idle()
        self.assert_rendered()
        self.assertAlmostEqual(canvas.cx, 3500)
        self.assertAlmostEqual(canvas.cy, -1500)
        self.assertLess(canvas.pitch, full_pitch / 100)
        x, y, u, v = canvas.limits()
        self.assertTrue(x <= 3000 and y <= -2000 and u >= 4000 and v >= -1000)
        self.assertGreater(d.ink_pixels, before_fit)

        # 包围盒中心位于 U 形缺口内。定位必须进入平移后的实体。
        d.locate((3500, -1500))
        d.first()
        self.wait_idle()
        self.assert_rendered()
        x, y = d.center()
        self.assertTrue(self.u.contain(x - 3000, y + 2000), (x, y))

    def test_read_only_preview_and_reopen(self):
        preview = self.path.with_name("缺失引用.gds")
        lib = gdstk.Library()
        lib.new_cell("PREVIEW").add(gdstk.rectangle((0, 0), (1, 1)),
                                    gdstk.Reference("MISSING"))
        lib.write_gds(preview)
        self.load(preview)
        d = self.d
        self.assertIn("只读", d.notice)
        self.assertTrue(d.fit.isEnabled())
        for button in (d.edit, d.save, d.extract):
            self.assertFalse(button.isEnabled(), button.text())
        d.first()
        self.wait_idle()
        self.assert_rendered()
        d.wafer.setValue(100)
        for button in (d.edit, d.save, d.extract):
            self.assertFalse(button.isEnabled(), button.text())

        self.load(self.path)
        self.assertFalse(d.notice)
        for button in (d.edit, d.save, d.extract):
            self.assertTrue(button.isEnabled(), button.text())

    def test_failed_open_clears_previous_view_and_allows_retry(self):
        self.load(self.path)
        invalid = self.path.with_name("无图形.gds")
        lib = gdstk.Library()
        lib.new_cell("LABELS").add(gdstk.Label("text", (0, 0)))
        lib.write_gds(invalid)
        d = self.d
        d.load_file(invalid)
        self.wait_idle()
        self.assertIsNone(d.process)
        self.assertIsNone(d.pipe)
        self.assertIsNone(d.bounds)
        self.assertIsNone(d.canvas.image)
        self.assertEqual(d.ink_pixels, 0)
        self.assertEqual(d.cells.count(), 0)
        self.assertEqual(d.layers.count(), 0)
        self.assertIn("图形", d.status.text())
        self.assertTrue(d.load.isEnabled())
        self.assertFalse(d.save.isEnabled())
        self.load(self.path)
        self.assertEqual(d.name, "TOP")


if __name__ == "__main__":
    unittest.main()
