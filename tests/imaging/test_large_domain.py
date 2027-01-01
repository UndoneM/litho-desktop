"""V1.85 晶圆侧大视场回归。4096² 仅验证编辑、配置与预检。"""
import os
from pathlib import Path
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtWidgets import QApplication

from tests._paths import temporary_directory
import litho.cad.cad_ui as cad_ui
import litho.core.config as config
import litho.imaging.layout as layout
import main
import litho.imaging.optics as optics
import litho.imaging.process as process
import litho.core.project_io as project_io
import litho.imaging.sampling as sampling


class LargeDomain(unittest.TestCase):
    def test_schema_limits(self):
        self.assertEqual(config.MAX_SIZE_NM, 32768)
        self.assertEqual(config.GRID_SIZES, (128, 256, 512, 1024, 2048, 4096))
        for n in config.GRID_SIZES:
            with self.subTest(n=n):
                c = config.validate(dict(size=32768, n=n))
                self.assertEqual((c["size"], c["n"]), (32768, n))
        large = dict(size=32768, length=24000, cd=6000, gap=5000, count=2, pattern="V")
        self.assertEqual(len(layout.standard(config.validate(large))), 2)
        for invalid in (dict(size=31), dict(size=32769), dict(n=3072),
                        dict(n=8192), dict(length=32769), dict(cd=32769),
                        dict(gap=32769), dict(count=257), dict(source_count=4097)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                config.validate(invalid)

    def test_project_preserves_independent_ink_size(self):
        ink = layout.pack_ink(np.eye(16, dtype=bool), 8192.)
        saved = dict(config.defaults(), pattern="custom", size=32768., n=4096,
                     layout=dict(ink=ink, shapes=[[12000, -9000, 80, 160]]))
        with temporary_directory() as folder:
            path = Path(folder) / "大视场.json"
            path.write_text(main.dump(saved), encoding="utf-8")
            self.assertEqual(project_io.load_config(path, config.defaults()), saved)
            path.write_text(main.dump(dict(saved, size=32769)), encoding="utf-8")
            with self.assertRaises(ValueError):
                project_io.load_config(path, config.defaults())

    def test_grid_bandwidth_and_override(self):
        c = dict(config.defaults(), n=512, size=5120., na=.33, wavelength=13.5,
                 pattern="V", cd=160., gap=160., length=800.)
        self.assertEqual(sampling.required_grid(c), 512)
        self.assertEqual(sampling.grid_hint(c), "")
        for size, expected in ((256, 128), (2048, 256), (8192, 1024),
                               (16384, 2048), (32768, 4096)):
            with self.subTest(size=size):
                self.assertEqual(sampling.required_grid(c, size), expected)
                hint = sampling.grid_hint(c, size)
                self.assertIsInstance(hint, str)
                self.assertEqual(bool(hint), expected > c["n"])
        self.assertEqual(c["size"], 5120.)
        fine = dict(c, cd=1.)
        self.assertEqual(sampling.required_grid(fine), 512)
        self.assertTrue(sampling.grid_hint(fine))
        # 即使最大网格恰好落在 Nyquist 边界，也没有可用档位。
        edge = dict(c, size=32768., n=4096, na=.5, wavelength=16.)
        self.assertIsNone(sampling.required_grid(edge))
        self.assertTrue(sampling.grid_hint(edge))

    def test_window_memory_limit(self):
        c = dict(config.defaults(), n=4096, size=32768., focus_steps=23)
        self.assertEqual(len(process._axes(c)[1]), 23)
        with self.assertRaisesRegex(ValueError, "3[.]2 GB"):
            process._axes(dict(c, focus_steps=24))

    def test_strict_optical_cutoff(self):
        mask = np.ones((512, 512))
        for size in (5120., 5121.):
            with self.subTest(size=size):
                c = dict(config.defaults(), n=512, size=size, na=.5, wavelength=20.)
                with self.assertRaisesRegex(ValueError, "采样不足"):
                    optics.Optics(c, mask)
                self.assertEqual(sampling.required_grid(c), 1024)
                self.assertTrue(sampling.grid_hint(c))

    def test_single_focus_exposure(self):
        for n, size in ((512, 5120.), (1024, 8192.)):
            with self.subTest(n=n, size=size):
                c = config.validate(dict(n=n, size=size, pattern="V", target="V",
                                         count=1, cd=160., length=800., source="point",
                                         polarization="scalar", scan_on=False,
                                         aberration_on=False, mask3d_on=False,
                                         jitter_on=False, flare_on=False, oob_on=False,
                                         dose_mode="fixed", focus_span=0.))
                self.assertGreater(n, 4*size*c["na"]/c["wavelength"])
                axis, side = layout.grid(c)
                self.assertEqual(side, size)
                self.assertEqual(axis[-1] - axis[0] + size/n, size)
                mask = layout.raster(c)
                self.assertEqual(mask.shape, (n, n))
                mid = n//2
                self.assertEqual(mask[mid].sum()*size/n, 160.)
                self.assertEqual(mask[:, mid].sum()*size/n, 800.)
                result = process.run(c, mask)
                self.assertEqual(result["images"].shape, (1, n, n))
                image = result["images"][0]
                self.assertTrue(np.isfinite(image).all())
                self.assertGreaterEqual(image.min(), 0.)
                self.assertGreater(image[mid, mid], .5)
                self.assertLess(image[mid, 0], .01)
                # 线边衍射产生中间强度，直接返回二值掩模不能通过。
                row = image[mid]
                self.assertTrue(np.any((row > .01) & (row < .99)))


class FixedTargetDomain(unittest.TestCase):
    def setUp(self):
        self.c = dict(config.defaults(), source="point", scan_on=False,
                      polarization="scalar", mask3d_on=False)
        target = layout.raster(self.c)
        self.replay = layout.replay(dict(c=self.c, mask=target, goal=target,
                                         sraf=np.zeros_like(target, bool)))

    def test_fixed_coordinates_after_resize(self):
        import litho.imaging.resist as resist
        import litho.scanning.wafer_imaging as wafer_imaging
        import main
        for n in (256, 512):
            c = dict(self.replay, size=512., n=n)
            mask = layout.raster(c)
            goal, _ = layout.reference(c, mask)
            np.testing.assert_array_equal(mask, goal)
            ideal = resist.measure(dict(c, pattern="HV"), goal,
                                   dict(latent=goal, threshold=.5))
            for direction in ("H", "V"):
                self.assertEqual(ideal[direction]["epe"], 0.)
                self.assertEqual(ideal[direction]["cd"], 20.)
            r = main.calculate(c, "single", lambda *_: None, lambda: False)
            self.assertTrue(r["result"]["found"])
            plan = dict(valid=np.ones((1, 1, 1), bool), pos=np.zeros(1),
                        weights=np.ones(1), nce=np.zeros((1, 1, 1, 1)))
            local = wafer_imaging.local(c, plan, 0)
            self.assertTrue(local["valid"])
            np.testing.assert_allclose(local["image"], r["result"]["images"][0])

    def test_partial_crop_rejected_before_measurement(self):
        c = dict(self.replay, size=192.)
        with self.assertRaisesRegex(ValueError, "裁切"):
            layout.reference(c, layout.raster(c))

    def test_check_sweep_before_optimization(self):
        import main
        from unittest.mock import patch
        c = dict(self.c, n=4096, size=32768., focus_steps=24)
        with patch.object(layout, "raster") as raster:
            with self.assertRaisesRegex(ValueError, "3[.]2 GB"):
                main.calculate(c, "opt", lambda *_: None, lambda: False)
            raster.assert_not_called()


class LargeDomainEditor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_editor_preserves_large_grid_and_coordinates(self):
        shape = [12000., -9000., 80., 160., "rect"]
        c = dict(config.defaults(), size=32768., n=4096, pattern="custom",
                 layout={"shapes": [shape]})
        editor = cad_ui.Editor(None, c)
        self.addCleanup(editor.close)
        self.assertEqual((editor.size, editor.n, editor.dx), (32768., 4096, 8.))
        self.assertEqual(editor.ink.shape, (4096, 4096))
        self.assertEqual(editor.extent.maximum(), 32768.)
        self.assertEqual(editor.config(), c)


if __name__ == "__main__":
    unittest.main()
