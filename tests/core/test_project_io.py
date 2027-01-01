"""在项目根目录运行 python -B -m unittest tests.core.test_project_io。"""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import litho.core.config as config
import litho.imaging.layout as layout
from litho.core.project_io import load_config


class ProjectIO(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "配置.json"
        self.current = dict(config.defaults(), dose=37., focus=12., n=128,
                            layout=[[1, 2, 3, 4]], scan12c={"extent": "single"})
        self.original = deepcopy(self.current)

    def tearDown(self):
        self.assertEqual(self.current, self.original)

    def read(self, data):
        self.path.write_text(json.dumps(data), encoding="utf-8-sig")
        return load_config(self.path, self.current)

    def test_desktop_replaces_current(self):
        saved = config.defaults()
        saved.update(pattern="custom", layout={
            "shapes": [{"points": [[0, 0], [10, 12], [10, 0]]}],
            "ink": layout.pack_ink(np.eye(8), 256)},
            source="custom", source_points=[[0, 0, 1]],
            pupil_map=[[1, 1], [1, 1]], reticle={"blocks": [
                dict(x=0, y=0, mag=4, ink=layout.pack_ink(np.eye(8), 256))]})
        self.assertEqual(self.read(saved), config.validate(saved))
        self.assertEqual(self.read(config.validate(saved)), config.validate(saved))

    def test_saved_rcwa_settings_survive_high_mode_load(self):
        saved = dict(config.defaults(), precision_mode="high", em_on=True,
                     rcwa_method="tiles", rcwa_tol=.004)
        for order, adaptive in ((3, False), (7, True), (20, False)):
            with self.subTest(order=order, adaptive=adaptive):
                saved.update(rcwa_order=order, rcwa_adaptive=adaptive)
                self.assertEqual(self.read(saved), saved)

        # 自适应选项引入前保存的项目仍按原固定阶计算。
        del saved["rcwa_adaptive"]
        self.assertEqual(self.read(saved), dict(saved, rcwa_adaptive=False))
        del saved["rcwa_order"]
        self.assertEqual(self.read(saved), dict(saved, rcwa_order=3, rcwa_adaptive=False))

    def test_legacy_full_configs(self):
        old = config.defaults()
        for key in ("smo_mode", "smo_seed", "smo_steps", "epe_limit"):
            old.pop(key, None)
        old.update(smo_expand=False, dose=51., scan12c={"extent": "87"})
        for version in ("1.4", "1.3"):
            with self.subTest(version=version):
                if version == "1.3":
                    for key in ("mask_rule", "mask_min_width", "mask_min_gap", "mask_min_bar"):
                        old.pop(key)
                result = self.read(old)
                self.assertEqual(result, config.validate(old))
                self.assertEqual(result["dose"], 51.)
                self.assertFalse(result["smo_expand"])
                self.assertEqual(result["mask_rule"], "regular")
                self.assertTrue(config.defaults().keys() <= result.keys())

    def test_mask_reference_round_trip_and_web_reset(self):
        ref = dict(ink=layout.pack_ink(np.eye(128), 256),
                   sraf=layout.pack_ink(np.zeros((128, 128)), 256), pattern="HV")
        for pattern in ("HV", "H", "V", "dot", "custom"):
            saved = dict(self.current, pattern="custom", mask_reference=dict(ref, pattern=pattern))
            self.assertEqual(self.read(saved), config.validate(saved))

        self.current["mask_reference"] = ref
        self.original = deepcopy(self.current)
        for side in (256, 512):
            result = self.read(dict(size114=side, rects=[[0, 0, 24, 136]]))
            self.assertNotIn("mask_reference", result)
            self.assertEqual(result["dose"], self.current["dose"])

    def test_reject_invalid_reference(self):
        layer = layout.pack_ink(np.eye(8), 256)
        ref = dict(ink=layer, sraf=layer, pattern="HV")
        invalid = [None, [], {}, dict(ref, pattern="other"), dict(ref, pattern=[])]
        for key in ref:
            invalid.append({k: v for k, v in ref.items() if k != key})
        for key in ("ink", "sraf"):
            for bad in (None, {}, dict(layer, n=True), dict(layer, size=-1),
                        dict(layer, data="!" * len(layer["data"]))):
                invalid.append(ref | {key: bad})
        for value in invalid:
            with self.subTest(ref=value), self.assertRaisesRegex(ValueError, "mask_reference"):
                self.read(dict(self.current, mask_reference=value))

    def test_empty_custom_only_for_uniform_free_search(self):
        saved = dict(config.defaults(), source="custom", source_points=[], smo_on=True,
                     smo_expand=True, smo_mode="grid", smo_seed="uniform")
        for mode in ("grid", "annulus"):
            data = dict(saved, smo_mode=mode)
            self.assertEqual(self.read(data), config.validate(data))
        for change in (dict(smo_on=False), dict(smo_mode="legacy"), dict(smo_mode="locked"),
                       dict(smo_seed="preset"), dict(source_points=[[0, 0, 0]]),
                       dict(source_points=[[2, 0, 1]]), dict(source_points=None)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.read(saved | change)

    def test_web_exact_geometry(self):
        rows = [[-244, 0, 24, 136], [20.125, -13.375, 15.25, 9, "ellipse"],
                [40, 55, 14, 29.75, "triangle"]]
        got = self.read(dict(size114=512, rects=rows, raster116=None))
        expected = dict(self.current, pattern="custom", size=512., layout=rows)
        self.assertEqual(got, config.validate(expected))
        np.testing.assert_array_equal(layout.raster(got), layout.raster(expected))
        got["coeff"][0] = 1
        got["scan12c"]["extent"] = "87"

    def test_web_no_raster_key(self):
        for size in (256, 512, 768, 1024):
            rows = [[0, 0, size, size]]
            self.assertEqual(self.read(dict(size114=size, rects=rows))["layout"], rows)

    def test_reject_unknown_or_partial(self):
        partial = config.defaults()
        del partial["coeff"]
        for data in (None, [], [[0, 0, 24, 136]], {}, {"dose": 40}, partial,
                     {"format": "Zernike-Exposure-1", "custom": {}},
                     {"input": {}, "correctedMask": []}, {"version": "1.4", "mode": "opt"},
                     dict(config.defaults(), rects=[], size114=256)):
            with self.subTest(data=str(data)[:60]), self.assertRaises(ValueError):
                self.read(data)

    def test_reject_lossy_or_invalid_web(self):
        web = dict(size114=256, rects=[[0, 0, 24, 136]])
        changes = [{"raster116": layer} for layer in (False, {}, {"n": 256, "data": "AA=="})]
        changes += [{"size114": side} for side in (None, 257, "256", True)]
        changes += [{"rects": rows} for rows in (
            [], None, web["rects"] * 513, [[0, 0, 1]], [[0, 0, 0, 1]],
            [[0, 0, 1, -1]], [[True, 0, 1, 1]], [[0, "0", 1, 1]],
            [[0, 0, 1, 1, "polygon"]], [[-117, 0, 24, 136]],
            [[0, 0, 10, 10], [0, 61, 24, 136, "triangle"]])]
        for data in [web | change for change in changes] + [{"rects": web["rects"]}]:
            with self.subTest(data=str(data)[:70]), self.assertRaises(ValueError):
                self.read(data)

    def test_reject_malformed_desktop(self):
        for change in (dict(n=129), dict(pattern=[]), dict(dose=-1),
                       dict(coeff=[0]*63), dict(field_coeff=[[0]]),
                       dict(source="custom", source_points=[[0, 0, 0]]),
                       dict(profile="custom", weights=[]), dict(pupil_map=[[1], [1, 2]]),
                       dict(layout={"ink": {"data": "?"}}), dict(layout={"rects": []}),
                       dict(scan12c=[]), dict(arc_delta=[[]]), dict(reticle=1),
                       dict(reticle={"blocks": [{}]})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.read(config.defaults() | change)

    def test_json_and_size_guard(self):
        for text in ('{', '{"size114":256,"size114":512,"rects":[[0,0,1,1]]}',
                     '{"size114":256,"rects":[[0,0,NaN,1]]}',
                     '{"size114":256,"rects":[[0,0,1,1e999]]}'):
            self.path.write_text(text, encoding="utf8")
            with self.assertRaises(ValueError):
                load_config(self.path, self.current)
        with patch("litho.core.project_io._MAX_BYTES", 10), self.assertRaisesRegex(ValueError, "256 MB"):
            self.read(config.defaults())


if __name__ == "__main__":
    unittest.main()
