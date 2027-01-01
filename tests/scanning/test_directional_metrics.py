"""全片方向计量必须与同一曝光条件的局部结果一致。"""
import unittest
from unittest.mock import patch

import numpy as np

from litho.core import config, precision
from litho.imaging import layout, resist
from litho.scanning import scan, wafer_imaging


KEYS = ("cd", "ler", "lwr", "epe")


def _plan():
    # 跨场重复两个工况，片外残差故意留空，检查 C 顺序索引及缓存命中。
    nce = np.array([0., 10., np.nan, 10., 0., 0.]).reshape(2, 1, 3, 1)
    return dict(valid=np.isfinite(nce[..., 0]), pos=[0.], weights=[1.], nce=nce)


class DirectionalMetrics(unittest.TestCase):
    def setUp(self):
        self.c = dict(n=128, pattern="HV", source="point", scan12c=dict(focus_step=0.))
        self.plan = _plan()

    def test_cached_grid_matches_local_and_preserves_outside(self):
        with patch.object(resist, "measure", wraps=resist.measure) as measure:
            result = wafer_imaging.run(self.c, self.plan)
        self.assertEqual(result["stats"]["unique"], 2)
        self.assertEqual(measure.call_count, 2)
        directions = result["directional"]
        self.assertEqual(set(directions), {"H", "V"})
        inside = self.plan["valid"].ravel()
        for data in directions.values():
            self.assertEqual(set(data), {*KEYS, "valid", "reason"})
            for key, a in data.items():
                self.assertEqual(a.shape, result[key].shape)
                self.assertEqual(a.shape, inside.shape)
                self.assertFalse(np.shares_memory(a, result[key]))
            self.assertEqual(data["valid"].dtype, np.dtype(bool))
            self.assertFalse(data["valid"][~inside].any())
            self.assertTrue((data["reason"][~inside] == "片外").all())
            for key in KEYS:
                self.assertTrue(np.isnan(data[key][~inside]).all())
        for i in np.flatnonzero(inside):
            local = wafer_imaging.local(self.c, self.plan, i)["metrics"]
            for d, data in dict(directions, all=result).items():
                self.assertEqual(data["valid"][i], local[d]["valid"])
                self.assertEqual(data["reason"][i], local[d]["reason"])
                for key in KEYS:
                    np.testing.assert_allclose(data[key][i], local[d][key], atol=1e-12)

    def test_one_printed_direction_does_not_rescue_both(self):
        # 同一 HV 曝光，H 可测，V 失印。切换计量目标不能改变两张方向图。
        for target in ("both", "V", "H"):
            with self.subTest(target=target):
                c = dict(self.c, dose=25., target=target)
                result = wafer_imaging.run(c, self.plan)
                h, v = (result["directional"][d] for d in ("H", "V"))
                self.assertTrue(h["valid"][0])
                self.assertFalse(v["valid"][0])
                self.assertTrue(v["reason"][0])
                self.assertEqual(result["valid"][0], target == "H")
                for key in KEYS:
                    self.assertTrue(np.isfinite(h[key][0]))
                    self.assertTrue(np.isnan(v[key][0]))
                    if target == "H":
                        self.assertEqual(result[key][0], h[key][0])
                    else:
                        self.assertTrue(np.isnan(result[key][0]))
                        self.assertEqual(result["reason"][0], v["reason"][0])

    def test_missing_direction_and_unavailable_roughness(self):
        r = wafer_imaging.run(dict(self.c, pattern="H", target="V"), self.plan)
        self.assertFalse(r["valid"].any())
        self.assertTrue(r["directional"]["H"]["valid"].any())
        self.assertIn("该方向无目标", r["directional"]["V"]["reason"][0])
        self.assertIn("该方向无目标", r["note"])
        r = wafer_imaging.run(dict(self.c, pattern="dot", dose=80.), self.plan)
        for m in r["directional"].values():
            self.assertTrue(m["valid"][0])
            self.assertTrue(np.isfinite(m["cd"][0]))
            for key in ("ler", "lwr"):
                self.assertTrue(np.isnan(m[key]).all())
                self.assertIn(key.upper(), r["note"])

    def test_no_print_diagnostics_in_note_and_progress(self):
        events = []
        r = wafer_imaging.run(dict(self.c, dose=0.), self.plan,
                              lambda f, text: events.append((f, text)))
        self.assertEqual(events[-1][0], 1.)
        for text in (r["note"], events[-1][1]):
            self.assertIn("所选目标无有效计量", text)
            for d, arrays in r["directional"].items():
                self.assertIn(f"{d} 向有效 0/5", text)
                self.assertIn(arrays["reason"][0], text)
                self.assertNotIn("片外", text)
        for data in (r, *r["directional"].values()):
            self.assertFalse(data["valid"].any())
            for key in KEYS:
                self.assertTrue(np.isnan(data[key]).all())

    def test_sraf_rejection_retains_diagnostic_measurement(self):
        c = dict(self.c, size=256., pattern="V", count=1, dose=100., target="V")
        goal = layout.raster(c)
        bars = layout.raster(dict(c, pattern="custom", layout=[[40, 0, 10, 110]]))
        c = layout.replay(dict(c=c, goal=goal, sraf=bars, mask=np.maximum(goal, bars)))
        r = wafer_imaging.run(c, self.plan)
        self.assertGreater(r["sraf_peak"][0], .9)
        self.assertFalse(r["valid"][0])
        self.assertTrue(np.isfinite(r["cd"][0]))
        for m in r["directional"].values():
            self.assertFalse(m["valid"][0])
            self.assertIn("SRAF", m["reason"][0])
        self.assertEqual(r["directional"]["V"]["cd"][0], r["cd"][0])

    def test_engineering_default_wafer(self):
        c = precision.preset(config.defaults(), "engineering")
        plan = scan.run(c, grid="exposure")
        r = wafer_imaging.run(c, plan)
        inside = plan["valid"].ravel()
        self.assertEqual(plan["valid"].shape, (96, 19, 13))
        self.assertEqual(r["stats"]["points"], inside.sum())
        # 默认参数和光学模型可更新，不把某次全片失印固化为验收条件。
        for d, data in r["directional"].items():
            self.assertIn(f"{d} 向有效 {data['valid'].sum()}/{inside.sum()}", r["note"])
            self.assertEqual(data["valid"].shape, inside.shape)
            self.assertTrue((data["reason"][~inside] == "片外").all())
            self.assertTrue((data["reason"][inside & ~data["valid"]] != "").all())
            for key in KEYS:
                np.testing.assert_array_equal(np.isfinite(data[key]), data["valid"])
        h, v = r["directional"]["H"], r["directional"]["V"]
        np.testing.assert_array_equal(r["valid"], h["valid"] & v["valid"])
