"""逐源收敛、缓存复用和导出的一致性。"""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtGui import QImage

from litho.core import desktop_io, precision
from litho.imaging import compute_backend, em_response, exposure, layout, optics, resist, source
from litho.imaging import rcwa_convergence as conv
from litho.imaging.rcwa_adaptive import solve_adaptive


class Convergence(unittest.TestCase):
    def setUp(self):
        self.c = dict(precision.benchmark(), rcwa_workers=2, rcwa_tol=.1,
                      rcwa_adaptive=True, source="custom", source_count=2,
                      source_points=[[0.,0.,1.],[.8,0.,3.]])
        compute_backend.clear_response_cache()
        self.addCleanup(compute_backend.clear_response_cache)

    def solve(self, **opts):
        c = dict(self.c, **opts)
        op = optics.Optics(c, layout.raster(c))
        op.image()
        reports = op.electromagnetic.reports
        return reports, conv.summarize(reports)

    def test_preflight_only_estimates_headroom(self):
        c = precision.preset(precision.engineering_example(), "high")
        b = source.samples(c)
        self.assertEqual(len(b), 48)
        budget = conv.preflight(c,b)
        self.assertEqual((budget["short_count"],budget["minimum_limit"]),(36,12))
        self.assertAlmostEqual(budget["short_weight"],.77535752581)
        self.assertIn("77.54%", conv.budget_text(budget,len(b)))
        self.assertEqual(conv.preflight(dict(c,rcwa_order=12),b)["short_count"],0)

    def test_unequal_source_and_reweight_cached(self):
        reports, summary = self.solve()
        self.assertEqual([reports[i]["status"] for i in (0,1)],["confirmed","unconfirmed"])
        self.assertEqual(summary["largest_unconfirmed_index"],1)
        self.assertEqual(summary["unconfirmed_weight"],.75)
        self.assertEqual(summary["minimum_limit"],6)
        self.assertIn("75.00%",em_response.format_reports(reports))
        self.assertIsNone(conv.summarize({0:reports[0]}))
        with patch.object(em_response,"_solve",side_effect=AssertionError("未复用谱")):
            _, new = self.solve(source_points=[[0.,0.,3.],[.8,0.,1.],[.9,0.,0.]])
        self.assertEqual(new["unconfirmed_weight"],.25)
        self.assertEqual(reports[1]["weight"],.75)

    def test_confirmed_and_unchecked(self):
        reports, ok = self.solve(rcwa_order=6)
        self.assertEqual(ok["confirmed_weight"],1.)
        self.assertTrue(all(r["streak"]>=2 for r in reports.values()))
        for opts in [dict(rcwa_adaptive=False),dict(mask_height=0.),
                     dict(mask_height=0.,rcwa_method="hybrid",rcwa_tile_nm=64.)]:
            with self.subTest(**opts):
                r, info = self.solve(**opts)
                self.assertEqual(info["status"],"unchecked")
                self.assertEqual(info["unchecked_weight"],1.)
                self.assertIsNone(info["worst_index"])
                self.assertEqual(r[0]["status"],"fixed" if "rcwa_adaptive" in opts else "analytic")

    def test_failure_retains_last_effective_result(self):
        from litho.imaging import rcwa
        original = rcwa.solve
        def fail_at_four(c,*args):
            if c["rcwa_order"]==4:
                raise FloatingPointError("failed")
            return original(c,*args)
        with patch.object(rcwa,"solve",side_effect=fail_at_four):
            r, verdict = self.solve(source="point")
        self.assertEqual(r[0]["order"],3)
        self.assertEqual(r[0]["failed_order"],4)
        self.assertEqual(r[0]["causes"],{"solver":1})
        self.assertEqual(verdict["unconfirmed_weight"],1.)

    def test_repeated_orders_and_local_weights(self):
        mask=np.tile([0,0,1,1],(16,4))
        def fake(c,*args):
            h=c["rcwa_order"]
            a=np.zeros((2*h+1,2*h+1,2,2),complex)
            a[h,h]=h//4+1
            return a
        _, info=solve_adaptive(dict(self.c,rcwa_order=11),mask,0.,0.,None,fake)
        self.assertEqual(info["minimum_limit"],12)
        self.assertEqual(info["valid_steps"],1)
        self.assertEqual(info["error"],0.)
        self.assertGreater(info["effective_error"],.1)
        for method in ("tiles","hybrid"):
            r, verdict = self.solve(rcwa_method=method,rcwa_tile_nm=64.,rcwa_order=2,
                                    source="point",rcwa_tol=1.e-5)
            self.assertGreater(r[0]["strict_tiles"],1)
            self.assertEqual(verdict["unconfirmed_count"],1)
            self.assertEqual(verdict["unconfirmed_weight"],1.)
            self.assertIn("拼接",verdict["advice"])

    def test_export_matches_snapshot(self):
        rec = exposure.calculate(self.c,"single",lambda *_:None,lambda:False)
        r=rec["result"]
        image=QImage(10,10,QImage.Format_RGB32)
        image.fill(0)
        dev=resist.develop(self.c,r["images"][0],self.c["dose"])
        with tempfile.TemporaryDirectory() as root:
            folder=desktop_io.export_results(Path(root),rec,dev,0.,self.c["dose"],image,
                                             lambda *_:None,lambda:False)
            s=json.loads((folder/"summary.json").read_bytes())
            self.assertEqual(s["rcwa_convergence"],r["rcwa_convergence"])
            with (folder/"rcwa_sources.csv").open(encoding="utf-8-sig") as f:
                rows=list(csv.DictReader(f))
            self.assertEqual([row["source_number"] for row in rows],["1","2"])
            self.assertEqual(rows[1]["status"],"unconfirmed")
            self.assertEqual(float(rows[1]["weight"]),.75)
            self.assertAlmostEqual(float(rows[1]["effective_error"]),
                                   r["rcwa_reports"][1]["effective_error"])
