"""End-to-end invariants at the interfaces of mask, pupil, optimizer and GUI."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose

from litho.core import config, precision, project_io
from litho.imaging import layout, optics, rcwa, compute_backend


class PrecisionIntegration(unittest.TestCase):
    def test_rcwa_defaults_and_explicit_preset(self):
        for c in (precision.defaults(), config.defaults(), precision.engineering_example()):
            self.assertFalse(c["em_on"])
            self.assertEqual(c["rcwa_order"], 10)
            self.assertIs(c["rcwa_adaptive"], True)

        edited = dict(config.defaults(), rcwa_order=4, rcwa_adaptive=False,
                      rcwa_method="hybrid", rcwa_tol=.002)
        for mode in ("fast", "engineering", "high"):
            with self.subTest(mode=mode):
                c = precision.preset(edited, mode)
                self.assertEqual(c["rcwa_order"], 10 if mode == "high" else 4)
                self.assertIs(c["rcwa_adaptive"], mode == "high")
                self.assertEqual(c["rcwa_method"], "hybrid")
                self.assertEqual(c["rcwa_tol"], .002)
        self.assertEqual(edited["rcwa_order"], 4)
        self.assertIs(edited["rcwa_adaptive"], False)

    def test_partial_legacy_settings_keep_fixed_order_until_high(self):
        old = dict(rcwa_order=7)
        for mode in ("fast", "engineering"):
            c = precision.preset(old, mode)
            self.assertEqual(c["rcwa_order"], 7)
            self.assertIs(c["rcwa_adaptive"], False)
        high = precision.preset(old, "high")
        self.assertEqual(high["rcwa_order"], 10)
        self.assertIs(high["rcwa_adaptive"], True)
        self.assertEqual(old, dict(rcwa_order=7))

    def test_benchmark_fixed_and_high_starts_at_coverage(self):
        sample = precision.benchmark(config.defaults())
        self.assertEqual(sample["rcwa_order"], 5)
        self.assertIs(sample["rcwa_adaptive"], False)
        mask = layout.raster(sample)
        fixed = optics.Optics(sample, mask)
        fixed.image()
        report = fixed.electromagnetic.reports[0]
        self.assertFalse(report["adaptive"])
        self.assertEqual(report["order"], 5)

        high = precision.preset(sample, "high")
        self.assertTrue(high["em_on"])
        self.assertEqual(high["rcwa_order"], 10)
        op = optics.Optics(high, mask)
        op.image()
        report = op.electromagnetic.reports[0]
        self.assertTrue(report["adaptive"])
        self.assertEqual(report["history"][0]["order"], precision.required_order(high))
        self.assertGreater(report["order"], report["history"][0]["order"])
        self.assertLessEqual(report["order"], 10)

    def test_old_and_new_persistence(self):
        base = config.defaults()
        legacy = {k:v for k,v in base.items() if k not in precision.OPTIONAL}
        tested = dict(precision.benchmark(), tuned_coatings=False, ml_layers=[],
                      ml_substrate=[1.5, 0.], source_jones=[[[1., 0.], [0., 0.]]])
        with TemporaryDirectory() as folder:
            path = Path(folder)/'profile.json'
            for d in (legacy, tested):
                path.write_text(json.dumps(d), 'utf8')
                self.assertEqual(project_io.load_config(path, {}), config.validate(d))
        self.assertFalse(config.validate(legacy)['em_on'])

    def test_budget_including_exact_rim(self):
        rng = np.random.default_rng(204)
        beams = np.vstack((rng.uniform(-.7, .7, (40, 2)), [[1, 0], [0, 1], [0, 0]]))
        for f in (.9, 1., 3., 5.8, 7.):
            c = dict(size=f*4, na=.5, wavelength=2.)
            x,y = np.mgrid[-15:16,-15:16]
            need = []
            for sx, sy in beams:
                a = (x/f+sx)**2 + (y/f+sy)**2 <= 1+3e-12
                need.append(np.maximum(abs(x[a]),abs(y[a])).max())
            self.assertEqual(precision.required_orders(c, beams).tolist(),need)
        c = precision.preset(config.defaults(), "high")
        self.assertEqual(precision.required_order(c), 10)
        c.update(rcwa_order=3, rcwa_adaptive=False)
        with self.assertRaisesRegex(ValueError, '通光'):
            optics.Optics(c, layout.raster(c))

    def test_propagating_only_and_physical_angle(self):
        c=dict(precision.benchmark(), size=48., angle=70., rcwa_order=3,
               apo_on=False,jitter_on=False,oob_on=False,flare_on=False,
               tmm_on=False, polarization='y')
        mask=np.tile((abs(np.arange(128)-63.5)<32).astype(float),(128,1))
        a=optics.Optics(c,mask).image()
        # With the negative-exponent synthesis convention, +70 degrees sends
        # order -1 outside the mask propagation disk. The zero and +1 survive.
        j=rcwa.solve(c,mask,0.,0.)
        expected=np.sum(abs(j[3,3:5,:,1])**2)/np.sum(abs(rcwa.clear(c,0.,0.)[:,1])**2)
        self.assertAlmostEqual(a.mean(),expected,places=11)
        c.update(angle=6.,rcwa_order=5)
        profile=optics.Optics(c,mask).image().mean(axis=0)
        phase=np.exp(2j*np.pi*(np.arange(128)-63.5)/128)
        self.assertGreater(np.angle(profile@phase),0.)
        c.update(angle=-6.)
        assert_allclose(optics.Optics(c,mask).image().mean(axis=0),profile[::-1],atol=1e-12)

    def test_mutation_after_construction_and_reuse(self):
        compute_backend.clear_response_cache()
        c=dict(precision.benchmark(),tmm_on=False,ml_substrate=[1.5,0.],ml_layers=[])
        mask=np.ones((128,128))
        o=optics.Optics(c,mask)
        c["ml_substrate"][0]=2.
        assert_allclose(o.image(),1.,atol=1e-12)
        c["ml_substrate"][0]=1.5
        assert_allclose(optics.Optics(c,mask).image(),1.,atol=1e-12)
        self.assertGreater(compute_backend.response_cache_info()["hits"],0)

    def test_source_jones_clear_and_no_double_shadow(self):
        c=dict(precision.benchmark(),source='custom',source_points=[[0,0,1],[.3,0,1]],
               source_jones=np.array([[[1,0],[0,0]],[[0,0],[1,0]]]),
               jones_map=[[[[[1.,0.],[0.,0.]],[[0.,0.],[.1,0.]]]]],
               em_on=False,apo_on=False)
        del c['jones_on']
        o=optics.Optics(c,np.ones((128,128)))
        self.assertAlmostEqual(o.clear,.505)
        assert_allclose(o.image(),1.,atol=1e-12)
        c=precision.benchmark()
        mask=layout.raster(c)
        a=optics.Optics(c,mask).image()
        b=optics.Optics(dict(c,mask3d_on=True),mask).image()
        assert_allclose(a,b,atol=1e-12)

    def test_all_workspaces(self):
        import main
        from litho.scanning import scan,wafer_imaging
        c=precision.benchmark()
        result=main.calculate(c,'single',lambda *_:None,lambda:False)
        self.assertTrue(result['result']['passed'][0,0])
        optimized=main.calculate(c,'opt',lambda *_:None,lambda:False)
        self.assertTrue(optimized['result']['found'])
        self.assertTrue(optimized['result']['passed'].any())
        plan=scan.run(c)
        self.assertTrue(np.any(plan['image_etc']['valid']))
        self.assertLessEqual(plan['image_etc']['optimized']['loss'],plan['image_etc']['baseline']['loss'])
        exposure=scan.run(c,grid='exposure',planned=plan)
        self.assertIs(exposure['planning'],plan)
        output=wafer_imaging.run(c,exposure)
        self.assertEqual(int(output['valid'].sum()),247)
        self.assertTrue(np.isfinite(output['cd']).all())
