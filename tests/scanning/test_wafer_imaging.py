"""扫描曝光 逐缝积分、量化复用及扫描接口回归。"""
import unittest
from types import SimpleNamespace
from copy import deepcopy

import numpy as np
from numpy.testing import assert_allclose

import litho.imaging.layout as layout
import litho.imaging.optics as optics
import litho.imaging.resist as resist
import litho.scanning.scan as scan
import litho.scanning.wafer_imaging as imaging


def plan(rows, weights=(1, 3)):
    values = np.asarray(rows, float).reshape(-1, 1, 1, len(weights))
    pos = (2*np.arange(len(weights))+1)/len(weights)-1
    return dict(valid=np.ones(values.shape[:-1], bool), pos=pos,
                weights=np.asarray(weights, float), nce=values)


class WaferImaging(unittest.TestCase):
    def setUp(self):
        self.c = dict(n=128, pattern="H", source="point", focus=4.2)
        self.mask = layout.raster(self.c)

    def test_optics_equivalence(self):
        rows = np.zeros((2, 64))
        rows[:, 3] = [-.23, .6]
        c = dict(self.c, scan_count=2, weights=[1, 3], profile="custom",
                 field_coeff=rows.tolist(), drift_x=3, drift_y=-1, scan_tilt=10)
        original = deepcopy(c)
        r = imaging.local(c, plan([[7, 7]]), 0)
        image = optics.Optics(c, self.mask).image(11.2)
        assert_allclose(r["image"], image, atol=1e-13)
        assert_allclose(r["focuses"], [6.2, 16.2])
        assert_allclose(r["weights"], [.25, .75])
        self.assertAlmostEqual(r["motion"], np.sqrt(10*.25*.75))
        expected = r["focus"] + 4*np.sqrt(3)*(-.23*.25+.6*.75)/.33**2
        self.assertAlmostEqual(r["effective_focus"], expected)
        grid = imaging.run(c, plan([[7, 7]]))
        self.assertAlmostEqual(grid["effective_focus"][0], expected)
        self.assertAlmostEqual(grid["motion"][0], r["motion"])
        self.assertEqual(c, original)

    def test_positive_defocus_adds_to_z4_phase(self):
        # 仅 0、±1 级，解析场强可独立区分离焦与 Z4 相位的相对正负号。
        n, size, na, wavelength = 64, 64., .33, 13.5
        focus, z4 = 36., .5
        c = dict(n=n, size=size, na=na, wavelength=wavelength, source="point", pattern="V",
                 count=1, length=48., coeff=z4*np.eye(64)[3], focus=focus, polarization="scalar",
                 mask3d_on=False, apo_on=False, jitter_on=False, flare_on=False, oob_on=False)
        stripe = np.cos(2*np.pi*np.arange(n)/n)
        mask = np.tile(.5+.3*stripe, (n, 1))
        q = np.sqrt(1-(wavelength/size)**2)
        rho = wavelength/(size*na)
        phase = 2*np.pi/wavelength*(focus*(1-q)+2*np.sqrt(3)*rho**2*z4)
        expected = .25+.09*stripe**2+.3*stripe*np.cos(phase)
        point = imaging.local(c, plan([[0.]], [1.]), 0, mask=mask)
        assert_allclose(point["image"], np.tile(expected, (n, 1)), rtol=0, atol=1e-13)
        power, model = imaging._corrected_engine(c, mask, None)
        batched = model._expand(power(c["coeff"][1:].tobytes(), 0., 0., focus))
        assert_allclose(batched, point["image"], rtol=0, atol=1e-13)

    def test_z4_cancels_or_doubles_tilt_without_moving_stages(self):
        p = dict(scheme="1", extent="single", samples=2, datum="zero", surface="poly",
                 poly="0,0,9", z_limit=4., focus_step=0.)
        base = dict(self.c, scan12c=p, scan_tilt=12., na=.31)
        control = scan.run(base)
        for sign in (-1, 1):
            rows = np.zeros((2, 64))
            rows[:, 3] = (3.+sign*np.array([-6., 6.]))*.31**2/(4*np.sqrt(3))
            c = dict(base, field_coeff=rows)
            grid = scan.run(c, grid="exposure")
            for key in ("trajectory", "stage_commands", "nce"):
                np.testing.assert_array_equal(grid["planning"][key], control[key])
            for g in (grid["planning"], grid):
                assert_allclose(g["ma"], 5., atol=1e-9)
                assert_allclose(g["focus_ma"], 5.+base["focus"]+3., atol=1e-9)
                assert_allclose(g["focus_msd"], 6.*(1+sign), atol=1e-9)
            for result in (imaging.local(c, grid, 123), imaging.run(c, grid)):
                assert_allclose(result["blur"], 6., atol=1e-9)
                assert_allclose(result["effective_focus"], 5.+base["focus"]+3., atol=1e-9)
                assert_allclose(result["effective_blur"], 6.*(1+sign), atol=1e-9)

    def test_integrate_before_development(self):
        c = dict(self.c, stochastic_on=True, seed=3, dose=42)
        p = plan([[-35, 65], [40, 40]])
        model = optics.Optics(c, self.mask)
        expected = .25*model.image(-30.8)+.75*model.image(69.2)
        r = imaging.local(c, p, 0, mask=self.mask)
        assert_allclose(r["image"], expected, atol=1e-13)
        self.assertFalse(np.allclose(r["image"], imaging.local(c, p, 1)["image"]))
        dev = resist.develop(c, expected, 42)
        assert_allclose(r["developed"]["latent"], dev["latent"])
        self.assertAlmostEqual(r["focus"], 44.2)
        self.assertAlmostEqual(r["blur"], np.sqrt(1875))

    def test_cross_field_cache_and_error(self):
        p = plan([[.12, 1.34], [-.2, .6], [1.12, .12], [np.nan, np.nan]])
        p["valid"][-1] = False
        c = dict(self.c, scan12c=dict(focus_step=1))
        r = imaging.run(c, p)
        self.assertEqual(r["stats"]["unique"], 2)
        self.assertEqual(r["stats"]["images"], 2)
        self.assertEqual(r["stats"]["points"], 3)
        self.assertAlmostEqual(r["stats"]["max_error"], .4)
        assert_allclose(r["error"], [.34, .4, .12, np.nan])
        self.assertEqual(r["cd"][0], r["cd"][1])
        self.assertNotEqual(r["focus"][0], r["focus"][1])
        self.assertFalse(r["valid"][3])
        self.assertTrue(np.isnan(r["cd"][3]))
        self.assertTrue(r["reason"][3])
        exact = imaging.local(c, p, 0)
        self.assertEqual(exact["error"], 0)
        self.assertAlmostEqual(r["blur"][0], exact["blur"])
        self.assertAlmostEqual(r["focus"][0], exact["focus"])
        with self.assertRaises(ValueError):
            imaging.local(c, p, 3)

    def test_scan_contract_and_exact_map(self):
        c = dict(self.c, scan12c=dict(extent="single", mesh=2, focus_step=0,
                                    samples=3, sub=3, mode="off"))
        p = scan.run(c, grid="exposure")
        log = []
        r = imaging.run(c, p, lambda f, text: log.append(f))
        self.assertEqual(log[-1], 1.)
        self.assertTrue(np.all(np.diff(log) >= 0))
        assert_allclose(r["focus"], p["ma"].ravel()+c["focus"])
        assert_allclose(r["blur"], p["msd"].ravel(), atol=1e-12)
        self.assertEqual(r["stats"]["max_error"], 0)
        i = 14
        local = imaging.local(c, p, i)
        self.assertTrue(local["valid"], local["reason"])
        for k in ("cd", "ler", "lwr", "epe"):
            self.assertAlmostEqual(r[k][i], local["metrics"]["all"][k])

    def test_column_wave_and_disabled_aberrations(self):
        delta = np.zeros((1, 13, 64))
        delta[0, 3, 3] = 1.2
        c = dict(self.c, scan_count=1, arc_delta=delta.tolist(),
                 scan12c=dict(extent="single", surface="flat", mesh=2))
        p = scan.run(c, grid="exposure")
        r = imaging.run(c, p)
        self.assertEqual(r["stats"]["unique"], 2)
        self.assertFalse(np.allclose(imaging.local(c, p, 3)["image"],
                                     imaging.local(c, p, 0)["image"]))
        c["aberration_on"] = False
        with self.assertRaisesRegex(ValueError,"不匹配"):
            imaging.run(c,p)
        self.assertEqual(imaging.run(c,scan.run(c,grid="exposure"))["stats"]["unique"], 1)

    def corrected(self):
        p = plan(np.zeros((26, 2)))
        p["valid"] = p["valid"].reshape(2, 1, 13)
        p["nce"] = p["nce"].reshape(2, 1, 13, 2)
        p.update(etc=SimpleNamespace(wave=np.zeros((13, 2, 64)),
                                     sensitivity=np.zeros((13, 2, 64, 46))),
                 commands=[None, None])
        return p

    def test_exposure_grid_and_planned_focus(self):
        for scheme in ("2", "3", "4"):
            c = dict(self.c, scan_tilt=3., aberration_on=False,
                     scan12c=dict(extent="single", scheme=scheme))
            planned = scan.run(c)
            self.assertEqual(planned["valid"].shape, (1, 65, 17))
            with self.assertRaises(ValueError):
                imaging.run(c, planned)
            p = scan.run(c, grid="exposure", planned=planned)
            self.assertEqual(p["valid"].shape, (1, 19, 13))
            grid = imaging.run(c, p)
            assert_allclose(grid["effective_focus"], p["focus_ma"].ravel(), atol=1e-11)
            assert_allclose(grid["effective_blur"],p["focus_msd"].ravel(),atol=1e-11)
            local = imaging.local(c,p,123)
            for key in ("effective_motion","effective_blur"):
                self.assertAlmostEqual(grid[key][123],local[key])
            assert_allclose(grid["focus"], p["ma"].ravel()+c["focus"], atol=1e-11)

    def test_large_pupil_switches_wave(self):
        c = dict(self.c, size=1024, source="disk")
        mask = self.mask*(1+.2j)
        power, model = imaging._corrected_engine(c, mask, None)
        for sign in (1., -1.):
            coeff = sign*np.linspace(-.1, .1, 64)
            actual = model._expand(power(coeff[1:].tobytes(), 0., 0., 11.))
            expected = optics.Optics(dict(c, coeff=coeff.tolist()), mask).image(11.)
            assert_allclose(actual, expected, atol=1e-13, rtol=0)

    def test_static_full_wave(self):
        p = self.corrected()
        wave = p["etc"].wave
        wave[4, :, 3] = [.4, -.2]
        wave[4, 1, 63] = .6
        c = dict(self.c, coeff=[.3]*64, drift_x=2, scan_tilt=4,
                 source="disk", polarization="unpolarized", scan12c=dict(focus_step=0))
        r = imaging.local(c, p, 4)
        reference = dict(c, coeff=[0]*64, scan_count=2, field_coeff=wave[4].tolist(),
                         profile="custom", weights=[1, 3])
        expected = optics.Optics(reference, self.mask).image(c["focus"])
        assert_allclose(r["image"], expected, atol=1e-13, rtol=0)
        grid = imaging.run(c, p)
        self.assertEqual(grid["stats"]["unique"], 2)
        self.assertAlmostEqual(grid["focus"][4], 5.2)
        self.assertAlmostEqual(grid["effective_focus"][4], 5.2-.05*4*np.sqrt(3)/.33**2)
        self.assertAlmostEqual(grid["cd"][4], r["cd"])

    def test_dynamic_interpolation_and_metrology(self):
        p = self.corrected()
        p["etc"].sensitivity[:, :, 3, 45] = .1
        p["etc"].sensitivity[:, :, 8, 0] = -.3
        p["time"] = np.zeros_like(p["nce"])
        p["time"][0] = [13, 10.5]
        p["time"][1] = [20.5, 23]
        p["trajectory"] = [np.array([[t], [t+2], [t+4]]) for t in (10, 20)]
        q = np.zeros((3, 46))
        q[:, 45] = [0, 2, 3]
        q[:, 0] = [1, 0, 2]
        p["commands"] = [q, q]
        c = dict(self.c, aberration_on=False, coeff=[2.]*64, scan_tilt=2,
                 scan12c=dict(focus_step=0))
        with self.assertLogs(imaging.__name__, level="INFO") as log:
            grid = imaging.run(c, p)
        self.assertIn("动态物镜", log.output[0])
        self.assertEqual(grid["stats"]["unique"], 2)
        for index, samples in [(0, [(2.5, 1), (.5, .75)]), (13, [(.5, .75), (2.5, 1)])]:
            r = imaging.local(c, p, index)
            expected = np.zeros_like(self.mask, float)
            for (dm, rigid), z, weight in zip(samples, [3.2, 5.2], [.25, .75]):
                coeff = np.zeros(64)
                coeff[3], coeff[8] = .1*dm, -.3*rigid
                cfg = dict(c, aberration_on=True, coeff=coeff.tolist(), scan_on=False)
                expected += weight*optics.Optics(cfg, self.mask).image(z)
            assert_allclose(r["image"], expected, atol=1e-13, rtol=0)
            assert_allclose(r["focuses"], [3.2, 5.2])
            z4 = .1*(.25*samples[0][0]+.75*samples[1][0])
            self.assertAlmostEqual(grid["effective_focus"][index], 4.7+4*np.sqrt(3)*z4/.33**2)
            metrics = resist.measure(c, self.mask, resist.develop(c, expected, 40))["all"]
            for key in ("cd", "ler", "lwr", "epe"):
                self.assertAlmostEqual(grid[key][index], metrics[key])
        self.assertFalse(p["etc"].wave.any())
        p["time"][1] = np.nan
        imaging.local(c, p, 0)
        with self.assertRaises(ValueError):
            imaging.local(c, p, 13)
        messages = []
        with self.assertRaises(InterruptedError):
            imaging.run(c, p, lambda f, msg: messages.append(msg),
                        lambda: any("动态物镜" in msg for msg in messages))

    def test_dynamic_zero_weight_and_constant_command(self):
        p = self.corrected()
        p["weights"] = np.array([0., 1.])
        p["time"] = np.zeros_like(p["nce"])
        p["time"][..., 0] = np.nan
        p["trajectory"] = [np.array([[0.]]), None]
        p["commands"] = [np.ones((1, 46)), None]
        p["etc"].sensitivity[:, 1, 3, 0] = .4
        grid = imaging.run(self.c, p)
        self.assertEqual(grid["stats"]["images"], 2)
        self.assertAlmostEqual(grid["effective_focus"][0], 4.2+4*np.sqrt(3)*.4/.33**2)
        self.assertAlmostEqual(grid["effective_focus"][13], 4.2)
        p["commands"][0] = np.zeros((1, 45))
        with self.assertRaises(ValueError):
            imaging.local(self.c, p, 0)

    def test_zero_weight_and_missing_target(self):
        p = plan([[4, 45]], [1, 0])
        r = imaging.run(dict(self.c, target="V"), p)
        self.assertFalse(r["valid"][0])
        self.assertTrue(r["reason"][0])
        self.assertTrue(np.isnan(r["blur"][0]))
        self.assertAlmostEqual(r["focus"][0], 8.2)
        self.assertEqual(r["stats"]["images"], 1)

    def test_complex_mask_and_logging(self):
        mask = 1j*self.mask
        p = plan([[0, 0]])
        with self.assertLogs(imaging.__name__, level="INFO") as log:
            local = imaging.local(self.c, p, 0, mask=mask)
            grid = imaging.run(self.c, p, mask=mask)
        expected = optics.Optics(self.c, mask).image(self.c["focus"])
        assert_allclose(local["image"], expected, atol=1e-13)
        self.assertTrue(local["valid"])
        self.assertAlmostEqual(grid["cd"][0], local["cd"])
        self.assertIn("有效样本 2", log.output[0])
        self.assertIn("最大离焦偏差 0 nm", log.output[-1])
        with self.assertRaises(ValueError):
            imaging.run(self.c, p, mask=[])

    def test_focus_precision(self):
        p = plan([[0, 1e-9]], [1, 1])
        c = dict(self.c, focus=1e8)
        self.assertAlmostEqual(imaging.local(c, p, 0)["blur"], 5e-10, delta=1e-24)
        c = dict(self.c, scan12c=dict(focus_step=1e-320))
        with np.errstate(over="raise", invalid="raise"):
            r = imaging.run(c, plan([[1., 2.]]))
        self.assertEqual(r["stats"]["max_error"], 0.)
        self.assertAlmostEqual(r["focus"][0], self.c["focus"]+1.75)

    def test_invalid_and_cancel(self):
        p = plan([[1, 2]])
        with self.assertRaises(InterruptedError):
            imaging.run(self.c, p, cancel=lambda: True)
        with self.assertRaises(InterruptedError):
            imaging.local(self.c, p, 0, cancel=lambda: True)
        for weights in ([1, -1], [0, 0], [np.nan, 1], [1]):
            with self.assertRaises(ValueError):
                imaging.run(self.c, dict(p, weights=weights))
        with self.assertRaises(ValueError):
            imaging.run(dict(self.c, scan12c=dict(focus_step=-1)), p)


if __name__ == "__main__":
    unittest.main()
