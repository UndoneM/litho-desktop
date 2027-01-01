"""V1.84 自定义物镜矩阵。期望值不调用矩阵模块、ETC 插值或指令采样器。"""
import unittest

import numpy as np
from numpy.testing import assert_allclose as close, assert_array_equal

import litho.scanning.etc_optics as etc_optics
import litho.imaging.layout as layout
import litho.imaging.optics as optics
import litho.scanning.scan as scan
import litho.scanning.wafer_imaging as imaging


K = 4*np.sqrt(3)/.33**2


def spec(values, units="normalized"):
    return dict(units=units, values=values.tolist())


def config(scheme, **settings):
    p = dict(extent="single", surface="flat", scheme=scheme, focus_step=0.)
    p.update(settings)
    return dict(n=128, pattern="H", source="point", na=.33, scan12c=p)


class ObjectiveOptics(unittest.TestCase):
    def test_constant_physical_strokes_and_dm_replacement(self):
        # 每列选择不同的 Fringe 行，以便发现列交换、漏乘和重复换算。
        physical = np.zeros((64, 46))
        physical[1:47] = np.diag(np.linspace(-.02, .07, 46))
        expected = physical * ([100, 100, 50, 2, 2, 5]*5 + [1]*16)
        for values, units in [(physical, "physical"), (expected, "normalized")]:
            with self.subTest(units=units):
                p = dict(scheme="4", objective_matrix=spec(values, units), dm_gain=0.)
                a = etc_optics.prepare({}, p, [-13, -1.3, 12.9], [-1, .27], [1, 2])
                close(a.sensitivity[..., 1:, :],
                      np.broadcast_to(expected[1:], (3, 2, 63, 46)), atol=1e-14, rtol=0)

    def test_30_columns_keep_analytic_dm(self):
        x, y = np.array([-13., 1.5, 13.]), np.array([-.97, .33, .9])
        for gain, shape in [(0., (64, 30)), (.37, (5, 13, 64, 30))]:
            g = np.zeros(shape)
            g[..., 6, 28] = -.35
            p = dict(scheme="4", dm_gain=gain, objective_matrix=spec(g))
            a = etc_optics.prepare({}, p, x, y, np.ones(3))
            expected = np.zeros_like(a.sensitivity)
            expected[..., 6, 28] = -.35
            for j in range(16):
                u, v = -1+2*(j % 4)/3, -1+2*(j // 4)/3
                r2 = (x[:, None]/13-u)**2 + (y-v)**2
                expected[:, :, 3, 30+j] = gain*np.exp(-r2/.36)
            close(a.sensitivity, expected, atol=1e-15, rtol=0)
            self.assertEqual(a.dim, 16 if gain else 0)

    def test_bilinear_clamp_and_weighted_static_on_fixed_grid(self):
        # 非线性节点值区分双线性插值和直接计算曲面。静态只拟合刚体。
        j, i = np.indices((5, 13))
        nodes = 1 + .01*i**2 + .2*j**2 - .03*i*j
        g = np.zeros((5, 13, 64, 46))
        g[..., 63, 29] = nodes/5  # M6_Rz，物理单位
        g[..., 3, 30] = -nodes
        g[..., 63, 45] = 100.
        g[..., 0, 29] = 1e4
        p = dict(scheme="4", objective_matrix=spec(g, "physical"), dm_gain=.31)
        c = dict(coeff=50*np.eye(64)[0]+.4*np.eye(64)[63])
        x = [-13, -11.5, 3, 12, 13]
        y = [-1, -.7, 0, .6, 1]
        w = np.array([1, 0, 2, 4, 3])
        a = etc_optics.prepare(c, p, x, y, w)
        rows = np.array([nodes[0], .75*nodes[0]+.25*nodes[1], nodes[2],
                         .5*(nodes[3]+nodes[4]), nodes[4]])
        expected = np.array([rows[:, 0], .75*rows[:, 0]+.25*rows[:, 1],
                             .5*(rows[:, 7]+rows[:, 8]), rows[:, 12], rows[:, 12]])
        close(a.sensitivity[..., 63, 29], expected, atol=1e-13, rtol=0)
        close(a.sensitivity[..., 3, 30], -expected, atol=1e-13, rtol=0)
        q = -.4*(w @ rows.mean(1))/(w @ (rows**2).mean(1)+.002*w.sum())
        close(a.static, q*np.eye(30)[29], atol=1e-12, rtol=0)
        close(a.wave[..., 63], .4+expected*q, atol=1e-12, rtol=0)

    def test_single_channel_dynamic_sign_and_regularization(self):
        # 两点反对称，局部调焦均值恒零，单列投影梯度一步即达解。
        for channel, mode, response in [(7, 1, .5), (29, 2, -.5), (45, 3, .2)]:
            with self.subTest(channel=channel):
                g = np.zeros((5, 13, 64, 46))
                g[0, :, mode, channel] = -response
                g[4, :, mode, channel] = response
                p = dict(scheme="4", objective_matrix=spec(g), dm_gain=0., mirror_reg=8.)
                a = etc_optics.prepare(dict(drift_x=1., drift_y=1.), p, [0], [-.8, .8], [1, 1])
                r = np.array([[[-1., 1.]]]*3)
                q = np.zeros((3, 46))
                if mode == 3:
                    z = K*response
                    q[1, channel] = -z/(z*z+2*8*.05)
                else:
                    xy = 2*response/.33
                    q[1, channel] = -8*.8*xy/(8*xy**2+2*8)
                close(a.solve(r, np.ones_like(r), 100.), q, atol=1e-12, rtol=0)


class ObjectiveScan(unittest.TestCase):
    def test_schemes_and_dm_rate_disable(self):
        g = np.zeros((64, 46))
        g[3, 2], g[3, 45] = .5, -.25
        g[0, 2] = 1e5
        static = -.2*.5/(.5**2+.002)
        # 固定双台，使 Z4 符号和静态、动态叠加可直接从离焦读出。
        results = {}
        for scheme, rate in [(s, 30.) for s in "01234"]+[("4", 0.)]:
            with self.subTest(scheme=scheme, dm_rate=rate):
                c = config(scheme, objective_matrix=spec(g), dm_rate=rate, dm_gain=0.,
                           z_limit=0., x_limit=0., y_limit=0., samples=1)
                c.update(coeff=(.2*np.eye(64)[3]+9*np.eye(64)[0]).tolist(), focus=18.)
                plan = scan.run(c)
                results[scheme, rate] = plan
                z4 = .2
                if scheme in "01":
                    self.assertIsNone(plan["etc"])
                else:
                    close(plan["etc"].static, static*np.eye(30)[2], atol=1e-12)
                    z4 += .5*static
                cmd = plan["commands"][0]
                if scheme in "012":
                    self.assertIsNone(cmd)
                else:
                    self.assertLess(cmd[:, 2].min(), -.001)
                    if scheme == "4" and rate:
                        self.assertGreater(cmd[:, 45].max(), .001)
                    else:
                        assert_array_equal(cmd[:, 30:], 0.)
                    t = plan["trajectory"][0][:, 0]
                    z4 += np.interp(plan["time"][..., 0], t, .5*cmd[:, 2]-.25*cmd[:, 45])
                close(plan["focus_ma"], 18.+K*z4, atol=1e-11, rtol=0)
        close(results["3", 30.]["commands"], results["4", 0.]["commands"], atol=1e-13)

    def test_exposure_reuses_commands_and_propagates_full_wave_once(self):
        g = np.zeros((5, 13, 64, 46))
        x = np.arange(-12, 13, 2)
        y = np.arange(-2, 3)[:, None]*.4
        g[..., 4, 0] = .4
        g[..., 0, 0] = -1000.
        g[..., 0, 45] = 2000.
        g[..., 3, 45] = .2+.01*x+.3*y+.005*x*y
        g[..., 1, 45] = -.08
        g[..., 2, 45] = .06
        g[..., 8, 45] = .7
        c = config("4", objective_matrix=spec(g), profile="custom", samples=3,
                   weights="1,2,3", dm_gain=.04, z_limit=0., x_limit=0., y_limit=0.)
        c.update(coeff=(.12*np.eye(64)[4]).tolist(), focus=7., scan_tilt=14.)
        plan = scan.run(c)
        exp = scan.run(c, grid="exposure", planned=plan)
        self.assertIs(exp["planning"], plan)
        cmd = plan["commands"][0]
        assert_array_equal(exp["commands"][0], cmd)
        self.assertGreater(abs(cmd[:, 45]).max(), .01)
        assert_array_equal(cmd[:, :45], 0.)
        pos = np.array([-2/3, 0., 2/3])
        weights = np.array([1., 2., 3.])/6
        for grid in (plan, exp):
            xx = grid["x"][..., None]
            dm = np.interp(grid["time"], plan["trajectory"][0][:, 0], cmd[:, 45])
            z4 = (.2+.01*xx+.3*pos+.005*xx*pos)*dm
            focus = 7.+14.*pos+K*z4
            mean = focus @ weights
            blur = np.sqrt((focus-mean[..., None])**2 @ weights)
            close(grid["focus_ma"], mean, atol=2e-11, rtol=0)
            close(grid["focus_msd"], blur, atol=2e-11, rtol=0)

        index = 9*13+10
        local = imaging.local(c, exp, index)
        full = imaging.run(c, exp)
        close(full["effective_focus"], mean.ravel(), atol=2e-11, rtol=0)
        close(full["effective_blur"], blur.ravel(), atol=2e-11, rtol=0)
        q = dm[0, 9, 10]
        self.assertGreater(np.ptp(q), 1e-6)
        lateral = 2/.33*.1*np.sqrt(weights @ (q-weights@q)**2)
        self.assertAlmostEqual(local["effective_motion"], lateral, places=11)
        mask = layout.raster(c)
        image = np.zeros(mask.shape)
        for j, weight in enumerate(weights):
            coeff = np.zeros(64)
            coeff[4] = .12-.4*(.12*.4/(.4**2+.002))
            coeff[[1, 2, 3, 8]] = [-.08*q[j], .06*q[j], z4[0, 9, 10, j], .7*q[j]]
            model = optics.Optics(dict(c, scan_on=False, coeff=coeff.tolist()), mask)
            image += weight*model.image(7.+14.*pos[j])
        close(local["image"], image, atol=1e-12, rtol=0)

    def test_in_place_matrix_change_invalidates_plan_and_image(self):
        g = np.zeros((64, 30))
        g[3, 0] = .01
        matrix = spec(g)
        c = config("2", objective_matrix=matrix)
        c["coeff"] = (.2*np.eye(64)[3]).tolist()
        plan = scan.run(c)
        for key, response in [("units", 1.), ("values", -1.)]:
            old = scan.run(c, grid="exposure", planned=plan)
            if key == "values":
                matrix["values"][3][0] *= -1
            else:
                matrix["units"] = "physical"
            with self.assertRaises(ValueError):
                imaging.local(c, old, 123)
            new = scan.run(c, grid="exposure", planned=plan)
            self.assertIsNot(new["planning"], plan)
            plan = new["planning"]
            self.assertAlmostEqual(plan["etc"].static[0], -.2*response/(response**2+.002))

    def test_invalid_custom_input_cannot_fall_back_to_nominal(self):
        for bad in (spec(np.zeros((63, 30))), spec(np.zeros((64, 46)), "unknown")):
            with self.subTest(units=bad["units"]), self.assertRaises(ValueError):
                scan.run(config("2", objective_matrix=bad))

    def test_missing_and_none_preserve_original_model(self):
        c = config("4", dm_gain=.23)
        c.update(coeff=(.1*np.eye(64)[3]).tolist(), scan_tilt=3.)
        a = scan.run(c)
        c["scan12c"]["objective_matrix"] = None
        b = scan.run(c)
        for key in ("commands", "nce", "focus_ma", "focus_msd"):
            assert_array_equal(a[key], b[key])
        assert_array_equal(a["etc"].sensitivity, b["etc"].sensitivity)
        # 规划列 x=1.5 mm 仍使用原连续多项式，不能从相邻整数节点线性插值。
        self.assertAlmostEqual(b["etc"].sensitivity[9, 2, 3, 15],
                               0.04439173843334466, places=14)


if __name__ == "__main__":
    unittest.main()
