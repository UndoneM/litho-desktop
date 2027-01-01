"""二维狭缝光强在轨迹、物镜和两个点阵上的数值检查。"""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose as close, assert_array_equal as equal

import litho.scanning.etc_optics as etc_optics
import litho.scanning.scan as scan


X = np.arange(-12., 13., 2.)


def slit():
    # 不同列亮点数与总光强均不同，可区分先插值和先归一化。
    j = np.arange(13)
    a = np.eye(5)[:, j % 5]*(1+j)
    a[1, 1::2] += 2
    return a


def expected_weights(a, nx, sub=1):
    x = np.linspace(-12., 12., nx)
    normalized = a/a.sum(axis=0)
    w = np.array([np.interp(x, X, row) for row in normalized]).T
    return np.repeat(w/sub, sub, axis=1)


def check_stats(grid, values, w, prefix=''):
    mean = (values*w).sum(axis=-1)
    msd = np.sqrt(((values-mean[..., None])**2*w).sum(axis=-1))
    msd[..., np.count_nonzero(w, axis=1) == 1] = np.nan
    close(grid[prefix+'ma'], mean, atol=2e-11, rtol=0, equal_nan=True)
    close(grid[prefix+'msd'], msd, atol=2e-11, rtol=0, equal_nan=True)


class Scan2DWeights(unittest.TestCase):
    def test_gain_does_not_leak_to_neighboring_scan_lines(self):
        a = slit()
        scaled = a * (2.**np.arange(-6,7))
        p = dict(extent='single', scheme='4', sub=3, surface='poly', slit_map_on=True)
        results=[]
        for rows in (a, scaled):
            c = dict(scan12c=dict(p, slit_map=rows.tolist()), scan_tilt=35., coeff=.05*np.sin(np.arange(64)))
            plan = scan.run(c)
            results.append((plan,scan.run(c,grid='exposure',planned=plan)))
        for original, rescaled in zip(*results):
            for key in ('weights_by_x','ma','msd','focus_ma','focus_msd','commands','trajectory'):
                equal(original[key],rescaled[key])

    def test_map_switch_requires_bool(self):
        for value in (0, 1, None, '', 'false', [], {}, np.bool_(True)):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'slit_map_on'):
                scan.options(dict(scan12c=dict(slit_map_on=value, slit_map=slit())))

    def test_disabled_and_identical_columns_preserve_shared_profile(self):
        p = dict(extent='single', surface='poly', scheme='4', sub=3,
                 profile='custom', weights='0,2,5,1,0')
        c = dict(scan12c=p, scan_tilt=7., coeff=.1*np.sin(np.arange(64)))
        with patch.object(scan, 'column_weights', side_effect=AssertionError):
            original = scan.run(c)
            off = dict(c, scan12c=dict(p, slit_map_on=False, slit_map=[[0]]))
            disabled = scan.run(off, grid='exposure', planned=original)
            self.assertIs(disabled['planning'], original)
        a = np.tile([0., 2., 5., 1., 0.], (13, 1)).T
        mapped = dict(c, scan12c=dict(p, slit_map_on=True, slit_map=a, weights='旧文本无效'))
        exposure = scan.run(mapped, grid='exposure', planned=original)
        self.assertIsNot(exposure['planning'], original)
        for shared, separate in [(original, exposure['planning']), (disabled, exposure)]:
            for key in ('weights', 'weights_by_x', 'time', 'nce', 'ma', 'msd',
                        'focus_ma', 'focus_msd', 'trajectory', 'commands'):
                equal(shared[key], separate[key])
            equal(shared['etc'].static, separate['etc'].static)

    def test_clipped_forward_reverse_and_empty_fields(self):
        a = slit()
        p = dict(extent='custom', centers=[[137., 78.], [-137., 78.], [0., 0.], [162.5, 0.]],
                 route='alternate', scheme='4', surface='poly', mirror_gain=0., dm_gain=0.,
                 slit_map_on=True, slit_map=a, profile='custom', weights='')
        c = dict(scan12c=p, scan_tilt=7., focus=3.)
        plan = scan.run(c)
        exposure = scan.run(c, grid='exposure', planned=plan)
        self.assertIs(exposure['planning'], plan)
        for grid, nx in [(plan, 17), (exposure, 13)]:
            w = expected_weights(a, nx)
            close(grid['weights_by_x'], w, atol=1e-15)
            equal(grid['weights'], grid['weights_by_x'][nx//2])
            equal(grid['weights'], scan.illumination(grid['settings'])[1])
            equal(np.isfinite(grid['nce']).all(axis=-1), grid['valid'])
            self.assertFalse(grid['valid'][-1].any())
            equal(grid['commands'][-1], 0.)
            for i, field in enumerate(grid['fields'][:2]):
                self.assertEqual(field.sign, (-1)**i)
                t = grid['time'][i, grid['valid'][i]]
                self.assertTrue(t.size and np.all((t >= field.start) & (t <= field.end)))
                self.assertTrue(np.all(field.sign*np.diff(t, axis=-1) < 0))
            check_stats(grid, grid['nce'], w)
            check_stats(grid, grid['nce']+3.+7.*grid['pos'], w, 'focus_')

    def test_full_wafer_reuses_grid_weights(self):
        a = slit()
        p = dict(extent='96', route='alternate', surface='poly', slit_map_on=True,
                 slit_map=a.tolist(), profile='custom', weights='')
        c = dict(scan12c=p, scan_tilt=5.)
        with patch.object(scan, 'column_weights', wraps=scan.column_weights) as sample:
            plan = scan.run(c)
            p['weights'] = '隐藏的一维分布'
            exposure = scan.run(c, grid='exposure', planned=plan)
            self.assertIs(exposure['planning'], plan)
            self.assertEqual(sample.call_count, 2)  # 每个网格一次，不随场数增加。
        for grid, nx in [(plan, 17), (exposure, 13)]:
            self.assertEqual(grid['weights_by_x'].shape, (nx, 5))
            check_stats(grid, grid['nce'], expected_weights(a, nx))
        # 每场中心行的五个共址点共用一条轨迹和相同的物理列。
        for key in ('ma', 'msd', 'focus_ma', 'focus_msd'):
            close(plan[key][:, 32, ::4], exposure[key][:, 9, ::3], atol=1e-10, equal_nan=True)

    def test_weighted_stage_fit_across_chunks_and_map_edit(self):
        a = slit()
        p = dict(extent='single', surface='poly', poly='2,0,200\n0,1,1500\n2,1,300\n0,3,60',
                 smooth=0., sub=6, slit_map_on=True, slit_map=a)
        c = dict(scan12c=p)
        plan = scan.run(c)
        # 1105 × 30 个样本跨多个拟合块。无平滑项时，残差对常数和 X 应加权正交。
        w = expected_weights(a, 17, 6)
        close(plan['weights_by_x'], w, atol=1e-15)
        check_stats(plan, plan['nce'], w)
        ma = (plan['nce']*w).sum(axis=-1)
        self.assertLess(abs(ma.mean()), 1e-8)
        self.assertLess(abs((ma*plan['x']).mean()), 1e-8)
        a[:, 0] = [0, 0, 0, 0, 1]
        exposure = scan.run(c, grid='exposure', planned=plan)
        self.assertIsNot(exposure['planning'], plan)
        close(exposure['weights_by_x'], expected_weights(a, 13, 6))
        self.assertGreater(np.max(abs(exposure['trajectory'][0]-plan['trajectory'][0])), 1e-4)

    def test_static_uses_original_thirteen_columns(self):
        # 单个执行器的 Z4 响应，直接求加权岭回归解析解。
        a = slit()
        j, i = np.indices(a.shape)
        response = 1.+.1*j**2+.01*i**2
        g = np.zeros((5, 13, 64, 30))
        g[..., 3, 0] = response
        arc = np.zeros((5, 13, 64))
        arc[..., 3] = .03*(j-2)*(i+1)
        p = dict(extent='single', scheme='2', slit_map_on=True, slit_map=a,
                 objective_matrix=dict(units='normalized', values=g.tolist()))
        c = dict(scan12c=p, scan_count=5, arc_delta=arc)
        exposure = scan.run(c, grid='exposure')
        w = a/a.sum(axis=0)/13
        q = -np.sum(w*response*arc[..., 3])/(np.sum(w*response**2)+.002)
        for grid in (exposure['planning'], exposure):
            close(grid['etc'].static[0], q, atol=1e-13, rtol=0)
            equal(grid['etc'].static[1:], 0.)
        a[:, 4] = 0
        with self.assertRaises(ValueError):
            scan.run(c)
        with self.assertRaises(ValueError):
            etc_optics.prepare({}, dict(scheme='2'), X, exposure['pos'], a.T)

    def test_dynamic_dose_at_time_nodes_and_focus_on_both_grids(self):
        a = slit()
        p = dict(extent='custom', centers=[[-137., 78.]], scheme='4', surface='poly',
                 mirror_gain=0., z_limit=0., x_limit=0., y_limit=0., slit_map_on=True, slit_map=a)
        c = dict(scan12c=p, scan_tilt=7., focus=3.1)
        plan = scan.run(c)
        exposure = scan.run(c, grid='exposure', planned=plan)
        t = plan['trajectory'][0][:, 0]
        dt = (t[-1]-t[0])/(len(t)-1)
        # 逐时间节点用三角核积分，独立核对正向分配到相邻节点的剂量与残差。
        w = expected_weights(a, 17)
        r = plan['nce'][0]+3.1+7.*plan['pos']
        lit = np.zeros((len(t), *w.shape))
        err = np.zeros_like(lit)
        for k, tk in enumerate(t):
            blend = np.maximum(0., 1-abs(plan['time'][0]-tk)/dt)
            lit[k] = np.nansum(blend, axis=0)*w
            err[k] = np.nansum(blend*r, axis=0)*w
        np.divide(err, lit, where=lit > 0, out=err)
        cmd = plan['etc'].solve(err, lit, dt)
        self.assertGreater(abs(cmd).max(), .01)
        close(plan['commands'][0], cmd, atol=1e-11, rtol=0)
        self.assertIs(exposure['commands'][0], plan['commands'][0])
        for grid, nx in [(plan, 17), (exposure, 13)]:
            focus = grid['nce']+3.1+7.*grid['pos']
            for x, column in enumerate(grid['etc'].sensitivity):
                for s, z4 in enumerate(column[:, 3]):
                    dz = np.interp(grid['time'][0, :, x, s], t, cmd @ z4)
                    focus[0, :, x, s] -= 4*np.sqrt(3)/.33**2*dz
            check_stats(grid, focus, expected_weights(a, nx), 'focus_')


if __name__ == '__main__':
    unittest.main()
