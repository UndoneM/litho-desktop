"""逐点自适应 RCWA 的收敛、覆盖和中断行为。"""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from litho.core import precision
from litho.imaging import layout, rcwa
from litho.imaging.rcwa_adaptive import solve_adaptive


def _matrix(h, value=0.):
    a = np.zeros((2*h+1, 2*h+1, 2, 2), complex)
    a[h, h, 0, 0] = value
    return a


def _stable(cfg, *_):
    return _matrix(cfg["rcwa_order"], 1.)


class AdaptiveRCWA(unittest.TestCase):
    def setUp(self):
        self.c = dict(size=4., na=.5, wavelength=2., rcwa_order=7)
        self.mask = np.eye(4, dtype=bool)

    def test_shifted_rim_phase_and_reset(self):
        # F=2，sx=.5 时 (-3,0) 在瞳边界，(0,-3) 在瞳外。
        c = dict(self.c, size=8., rcwa_order=20, rcwa_adaptive=True)
        calls = []

        def cancel():
            return False

        def fixed(cfg, mask, sx, sy, stop):
            self.assertIs(mask, self.mask)
            self.assertIs(cfg["rcwa_adaptive"], False)
            self.assertIs(stop, cancel)
            self.assertEqual((sx, sy), (.5, 0.))
            h = cfg["rcwa_order"]
            a = _matrix(h, 3.)
            a[h, h-3, 1, 0] = 4. if h < 5 else 4j
            a[h-3, h] = h*100.
            calls.append(a)
            return a

        matrix, info = solve_adaptive(c, self.mask, .5, 0., cancel, fixed)
        self.assertEqual(c["rcwa_order"], 20)
        self.assertIs(c["rcwa_adaptive"], True)
        self.assertEqual([r["order"] for r in info["history"]], [3, 4, 5, 6, 7])
        self.assertEqual(len(calls), 5)
        self.assertIs(matrix, calls[-1])
        self.assertEqual(matrix.shape, (15, 15, 2, 2))
        self.assertIsNone(info["history"][0]["error"])
        assert_allclose([r["error"] for r in info["history"][1:]],
                        [0., np.sqrt(32)/5, 0., 0.])
        self.assertIs(info["converged"], True)
        self.assertEqual(info["order"], 7)
        self.assertEqual(info["error"], 0.)

    def test_evanescent_orders_do_not_enter_residual(self):
        def fixed(cfg, *_):
            h = cfg["rcwa_order"]
            a = _matrix(h, 1.)
            a[h, h-1] = h  # 在物镜圆瞳内，70 度入射时在真空中倏逝。
            return a

        c = dict(self.c, angle=70.)
        _, info = solve_adaptive(c, self.mask, 0., 0., None, fixed)
        self.assertEqual(info["order"], 3)
        self.assertEqual(info["error"], 0.)
        self.assertTrue(info["converged"])

    def test_dark_field_and_roundoff(self):
        for amplitude in (0., 1e-15):
            def fixed(cfg, *_):
                h = cfg["rcwa_order"]
                return _matrix(h, (-1)**h * amplitude)

            with self.subTest(amplitude=amplitude), np.errstate(all="raise"):
                c = dict(self.c, size=1.)
                _, info = solve_adaptive(c, self.mask, 0., 0., None, fixed)
                self.assertEqual(info["required_order"], 0)
                self.assertEqual(info["order"], 3)
                self.assertTrue(info["converged"])
                self.assertLess(info["error"], .01)
                self.assertEqual(info["error"] == 0., amplitude == 0.)

    def test_relative_tolerance_and_last_matrix(self):
        def fixed(cfg, *_):
            h = cfg["rcwa_order"]
            return _matrix(h, 2.**(h-20))

        c = dict(self.c, rcwa_order=20)
        matrix, info = solve_adaptive(c, self.mask, 0., 0., None, fixed)
        self.assertIs(info["converged"], False)
        self.assertEqual(info["reason"], "order_limit")
        self.assertEqual(info["order"], 20)
        self.assertEqual(info["error"], .5)
        assert_allclose(matrix, _matrix(20, 1.))

    def test_default_one_percent_is_inclusive(self):
        def fixed(cfg, *_):
            h = cfg["rcwa_order"]
            return _matrix(h, (99 if h == 1 else 100)/128)

        for tol, order in [({}, 3), ({"rcwa_tol": .009}, 4)]:
            with self.subTest(tol=tol):
                _, info = solve_adaptive(self.c | tol, self.mask, 0., 0., None, fixed)
                self.assertEqual(info["history"][1]["error"], .01)
                self.assertIs(info["converged"], True)
                self.assertEqual(info["order"], order)

    def test_short_budget_cannot_confirm_convergence(self):
        for size, limit, error, reason in [(4., 1, None, "order_limit"),
                                           (4., 2, 0., "order_limit"),
                                           (8., 1, None, "insufficient_coverage")]:
            with self.subTest(size=size, limit=limit):
                c = dict(self.c, size=size, rcwa_order=limit)
                matrix, info = solve_adaptive(c, self.mask, 0., 0., None,
                                              lambda cfg, *_: _matrix(cfg["rcwa_order"], 1.))
                self.assertIs(info["converged"], False)
                self.assertEqual(info["reason"], reason)
                self.assertEqual(info["order"], limit)
                self.assertEqual(info["error"], error)
                assert_allclose(matrix, _matrix(limit, 1.))

    def test_cancel_before_during_and_after_solve(self):
        calls = []

        def fixed(cfg, *_):
            calls.append(cfg["rcwa_order"])
            return _matrix(calls[-1])

        for stop_at in (0, 2, 3):
            calls.clear()
            with self.subTest(stop_at=stop_at), self.assertRaises(InterruptedError):
                solve_adaptive(self.c, self.mask, 0., 0., lambda: len(calls) >= stop_at, fixed)
            self.assertEqual(len(calls), stop_at)

        def interrupted(cfg, *_):
            if cfg["rcwa_order"] == 2:
                raise InterruptedError("cancel")
            return _matrix(1)

        with self.assertRaisesRegex(InterruptedError, "cancel"):
            solve_adaptive(self.c, self.mask, 0., 0., None, interrupted)

    def test_numerical_failure_preserves_last_valid_solution(self):
        def failed(cfg, *_):
            h = cfg["rcwa_order"]
            if h == 3:
                raise np.linalg.LinAlgError("singular")
            return _matrix(h, 1.)

        a, info = solve_adaptive(self.c, self.mask, 0., 0., None, failed)
        assert_allclose(a, _matrix(2, 1.))
        self.assertFalse(info["converged"])
        self.assertEqual(info["order"], 2)
        self.assertEqual(info["reason"], "solver_failed")
        self.assertEqual(info["failed_order"], 3)
        self.assertEqual(info["message"], "singular")
        with self.assertRaises(FloatingPointError):
            solve_adaptive(self.c, self.mask, 0., 0., None, lambda *_: _matrix(1, np.nan))

    def test_validation(self):
        for key, values in [("rcwa_order", [True, 0, 21, 1.5]),
                            ("rcwa_tol", [True, 0., -.1, np.inf, np.nan, "1%"])]:
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    solve_adaptive({**self.c, key: value}, self.mask, 0., 0., None,
                                   lambda *_: self.fail("参数错误仍调用定阶求解器"))

    def test_dense_stripes_match_full_six_at_all_foci(self):
        from tools import verify_rcwa21 as verify

        mask = verify.patterns()["密集条纹"]
        c = dict(verify.BASE, compute_backend="cpu", rcwa_tol=.01, **verify.METHODS["adaptive"])
        images, result = verify.measure(c, mask, 1)
        info = result["solver"]
        self.assertEqual((info["peak_order"], info["guard_order"]), (6, 18))
        self.assertEqual(info["order"], 6)
        self.assertFalse(info["converged"])
        self.assertIn("未确认收敛", info["warning"])
        self.assertGreater(info["error"], .7)
        reference, _ = verify.measure(dict(c, rcwa_adaptive=False, rcwa_order=6), mask, 1)
        assert_allclose(images, reference, atol=1e-12, rtol=1e-10)

    def test_remote_peak_blocks_flat_residual_but_not_weak_tail(self):
        x = np.arange(128)
        dense = ((x + .5)*6/128) % 1 < .5
        for mask in (dense[None, :], (~dense)[:, None]):
            for limit in (5, 10, 20):
                with self.subTest(shape=mask.shape, limit=limit):
                    c = dict(self.c, rcwa_order=limit)
                    matrix, info = solve_adaptive(c, mask, 0., 0., None, _stable)
                    self.assertEqual((info["peak_order"], info["guard_order"]), (6, 18))
                    self.assertEqual(info["order"], min(limit, 18))
                    self.assertEqual(matrix.shape[0], 2*info["order"] + 1)
                    self.assertEqual(info["converged"], limit >= 18)
                    self.assertEqual("warning" in info, limit < 18)

    def test_post_peak_requires_two_new_harmonics(self):
        # 四次重复的二值条纹，原胞只含一个可分辨非零频率。
        mask = np.tile([0, 0, 1, 1], (16, 4))
        for limit in (4, 8, 11, 12):
            with self.subTest(limit=limit):
                c = dict(self.c, rcwa_order=limit)
                a, info = solve_adaptive(c, mask, 0., 0., None, _stable)
                self.assertEqual((info["peak_order"], info["guard_order"]), (4, 4))
                self.assertEqual(info["order"], limit)
                self.assertEqual(a.shape[0], 2*limit + 1)
                self.assertEqual(info["converged"], limit == 12)
                if limit == 11:
                    self.assertFalse(info["history"][-1]["effective"])
                    self.assertIn("未确认收敛", info["warning"])

    def test_distinct_repeats_on_two_axes(self):
        mask = np.tile([[1, 0], [0, 0]], (2, 3))
        for a in (mask, mask.T):
            _, info = solve_adaptive(self.c, a, 0., 0., None, _stable)
            self.assertEqual(info["peak_order"], 3)
            self.assertEqual([r["order"] for r in info["history"]], [1, 2, 3, 4, 6])
            self.assertTrue(info["converged"])

    def test_spectral_guard_symmetry(self):
        # 只检查实 FFT 半谱内的邻居时，转置前会误选三阶峰。
        mask = np.array([[0, 1, 1], [1, 1, 0], [0, 0, 0], [1, 0, 1],
                         [0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]])
        for a in (mask, mask.T, 1-mask, np.roll(mask, (3, 7), axis=(0, 1))):
            _, info = solve_adaptive(self.c, a, 0., 0., None, _stable)
            self.assertEqual((info["peak_order"], info["guard_order"]), (2, 2))

    def test_single_pixel_breaks_repetition(self):
        mask = np.tile([0, 0, 1, 1], (16, 4))
        mask[0, 0] = 1
        _, info = solve_adaptive(self.c, mask, 0., 0., None, _stable)
        self.assertEqual(info["peak_order"], 4)
        self.assertEqual([r["order"] for r in info["history"]], [1, 2, 3, 4, 5, 6])
        self.assertTrue(info["converged"])

    def test_benchmark_tiled_2x2_needs_two_even_steps(self):
        base = precision.benchmark()
        mask = np.tile(layout.raster(base), (2, 2))
        for limit in (19, 20):
            c = dict(base, size=2*base["size"], n=len(mask), rcwa_order=limit,
                     rcwa_tol=.01, compute_backend="cpu")
            a, info = solve_adaptive(c, mask, 0., 0., None, rcwa.solve)
            self.assertEqual(info["order"], limit)
            self.assertEqual(info["converged"], limit == 20)
            self.assertEqual(info["history"][-1]["effective"], limit == 20)
            self.assertEqual(info["history"][-2]["order"], 18)
            self.assertLess(info["history"][-2]["error"], .01)
            assert_allclose(a, rcwa.solve(c, mask, 0., 0.), atol=1e-12)

    def test_uniform_masks_need_no_spectral_guard(self):
        for value in (0, 1):
            mask = np.full((13, 17), value)
            _, info = solve_adaptive(self.c, mask, 0., 0., None, rcwa.solve)
            self.assertEqual((info["peak_order"], info["guard_order"]), (0, 0))
            self.assertTrue(info["converged"])
            self.assertEqual(info["order"], 3)

    def test_real_pattern_matches_fixed_orders(self):
        c = dict(size=48., na=.33, wavelength=13.5, rcwa_order=4, rcwa_tol=1e-6)
        mask = np.indices((16, 16)).sum(axis=0) < 14
        sx, sy = .4, -.2
        matrix, info = solve_adaptive(c, mask, sx, sy, None, rcwa.solve)
        # 独立枚举该偏轴照明下通过物镜的四个级次。
        j = np.array([0, 0, 1, 1])
        i = np.array([-1, 0, -1, 0])
        previous = rcwa.solve(dict(c, rcwa_order=3), mask, sx, sy)[3+j, 3+i]
        expected = rcwa.solve(c, mask, sx, sy)
        current = expected[4+j, 4+i]
        self.assertFalse(info["converged"])
        self.assertEqual(info["order"], 4)
        assert_allclose(matrix, expected, atol=1e-12)
        self.assertAlmostEqual(info["error"], np.linalg.norm(current-previous)/np.linalg.norm(current))
