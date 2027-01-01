"""重叠局部周期求解的几何、复振幅和预算回归。"""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from litho.core import precision
from litho.imaging import compute_backend, em_response, optics, rcwa
from litho.imaging.rcwa_tiles import solve_tiles, tile_geometry


def _spectrum(field, h):
    orders = np.arange(-h, h+1)
    return np.fft.ifft2(field, axes=(0, 1))[np.ix_(orders, orders)]


class RCWATiles(unittest.TestCase):
    def setUp(self):
        self.c = dict(rcwa_method="tiles", size=120., rcwa_tile_nm=60., rcwa_overlap=.25,
                      n=24, rcwa_order=2, rcwa_adaptive=False, compute_backend="cpu")
        self.source = (.37, -.2)
        self.mask = np.random.default_rng(21).integers(2, size=(24, 24), dtype=np.uint8)

    def test_geometry(self):
        self.assertEqual(tile_geometry(self.c, 24), (12, 3, 4))
        self.assertEqual(tile_geometry(dict(self.c, size=60.), 24), (24, 0, 1))
        for n in (37, 128, 4096):
            for ratio in (.05, .2, .4):
                c = dict(self.c, size=257., n=n, rcwa_overlap=ratio)
                side, margin, count = tile_geometry(c, n)
                self.assertLessEqual(c["size"]*side/n, c["rcwa_tile_nm"])
                self.assertGreater(c["size"]*(side+1)/n, c["rcwa_tile_nm"])
                self.assertGreaterEqual(margin, 1)
                core = side-2*margin
                self.assertLess((count-1)*core, n)
                self.assertGreaterEqual(count*core, n)
                beams = [self.source, (0., 0.)]
                local = dict(c, size=c["size"]*side/n)
                assert_array_equal(precision.solver_orders(c, beams), precision.required_orders(local, beams))

    def test_single_tile_matches_full_complex_spectrum(self):
        for method in ("tiles", "hybrid"):
            c = dict(self.c, size=50., rcwa_method=method)
            expected = rcwa.solve(dict(c, rcwa_method="full"), self.mask, *self.source)
            actual, info = solve_tiles(c, self.mask, *self.source, None, rcwa.solve)
            self.assertEqual(info, dict(total_tiles=1, strict_tiles=1))
            assert_allclose(actual, expected[1:4, 1:4], atol=1e-13)

    def test_repeated_cell_matches_full_rcwa_across_seams(self):
        # 图案在两个方向均重复两次，全域解仅激发偶数级。局部窗口原点
        # 落在不同像素，拼合后奇数级应相消。大条纹同时检验跨行带拼接。
        for n, size, order in ((32, 120., 2), (576, 256., 4)):
            c = dict(self.c, n=n, size=size, rcwa_tile_nm=size/2, rcwa_order=order)
            y, x = np.ogrid[:n, :n]
            mask = (y % (n//2) < n//7) & (x % (n//2) < (n//5 if n == 32 else n))
            actual, _ = solve_tiles(c, mask, *self.source, None, rcwa.solve)
            full = dict(c, rcwa_method="full", rcwa_order=2*order)
            reference = rcwa.solve(full, mask, *self.source)
            start = (len(reference)-len(actual))//2
            crop = slice(start, start+len(actual))
            assert_allclose(actual, reference[crop, crop], atol=2e-12, rtol=0)

    def test_uneven_spacing_wrap_and_multiple_overlaps(self):
        # 奇数边长保留全部可分辨频率。每个局部复场都是同一个非对称全域场的切片。
        n = 37
        c = dict(self.c, n=n, size=137., rcwa_tile_nm=57., rcwa_overlap=.4,
                 rcwa_adaptive=True, compute_backend="auto")
        side, margin, count = tile_geometry(c, n)
        self.assertEqual((side, margin, count), (15, 6, 13))
        mask = np.random.default_rng(3).integers(2, size=(n, n))
        levels = np.array([[[1j, 2-3j], [4., -.2j]], [[-1j, -4j], [3+2j, 1.]]])
        calls = []

        def cancel():
            return False

        def local(cfg, a, sx, sy, stop):
            self.assertIs(stop, cancel)
            self.assertEqual((sx, sy), self.source)
            self.assertEqual(cfg, dict(c, rcwa_method="full", n=side, size=c["size"]*side/n))
            self.assertEqual(a.shape, (side, side))
            if not calls:
                indices = (np.arange(side)-margin) % n
                assert_array_equal(a, mask[np.ix_(indices, indices)])
            calls.append(1)
            return _spectrum(levels[a], side//2)

        def cpu(a, cfg, inverse=False):
            self.assertEqual(cfg["compute_backend"], "auto")
            return (np.fft.ifft2 if inverse else np.fft.fft2)(a)

        with patch.object(compute_backend, "fft2", side_effect=cpu):
            actual, info = solve_tiles(c, mask, *self.source, cancel, local)
        self.assertEqual(info["total_tiles"], count**2)
        self.assertEqual(info["strict_tiles"], len(calls))
        self.assertEqual(len(calls), count**2)
        h = int(precision.required_orders(c, [self.source])[0])
        assert_allclose(actual, _spectrum(levels[mask], h), atol=2e-14, rtol=0)

    def test_high_local_orders_never_fold_back(self):
        # 正负 Nyquist 及高于 Nyquist 的局部级次，取模会污染低阶甚至零级。
        for side in (11, 12):
            c = dict(self.c, rcwa_tile_nm=side*5.)
            calls = []

            def local(*_):
                h = side + len(calls) % 2
                calls.append(h)
                a = np.full((2*h+1, 2*h+1, 2, 2), 123+45j)
                keep = (side-1)//2
                a[h-keep:h+keep+1, h-keep:h+keep+1] = 0
                a[h, h] = 2-3j
                return a

            actual, _ = solve_tiles(c, self.mask, *self.source, None, local)
            expected = np.zeros_like(actual)
            expected[len(actual)//2, len(actual)//2] = 2-3j
            assert_allclose(actual, expected, atol=2e-14, rtol=0)

    def test_hybrid_selects_edges_and_blends_complex_residual(self):
        c = dict(self.c, rcwa_method="hybrid", rcwa_fraction=.01, mask_height=41.)
        # 最复杂的块位于 [3:15, 9:21]，其余块也含有边缘。预算只够一块。
        y, x = np.indices((24, 24))
        mask = (x < 2).astype(int)
        region = np.s_[3:15, 9:21]
        mask[region] = (x[region]+y[region]) % 2
        strict = np.array([[1j, -2+3j], [.5j, -4j]])

        def local(cfg, a, *_):
            assert_array_equal(a, mask[region])
            m = np.zeros((3, 3, 2, 2), complex)
            m[0, 2] = strict
            return m

        actual, info = solve_tiles(c, mask, *self.source, None, local)
        self.assertEqual(info, dict(total_tiles=16, strict_tiles=1))
        full = dict(c, rcwa_method="full", rcwa_order=1)
        dark = rcwa.solve(full, np.zeros_like(mask), *self.source)[1, 1]
        clear = rcwa.clear(full, *self.source)
        field = np.array([dark, clear])[mask]
        # 等间距、每侧 1/4 的正弦平方窗，邻窗逐点互补。
        w = np.sin(np.pi*(np.arange(12)+.5)/12)**2
        phase = np.exp(2j*np.pi*((y[region]-3)-(x[region]-9))/12)
        correction = phase[..., None, None]*strict - field[region]
        field[region] += np.outer(w, w)[..., None, None]*correction
        h = int(precision.required_orders(c, [self.source])[0])
        assert_allclose(actual, _spectrum(field, h), atol=1e-13, rtol=0)

    def test_stripes_preserve_translation_with_partial_budget(self):
        # 同分时严格块集中在部分行。校正后图像仍应沿 y 恒定，x 保留 16 次重复。
        c = dict(precision.benchmark(), size=1024., n=512, source="point", rcwa_order=5,
                 rcwa_tile_nm=128., rcwa_overlap=.25, rcwa_fraction=.3, compute_backend="cpu")
        mask = np.tile((np.arange(512)//16) % 2, (512, 1))
        for method, strict in (("hybrid", 77), ("tiles", 256)):
            cfg = dict(c, rcwa_method=method)
            matrix, info = em_response.solve_mask(cfg, mask, 0., 0.)
            self.assertEqual((info["strict_tiles"], info["total_tiles"]), (strict, 256))
            self.assertEqual(matrix.shape, (51, 51, 2, 2))
            my, mx = np.ogrid[-25:26, -25:26]
            assert_array_equal(matrix[(my != 0) | (mx % 16 != 0)], 0)
            self.assertGreater(np.linalg.norm(matrix[25, 25+16]), .1)
            image = optics.Optics(cfg, mask).image()
            self.assertLess(image.std(axis=0).max(), 1e-12)
            self.assertGreater(image.std(axis=1).max(), .1)
            assert_allclose(image[:, 32:], image[:, :-32], atol=1e-12, rtol=0)

    def test_exact_periods_and_single_defect_at_wrap(self):
        # 两轴周期不同，第一行全暗。斜入射的载波不能改变整数级次筛选。
        mask = np.zeros((42, 42), np.uint8)
        mask[2::14, 7::21] = 1
        c = dict(self.c, n=42, size=210., rcwa_tile_nm=210.)
        h = int(precision.required_orders(c, [self.source])[0])
        orders = np.arange(-h, h+1)
        forbidden = (orders[:, None] % 3 != 0) | (orders % 2 != 0)
        # 同一个只读响应模拟外层缓存，不能原地清除其中的级次。
        raw = np.full((len(orders), len(orders), 2, 2), 2-3j)
        raw.flags.writeable = False
        for method in ("tiles", "hybrid"):
            cfg = dict(c, rcwa_method=method)
            for a, reject in ((mask, forbidden), (mask.T, forbidden.T)):
                actual, _ = solve_tiles(cfg, a, *self.source, None, lambda *_: raw)
                assert_array_equal(actual[reject], 0)
                assert_array_equal(actual[~reject], raw[~reject])
            broken = mask.copy()
            broken[-1, -1] = 1
            actual, _ = solve_tiles(cfg, broken, *self.source, None, lambda *_: raw)
            assert_array_equal(actual, raw)

    def test_skew_translation_and_staggered_array(self):
        # 仅用 x、y 独立周期会放过 (4, 0) 等杂频。平移一次后必须整幅重合。
        y, x = np.indices((128, 128))
        stripes = (x+y) % 32 < 12
        dots = (x % 32 < 8) & (y % 32 < 8)
        staggered = dots | np.roll(dots, (16, 16), (0, 1))
        c = dict(self.c, n=128, size=256., rcwa_tile_nm=64., rcwa_fraction=.3)
        my, mx = np.ogrid[-6:7, -6:7]
        for method in ("tiles", "hybrid"):
            for mask, reject in ((stripes, my != mx), (staggered, (my+mx) % 8 != 0)):
                a, info = em_response.solve_mask(dict(c, rcwa_method=method), mask, 0., 0.)
                self.assertEqual(info["strict_tiles"], 64 if method == "tiles" else 20)
                assert_array_equal(a[reject], 0)
                self.assertGreater(np.linalg.norm(a[10, 10]), .01)

    def test_budget_with_tied_scores(self):
        # 每块的边缘数、开口率完全相同。0.14 × 100 的浮点结果略高于 14。
        c = dict(self.c, n=40, size=200., rcwa_tile_nm=40., rcwa_method="hybrid", rcwa_fraction=.14)
        y, x = np.indices((40, 40))
        mask = (x + y) % 2
        calls = []

        def local(*_):
            calls.append(1)
            return np.zeros((3, 3, 2, 2))

        _, info = solve_tiles(c, mask, *self.source, None, local)
        self.assertEqual(len(calls), 14)
        self.assertEqual(info, dict(total_tiles=100, strict_tiles=14))

    def test_uniform_and_full_budget_with_real_solver(self):
        c = dict(self.c, rcwa_order=1)
        for mask in (np.ones_like(self.mask), np.zeros_like(self.mask), np.eye(24)):
            tiled, info = solve_tiles(c, mask, *self.source, None, rcwa.solve)
            self.assertEqual(info["strict_tiles"], 16)
            hybrid = dict(c, rcwa_method="hybrid", rcwa_fraction=1.)
            actual, info = solve_tiles(hybrid, mask, *self.source, None, rcwa.solve)
            self.assertLess(info["strict_tiles"], 16)
            self.assertEqual(info["strict_tiles"] > 0, bool(mask.min() != mask.max()))
            assert_allclose(actual, tiled, atol=2e-14, rtol=0)

    def test_validation_and_cancel(self):
        for bad in (np.ones((3, 4)), [], self.mask+.1, self.mask+1j):
            with self.assertRaises(ValueError):
                solve_tiles(self.c, bad, *self.source, None, self.fail)
        for invalid in (dict(rcwa_tile_nm=8.), dict(rcwa_overlap=.5), dict(size=0.),
                        dict(rcwa_method="hybrid", rcwa_fraction=np.nan)):
            with self.assertRaises(ValueError):
                solve_tiles(dict(self.c, **invalid), self.mask, *self.source, None, self.fail)
        with self.assertRaises(InterruptedError):
            solve_tiles(self.c, self.mask, *self.source, lambda: True, self.fail)
        with self.assertRaises(ValueError):
            solve_tiles(self.c, self.mask, *self.source, None, lambda *_: np.zeros((2, 2, 2, 2)))
        with self.assertRaises(FloatingPointError):
            solve_tiles(self.c, self.mask, *self.source, None, lambda *_: np.full((3, 3, 2, 2), np.nan))

        calls = []

        def local(*_):
            calls.append(1)
            return np.zeros((3, 3, 2, 2))

        with self.assertRaises(InterruptedError):
            solve_tiles(self.c, self.mask, *self.source, lambda: len(calls) == 2, local)
        self.assertEqual(len(calls), 2)
