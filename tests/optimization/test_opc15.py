"""Incremental constrained OPC on periodic binary masks."""
import unittest

import numpy as np

import litho.optimization.mask_rules as rules


class IncrementalOPC(unittest.TestCase):
    def setUp(self):
        self.main = np.zeros((64, 80), float)
        self.main[12:48, 12:24] = 1
        self.goal = self.main.astype(bool)
        self.err = np.zeros_like(self.main)
        self.bars = np.zeros_like(self.goal)
        self.roi = np.s_[:, :]

    def candidates(self, mode="regular"):
        inputs = self.main, self.goal, self.err, self.bars
        before = [v.copy() for v in inputs]
        trials = list(rules.structured(self.main, self.goal, self.err, self.roi,
                                       2., 40., mode, 4, 3, 2, self.bars))
        for a, b in zip(inputs, before):
            np.testing.assert_array_equal(a, b)
        self.assertLessEqual(len(trials), 24)
        self.assertEqual(len({a.tobytes() for _, a in trials}), len(trials))
        outside = np.ones_like(self.goal)
        outside[self.roi] = False
        for _, a in trials:
            self.assertTrue(rules.valid(a, self.bars, 4, 3, 2))
            self.assertFalse(np.shares_memory(a, self.main))
            self.assertTrue((a != self.main).any())
            np.testing.assert_array_equal(a[outside], self.main[outside])
            self.assertFalse((a.astype(bool) & self.bars).any())
        return [a for _, a in trials]

    def test_strict_shortens_one_end_and_grows_another_feature(self):
        self.main[16:42, 40:52] = 1
        self.goal = self.main.astype(bool)
        self.err[11, 12:24] = -1
        self.err[16:42, 51] = 1
        trials = self.candidates("strict")
        for a in trials:
            parts = list(rules._components(a))
            self.assertEqual(len(parts), 2)
            self.assertTrue(all(view.all() for _, _, view in parts))
        for idx, value in ((np.s_[12, 12:24], 0), (np.s_[16:42, 52], 1)):
            expected = self.main.copy()
            expected[idx] = value
            self.assertTrue(any(np.array_equal(a, expected) for a in trials))

    def test_corner_cut_then_extend_without_rebuilding(self):
        self.err[11, 12:16] = -1
        cut = self.main.copy()
        cut[12:14, 12:16] = 0
        self.assertTrue(any(np.array_equal(a, cut) for a in self.candidates()))
        self.main = cut
        self.err.fill(0)
        self.err[47, 12:24] = 1
        self.assertFalse(self.candidates("strict"))
        trials = self.candidates()
        self.assertTrue(trials)
        for a in trials:
            self.assertFalse(a[12:14, 12:16].any())
        expected = cut.copy()
        expected[48, 12:24] = 1
        self.assertTrue(any(np.array_equal(a, expected) for a in trials))

    def test_nonrectangular_local_add_and_remove(self):
        self.main[36:48, 24:52] = 1
        self.goal = self.main.astype(bool)
        self.assertFalse(self.candidates("strict"))
        for sign in (-1, 1):
            self.err[46:50, 50:54] = sign
            trials = self.candidates()
            self.assertTrue(any(np.all(sign*(a-self.main) >= 0) and
                                np.array_equal(a[:42], self.main[:42]) and
                                np.array_equal(a[:, :46], self.main[:, :46])
                                for a in trials))
            for a in trials:
                self.assertEqual(len(list(rules._components(a))), 1)

    def test_inside_corner_and_neighbor_isolation(self):
        self.main[36:48, 24:52] = 1
        self.main[12:30, 28:40] = 1
        self.goal = self.main.astype(bool)
        self.err[35, 24] = 1
        trials = self.candidates()
        self.assertTrue(any(a[35, 24] for a in trials))
        for a in trials:
            self.assertEqual(len(list(rules._components(a))), 2)

    def test_roi_bars_and_periodic_seam(self):
        self.main = np.roll(self.main, -18, axis=1)
        self.goal = self.main.astype(bool)
        self.bars[17:43, 9:11] = True
        self.roi = np.s_[:25, :]
        self.err[11, :6] = -1
        self.err[11, -6:] = -1
        expected = self.main.copy()
        expected[12] = 0
        trials = self.candidates()
        self.assertTrue(any(np.array_equal(a, expected) for a in trials))
        self.roi = np.s_[:, :]
        self.err.fill(0)
        self.err[17:43, 5] = 1
        trials = self.candidates()
        self.assertTrue(trials)
        for a in trials:
            self.assertFalse(a[17:43, 6:11].any())

    def test_dense_array_has_bounded_deterministic_search(self):
        y, x = np.indices((128, 128))
        self.goal = (x % 16 < 8) & (y % 16 < 8)
        self.main = self.goal.astype(float)
        self.bars = np.zeros_like(self.goal)
        self.err = np.zeros_like(self.main)
        self.err[95, 96:104] = -1
        trials = self.candidates()
        self.assertTrue(any(a.sum() < self.main.sum() for a in trials))
        np.testing.assert_array_equal(trials, self.candidates())


if __name__ == "__main__":
    unittest.main()
