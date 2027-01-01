"""Regular segment OPC tests using synthetic masks only."""
import unittest

import numpy as np

import litho.optimization.mask_rules as mask_rules
from litho.optimization.segment_opc import proposals


class SegmentOPC(unittest.TestCase):
    def setUp(self):
        self.a = np.zeros((96, 128), float)
        self.a[12:84, 20:36] = 1
        self.goal = self.a.astype(bool)
        self.bars = np.zeros_like(self.goal)
        self.roi = np.s_[:, :]
        self.err = np.zeros_like(self.a)
        self.err[32:64, 19:21] = -1
        self.err[32:64, 35:37] = -1

    def trials(self):
        inputs = self.a, self.goal, self.err, self.bars
        originals = [a.copy() for a in inputs]
        results = list(proposals(self.a, self.goal, self.err, self.roi,
                                 2., 60., 6, 4, 3, self.bars))
        for a, original in zip(inputs, originals):
            np.testing.assert_array_equal(a, original)
        self.assertLessEqual(len(results), 6)
        self.assertEqual(len(results), len({a.tobytes() for _, a in results}))
        allowed = np.zeros_like(self.goal)
        allowed[self.roi] = True
        for kind, a in results:
            self.assertTrue(kind)
            self.assertTrue(mask_rules.valid(a, self.bars, 6, 4, 3))
            self.assertFalse(np.shares_memory(a, self.a))
            self.assertTrue((a != self.a).any())
            np.testing.assert_array_equal(a[~allowed], self.a[~allowed])
        return [a for _, a in results]

    def test_grouped_inward_symmetric_notches(self):
        self.a[:, 64:120] = self.a[:, :56]
        self.err[:, 64:120] = self.err[:, :56]
        self.goal = self.a.astype(bool)
        trials = self.trials()
        self.assertGreaterEqual(len(trials), 2)
        for a in trials:
            self.assertTrue((a <= self.a).all())
            np.testing.assert_array_equal(a[:, :56], a[:, 64:120])
            np.testing.assert_array_equal(a[:, :56], a[:, :56][:, ::-1])
            np.testing.assert_array_equal(a, a[::-1])
            np.testing.assert_array_equal(a[:20], self.a[:20])
            self.assertLess(a[48, :56].sum(), 16)
        self.assertTrue(any(a[21, :56].sum() == 16 for a in trials))
        self.assertTrue(any(a[21, :56].sum() < 16 for a in trials))

    def test_opposite_signs_select_different_components(self):
        self.a[:, 64:120] = self.a[:, :56]
        self.err[:, 64:120] = -self.err[:, :56]
        self.goal = self.a.astype(bool)
        trials = self.trials()
        self.assertTrue(any(a[:, :56].sum() < self.a[:, :56].sum() for a in trials))
        self.assertTrue(any(a[:, 64:].sum() > self.a[:, 64:].sum() for a in trials))
        for a in trials:
            self.assertTrue((a[:, :56] <= self.a[:, :56]).all())
            self.assertTrue((a[:, 64:] >= self.a[:, 64:]).all())

    def test_no_forced_deletion_or_unrelated_edits(self):
        self.err.fill(0)
        self.assertFalse(self.trials())
        self.err[:, 90:] = -1
        self.assertFalse(self.trials())
        self.err[32:64, 20:36] = 1
        trials = self.trials()
        self.assertTrue(trials)
        for a in trials:
            self.assertTrue((a >= self.a).all())

    def test_current_offset_hammerhead_transposed_across_seams(self):
        self.a[12:20, 15:42] = self.a[76:84, 15:42] = 1
        def wrap(a):
            return np.roll(a.T, (-28, -48), axis=(0, 1))
        self.a, self.err, self.goal, self.bars = map(
            wrap, (self.a, self.err, self.goal, self.bars))
        expected = self.a.copy()
        expected[np.ix_([120, 7], np.arange(-28, 28))] = 0
        trials = self.trials()
        self.assertTrue(any(np.array_equal(a, expected) for a in trials))
        for a in trials:
            np.testing.assert_array_equal(a[:, 28:68], self.a[:, 28:68])

    def test_roi_never_clips_a_pair(self):
        self.roi = np.s_[:, :28]
        self.assertFalse(self.trials())
        self.roi = np.s_[30:66, :]
        self.assertTrue(self.trials())

    def test_no_merging_or_assist_interference(self):
        self.err *= -1
        self.a[12:84, 40:56] = 1
        self.assertFalse(self.trials())
        self.a[:, 40:56] = 0
        self.bars[30:66, 40:43] = True
        self.assertFalse(self.trials())

        self.a[:, 64:120] = self.a[:, :56]
        self.err[:, 64:120] = self.err[:, :56]
        trials = self.trials()
        self.assertTrue(trials)
        for a in trials:
            np.testing.assert_array_equal(a[:, :56], self.a[:, :56])
            self.assertGreater(a[:, 64:].sum(), self.a[:, 64:].sum())

    def test_narrow_or_branched_stem(self):
        self.a[:, 26:36] = 0
        self.assertFalse(self.trials())
        self.a[12:84, 20:36] = 1
        self.a[44:52, 36:56] = 1
        self.assertFalse(self.trials())


if __name__ == "__main__":
    unittest.main()
