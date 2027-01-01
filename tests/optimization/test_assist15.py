"""Rule-mode SRAF geometry tests. Run with python -B -m unittest tests.optimization.test_assist15."""
import unittest

import numpy as np

import litho.optimization.assist_rules as assist_rules
import litho.core.config as config
import litho.imaging.layout as layout
import litho.optimization.mask_rules as mask_rules


class AssistRules(unittest.TestCase):
    def trials(self, main, bars=None, roi=np.s_[:, :], rules=(5, 4, 3),
               px=2., goal=None, iteration=0):
        if bars is None:
            bars = np.zeros_like(main, bool)
        if goal is None:
            goal = main.astype(bool)
        region = np.zeros_like(main, bool)
        region[roi] = True
        inputs = main, goal, bars, np.zeros_like(main, float)
        saved = [v.copy() for v in inputs]
        results = list(assist_rules.proposals(*inputs, roi, px, 13.5/.33, iteration, *rules))
        self.assertLessEqual(len(results), 14)
        self.assertEqual(len(results), len({b.tobytes() for _, b in results}))
        for name, b in results:
            self.assertRegex(name, "[一-鿿]")
            self.assertEqual(b.dtype, np.bool_)
            self.assertEqual(b.shape, main.shape)
            self.assertFalse(np.array_equal(b, bars))
            self.assertFalse(np.any((b != bars) & ~region))
            self.assertTrue(mask_rules.valid(main, b, *rules))
            self.assertFalse(np.any(goal & b))
            for y, x, view in mask_rules._components(b):
                self.assertTrue(view.all())
                self.assertGreaterEqual(max(len(y), len(x)), 3*min(len(y), len(x)))
        for before, after in zip(saved, inputs):
            np.testing.assert_array_equal(before, after)
        return [b for _, b in results]

    def test_default_hv(self):
        main = layout.raster(config.defaults())
        layers = self.trials(main, rules=(10, 8, 5), px=1.)
        self.assertGreaterEqual(len(layers), 8)
        self.assertTrue(any(b[:, :128].any() for b in layers))
        self.assertTrue(any(b[:, 128:].any() for b in layers))

    def test_lines_and_pair_completion(self):
        line = np.zeros((80, 96), bool)
        line[10:70, 42:50] = True
        for a in (line, line.T):
            layers = self.trials(a)
            pair = next(b for b in layers if len(list(mask_rules._components(b))) == 2)
            y, x, _ = next(mask_rules._components(pair))
            one = pair.copy()
            one[np.ix_(y, x)] = False
            more = self.trials(a, one, iteration=1)
            self.assertTrue(any(np.array_equal(b, pair) for b in more))
            self.assertTrue(any(not b.any() for b in more))
            self.assertTrue(any(b.sum() == one.sum() for b in more))

    def test_concave_and_partial_roi(self):
        main = np.zeros((96, 96), bool)
        main[15:75, 32:42] = True
        main[65:75, 32:80] = True
        old = np.zeros_like(main)
        old[18:50, 58:61] = True
        layers = self.trials(main, old, np.s_[:, :60])
        self.assertTrue(layers)
        self.assertTrue(all(b[old].all() for b in layers))

    def test_seam_and_extension(self):
        main = np.zeros((80, 80), bool)
        main[:, 3:11] = True
        old = np.zeros_like(main)
        old[np.r_[74:80, 0:6], 70:73] = True
        for a, b in ((main, old), (main.T, old.T)):
            layers = self.trials(a, b)
            self.assertTrue(any(not v.any() for v in layers))
            self.assertTrue(any(v.sum() == b.sum() for v in layers))
            self.assertTrue(any(v[b].all() and len(list(mask_rules._components(v))) == 1
                                for v in layers))

    def test_wrapped_edge_and_corrected_main(self):
        goal = np.zeros((96, 96), bool)
        goal[np.r_[78:96, 0:18], 40:48] = True
        main = np.roll(goal, 2, axis=1).astype(float)
        layers = self.trials(main, goal=goal)
        self.assertTrue(any((v[0] & v[-1]).any() for v in layers))

    def test_empty_and_blocked(self):
        main = np.zeros((64, 64), bool)
        self.assertFalse(self.trials(main))
        main[:, 10:18] = True
        self.assertFalse(self.trials(main, roi=np.s_[:, 8:20]))


if __name__ == "__main__":
    unittest.main()
