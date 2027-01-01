"""process.run 目标快照回归。运行 python -m unittest tests.imaging.test_process_snapshot。"""
import unittest
from unittest.mock import patch

import numpy as np

import litho.imaging.process as process
import litho.imaging.resist as resist


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(n=128, size=128, pattern="custom", cd=16, source="point",
                        mask3d_on=False, resist_on=False, threshold=10, dose=40,
                        focus_span=10, focus_steps=3, dose_steps=3)
        self.goal = np.zeros((128, 128))
        self.goal[24:104, 56:72] = 1

    def assert_scan(self, expected, actual):
        self.assertTrue(expected["found"])
        self.assertEqual(expected.keys(), actual.keys())
        for key in expected:
            if key == "_metrics":
                for field in expected[key].dtype.names:
                    for name in expected[key][field].dtype.names:
                        np.testing.assert_equal(actual[key][field][name], expected[key][field][name],
                                                err_msg=f"{field}.{name}")
            else:
                np.testing.assert_equal(actual[key], expected[key], err_msg=key)

    def test_first_progress_shared_input(self):
        for mode in ("fixed", "range", "auto"):
            with self.subTest(mode=mode):
                cfg = dict(self.cfg, dose_mode=mode)
                mask = self.goal.copy()
                expected = process.run(cfg, mask)
                actual = process.run(cfg, mask, progress=lambda *_: mask.fill(0))
                self.assert_scan(expected, actual)

    def test_distinct_opc_and_readonly_target_view(self):
        mask = np.roll(self.goal, 2, axis=1)
        for mode in ("range", "auto"):
            with self.subTest(mode=mode):
                cfg = dict(self.cfg, dose_mode=mode)
                owner = self.goal.copy()
                target = owner[:, ::-1]
                target.setflags(write=False)
                expected = process.run(cfg, mask, target_mask=target)

                def mutate(fraction, message):
                    if "自动搜索剂量" in message or fraction >= .55:
                        owner.fill(0)

                actual = process.run(cfg, mask, progress=mutate, target_mask=target)
                self.assert_scan(expected, actual)
                self.assertFalse(owner.any())
                self.assertNotIn("_target_cache", cfg)
                self.assertNotIn("_target_distances", cfg)

    def test_single_snapshot_and_cache_identity(self):
        for dtype in (float, np.float32, bool):
            with self.subTest(dtype=dtype):
                original = self.goal.astype(dtype)
                with patch.object(process, "Optics", wraps=process.Optics) as optics, \
                        patch.object(resist, "_target_distances", wraps=resist._target_distances) as distances:
                    process.run(self.cfg, original, target_mask=original)
                cfg, optical = optics.call_args.args
                target = cfg["_target_distances"][0]
                self.assertIs(target, optical)
                self.assertIs(target, cfg["_target_cache"]["mask"])
                self.assertIs(target, distances.call_args.args[0])
                self.assertEqual(distances.call_count, 1)
                self.assertFalse(np.shares_memory(target, original))
                self.assertFalse(target.flags.writeable)
                self.assertTrue(original.flags.writeable)

    def test_complex_transmission_and_overlapping_view(self):
        mask = self.goal.astype(complex)
        mask[24:64, 56:72] += .4j
        expected = process.run(self.cfg, mask, target_mask=mask.real.copy())
        actual = process.run(self.cfg, mask, target_mask=mask.real, progress=lambda *_: mask.fill(0))
        self.assert_scan(expected, actual)

    def test_late_mutation_and_fresh_next_run(self):
        target = self.goal.copy()
        cfg = dict(self.cfg, dose_mode="range")
        expected = process.run(cfg, self.goal, target_mask=target)

        def mutate(fraction, message):
            if fraction > .7:
                target.fill(0)

        actual = process.run(cfg, self.goal, progress=mutate, target_mask=target)
        self.assert_scan(expected, actual)
        self.assertFalse(process.run(cfg, self.goal, target_mask=target)["found"])


if __name__ == "__main__":
    unittest.main()
