"""Cancellation at FFT boundaries and progress during free-source fitting."""
import unittest
from threading import Event
from unittest.mock import Mock, patch

import numpy as np

import litho.optimization.illumination_solve as free
import litho.imaging.optics as optics


class GridResponse(unittest.TestCase):
    def setUp(self):
        self.stop = Event()
        self.cfg = dict(n=128, size=256, source="point", mask3d_on=False)
        self.mask = np.eye(128)

    def cancel_after(self, transform):
        def run(*args, **kwargs):
            result = transform(*args, **kwargs)
            self.stop.set()
            return result
        return run

    def test_mask_fft(self):
        with patch.object(optics.fft, "ifft2", self.cancel_after(optics.fft.ifft2)):
            with self.assertRaises(InterruptedError):
                optics.Optics(self.cfg, self.mask, self.stop.is_set)

    def test_polarization_blocks(self):
        # Force multiple blocks without allocating a 4096-square image.
        cfg = dict(self.cfg, n=512, size=4800, polarization="unpolarized")
        op = optics.Optics(cfg, np.eye(512), self.stop.is_set)
        self.assertGreater(6*op.m**2, 1 << 20)
        with patch.object(optics.fft, "fft2", side_effect=self.cancel_after(optics.fft.fft2)) as fft:
            with self.assertRaises(InterruptedError):
                op.image()
            self.assertEqual(fft.call_count, 1)
        self.stop.clear()
        expected = optics.Optics(cfg, np.eye(512)).image()
        np.testing.assert_array_equal(op.image(), expected)

    def test_expansion_transforms(self):
        op = optics.Optics(self.cfg, self.mask, self.stop.is_set)
        for name in ("ifft2", "fft2"):
            self.stop.clear()
            with self.subTest(name=name), patch.object(
                    optics.fft, name, self.cancel_after(getattr(optics.fft, name))):
                with self.assertRaises(InterruptedError):
                    op._expand(np.ones((op.m, op.m)))

    def test_progress_and_cancel_before_development(self):
        xy = free.basis("grid")[:35]
        engine = Mock(clear=1.)
        engine._amp.return_value = np.ones(len(xy))
        engine._expand.return_value = np.ones((1, 1))

        def check():
            if self.stop.is_set():
                raise InterruptedError

        def run(n):
            mask = np.broadcast_to(np.arange(n, dtype=np.uint8), (n, n))
            messages = []
            list(free.proposals(dict(smo_steps=1), xy, free.start({}, xy), mask,
                                mask, None, lambda *_: engine, [0], [1], check, messages.append))
            return [int(s.split()[-1].split("/")[0]) for s in messages if "逐方向曝光" in s]

        pixels = np.array([0]), np.ones(1)
        with patch.object(free, "_training_pixels", return_value=pixels), patch.object(
                free.resist, "develop", return_value=dict(latent=np.ones((1, 1)))) as develop:
            self.assertEqual(run(256), [1, 33, 35])
            self.assertEqual(run(1024), [*range(1, 36, 4), 35])
            for n in (2048, 4096):
                self.assertEqual(run(n), list(range(1, 36)))
            develop.reset_mock()
            engine._expand.side_effect = self.cancel_after(lambda _: np.ones((1, 1)))
            with self.assertRaises(InterruptedError):
                run(4096)
            develop.assert_not_called()


if __name__ == "__main__":
    unittest.main()
