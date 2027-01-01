"""Validate packaged diagonal presets through the desktop import and imaging paths."""
import math
from pathlib import Path
import unittest

import numpy as np

from tests._paths import temporary_directory
import litho.core.config as config
import litho.core.desktop_io as desktop_io
import litho.imaging.layout as layout
import main
import litho.imaging.order_axes as order_axes
from litho.imaging.diagonal_examples import examples
from litho.ui.imaging.orders_ui import Spectrum


def ignore_progress(*args):
    pass


def never_stop():
    return False


class DiagonalExamples(unittest.TestCase):
    def test_import_and_exposure(self):
        presets = examples()
        self.assertEqual(sorted(name[:2] for name in presets), ["14", "15"])
        with temporary_directory(prefix="diagonal-") as folder:
            for name, params in presets.items():
                with self.subTest(name=name):
                    data = config.validate({**config.defaults(), **params})
                    path = Path(folder) / (name + ".json")
                    path.write_text(main.dump(data), encoding="utf8")
                    c = desktop_io.load_config(path, config.defaults(), ignore_progress, never_stop)
                    self.assertEqual(c, data)
                    self.assertEqual(c["pattern"], "custom")
                    self.assertIn(c["n"], (256, 512))
                    self.assertEqual((c["na"], c["wavelength"]), (.33, 13.5))
                    record = main.calculate(c, "single", ignore_progress, never_stop)
                    result = record["result"]
                    self.assertTrue(result["passed"][0, 0])
                    self.assertGreater(np.ptp(result["images"]), 1.)
                    self.check_grating(c, record["mask"], 2 if name.startswith("14") else 3)

    def check_grating(self, c, mask, axis):
        pitch = c["cd"] + c["gap"]
        self.assertEqual(pitch, 100.)
        coords, size = layout.grid(c)
        sign = -1 if axis == 2 else 1
        distance = (coords[:, None] + sign * coords) / math.sqrt(2)
        expected = np.abs(distance % pitch - pitch / 2) < c["cd"] / 2
        np.testing.assert_array_equal(mask, expected)

        spectrum = Spectrum(c, mask)
        rows, cols = np.nonzero(spectrum.average > 1e-12)
        i, j = spectrum.op.freq[cols], spectrum.op.freq[rows]
        orders = np.arange(-2, 3)
        np.testing.assert_array_equal(j, 4 * orders)
        np.testing.assert_array_equal(i, sign * j)
        np.testing.assert_array_equal(order_axes.indices(i, j, axis, pitch, size), orders)
        power = spectrum.average[rows, cols]
        self.assertTrue(np.all(power > .2 * power[2]))
        np.testing.assert_allclose(power, power[::-1], rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
