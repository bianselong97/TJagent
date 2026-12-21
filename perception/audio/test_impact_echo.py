"""python -m unittest -v perception.audio.test_impact_echo"""

import unittest

import numpy as np

from perception.audio.impact_echo import N_SAMPLES, SAMPLE_RATE, features, parse, specimen, window_start


def tap(start: int, gain: float = 1.0) -> np.ndarray:
    t = np.arange(N_SAMPLES - start) / SAMPLE_RATE
    wave = np.zeros(N_SAMPLES)
    wave[start:] = gain * np.exp(-1500 * t) * np.cos(2 * np.pi * 9500 * t)
    return wave


class ImpactEchoTest(unittest.TestCase):
    def test_features_ignore_impact_time_strength_and_offset(self):
        base = features(tap(500))
        self.assertEqual(window_start(tap(500)), 495)
        self.assertEqual(int(base.argmax()), 8)  # 9-10 kHz band
        np.testing.assert_allclose(features(tap(700, gain=20) + 3), base, atol=1e-6)
        self.assertEqual(window_start(tap(0)), 0)
        self.assertEqual(int(features(tap(0)).argmax()), 8)

    def test_parse_rejects_other_tables(self):
        def table(rate, n=N_SAMPLES):
            return "\n".join(f"{i / rate:.6E}\t{np.sin(i):.6E}" for i in range(n)).encode()
        self.assertEqual(len(parse(table(SAMPLE_RATE))), N_SAMPLES)
        for raw in (table(48000), table(SAMPLE_RATE, 100), b"", b"a b"):
            with self.assertRaises(ValueError):
                parse(raw)

    def test_specimen_from_file_name(self):
        self.assertEqual([specimen(f) for f in ("S/S6 (139).txt", "D/S4DD (2).txt", "S/B-10.txt")], ["6", "4", "1"])


if __name__ == "__main__":
    unittest.main()
