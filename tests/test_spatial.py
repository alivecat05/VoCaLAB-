"""Synthetic stems with known directions and timing, no model downloads."""

import json
import unittest
from unittest.mock import patch

import numpy as np

try:
    from AliveCat_VocalLab import spatial
except ImportError:
    import spatial


class SpatialTests(unittest.TestCase):
    sr = 16000

    def setUp(self):
        self.rng = np.random.default_rng(48)
        self.v = self.rng.normal(0, 0.05, 4 * self.sr + 23).astype(np.float32)

    def render(self, left, right, **kwargs):
        stereo = np.stack([left, right])
        stereo.setflags(write=False)
        y, r = spatial.process(stereo, sr=self.sr, **kwargs)
        self.assertEqual(y.dtype, np.float32)
        self.assertEqual(y.shape, left.shape)
        self.assertTrue(np.isfinite(y).all())
        self.assertEqual(len(r["angle_deg"]), len(r["confidence"]))
        json.dumps(r, allow_nan=False)
        return y, r

    def test_mono_and_bypass(self):
        x = self.v
        y, r = self.render(x, x)
        np.testing.assert_array_equal(y, x)
        self.assertEqual(r["p95_abs_angle_deg"], 0)
        self.assertAlmostEqual(r["input_corr"], 1)
        z = np.roll(x, 171)
        y, r = self.render(x, z, strength=0)
        np.testing.assert_array_equal(y, 0.5 * (x + z))

    def test_antiphase(self):
        v = self.v
        y, r = self.render(v, -v)
        self.assertAlmostEqual(r["input_corr"], -1)
        self.assertGreater(r["antiphase_fraction"], 0.99)
        np.testing.assert_allclose(y, v * 0.9375, atol=2e-7)
        y, _ = self.render(v, -v, strength=1)
        np.testing.assert_allclose(y, v, atol=2e-7)

    def test_quiet_antiphase_after_loud_signal(self):
        v = self.v
        v[len(v) // 2 :] *= 0.001
        y, _ = self.render(v, -v, strength=1)
        np.testing.assert_allclose(y[-8000:], v[-8000:], atol=2e-9)

    def test_antiphase_crossing(self):
        t = np.arange(len(self.v)) / self.sr
        angle = np.deg2rad(90 + 8 * np.sin(2 * np.pi * 0.8 * t))
        mid, side = np.cos(angle) * self.v, np.sin(angle) * self.v
        y, _ = self.render(mid + side, mid - side)
        self.assertGreater(np.corrcoef(y, self.v)[0, 1], 0.999)

    def test_diffuse_stereo_and_block_boundaries(self):
        left = self.v
        right = self.rng.normal(0, 0.05, len(left)).astype(np.float32)
        y, r = self.render(left, right)
        self.assertLess(r["mean_confidence"], 0.15)
        self.assertGreater(np.corrcoef(y, left + right)[0, 1], 0.99)
        with patch.object(spatial, "_BLOCK", 17):
            z, _ = self.render(left, right)
        np.testing.assert_allclose(y, z, atol=1e-7)

    def test_hard_pan(self):
        v = self.v
        silent = np.zeros_like(v)
        for direction, pair in [(45, (v, silent)), (-45, (silent, v))]:
            with self.subTest(direction=direction):
                y, r = self.render(*pair, strength=1)
                np.testing.assert_allclose(r["angle_deg"], direction, atol=0.01)
                np.testing.assert_allclose(y, v / np.sqrt(2), atol=2e-7)

    def test_moving_voice(self):
        t = np.arange(len(self.v)) / self.sr
        pan = 58 * np.sin(2 * np.pi * 0.8 * t)
        a = np.deg2rad(pan)
        mid, side = np.cos(a) * self.v, np.sin(a) * self.v
        y, r = self.render(mid + side, mid - side)
        self.assertEqual(r["step_s"], 0.1)
        idx = np.arange(0, len(t), self.sr // 10)
        self.assertLess(np.median(abs(r["angle_deg"] - pan[idx])), 2)
        self.assertGreater(r["mean_confidence"], 0.89)
        # Check level across the whole clip, including block edges.
        levels = [
            np.linalg.norm(block) / np.linalg.norm(ref)
            for block, ref in zip(np.array_split(y, 100), np.array_split(self.v, 100))
        ]
        self.assertGreater(min(levels), 0.92)
        self.assertLess(max(levels), 1.01)
        self.assertGreater(np.corrcoef(y, self.v)[0, 1], 0.999)

    def test_delayed_copy(self):
        v = self.v
        y, r = self.render(v, np.roll(v, 20))
        self.assertGreater(r["delay_guard_fraction"], 0.95)
        self.assertGreater(np.corrcoef(y, v)[0, 1], 0.99)

    def test_short_and_silent(self):
        for n in [0, 1, 30, 159, 160, 161, 1600]:
            v = np.zeros(n, dtype=np.float32)
            y, r = self.render(v, v)
            np.testing.assert_array_equal(y, v)
            self.assertEqual(r["mean_confidence"], 0)
            if n:
                v[0] = 1
                y, _ = self.render(v, -v, strength=1)
                np.testing.assert_allclose(y, v, atol=2e-7)

    def test_validation(self):
        for invalid in [np.ones(2), np.ones((4, 4)), np.array([[1], [np.nan]])]:
            with self.assertRaises(ValueError):
                spatial.process(invalid)
        for kwargs in [{"strength": -1}, {"strength": 1.1}, {"sr": 0}]:
            with self.assertRaises(ValueError):
                spatial.process(np.ones((2, 32)), **kwargs)


if __name__ == "__main__":
    unittest.main()
