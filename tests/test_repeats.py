"""Deterministic source separation checks with known ground truth."""

import json
import unittest

import numpy as np
from scipy import signal

try:
    from AliveCat_VocalLab import repeats
except ImportError:
    import repeats


class RepeatTests(unittest.TestCase):
    sr = 8000

    def setUp(self):
        self.rng = np.random.default_rng(42)

    def band(self, seconds, low=200, high=790):
        n = int(seconds * self.sr)
        sos = signal.butter(5, (low, high), fs=self.sr, btype="bandpass", output="sos")
        y = signal.sosfilt(sos, self.rng.normal(size=n))
        points = np.arange(0, n + self.sr // 8, self.sr // 8)
        y *= 0.2 + np.interp(np.arange(n), points, self.rng.uniform(size=points.size))
        return np.asarray(0.1 * y / np.std(y), "f")

    def check(self, lead, vocal, mix, strength=0.65):
        for x in (lead, vocal, mix):
            x.setflags(write=False)
        out, report = repeats.process(lead, vocal, mix, self.sr, strength=strength)
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape, lead.shape)
        self.assertTrue(np.isfinite(out).all())
        json.dumps(report, allow_nan=False)
        self.assertEqual(len(report["matches"]), report["match_count"])
        for m in report["matches"]:
            self.assertTrue(0 <= m["confidence"] <= 1)
            self.assertTrue(0 <= m["start_s"] < m["end_s"])
            self.assertLess(m["start_s"], m["other_start_s"])
            self.assertAlmostEqual(m["lag_s"], m["other_end_s"] - m["end_s"], places=3)
            self.assertLessEqual(m["other_end_s"], len(lead) / self.sr + 1e-4)
        return out, report

    def test_tiny_silent_unrelated_and_periodic_signals_pass_through(self):
        tone = np.sin(2 * np.pi * 440 * np.arange(4 * self.sr) / self.sr).astype("f")
        for x in (
            np.empty(0, "f"),
            self.band(0.1),
            np.zeros_like(tone),
            tone,
            self.band(4),
        ):
            with self.subTest(size=x.size):
                out, report = self.check(x, x, x)
                np.testing.assert_array_equal(x, out)
                self.assertEqual(report["match_count"], 0)

    def test_repeated_backing_and_different_foreground(self):
        target = self.band(4)
        backing = np.tile(self.band(2, 1200, 2500), 2)
        leaked = target + 0.28 * backing
        out, report = self.check(leaked, leaked, target + backing)
        m = report["matches"][0]
        self.assertEqual(m["kind"], "backing")
        self.assertAlmostEqual(m["lag_s"], 2, places=3)
        self.assertGreater(m["correction_rms_pct"], 0)
        self.assertLess(np.linalg.norm(out - target), 0.9 * np.linalg.norm(leaked - target))
        # The same backing match alone must not damage a clean foreground.
        out, _ = self.check(target, target, target + backing)
        self.assertLess(np.linalg.norm(out - target), 0.003 * np.linalg.norm(target))

    def test_repeated_lyric_is_preserved(self):
        lyric = np.tile(self.band(2), 2)
        out, report = self.check(lyric, lyric, lyric)
        self.assertEqual(report["matches"][0]["kind"], "vocal")
        self.assertEqual(report["processed_seconds"], 0)
        np.testing.assert_array_equal(out, lyric)

    def test_asymmetric_leakage_no_raw_copy(self):
        target = np.tile(self.band(2), 2)
        backing = self.band(4, 1200, 2500)
        backing[2 * self.sr :] = 0
        leaked = target + 0.25 * backing
        out, report = self.check(leaked, leaked, target + backing)
        self.assertEqual(report["matches"][0]["kind"], "vocal")
        self.assertLess(np.linalg.norm(out - target), np.linalg.norm(leaked - target))
        np.testing.assert_array_equal(out[2 * self.sr :], target[2 * self.sr :])

    def test_offset_not_on_feature_grid_and_chunk_splits(self):
        self.sr = 16000
        loop = self.band(6.013, 1200, 2500)
        backing = np.tile(loop, 2)
        foreground = self.band(12.026)
        leaked = foreground + 0.25 * backing
        out, report = self.check(leaked, leaked, foreground + backing)
        m = report["matches"][0]
        self.assertAlmostEqual(m["lag_s"], 6.013, places=3)
        self.assertGreater(m["end_s"] - m["start_s"], 5.5)
        self.assertLess(np.linalg.norm(out - foreground), np.linalg.norm(leaked - foreground))

    def test_analyse_only(self):
        loop = np.tile(self.band(2), 2)
        out, report = self.check(loop * 0.2, loop * 0.2, loop, strength=0)
        np.testing.assert_array_equal(out, loop * 0.2)
        self.assertGreater(report["match_count"], 0)
        self.assertEqual(report["processed_seconds"], 0)

    def test_reject_invalid_shapes_or_values(self):
        x = self.band(1)
        for invalid in (x[:-1], x[None], x * np.nan):
            with self.assertRaises(ValueError):
                repeats.process(x, x, invalid, self.sr)


if __name__ == "__main__":
    unittest.main()
