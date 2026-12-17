"""Known-source checks for the post-filter, independent of model downloads."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spectral import process


def vowel(t):
    return sum(
        a * np.sin(2 * np.pi * t * 220 * k)
        for k, a in enumerate([0.15, 0.07, 0.05, 0.12, 0.07], start=1)
    ).astype("f")


def power(x):
    return np.mean(x * x)


class SpectralTests(unittest.TestCase):
    def test_swept_tone_and_report(self):
        for sr in [8000, 44100, 48000]:
            with self.subTest(sr=sr):
                t = np.arange(3 * sr) / sr
                voice = vowel(t)
                whistle = (
                    0.22 * signal.chirp(t, 1500, 3, 2850) * np.clip(4 - 4 * abs(t - 1.5), 0, 1)
                )
                mixed = (voice + whistle).astype("f")
                clean, report = process(mixed, mixed, voice, sr)
                self.assertLess(power(clean - voice), 0.1 * power(whistle))
                self.assertEqual(clean.dtype, np.float32)
                self.assertEqual(clean.shape, mixed.shape)
                self.assertGreater(report["tonal_events"], 0)
                event = report["events"][0]
                self.assertEqual(event["kind"], "tonal")
                self.assertTrue(1500 < event["frequency_hz"] < 2850)
                self.assertTrue(0.4 < event["start_s"] < 0.8)
                self.assertTrue(2.2 < event["end_s"] < 2.6)
                self.assertLessEqual(report["max_attenuation_db"], 27 * 0.65)
                json.dumps(report, allow_nan=False)

    def test_percussive_attack(self):
        sr = 16000
        t = np.arange(sr * 2) / sr
        voice = vowel(t)
        click = (
            0.18
            * np.random.default_rng(4).normal(size=t.shape)
            * np.exp(-(((t - 1.35) / 0.007) ** 2))
        )
        mixed = (voice + click).astype("f")
        y, report = process(mixed, mixed, voice, sr)
        self.assertTrue(report["transient_events"])
        self.assertLess(power(y - voice), 0.6 * power(click))
        np.testing.assert_allclose(y[:sr], voice[:sr], atol=1e-6)

    def test_harmonics_and_agreement(self):
        sr = 16000
        t = np.arange(sr * 2) / sr
        voice = vowel(t)
        y, report = process(voice, voice, 0.1 * voice, sr)
        self.assertEqual(report["tonal_events"], 0)
        self.assertLess(power(voice - y), 0.0001 * power(voice))
        high_note = np.sin(2 * np.pi * 1540 * t).astype("f")
        y, report = process(high_note, high_note, high_note, sr)
        np.testing.assert_array_equal(y, high_note)
        self.assertEqual(report["event_count"], 0)

    def test_block_boundary(self):
        sr = 16000
        t = np.arange(sr * 11 + 13) / sr
        voice = vowel(t)
        whistle = 0.19 * np.sin(2 * np.pi * 1723 * t)
        mixed = (voice + whistle).astype("f")
        y, _ = process(mixed, mixed, voice, sr)
        self.assertEqual(y.shape, mixed.shape)
        # The tone crosses the boundary at around 8.9 s.
        sec = slice(8 * sr, 10 * sr)
        self.assertLess(np.max(np.abs(y[sec] - voice[sec])), 0.04)
        self.assertLess(np.max(np.abs(np.diff(y[sec] - voice[sec]))), 0.025)

    def test_bypass_and_silence(self):
        rng = np.random.default_rng(3)
        for x, strength in [
            (rng.normal(size=24000).astype("f"), 0),
            (np.zeros(16000), 1),
            (np.ones(40), 1),
            (np.zeros(0), 0.5),
        ]:
            y, report = process(x, x, x, strength=strength)
            np.testing.assert_array_equal(x, y)
            self.assertEqual(report["event_count"], 0)
            self.assertTrue(np.isfinite(y).all())
            json.dumps(report, allow_nan=False)

    def test_input_validation(self):
        x = np.ones(8000)
        for lead in [np.array([x, x]), x[1:], x * np.nan]:
            with self.assertRaises(ValueError):
                process(lead, x, x)
        for strength in [-0.1, 1.1, np.nan]:
            with self.assertRaises(ValueError):
                process(x, x, x, strength=strength)


if __name__ == "__main__":
    unittest.main()
