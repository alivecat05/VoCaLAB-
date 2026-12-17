"""End-to-end offline tests. The network itself is covered by the music benchmark."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audioio  # noqa: E402
import pipeline  # noqa: E402
import run  # noqa: E402
import spoken  # noqa: E402

SR = 44100


def synth(n=SR):
    t = np.arange(n) / SR
    s = 0.16 * np.sin(2 * np.pi * 221 * t) + 0.08 * np.sin(2 * np.pi * 442 * t)
    v = np.stack((s, s * 0.89)).astype("f")
    drum = (0.15 * np.exp(-45 * (t % 0.5)) * np.sin(2 * np.pi * 105 * t)).astype("f")
    return v + drum, dict(kim=v + 0.1 * drum, dem=v)


class PipelineTests(unittest.TestCase):
    def test_bounds(self):
        for n in [1, 17, 2000, 70001]:
            x, stems = synth(n)
            t = pipeline.Track(x, stems)
            y = t.render(t.default)
            self.assertTrue(np.isfinite(y).all())
            self.assertEqual(y.shape, (n,))
            self.assertEqual(spoken.process(y)[0].shape, y.shape)
            json.dumps([t.info, t.evaluate(y)], allow_nan=False)

    def test_silent_no_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            x = np.zeros((2, 26001), np.float32)
            for i in range(2):
                stems = audioio.predict(x, tmp, tmp, offline=True)
                r = run.job(x, stems, Path(tmp) / str(i), advisor="none")
                self.assertEqual(r["status"], "a_only")
                self.assertFalse(np.any(sf.read(Path(tmp) / str(i) / "A.wav")[0]))

    def test_mocked_api_and_replay_identical(self):
        x, stems = synth()
        plans = [
            dict(reason="无变化", edits=[]),
            dict(
                reason="轻推声像",
                edits=[
                    dict(
                        first=0,
                        last=0,
                        demucs=45,
                        focus=95,
                        isolation=30,
                        artifacts=75,
                        dry=0,
                        speech=0,
                    )
                ],
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("harness.ask", side_effect=plans) as mocked:
                a = run.job(x, stems, root / "api", advisor="api", speech_print=True)
                self.assertEqual(len(mocked.call_args_list[1].args[0]["data"]["history"]), 1)
            b = run.job(
                x, stems, root / "replay", advisor="replay", plans=plans, speech_print=True
            )
            self.assertEqual(a["rounds"], b["rounds"])
            self.assertEqual(a["status"], "complete")
            for tag in ("A", "B", "Vocals", "A_Speech", "B_Speech"):
                self.assertEqual(
                    (root / "api" / (tag + ".wav")).read_bytes(),
                    (root / "replay" / (tag + ".wav")).read_bytes(),
                )

    def test_offline_no_key_and_refusal(self):
        x, stems = synth()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
                self.assertEqual(run.parse(["--mode", "ab", "song.wav"]).advisor, "manual")
            with patch("harness.ask", side_effect=RuntimeError("refusal")):
                r = run.job(x, stems, root / "error", advisor="api")
                self.assertTrue((root / "error" / "A.wav").exists())
                self.assertFalse((root / "error" / "B.wav").exists())
                self.assertEqual(r["status"], "error")
            with patch("harness.ask", side_effect=AssertionError()):
                r = run.job(x, stems, root / "manual", advisor="manual")
                self.assertEqual(r["status"], "pending")
                self.assertTrue((root / "manual" / "request_1.json").exists())
                self.assertFalse((root / "manual" / "B.wav").exists())

    def test_external(self):
        x, stems = synth()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for name, y in [("歌曲", x), *stems.items()]:
                p = root / (name + ".wav")
                sf.write(p, y.T, 48000)
                paths.append(str(p))
            args = [paths[0], "--out", str(root / "out"), "--offline", "--stems", *paths[1:]]
            self.assertEqual(run.main(args), 0)
            result = next((root / "out").glob("*/report.json"))
            self.assertTrue(json.loads(result.read_text(encoding="utf8"))["external_stems"])

    def test_speech_print(self):
        t = np.arange(SR) / SR
        a = 0.1 * np.sin(2 * np.pi * 210 * t)
        b = 0.1 * np.sin(2 * np.pi * 1560 * t)
        x = np.r_[a, b, a].astype("f")
        y, info = spoken.process(x)
        self.assertGreater(info["reduced_s"], 0.7)
        self.assertLess(np.std(y[SR + 2000 : SR * 2 - 2000]), 0.03)
        self.assertGreater(np.std(y[: SR - 2000]), 0.06)
