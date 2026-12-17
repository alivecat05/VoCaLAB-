"""Test offline report data and stale-track handling without a browser."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

try:
    from AliveCat_VocalLab import viewer
except ImportError:
    import viewer


class ViewerTest(unittest.TestCase):
    def test_safe_payload_and_waveforms(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            x = np.zeros((21131, 2), np.float32)
            x[-1, 1] = -0.75
            for stem in ("A", "B", "Vocals"):
                sf.write(folder / f"{stem}.wav", x, 44100, subtype="PCM_24")
            plan = {"note": "</script><script>bad()</script>"}
            report = {
                "source": r"C:\private\测试.wav",
                "rounds": [{"plan": plan}],
                "status": "complete",
            }
            for status in ("complete", "a_only", "pending", "error"):
                report["status"] = status
                viewer.write(folder, report)
                html = (folder / "index.html").read_text(encoding="utf-8")
                self.assertEqual(html.count("</script>"), 1)
                payload, _ = json.JSONDecoder().raw_decode(html.split("const d=", 1)[1])
                self.assertEqual(payload["source"], "测试.wav")
                self.assertEqual(payload["rounds"][0]["plan"], plan)
                self.assertEqual("B" in payload["peaks"], status == "complete")
                for peaks in payload["peaks"].values():
                    self.assertLessEqual(len(peaks), 1600)
                    self.assertEqual(peaks[-1], 0.75)
