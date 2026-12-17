"""Exercise the GPT controller without a key, network, or downloaded weights."""

import io
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError

# Match the CLI's import path even under unittest discovery from the parent.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import harness
finally:
    sys.path.pop(0)


def edit(**overrides):
    return {
        "first": 0,
        "last": 0,
        "demucs": 45,
        "focus": 93,
        "isolation": 55,
        "artifacts": 74,
        "dry": 0,
        "speech": 0,
    } | overrides


def plan(*edits):
    return {"reason": "保留咬字", "edits": list(edits)}


def track(studio=False):
    defaults = {k: edit()[k] for k in harness.KNOBS}
    return SimpleNamespace(
        studio=studio,
        stats=[{"id": i, "pan95": angle} for i, angle in enumerate((12, 44, 45))],
        default=[defaults.copy() for _ in range(3)],
        render=Mock(return_value=b"local audio only"),
        evaluate=Mock(),
        source="private.wav",
        mix=b"private samples",
    )


def metrics(score=80.0):
    row = {"score": score, "holes": 0.0, "loss": 0.0, "level_db": 0.0}
    return {"score": score, "segments": [row.copy() for _ in range(3)]}


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, OPENAI_API_KEY="  fake-test-key  "))
        self.network = self.enterContext(patch.object(harness, "urlopen", autospec=True))
        self.packet = harness.request(track(), metrics(), [])

    def respond(self, *content, status="completed"):
        data = {
            "status": status,
            "output": [
                {"type": "reasoning"},
                {"type": "message", "content": list(content)},
            ],
        }
        self.network.return_value = io.BytesIO(json.dumps(data).encode())

    def test_metadata_only_and_strict_output(self):
        previous = metrics(81.0) | {
            "plan": plan(edit()),
            "accepted": True,
            "rejected_segments": [],
        }
        packet = harness.request(track(studio=True), metrics(), [previous])
        self.respond({"type": "output_text", "text": json.dumps(plan(edit()))})
        self.assertEqual(harness.ask(packet, "test-model"), plan(edit()))
        self.network.assert_called_once()
        req = self.network.call_args.args[0]
        self.assertEqual(req.full_url, "https://api.openai.com/v1/responses")
        self.assertEqual(req.get_method(), "POST")
        self.assertEqual(req.get_header("Authorization"), "Bearer fake-test-key")
        self.assertGreater(self.network.call_args.kwargs["timeout"], 0)
        for private in (b"fake-test-key", b"private", b".wav", b"input_audio"):
            self.assertNotIn(private, req.data)
        body = json.loads(req.data)
        self.assertFalse(body["store"])
        self.assertEqual(body["model"], "test-model")
        fmt = body["text"]["format"]
        self.assertTrue(fmt["strict"])
        self.assertEqual(fmt["type"], "json_schema")
        self.assertEqual(fmt["schema"], harness.SCHEMA)
        control = json.loads(body["input"])
        self.assertEqual(set(control), {"profile", "segments", "default", "baseline", "history"})
        self.assertEqual(control["profile"], "studio")
        self.assertEqual(self.packet["data"]["profile"], "balanced")
        self.assertEqual(control["history"][0]["score"], 81.0)

    def test_missing_key_and_nonfinite_input_never_send(self):
        with (
            patch.dict(os.environ, OPENAI_API_KEY=" "),
            self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"),
        ):
            harness.ask(self.packet, "test-model")
        self.packet["data"]["baseline"]["score"] = float("nan")
        with self.assertRaises(ValueError):
            harness.ask(self.packet, "test-model")
        self.network.assert_not_called()

    def test_replies_rejected(self):
        text = {"type": "output_text", "text": "{}"}
        for content in (
            [],
            [{"type": "refusal"}],
            [text, text],
            [{"type": "output_text", "text": "bad JSON"}],
        ):
            with self.subTest(content=content):
                self.respond(*content)
                with self.assertRaises(ValueError):
                    harness.ask(self.packet, "test-model")
        self.respond(text, status="incomplete")
        with self.assertRaises(RuntimeError):
            harness.ask(self.packet, "test-model")

    def test_http_error_hides_details(self):
        self.network.side_effect = HTTPError("url", 429, "sensitive details", {}, None)
        with self.assertRaisesRegex(RuntimeError, "^OpenAI HTTP 429$"):
            harness.ask(self.packet, "test-model")


class ControlTest(unittest.TestCase):
    def test_valid_edits_and_independent_rounds(self):
        t = track(studio=True)
        settings = harness.validate(
            plan(
                edit(last=1, demucs=20, focus=0, dry=60, speech=5),
                edit(first=2, last=2, demucs=75, focus=90, speech=20),
            ),
            t,
        )
        self.assertEqual([row["demucs"] for row in settings], [20, 20, 75])
        self.assertNotIn("first", settings[0])
        reset = harness.validate(plan(), t)
        self.assertEqual(reset, t.default)
        reset[0]["dry"] = 9
        self.assertEqual(t.default[0]["dry"], 0)

    def test_invalid_plans(self):
        t = track()
        bad = [
            None,
            {},
            plan() | {"code": "never execute"},
            plan() | {"reason": "x" * 601},
            plan() | {"edits": "invalid"},
            plan(edit(extra=0)),
            plan({"first": 0}),
            plan(edit(first=True)),
            plan(edit(focus=71.0)),
            plan(edit(first=-1)),
            plan(edit(last=3)),
            plan(edit(first=1, last=0)),
            plan(edit(last=1), edit(first=1, last=2)),
            plan(edit(demucs=19)),
            plan(edit(demucs=76)),
            plan(edit(artifacts=-1)),
            plan(edit(isolation=101)),
            plan(edit(last=2, focus=89)),
            plan(edit(dry=1)),
            plan(edit(speech=1)),
        ]
        for p in bad:
            with self.subTest(p=p), self.assertRaises(ValueError):
                harness.validate(p, t)
        for row in (edit(dry=61), edit(speech=21), edit(dry=46, speech=20)):
            with self.subTest(row=row), self.assertRaises(ValueError):
                harness.validate(plan(row), track(studio=True))

    def test_risks_and_thresholds(self):
        base, trial = metrics(), metrics()
        trial["segments"][0].update(holes=0.018, loss=0.034, level_db=-1.65, score=78.75)
        self.assertEqual(harness.risks(trial, base), [])
        for violation in (
            {"holes": 0.019},
            {"loss": 0.035},
            {"level_db": -1.66},
            {"level_db": 1.66},
            {"score": 78.74},
        ):
            trial["segments"][1] = base["segments"][1] | violation
            with self.subTest(violation=violation):
                self.assertEqual(harness.risks(trial, base), [1])

    def test_propose_requires_improvement_and_no_segment_damage(self):
        t = track()
        with self.assertRaises(ValueError):
            harness.propose(t, plan(edit(first=-1)), metrics(), 80.0)
        t.render.assert_not_called()
        for score, holes, accepted in (
            (82.01, 0.0, False),
            (82.02, 0.0, True),
            (89.0, 0.5, False),
        ):
            with self.subTest(score=score):
                proposal = plan(edit())
                trial = metrics(score)
                trial["segments"][2]["holes"] = holes
                t.evaluate.return_value = trial
                audio, row = harness.propose(t, proposal, metrics(), 82.0)
                t.evaluate.assert_called_with(audio)
                self.assertEqual(row["plan"], proposal)
                self.assertEqual(row["accepted"], accepted)
                self.assertEqual(row["rejected_segments"], [2] if holes else [])
