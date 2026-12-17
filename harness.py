"""Bounded GPT controller. A proposal is data, never executable code."""

from __future__ import annotations

import json
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from pipeline import KNOBS

MESSAGE = """You tune a local music separator. Return only a JSON object with reason (short Chinese engineering summary) and edits (list). Each edit covers inclusive segment ids first..last. Use disjoint ranges. Each round restarts from default. Higher score is preferable but this blind metric is only a rough proxy. Keep consonants, pitch, rhythm and real words even when rough. Do not mute sections. Never guess lyrics. All settings are integers.
demucs 20..75 sets the second separator share. If separation disagrees, demucs_rel_db is positive when Demucs is louder than Kim. Avoid trusting the louder model by default. focus 0..100 moves from L+R mid to local spatial steering, preserve >=90 with pan95 >=45. isolation 0..100 attenuates bins with model disagreement. Increase when spill and suspect_pct are high. artifacts 0..100 removes narrow tones, clicks and repetitive contamination. In studio only, dry 0..60 blends room suppression, speech 0..20 blends speech enhancement. dry+speech <=65. Both MUST be 0 in balanced.
Use the mix and vocal dBFS, cosine agreement, peak pan angle percentile (deg), event/pair counts and removed-component RMS percentages. Observe the results for each candidate and adjust. Minimize loss of trusted vocal bins (loss), low-confidence residual (spill), projection onto suspect sounds (tonal), frame dropouts (holes) and level change in dB. Avoid drastic changes. Never request additional data. An empty edits list restores defaults."""
FIELDS = ("first", "last", *KNOBS)
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["reason", "edits"],
    "properties": {
        "reason": {"type": "string"},
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {name: {"type": "integer"} for name in FIELDS},
                "additionalProperties": False,
                "required": list(FIELDS),
            },
        },
    },
}


def validate(plan, track):
    if (
        type(plan) is not dict
        or set(plan) != {"reason", "edits"}
        or type(plan["reason"]) is not str
        or len(plan["reason"]) > 600
    ):
        raise ValueError("invalid plan")
    edits = plan["edits"]
    if type(edits) is not list or len(edits) > len(track.default):
        raise ValueError("invalid edits")
    settings = [row.copy() for row in track.default]
    seen = set()
    for e in edits:
        if (
            type(e) is not dict
            or set(e) != set(FIELDS)
            or any(type(v) is not int for v in e.values())
        ):
            raise ValueError("wrong fields or non-integer knob")
        if not 0 <= e["first"] <= e["last"] < len(settings):
            raise ValueError("invalid range")
        if not (
            20 <= e["demucs"] <= 75
            and all(0 <= e[k] <= 100 for k in KNOBS)
            and e["dry"] <= 60
            and e["speech"] <= 20
            and e["dry"] + e["speech"] <= (65 if track.studio else 0)
        ):
            raise ValueError("out-of-bounds knob")
        for i in range(e["first"], e["last"] + 1):
            if i in seen:
                raise ValueError("overlap")
            if track.stats[i]["pan95"] >= 45 and e["focus"] < 90:
                raise ValueError("phase guard")
            settings[i] = {k: e[k] for k in KNOBS}
            seen.add(i)
    return settings


def ask(packet, model):
    """Responses API, text only. Explicitly restrict the endpoint."""
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise ValueError("缺少 OPENAI_API_KEY")
    body = dict(
        model=model,
        instructions=packet["instructions"],
        store=False,
        input=json.dumps(
            packet["data"], ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ),
        text={
            "format": {
                "type": "json_schema",
                "name": "vocal_controls",
                "strict": True,
                "schema": SCHEMA,
            }
        },
    )
    req = Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    try:
        with urlopen(req, timeout=120) as f:
            reply = json.loads(f.read(2_000_000))
    except HTTPError as exc:
        raise RuntimeError("OpenAI HTTP " + str(exc.code)) from None
    if reply.get("status") != "completed":
        raise RuntimeError("OpenAI response incomplete")
    chunks = [
        p["text"]
        for m in reply["output"]
        if m["type"] == "message"
        for p in m["content"]
        if p["type"] == "output_text"
    ]
    if len(chunks) != 1:
        raise ValueError("invalid or refused response")
    return json.loads(chunks[0])


def request(track, base, rounds):
    # Construct a positive allowlist. File names, samples, reference tracks and paths
    # are intentionally absent even when included in the local diagnostics.
    return dict(
        instructions=MESSAGE,
        schema=SCHEMA,
        data=dict(
            profile="studio" if track.studio else "balanced",
            segments=track.stats,
            default=track.default,
            baseline=base,
            history=list(rounds),
        ),
    )


def risks(candidate, base):
    bad = []
    for j, (s, a) in enumerate(zip(candidate["segments"], base["segments"])):
        if (
            s["holes"] > a["holes"] + 0.018
            or s["loss"] > a["loss"] + 0.034
            or (
                s["level_db"] - a["level_db"] > 1.65
                or a["level_db"] - s["level_db"] > (9.0 if a.get("quiet") else 1.65)
            )
            or s["score"] < a["score"] - 1.25
        ):
            bad.append(j)
    return bad


def propose(track, plan, base, best):
    settings = validate(plan, track)
    y = track.render(settings)
    metrics = track.evaluate(y)
    bad = risks(metrics, base)
    ok = not bad and metrics["score"] > best + 0.01
    return y, dict(**metrics, plan=plan, accepted=ok, rejected_segments=bad)
