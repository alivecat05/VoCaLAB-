"""Replay the frozen proposals, or grade an existing output tree. No API access."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import audioio  # noqa: E402
import run  # noqa: E402


def sisdr(y, ref):
    # One global projection for stereo, independent time-mean per channel.
    a, b = [x.astype("float64") - x.mean(axis=0, dtype="float64") for x in (y, ref)]
    proj = b * (np.sum(a * b) / max(1e-15, np.sum(b * b)))
    return 10 * np.log10(max(1e-15, np.sum(proj**2)) / max(1e-15, np.sum((a - proj) ** 2)))


def read(path):
    x, sr = sf.read(path, always_2d=True, dtype="float32")
    if sr != 44100 or len(x) != 299880 or not np.isfinite(x).all():
        raise ValueError(path)
    return x


def grade(refs, out):
    meta = list(csv.DictReader((HERE / "meta.csv").open(encoding="utf8")))
    results = []
    for row in meta:
        key = row["id"]
        data = refs / "all" / key
        target = out / key
        r = json.loads((target / "report.json").read_text(encoding="utf-8"))
        assert r["status"] == "complete" and r["profile"] == "balanced"
        mix, gt = read(data / "mix.wav"), read(data / "vocals.wav")
        assert audioio.pcm_id(mix.T) == r["pcm_sha256"]
        mid = gt.mean(axis=1)
        stereo = read(target / "Vocals.wav")
        a, b = [read(target / (k + ".wav"))[:, 0] for k in ("A", "B")]
        assert max(np.max(abs(x)) for x in (stereo, a, b)) <= 0.951
        av, bv = sisdr(a, mid), sisdr(b, mid)
        results.append(
            dict(
                id=key,
                track=row["track"],
                genre=row["genre"],
                stereo_mix=sisdr(mix, gt),
                stereo_vocals=sisdr(stereo, gt),
                mid_mix=sisdr(mix.mean(1), mid),
                A=av,
                B=bv,
                delta=bv - av,
                winner=r["winner"],
                proxy_A=r["baseline"]["score"],
                proxy_B=r["B_score"],
            )
        )
    with (out / "scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0])
        writer.writeheader()
        for r in results:
            writer.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()})
    for key in ("stereo_mix", "stereo_vocals", "mid_mix", "A", "B", "delta"):
        q = np.array([r[key] for r in results])
        print(
            key,
            dict(
                mean=round(float(q.mean()), 4),
                median=round(float(np.median(q)), 4),
                min=round(float(q.min()), 4),
                max=round(float(q.max()), 4),
            ),
        )
    d = np.array([r["delta"] for r in results])
    print(
        "accepted",
        sum(r["winner"] > 0 for r in results),
        "up>0.1",
        int((d > 0.1).sum()),
        "down<-0.1",
        int((d < -0.1).sum()),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("refs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--models", type=Path, default=HERE.parent / "models")
    p.add_argument("--work", type=Path, default=HERE.parent / "work")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--score-only", action="store_true")
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    if not args.score_only:
        plans = json.loads((HERE / "plans.json").read_text(encoding="utf-8"))
        for i in range(1, 51):
            key = f"{i:02d}"
            path = args.refs / "all" / key / "mix.wav"
            x = audioio.decode(path)
            stems = audioio.predict(
                x, args.models, args.work, "balanced", args.threads, args.offline
            )
            r = run.job(x, stems, args.out / key, path.name, "replay", plans[key], 2)
            if r["status"] != "complete":
                raise RuntimeError(key)
            print("completed", key, flush=True)
    grade(args.refs, args.out)


if __name__ == "__main__":
    main()
