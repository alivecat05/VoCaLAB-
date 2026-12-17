"""VocalLab command line and embeddable job runner."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import audioio
import harness
import models
import pipeline
import spoken
import viewer

ROOT = Path(__file__).resolve().parent
EXT = {
    ".wav",
    ".mp3",
    ".flac",
    ".ogg",
    ".opus",
    ".m4a",
    ".aac",
    ".aif",
    ".aiff",
    ".wma",
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
}


def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def job(
    x,
    stems,
    folder,
    source="local",
    advisor="none",
    plans=None,
    rounds=2,
    model="gpt-5.4-mini",
    speech_print=False,
    external=False,
):
    """Write A first. If model communication fails, A and the diagnostics survive."""
    start = time.perf_counter()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    track = pipeline.Track(x, stems)
    a = track.render(track.default)
    gains = {
        "Vocals": audioio.write(folder / "Vocals.wav", track.full),
        "A": audioio.write(folder / "A.wav", a),
    }
    base = track.evaluate(a)
    report = dict(
        source=source,
        external_stems=external,
        duration_s=track.n / audioio.SR,
        profile="studio" if track.studio else "balanced",
        pcm_sha256=audioio.pcm_id(x),
        advisor=advisor,
        status="a_only",
        gain=gains,
        **track.info,
        features=track.stats,
        settings=track.default,
        baseline=base,
        rounds=[],
        winner=0,
    )
    if advisor != "none":
        best = base["score"]
        chosen = a
        history = report["rounds"]
        if advisor == "api":
            report["model"] = model
        for i in range(rounds):
            packet = harness.request(track, base, history)
            save(folder / f"request_{i + 1}.json", packet)
            try:
                if advisor == "api":
                    plan = harness.ask(packet, model)
                elif plans and i < len(plans):
                    plan = plans[i]
                elif advisor == "manual":
                    report["status"] = "pending"
                    break
                else:
                    raise ValueError("missing replay plan")
                y, result = harness.propose(track, plan, base, best)
            except Exception as exc:
                report["status"] = "error"
                # Avoid persisting arbitrary exception bodies from network clients.
                report["error"] = (
                    str(exc) if type(exc) in (ValueError, RuntimeError) else type(exc).__name__
                )
                print(
                    f"B 第 {i + 1} 轮未完成，保留已完成的结果。{report['error']}", file=sys.stderr
                )
                break
            history.append(result)
            save(folder / f"plan_{i + 1}.json", plan)
            if result["accepted"]:
                best = result["score"]
                chosen = y
                report["winner"] = i + 1
        else:
            report["status"] = "complete"
        if history:
            gains["B"] = audioio.write(folder / "B.wav", chosen)
            report["B_score"] = best
    if speech_print:
        report["spoken"] = {}
        for name, audio in [("A", a)] + ([("B", chosen)] if "B" in gains else []):
            lead, info = spoken.process(audio)
            report["spoken"][name] = info
            gains[name + "_Speech"] = audioio.write(folder / (name + "_Speech.wav"), lead)
    report["analysis_render_seconds"] = round(time.perf_counter() - start, 3)
    save(folder / "report.json", report)
    viewer.write(folder, report)
    return report


def parse(argv=None):
    p = argparse.ArgumentParser(description="AliveCat VocalLab | 自动提取人声")
    p.add_argument("inputs", type=Path, nargs="*", help="本地文件，或包含音频的文件夹（仅一层）")
    p.add_argument(
        "--stems",
        nargs=2,
        type=Path,
        metavar=("PRIMARY", "SUPPORT"),
        help="使用两份等长、对齐的外部人声估计，跳过内置网络",
    )
    p.add_argument("--out", type=Path, default=ROOT / "output")
    p.add_argument("--work", type=Path, default=ROOT / "work")
    p.add_argument("--models", type=Path, default=ROOT / "models")
    p.add_argument("--download", action="store_true", help="下载并验证当前 profile 的权重")
    p.add_argument("--profile", choices=["balanced", "studio"], default="balanced")
    p.add_argument("--threads", type=int, default=min(6, os.cpu_count() or 2))
    p.add_argument("--fp32", action="store_true", help="使用 FP32 运行 Studio 去混响网络")
    p.add_argument("--speech", action="store_true", help="另存抑制高音采样的念白版")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--mode", choices=["a", "ab"], default="a")
    p.add_argument("--advisor", choices=["api", "manual", "replay"], default=None)
    p.add_argument("--model", default=os.environ.get("VOCALLAB_GPT_MODEL", "gpt-5.4-mini"))
    p.add_argument("--rounds", type=int, choices=range(1, 5), default=2)
    p.add_argument(
        "--plan", type=Path, action="append", default=[], help="本地 JSON，按轮次重复指定"
    )
    args = p.parse_args(argv)
    if args.stems and (
        len(args.inputs) != 1
        or not args.inputs[0].is_file()
        or args.profile != "balanced"
        or args.download
    ):
        p.error("--stems 需要一个原始文件，使用 balanced 且不能与 --download 联用")
    if not args.inputs and not args.download:
        p.error("请指定文件或文件夹")
    if not 1 <= args.threads <= 128:
        p.error("线程数需在 1 到 128 之间")
    if args.mode == "a" and (args.advisor or args.plan):
        p.error("使用 --mode ab 启用参数控制器")
    if args.mode == "ab":
        if args.advisor is None:
            args.advisor = (
                "api"
                if not args.offline and os.getenv("OPENAI_API_KEY") and not args.plan
                else "manual"
            )
        if args.advisor == "api" and (
            args.plan or args.offline or not os.getenv("OPENAI_API_KEY")
        ):
            p.error("API 需要 OPENAI_API_KEY 且不与 --offline、--plan 混用")
        if args.plan and (len(args.inputs) != 1 or not args.inputs[0].is_file()):
            p.error("回放计划时只允许输入一个文件")
        if len(args.plan) > args.rounds or (
            args.advisor == "replay" and len(args.plan) != args.rounds
        ):
            p.error("计划个数与 --rounds 不符")
    else:
        args.advisor = "none"
    return args


def main(argv=None):
    args = parse(argv)
    if args.download:
        names = None if args.profile == "studio" else [models.KIM, "04573f0d-f3cf25b2.th"]
        models.ensure(args.models, names, args.offline)
    files = []
    for path in args.inputs:
        if path.is_dir():
            files.extend(
                sorted(x for x in path.iterdir() if x.is_file() and x.suffix.lower() in EXT)
            )
        else:
            files.append(path)
    if not files and args.inputs:
        raise SystemExit("未找到支持的音频")
    plans = [json.loads(p.read_text(encoding="utf-8-sig")) for p in args.plan]
    ok = True
    for path in files:
        try:
            t = time.perf_counter()
            print(f"正在处理 {path.name}", flush=True)
            x = audioio.decode(path)
            if args.stems:
                stems = {k: audioio.decode(p) for k, p in zip(("kim", "dem"), args.stems)}
                if any(v.shape != x.shape for v in stems.values()):
                    raise ValueError("外部分轨与原始音频解码后的长度不一致")
            else:
                stems = audioio.predict(
                    x, args.models, args.work, args.profile, args.threads, args.offline, args.fp32
                )
            name = re.sub(r"[^\w.-]", "_", path.stem)[:48] + "-" + audioio.pcm_id(x)[:8]
            folder = args.out / name
            i = 1
            while folder.exists():
                i += 1
                folder = args.out / (name + "-" + str(i))
            r = job(
                x,
                stems,
                folder,
                path.name,
                args.advisor,
                plans,
                args.rounds,
                args.model,
                args.speech,
                bool(args.stems),
            )
            print(
                f"{r['status']} | {time.perf_counter() - t:.1f} s | {folder.resolve() / 'index.html'}",
                flush=True,
            )
            if r["status"] == "pending":
                print(
                    f"等待 GPT 参数，见 request_{len(r['rounds']) + 1}.json。接入 API 可自动运行。"
                )
            if r["status"] == "error":
                ok = False
            del x, stems
        except Exception as e:
            ok = False
            print(f"{path.name} 处理失败。{e}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
