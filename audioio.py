"""Local decoding, content-addressed model inference and lossless output."""

import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

import engines
import mdx
import models

SR = 44100


def decode(path):
    """解码为 44.1 kHz 双声道 PCM。FFmpeg 自动移除 MP3 的编码器延迟。"""
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    raw = subprocess.check_output(
        [
            ffmpeg,
            "-v",
            "error",
            "-nostdin",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(Path(path).resolve()),
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    if not raw or len(raw) % 8:
        raise ValueError("没有读到完整的双声道音频")
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 2).T


def pcm_id(x):
    return hashlib.sha256(np.ascontiguousarray(x.T, dtype="<f4")).hexdigest()


def verify(y, shape):
    if y.shape != shape or y.dtype != np.float32 or not np.isfinite(y).all():
        raise ValueError("模型或缓存的数据维度、数值无效")
    return y


def write(path, y):
    if not np.isfinite(y).all():
        raise ValueError("无效音频")
    factor = min(1.0, 0.95 / max(float(np.max(np.abs(y))), 1e-8))
    sf.write(path, (y * factor).T, SR, subtype="PCM_24")
    return round(float(factor), 7)


def predict(x, root, work, profile="balanced", threads=4, offline=False, fp32=False):
    """No executable data in the track cache. Stems are shared across A/B."""
    verify(x, (2, x.shape[-1]))
    if not x.shape[-1]:
        raise ValueError("音频不能为空")
    if profile not in ("balanced", "studio"):
        raise ValueError(profile)
    tags = ["kim", "dem"]
    if profile == "studio":
        tags += ["ft", "fox", "dry32" if fp32 else "dry"]
    folder = Path(work) / "v1" / pcm_id(x)
    folder.mkdir(parents=True, exist_ok=True)
    stems = {}
    for tag in tags:
        dst = folder / (tag + ".npy")
        if dst.exists():
            stems[tag] = verify(np.load(dst, mmap_mode="r", allow_pickle=False), x.shape)
            continue
        names = {
            "kim": [models.KIM],
            "dem": [engines._DEMUCS],
            "ft": [models.FT],
            "fox": [models.FOX],
        }.get(tag, [engines._ROFORMER, engines._CONFIG])
        if np.max(np.abs(x)) < 1e-8:
            y = np.zeros_like(x)
        else:
            model_dir = models.ensure(root, names, offline)
            if tag == "dem":
                y = engines.demucs_vocals(x, model_dir, threads)
            elif tag.startswith("dry"):
                y = engines.dereverb(stems["kim"], model_dir, 6, 1, threads, not fp32)
            else:
                y = mdx.separate(
                    stems["kim"] if tag == "fox" else x, model_dir / names[0], threads
                )
        verify(y, x.shape)
        with tempfile.NamedTemporaryFile(dir=folder, delete=False, suffix=".tmp") as f:
            np.save(f, y, allow_pickle=False)
        Path(f.name).replace(dst)
        stems[tag] = y
    if fp32 and "dry32" in stems:
        stems["dry"] = stems.pop("dry32")
    return stems
