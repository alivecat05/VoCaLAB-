"""准备 SiSEC18-MUS 7s Excerpts 的 50 对测试片段，详见本目录 README.md。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import soundfile as sf

URL = "https://github.com/sigsep/sigsep-mus-db/releases/download/v0.4.0/MUSDB18-7-STEMS.zip"
SHA256 = "365f66acffc57282e474a4c24b32afec3678258c50b8d45646ac849b0a287df3"
SR, N = 44100, 299880  # 测试流声明时长 6.800 秒，忽略末尾的 AAC 补齐样本。
HOP = SR // 5


def find_ffmpeg() -> str:
    binary = shutil.which("ffmpeg")
    if binary:
        return binary
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError("请安装 FFmpeg 并加入 PATH，或安装 imageio-ffmpeg。") from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def verify(path: Path) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError(f"文件校验不通过，请核对官方 STEMS 压缩包和下载完整性。文件为 {path}")


def decode(src: Path, folder: Path, ffmpeg: str) -> tuple[np.ndarray, np.ndarray]:
    folder.mkdir(parents=True)
    args = [ffmpeg, "-nostdin", "-v", "error", "-threads", "1", "-i", str(src)]
    outputs = [folder / "mix.wav", folder / "vocals.wav"]
    for stream, path in zip((0, 4), outputs):
        args += ["-map", f"0:a:{stream}", "-vn", "-threads", "1", "-c:a", "pcm_f32le", str(path)]
    subprocess.run(args, check=True)
    signals = []
    for path in outputs:
        signal, sr = sf.read(path, frames=N)
        if sr != SR or signal.shape != (N, 2) or not np.isfinite(signal).all():
            raise ValueError(f"采样率、样本数、声道数或数据异常。文件为 {path}")
        sf.write(path, signal, sr, subtype="FLOAT")
        signals.append(signal)
    return signals[0], signals[1]


def db(signal):
    return 10 * np.log10(1e-16 + np.mean(signal**2))


def energy(signal):
    return np.mean(signal.reshape(N // HOP, -1) ** 2, axis=1)


def stereo_width(signal):
    left, right = signal.T
    return db(left - right) - db(left + right)


def measure(mix, vocal):
    # 参考人声仅用于描述测试条件。评测时保留整个片段。
    rms2 = energy(vocal)
    active = (rms2 > 10**-4.2) & (rms2 > energy(mix) * 0.01)
    return dict(
        seconds=N / SR,
        vocal_dbfs=db(vocal),
        mix_dbfs=db(mix),
        vocal_to_other_db=db(vocal) - db(mix - vocal),
        mix_side_to_mid_db=stereo_width(mix),
        vocal_side_to_mid_db=stereo_width(vocal),
        vocal_pct=active.mean() * 100,
        vocal_windows_200ms="".join("1" if b else "0" for b in active),
    )


def prepare(archive: Path, destination: Path, ffmpeg: str) -> None:
    verify(archive)
    rows = []
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as tmp:
        sources = sorted(
            p for p in z.namelist() if p.startswith("test/") and p.endswith(".stem.mp4")
        )
        if len(sources) != 50:
            raise ValueError("测试曲目数量异常，预期为 50 首。")
        src = Path(tmp) / "track.mp4"
        for i, name in enumerate(sources, 1):
            # 不将压缩包中的路径或曲名用作本地文件名，编号只由测试集排序决定。
            src.write_bytes(z.read(name))
            mix, vocal = decode(src, destination / "all" / f"{i:02d}", ffmpeg)
            title = Path(name).name.removesuffix(".stem.mp4")
            rows.append(dict(id=f"{i:02d}", track=title, **measure(mix, vocal)))
            if i % 10 == 0:
                print(f"已解码 {i}/50", flush=True)
    with (destination / "all.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="待创建的数据目录，包含 all.csv 与 all/01 至 all/50")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--archive", type=Path, help="本地 MUSDB18-7-STEMS.zip 的路径")
    group.add_argument("--download", action="store_true", help="联网下载官方片段包，约 147 MB")
    args = p.parse_args()
    if args.output.exists():
        p.error(f"输出目录已存在，请指定新的路径。当前路径为 {args.output}")
    ffmpeg = find_ffmpeg()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        archive = args.archive
        if args.download:
            archive = Path(tmp) / "samples.zip"
            print("正在下载 SiSEC18-MUS 片段包…", flush=True)
            request = Request(URL, headers={"User-Agent": "AliveCat-VocalLab/1.0"})
            with urlopen(request, timeout=120) as source, archive.open("wb") as dest:
                shutil.copyfileobj(source, dest, length=1024 * 1024)
        prepared = Path(tmp) / "prepared"
        prepare(archive, prepared, ffmpeg)
        prepared.rename(args.output)
    print(f"已生成 50 对本地测试音频，目录为 {args.output}")


if __name__ == "__main__":
    main()
