"""下载并校验本地模型。只请求公开权重，音频不会上传。"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

UVR = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/"
META = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/"
ROFORMER = (
    "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/"
)

KIM = "Kim_Vocal_2.onnx"
FT = "UVR-MDX-NET-Voc_FT.onnx"
FOX = "Reverb_HQ_By_FoxJoy.onnx"

FILES = {
    KIM: (UVR, "ce74ef3b6a6024ce44211a07be9cf8bc6d87728cc852a68ab34eb8e58cde9c8b"),
    FT: (UVR, "534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111"),
    FOX: (UVR, "233bb5c6aaa365e568659a0a81211746fa881f8f47f82d9e864fce1f7692db80"),
    "04573f0d-f3cf25b2.th": (
        META,
        "f3cf25b222c4eed7cd49dd8b2c9597d50c18bd154090f7b919cfa5f93cf22c49",
    ),
    "dereverb_echo_mbr_fused.ckpt": (
        ROFORMER,
        "1596b1063238f487d54a0510a8c92cb28c000c803a271dd618ac49efc99ef3f7",
    ),
    "config_dereverb_echo_mel_band_roformer_v2.yaml": (
        ROFORMER,
        "b801c49dbc09372f85281127adde7ded28f475d98e9940efba4a2f45202b38f2",
    ),
}


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ensure(folder, names=None, offline=False):
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    for name in FILES if names is None else names:
        base, expected = FILES[name]
        dest = folder / name
        if dest.is_file():
            if sha256(dest) != expected:
                raise ValueError(f"{dest} 的 SHA-256 不匹配，请移走该文件后重新下载。")
            continue
        if offline:
            raise FileNotFoundError(f"本地缺少 {dest}。联网后去掉 --offline 即可下载。")
        url = base + name
        print(f"下载 {name} …", flush=True)
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".part", delete=False) as temp:
            path = Path(temp.name)
        try:
            req = Request(url, headers={"User-Agent": "AliveCat-VocalLab/1.0"})
            with urlopen(req, timeout=120) as body, path.open("wb") as out:
                shutil.copyfileobj(body, out, length=1024 * 1024)
            if sha256(path) != expected:
                raise ValueError("下载内容与本次使用的权重不同")
            os.replace(path, dest)
        except Exception as exc:
            raise RuntimeError(
                f"无法下载或验证 {name}。可以从 {url} 下载后放到 {folder}。"
            ) from exc
        finally:
            path.unlink(missing_ok=True)
    return folder
