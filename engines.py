"""人声分离、去混响与语音增强的 CPU 推理步骤。输入、输出均为 44.1 kHz 浮点 PCM。"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

SR = 44_100
_DEMUCS = "04573f0d-f3cf25b2.th"
_ROFORMER = "dereverb_echo_mbr_fused.ckpt"
_CONFIG = "config_dereverb_echo_mel_band_roformer_v2.yaml"
_SHA256 = {
    _DEMUCS: "f3cf25b222c4eed7cd49dd8b2c9597d50c18bd154090f7b919cfa5f93cf22c49",
    _ROFORMER: "1596b1063238f487d54a0510a8c92cb28c000c803a271dd618ac49efc99ef3f7",
    _CONFIG: "b801c49dbc09372f85281127adde7ded28f475d98e9940efba4a2f45202b38f2",
}


def _verify(models_dir: str | Path, name: str) -> Path:
    path = Path(models_dir) / name
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != _SHA256[name]:
        raise ValueError(f"模型文件 SHA-256 不匹配，请重新下载 {name}")
    return path


def _stereo(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 2 or audio.shape[0] != 2 or audio.shape[1] == 0:
        raise ValueError("输入应为 (2, 采样点数) 的非空立体声数组")
    return audio


def demucs_vocals(stereo2xN, models_dir, threads=2):
    """HTDemucs-FT 人声专用权重。使用固定分块，不启用随机移位。"""
    import torch
    from demucs.apply import apply_model
    from demucs.states import load_model

    torch.set_num_threads(threads)
    x = torch.from_numpy(_stereo(stereo2xN).copy())
    mono = x.mean(0)
    mean, std = mono.mean(), mono.std() if len(mono) > 1 else mono.std(unbiased=False)
    if std <= 1e-10:
        std = x.std(unbiased=False)
    if not torch.isfinite(std) or std <= 1e-10:
        return np.zeros(tuple(x.shape), dtype=np.float32)

    # 旧版 Demucs 权重包含 Python 类。只读取与锁定的完整散列值一致的文件。
    path = _verify(models_dir, _DEMUCS)
    model = load_model(torch.load(path, map_location="cpu", weights_only=False))
    model.eval()
    with torch.no_grad():
        stems = apply_model(
            model,
            ((x - mean) / std)[None],
            shifts=0,
            split=True,
            overlap=0.18,
            progress=True,
            device="cpu",
        )[0]
        vocal = stems[model.sources.index("vocals")].numpy()
        return vocal * std.item() + mean.item()


def _load_roformer(models_dir, bf16):
    import torch
    import yaml

    if __package__:
        from .roformer_net.mel_band_roformer import MelBandRoformer
    else:
        from roformer_net.mel_band_roformer import MelBandRoformer

    cfg = _verify(models_dir, _CONFIG).read_text(encoding="utf-8")
    # 配置中的 Python tuple 仅用于多分辨率窗长。安全读取后再转为元组。
    params = yaml.safe_load(cfg.replace("!!python/tuple", ""))["model"]
    key = "multi_stft_resolutions_window_sizes"
    params[key] = tuple(params[key])
    params["flash_attn"] = True
    state = torch.load(
        _verify(models_dir, _ROFORMER), map_location="cpu", weights_only=True, mmap=True
    )
    state = state.get("state_dict", state)
    with torch.no_grad():
        model = MelBandRoformer(**params)
        model.load_state_dict(state, strict=True)
        model.eval()
        if bf16:
            model.bfloat16()
            # 旋转位置编码保留原始 float32 精度。
            for layer in model.modules():
                if "Rotary" in type(layer).__name__:
                    layer.float()
            for name, value in state.items():
                if name.endswith("rotary_embed.freqs"):
                    model.get_parameter(name).copy_(value.float())
    return model


def dereverb(stereo2xN, models_dir, chunk, overlap, threads=4, bf16=True):
    """用 MelBand Roformer 去除混响和回声。chunk 和 overlap 单位均为秒。"""
    import torch

    torch.set_num_threads(threads)
    x = _stereo(stereo2xN)
    n = x.shape[1]
    # 模型的 STFT 步长为 441 样本。每块必须是步长的整数倍。
    length = round(float(chunk) * 100) * 441
    fade = round(float(overlap) * SR)
    if length <= 1024 or not 0 < fade <= length // 2:
        raise ValueError("分块必须大于 1024 采样点，重叠长度须大于零且不超过块长的一半")
    step = length - fade
    if n <= length:
        starts = [0]
        x = np.pad(x, ((0, 0), (0, length - n)), mode="reflect")
    else:
        starts = list(range(0, n - length, step)) + [n - length]
        if len(starts) > 2 and starts[-1] - starts[-2] < 0.33 * step:
            starts = np.linspace(0, n - length, len(starts) - 1, dtype=int).tolist()

    envelope = np.ones(length, dtype=np.float32)
    envelope[:fade] = np.sin(np.linspace(0, np.pi / 2, fade)) ** 2
    envelope[-fade:] = envelope[:fade][::-1]
    summed = np.zeros_like(x)
    divisor = np.zeros(x.shape[1], dtype=np.float32)
    model = _load_roformer(models_dir, bf16)
    with torch.inference_mode():
        for i, start in enumerate(starts):
            end = start + length
            print(f"  MelBand Roformer {i + 1}/{len(starts)}", flush=True)
            block = torch.from_numpy(x[:, start:end].copy()).unsqueeze(0)
            y = model(block)[0].float().numpy().reshape(2, length)
            weight = envelope.copy()
            if start == 0:
                weight[:fade] = 1
            if end >= n:
                weight[-fade:] = 1
            summed[:, start:end] += y * weight
            divisor[start:end] += weight
    return summed[:, :n] / np.maximum(divisor[:n], 1e-6)[None]


def deepfilter(monoN):
    """对单声道引导轨做 141 Hz 高通和 DeepFilterNet3 增强，补偿重采样延迟。"""
    from deepfilternet_rs import DeepFilterNet
    from scipy import signal

    mono = np.asarray(monoN, dtype=np.float32)
    if mono.ndim != 1 or mono.size <= 18:
        raise ValueError("DeepFilterNet 输入须为超过 18 个采样点的一维单声道数组")
    sos = signal.butter(5, 141, fs=SR, btype="highpass", output="sos")
    x = signal.sosfiltfilt(sos, mono).astype(np.float32)
    hz = 48_000
    padded = np.pad(0.5 * x, [SR, SR])
    samples = signal.resample_poly(padded, hz, SR).astype(np.float32)
    model = DeepFilterNet(min_db_thresh=-25)
    y = np.r_[model.push(samples), model.finish()]

    # 前后各补一秒，以输入的前七秒估计剩余延迟。静音时避免随机偏移。
    stop = min(hz * 8, len(y), len(samples))
    lag = 0
    if stop > hz:
        cc = signal.correlate(y[hz:stop], samples[hz:stop])
        candidate = int(np.argmax(cc)) - (stop - hz - 1)
        if abs(candidate) < hz // 2 and cc.max() > 1e-10:
            lag = candidate
    enhanced = signal.resample_poly(y[hz + lag :], SR, hz)
    if len(enhanced) < len(mono):
        enhanced = np.pad(enhanced, (0, len(mono) - len(enhanced)))
    return (2 * enhanced[: len(mono)]).astype(np.float32, copy=False)
