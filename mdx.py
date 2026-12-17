"""CPU inference for the three 44.1 kHz MDX models.

The two vocal models predict a vocal track. FoxJoy predicts the reverb to
subtract from its input. All input and output arrays have shape (2, samples).
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import fft, signal


class Model(NamedTuple):
    fft_size: int
    frames: int
    compensation: float


# Settings from TRvlvr/application_data, mdx_model_data/model_data.json.
MODELS = {
    "Kim_Vocal_2.onnx": Model(7680, 256, 1.009),
    "UVR-MDX-NET-Voc_FT.onnx": Model(7680, 256, 1.021),
    "Reverb_HQ_By_FoxJoy.onnx": Model(6144, 512, 1.035),
}
HOP = 1024
BINS = 3072
OVERLAP = 0.22


def _predict_chunk(chunk, session, model, window):
    """Predict a complex stereo spectrum and remove the model's edge context."""
    n = model.fft_size
    trim = n // 2
    nt = model.frames
    # The input already contains the model's left and right context. Extra
    # reflection centers the STFT frames on the same grid used for training.
    buffer = np.pad(chunk, ((0, 0), (trim, trim)), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(buffer, n, axis=-1)
    spectrum = fft.rfft(frames[:, ::HOP] * window)
    # Re(L), Im(L), Re(R), Im(R), with frequency before time.
    packed = spectrum[:, :, :BINS].view(np.float32).reshape(2, nt, BINS, 2)
    features = np.ascontiguousarray(packed.transpose(0, 3, 2, 1)).reshape(1, 4, BINS, nt)
    features[:, :, :3, :] = 0.0
    prediction = session.run(None, {"input": features})[0]

    packed = prediction.reshape(2, 2, BINS, nt).transpose(0, 3, 2, 1)
    spectrum[:, :, :BINS] = np.ascontiguousarray(packed).view(np.complex64)[:, :, :, 0]
    spectrum[:, :, BINS:] = 0.0
    buffer.fill(0)
    norm = np.zeros(buffer.shape[1], np.float32)
    for i, frame in enumerate((fft.irfft(spectrum) * window).transpose(1, 0, 2)):
        pos = i * HOP
        buffer[:, pos : pos + n] += frame
        norm[pos : pos + n] += window**2
    # First trim undoes STFT centering. Second trim drops model context.
    reconstructed = buffer[:, trim:-trim] / norm[trim:-trim]
    return reconstructed[:, trim:-trim]


def separate(x, model_path, threads=3):
    """Run a local ONNX model on a (2, N) stereo waveform and return float32.

    Set threads to a positive CPU thread count. The model file must retain its
    original filename. No file is downloaded or written by this function.
    """
    import onnxruntime as ort

    path = Path(model_path)
    if path.name not in MODELS:
        raise ValueError(f"Unknown MDX model: {path.name}. Expected one of {tuple(MODELS)}")
    if threads < 1:
        raise ValueError("threads must be positive")
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] != 2 or x.shape[1] == 0:
        raise ValueError("x must have shape (2, N) with N > 0")
    if not np.isfinite(x).all():
        raise ValueError("x contains non-finite samples")

    options = ort.SessionOptions()
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    model = MODELS[path.name]
    n = model.fft_size
    window = signal.windows.hann(n, sym=False).astype(np.float32)
    count = x.shape[1]
    block = (model.frames - 1) * HOP
    interior = block - n
    step = int(interior * (1 - OVERLAP))
    positions = np.arange(0, count, step)
    if len(positions) > 1 and positions[-2] + interior >= count:
        positions = positions[:-1]

    padded = np.pad(x, ((0, 0), (n // 2, block)))
    weight = signal.windows.tukey(interior, alpha=0.6).astype(np.float32)
    out = np.zeros_like(padded)
    norm = np.zeros(padded.shape[1], np.float32)
    for i, start in enumerate(positions):
        chunk = padded[:, start : start + block]
        content = _predict_chunk(chunk, session, model, window)
        fade = weight.copy()
        if i == 0:
            fade[: interior // 2] = 1
        if i == len(positions) - 1:
            fade[interior // 2 :] = 1
        out[:, start : start + interior] += content * fade
        norm[start : start + interior] += fade
        print(f"{path.name}  {i + 1}/{len(positions)}", flush=True)

    return out[:, :count] / norm[:count] * model.compensation
