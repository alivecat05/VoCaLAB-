"""Track the dominant coherent direction of a stereo vocal estimate.

The analysis uses the principal axis of the Mid/Side covariance. Positive
angles lean left. 45 degrees is hard left, 90 degrees is pure Side. The
axis says nothing about who sings, so retain the stereo estimate separately.
"""

import numpy as np
from scipy import fft
from scipy import ndimage as nd

_BLOCK = 256
_EPS = 1e-16


def _smooth_gate(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def _analyse(frames, window, sr):
    """Return energy, two second moments and the strongest short-lag correlation."""
    freq = fft.rfftfreq(len(window), 1 / sr)
    band = np.interp(
        freq,
        [0, 40, 100, 180, 850, 1700, 3600, 6800, 10000, 18000],
        [0, 0.06, 0.8, 1, 1, 0.7, 0.4, 0.17, 0.07, 0.02],
    ).astype(np.float32)
    # DC and Nyquist have no mirror partner in an rFFT.
    band[[0, -1]] *= 0.5
    lag = max(1, round(0.0025 * sr))
    moments = np.empty((4, frames.shape[1]), dtype=np.float64)
    for a in range(0, frames.shape[1], _BLOCK):
        b = a + _BLOCK
        left, right = fft.rfft(frames[:, a:b] * window)
        ll, rr = np.abs(left) ** 2, np.abs(right) ** 2
        total = ll + rr
        # Compress bin power before pooling so a single loud note has less leverage.
        w = band / (total + _EPS) ** 0.2
        cross = (left * right.conj()) * w
        moments[0, a:b] = (w * total).sum(axis=1)
        moments[1, a:b] = 2 * cross.real.sum(axis=1)
        moments[2, a:b] = (w * (ll - rr)).sum(axis=1)
        cross[:, [0, -1]] *= 2
        corr = fft.irfft(cross, norm="forward")
        moments[3, a:b] = np.maximum(
            np.max(np.abs(corr[:, : lag + 1]), axis=1),
            np.max(np.abs(corr[:, -lag:]), axis=1),
        )
    return moments


def _track(moments):
    # The doubled angle avoids the discontinuity at the pure Side direction.
    weighted = moments / np.sqrt(moments[0] + _EPS)
    fast = nd.gaussian_filter1d(weighted, 2.1, axis=1)
    slow = nd.gaussian_filter1d(weighted, 6.5, axis=1)
    # Follow rapid motion while it is unambiguous. Pool over a longer
    # context for diffuse harmonies or brief gaps between syllables.
    focus = _smooth_gate(np.hypot(fast[1], fast[2]) / (fast[0] + _EPS), 0.5, 0.85)
    energy, real, imag, peak = fast * focus + slow * (1 - focus)
    real, imag, peak = np.array([real, imag, peak]) / (energy + _EPS)
    # A reporting threshold must not mute quieter antiphase syllables.
    active = energy > max(energy.max() * 0.01, _EPS)
    present = energy > max(energy.max() * 1e-5, _EPS)
    confidence = np.clip(np.hypot(real, imag), 0, 1)
    confidence[~present] = 0
    angle = 0.5 * np.arctan2(imag, real)
    angle[~present] = 0
    # Eigenvectors have ambiguous sign. Preserve polarity through coherent
    # passages, then anchor each to Mid (or left for pure antiphase).
    axis = angle.copy()
    edges = np.flatnonzero(np.diff(np.r_[False, confidence > 0.28, False]))
    for a, b in edges.reshape(-1, 2):
        track = 0.5 * np.unwrap(2 * angle[a:b])
        mid = np.average(np.cos(track), weights=energy[a:b])
        if mid < -0.25 or (abs(mid) <= 0.25 and np.mean(np.sin(track)) < 0):
            track += np.pi
        axis[a:b] = track
    # A short interchannel delay can produce severe comb filtering when
    # folded to Mid. Fade to the fixed left reference only for strong evidence.
    delay = _smooth_gate(peak, 0.72, 0.92) * _smooth_gate(peak - abs(real), 0.05, 0.24)
    delay = nd.gaussian_filter1d(delay * present, 2)
    return axis, angle, confidence, active, delay


def _render(frames, window, axis, confidence, delay, strength):
    hop = len(window) // 4
    n = len(axis)
    out = np.zeros((n + 3) * hop, dtype=np.float32)
    cs, sn = np.cos(axis).astype("f"), np.sin(axis).astype("f")
    # The steering response reaches unity faster than the rejection mask.
    # Weakly localized frames fall back to Mid.
    steer = 1 - (1 - strength) ** 2
    mix = (steer * _smooth_gate(confidence, 0.28, 0.76)).astype("f")
    ref = (steer * delay).astype("f")
    # Adjacent block halos cover the full temporal smoothing kernel.
    for a in range(0, n, _BLOCK):
        b = min(a + _BLOCK, n)
        lo, hi = max(0, a - 5), min(n, b + 5)
        s = slice(lo, hi)
        left, right = fft.rfft(frames[:, s] * window)
        mid, side = 0.5 * (left + right), 0.5 * (left - right)
        voice = mid * cs[s, None] + side * sn[s, None]
        other = side * cs[s, None] - mid * sn[s, None]
        pv = nd.gaussian_filter(np.abs(voice) ** 2, (1.25, 1.1), truncate=3)
        po = nd.gaussian_filter(np.abs(other) ** 2, (1.25, 1.1), truncate=3)
        # Bound rejection to protect doubles, breath and wide harmonies.
        gain = 1 - (0.5 * strength) * po / (pv + po + _EPS)
        y = mid + mix[s, None] * (voice * gain - mid)
        y += ref[s, None] * (left - y)
        # Four periodic Hann windows at 75% overlap sum to 1.5 when squared.
        chunk = fft.irfft(y[a - lo : b - lo]) * (window / 1.5)
        for j in range(4):
            out[(a + j) * hop : (b + j) * hop] += chunk[:, j * hop : (j + 1) * hop].reshape(-1)
    return out


def process(stereo, sr=44100, strength=0.75):
    """Return (float32 mono lead, JSON-compatible diagnostics) for a (2, N) stem.

    Strength zero yields the exact arithmetic channel mean. No peak limiter
    or loudness normalization is applied. Confidence measures spatial coherence,
    not vocal probability. Report samples start at time 0 with spacing step_s.
    """
    sr, strength = float(sr), float(strength)
    x = np.asarray(stereo, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] != 2 or not np.isfinite(x).all():
        raise ValueError("stereo must contain two finite channels shaped (2, N)")
    if not 8000 <= sr <= 192000 or not 0 <= strength <= 1:
        raise ValueError("sr must be in [8000, 192000] and strength in [0, 1]")
    hop = max(8, round(0.01 * sr))
    n = x.shape[1]
    pad = 3 * hop
    window = np.hanning(4 * hop + 1)[:-1].astype("f")
    buf = np.pad(x, ((0, 0), (pad, pad + (-n) % hop)))
    frames = np.lib.stride_tricks.sliding_window_view(buf, len(window), axis=1)[:, ::hop]
    axis, angle, confidence, active, delay = _track(_analyse(frames, window, sr))
    if strength == 0 or np.array_equal(x[0], x[1]):
        out = 0.5 * (x[0] + x[1])
    else:
        out = _render(frames, window, axis, confidence, delay, strength)[pad : pad + n].copy()

    # The first frame is centered one hop before t=0.
    stops = 1 + (n + hop - 1) // hop
    stride = int(np.ceil(0.1 * sr / hop))
    sample = slice(1, stops, stride)
    active[0] = False
    active[stops:] = False
    degrees = np.where(active, np.rad2deg(angle), 0)
    confidence[~active] = 0
    ll, rr, lr, yy = (
        float(np.einsum("i,i->", a, b, dtype=np.float64))
        for a, b in ((x[0], x[0]), (x[1], x[1]), (x[0], x[1]), (out, out))
    )
    report = {
        "strength": strength,
        "step_s": float(stride * hop / sr),
        "angle_deg": np.round(degrees[sample], 2).tolist(),
        "confidence": np.round(confidence[sample], 3).tolist(),
        "mean_confidence": float(confidence[active].mean()) if active.any() else 0.0,
        "p95_abs_angle_deg": float(np.percentile(abs(degrees[active]), 95))
        if active.any()
        else 0.0,
        "antiphase_fraction": float((abs(degrees[active]) > 45).mean()) if active.any() else 0.0,
        "delay_guard_fraction": float((delay[active] > 0.5).mean()) if active.any() else 0.0,
        "input_corr": float(np.clip(lr / np.sqrt(ll * rr), -1, 1)) if ll * rr else 0.0,
        "output_gain_db": float(10 * np.log10((yy + _EPS) / (0.5 * (ll + rr) + _EPS))),
    }
    return out, report
