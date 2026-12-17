"""Optional spoken-word print. Reject bright, sustained pitched vocal chops.
This is NOT the default singing preset. No copied phrases or generated speech.
"""

import numpy as np
from scipy import ndimage as nd
from scipy import signal

from audioio import SR


def ramp(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def process(lead):
    x = np.asarray(lead, dtype="f")
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("expected finite mono")
    size, hop = 2048, 441
    if len(x) < size:
        return x.copy(), dict(reduced_s=0.0)
    out = x.copy()
    count = 0
    hz = np.fft.rfftfreq(size, 1 / SR)
    for start in range(0, len(x), 600 * hop):
        end = min(len(x), start + 600 * hop)
        a, b = max(0, start - 60 * hop), min(len(x), end + 60 * hop)
        f, t, z = signal.stft(x[a:b], fs=SR, nperseg=size, noverlap=size - hop)
        power = abs(z) ** 2

        def band(lo, hi):
            return nd.gaussian_filter1d(power[(f >= lo) & (f < hi)].sum(axis=0), 2.6)

        low, body, bright, air = (
            band(80, 490),
            band(490, 1020),
            band(1020, 3450),
            band(3450, 16500),
        )
        total = low + body + bright + air + 1e-13
        lo_db = 10 * np.log10(low / total + 1e-10)
        high_ratio = (bright + 0.55 * body) / total
        # Narrow, upper-mid energy with little voice body. Fricatives get an
        # exemption from the attenuation, as do nearby vowel boundaries.
        risk = (
            (1 - ramp(lo_db, -23, -13))
            * ramp(high_ratio, 0.40, 0.84)
            * (1 - ramp(air / total, 0.12, 0.40))
        )
        risk = nd.minimum_filter1d(risk, 5)
        risk = nd.gaussian_filter1d(risk, 1.6)
        # Use persistent evidence to close the gaps in repeated pitched bursts.
        dense = nd.gaussian_filter1d(risk, 10)
        risk = np.maximum(risk, ramp(dense, 0.41, 0.72) * (1 - ramp(lo_db, -17, -10)))
        gain = 10 ** (-2.55 * np.minimum(risk * 1.2, 1.0))
        # Learn the local spectrum of exposed high-pitched interjections.
        # Estimate their contribution under low voices; never insert a sample.
        noise = np.zeros_like(power)
        idx = np.flatnonzero((risk > 0.88) & (bright > 1e-7))
        if len(idx) >= 8:
            band_sel = (f >= 850) & (f <= 3650)
            mag = nd.gaussian_filter1d(np.sqrt(power[band_sel]), 0.9, axis=0)
            unit = mag / (np.linalg.norm(mag, axis=0, keepdims=True) + 1e-8)
            scores = unit[:, idx].T @ unit
            best = np.argmax(scores, axis=0)
            match = ramp(scores[best, np.arange(len(t))], 0.42, 0.80)
            template = unit[:, idx[best]]
            level = np.sum(template * mag, axis=0)
            ratio = np.minimum(1, level * template / (mag + 1e-8))
            noise[band_sel] = ratio**0.97 * match
            noise = nd.gaussian_filter(noise, (0.75, 0.7))
            noise *= ramp(nd.maximum_filter1d(risk, 101), 0.2, 0.75)
        # For simultaneous speech, attenuate a narrow prominent line only
        # when it continues a high-register event in the neighborhood.
        near = nd.maximum_filter1d(risk, 65)
        prominence = power / (nd.gaussian_filter1d(power, 8, axis=0) + 1e-13)
        peak = nd.maximum_filter(ramp(prominence, 3.2, 7.5), (4, 3))
        mask = nd.gaussian_filter(
            peak * (near * ramp(bright / total, 0.13, 0.56))[None, :], (0.95, 1.4)
        )
        # A whistle can extend from a bright isolated tone into a vowel.
        # Require energy concentrated in a few bins before following it.
        thin = nd.uniform_filter1d(power, 5, axis=0) * 5 / (power.sum(axis=0) + 1e-13)
        thin *= ramp(hz[:, None], 870, 1150) * (1 - ramp(hz[:, None], 3300, 4300))
        line = nd.maximum_filter(ramp(thin, 0.17, 0.45), (5, 5))
        seed = nd.maximum_filter1d(ramp(thin.max(0), 0.33, 0.63), 65)
        cut = nd.gaussian_filter(line * seed, (1.0, 1.65))
        gain_map = (
            (1 - 0.94 * cut)
            * gain[None, :]
            * (1 - 0.96 * noise)
            * (
                1
                - 0.89 * mask * ramp(hz[:, None], 840, 1150) * (1 - ramp(hz[:, None], 2950, 3700))
            )
        )
        y = signal.istft(z * gain_map.astype("f"), fs=SR, nperseg=size, noverlap=size - hop)[1]
        out[start:end] = y[start - a : end - a]
        count += np.count_nonzero((t * SR + a >= start) & (t * SR + a < end) & (risk > 0.5))
    return out, dict(reduced_s=round(count * hop / SR, 3))
