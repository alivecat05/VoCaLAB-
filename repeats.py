"""Find phase-aligned repeats, then use them as *evidence* for leakage only.

A repeated backing beat is not permission to subtract the whole beat. A repeated
lyric is not permission to replace a syllable. All gains act on the local lead
spectrum and a match must also pass an independent local coherence test.
"""

from typing import NamedTuple

import numpy as np
from scipy import fft, ndimage, signal


class _Match(NamedTuple):
    start: int
    end: int
    lag: int
    kind: str
    confidence: float


# 50 ms feature spacing and 100 ms feature windows. Each anchor spans 600 ms.
_WIDTH = 11
_STRIDE = 4


def _analyse(x, sr):
    """Spectral fingerprints plus a low-rate waveform for alignment."""
    scale = max(1, round(sr / 5600))
    rate = sr / scale
    hop = round(rate / 20)
    sos = signal.butter(3, 140, fs=rate, btype="highpass", output="sos")
    high = signal.sosfilt(sos.astype("f"), signal.resample_poly(x, 1, scale))
    wave = signal.lfilter(np.array([1, -0.8], "f"), np.ones(1, "f"), high)
    envelope = ndimage.uniform_filter1d(wave**2, 2 * hop)
    floor = np.percentile(envelope[::hop], 94) * 0.008 + 1e-12
    wave /= np.sqrt(np.maximum(envelope, 0) + floor)

    frames = np.lib.stride_tricks.sliding_window_view(high, 2 * hop)[::hop]
    window = signal.windows.hann(2 * hop).astype("f")
    spec = abs(fft.rfft(frames * window)) ** 2
    bands = np.geomspace(145, min(2600, rate * 0.47), 26)
    edges = np.unique(np.rint(bands * 2 * hop / rate).astype(int))
    power = np.add.reduceat(spec, edges, axis=1)[:, :-1]
    energy = power.sum(1)
    reference = np.percentile(energy, 97) + 1e-10
    f = np.log1p(power * 100 / reference)
    f -= np.median(f, axis=0)
    f -= 0.83 * f.mean(1, keepdims=True)
    f = np.hstack((f, 0.4 * np.diff(f, axis=0, prepend=f[:1])))
    f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1)
    f *= np.minimum(1, energy[:, None] * 2e3 / reference)
    return f.astype("f"), wave, scale, hop


def _candidates(features):
    """Scan diagonals of the similarity matrix in bounded row blocks."""
    n = len(features)
    for base in range(0, n - _WIDTH + 1, 256):
        block = features[base : base + 256 + _WIDTH - 1]
        # Row r contains similarity to frames at each relative offset.
        corr = np.einsum("ij,kj->ik", block, features[base:])
        lags = np.zeros_like(corr)
        for r, row in enumerate(corr):
            lags[r, : len(row) - r] = row[r:]
        smooth = ndimage.uniform_filter1d(
            lags, _WIDTH, axis=0, mode="constant", origin=-(_WIDTH // 2)
        )
        for r in range(0, len(block) - _WIDTH + 1, _STRIDE):
            scores = smooth[r, : n - base - r - _WIDTH + 1]
            peaks = signal.find_peaks(scores, distance=6, height=0.55)[0]
            peaks = peaks[peaks >= 14]  # Leave at least 700 ms between starts.
            for lag in peaks[np.argsort(-scores[peaks])[:3]]:
                yield base + r, int(lag), float(scores[lag])


def _find(x, sr, kind):
    if not np.any(x):
        return []
    features, wave, scale, hop = _analyse(x, sr)
    length = (_WIDTH + 1) * hop
    taper = signal.windows.tukey(length, 0.13).astype("f")
    tracks = {}
    for frame, lag, similarity in _candidates(features):
        # Refine a 50 ms spectral match to one decimated sample. The Tukey
        # taper keeps the small circular wrap at the edges out of the peak.
        i, j = frame * hop, (frame + lag) * hop
        a = wave[i : i + length] * taper
        b = wave[j : j + length] * taper
        corr = fft.irfft(fft.rfft(a).conj() * fft.rfft(b), n=length)
        corr /= np.linalg.norm(a) * np.linalg.norm(b) + 1e-11
        near = np.concatenate((corr[-hop:], corr[: hop + 1]))
        pos = int(near.argmax())
        peak = float(near[pos])
        # Periodic tones can have a large but ambiguous correlation peak.
        if peak < max(0.40, 4 * np.sqrt(np.mean(corr[hop:-hop] ** 2))):
            continue
        offset = (j - i + pos - hop) * scale
        runs = tracks.setdefault(round(offset * 250 / sr), [])
        if not runs or frame - runs[-1][-1][0] > 2 * _STRIDE:
            runs.append([])
        runs[-1].append((frame, offset, 0.65 * peak + 0.35 * similarity))

    matches = []
    for runs in tracks.values():
        for run in runs:
            # Require the same lag on two or more anchors, not a single hit.
            if len(run) < 2:
                continue
            lag = int(np.median([item[1] for item in run]))
            confidence = float(np.mean([item[2] for item in run]))
            start = run[0][0] * hop * scale
            end = min((run[-1][0] * hop + length) * scale, len(x) - lag)
            if confidence >= 0.55:
                matches.append(_Match(start, end, lag, kind, min(1.0, confidence)))
    return matches


def _select(matches, n, sr):
    """Avoid hundreds of near-duplicate votes on the same loop."""
    used = np.zeros(1 + n * 20 // sr, bool)

    def quality(m):
        return m.confidence**2 * min(2 * sr, m.end - m.start)

    for m in sorted(matches, key=quality, reverse=True):
        a, b = [used[(m.start + d) * 20 // sr : (m.end + d) * 20 // sr] for d in (0, m.lag)]
        if a.mean() + b.mean() > 1.30:
            continue
        a[:] = b[:] = True
        yield m


def _ramp(x, low, high):
    return np.clip((x - low) / (high - low), 0, 1)


def _loss(data, sr, kind):
    """Return local components to attenuate for a pair of aligned windows."""
    nfft = 2 * fft.next_fast_len(round(0.022 * sr), real=True)
    opts = {"fs": sr, "nperseg": nfft, "noverlap": nfft // 2}
    spectrum = signal.stft(data, **opts)[2]
    # Restrict analysis to plausible leakage in the lead bandwidth.
    bins = min(spectrum.shape[-2], round(10000 * nfft / sr))
    lead, voice, backing = spectrum[:, :, :bins]

    def average(v):
        return ndimage.uniform_filter(v, size=(1, 5, 3))

    p_lead, p_voice, p_backing = [average(abs(x) ** 2) + 1e-14 for x in (lead, voice, backing)]
    # Lead must co-vary positively with estimated backing in THIS recording,
    # and estimated voice must not dominate. This also guards phase cancellation.
    leakage = average((lead * backing.conj()).real) / np.sqrt(p_lead * p_backing)
    risk = _ramp(leakage, 0.54, 0.93)
    risk *= _ramp(p_backing / (p_voice + p_backing), 0.53, 0.90)

    if kind == "backing":
        # Common accompaniment going through different words. Require local
        # agreement across the two backing estimates, allowing a phase offset.
        common = abs(average(backing[:1] * backing[1:].conj()))
        common /= np.sqrt(p_backing[:1] * p_backing[1:])
        risk *= _ramp(common, 0.63, 0.95)
    else:
        # Repeated vocal: only excess over a second *active*, gain-matched
        # take counts as evidence. Shared phonemes and pauses are protected.
        level = p_voice.sum(axis=(1, 2), keepdims=True)
        norm = p_voice / level
        active = norm.mean(axis=1, keepdims=True)
        risk *= _ramp(active[::-1] / active, 0.08, 0.40)
        risk *= _ramp(1 - norm[::-1] / norm, 0.65, 0.94)
    risk = ndimage.uniform_filter(risk, size=(1, 3, 3))
    remove = np.zeros_like(spectrum[0])
    remove[:, :bins] = lead * risk
    return signal.istft(remove, **opts)[1][:, : data.shape[-1]]


def _rms_db(x, reference):
    """Relative difference level, floored at -120 dB also for exact bypass."""
    power = np.sum(x**2, dtype=np.float64)
    ref = np.sum(reference**2, dtype=np.float64)
    return round(float(10 * np.log10(max(1e-12, power / max(1e-20, ref)))), 2)


def process(lead, vocal, mix, sr=44100, strength=0.65):
    """Return a float32 mono lead and a JSON-ready repeat diagnostic.

    Arrays are sample-aligned mono signals. A strength of zero analyses only.
    The reported removed_rms_db is the level of the correction relative to
    the input, not an estimate of SNR. Confidence is a heuristic, not a probability.
    """
    lead, vocal, mix = (np.asarray(x, dtype="f") for x in (lead, vocal, mix))
    if lead.ndim != 1 or lead.shape != vocal.shape or lead.shape != mix.shape:
        raise ValueError("lead, vocal and mix must be aligned mono arrays")
    if not all(np.all(np.isfinite(x)) for x in (lead, vocal, mix)):
        raise ValueError("Audio must be finite")
    if not 0 <= strength <= 1 or sr < 2000 or int(sr) != sr:
        raise ValueError("Expected strength in [0, 1] and integral sample rate >= 2000")
    sr, strength = int(sr), float(strength)
    report = {
        "matches": [],
        "match_count": 0,
        "processed_seconds": 0.0,
        "removed_rms_db": -120.0,
    }
    n = len(lead)
    if n < 1.4 * sr:
        return lead.copy(), report
    backing = mix - vocal
    matches = []
    for source, kind in ((vocal, "vocal"), (backing, "backing")):
        matches.extend(_select(_find(source, sr, kind), n, sr))
    if not matches:
        return lead.copy(), report

    delta, weights = np.zeros_like(lead), np.zeros_like(lead)
    for m in sorted(matches):
        amount = strength * 0.62 * _ramp(m.confidence, 0.52, 0.86)
        total, removed = 0.0, 0.0
        # Split even song-length repetitions into overlapping bounded chunks.
        start = m.start
        while start < m.end and amount > 0:
            # Absorb a short tail to guarantee at least a full STFT window.
            end = start + 5 * sr
            if end + sr // 2 >= m.end:
                end = m.end
            pair = [slice(start + d, end + d) for d in (0, m.lag)]
            data = np.stack([[s[p] for p in pair] for s in (lead, vocal, backing)])
            loss = _loss(data, sr, m.kind)
            loss *= amount
            total += float(np.sum(data[0] ** 2))
            removed += float(np.sum(loss**2))
            fade = signal.windows.tukey(end - start, 0.08 * sr / (end - start)).astype("f")
            for p, part in zip(pair, loss):
                delta[p] += part * fade
                weights[p] += fade
            if end == m.end:
                break
            start = end - round(0.04 * sr)
        report["matches"].append(
            {
                "start_s": round(m.start / sr, 4),
                "end_s": round(m.end / sr, 4),
                "other_start_s": round((m.start + m.lag) / sr, 4),
                "other_end_s": round((m.end + m.lag) / sr, 4),
                "lag_s": round(m.lag / sr, 5),
                "kind": m.kind,
                "confidence": round(m.confidence, 4),
                "correction_rms_pct": round(100 * (removed / max(total, 1e-20)) ** 0.5, 3),
            }
        )
    # Overlapping matches average their proposed corrections. No compounding.
    delta /= np.maximum(1, weights)
    report["match_count"] = len(matches)
    report["processed_seconds"] = round(float(np.count_nonzero(delta) / sr), 3)
    report["removed_rms_db"] = _rms_db(delta, lead)
    return lead - delta, report
