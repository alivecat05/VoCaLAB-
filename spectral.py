"""Conservative rejection of isolated tones and drum spill in a vocal estimate.

Inputs must have the same gain convention, sample rate and time origin. No
fixed song timings or notch list. Attenuation requires both a local acoustic
cue and disagreement between vocal estimates.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy import signal

_EPS = 1e-14
_MAX_EVENTS = 64


def _ramp(x, low, high):
    return np.clip((x - low) / (high - low), 0.0, 1.0)


def _db(power):
    return 10 * np.log10(np.maximum(power, _EPS))


def _harmonic_protection(power, reference, t, k):
    """Estimate how likely a peak belongs to a harmonic stack.

    Refine the peak location to sub-bin resolution. A chance coincidence
    with a subharmonic alone is insufficient to protect a tone. Look for
    at least one other member of the same stack.
    """
    left, mid, right = [_db(power[t, k + i]) for i in (-1, 0, 1)]
    peak = k + np.clip(
        0.5 * (left - right) / np.minimum(left - 2 * mid + right, -0.001), -0.5, 0.5
    )
    guard = np.zeros(len(k), np.float32)
    minimum = 0.025 * power[t, k]

    def present(bins):
        idx = np.rint(bins).astype(int).clip(1, power.shape[1] - 2)
        center = power[t, idx]
        neighbors = np.maximum(power[t, idx - 1], power[t, idx + 1])
        match = (bins < power.shape[1] - 2) & (center > minimum) & (center > 0.68 * neighbors)
        return match, match & (reference[t, idx] < 0.4 * center)

    for degree in range(1, 17):
        f0 = peak / degree
        valid = (f0 > 3) & (f0 < 62)
        if degree == 1:
            matches = present(peak * 2)[0] & present(peak * 3)[0]
        elif degree == 2:
            matches = present(f0)[0] & (present(3 * f0)[0] | present(4 * f0)[0])
        else:
            adjacent = present(peak - f0)[0] | present(peak + f0)[0]
            matches = present(f0)[0] & adjacent
            # A singer's fundamental is often absent. Three additional
            # partials on that grid, some missing from the support stem,
            # protect such a formant without guarding a crossing sweep.
            count = np.zeros(len(t), np.int8)
            missing = np.zeros_like(count)
            for partial in {2, 3, 4, degree - 2, degree - 1, degree + 1, degree + 2} - {
                1,
                degree,
            }:
                aligned, absent = present(partial * f0)
                count += aligned
                missing += absent
            matches |= (count >= 3) & (missing >= 1)
        guard[valid & matches] = 1
    return guard


def _tone_mask(power, reference, mixture, hz):
    """Trace isolated, unsupported peaks, with a soft edge around each ridge."""
    maximum = ndi.maximum_filter1d(power, 5, axis=1)
    frame = power.sum(axis=1)
    baseline = ndi.maximum_filter1d(frame, 35)
    select = (power == maximum) & (power > (0.01 * frame + 0.0005 * baseline + _EPS)[:, None])
    select[:, hz < 550] = False
    select[:, hz > 9500] = False
    select[:, -10:] = False
    t, k = np.nonzero(select)
    score = np.zeros_like(power)
    if not len(k):
        return score

    def around(x):
        return x[t, k - 1] + x[t, k] + x[t, k + 1]

    peak = around(power)
    nearby = ndi.uniform_filter1d(power, 19, axis=1)[t, k] * 19
    isolated = _ramp(peak / (nearby + _EPS), 0.42, 0.84)
    audible = _ramp(peak / (frame[t] + _EPS), 0.035, 0.20)
    deficit = _db(peak) - _db(around(reference))
    in_mix = _ramp(_db(around(mixture)) - _db(peak), -12, -2)
    # Lower trust when the support stem misses the whole passage.
    # A missing passage is weaker evidence than a localized spectral gap.
    trust = _ramp(_db(reference.sum(axis=1)[t]) - _db(frame[t]), -32, -14)
    # Gradually open across an octave above C5. In this range even
    # a spectrally isolated peak could be the singer's fundamental.
    register = _ramp(hz[k], 550, 1100)
    confidence = isolated * audible * in_mix * _ramp(deficit, 5, 18) * trust * register
    keep = confidence > 0
    if not np.any(keep):
        return score
    t, k = t[keep], k[keep]
    guard = _harmonic_protection(power, reference, t, k)
    score[t, k] = confidence[keep] * (1 - 0.88 * guard)
    # Require evidence in adjacent frames. Dilation before smoothing
    # follows moving peaks and covers the Hann main lobe.
    track = ndi.maximum_filter1d(score, 7, axis=1)
    persistent = ndi.uniform_filter1d(track, 5, axis=0)
    score *= _ramp(persistent, 0.2, 0.55)
    spread = ndi.maximum_filter(score, (3, 5))
    return 27.0 * ndi.gaussian_filter(spread, (1.0, 0.8))


def _transient_mask(power, reference, mixture, hz):
    """Reduce short, broadband attacks confirmed in the full mix.

    Check both high-band energy and spectral spread. Apply only a light
    cut, localized to unsupported bins. Unvoiced consonants are ambiguous.
    """
    high = slice(np.searchsorted(hz, min(2800, hz[-1] * 0.5)), None)
    upper = power[:, high]

    def onset(x):
        band = x[:, high].mean(axis=1)
        median = ndi.median_filter(band, 15)
        return _ramp(_db(band) - _db(median), 4, 14)

    # Effective fraction of occupied bins (inverse participation ratio).
    width = upper.mean(axis=1) ** 2 / (np.mean(upper * upper, axis=1) + _EPS**2)
    attack = onset(power) * onset(mixture) * _ramp(width, 0.045, 0.24)
    # Padded STFT endpoints introduce artificial broadband onsets.
    attack[:2] = attack[-3:] = 0
    if not np.any(attack > 0.02):
        return np.zeros_like(power)
    attack = ndi.gaussian_filter1d(ndi.maximum_filter1d(attack, 3), 0.85)
    lack = _db(ndi.uniform_filter1d(power, 11, axis=1)) - _db(
        ndi.uniform_filter1d(reference, 11, axis=1)
    )
    evidence = _ramp(lack, 5, 16) * _ramp(hz, 550, 2900)[None, :]
    return 11.0 * attack[:, None] * ndi.gaussian_filter(evidence, (0.45, 2.0))


def _record(report, mask, power, hz, kind, start, dt, duration):
    """Group adjacent detections, keeping at most 64 strongest examples."""
    if kind == "transient":
        # One event per impulse, not one per high-frequency band.
        labels, count = ndi.label(mask.max(axis=1) >= 1.0)
    else:
        labels, count = ndi.label(mask >= 1.0, np.ones((3, 3), np.int8))
    if not count:
        return
    for group, region in enumerate(ndi.find_objects(labels), start=1):
        frames = region[0]
        if kind == "tonal":
            cut = np.where(labels[region] == group, mask[region], 0)
            offset = region[1].start
        else:
            cut = mask[region]
            offset = 0
        weight = power[region] * (1 - 10 ** (-cut / 10))
        frequency = hz[offset + np.argmax(weight.sum(axis=0))]
        t0 = max(0, (start + frames.start - 0.5) * dt)
        t1 = min(duration, (start + frames.stop - 0.5) * dt)
        if t1 <= t0:
            continue
        report[kind + "_events"] += 1
        report["events"].append(
            {
                "kind": kind,
                "start_s": round(t0, 4),
                "end_s": round(t1, 4),
                "frequency_hz": round(float(frequency), 1),
                "attenuation_db": round(float(cut.max()), 2),
                "_weight": float(weight.sum()),
            }
        )
    report["events"].sort(key=lambda e: -e["_weight"])
    del report["events"][_MAX_EVENTS:]


def process(lead, mix, support, sr=44100, strength=0.65):
    """Return a time-aligned mono float32 array and JSON-safe diagnostics.

    strength scales a soft attenuation mask in dB, from 0 (bypass) to 1.
    The reported frequencies are representative bins, not pitch estimates.
    Event and attenuation statistics refer to the applied STFT mask.
    Events are connected regions with >=1 dB cuts inside each analysis
    block. Long events can span blocks and have multiple entries.
    """
    sr, strength = float(sr), float(strength)
    tracks = [np.asarray(x, dtype=np.float32) for x in (lead, mix, support)]
    lead = tracks[0]
    if lead.ndim != 1 or any(x.shape != lead.shape for x in tracks):
        raise ValueError("lead, mix and support must be aligned 1-D arrays")
    if not 0 <= strength <= 1 or not 8000 <= sr <= 192000:
        raise ValueError("expected strength in [0, 1] and sample rate in [8000, 192000]")
    if any(not np.isfinite(x).all() for x in tracks):
        raise ValueError("nonfinite audio input")
    report = {
        "strength": float(strength),
        "tonal_events": 0,
        "transient_events": 0,
        "event_count": 0,
        "events": [],
        "changed_pct": 0.0,
        "rms_change_db": 0.0,
        "max_attenuation_db": 0.0,
    }
    output = lead.copy()
    n = 4 * round(sr * 512 / 44100)
    if not strength or len(lead) < n or not np.any(lead):
        return output, report
    hop = n // 4
    dt = float(hop / sr)
    hz = np.fft.rfftfreq(n, 1 / sr).astype(np.float32)
    parameters = {"nperseg": n, "noverlap": n - hop}
    # Aligned block starts, with extra context for all time-domain
    # neighborhoods and overlap-add. Reconstruct only the removed signal.
    frames_per_block = max(128, min(768, 1800000 // n))
    context = 40
    block = frames_per_block * hop
    changed = 0
    bins = 0
    for begin in range(0, len(lead), block):
        end = min(begin + block, len(lead))
        lo = max(begin - context * hop, 0)
        hi = min(end + context * hop, len(lead))
        core = slice((begin - lo) // hop, (end - lo + hop - 1) // hop)

        def transform(x, lo=lo, hi=hi):
            return signal.stft(x[lo:hi], **parameters)[2].T

        spectrum = transform(lead)
        power = np.abs(spectrum) ** 2
        mixture = np.abs(transform(tracks[1])) ** 2
        reference = np.abs(transform(tracks[2])) ** 2
        # Compensate for modest differences in model output levels without
        # letting an isolated loud tone inflate the support estimate.
        gain = _db(ndi.uniform_filter1d(power.sum(axis=1), 51)) - _db(
            ndi.uniform_filter1d(reference.sum(axis=1), 51)
        )
        reference *= (10 ** (np.clip(gain, -4, 4) / 10))[:, None]
        tone = _tone_mask(power, reference, mixture, hz) * strength
        transient = _transient_mask(power, reference, mixture, hz) * strength
        for kind, mask in (("tonal", tone), ("transient", transient)):
            _record(report, mask[core], power[core], hz, kind, begin // hop, dt, len(lead) / sr)
        attenuation = np.maximum(tone, transient)
        report["max_attenuation_db"] = max(
            report["max_attenuation_db"], float(attenuation[core].max())
        )
        changed += np.count_nonzero(attenuation[core] >= 1.0)
        bins += attenuation[core].size
        if attenuation.max() > 0:
            spectrum *= 1 - 10 ** (-attenuation / 20)
            removed = signal.istft(spectrum.T, **parameters)[1]
            output[begin:end] -= removed[begin - lo : end - lo]
    report["event_count"] = report["tonal_events"] + report["transient_events"]
    report["events"].sort(key=lambda e: e["start_s"])
    for event in report["events"]:
        del event["_weight"]
    report["changed_pct"] = round(float(100 * changed / bins), 4)
    report["max_attenuation_db"] = round(report["max_attenuation_db"], 2)
    before, after = (np.einsum("i,i->", x, x, dtype=np.float64) for x in (lead, output))
    report["rms_change_db"] = round(float(_db(after) - _db(before)), 4)
    return output, report
