"""Create time-aligned DSP layers once. Apply bounded automation offline per candidate."""

from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

import engines
import repeats
import spatial
import spectral
from audioio import SR, verify

KNOBS = ("demucs", "focus", "isolation", "artifacts", "dry", "speech")
EPS = 1e-16


def rms(x):
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64) + EPS))


def db(x):
    return round(float(20 * np.log10(max(1e-8, x))), 3)


def cos(a, b):
    return float(np.mean(a * b, dtype=np.float64) / (rms(a) * rms(b)))


def bands(mix, voice):
    centers = np.array([31, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000])

    def energies(x):
        total = np.zeros(len(centers))
        for start in range(0, len(x), 20 * SR):
            buf = x[start : start + 20 * SR]
            if len(buf) < 4096:
                buf = np.pad(buf, (0, 4096 - len(buf)))
            hz, density = signal.welch(buf, SR, nperseg=4096)
            idx = np.searchsorted(np.sqrt(centers[1:] * centers[:-1]), hz)
            total += np.bincount(idx, density) * hz[1] * len(buf)
        return [db(v) for v in np.sqrt(total / max(4096, len(x)))]

    return dict(hz=centers.tolist(), mix_db=energies(mix), vocal_db=energies(voice))


def spectrum(x, win=2048):
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    return signal.stft(x, fs=SR, nperseg=win, noverlap=win * 3 // 4)[2]


def agreement_filter(focused, kim, dem, mix):
    """Only subtract a fraction of bins with weak support in the second estimate.
    Protect high-frequency consonants. Suppress uncertain tails in loud backing."""
    out = np.empty_like(focused)
    for start in range(0, len(out), 512 * 600):
        stop = min(start + 512 * 600, len(out))
        lo, hi = max(0, start - 8192), min(len(out), stop + 8192)
        buf = slice(lo, hi)
        z = spectrum(focused[buf])
        a, b, m = [np.abs(spectrum(q[buf])) for q in (kim, dem, mix)]
        agree = 2 * a * b / (a * a + b * b + 1e-13)
        risk = (m * m) / (m * m + 2 * np.abs(z) ** 2 + 1e-13)
        loss = ndimage.gaussian_filter((1 - agree) * (0.34 + 0.58 * risk), (1.15, 1.3))
        loss[240:] *= 0.74
        # Very wide vocals can null in Mid. Do not interpret that as silence.
        loss *= np.clip((a + b) / (np.abs(z) + 1e-8), 0, 1)
        removed = signal.istft(z * loss, fs=SR, nperseg=2048, noverlap=1536)[1]
        out[start:stop] = removed[start - lo : stop - lo]
    return out


def _ramp(values, edges, n):
    """Constant in segment interiors, 280 ms crossfade at internal boundaries."""
    arr = np.empty(n, np.float32)
    for v, a, b in zip(values, edges, edges[1:]):
        arr[a:b] = v
    for i, edge in enumerate(edges[1:-1]):
        r = min(round(SR * 0.14), (edge - edges[i]) // 2, (edges[i + 2] - edge) // 2)
        if r and values[i] != values[i + 1]:
            c = np.linspace(0, np.pi, 2 * r)
            arr[edge - r : edge + r] = values[i] + (0.5 - 0.5 * np.cos(c)) * (
                values[i + 1] - values[i]
            )
    return arr


class Track:
    def __init__(self, mix, stems):
        n = mix.shape[1]
        if not n:
            raise ValueError("Empty input")
        self.n = n
        self.studio = "dry" in stems
        self.mix = verify(mix, (2, n)).mean(0)
        for arr in stems.values():
            verify(arr, (2, n))
        k, d = stems["kim"], stems["dem"]
        if self.studio:
            k = 0.78 * k + 0.22 * stems["ft"]
        self.k, self.d = k.mean(0), d.mean(0)
        self.full = 0.55 * k + 0.45 * d
        self.mid = self.full.mean(0)
        self.lead, pan = spatial.process(self.full, strength=0.88)
        clean, spec = spectral.process(self.lead, self.mix, self.d, strength=1.0)
        fixed, rep = repeats.process(clean, self.mid, self.mix, strength=0.9)
        self.artifact_delta = fixed - self.lead
        self.leak = agreement_filter(self.lead, self.k, self.d, self.mix)
        self.dry = self.speech = None
        if self.studio:
            # Project the same way as for the mixture, bound destructive phase changes.
            dry = spatial.process(
                0.65 * stems["dry"] + 0.35 * (stems["kim"] - stems["fox"]), strength=0.88
            )[0]

            # Do not blend an independent projection with opposite polarity.
            def pooled(a, b):
                energy = np.add.reduceat(a * b, np.arange(0, n, 4410), dtype=np.float64)
                return ndimage.gaussian_filter1d(energy, 1.2)

            corr = pooled(self.lead, dry) / np.sqrt(
                pooled(dry, dry) * pooled(self.lead, self.lead) + 1e-15
            )
            weight = np.clip((corr - 0.12) / 0.43, 0, 1)
            gate = np.interp(np.arange(n), np.arange(len(weight)) * 4410 + 2205, weight).astype(
                "f"
            )
            self.dry = (dry - self.lead) * gate
            if n > 64:
                self.speech = engines.deepfilter(self.lead) - self.lead
            else:
                self.speech = np.zeros_like(dry)
        self.info = dict(
            spatial=pan, spectral=spec, repeats=rep, bands=bands(self.mix, self.lead)
        )
        self.edges = np.linspace(0, n, max(1, min(64, round(n / SR / 8))) + 1, dtype=int).tolist()
        self.stats = [self.describe(i) for i in range(len(self.edges) - 1)]
        self.default = [
            dict(
                demucs=45,
                focus=95 if s["pan95"] > 25 else 65,
                isolation=58 if s["agreement"] < 0.76 else 37,
                artifacts=78,
                dry=38 if self.studio else 0,
                speech=10 if self.studio else 0,
            )
            for s in self.stats
        ]

    def describe(self, i):
        a, b = self.edges[i : i + 2]
        x = slice(a, b)
        angles = self.info["spatial"]["angle_deg"]

        def inside(t):
            return a / SR <= t < b / SR

        def count_events(tag, key):
            return sum(
                inside(m["start_s"]) or inside(m.get("other_start_s", -1))
                for m in self.info[tag][key]
            )

        pan = angles[int(a * 10 / SR) : max(1, int(np.ceil(b * 10 / SR)))]
        return dict(
            id=i,
            start=round(a / SR, 3),
            end=round(b / SR, 3),
            mix_db=db(rms(self.mix[x])),
            vocal_db=db(rms(self.lead[x])),
            agreement=round(cos(self.k[x], self.d[x]), 3),
            demucs_rel_db=db(rms(self.d[x]) / rms(self.k[x])),
            pan95=round(float(np.percentile(np.abs(pan), 95)), 1) if pan else 0,
            events=int(count_events("spectral", "events")),
            pairs=int(count_events("repeats", "matches")),
            suspect_pct=round(100 * rms(self.leak[x]) / rms(self.lead[x]), 2)
            if rms(self.lead[x]) > 1e-6
            else 0,
            artifact_pct=round(100 * rms(self.artifact_delta[x]) / rms(self.lead[x]), 2)
            if rms(self.lead[x]) > 1e-6
            else 0,
        )

    def render(self, settings):
        if len(settings) != len(self.stats):
            raise ValueError("segment count")

        def knob(name):
            return _ramp([row[name] * 0.01 for row in settings], self.edges, self.n)

        focus = knob("focus")
        y = self.mid + focus * (self.lead - self.mid)
        y += (knob("demucs") - 0.45) * (self.d - self.k)
        y -= knob("isolation") * self.leak
        y += knob("artifacts") * self.artifact_delta
        if self.studio:
            y += knob("dry") * self.dry + knob("speech") * self.speech
        if self.n > 32:
            sos = signal.butter(3, 48, fs=SR, btype="highpass", output="sos")
            y = signal.sosfiltfilt(sos, y).astype("f")
        return verify(y, (self.n,))

    def evaluate(self, y):
        """Blind diagnostics. They never use reference vocals. Higher is better."""
        rows = []
        for info, a, b in zip(self.stats, self.edges, self.edges[1:]):
            x = slice(a, b)
            v, k, d, m, z = [
                np.abs(spectrum(q[x], 1024)) for q in (self.lead, self.k, self.d, self.mix, y)
            ]
            common = 2 * k * d / (k * k + d * d + 1e-12)
            core = common**2 * (v * v / (v * v + 0.05 * m * m + 1e-12))
            # Preserve word attacks even in quiet passages, with a local energy floor.
            voice = np.sum(v * v * core, axis=0)
            active = voice > max(1e-10, float(voice.max()) * 0.001)
            target = float(voice.sum() + 1e-12)
            error = float(np.sqrt(np.sum(core * (v - z) ** 2) / target))
            risk = (1 - common) ** 2 * (m * m / (m * m + v * v + 1e-12))
            spill = float(np.sqrt(np.sum(z * z * risk) / (np.sum(v * v) + 1e-12)))
            suspect = self.artifact_delta[x]
            tonal = abs(float(np.mean(y[x] * suspect, dtype=np.float64))) / (
                rms(self.lead[x]) ** 2
            )
            frame_ratio = np.sum(z * z * core, axis=0) / (voice + 1e-12)
            holes = float(np.mean(frame_ratio[active] < 0.40)) if active.any() else 0.0
            level = db(rms(y[x]) / rms(self.lead[x]))
            # When the models disagree AND both estimates are near the noise
            # floor, the tiny denominator makes relative losses unstable.
            quiet = info["vocal_db"] - info["mix_db"] < -32 and abs(info["agreement"]) < 0.1
            if quiet:
                error *= 0.1
                holes = 0.0
            score = 100 - 85 * error - 110 * spill - 85 * tonal - 90 * holes
            rows.append(
                dict(
                    score=round(score, 4),
                    loss=round(error, 4),
                    spill=round(spill, 4),
                    tonal=round(tonal, 4),
                    holes=round(holes, 4),
                    level_db=level,
                    quiet=quiet,
                )
            )
        return dict(score=round(float(np.mean([s["score"] for s in rows])), 4), segments=rows)
