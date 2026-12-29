"""Causal, sample-free stereo percussion. One excitation per measured attack."""

import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

SAMPLE_RATE = 48_000
PAN = {"snare": -0.34, "floor_tom": 0.38, "crash": -0.68, "ride": 0.68}


@dataclass(frozen=True)
class DetectedStickImpact:
    step: int
    stick: str
    piece: str
    normal_impulse_ns: float
    normal_speed_mps: float
    radius_fraction: float
    response_m: float
    stroke: str

    @property
    def sample(self):
        # The first row follows the first integration interval.
        return (self.step + 1) * (SAMPLE_RATE // 480)

    def record(self):
        return {
            **asdict(self),
            "time_s": self.sample / SAMPLE_RATE,
            "sample": self.sample,
        }


def _noise(rng, n, lo, hi):
    sos = butter(2, (lo, hi), fs=SAMPLE_RATE, btype="bandpass", output="sos")
    return sosfilt(sos, rng.standard_normal(n))


def _membrane(hit, energy, rng):
    snare = hit.piece == "snare"
    t = np.arange(int(SAMPLE_RATE * (0.62 if snare else 1.45))) / SAMPLE_RATE
    fundamental = 188 if snare else 76
    tau = 0.017 if snare else 0.033
    phase = 2 * np.pi * fundamental * (t + 0.43 * energy * tau * (-np.expm1(-t / tau)))
    decay = 0.082 if snare else 0.26
    body = np.sin(phase) * np.exp(-t / decay)
    body += (
        (0.23 + 0.38 * hit.radius_fraction)
        * np.sin(1.59 * phase + 0.23)
        * np.exp(-1.68 * t / decay)
    )
    body += 0.22 * np.sin(2.18 * phase) * np.exp(-3.3 * t / decay)
    body *= -np.expm1(-t / 0.0011)
    attack = _noise(rng, len(t), 900, 5800) * np.exp(-t / 0.006)
    if snare:
        wire = _noise(rng, len(t), 1600, 10800) * np.exp(-t / (0.075 + 0.062 * energy))
        return 0.94 * body + 0.96 * attack + 0.74 * wire
    return 1.21 * body + 0.68 * attack + 0.43 * np.sin(0.76 * phase) * np.exp(-t / 0.18)


def _metal(hit, energy, rng):
    crash = hit.piece == "crash"
    t = np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
    modes = np.zeros_like(t)
    # Inharmonic bending modes, short woody transient and a diffuse bronze wash.
    freqs = (
        (479, 727, 1083, 1527, 2283, 2920, 4199, 6095)
        if crash
        else (361, 571, 904, 1374, 2085, 2748, 3774, 4863)
    )
    for k, f in enumerate(freqs):
        phase = 2 * np.pi * rng.uniform(0.995, 1.005) * f * t
        warble = np.sin(2 * np.pi * (3 + k) * t) * energy
        modes += np.sin(phase + warble) * np.exp(-t * (2.4 + 0.38 * k)) / (1 + 0.23 * k)
    shimmer = _noise(rng, len(t), 2900, 14300) * np.exp(-t / (0.53 if crash else 0.31))
    bow = _noise(rng, len(t), 850, 4600) * np.exp(-t / 0.32)
    attack = _noise(rng, len(t), 1800, 7100) * np.exp(-t / 0.009)
    wash = (shimmer + 0.56 * bow) * (-np.expm1(-t / 0.007))
    ping = 0.12 if crash else 0.29 - 0.09 * hit.radius_fraction
    return ping * modes + (0.88 if crash else 0.36) * wash + 0.78 * attack


def synthesize(impacts):
    """Return interleaved PCM16. No chart, MIDI or timing correction is accepted."""
    hits = tuple(impacts)
    if not hits:
        return np.empty((0, 2), dtype="<i2")
    seen = set()
    for hit in hits:
        if not isinstance(hit, DetectedStickImpact):
            raise TypeError("Expected detected PhysX stick impacts")
        values = (
            hit.normal_speed_mps,
            hit.normal_impulse_ns,
            hit.response_m,
            hit.radius_fraction,
        )
        key = hit.step, hit.stick
        if (
            key in seen
            or hit.step < 0
            or hit.piece not in PAN
            or not np.isfinite(values).all()
            or min(values[:3]) <= 0
            or not 0 <= hit.radius_fraction <= 1.001
        ):
            raise ValueError("Invalid or duplicated impact")
        seen.add(key)
    mix = np.zeros((max(h.sample for h in hits) + 2 * SAMPLE_RATE, 2))
    for hit in hits:
        seed = hit.step * 8 + list(PAN).index(hit.piece)
        rng = np.random.default_rng(seed)
        energy = float(
            np.clip(
                np.sqrt(hit.normal_impulse_ns * hit.normal_speed_mps / 0.004),
                0.10,
                1.25,
            )
        )
        voice = (_membrane if hit.piece in ("snare", "floor_tom") else _metal)(
            hit, energy, rng
        )
        pan = PAN[hit.piece]
        gain = np.sqrt(np.array([1 - pan, 1 + pan]) * 0.5)
        mix[hit.sample : hit.sample + len(voice)] += voice[:, None] * (energy * gain)
    dry = mix.copy()
    for delay, wet in ((0.013, 0.095), (0.021, 0.069), (0.038, 0.046), (0.061, 0.028)):
        n = round(delay * SAMPLE_RATE)
        mix[n:] += wet * dry[:-n, ::-1]
    mix[-2048:] *= np.linspace(1, 0, 2048)[:, None]
    limited = np.tanh(0.55 * mix)
    return np.rint(30000 * limited / max(0.8, abs(limited).max())).astype("<i2")


def write_wav(path: Path, impacts):
    pcm = synthesize(impacts)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((2, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        stream.writeframes(pcm.tobytes())
    return len(pcm)
