"""Harp sound from measured string releases. No score or control input.

Run with a measured trace.npz and output WAV. Optional --soundbank accepts
a concert_harp/ directory of VCSL KSHarp samples and ir/musikvereinsaal.wav.
"""

import argparse
import json
import re
import warnings
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve, resample_poly

from .concert_harp_model import HZ, MIDI

RATE = 44100


@dataclass(frozen=True)
class PhysicalPluckEvent:
    step: int
    string: int
    hand: str
    finger: str
    contact_step: int
    peak_step: int
    peak_force_n: float
    deflection_mm: float
    rebound_m_s: float
    beta: float
    reverse_mm: float


@dataclass(frozen=True)
class PhysicalDampEvent:
    step: int
    string: int


@lru_cache(maxsize=16)
def _read(path):
    # VCSL files contain optional sampler metadata that SciPy skips.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", r"Chunk \(non-data\) not understood, skipping it\.", wavfile.WavFileWarning
        )
        sr, data = wavfile.read(path)
    if data.ndim == 1:
        data = np.repeat(data[:, None], 2, axis=1)
    data = data.astype(float)
    if sr != RATE:
        data = resample_poly(data, RATE, sr, axis=0)
    peak = np.max(np.abs(data))
    if data.shape[1] != 2 or not np.isfinite(peak) or not peak:
        raise ValueError("Empty or invalid stereo soundbank file")
    return data / peak


def bank_files(root):
    if root is None:
        return [], None
    root = Path(root)
    files = []
    for path in sorted((root / "concert_harp").glob("KSHarp_*.wav")):
        m = re.fullmatch(r"KSHarp_([A-G])(\d)_(mf|mp|p|f)\d+", path.stem)
        if m:
            note, octave, dynamic = m.groups()
            midi = 12 * (int(octave) + 1) + "C D EF G A B".index(note)
            files.append((midi, dynamic, path))
    ir = root / "ir" / "musikvereinsaal.wav"
    return files, ir if ir.is_file() else None


def _sample(files, midi, strength, beta):
    def distance(entry):
        pitch, dynamic, _ = entry
        return abs(midi - pitch), abs(
            strength - {"p": 0.12, "mp": 0.35, "mf": 0.57, "f": 0.93}[dynamic]
        )

    pitch, _, path = min(files, key=distance)
    source = _read(path)
    # Remove any recorder preroll before transposition. The measured
    # release sets sample zero of the voice, independent of the sample file.
    first = np.flatnonzero(np.abs(source).max(axis=1) > 0.009)[0]
    ratio = 2 ** ((midi - pitch) / 12)
    x = np.arange(0, len(source) - first - 1, ratio)
    i = x.astype(int) + first
    data = source[i] + (source[i + 1] - source[i]) * (x % 1)[:, None]
    # A strike nearer the bridge excites more upper partials.
    edge = abs(2 * beta - 1)
    data[1:] += np.diff(data, axis=0) * edge * 0.7
    # Equalise recording distance across the different velocity layers.
    # Leave the attack shape and the measured playing dynamics intact.
    rms = np.sqrt(np.mean(data[: RATE // 3] ** 2))
    return data * (0.18 / max(0.07, rms))


def _modes(midi, beta, strength):
    """Triangular string displacement expanded in damped sinusoidal modes."""
    freq = 440 * 2 ** ((midi - 69) / 12)
    t = np.arange(round(RATE * 4.5)) / RATE
    mono = np.zeros_like(t)
    for n in range(1, 25):
        partial = n * freq * np.sqrt(1 + 1.9e-5 * n * n)
        if partial >= RATE / 2:
            break
        weight = np.sin(np.pi * n * beta) / (n ** (1.8 - 0.4 * strength) * np.sin(np.pi * beta))
        decay = 0.75 + freq / 740 + 0.095 * n**1.48
        mono += weight * np.sin(2 * np.pi * partial * t) * np.exp(-decay * t)
    mono *= 1 - np.exp(-1500 * t)
    return np.column_stack([mono, mono])


def render(plucks, damps, steps, soundbank=None):
    """Mix only supplied releases at their exact physical clock positions."""
    files, ir = bank_files(soundbank)
    mix = np.zeros((round(steps * RATE / HZ), 2))
    onsets = []
    for event in plucks:
        start = round(event.step * RATE / HZ)
        midi = MIDI[event.string]
        energy = np.hypot(event.deflection_mm / 6, event.rebound_m_s / 0.65)
        strength = float(np.clip(energy * 0.66, 0.1, 1))
        voice = (
            _sample(files, midi, strength, event.beta)
            if files
            else _modes(midi, event.beta, strength)
        )
        length = min(len(voice), len(mix) - start)
        if length <= 0:
            raise ValueError("Release beyond trace")
        t = np.arange(length) / RATE
        stop = min(
            (d.step for d in damps if d.string == event.string and d.step > event.step),
            default=steps,
        )
        gain = np.exp(-np.maximum(0, t - (stop - event.step) / HZ) * 62)
        gain *= np.minimum(1, (length - 1 - np.arange(length)) / (0.035 * RATE))
        gain *= np.minimum(1, (np.arange(length) + 1) / (0.00045 * RATE))
        # Keep the bass resonance beneath the treble, even on long sustains.
        gain *= 0.86 + 0.38 * event.string / 31
        pan = (event.string / 31 - 0.5) * 0.58
        mix[start : start + length] += (
            voice[:length] * gain[:, None] * np.sqrt([1 - pan, 1 + pan]) * strength**0.62
        )
        onsets.append(start)
    if onsets and ir:
        hall = _read(ir)
        wet = fftconvolve(mix, hall, axes=0)[: len(mix)] / np.linalg.norm(hall, axis=0)
        mix += wet * 0.23
        mix[: min(onsets)] = 0
    tail = min(len(mix), int(0.19 * RATE))
    mix[-tail:] *= np.cos(np.linspace(0, np.pi / 2, tail))[:, None] ** 2
    peak = np.abs(mix).max()
    if peak:
        mix *= 0.88 / peak
    return np.rint(mix * 32767).astype("<i2"), dict(
        sample_rate=RATE,
        channels=2,
        frames=len(mix),
        onsets=onsets,
        source="VCSL" if files else "modal",
        hall_ir=bool(ir),
        samples=len(files),
    )


def export(trace, output, soundbank=None):
    from .verify_concert_harp import events, load_trace

    data = load_trace(trace)
    plucks, damps = events(data["contacts"], data["poses"], data["velocities"])
    pcm, metadata = render(plucks, damps, len(data["poses"]), soundbank)
    wavfile.write(output, RATE, pcm)
    evidence = dict(
        plucks=[asdict(p) for p in plucks], damps=[asdict(d) for d in damps], audio=metadata
    )
    Path(output).with_name("plucks.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf8"
    )
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--soundbank", type=Path)
    args = parser.parse_args()
    export(args.trace, args.output, args.soundbank)
