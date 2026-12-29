"""Convert measured contact impulses and relative motion to 48 kHz stereo.

The renderer has no score or motion targets. Distances are in millimetres
except for world positions (metres), forces in N and velocities in m/s.
"""

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import median_filter
from scipy.signal import butter, fftconvolve, iirpeak, lfilter, sosfilt
from scipy.spatial.transform import Rotation

from .concert_cello_motion import OPEN, SCALE, STRINGS

RATE = 48000
HZ = 480
RATIO = RATE // HZ
FUNDAMENTALS = 440 * 2.0 ** ((OPEN - 69) / 12)


def measure(poses, contacts):
    """Project every actual hair and DIP contact into the moving cello frame."""
    count = len(poses)
    frame, bow = [Rotation.from_quat(body[:, 3:]).as_matrix() for body in poses.transpose(1, 0, 2)]
    inv = frame.transpose(0, 2, 1)
    relative = inv @ bow
    centre = (inv @ (poses[:, 1, :3] - poses[:, 0, :3])[..., None])[..., 0]
    force = np.zeros((count, 4))
    stop = np.zeros_like(force)
    fingers = np.zeros_like(force)
    point = np.zeros((count, 4, 3))
    for side, other in (("a", "b"), ("b", "a")):
        rows = contacts[(contacts[side] == "cello") & (contacts["force"] > 0)]
        for j, name in enumerate(STRINGS):
            events = rows[rows["c" + side] == "string_" + name]
            steps = events["step"]
            xyz = (inv[steps] @ (events["point"] - poses[steps, 0, :3])[..., None])[..., 0]
            hair = (events[other] == "cello_bow") & (events["c" + other] == "hair")
            weight = events["force"][hair]
            np.add.at(force[:, j], steps[hair], weight)
            np.add.at(point[:, j], steps[hair], xyz[hair] * weight[:, None])
            # In a multiple stop the finger nearest the bridge sets the length.
            tip = np.char.startswith(events[other], "left_") & np.char.endswith(
                events[other], "_DIP_Link"
            )
            tip &= events["force"] > 0.005
            np.add.at(fingers[:, j], steps[tip], events["force"][tip])
            np.maximum.at(stop[:, j], steps[tip], SCALE - 1000 * xyz[tip, 2])
    np.divide(point, force[..., None], where=force[..., None] > 0, out=point)
    if not np.all((stop >= 0) & (stop < SCALE)):
        raise ValueError("Contact outside the speaking string")
    # Velocity at the material point of the hair, relative to the instrument.
    # Differentiating the contact centroid alone would miss a sliding bow.
    linear = np.gradient(centre, 1 / HZ, axis=0)
    angular = np.gradient(relative, 1 / HZ, axis=0) @ relative.transpose(0, 2, 1)
    velocity = linear[:, None] + np.einsum("nij,nkj->nki", angular, point - centre[:, None])
    speed = -np.einsum("nki,ni->nk", velocity, relative[:, :, 1])
    speed[force == 0] = 0
    frequency = FUNDAMENTALS * SCALE / (SCALE - stop)
    return {
        "force_N": force,
        "speed_m_s": speed,
        "point_mm": point * 1000,
        "stop_mm": stop,
        "stop_N": fingers,
        "frequency_hz": frequency,
    }


def strokes(data):
    """Connected, directed intervals of sliding contact, including double stops."""
    for j in range(4):
        force = data["force_N"][:, j]
        speed = data["speed_m_s"][:, j]
        direction = np.sign(speed) * ((force > 0.01) & (abs(speed) > 0.004))
        edges = np.flatnonzero(np.diff(np.r_[0, direction, 0]))
        for start, end in itertools.pairwise(edges):
            if direction[start] and end - start >= 3:
                yield j, int(start), int(end)


def events(data):
    result = []
    for j, a, b in strokes(data):

        def mid(key, a=a, b=b, j=j):
            return float(np.median(data[key][a:b, j]))

        result.append(
            {
                "string": STRINGS[j],
                "start_step": a,
                "end_step": b,
                "start_s": a / HZ,
                "end_s": b / HZ,
                "direction": "down" if mid("speed_m_s") > 0 else "up",
                "speed_m_s": mid("speed_m_s"),
                "normal_N": mid("force_N"),
                "stop_mm": mid("stop_mm"),
                "frequency_hz": mid("frequency_hz"),
                "point_mm": np.median(data["point_mm"][a:b, j], axis=0).tolist(),
            }
        )
    return sorted(result, key=lambda e: e["start_step"])


def samples(directory):
    """Read an optional local Karoryfer x Bigcat Solo Cello arco bank."""
    if directory is None:
        return []
    index = Path(directory) / "sample_index.json"
    if not index.is_file():
        return []
    bank = []
    for entry in json.loads(index.read_text(encoding="utf8")).get("cello_arco", []):
        path = index.parent / entry["path"]
        if path.is_file() and path.suffix.lower() == ".wav":
            bank.append(dict(entry, path=path))
    return bank


def sample_voice(bank, freq, down, loud):
    key = 69 + 12 * np.log2(np.median(freq) / 440)

    def cost(item):
        return (
            abs(item["midi"] - key),
            item.get("bow", "").lower() != ("down" if down else "up"),
            item.get("dyn") != ("f" if loud else "mf"),
        )

    entry = min(bank, key=cost)
    rate, clip = wavfile.read(entry["path"])
    if clip.dtype.kind == "i":
        clip = clip.astype(float) / (2 ** (8 * clip.itemsize - 1))
    elif clip.dtype == np.uint8:
        clip = (clip.astype(float) - 128) / 128
    if clip.ndim > 1:
        clip = clip.mean(1)
    base = 440 * 2 ** ((entry["midi"] - 69) / 12)
    position = np.cumsum(freq) * (rate / (base * RATE))
    if len(clip) < 2 or position[-1] >= len(clip):
        return None
    return np.interp(position, np.arange(len(clip)), clip)


def synthesize(data, sample_dir=None):
    """Bowed string with travelling slip pulses, bridge modes and a short room tail.

    Each force/velocity sample drives 100 PCM frames. The pulse width depends
    on the measured contact point divided by the instantaneous speaking length.
    """
    bank = samples(sample_dir)
    n = len(data["force_N"]) * RATIO
    grid = np.arange(n) / RATIO
    axis = np.arange(len(data["force_N"]))
    rng = np.random.default_rng(1007)
    mix = np.zeros(n)
    for j in range(4):
        force = data["force_N"][:, j]
        speed = data["speed_m_s"][:, j]
        active = np.flatnonzero((force > 0.01) & (abs(speed) > 0.004))
        if not len(active):
            continue

        def expand(values, active=active):
            return np.interp(grid, active, values[active])

        # Suppress isolated solver chatter, preserve fractional measured pitch.
        freq = expand(median_filter(data["frequency_hz"][:, j], size=5))
        ratio = expand(data["point_mm"][:, j, 2] / (SCALE - data["stop_mm"][:, j]))
        width = np.clip(ratio, 0.025, 0.25)
        # Stick at very low velocities, then smoothly release. Reversals
        # excite the bridge with opposite polarity.
        drive = np.sqrt(np.clip(force, 0, 2)) * np.tanh(10 * np.maximum(abs(speed) - 0.01, 0))
        drive *= np.sign(speed)
        drive[(force <= 0.01) | (abs(speed) <= 0.004)] = 0
        decay = np.exp(-1 / (HZ * 0.009))
        envelope = np.interp(grid, axis, lfilter([1 - decay], [1, -decay], drive))
        phase = np.mod(np.cumsum(freq) / RATE, 1)
        # Continuous piecewise-linear Helmholtz wave. The shorter return
        # interval excites higher partials as the hair approaches the bridge.
        wave = 2 * np.minimum(phase / width, (1 - phase) / (1 - width)) - 1
        noise = sosfilt(
            butter(2, [680, 5600], btype="bandpass", fs=RATE, output="sos"), rng.standard_normal(n)
        )
        # Bow friction excites a narrow return pulse at the bridge. Model
        # its high partials with the time derivative of the string wave.
        derivative = np.diff(wave, prepend=wave[0]) * RATE / 3500
        voice = wave + 0.15 * derivative + 0.032 * noise * np.sqrt(np.maximum(expand(force), 0))
        if bank:
            for k, a, b in strokes(data):
                if k != j:
                    continue
                region = slice(a * RATIO, b * RATIO)
                clip = sample_voice(bank, freq[region], speed[a] > 0, abs(drive[a:b]).mean() > 0.55)
                if clip is not None:
                    fade = np.minimum(
                        1, np.minimum(np.arange(len(clip)), np.arange(len(clip))[::-1]) / 480.0
                    )
                    voice[region] += fade * (1.6 * clip - 0.8 * voice[region])
        mix += envelope * voice
    mix = sosfilt(butter(2, 7300, fs=RATE, output="sos"), mix)
    body = 0.34 * mix
    for mode, q, gain in [
        (98, 3, 0.42),
        (178, 3, 0.85),
        (267, 4, 0.7),
        (435, 5, 0.6),
        (780, 4, 0.47),
        (1190, 4, 0.34),
        (2180, 3, 0.45),
        (3280, 3, 0.19),
    ]:
        b, a = iirpeak(mode, q, fs=RATE)
        body += gain * lfilter(b, a, mix)
    stereo = np.stack((body, body), axis=1)
    for side, delays in enumerate(((0.011, 0.019, 0.031), (0.013, 0.023, 0.037))):
        # Decorrelated diffuse reflections with shorter high-frequency decay.
        room_time = np.arange(round(0.6 * RATE)) / RATE
        tail = rng.standard_normal(len(room_time)) * np.exp(-11 * room_time)
        tail[room_time < 0.025] = 0
        tail = sosfilt(butter(2, 3200, fs=RATE, output="sos"), tail)
        stereo[:, side] += 0.055 * fftconvolve(body, tail / np.linalg.norm(tail))[:n]
        for delay in delays:
            offset = round(delay * RATE)
            if offset < n:
                stereo[offset:, side] += 0.075 * body[:-offset]
    taper = min(n, round(0.036 * RATE))
    stereo[-taper:] *= np.linspace(1, 0, taper)[:, None]
    return np.tanh(stereo * 0.64).astype(np.float32)


def export(data, folder, sample_dir=None):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(folder / "physics.npz", **data, hz=HZ)
    (folder / "bow_events.json").write_text(json.dumps(events(data), indent=2), encoding="utf8")
    audio = synthesize(data, sample_dir)
    wavfile.write(
        folder / "concert_cello_bach_prelude.wav", RATE, np.rint(audio * 32767).astype("<i2")
    )
