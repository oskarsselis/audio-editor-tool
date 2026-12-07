"""Transition effects at a join. Each is timed to the song's beat and ends (or starts)
exactly on the downbeat of the incoming clip.

Before the cut (they change the end of the outgoing clip):
  stutter   repeats ever shorter pieces of the last bar (a "loop roll")
  tapestop  the outgoing clip slows down to a stop, like a tape machine
  filter    low-pass filter: the outgoing clip becomes muffled
  sweep     high-pass filter: the bass drains out of the outgoing clip
  gap       a short silence before the incoming downbeat
  riser     a noise sweep that rises into the cut
  swell     a reverse reverb of the incoming clip's first beat
After the cut (they ring on over the incoming clip):
  echo      tempo-synced echoes of the outgoing clip's last beat
  reverb    a reverb tail of the outgoing clip's last beat
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, sosfiltfilt

# name: {setting: (default, min, max)}. Lengths are in beats unless named otherwise.
PARAMS: dict[str, dict[str, tuple[float, float, float]]] = {
    "riser":    {"beats": (8, 1, 32), "vol": (100, 0, 200)},
    "swell":    {"beats": (8, 1, 32), "vol": (100, 0, 200)},
    "echo":     {"repeats": (6, 1, 12), "delay": (1, 0.25, 2), "decay": (55, 10, 90),
                 "vol": (100, 0, 200)},
    "sweep":    {"beats": (4, 1, 16), "freq": (1200, 200, 4000)},
    "filter":   {"beats": (4, 1, 16), "freq": (300, 80, 2000)},
    "tapestop": {"beats": (2, 0.5, 8)},
    "stutter":  {"beats": (4, 1, 8), "slice": (0.5, 0.125, 1)},
    "reverb":   {"seconds": (3, 1, 8), "vol": (100, 0, 200)},
    "gap":      {"beats": (1, 0.25, 4)},
}
FX = tuple(PARAMS)
# Effects that rewrite the end of the outgoing clip run first, added sounds after.
ORDER = ("stutter", "tapestop", "filter", "sweep", "gap", "riser", "swell", "echo", "reverb")
N_FFT = 1024


def settings(name: str, given: dict | None) -> dict[str, float]:
    """The effect's settings: given values clamped to their range, defaults for the rest."""
    out = {}
    for key, (default, lo, hi) in PARAMS[name].items():
        try:
            v = float((given or {}).get(key, default))
        except (TypeError, ValueError):
            v = default
        out[key] = float(np.clip(v if np.isfinite(v) else default, lo, hi))
    return out


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2)) + 1e-9)


def _band(x: np.ndarray, sr: int, lo: float | None, hi: float | None) -> np.ndarray:
    if lo:
        x = sosfiltfilt(butter(2, lo, "highpass", fs=sr, output="sos"), x, axis=-1)
    if hi:
        x = sosfiltfilt(butter(2, hi, "lowpass", fs=sr, output="sos"), x, axis=-1)
    return x


def _ramp(x: np.ndarray, sr: int, ms: float = 3, start: bool = True, end: bool = True) -> np.ndarray:
    f = min(int(ms / 1000 * sr), x.shape[1] // 2)
    if f > 0:
        if start:
            x[:, :f] *= np.linspace(0, 1, f, dtype=np.float32)
        if end:
            x[:, -f:] *= np.linspace(1, 0, f, dtype=np.float32)
    return x


def _stft_mask(x: np.ndarray, sr: int, mask_fn) -> np.ndarray:
    """Apply a time-varying spectral gain mask_fn(freqs, t01) -> (freqs, frames)."""
    import librosa
    hop = N_FFT // 4
    out = []
    for ch in x:
        S = librosa.stft(ch, n_fft=N_FFT, hop_length=hop)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
        t01 = np.linspace(0, 1, S.shape[1])
        out.append(librosa.istft(S * mask_fn(freqs, t01), hop_length=hop, length=len(ch)))
    return np.array(out, dtype=np.float32)


# ---------------------------------------------------------------- effects

def riser(n: int, sr: int, level: float, rng: np.random.Generator) -> np.ndarray:
    """Filtered-noise sweep rising from ~200 Hz to ~8 kHz, getting louder, stops at the end."""
    noise = rng.standard_normal((2, n)).astype(np.float32)

    def mask(freqs, t):
        fc = 200 * 40 ** t                                   # sweep centre
        lf = np.log2(np.maximum(freqs, 1))[:, None]
        return np.exp(-0.5 * ((lf - np.log2(fc)[None, :]) / 0.9) ** 2)

    x = _stft_mask(noise, sr, mask)
    x *= np.linspace(0, 1, n, dtype=np.float32) ** 2.5
    x = _ramp(x, sr, 10, start=False)
    return x * (level / _rms(x[:, -max(1, n // 8):]))


def _reverb_ir(sr: int, seconds: float, rng: np.random.Generator) -> np.ndarray:
    n = int(seconds * sr)
    t = np.arange(n) / sr
    ir = rng.standard_normal((2, n)) * np.exp(-6.9 * t / seconds)
    return _band(ir, sr, 200, 6000).astype(np.float32)


def swell(hit: np.ndarray, n: int, sr: int, level: float, rng: np.random.Generator) -> np.ndarray:
    """Reverse reverb of the incoming clip's first beat, building into its downbeat."""
    hit = _ramp(hit.copy(), sr, 5, start=False)
    ir = _reverb_ir(sr, max(2.5, n / sr), rng)
    wet = np.array([fftconvolve(hit[c], ir[c]) for c in range(2)], dtype=np.float32)
    rev = wet[:, ::-1]
    x = rev[:, -n:] if rev.shape[1] >= n else np.pad(rev, ((0, 0), (n - rev.shape[1], 0)))
    x = _band(x, sr, 150, None) * np.linspace(0, 1, x.shape[1], dtype=np.float32) ** 1.5
    return x * (level / _rms(x[:, -max(1, n // 8):]))


def echo(tail: np.ndarray, sr: int, delay_s: float, level: float, repeats: int = 6,
         decay: float = 0.55) -> np.ndarray:
    """Echoes of the outgoing clip's last beat, each `decay` times quieter, left/right."""
    src = _ramp(_band(tail, sr, 300, 4500).astype(np.float32), sr, 5)
    d = max(1, int(delay_s * sr))
    out = np.zeros((2, d * (repeats - 1) + src.shape[1]), np.float32)
    for k in range(repeats):
        rep = src if k % 2 == 0 else src[::-1]                # ping-pong left/right
        out[:, k * d:k * d + src.shape[1]] += decay ** k * rep
    return out * (level / _rms(src))


def reverb(tail: np.ndarray, sr: int, seconds: float, level: float,
           rng: np.random.Generator) -> np.ndarray:
    """Reverb of the outgoing clip's last beat. Starts with that beat, rings on after it."""
    src = _ramp(tail.astype(np.float32), sr, 5)
    ir = _reverb_ir(sr, seconds, rng)
    wet = np.array([fftconvolve(src[c], ir[c]) for c in range(2)], dtype=np.float32)
    wet[:, :src.shape[1]] *= np.linspace(0, 1, src.shape[1], dtype=np.float32)  # build in
    wet = _ramp(wet, sr, 200, start=False)
    return wet * (level / _rms(wet[:, src.shape[1]:src.shape[1] + sr // 2]))


def sweep(x: np.ndarray, sr: int, freq: float = 1200) -> np.ndarray:
    """High-pass sweep: the bass drains out, ending thin (cut-off `freq` Hz) at the cut."""
    def mask(freqs, t):
        fc = 20 * (freq / 20) ** (t ** 2)
        f = np.maximum(freqs, 1)[:, None]
        return 1 / np.sqrt(1 + (fc[None, :] / f) ** 8)
    return _stft_mask(x, sr, mask)


def lowpass(x: np.ndarray, sr: int, freq: float = 300) -> np.ndarray:
    """Low-pass sweep: the sound becomes muffled, ending at cut-off `freq` Hz at the cut."""
    top = sr / 2

    def mask(freqs, t):
        fc = top * (freq / top) ** (t ** 0.7)
        f = np.maximum(freqs, 1)[:, None]
        return 1 / np.sqrt(1 + (f / fc[None, :]) ** 8)
    return _stft_mask(x, sr, mask)


def tapestop(x: np.ndarray, sr: int) -> np.ndarray:
    """Slow the region down to a stop: speed falls from 1 to 0, so pitch falls too."""
    n = x.shape[1]
    t = np.arange(n, dtype=np.float64)
    pos = t - t * t / (2 * n)                                 # position read at falling speed
    out = np.array([np.interp(pos, t, ch) for ch in x], dtype=np.float32)
    out[:, int(0.85 * n):] *= np.linspace(1, 0, n - int(0.85 * n), dtype=np.float32)
    return out


def stutter(x: np.ndarray, sr: int, slice_n: int) -> np.ndarray:
    """Loop roll: repeat the region's first slice for the first half of the region, a slice
    half as long for the next quarter, and so on, until the slices are very short."""
    n = x.shape[1]
    out = np.zeros_like(x)
    size = int(np.clip(slice_n, 64, n))
    smallest = max(64, size // 8)
    pos, part_end = 0, n // 2
    while pos < n:
        piece = _ramp(x[:, :size].copy(), sr, 2)
        end = n if size <= smallest else min(n, max(pos + size, part_end))
        while pos < end:
            m = min(size, end - pos)
            out[:, pos:pos + m] = piece[:, :m]
            pos += m
        size = max(64, size // 2)
        part_end = pos + (n - pos) // 2
    return out


def gap(x: np.ndarray, sr: int) -> np.ndarray:
    """Silence, with a 10 ms fade into it so there is no click."""
    f = min(int(0.01 * sr), x.shape[1])
    out = np.zeros_like(x)
    out[:, :f] = x[:, :f] * np.linspace(1, 0, f, dtype=np.float32)
    return out


# ---------------------------------------------------------------- apply

def apply(out: np.ndarray, audio: np.ndarray, sr: int, joins: list[tuple], beat_s: float,
          seed: int = 1) -> np.ndarray:
    """joins: (cut sample in output, end sample of outgoing clip, start sample of incoming
    clip in the original audio, Transition with .fx, .fx_level and .params)."""
    if audio.shape[0] == 1:
        audio = np.repeat(audio, 2, axis=0)
    if out.shape[0] == 1:
        out = np.repeat(out, 2, axis=0)
    rng = np.random.default_rng(seed)
    beat = int(beat_s * sr)
    for cut, a_end, b_start, tr in joins:
        if not tr.fx:
            continue
        music = _rms(out[:, max(0, cut - 8 * beat):cut + 8 * beat])
        params = getattr(tr, "params", None) or {}
        for name in ORDER:
            if name not in tr.fx:
                continue
            p = settings(name, params.get(name))
            k = tr.fx_level * p.get("vol", 100) / 100
            n = min(int(p.get("beats", 1) * beat), cut)       # length before the cut
            region = slice(cut - n, cut)
            if n <= 0:
                continue
            if name == "stutter":
                out[:, region] = stutter(out[:, region], sr, int(p["slice"] * beat))
            elif name == "tapestop":
                out[:, region] = tapestop(out[:, region], sr)
            elif name == "filter":
                out[:, region] = lowpass(out[:, region], sr, p["freq"])
            elif name == "sweep":
                out[:, region] = sweep(out[:, region], sr, p["freq"])
            elif name == "gap":
                out[:, region] = gap(out[:, region], sr)
            elif name == "riser":
                out[:, region] += riser(n, sr, 0.5 * k * music, rng)
            elif name == "swell":
                hit = audio[:, b_start:b_start + beat]
                if hit.shape[1] > 0:
                    out[:, region] += swell(hit, n, sr, 0.6 * k * music, rng)
            elif name in ("echo", "reverb"):
                tail = audio[:, max(0, a_end - beat):a_end]
                if tail.shape[1] == 0:
                    continue
                if name == "echo":
                    e = echo(tail, sr, p["delay"] * beat_s, 0.28 * k * music,
                             int(p["repeats"]), p["decay"] / 100)
                    start = cut
                else:
                    e = reverb(tail, sr, p["seconds"], 0.35 * k * music, rng)
                    start = cut - tail.shape[1]                   # builds over the last beat
                start = max(0, start)
                m = min(e.shape[1], out.shape[1] - start)
                out[:, start:start + m] += e[:, :m]
    return out
