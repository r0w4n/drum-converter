"""Onset-aligned audio features for MIDI velocity estimation.

The module is dependency-light on purpose: NumPy for the signal processing and
soundfile only for decoding audio. Every feature is computed from a short window
around a known onset time, using the isolated drum signal (BabySlakh drum stem)
or the solo drum recording (Groove). No transcription model is involved, so the
experiment isolates the question "can audio features predict MIDI velocity?"
from onset detection.

MIDI velocity is *MIDI-derived* truth, not measured acoustic dynamics. Slakh is
synthesised from MIDI, so its velocity-to-loudness mapping is partly a
rendering artefact; Groove is a human performance recorded acoustically and
quantised into MIDI. Both facts are reported with every result.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Frequency bands in Hz, used for the spectral shape features. The top edge is
# capped to Nyquist at feature time.
BANDS: tuple[tuple[float, float], ...] = (
    (20.0, 120.0),    # sub / kick body
    (120.0, 250.0),   # low
    (250.0, 500.0),   # low-mid
    (500.0, 1000.0),  # mid
    (1000.0, 2000.0),  # high-mid (snare body)
    (2000.0, 4000.0),  # presence (snare wires, hats)
    (4000.0, 8000.0),  # brilliance (cymbals)
)

FEATURE_NAMES: tuple[str, ...] = (
    "peak_db",
    "peak_rel_db",
    "rms_attack_db",
    "rms_decay_db",
    "crest_db",
    "attack_ms",
    "decay_ms",
    "onset_strength_db",
    "spectral_centroid_khz",
    "spectral_bandwidth_khz",
    "spectral_rolloff_khz",
    "spectral_flatness",
    *tuple(f"band_{i}_db" for i in range(len(BANDS))),
    "band_hi_lo_db",  # high band minus low band: brightness contrast
)

# Amplitude floor in dBFS so silence does not become -inf.
_FLOOR = 1e-7


def load_audio(path: str, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Read a WAV file as mono float32, resampled to ``target_sr``."""

    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != target_sr:
        from scipy.signal import resample_poly

        from math import gcd

        g = gcd(int(sr), int(target_sr))
        data = resample_poly(data, target_sr // g, int(sr) // g).astype(np.float32)
        sr = target_sr
    return np.ascontiguousarray(data, dtype=np.float32), int(sr)


def _db(value: float) -> float:
    return float(20.0 * np.log10(max(abs(float(value)), _FLOOR)))


def _envelope(segment: np.ndarray, hop: int = 16) -> np.ndarray:
    frames = max(1, len(segment) // hop)
    trimmed = segment[: frames * hop].reshape(frames, hop)
    return np.sqrt(np.mean(trimmed.astype(np.float64) ** 2, axis=1))


def _band_energies(spectrum: np.ndarray, freqs: np.ndarray) -> list[float]:
    power = np.abs(spectrum).astype(np.float64) ** 2
    values: list[float] = []
    for low, high in BANDS:
        mask = (freqs >= low) & (freqs < high)
        energy = float(power[mask].sum()) if mask.any() else 0.0
        values.append(10.0 * np.log10(energy + _FLOOR))
    return values


@dataclass
class OnsetFeatures:
    values: np.ndarray
    names: tuple[str, ...] = FEATURE_NAMES


@dataclass
class RecordingContext:
    """Per-recording statistics used for relative-level features."""

    peak_db_by_instrument: dict[str, float] = field(default_factory=dict)


def extract_onset_features(
    audio: np.ndarray,
    sr: int,
    onset: float,
    instrument: str,
    context: RecordingContext | None = None,
) -> OnsetFeatures:
    """Extract a fixed-length feature vector around one onset.

    ``audio`` is mono float32 at ``sr``. The peak search is allowed to move by up
    to 30 ms because MIDI onset times and the rendered attack differ slightly.
    """

    n = len(audio)
    center = int(round(onset * sr))
    search_lo = max(0, center - int(0.03 * sr))
    search_hi = min(n, center + int(0.03 * sr) + 1)
    if search_hi <= search_lo:
        return OnsetFeatures(np.full(len(FEATURE_NAMES), np.nan))

    window = audio[search_lo:search_hi]
    peak_index = int(np.argmax(np.abs(window))) + search_lo

    pre = int(0.005 * sr)
    attack = int(0.040 * sr)
    decay = int(0.150 * sr)
    seg_lo = max(0, peak_index - pre)
    seg_hi = min(n, peak_index + attack + decay)
    segment = audio[seg_lo:seg_hi].astype(np.float64)
    if len(segment) < 8:
        return OnsetFeatures(np.full(len(FEATURE_NAMES), np.nan))

    peak = float(np.max(np.abs(segment)))
    env = _envelope(segment)
    env_db = 20.0 * np.log10(np.maximum(env, _FLOOR))
    attack_frames = max(1, attack // 16)
    rms_attack = float(np.sqrt(np.mean(segment[: min(len(segment), attack) ] ** 2)))
    decay_slice = segment[attack : attack + decay]
    rms_decay = float(np.sqrt(np.mean(decay_slice ** 2))) if len(decay_slice) else 0.0
    crest = peak / max(rms_attack, _FLOOR)

    # Attack time: 10% -> 90% of the maximum envelope in the attack region.
    attack_env = env[: min(len(env), attack_frames)]
    peak_env = float(attack_env.max()) if len(attack_env) else 0.0
    if peak_env > 0:
        above10 = np.where(attack_env >= 0.1 * peak_env)[0]
        above90 = np.where(attack_env >= 0.9 * peak_env)[0]
        attack_ms = float((above90[0] - above10[0]) * 16 / sr * 1000.0) if len(above10) and len(above90) else 0.0
    else:
        attack_ms = 0.0

    # Decay time: frames from the envelope peak until -10 dB of that peak.
    if len(env_db):
        peak_frame = int(np.argmax(env))
        target = env_db[peak_frame] - 10.0
        below = np.where(env_db[peak_frame:] <= target)[0]
        decay_ms = float(below[0] * 16 / sr * 1000.0) if len(below) else float((len(env) - peak_frame) * 16 / sr * 1000.0)
    else:
        decay_ms = 0.0

    # Spectral frame centred on the attack, 64 ms Hann window.
    frame_len = int(0.064 * sr)
    frame_lo = max(0, peak_index - frame_len // 4)
    frame_hi = min(n, frame_lo + frame_len)
    frame = audio[frame_lo:frame_hi].astype(np.float64)
    if len(frame) < 8:
        return OnsetFeatures(np.full(len(FEATURE_NAMES), np.nan))
    frame = frame * np.hanning(len(frame))
    spectrum = np.fft.rfft(frame)
    freqs = np.fft.rfftfreq(len(frame), 1.0 / sr)
    magnitude = np.abs(spectrum).astype(np.float64)
    power = magnitude ** 2
    total = float(power.sum()) + _FLOOR
    centroid = float((freqs * power).sum() / total)
    bandwidth = float(np.sqrt(((freqs - centroid) ** 2 * power).sum() / total))
    cumulative = np.cumsum(power)
    rolloff = float(freqs[int(np.searchsorted(cumulative, 0.85 * cumulative[-1]))]) if cumulative[-1] > 0 else 0.0
    flatness = float(np.exp(np.mean(np.log(magnitude + _FLOOR))) / (np.mean(magnitude) + _FLOOR))

    # Onset strength: spectral flux between the pre-onset and attack frames.
    pre_frame = audio[max(0, peak_index - frame_len // 2) : peak_index]
    if len(pre_frame) >= 8:
        pre_mag = np.abs(np.fft.rfft(pre_frame * np.hanning(len(pre_frame))))
        m = min(len(pre_mag), len(magnitude))
        flux = float(np.sqrt(np.mean((magnitude[:m] - pre_mag[:m]) ** 2)))
    else:
        flux = 0.0

    bands = _band_energies(spectrum, freqs)
    band_hi_lo = bands[-1] - bands[0]

    peak_db = _db(peak)
    relative = 0.0
    if context is not None and instrument in context.peak_db_by_instrument:
        relative = peak_db - context.peak_db_by_instrument[instrument]

    values = np.array(
        [
            peak_db,
            relative,
            _db(rms_attack),
            _db(rms_decay),
            _db(crest),
            attack_ms,
            decay_ms,
            _db(flux),
            centroid / 1000.0,
            bandwidth / 1000.0,
            rolloff / 1000.0,
            flatness,
            *bands,
            band_hi_lo,
        ],
        dtype=np.float64,
    )
    return OnsetFeatures(values)


def build_recording_context(
    audio: np.ndarray, sr: int, events: list[tuple[float, str]]
) -> RecordingContext:
    """Median peak level per instrument over a recording, for relative features."""

    levels: dict[str, list[float]] = {}
    for onset, instrument in events:
        center = int(round(onset * sr))
        lo = max(0, center - int(0.03 * sr))
        hi = min(len(audio), center + int(0.03 * sr) + 1)
        if hi <= lo:
            continue
        levels.setdefault(instrument, []).append(_db(float(np.max(np.abs(audio[lo:hi])))))
    return RecordingContext(
        peak_db_by_instrument={name: float(np.median(vals)) for name, vals in levels.items() if vals}
    )
