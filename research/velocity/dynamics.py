"""Dynamics comparison and blind-audition helpers (research only).

The module is deliberately dependency-light and free of dataset or model
weights so the whole contract can be exercised offline with deterministic
fixtures:

* support accounting (coverage, common support) so an estimator cannot look
  better merely by predicting fewer onsets;
* per-class MAE/RMSE/correlation, class agreement and accent ordering;
* robustness views for missing hits, class confusion, swapped dynamics and a
  predictor that improves MAE by dropping soft hits;
* level-matched blind audition pairs whose notes, samples and timing are
  identical and only velocity differs, with a separate blinded key and a
  timing-drift check.

MIDI velocity is *MIDI-derived* truth, never measured acoustic force, and no
function here infers acoustic velocity truth from a mastered record.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
import wave

import numpy as np

from velocity_metrics import instrument_metrics

ESTIMATORS: tuple[str, ...] = (
    "fixed_100",
    "calibrated_energy",
    "learned_per_instrument",
)


# --------------------------------------------------------------------- support


def coverage(predictions: np.ndarray) -> float:
    """Fraction of onsets with a finite prediction."""

    values = np.asarray(predictions, dtype=np.float64)
    if not len(values):
        return 0.0
    return float(np.isfinite(values).mean())


def common_support(predictions: dict[str, np.ndarray]) -> np.ndarray:
    """Boolean mask of onsets every estimator predicts."""

    arrays = [np.asarray(value, dtype=np.float64) for value in predictions.values()]
    if not arrays:
        return np.zeros(0, dtype=bool)
    mask = np.ones(len(arrays[0]), dtype=bool)
    for values in arrays:
        mask &= np.isfinite(values)
    return mask


def subset(table: dict, mask: np.ndarray) -> dict:
    """Row-subset a table of equal-length arrays, keeping scalars untouched."""

    return {
        key: (value[mask] if isinstance(value, np.ndarray) and len(value) == len(mask) else value)
        for key, value in table.items()
    }


# ---------------------------------------------------------------- label views


def class_agreement(truth: np.ndarray, predicted: np.ndarray) -> dict:
    """Agreement and a truth-by-predicted confusion matrix for instrument labels."""

    truth = [str(value) for value in truth]
    predicted = [str(value) for value in predicted]
    labels = sorted(set(truth) | set(predicted))
    confusion = {actual: {guess: 0 for guess in labels} for actual in labels}
    agreed = 0
    for actual, guess in zip(truth, predicted):
        confusion[actual][guess] += 1
        agreed += int(actual == guess)
    total = len(truth)
    return {
        "n": total,
        "agreed": agreed,
        "agreement": agreed / total if total else None,
        "confusion_truth_by_predicted": confusion,
    }


def per_class_metrics(
    truth: np.ndarray, predictions: np.ndarray, instruments: np.ndarray
) -> dict:
    """MAE/RMSE/Pearson/support per truth instrument class.

    Only finite truth/prediction pairs are scored. A missing prediction is
    reported as ``unpredicted`` instead of turning the whole class's metrics
    into NaN.
    """

    truth = np.asarray(truth, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    instruments = np.asarray(instruments)
    result = {}
    for name in sorted(set(instruments)):
        mask = instruments == name
        class_truth = truth[mask]
        class_predictions = predictions[mask]
        finite = np.isfinite(class_truth) & np.isfinite(class_predictions)
        metrics = instrument_metrics(class_truth[finite], class_predictions[finite])
        metrics["onsets"] = int(mask.sum())
        metrics["unpredicted"] = int(mask.sum() - finite.sum())
        result[name] = metrics
    return result


# ------------------------------------------------------------------ ordering


def accent_ordering(
    truth: np.ndarray,
    predictions: np.ndarray,
    min_gap: float = 10.0,
    max_pairs: int = 200_000,
    seed: int = 0,
) -> dict:
    """Pairwise ordering accuracy for clearly different truth velocities.

    Only pairs whose truth velocities differ by at least ``min_gap`` are
    counted. A predicted tie cannot order the pair and is counted as a miss.
    Large inputs are deterministically subsampled to ``max_pairs`` pairs.
    """

    truth = np.asarray(truth, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    n = len(truth)
    all_pairs = n * (n - 1) // 2
    correct = ties = pairs = 0
    if all_pairs <= max_pairs:
        iterator = ((i, j) for i in range(n) for j in range(i + 1, n))
        sampled = False
    else:
        rng = np.random.default_rng(seed)
        iterator = (
            (int(i), int(j))
            for i, j in zip(
                rng.integers(0, n, max_pairs), rng.integers(0, n, max_pairs)
            )
            if i != j
        )
        sampled = True
    for i, j in iterator:
        if abs(truth[i] - truth[j]) < min_gap:
            continue
        pairs += 1
        difference = predictions[i] - predictions[j]
        if abs(difference) < 1e-9:
            ties += 1
        elif np.sign(difference) == np.sign(truth[i] - truth[j]):
            correct += 1
    return {
        "min_gap": min_gap,
        "pairs": pairs,
        "correct": correct,
        "ties": ties,
        "accuracy": correct / pairs if pairs else None,
        "sampled": sampled,
    }


# ------------------------------------------------------------- score one view


def score_view(
    label: str,
    truth: np.ndarray,
    predictions: dict[str, np.ndarray],
    instruments: np.ndarray,
    predicted_instruments: dict[str, np.ndarray] | None = None,
    min_gap: float = 10.0,
) -> dict:
    """Score every estimator on one view with explicit coverage."""

    truth = np.asarray(truth, dtype=np.float64)
    instruments = np.asarray(instruments)
    support = common_support(predictions)
    estimators = {}
    for name, values in predictions.items():
        values = np.asarray(values, dtype=np.float64)
        finite = np.isfinite(values)
        summary = instrument_metrics(truth[finite], values[finite]) if finite.any() else instrument_metrics(
            np.array([]), np.array([])
        )
        class_view = (
            class_agreement(instruments, predicted_instruments[name])
            if predicted_instruments and name in predicted_instruments
            else None
        )
        estimators[name] = {
            "coverage": coverage(values),
            "mae_available": summary["mae"],
            "rmse_available": summary["rmse"],
            "pearson_available": summary["pearson"],
            "support_available": summary["support"],
            "common_support_mae": (
                float(np.mean(np.abs(values[support] - truth[support])))
                if support.any()
                else None
            ),
            "accent_ordering": accent_ordering(truth, values, min_gap=min_gap),
            "per_class": per_class_metrics(truth, values, instruments),
            "class_agreement": class_view,
        }
    return {
        "view": label,
        "onsets": int(len(truth)),
        "common_support": int(support.sum()),
        "common_support_fraction": float(support.mean()) if len(support) else 0.0,
        "estimators": estimators,
    }


# ------------------------------------------------------- robustness scenarios


def missing_hits(predictions: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Mark the given onsets as unpredicted (NaN)."""

    values = np.asarray(predictions, dtype=np.float64).copy()
    values[np.asarray(indices, dtype=np.int64)] = np.nan
    return values


def swap_truth(truth: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray:
    """Return truth with the velocity of each index pair exchanged."""

    values = np.asarray(truth, dtype=np.float64).copy()
    for left, right in pairs:
        values[left], values[right] = values[right], values[left]
    return values


def soft_drop(
    truth: np.ndarray, predictions: np.ndarray, threshold: float = 40.0
) -> dict:
    """Score after discarding truth below ``threshold``.

    This exposes the metric loophole: MAE can fall while coverage falls.
    """

    truth = np.asarray(truth, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    finite = np.isfinite(predictions)
    keep = finite & (truth >= threshold)
    total = len(truth)
    mae_all = (
        float(np.mean(np.abs(predictions[finite] - truth[finite]))) if finite.any() else None
    )
    mae_kept = (
        float(np.mean(np.abs(predictions[keep] - truth[keep]))) if keep.any() else None
    )
    return {
        "threshold": threshold,
        "total": int(total),
        "kept": int(keep.sum()),
        "coverage": float(keep.mean()) if total else 0.0,
        "mae_all_available": mae_all,
        "mae_kept": mae_kept,
        "mae_change": (mae_kept - mae_all) if (mae_kept is not None and mae_all is not None) else None,
    }


# --------------------------------------------------------- performance groups


def performance_groups(items: list[dict]) -> list[str]:
    """Group related performances across GMD and E-GMD.

    A shared ``performance_id`` (the MIDI performance) wins, so the same
    performance recorded in both datasets lands in one group. Without it the
    group is the session, and only then the recording.
    """

    groups = []
    for item in items:
        key = item.get("performance_id") or item.get("session") or item["recording"]
        groups.append(str(key))
    return groups


def evidence_class(split: str) -> str:
    """Separate known training overlap from independent evidence."""

    if split == "held-out":
        return "independent"
    if split in ("development", "validation"):
        return "training-overlap"
    return "unknown"


def group_summary(items: list[dict]) -> dict:
    """Group recordings and count each group's evidence class.

    ``items`` are metadata rows with ``recording``, an optional ``session`` or
    ``performance_id``, and a ``split``. The same performance recorded in GMD
    and E-GMD therefore lands in one group when a shared ``performance_id`` is
    present, and a group must never mix splits.
    """

    groups = performance_groups(items)
    collected: dict[str, dict] = {}
    for group, item in zip(groups, items):
        entry = collected.setdefault(group, {"recordings": 0, "splits": set()})
        entry["recordings"] += 1
        entry["splits"].add(str(item.get("split", "unknown")))
    detail = []
    for group in sorted(collected):
        entry = collected[group]
        splits = sorted(entry["splits"])
        detail.append(
            {
                "group": group,
                "recordings": entry["recordings"],
                "splits": splits,
                "evidence": sorted({evidence_class(split) for split in splits}),
                "mixed_split": len(splits) > 1,
            }
        )
    counts: dict[str, int] = {}
    for entry in detail:
        for name in entry["evidence"]:
            counts[name] = counts.get(name, 0) + 1
    return {
        "recordings": len(items),
        "groups": len(detail),
        "group_counts_by_evidence": counts,
        "mixed_split_groups": [entry["group"] for entry in detail if entry["mixed_split"]],
        "detail": detail,
    }


# ------------------------------------------------------------- audition audio

INSTRUMENTS: tuple[str, ...] = ("kick", "snare", "hihat", "tom", "ride", "crash")


def _stable_seed(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")


def synthetic_sample(instrument: str, sr: int = 16000) -> np.ndarray:
    """Deterministic synthetic drum sample, peak-normalised to 1."""

    rng = np.random.default_rng(_stable_seed(instrument))
    n = int(0.18 * sr)
    t = np.arange(n) / sr
    if instrument == "kick":
        frequency = np.linspace(130.0, 45.0, n)
        signal = np.sin(2 * np.pi * np.cumsum(frequency) / sr) * np.exp(-t * 16.0)
    elif instrument == "snare":
        noise = rng.standard_normal(n)
        signal = (0.65 * noise * np.exp(-t * 30.0)
                  + 0.45 * np.sin(2 * np.pi * 190.0 * t) * np.exp(-t * 22.0))
    elif instrument == "hihat":
        noise = rng.standard_normal(n)
        signal = np.diff(noise, prepend=0.0) * np.exp(-t * 70.0)
    elif instrument == "tom":
        frequency = np.linspace(170.0, 95.0, n)
        signal = np.sin(2 * np.pi * np.cumsum(frequency) / sr) * np.exp(-t * 18.0)
    elif instrument == "ride":
        signal = (
            np.sin(2 * np.pi * 520.0 * t)
            + 0.6 * np.sin(2 * np.pi * 1310.0 * t)
            + 0.3 * rng.standard_normal(n)
        ) * np.exp(-t * 12.0)
    else:  # crash
        signal = rng.standard_normal(n) * np.exp(-t * 8.0)
    peak = float(np.max(np.abs(signal))) or 1.0
    return (signal / peak).astype(np.float32)


def sample_bank(sr: int = 16000) -> dict[str, np.ndarray]:
    return {instrument: synthetic_sample(instrument, sr) for instrument in INSTRUMENTS}


def fixture_chart() -> list[dict]:
    """Deterministic chart with ghost notes, accents, hats and a fill."""

    events: list[dict] = []

    def add(instrument: str, onset: float, velocity: int) -> None:
        events.append({"instrument": instrument, "onset": round(float(onset), 6), "velocity": int(velocity)})

    # Two bars at 120 bpm: a beat is 0.5 s and a 16th is 0.125 s.
    for step in range(16):
        onset = step * 0.25
        add("hihat", onset, 82 if step % 2 == 0 else 58)
    for step in (0, 4, 8, 12):
        add("kick", step * 0.125, 112)
    for step in (2, 6, 10, 14):
        add("snare", step * 0.125, 118)
    for step in (1, 3, 5, 7, 9, 11, 13, 15):
        add("snare", step * 0.125, 22)  # ghost notes
    add("ride", 0.0, 96)
    add("ride", 2.0, 88)
    # Fill: last beat, rising 16ths across snare and toms.
    for index, instrument in enumerate(("snare", "tom", "snare", "tom", "snare", "tom", "snare", "crash")):
        add(instrument, 3.0 + index * 0.125, 60 + index * 8)
    events.sort(key=lambda event: (event["onset"], event["instrument"]))
    return events


def transform_velocity(events: list[dict], mode: str) -> list[dict]:
    """Return the same notes, samples and onsets with only velocity changed."""

    velocities = np.asarray([event["velocity"] for event in events], dtype=np.float64)
    if mode == "reference":
        changed = velocities
    elif mode == "compress":
        changed = 78.0 + 0.5 * (velocities - 78.0)
    elif mode == "expand":
        changed = 78.0 + 1.4 * (velocities - 78.0)
    elif mode == "invert":
        changed = 128.0 - velocities
    else:
        raise ValueError(mode)
    changed = np.clip(np.rint(changed), 1, 127).astype(int)
    return [
        {"instrument": event["instrument"], "onset": event["onset"], "velocity": int(velocity)}
        for event, velocity in zip(events, changed)
    ]


def render_chart(
    events: list[dict], samples: dict[str, np.ndarray], sr: int = 16000
) -> np.ndarray:
    """Mix the samples at the exact event onsets and velocity-scaled gains."""

    end = max(
        int(round(event["onset"] * sr)) + len(samples[event["instrument"]])
        for event in events
    )
    audio = np.zeros(end + sr // 10, dtype=np.float64)
    for event in events:
        start = int(round(event["onset"] * sr))
        sample = samples[event["instrument"]].astype(np.float64)
        audio[start : start + len(sample)] += sample * (event["velocity"] / 127.0)
    return audio.astype(np.float32)


def rms_dbfs(audio: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.asarray(audio, dtype=np.float64) ** 2)))
    return 20.0 * np.log10(max(rms, 1e-12))


def level_match(audio: np.ndarray, target_dbfs: float = -20.0) -> tuple[np.ndarray, float]:
    """Scale to a target RMS level and return ``(audio, applied_gain_db)``."""

    current = rms_dbfs(audio)
    gain_db = target_dbfs - current
    gain = 10.0 ** (gain_db / 20.0)
    scaled = np.asarray(audio, dtype=np.float64) * gain
    return scaled.astype(np.float32), float(gain_db)


def write_wav(path: Path, audio: np.ndarray, sr: int = 16000) -> int:
    """Write mono 16-bit PCM WAV and return the file size in bytes."""

    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(audio, dtype=np.float64), -1.0, 1.0)
    pcm = np.rint(clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(pcm.tobytes())
    return path.stat().st_size


def validate_no_timing_drift(reference: list[dict], variant: list[dict]) -> dict:
    """Prove the pair keeps notes, instruments and onsets identical."""

    reference_onsets = [event["onset"] for event in reference]
    variant_onsets = [event["onset"] for event in variant]
    reference_instruments = [event["instrument"] for event in reference]
    variant_instruments = [event["instrument"] for event in variant]
    deltas = [
        abs(left - right) for left, right in zip(reference_onsets, variant_onsets)
    ]
    return {
        "events_reference": len(reference),
        "events_variant": len(variant),
        "count_equal": len(reference) == len(variant),
        "onsets_equal": reference_onsets == variant_onsets,
        "instruments_equal": reference_instruments == variant_instruments,
        "max_onset_delta_s": float(max(deltas)) if deltas else 0.0,
        "velocities_equal": [event["velocity"] for event in reference]
        == [event["velocity"] for event in variant],
    }


@dataclass
class Audition:
    audio: dict[str, np.ndarray]
    key: dict
    manifest: dict


def make_audition(
    chart: list[dict] | None = None,
    modes: tuple[str, ...] = ("compress", "expand", "invert"),
    sr: int = 16000,
    seed: int = 0,
    target_dbfs: float = -20.0,
    output_dir: Path | None = None,
) -> Audition:
    """Build level-matched blind pairs with a separate key.

    Both sides of a pair use the same samples, note list and onsets; only the
    velocities differ.  Each side is level-matched to ``target_dbfs`` so overall
    loudness is not a cue.  When ``output_dir`` is given the WAVs are written
    there and the key stays in the returned payload, never next to the audio.
    """

    chart = chart or fixture_chart()
    samples = sample_bank(sr)
    reference_audio = render_chart(chart, samples, sr)
    rng = np.random.default_rng(seed)
    audio: dict[str, np.ndarray] = {}
    pairs = []
    started = time.perf_counter()
    for index, mode in enumerate(modes):
        variant = transform_velocity(chart, mode)
        timing = validate_no_timing_drift(chart, variant)
        if not (timing["count_equal"] and timing["onsets_equal"] and timing["instruments_equal"]):
            raise ValueError(f"timing drift for mode {mode}: {timing}")
        variant_audio = render_chart(variant, samples, sr)
        reference_matched, reference_gain = level_match(reference_audio, target_dbfs)
        variant_matched, variant_gain = level_match(variant_audio, target_dbfs)
        flip = bool(rng.integers(0, 2))
        pair_id = f"pair-{index:02d}"
        sides = {
            "A": ("variant" if flip else "reference"),
            "B": ("reference" if flip else "variant"),
        }
        for side, role in sides.items():
            name = f"{pair_id}-{side}.wav"
            audio[name] = variant_matched if role == "variant" else reference_matched
            if output_dir is not None:
                write_wav(output_dir / name, audio[name], sr)
        reference_velocities = [event["velocity"] for event in chart]
        variant_velocities = [event["velocity"] for event in variant]
        pairs.append(
            {
                "pair": pair_id,
                "source": mode,
                "a": sides["A"],
                "b": sides["B"],
                "reference_gain_db": reference_gain,
                "variant_gain_db": variant_gain,
                "reference_velocity": {
                    "min": int(min(reference_velocities)),
                    "max": int(max(reference_velocities)),
                    "mean": float(np.mean(reference_velocities)),
                },
                "variant_velocity": {
                    "min": int(min(variant_velocities)),
                    "max": int(max(variant_velocities)),
                    "mean": float(np.mean(variant_velocities)),
                },
                "timing": timing,
            }
        )
    elapsed = time.perf_counter() - started
    files = {}
    for name, samples_audio in audio.items():
        files[name] = {
            "samples": int(len(samples_audio)),
            "seconds": float(len(samples_audio) / sr),
            "bytes_estimate": int(len(samples_audio) * 2 + 44),
            "rms_dbfs": rms_dbfs(samples_audio),
        }
    key = {
        "schema_version": 1,
        "seed": seed,
        "target_dbfs": target_dbfs,
        "chart_sha256": hashlib.sha256(
            json.dumps(chart, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "pairs": pairs,
    }
    manifest = {
        "sample_rate": sr,
        "notes": len(chart),
        "instrument_counts": {
            name: sum(1 for event in chart if event["instrument"] == name)
            for name in sorted({event["instrument"] for event in chart})
        },
        "files": files,
        "total_bytes_estimate": int(sum(item["bytes_estimate"] for item in files.values())),
        "runtime_seconds": float(elapsed),
        "audio_committed": False,
        "audio_location": str(output_dir) if output_dir is not None else "in memory",
    }
    return Audition(audio=audio, key=key, manifest=manifest)


# --------------------------------------------------------------- baseline link


def snapshot_matched_baseline(path: Path) -> dict:
    """Read the committed ADTOF matched result and restate its headline MAEs."""

    payload = json.loads(Path(path).read_text())
    estimators = payload["estimators"]
    constant = estimators["constant"]["matched_detected_label"]["score"]["summary"]["mae"]
    learned = estimators["learned_per_instrument"]["matched_detected_label"]["aggregate"]["macro"]["mae"]["mean"]
    shared = estimators["learned_shared"]["matched_detected_label"]["aggregate"]["macro"]["mae"]["mean"]
    heuristic = estimators["heuristic"]["matched_detected_label"]["score"]["summary"]["mae"]
    return {
        "source": str(path),
        "matched_support": payload.get("matched_support"),
        "constant_matched_mae": constant,
        "heuristic_matched_mae": heuristic,
        "learned_shared_matched_mae": shared,
        "learned_per_instrument_matched_mae": learned,
        "learned_minus_constant": learned - constant,
        "learned_minus_heuristic": learned - heuristic,
        "split": payload.get("split"),
        "tolerance_s": payload.get("tolerance_s"),
    }
