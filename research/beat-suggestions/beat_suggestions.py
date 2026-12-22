#!/usr/bin/env python3
"""Bounded beat/downbeat suggestion experiment against manual anchors.

This is research code, not production code. It generates deterministic
synthetic drum-onset fixtures, runs one local candidate (a comb-filter tempo
estimate plus a dynamic-programming beat tracker and a metre-phase downbeat
estimate), and compares it with the manual anchor workflow that already exists
in ``demo/drum-converter-browser/src/tempo-map.js``.

The candidate only proposes a beat grid and a downbeat phase. It never moves,
resamples or rewrites an onset sample; the fixtures' original hit samples are
asserted unchanged before and after every suggestion.

Standard library only. Run from the repository root::

    python3 research/beat-suggestions/beat_suggestions.py \
      --output research/beat-suggestions/results/beat-suggestion-evaluation.json

The committed scenario specification is the pinned input. Results include a
SHA-256 of that specification so a changed input is visible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

HERE = Path(__file__).resolve().parent
DEFAULT_SPEC = HERE / "fixtures" / "scenarios.json"
DEFAULT_OUTPUT = HERE / "results" / "beat-suggestion-evaluation.json"

SCHEMA_VERSION = 1
METER = 4
ONSET_SIGMA_S = 0.015
TRANSITION_PENALTY = 8.0
BEAT_COST = 0.35
TEMPO_PRIOR_BPM = 120.0
TEMPO_PRIOR_OCTAVES = 0.9
TEMPO_MIN_BPM = 40.0
TEMPO_MAX_BPM = 240.0
TEMPO_AMBIGUITY_RATIO = 1.12
DOWNBEAT_AMBIGUITY_RATIO = 0.15


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def load_spec(path: Path = DEFAULT_SPEC) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        spec = json.load(handle)
    if spec.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported schema_version {spec.get('schema_version')!r}")
    fixtures = spec.get("fixtures")
    if not isinstance(fixtures, list) or not fixtures:
        raise ValueError(f"{path}: fixtures must be a non-empty list")
    return spec


# ---------------------------------------------------------------------------
# Deterministic fixture generation


def _bpm_at_beat(fixture: dict[str, Any], beat: int, total_beats: int) -> float:
    start, end = fixture["bpm"]
    mode = fixture["tempo_mode"]
    if mode == "steady":
        return float(start)
    if mode == "ramp":
        if total_beats <= 1:
            return float(start)
        return float(start) + (float(end) - float(start)) * beat / (total_beats - 1)
    if mode == "step":
        change = fixture["pickup_beats"] + METER * int(fixture["tempo_change_bar"])
        return float(start) if beat < change else float(end)
    raise ValueError(f"unknown tempo_mode {mode!r}")


def _accent(accent: str, beat_in_bar: int, offset: float, downbeat: bool) -> tuple[float, str]:
    if accent == "uniform":
        return 0.6, "unaccented"
    if accent == "syncopated":
        if offset == 0.0 and downbeat:
            return 0.9, "kick"
        if offset == 0.0:
            return 0.5, "snare" if beat_in_bar == 2 else "hat"
        return 0.45, "ghost"
    if offset == 0.0:
        if downbeat:
            return 1.0, "kick"
        if beat_in_bar == 2:
            return 0.9, "snare"
        return 0.5, "hat"
    return 0.3, "hat-off"


def generate_fixture(spec: dict[str, Any], fixture: dict[str, Any]) -> dict[str, Any]:
    sample_rate = int(spec["sample_rate"])
    jitter_s = float(spec.get("onset_jitter_ms", 0)) / 1000.0
    pickup = int(fixture["pickup_beats"])
    bars = int(fixture["bars"])
    total_beats = bars * METER + pickup

    bpms = [_bpm_at_beat(fixture, beat, total_beats) for beat in range(total_beats)]
    durations = [60.0 / bpm for bpm in bpms]
    times: list[float] = []
    elapsed = 0.0
    for duration in durations:
        times.append(elapsed)
        elapsed += duration
    end_time = elapsed

    beats: list[dict[str, Any]] = []
    for beat, start in enumerate(times):
        downbeat = beat >= pickup and (beat - pickup) % METER == 0
        beats.append(
            {
                "beat": float(beat),
                "sample": int(round(start * sample_rate)),
                "time_s": start,
                "downbeat": downbeat,
            }
        )
    downbeats = [beat["sample"] for beat in beats if beat["downbeat"]]

    drop_bars = {int(bar) for bar in fixture.get("drop_bars", [])}
    intro_bars = int(fixture.get("intro_bars", 0))
    pattern = fixture["pattern"]
    accent = fixture["accent"]
    onsets: list[dict[str, Any]] = []

    def add_onset(time_s: float, salience: float, instrument: str) -> None:
        onsets.append(
            {
                "time_s": max(0.0, time_s),
                "sample": int(round(max(0.0, time_s) * sample_rate)),
                "salience": salience,
                "instrument": instrument,
            }
        )

    for beat, start in enumerate(times):
        bar = (beat - pickup) // METER if beat >= pickup else -1
        if bar in drop_bars:
            continue
        duration = durations[beat]
        downbeat = beat >= pickup and (beat - pickup) % METER == 0
        beat_in_bar = (beat - pickup) % METER if beat >= pickup else 0
        if bar < intro_bars and bar >= 0:
            if downbeat:
                add_onset(start, 0.5, "intro-click")
            continue

        if pattern == "clave":
            if downbeat:
                positions = [0.0, 0.75, 1.5, 2.0, 2.5, 3.0, 3.5]
                for position in positions:
                    offset = position
                    salience, instrument = _accent(
                        accent, int(position) % METER, offset % 1.0, position == 0.0
                    )
                    add_onset(start + position * duration, salience, instrument)
            continue

        if pattern == "eighths":
            offsets = [0.0, 0.5]
        elif pattern == "swing":
            offsets = [0.0, 2.0 / 3.0]
        elif pattern == "half":
            offsets = [0.0] if beat % 2 == 0 else []
        elif pattern == "uniform":
            offsets = [0.0]
        else:
            raise ValueError(f"unknown pattern {pattern!r}")

        for offset in offsets:
            salience, instrument = _accent(accent, beat_in_bar, offset, downbeat)
            add_onset(start + offset * duration, salience, instrument)

    rng = random.Random(int(fixture["seed"]))
    for onset in onsets:
        onset["time_s"] = max(0.0, onset["time_s"] + rng.uniform(-jitter_s, jitter_s))
        onset["sample"] = int(round(onset["time_s"] * sample_rate))
    onsets.sort(key=lambda onset: (onset["sample"], onset["instrument"]))

    boundaries = [
        {
            "bar": int(bar),
            "beat": pickup + METER * int(bar),
            "sample": beats[min(len(beats) - 1, pickup + METER * int(bar))]["sample"],
        }
        for bar in fixture.get("section_bars", [])
    ]

    return {
        "id": fixture["id"],
        "scenario": fixture["scenario"],
        "split": fixture["split"],
        "seed": int(fixture["seed"]),
        "sample_rate": sample_rate,
        "duration_s": end_time,
        "pickup_beats": pickup,
        "bars": bars,
        "bpm": list(fixture["bpm"]),
        "tempo_mode": fixture["tempo_mode"],
        "pattern": pattern,
        "accent": accent,
        "expected": dict(fixture["expected"]),
        "onsets": onsets,
        "beats": beats,
        "downbeats": downbeats,
        "boundaries": boundaries,
    }


# ---------------------------------------------------------------------------
# Local candidate: comb tempo, DP beat tracking, metre-phase downbeat


def onset_envelope(onsets: Sequence[dict[str, Any]], duration_s: float, hop_s: float) -> list[float]:
    frames = int(math.ceil(duration_s / hop_s)) + 2
    envelope = [0.0] * frames
    radius = int(math.ceil(3 * ONSET_SIGMA_S / hop_s))
    sigma_frames = ONSET_SIGMA_S / hop_s
    for onset in onsets:
        index = int(round(onset["time_s"] / hop_s))
        for frame in range(max(0, index - radius), min(frames, index + radius + 1)):
            envelope[frame] += onset["salience"] * math.exp(
                -0.5 * ((frame - index) / sigma_frames) ** 2
            )
    peak = max(envelope, default=0.0)
    if peak > 0:
        envelope = [value / peak for value in envelope]
    return envelope


def _comb_score(envelope: Sequence[float], period_frames: int) -> float:
    if period_frames < 2:
        return 0.0
    best = 0.0
    for phase in range(period_frames):
        teeth = 0
        total = 0.0
        index = phase
        while index < len(envelope):
            total += envelope[index]
            teeth += 1
            index += period_frames
        if teeth:
            best = max(best, total / teeth)
    return best


def estimate_tempo(envelope: Sequence[float], hop_s: float) -> dict[str, Any]:
    min_period = int(round((60.0 / TEMPO_MAX_BPM) / hop_s))
    max_period = int(round((60.0 / TEMPO_MIN_BPM) / hop_s))
    scores: list[tuple[int, float]] = []
    for period in range(max(2, min_period), max_period + 1):
        bpm = 60.0 / (period * hop_s)
        prior = math.exp(
            -0.5 * (math.log2(bpm / TEMPO_PRIOR_BPM) / TEMPO_PRIOR_OCTAVES) ** 2
        )
        score = _comb_score(envelope, period) * prior
        scores.append((period, score))

    if not scores:
        return {"bpm": None, "period_s": None, "confidence": 0.0, "abstain": True}

    def local_maxima() -> list[tuple[int, float]]:
        peaks = []
        for index, (period, score) in enumerate(scores):
            left = scores[index - 1][1] if index else -1.0
            right = scores[index + 1][1] if index + 1 < len(scores) else -1.0
            if score >= left and score >= right:
                peaks.append((period, score))
        return sorted(peaks, key=lambda item: item[1], reverse=True)

    peaks = local_maxima()
    best_period, best_score = peaks[0]
    second_score = 0.0
    for period, score in peaks[1:]:
        if abs(period - best_period) > 0.1 * best_period:
            second_score = score
            break
    confidence = best_score / second_score if second_score > 0 else float("inf")
    bpm = 60.0 / (best_period * hop_s)
    abstain = best_score <= 0.05 or confidence < TEMPO_AMBIGUITY_RATIO
    return {
        "bpm": round(bpm, 3),
        "period_frames": best_period,
        "period_s": best_period * hop_s,
        "confidence": None if math.isinf(confidence) else round(confidence, 4),
        "abstain": bool(abstain),
        "comb_score": round(best_score, 4),
        "second_comb_score": round(second_score, 4),
    }


def track_beats(envelope: Sequence[float], period_frames: int) -> list[int]:
    frames = len(envelope)
    min_lag = max(2, int(round(period_frames * 0.65)))
    max_lag = max(min_lag + 1, int(round(period_frames * 1.5)))
    scores = [0.0] * frames
    back = [-1] * frames
    for frame in range(frames):
        best = 0.0
        best_lag = -1
        for lag in range(min_lag, max_lag + 1):
            previous = frame - lag
            if previous < 0:
                continue
            if scores[previous] <= 0:
                continue
            value = scores[previous] - TRANSITION_PENALTY * math.log(lag / period_frames) ** 2
            if value > best:
                best = value
                best_lag = lag
        if best_lag > 0:
            scores[frame] = envelope[frame] + best - BEAT_COST
            back[frame] = frame - best_lag
        else:
            scores[frame] = envelope[frame]

    end = max(range(frames), key=lambda frame: scores[frame])
    path = []
    frame = end
    while frame >= 0:
        path.append(frame)
        frame = back[frame]
    path.reverse()
    return path


def estimate_downbeats(
    beat_frames: Sequence[int],
    envelope: Sequence[float],
    hop_s: float,
) -> dict[str, Any]:
    if not beat_frames:
        return {"phase": None, "confidence": 0.0, "abstain": True, "downbeat_frames": []}
    radius = max(1, int(round(0.03 / hop_s)))
    accents = []
    for frame in beat_frames:
        accents.append(sum(envelope[max(0, frame - radius) : frame + radius + 1]))
    phase_scores = []
    for phase in range(METER):
        phase_scores.append(sum(accents[phase::METER]))
    order = sorted(range(METER), key=lambda phase: phase_scores[phase], reverse=True)
    best_phase = order[0]
    best = phase_scores[best_phase]
    second = phase_scores[order[1]]
    confidence = (best - second) / best if best > 0 else 0.0
    abstain = confidence < DOWNBEAT_AMBIGUITY_RATIO
    downbeats = [] if abstain else list(beat_frames[best_phase::METER])
    return {
        "phase": best_phase,
        "confidence": round(confidence, 4),
        "abstain": bool(abstain),
        "downbeat_frames": downbeats,
    }


def suggest(
    onsets: Sequence[dict[str, Any]],
    duration_s: float,
    sample_rate: int,
    hop_s: float = 0.01,
) -> dict[str, Any]:
    """Return a beat/downbeat suggestion; never mutates ``onsets``."""
    original = [(onset["sample"], onset["salience"]) for onset in onsets]
    envelope = onset_envelope(onsets, duration_s, hop_s)
    tempo = estimate_tempo(envelope, hop_s)
    if tempo["abstain"]:
        result = {
            "tempo": tempo,
            "beats": [],
            "downbeats": [],
            "downbeat": {"phase": None, "confidence": 0.0, "abstain": True},
            "abstain": {"tempo": True, "downbeat": True},
        }
    else:
        beat_frames = track_beats(envelope, tempo["period_frames"])
        downbeat = estimate_downbeats(beat_frames, envelope, hop_s)
        beats = [int(round(frame * hop_s * sample_rate)) for frame in beat_frames]
        downbeats = [int(round(frame * hop_s * sample_rate)) for frame in downbeat["downbeat_frames"]]
        result = {
            "tempo": tempo,
            "beats": beats,
            "downbeats": downbeats,
            "downbeat": downbeat,
            "abstain": {"tempo": False, "downbeat": downbeat["abstain"]},
        }
    after = [(onset["sample"], onset["salience"]) for onset in onsets]
    if after != original:
        raise AssertionError("suggestion mutated the original onset samples")
    result["onsets_unchanged"] = True
    return result


def map_hits_to_beats(
    onsets: Sequence[dict[str, Any]], beats: Sequence[int]
) -> list[dict[str, int | None]]:
    """Map each hit to its nearest suggested beat without moving the hit.

    The returned records copy the original sample; callers can render the hit on
    the grid but the onset itself is never rewritten.
    """
    sorted_beats = sorted(beats)
    mapping: list[dict[str, int | None]] = []
    for onset in onsets:
        sample = onset["sample"]
        nearest = None
        best_distance = None
        for beat in sorted_beats:
            distance = abs(beat - sample)
            if best_distance is None or distance < best_distance:
                best_distance = distance
                nearest = beat
        mapping.append(
            {
                "hit_sample": sample,
                "beat_sample": nearest,
                "offset_samples": None if nearest is None else sample - nearest,
            }
        )
    return mapping


# ---------------------------------------------------------------------------
# Metrics


def match_events(
    truth: Sequence[int], estimate: Sequence[int], tolerance: int
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    truth = sorted(truth)
    estimate = sorted(estimate)
    used = [False] * len(estimate)
    matches: list[tuple[int, int]] = []
    misses: list[int] = []
    for item in truth:
        best_index = -1
        best_distance = tolerance + 1
        for index, candidate in enumerate(estimate):
            if used[index]:
                continue
            distance = abs(candidate - item)
            if distance <= tolerance and distance < best_distance:
                best_distance = distance
                best_index = index
        if best_index >= 0:
            used[best_index] = True
            matches.append((item, estimate[best_index]))
        else:
            misses.append(item)
    false_positives = [candidate for index, candidate in enumerate(estimate) if not used[index]]
    return matches, false_positives, misses


def event_metrics(
    truth: Sequence[int],
    estimate: Sequence[int],
    tolerance: int,
    sample_rate: int | None = None,
) -> dict[str, Any]:
    matches, false_positives, misses = match_events(truth, estimate, tolerance)
    precision = len(matches) / (len(matches) + len(false_positives)) if matches or false_positives else None
    recall = len(matches) / (len(matches) + len(misses)) if matches or misses else None
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    errors = [abs(item - candidate) for item, candidate in matches]
    mean_error = statistics.fmean(errors) if errors else None
    return {
        "truth": len(truth),
        "estimated": len(estimate),
        "matched": len(matches),
        "false_positives": len(false_positives),
        "misses": len(misses),
        "precision": None if precision is None else round(precision, 4),
        "recall": None if recall is None else round(recall, 4),
        "f1": None if f1 is None else round(f1, 4),
        "mean_abs_error_samples": None if mean_error is None else round(mean_error, 2),
        "mean_abs_error_ms": (
            None
            if mean_error is None or sample_rate is None
            else round(1000 * mean_error / sample_rate, 3)
        ),
    }


def _region_ranges(fixture: dict[str, Any]) -> list[tuple[str, int, int]]:
    beats = fixture["beats"]
    count = len(beats)
    if count == 0:
        return []
    beat_duration = fixture["duration_s"] / max(1, count)
    ranges = [
        ("start", 0, beats[min(count - 1, 4)]["sample"]),
        (
            "middle",
            beats[min(count - 1, int(count * 0.4))]["sample"],
            beats[min(count - 1, int(math.ceil(count * 0.6)))]["sample"],
        ),
        ("end", beats[max(0, count - 4)]["sample"], int(fixture["duration_s"] * fixture["sample_rate"])),
    ]
    for boundary in fixture["boundaries"]:
        start = max(0, int(boundary["sample"] - beat_duration * fixture["sample_rate"]))
        end = int(boundary["sample"] + beat_duration * fixture["sample_rate"])
        ranges.append((f"loop-boundary-bar{boundary['bar']}", start, end))
    return ranges


def _within(values: Iterable[int], start: int, end: int) -> list[int]:
    return [value for value in values if start <= value <= end]


def evaluate_fixture(
    spec: dict[str, Any], fixture: dict[str, Any], runtime_s: float | None = None
) -> dict[str, Any]:
    sample_rate = fixture["sample_rate"]
    tolerance = int(round(spec["tolerance_ms"] * sample_rate / 1000))
    onsets_before = list(fixture["onsets"])
    if runtime_s is None:
        started = time.perf_counter()
        suggestion = suggest(fixture["onsets"], fixture["duration_s"], sample_rate, spec["hop_ms"] / 1000)
        runtime_s = time.perf_counter() - started
    else:
        suggestion = suggest(fixture["onsets"], fixture["duration_s"], sample_rate, spec["hop_ms"] / 1000)
    if fixture["onsets"] != onsets_before:
        raise AssertionError(f"{fixture['id']}: onset samples moved")

    truth_beats = [beat["sample"] for beat in fixture["beats"]]
    truth_downbeats = fixture["downbeats"]
    estimate_beats = suggestion["beats"]
    estimate_downbeats = suggestion["downbeats"]

    overall = {
        "beat": event_metrics(truth_beats, estimate_beats, tolerance, sample_rate),
        "downbeat": event_metrics(truth_downbeats, estimate_downbeats, tolerance, sample_rate),
    }
    regions = []
    for name, start, end in _region_ranges(fixture):
        regions.append(
            {
                "name": name,
                "start_sample": start,
                "end_sample": end,
                "beat": event_metrics(
                    _within(truth_beats, start, end),
                    _within(estimate_beats, start, end),
                    tolerance,
                    sample_rate,
                ),
                "downbeat": event_metrics(
                    _within(truth_downbeats, start, end),
                    _within(estimate_downbeats, start, end),
                    tolerance,
                    sample_rate,
                ),
            }
        )

    corrections = correction_burden(
        truth_downbeats, estimate_beats, estimate_downbeats, tolerance, suggestion["abstain"]
    )
    editing = editing_time(spec, fixture, corrections, runtime_s, suggestion["abstain"])

    beat_f1 = overall["beat"]["f1"]
    downbeat_f1 = overall["downbeat"]["f1"]
    manual_wins = (
        suggestion["abstain"]["tempo"]
        or (beat_f1 is not None and beat_f1 < 0.8)
        or (not suggestion["abstain"]["downbeat"] and downbeat_f1 is not None and downbeat_f1 < 0.6)
        or editing["saved_s"] <= 0
    )

    return {
        "id": fixture["id"],
        "scenario": fixture["scenario"],
        "split": fixture["split"],
        "expected": fixture["expected"],
        "duration_s": round(fixture["duration_s"], 3),
        "onset_count": len(fixture["onsets"]),
        "truth": {
            "beats": len(truth_beats),
            "downbeats": len(truth_downbeats),
        },
        "candidate": {
            "tempo_bpm": suggestion["tempo"]["bpm"],
            "tempo_confidence": suggestion["tempo"]["confidence"],
            "comb_score": suggestion["tempo"]["comb_score"],
            "second_comb_score": suggestion["tempo"]["second_comb_score"],
            "downbeat_phase": suggestion["downbeat"]["phase"],
            "downbeat_confidence": suggestion["downbeat"]["confidence"],
            "abstain": suggestion["abstain"],
            "beats": len(estimate_beats),
            "downbeats": len(estimate_downbeats),
            "runtime_ms": round(runtime_s * 1000, 3),
            "onsets_unchanged": suggestion["onsets_unchanged"],
        },
        "overall": overall,
        "regions": regions,
        "corrections": corrections,
        "editing_time": editing,
        "manual_wins": bool(manual_wins),
    }


def correction_burden(
    truth_downbeats: Sequence[int],
    estimate_beats: Sequence[int],
    estimate_downbeats: Sequence[int],
    tolerance: int,
    abstain: dict[str, bool],
) -> dict[str, Any]:
    truth = sorted(truth_downbeats)
    if abstain["tempo"]:
        return {
            "transform": "manual-fallback",
            "transform_cost": 0,
            "phase_steps": 0,
            "phase_cost": 0,
            "add": len(truth),
            "delete": 0,
            "total": len(truth),
        }

    beats = list(estimate_beats)
    transforms: list[tuple[str, list[int], int]] = [("identity", beats, 0)]
    if len(beats) >= 2:
        transforms.append(("half", beats[::2], 1))
    if len(beats) >= 1:
        doubled = []
        for index, beat in enumerate(beats):
            doubled.append(beat)
            if index + 1 < len(beats):
                doubled.append((beat + beats[index + 1]) // 2)
        transforms.append(("double", doubled, 1))

    phase_reference = 0
    if estimate_downbeats:
        try:
            phase_reference = beats.index(estimate_downbeats[0]) % METER
        except ValueError:
            phase_reference = 0

    best: dict[str, Any] | None = None
    for name, transformed, transform_cost in transforms:
        for phase in range(METER):
            downbeats = transformed[phase::METER]
            matches, false_positives, misses = match_events(truth, downbeats, tolerance)
            # A rotation is one operation per quarter-turn in the cheaper direction.
            steps = min((phase - phase_reference) % METER, (phase_reference - phase) % METER)
            phase_cost = 1 if steps else 0
            total = transform_cost + phase_cost + len(false_positives) + len(misses)
            candidate = {
                "transform": name,
                "transform_cost": transform_cost,
                "phase": phase,
                "phase_steps": steps,
                "phase_cost": phase_cost,
                "add": len(misses),
                "delete": len(false_positives),
                "matched": len(matches),
                "total": total,
            }
            if best is None or candidate["total"] < best["total"]:
                best = candidate
    assert best is not None
    return best


def editing_time(
    spec: dict[str, Any],
    fixture: dict[str, Any],
    corrections: dict[str, Any],
    runtime_s: float,
    abstain: dict[str, bool],
) -> dict[str, Any]:
    costs = spec["cost_model"]
    durations = [
        fixture["beats"][index + 1]["time_s"] - fixture["beats"][index]["time_s"]
        for index in range(len(fixture["beats"]) - 1)
    ]
    tempo_change = 1 if durations and max(durations) / min(durations) > 1.02 else 0
    manual_anchors = len(fixture["downbeats"]) + tempo_change
    manual_s = manual_anchors * costs["manual_anchor_s"]

    if abstain["tempo"]:
        candidate_s = runtime_s + manual_s
    else:
        sections = max(1, len(fixture["boundaries"]) + 1)
        correction_s = (
            corrections["total"] * costs["correction_s"]
            + corrections["transform_cost"] * costs["transform_s"]
            + corrections["phase_cost"] * costs["transform_s"]
        )
        candidate_s = runtime_s + sections * costs["section_review_s"] + correction_s

    saved_s = manual_s - candidate_s
    return {
        "manual_anchors": manual_anchors,
        "manual_s": round(manual_s, 3),
        "candidate_s": round(candidate_s, 3),
        "saved_s": round(saved_s, 3),
        "saved_fraction": round(saved_s / manual_s, 4) if manual_s > 0 else None,
        "cost_model_assumed": True,
    }


# ---------------------------------------------------------------------------
# Decision


def _median(values: Sequence[float | None]) -> float | None:
    usable = [value for value in values if value is not None]
    return round(statistics.median(usable), 4) if usable else None


def decide(spec: dict[str, Any], fixtures: Sequence[dict[str, Any]]) -> dict[str, Any]:
    gate = spec["decision_gate"]
    held_out = [fixture for fixture in fixtures if fixture["split"] == "held-out"]
    reasons = []

    beat_f1s = [fixture["overall"]["beat"]["f1"] for fixture in held_out]
    downbeat_f1s = []
    for fixture in held_out:
        if fixture["expected"]["downbeat_abstain"] and fixture["candidate"]["abstain"]["downbeat"]:
            continue
        downbeat_f1s.append(fixture["overall"]["downbeat"]["f1"])
    median_beat = _median(beat_f1s)
    median_downbeat = _median(downbeat_f1s)

    if median_beat is None or median_beat < gate["min_held_out_median_beat_f1"]:
        reasons.append(
            f"held-out median beat F1 {median_beat} < {gate['min_held_out_median_beat_f1']}"
        )
    if median_downbeat is None or median_downbeat < gate["min_held_out_median_downbeat_f1"]:
        reasons.append(
            f"held-out median downbeat F1 {median_downbeat} < "
            f"{gate['min_held_out_median_downbeat_f1']}"
        )

    total_manual = sum(fixture["editing_time"]["manual_s"] for fixture in held_out)
    total_saved = sum(fixture["editing_time"]["saved_s"] for fixture in held_out)
    saved_fraction = total_saved / total_manual if total_manual > 0 else None
    if saved_fraction is None or saved_fraction < gate["min_time_saved_fraction"]:
        reasons.append(
            f"modelled time saved fraction {saved_fraction} < {gate['min_time_saved_fraction']}"
        )

    positive = sum(1 for fixture in held_out if fixture["editing_time"]["saved_s"] > 0)
    positive_fraction = positive / len(held_out) if held_out else 0.0
    if positive_fraction < gate["min_fixtures_with_time_saved"]:
        reasons.append(
            f"fixtures with positive time saved {positive_fraction} < "
            f"{gate['min_fixtures_with_time_saved']}"
        )

    worst_saved = min((fixture["editing_time"]["saved_s"] for fixture in held_out), default=None)
    if worst_saved is None or worst_saved < gate["max_negative_saved_s"]:
        reasons.append(
            f"worst held-out time saved {worst_saved} s < {gate['max_negative_saved_s']} s"
        )

    catastrophic = [
        fixture["id"]
        for fixture in held_out
        if not fixture["candidate"]["abstain"]["tempo"]
        and fixture["overall"]["beat"]["f1"] is not None
        and fixture["overall"]["beat"]["f1"] < gate["catastrophic_beat_f1"]
    ]
    if catastrophic:
        reasons.append(f"catastrophic beat F1 on {catastrophic}")

    for fixture in held_out:
        expected = fixture["expected"]
        actual = fixture["candidate"]["abstain"]
        if expected["tempo_abstain"] and not actual["tempo"]:
            reasons.append(f"{fixture['id']}: expected tempo abstention but produced an estimate")
        if expected["downbeat_abstain"] and not actual["downbeat"]:
            reasons.append(f"{fixture['id']}: expected downbeat abstention but produced an estimate")

    return {
        "outcome": "go" if not reasons else "no-go",
        "reasons": reasons,
        "held_out_median_beat_f1": median_beat,
        "held_out_median_downbeat_f1": median_downbeat,
        "held_out_time_saved_fraction": None if saved_fraction is None else round(saved_fraction, 4),
        "held_out_fixtures_with_positive_saved": positive,
        "held_out_fixtures": len(held_out),
        "held_out_worst_saved_s": worst_saved,
    }


def evaluate_spec(spec: dict[str, Any], spec_path: Path = DEFAULT_SPEC) -> dict[str, Any]:
    fixtures = []
    for fixture_spec in spec["fixtures"]:
        fixture = generate_fixture(spec, fixture_spec)
        fixtures.append(evaluate_fixture(spec, fixture))

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_by": "research/beat-suggestions/beat_suggestions.py",
        "spec_path": str(spec_path.relative_to(HERE.parent.parent)),
        "spec_sha256": sha256_file(spec_path),
        "sample_rate": spec["sample_rate"],
        "hop_ms": spec["hop_ms"],
        "tolerance_ms": spec["tolerance_ms"],
        "cost_model": spec["cost_model"],
        "decision_gate": spec["decision_gate"],
        "fixtures": fixtures,
        "decision": decide(spec, fixtures),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    spec = load_spec(args.spec)
    results = evaluate_spec(spec, args.spec)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    print(f"decision: {results['decision']['outcome']}")
    for reason in results["decision"]["reasons"]:
        print(f"  - {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
