#!/usr/bin/env python3
"""Score Omnizart drum output against BabySlakh ground truth with drum_bench.

Omnizart's shipped inference writes only three General MIDI classes:
35 (kick), 38 (snare) and 42 (hi-hat).  The benchmark taxonomy has six coarse
instruments, so this script records the exact mapping and reports the resulting
per-instrument metrics, macro F1, onset error and false positives/misses.

Run with the benchmark package importable, for example:

    PYTHONPATH=benchmark python research/transcription-alternatives/evaluate_omnizart.py \
        --root "$BASE/data/extracted/babyslakh_16k" \
        --predictions "$BASE/out" \
        --output "$BASE/omnizart-metrics.json"

No audio, weights or dataset annotations are written by this script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from drum_bench.events import DrumEvent, INSTRUMENTS
from drum_bench.metrics import _match_events, evaluate_transcription
from drum_bench.midi import load_drum_midi

TRACKS = ("Track00001", "Track00002", "Track00003")

# Omnizart's official inference output -> benchmark taxonomy.  Keys absent
# from this map (toms, ride, crash) are never emitted by the shipped pipeline.
OMNIZART_OUTPUT_MAP = {35: "kick", 38: "snare", 42: "hihat"}


def drum_source(root: Path, track: str) -> str:
    metadata = yaml.safe_load((root / track / "metadata.yaml").read_text())
    sources = [
        str(stem_id)
        for stem_id, info in (metadata.get("stems") or {}).items()
        if isinstance(info, dict) and info.get("is_drum")
    ]
    if len(sources) != 1:
        raise SystemExit(f"{track}: expected exactly one drum source, got {sources}")
    return sources[0]


def remap_omnizart(events: list[DrumEvent]) -> list[DrumEvent]:
    """Keep only the three official classes and record the mapping explicitly."""

    mapped: list[DrumEvent] = []
    for event in events:
        # load_drum_midi has already applied the benchmark GM map, so recover
        # the class from the canonical instrument and keep only 35/38/42.
        if event.instrument in OMNIZART_OUTPUT_MAP.values():
            mapped.append(
                DrumEvent(onset=event.onset, instrument=event.instrument, velocity=None)
            )
    return mapped


def pooled(per_track: list[dict]) -> dict:
    instruments: dict[str, dict[str, float | int]] = {}
    for name in INSTRUMENTS:
        support = sum(t["per_instrument"].get(name, {}).get("support", 0) for t in per_track)
        predicted = sum(t["per_instrument"].get(name, {}).get("predicted", 0) for t in per_track)
        tp = sum(t["per_instrument"].get(name, {}).get("true_positives", 0) for t in per_track)
        fp = sum(t["per_instrument"].get(name, {}).get("false_positives", 0) for t in per_track)
        fn = sum(t["per_instrument"].get(name, {}).get("misses", 0) for t in per_track)
        if not (support or predicted):
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        instruments[name] = {
            "support": support,
            "predicted": predicted,
            "true_positives": tp,
            "false_positives": fp,
            "misses": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    macro_f1 = (
        sum(score["f1"] for score in instruments.values()) / len(instruments)
        if instruments
        else 0.0
    )
    return {
        "per_instrument": instruments,
        "macro_f1": macro_f1,
        "true_positives": sum(t["true_positives"] for t in per_track),
        "false_positives": sum(t["false_positives"] for t in per_track),
        "misses": sum(t["misses"] for t in per_track),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="extracted babyslakh_16k directory")
    parser.add_argument("--predictions", required=True, help="directory with <track>.mid")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = Path(args.root)
    predictions = Path(args.predictions)
    per_track: list[dict] = []
    for track in TRACKS:
        source = drum_source(root, track)
        reference_notes = load_drum_midi(root / track / "MIDI" / f"{source}.mid", velocity=True)
        prediction_notes = load_drum_midi(predictions / f"{track}.mid", velocity=False)
        predicted = remap_omnizart(prediction_notes.events)
        reference = reference_notes.events
        result = evaluate_transcription(
            predicted,
            reference,
            tolerance=0.05,
            velocity_truth_available=False,
        ).to_dict()
        matches, _, _ = _match_events(predicted, reference, 0.05)
        result["track"] = track
        result["drum_source"] = source
        result["predicted_gm_classes"] = sorted({35, 38, 42})
        result["mapped_instruments"] = OMNIZART_OUTPUT_MAP
        result["gt_events"] = len(reference)
        result["predicted_events"] = len(predicted)
        result["onset_errors"] = [abs(p.onset - r.onset) for p, r in matches]
        per_track.append(result)

    aggregate = pooled(per_track)
    errors = np.array(
        [error for track in per_track for error in track["onset_errors"]], dtype=float
    )
    aggregate["onset_abs_error_median"] = float(np.median(errors)) if errors.size else None
    aggregate["onset_abs_error_p95"] = (
        float(np.percentile(errors, 95)) if errors.size else None
    )
    aggregate["velocity_mae"] = None
    aggregate["velocity_unavailable_reason"] = (
        "Omnizart's drum inference emits a fixed MIDI velocity of 100; it does not predict velocity."
    )

    payload = {
        "model": "Omnizart drum_keras (omnizart 0.6.3)",
        "taxonomy_mapping": {
            "omnizart_gm": OMNIZART_OUTPUT_MAP,
            "internal_13_classes_dropped_by_official_inference": {
                "2": "side stick", "3": "clap", "5": "pedal hi-hat",
                "6": "open hi-hat", "7": "low tom", "8": "mid tom",
                "9": "high tom", "10": "crash", "11": "ride", "12": "maracas",
            },
            "hihat_merge": "Closed, pedal and open hi-hat are merged into GM 42 by get_3inst_ary.",
            "note": "Official inference emits only 35, 38 and 42; the other internal classes are not written to MIDI.",
        },
        "tracks": per_track,
        "aggregate": aggregate,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"aggregate": aggregate, "tracks": [
        {"track": t["track"], "macro_f1": t["macro_f1"], "tp": t["true_positives"],
         "fp": t["false_positives"], "misses": t["misses"]} for t in per_track
    ]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
