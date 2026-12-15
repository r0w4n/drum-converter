#!/usr/bin/env python3
"""Attribute the oracle-vs-matched velocity gap: onset timing and instrument agreement.

For the held-out split this matches production-transcriber onsets to ground-truth
Groove onsets with the same greedy one-to-one 50 ms rule as ``run_baseline.py`` and
reports:

* signed and absolute onset-timing error for matched pairs;
* whether the transcriber's instrument label agrees with the matched truth label;
* the per-truth-instrument agreement rates.

It does not train or score velocity; it only explains the matched-view gap.

Usage:
    python analyze_matched.py --groove-dir DIR --groove-midi-root MIDI \
        --transcriber-events adtof-events.json --output matched-attribution.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from run_baseline import (
    assign_groove_splits,
    load_groove,
    load_transcriber_events,
    match_onsets,
)


def _summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"support": 0, "mean": None, "median": None, "p90": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "support": int(len(array)),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p90": float(np.percentile(np.abs(array), 90)),
        "max": float(np.abs(array).max()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groove-dir", type=Path, required=True)
    parser.add_argument("--groove-midi-root", type=Path, required=True)
    parser.add_argument("--transcriber-events", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from drum_bench.midi import load_drum_midi

    recordings = load_groove(args.groove_dir, args.groove_midi_root)
    assign_groove_splits(recordings)
    events = load_transcriber_events(args.transcriber_events)["recordings"]
    held_out = [item for item in recordings if item["split"] == "held-out"]

    signed_errors: list[float] = []
    agreements = 0
    pairs_total = 0
    per_instrument: dict[str, dict[str, int]] = {}
    missing = 0
    for item in held_out:
        audio = Path(item["audio_path"])
        keys = (item["id"], item["recording"], audio.name, audio.stem)
        detected = next((events[key] for key in keys if key in events), None)
        if detected is None:
            missing += 1
            continue
        truth = [event for event in load_drum_midi(item["midi_path"], velocity=True).events if event.velocity is not None]
        pairs = match_onsets([event["onset"] for event in detected], [event.onset for event in truth])
        for detected_index, truth_index in pairs:
            error = detected[detected_index]["onset"] - truth[truth_index].onset
            signed_errors.append(error)
            detector_instrument = detected[detected_index].get("instrument")
            truth_instrument = truth[truth_index].instrument
            bucket = per_instrument.setdefault(truth_instrument, {"pairs": 0, "agree": 0})
            bucket["pairs"] += 1
            if detector_instrument == truth_instrument:
                agreements += 1
                bucket["agree"] += 1
            pairs_total += 1

    payload = {
        "split": "held-out",
        "recordings": len(held_out),
        "recordings_without_events": missing,
        "matched_pairs": pairs_total,
        "onset_timing_error_s": _summary(signed_errors),
        "absolute_timing_error_s": _summary([abs(value) for value in signed_errors]),
        "instrument_agreement": {
            "matched_pairs": pairs_total,
            "agree": agreements,
            "rate": agreements / pairs_total if pairs_total else None,
            "per_truth_instrument": {
                name: {
                    **counts,
                    "rate": counts["agree"] / counts["pairs"] if counts["pairs"] else None,
                }
                for name, counts in sorted(per_instrument.items())
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
