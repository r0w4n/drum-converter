#!/usr/bin/env python3
"""Merge chunked MDB baseline result JSONs into one full-split result.

The baseline is run in bounded chunks (``--track`` groups) because CPU Demucs
inference does not fit one command budget. This script recomputes the aggregate
means and per-instrument pooled counts from the per-track entries, so the merged
file is not a sum of chunk aggregates.

Run inside the pinned Demucs environment.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_mdb_baseline import _markdown  # noqa: E402

INSTRUMENTS = ("kick", "snare", "hihat", "tom", "ride", "crash")
MODES = {
    "mixture": "transcription_mixture",
    "drums": "transcription_drums",
    "mixture_cymbal_collapsed": "transcription_mixture_cymbal_collapsed",
    "drums_cymbal_collapsed": "transcription_drums_cymbal_collapsed",
}


def _mean(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(present)) if present else None


def _pooled(tracks: list[dict], key: str) -> dict[str, object]:
    counts = {
        instrument: {"support": 0, "predicted": 0, "tp": 0, "fp": 0, "fn": 0}
        for instrument in INSTRUMENTS
    }
    for track in tracks:
        for instrument, score in track[key]["per_instrument"].items():
            entry = counts[instrument]
            entry["support"] += score["support"]
            entry["predicted"] += score["predicted"]
            entry["tp"] += score["true_positives"]
            entry["fp"] += score["false_positives"]
            entry["fn"] += score["misses"]
    per_instrument: dict[str, object] = {}
    f1_values: list[float] = []
    for instrument, entry in counts.items():
        if not (entry["support"] or entry["predicted"]):
            continue
        precision = entry["tp"] / (entry["tp"] + entry["fp"]) if entry["tp"] + entry["fp"] else 0.0
        recall = entry["tp"] / (entry["tp"] + entry["fn"]) if entry["tp"] + entry["fn"] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
        per_instrument[instrument] = entry | {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return {
        "per_instrument": per_instrument,
        "macro_f1": float(np.mean(f1_values)) if f1_values else None,
        "onset_abs_error_median": None,
        "onset_abs_error_p95": None,
        "true_positives": sum(entry["tp"] for entry in counts.values()),
        "false_positives": sum(entry["fp"] for entry in counts.values()),
        "misses": sum(entry["fn"] for entry in counts.values()),
        "velocity_mae": None,
        "velocity_unavailable_reason": "ADTOF predicts class activations only; no velocity head",
        "note": "Merged from per-track counts; pooled onset error is not reconstructable.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--output", required=True)
    parser.add_argument("--markdown", default=None)
    args = parser.parse_args()

    payloads = [json.loads(Path(path).read_text()) for path in args.inputs]
    tracks = [track for payload in payloads for track in payload["metrics"]["tracks"]]
    tracks.sort(key=lambda track: track["track_id"])
    first = payloads[0]

    aggregate = {
        "tracks": len(tracks),
        "transcription_mixture": {
            key: (
                _mean([track["transcription_mixture"][key] for track in tracks])
                if key == "macro_f1" or key == "onset_abs_error_median"
                else sum(track["transcription_mixture"][key] for track in tracks)
            )
            for key in ("macro_f1", "onset_abs_error_median", "false_positives", "misses")
        },
        "transcription_drums": {
            key: (
                _mean([track["transcription_drums"][key] for track in tracks])
                if key == "macro_f1" or key == "onset_abs_error_median"
                else sum(track["transcription_drums"][key] for track in tracks)
            )
            for key in ("macro_f1", "onset_abs_error_median", "false_positives", "misses")
        },
        "separation": {
            key: _mean([track["separation"][key] for track in tracks])
            for key in (
                "drums_si_sdr",
                "drumless_si_sdr",
                "residual_drums_db",
                "non_drum_damage_lsd_db",
            )
        },
        "timings_seconds": {
            key: _mean([track["timings_seconds"].get(key) for track in tracks])
            for key in ("separation", "transcription_mixture", "transcription_drums")
        },
    }

    pooled = {mode: _pooled(tracks, key) for mode, key in MODES.items()}

    def cymbal_view(mode: str) -> dict[str, object]:
        entry = pooled[mode]
        return {
            "macro_f1": entry["macro_f1"],
            "crash": entry["per_instrument"].get("crash"),
            "ride": entry["per_instrument"].get("ride"),
        }

    ride_coverage = {
        "tracks_total": len(tracks),
        "tracks_with_reference_ride": sum(
            1 for track in tracks if track["reference_instrument_counts"].get("ride", 0)
        ),
        "reference_ride_events": sum(
            track["reference_instrument_counts"].get("ride", 0) for track in tracks
        ),
        "reference_crash_events": sum(
            track["reference_instrument_counts"].get("crash", 0) for track in tracks
        ),
        "native": {
            "mixture": cymbal_view("mixture"),
            "drums": cymbal_view("drums"),
        },
        "cymbal_collapsed": {
            "mixture": cymbal_view("mixture_cymbal_collapsed"),
            "drums": cymbal_view("drums_cymbal_collapsed"),
        },
        "note": (
            "ADTOF emits one merged CY+RD class. Native keeps reference ride and crash "
            "separate; cymbal_collapsed projects reference ride onto crash."
        ),
    }

    lags = [
        track["separation_alignment_aux"]["mixture_vs_reference_drums_lag_ms"]
        for track in tracks
    ]
    alignment_summary = {
        "protocol": first["alignment_protocol"]["protocol"],
        "tracks": len(tracks),
        "mean_mixture_vs_reference_drums_lag_ms": _mean(lags),
        "max_abs_mixture_vs_reference_drums_lag_ms": max((abs(value) for value in lags), default=None),
        "tracks_with_abs_lag_at_least_5ms": sum(1 for value in lags if abs(value) >= 5.0),
        "mean_raw_drums_si_sdr_db": aggregate["separation"]["drums_si_sdr"],
        "mean_aligned_drums_si_sdr_db": _mean(
            [track["separation_alignment_aux"]["aligned_drums_si_sdr"] for track in tracks]
        ),
        "mean_aligned_drumless_si_sdr_db": _mean(
            [track["separation_alignment_aux"]["aligned_drumless_si_sdr"] for track in tracks]
        ),
    }

    dataset_tracks: dict[str, dict] = {}
    for payload in payloads:
        for entry in payload["dataset"]["tracks"]:
            dataset_tracks[entry["id"]] = entry
    dataset = dict(first["dataset"])
    dataset["tracks"] = [dataset_tracks[key] for key in sorted(dataset_tracks)]
    dataset["selection"] = dict(dataset["selection"]) | {"tracks": len(dataset_tracks)}

    stage_totals: dict[str, float] = {}
    for payload in payloads:
        for key, value in payload["timings_seconds"]["summed_stages"].items():
            stage_totals[key] = stage_totals.get(key, 0.0) + float(value)
    rss_keys = {key for payload in payloads for key in payload["peak_rss_mib"]}
    peak_rss = {
        key: max(payload["peak_rss_mib"][key] for payload in payloads if key in payload["peak_rss_mib"])
        for key in rss_keys
    }

    result = {
        "schema_version": 1,
        "kind": first["kind"],
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": first["git_sha"],
        "split": first["split"],
        "tolerance_seconds": first["tolerance_seconds"],
        "dataset": dataset,
        "models": first["models"],
        "taxonomy_mapping": first["taxonomy_mapping"],
        "alignment_protocol": alignment_summary,
        "metrics": {
            "aggregate": aggregate,
            "aggregate_pooled_transcription": pooled,
            "ride_coverage": ride_coverage,
            "tracks": tracks,
        },
        "failures": [failure for payload in payloads for failure in payload.get("failures", [])],
        "timings_seconds": {
            "total_wall": round(
                sum(payload["timings_seconds"]["total_wall"] for payload in payloads), 3
            ),
            "summed_stages": {key: round(value, 3) for key, value in stage_totals.items()},
        },
        "peak_rss_mib": peak_rss,
        "environment": first["environment"],
        "limitations": [
            f"All {len(tracks)} MIREX 2017 test tracks were run; one dataset's test split is "
            "directional, not a population estimate."
        ]
        + sorted(
            {
                item
                for payload in payloads
                for item in payload["limitations"]
                if "MDB Drums tracks were run" not in item
            }
        ),
    }
    output = Path(args.output)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if args.markdown:
        Path(args.markdown).write_text(_markdown(result))
    print(f"wrote {output} from {len(payloads)} chunks and {len(tracks)} tracks", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
