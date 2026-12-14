#!/usr/bin/env python3
"""Measure MDB Drums stem alignment and drum-stem production differences.

This is the model-free half of the MDB baseline diagnostics: for every manifest
track it estimates the cross-correlation lag between the drum-only stem and the
full mix, and compares the drum-only stem with the sum of the metadata-labelled
drum STEMS. Raw values stay primary; aligned values are auxiliary and use the
same fixed rule for every track.

Run inside the pinned Demucs environment (see ``research/mdb-drums/README.md``).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

from drum_bench.datasets import Manifest
from drum_bench.results import get_git_sha

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baseline"))
import run_mdb_baseline as helpers  # noqa: E402
from mdb_adapter import MDBDrumsAdapter  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--multitrack-root", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--markdown", default=None)
    parser.add_argument("--track", action="append", default=None)
    args = parser.parse_args()

    manifest = Manifest.load(args.manifest, root=args.root)
    adapter = MDBDrumsAdapter(manifest)
    wanted = set(args.track or [])
    tracks = [
        track for track in manifest.tracks_for_split("validation")
        if not wanted or track.track_id in wanted
    ]
    multitrack_root = Path(args.multitrack_root) if args.multitrack_root else None

    results: list[dict] = []
    for track in tracks:
        loaded = adapter.load_track(track)
        mixture = loaded.mixture.as_mono_array()
        drums = loaded.stems["drums"].as_mono_array()
        lag = helpers._best_lag(mixture, drums)
        drum_slice, mix_slice = helpers._alignment_slices(drums.size, mixture.size, lag)
        multitrack_sum, selected, available = helpers._load_multitrack_drum_sum(
            multitrack_root, track.track_id
        )
        aligned_multitrack = (
            multitrack_sum[mix_slice] if multitrack_sum is not None else None
        )
        production = helpers._production_diagnostics(mixture, drums, multitrack_sum)
        production_aligned = helpers._production_diagnostics(
            mixture[mix_slice], drums[drum_slice], aligned_multitrack
        )
        counts: dict[str, int] = {}
        for event in loaded.events:
            counts[event.instrument] = counts.get(event.instrument, 0) + 1
        results.append(
            {
                "track_id": track.track_id,
                "duration_seconds": round(loaded.mixture.duration, 3),
                "sample_rate": loaded.mixture.sample_rate,
                "reference_events": len(loaded.events),
                "reference_instrument_counts": dict(sorted(counts.items())),
                "alignment": {
                    "mixture_vs_reference_drums_lag_samples": lag,
                    "mixture_vs_reference_drums_lag_ms": round(
                        lag / loaded.mixture.sample_rate * 1000.0, 3
                    ),
                    "aligned_samples": int(mix_slice.stop - mix_slice.start),
                },
                "production_raw": production,
                "production_aligned_aux": production_aligned,
                "multitrack_drum_stems_selected": selected,
                "multitrack_stems_in_metadata": available,
            }
        )
        print(f"{track.track_id}: lag {lag} samples", file=sys.stderr)

    lags = [item["alignment"]["mixture_vs_reference_drums_lag_ms"] for item in results]
    summary = {
        "tracks": len(results),
        "mean_abs_lag_ms": float(np.mean(np.abs(lags))) if lags else None,
        "max_abs_lag_ms": max((abs(value) for value in lags), default=None),
        "tracks_with_abs_lag_at_least_5ms": sum(1 for value in lags if abs(value) >= 5.0),
        "tracks_with_ride": sum(
            1 for item in results if item["reference_instrument_counts"].get("ride", 0)
        ),
        "reference_ride_events": sum(
            item["reference_instrument_counts"].get("ride", 0) for item in results
        ),
        "tracks_with_multitrack_stems": sum(
            1 for item in results if item["multitrack_drum_stems_selected"]
        ),
    }
    payload = {
        "schema_version": 1,
        "kind": "mdb-drums-alignment-production-diagnostics",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": get_git_sha(Path(__file__).resolve().parents[2]),
        "alignment_protocol": (
            "Raw values are primary. Aligned values are auxiliary and use one fixed rule "
            "for every track: cross-correlation lag, positive meaning the first signal is "
            "delayed relative to the second."
        ),
        "summary": summary,
        "tracks": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    if args.markdown:
        lines = [
            "# MDB Drums alignment + production diagnostics",
            "",
            f"- Generated: {payload['generated_at']}",
            f"- Git SHA: `{payload['git_sha']}`",
            f"- Tracks: {summary['tracks']}",
            f"- Alignment protocol: {payload['alignment_protocol']}",
            "",
            "| Track | Duration (s) | Lag (ms) | Ride events | Drum/mix RMS (dB) | Residual drums raw (dB) | Residual drums aligned (dB) | MT drum stems | Stem-vs-sum SI-SDR (dB) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for item in results:
            raw = item["production_raw"]
            aligned = item["production_aligned_aux"]

            def fmt(value: object, digits: int = 2) -> str:
                return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "n/a"

            lines.append(
                f"| {item['track_id']} | {item['duration_seconds']} | "
                f"{fmt(item['alignment']['mixture_vs_reference_drums_lag_ms'], 3)} | "
                f"{item['reference_instrument_counts'].get('ride', 0)} | "
                f"{fmt(raw['drum_to_mixture_rms_db'])} | "
                f"{fmt(raw['reference_drumless_residual_drums_db'])} | "
                f"{fmt(aligned['reference_drumless_residual_drums_db'])} | "
                f"{len(item['multitrack_drum_stems_selected'])} | "
                f"{fmt(raw.get('drum_stem_vs_multitrack_sum_si_sdr_db'))} |"
            )
        lines.append("")
        Path(args.markdown).write_text("\n".join(lines))
    print(f"wrote {output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
