#!/usr/bin/env python3
"""ADTOF transcription of the MDB mixture and the Open-Unmix drum stem.

Runs the pinned ADTOF ``Frame_RNN``/``adtofAll``/fold 0 checkpoint through the
existing ``research/baseline/transcribe_adtof.py`` harness on two views per
track - the original MDB mixture and the Open-Unmix drum stem cached by
``openunmix_mdb_quality.py`` - and scores both with ``drum_bench`` against the
MDB annotations. Native and cymbal-collapsed (ride projected onto crash)
taxonomies are reported. The Demucs view is not rerun; its recorded per-track
values from ``research/mdb-drums/output/mdb-baseline.json`` are the comparison.

Run inside the pinned ADTOF environment. All audio stays outside the checkout.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "research" / "baseline"))
sys.path.insert(0, str(REPOSITORY / "research" / "mdb-drums"))

import run_baseline as helpers  # noqa: E402
from drum_bench.datasets import Manifest  # noqa: E402
from drum_bench.metrics import DEFAULT_ONSET_TOLERANCE, evaluate_transcription  # noqa: E402
from mdb_adapter import MDBDrumsAdapter  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--stems-dir", required=True, help="directory of <track>/openunmix-drums.npy")
    parser.add_argument("--adtof-python", required=True)
    parser.add_argument("--adtof-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument(
        "--track",
        action="append",
        default=None,
        help="limit to these track ids (repeatable); useful for bounded runs",
    )
    parser.add_argument(
        "--stem-name", default="openunmix-drums.npy", help="cached stem file name per track"
    )
    args = parser.parse_args()

    manifest = Manifest.load(args.manifest, root=args.root)
    manifest_payload = json.loads(Path(args.manifest).read_text())
    adapter = MDBDrumsAdapter(manifest)
    work = Path(args.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    tracks: list[dict] = []
    native = {"mixture": [], "drums": []}
    collapsed = {"mixture": [], "drums": []}

    wanted = set(args.track or [])
    for track in manifest.tracks_for_split("validation"):
        if wanted and track.track_id not in wanted:
            continue
        stem_path = Path(args.stems_dir) / track.track_id / args.stem_name
        if not stem_path.is_file():
            raise SystemExit(f"missing cached Open-Unmix stem for {track.track_id}: {stem_path}")
        loaded = adapter.load_track(track)
        if loaded.mixture is None:
            raise SystemExit(f"{track.track_id}: no mixture")
        track_work = work / track.track_id
        track_work.mkdir(parents=True, exist_ok=True)
        stem_wav = track_work / "openunmix-drums.wav"
        sf.write(stem_wav, np.load(stem_path), loaded.mixture.sample_rate, subtype="FLOAT")
        adtof_json = track_work / "adtof.json"
        if not adtof_json.is_file():
            command = [
                args.adtof_python,
                str(REPOSITORY / "research" / "baseline" / "transcribe_adtof.py"),
                "--adtof-root",
                args.adtof_root,
                "--audio",
                f"mixture={track.path('mixture')}",
                "--audio",
                f"drums={stem_wav}",
                "--output",
                str(adtof_json),
            ]
            completed = subprocess.run(command, text=True, capture_output=True)
            if completed.returncode != 0:
                tail = "\n".join((completed.stdout + completed.stderr).splitlines()[-30:])
                raise SystemExit(f"{track.track_id}: ADTOF failed:\n{tail}")
        runs = {run["label"]: run for run in json.loads(adtof_json.read_text())["runs"]}
        reference = list(loaded.events)
        reference_collapsed = helpers._collapse_cymbals(reference)
        metrics = {}
        for label in ("mixture", "drums"):
            predicted = helpers._events_from_adtof(runs[label])
            metrics[label] = evaluate_transcription(
                predicted,
                reference,
                tolerance=DEFAULT_ONSET_TOLERANCE,
                velocity_truth_available=False,
            )
            metrics[f"{label}_collapsed"] = evaluate_transcription(
                predicted,
                reference_collapsed,
                tolerance=DEFAULT_ONSET_TOLERANCE,
                velocity_truth_available=False,
            )
            native[label].append((metrics[label], predicted, reference))
            collapsed[label].append((metrics[f"{label}_collapsed"], predicted, reference_collapsed))
        tracks.append(
            {
                "track_id": track.track_id,
                "duration_seconds": round(loaded.mixture.duration, 3),
                "reference_events": len(reference),
                "transcription_mixture": metrics["mixture"].to_dict(),
                "transcription_drums": metrics["drums"].to_dict(),
                "transcription_mixture_cymbal_collapsed": metrics["mixture_collapsed"].to_dict(),
                "transcription_drums_cymbal_collapsed": metrics["drums_collapsed"].to_dict(),
                "timings_seconds": {
                    "transcription_mixture": runs["mixture"]["predict_seconds"],
                    "transcription_drums": runs["drums"]["predict_seconds"],
                },
            }
        )
        print(
            f"{track.track_id}: mixture F1 {metrics['mixture'].macro_f1:.4f} "
            f"drums F1 {metrics['drums'].macro_f1:.4f}",
            file=sys.stderr,
            flush=True,
        )

    def _aggregate(values: list[dict]) -> dict:
        return {
            key: float(np.mean([value[key] for value in values]))
            for key in ("macro_f1", "false_positives", "misses", "true_positives")
        }

    result = {
        "schema_version": 1,
        "kind": "openunmix-mdb-transcription",
        "dataset_commit": manifest_payload.get("dataset_commit"),
        "model": "ADTOF Frame_RNN / adtofAll / fold 0",
        "onset_tolerance_seconds": DEFAULT_ONSET_TOLERANCE,
        "tracks": tracks,
        "aggregate": {
            "tracks": len(tracks),
            "mixture": _aggregate([t["transcription_mixture"] for t in tracks]),
            "drums": _aggregate([t["transcription_drums"] for t in tracks]),
            "mixture_cymbal_collapsed": _aggregate(
                [t["transcription_mixture_cymbal_collapsed"] for t in tracks]
            ),
            "drums_cymbal_collapsed": _aggregate(
                [t["transcription_drums_cymbal_collapsed"] for t in tracks]
            ),
            "native_pooled": {
                label: helpers._pooled_transcription(runs, DEFAULT_ONSET_TOLERANCE)
                for label, runs in native.items()
            },
            "collapsed_pooled": {
                label: helpers._pooled_transcription(runs, DEFAULT_ONSET_TOLERANCE)
                for label, runs in collapsed.items()
            },
        },
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result["aggregate"], indent=2, sort_keys=True)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
