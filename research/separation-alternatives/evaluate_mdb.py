#!/usr/bin/env python3
"""Score Open-Unmix (umxhq) on the three MDB Drums tracks used for Demucs.

Reuses the merged benchmark's ``evaluate_separation`` and the research-local
MDB adapter from ``research/mdb-drums`` so the metric definitions are exactly
the ones recorded for the Demucs baseline
(``docs/research/records/2026-12-14-mdb-drums-separation-transcription-baseline.md``).

The reference is the MDB drum-only stem and ``mono(mixture) - mono(drum stem)``
(the dataset provides no independently mastered drumless mix). The estimates
are the Open-Unmix drums stem and the sum of its bass/other/vocals stems, the
same "model's own drumless output" convention used for the Demucs run.

MDB audio stays outside the checkout; only the small JSON metrics are written.

Usage (inside the pinned experiment environment):
    python evaluate_mdb.py \
        --manifest ../mdb-drums/output/mdb-manifest.json --root "$MDB_ROOT" \
        --json-out logs/openunmix-mdb-metrics.json
"""

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import openunmix
import torch

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "benchmark"))
sys.path.insert(0, str(REPOSITORY / "research" / "mdb-drums"))

from drum_bench.datasets import Manifest  # noqa: E402
from drum_bench.metrics import evaluate_separation  # noqa: E402
from mdb_adapter import MDBDrumsAdapter  # noqa: E402


def _mean(values):
    return float(np.mean([v for v in values if v is not None]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--json-out")
    parser.add_argument("--model", default="umxhq")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    manifest = Manifest.load(args.manifest, root=args.root)
    adapter = MDBDrumsAdapter(manifest)

    t0 = time.time()
    separator = openunmix.umxhq(device="cpu")
    separator.freeze()
    load_seconds = time.time() - t0

    tracks = []
    for track in manifest.tracks_for_split("validation"):
        loaded = adapter.load_track(track)
        mixture = loaded.mixture
        if mixture.sample_rate != int(separator.sample_rate):
            raise SystemExit(
                f"{track.track_id}: sample rate {mixture.sample_rate} != "
                f"{int(separator.sample_rate)} expected by Open-Unmix"
            )
        audio = torch.from_numpy(np.ascontiguousarray(mixture.samples, dtype=np.float32))
        t1 = time.time()
        with torch.no_grad():
            estimates = separator.to_dict(separator(audio.unsqueeze(0)))
        separation_seconds = time.time() - t1
        estimates = {name: est[0].cpu().numpy() for name, est in estimates.items()}

        reference_drums = loaded.stems["drums"].as_mono_array()
        mixture_mono = mixture.as_mono_array()
        drums_estimate = np.mean(estimates["drums"], axis=0)
        drumless_estimate = np.mean(
            estimates["bass"] + estimates["other"] + estimates["vocals"], axis=0
        )
        reference = {
            "drums": reference_drums,
            "drumless": mixture_mono - reference_drums,
        }
        estimated = {
            "drums": drums_estimate,
            "drumless": drumless_estimate,
        }
        metrics = evaluate_separation(estimated, reference)
        tracks.append(
            {
                "track_id": track.track_id,
                "duration_seconds": round(mixture.duration, 3),
                "sample_rate": mixture.sample_rate,
                "separation_seconds": round(separation_seconds, 3),
                "separation": metrics.to_dict(),
            }
        )

    aggregate = {
        key: _mean([track["separation"][key] for track in tracks])
        for key in (
            "drums_si_sdr",
            "drumless_si_sdr",
            "residual_drums_db",
            "non_drum_damage_lsd_db",
        )
    }
    result = {
        "model": args.model,
        "device": "cpu",
        "threads": args.threads,
        "dataset": "MDB Drums (MIREX 2017 test subset; see manifest)",
        "material": "real acoustic",
        "tracks": tracks,
        "aggregate": aggregate,
        "model_load_seconds": round(load_seconds, 3),
        "total_separation_seconds": round(sum(t["separation_seconds"] for t in tracks), 3),
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "torch_version": torch.__version__,
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
        with open(args.json_out, "w") as handle:
            handle.write(text + "\n")


if __name__ == "__main__":
    main()
