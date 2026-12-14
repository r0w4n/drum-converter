#!/usr/bin/env python3
"""Run Demucs + ADTOF on the bounded MDB Drums subset and score with drum_bench.

This mirrors ``research/baseline/run_baseline.py`` (BabySlakh) but reads real
acoustic MDB Drums material through the local adapter. Demucs separates each
full mix; ADTOF transcribes both the original mixture and the Demucs drum stem.
The merged benchmark package supplies matching and metrics; this script adds no
metric definition of its own.

Run inside the pinned Demucs environment (see ``research/mdb-drums/README.md``).
Heavy artefacts stay in ``--work-dir`` outside the checkout; only small JSON and
Markdown outputs are written.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

from drum_bench.audio import save_wav
from drum_bench.datasets import Manifest
from drum_bench.metrics import (
    DEFAULT_ONSET_TOLERANCE,
    evaluate_separation,
    evaluate_transcription,
    si_sdr,
)
from drum_bench.pipeline import TrackEvaluation, aggregate_evaluations
from drum_bench.results import get_git_sha

# Reuse the audited BabySlakh baseline helpers instead of redefining them.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baseline"))
import run_baseline as baseline_helpers  # noqa: E402

from mdb_adapter import MDBDrumsAdapter  # noqa: E402


def _best_lag(reference: np.ndarray, estimate: np.ndarray) -> int:
    """Sample lag maximising cross-correlation.

    Positive means ``reference`` is delayed relative to ``estimate``; the pair
    is aligned by dropping the first ``lag`` samples of the delayed signal.
    """

    n = min(reference.size, estimate.size)
    size = 1 << int(np.ceil(np.log2(2 * n - 1)))
    cross = np.fft.irfft(
        np.fft.rfft(reference[:n], size) * np.conj(np.fft.rfft(estimate[:n], size)), size
    )
    lags = np.concatenate([np.arange(0, n), np.arange(-(n - 1), 0)])
    values = np.concatenate([cross[:n], cross[-(n - 1):]])
    return int(lags[int(np.argmax(values))])


def _alignment_slices(reference_size: int, estimate_size: int, lag: int) -> tuple[slice, slice]:
    """Slices that trim the delayed signal so both views cover the same samples.

    ``lag`` follows :func:`_best_lag`: positive means the reference is delayed
    relative to the estimate.
    """

    n = min(reference_size, estimate_size)
    if lag > 0:
        return slice(lag, n), slice(0, n - lag)
    if lag < 0:
        return slice(0, n + lag), slice(-lag, n)
    return slice(0, n), slice(0, n)


def _aligned_views(
    reference: np.ndarray, estimate: np.ndarray
) -> tuple[int, slice, slice]:
    """Lag and same-sample slices for ``reference`` paired with ``estimate``.

    ``lag`` comes from :func:`_best_lag`, whose positive direction means the
    reference is delayed. The slices are derived with the reference as the first
    signal so callers cannot pair the two views on opposite sides of the lag.
    """

    lag = _best_lag(reference, estimate)
    reference_slice, estimate_slice = _alignment_slices(
        reference.size, estimate.size, lag
    )
    return lag, reference_slice, estimate_slice


def _aligned_si_sdr(reference: np.ndarray, estimate: np.ndarray) -> tuple[int, float | None]:
    from drum_bench.metrics import si_sdr

    lag, reference_slice, estimate_slice = _aligned_views(reference, estimate)
    return lag, si_sdr(reference[reference_slice], estimate[estimate_slice])


def _rms_db(signal: np.ndarray) -> float | None:
    rms = float(np.sqrt(np.mean(np.square(np.asarray(signal, dtype=np.float64)))))
    return float(20.0 * np.log10(rms)) if rms > 0 else None


def _production_diagnostics(
    mixture: np.ndarray, drum_stem: np.ndarray, multitrack_sum: np.ndarray | None
) -> dict[str, object]:
    """Quantify how far the drum-only stem is from the drum component of the mix.

    MDB Drums ships a close-miked drum-only stem, not the drum component of the
    full mix. The residual projection below measures drum energy left in
    ``mixture - drum_stem``: a large negative value means the stem is close to
    the mix's drum component, a value near 0 dB means the subtraction removes
    almost nothing. When multitrack stems are available the drum-only stem is
    also compared with their sum (RMS difference, LSD, SI-SDR).
    """

    from drum_bench.metrics import log_spectral_distance, residual_drum_energy_db, si_sdr

    mixture = np.asarray(mixture, dtype=np.float64)
    drum_stem = np.asarray(drum_stem, dtype=np.float64)
    n = min(mixture.size, drum_stem.size)
    mixture, drum_stem = mixture[:n], drum_stem[:n]
    drumless = mixture - drum_stem
    diagnostics: dict[str, object] = {
        "mixture_rms_db": _rms_db(mixture),
        "drum_stem_rms_db": _rms_db(drum_stem),
        "drum_to_mixture_rms_db": (
            _rms_db(drum_stem) - _rms_db(mixture)
            if _rms_db(drum_stem) is not None and _rms_db(mixture) is not None
            else None
        ),
        "reference_drumless_residual_drums_db": residual_drum_energy_db(drumless, drum_stem),
        "multitrack_stems_available": multitrack_sum is not None,
    }
    if multitrack_sum is not None:
        multitrack_sum = np.asarray(multitrack_sum, dtype=np.float64)[:n]
        difference = drum_stem - multitrack_sum
        diagnostics |= {
            "multitrack_sum_rms_db": _rms_db(multitrack_sum),
            "drum_stem_minus_multitrack_sum_rms_db": _rms_db(difference),
            "drum_stem_vs_multitrack_sum_lsd_db": log_spectral_distance(multitrack_sum, drum_stem),
            "drum_stem_vs_multitrack_sum_si_sdr_db": si_sdr(multitrack_sum, drum_stem),
        }
    return diagnostics


_DRUM_INSTRUMENT_HINTS = (
    "drum",
    "kick",
    "snare",
    "tom",
    "hi-hat",
    "hihat",
    "hat",
    "cymbal",
    "ride",
    "crash",
    "percussion",
)


def _load_multitrack_drum_sum(
    multitrack_root: Path | None, track_id: str
) -> tuple[np.ndarray | None, list[str], list[str]]:
    """Sum the drum-related STEMS of one track using its published metadata.

    Returns ``(sum, selected_stems, available_stems)``. The stem instrument
    labels come from ``<track>_METADATA.yaml``; selection is the documented
    keyword rule below, not a hand-picked list.
    """

    if multitrack_root is None:
        return None, [], []
    track_dir = multitrack_root / track_id
    metadata_path = track_dir / f"{track_id}_METADATA.yaml"
    if not metadata_path.is_file():
        return None, [], []
    import yaml

    payload = yaml.safe_load(metadata_path.read_text()) or {}
    stem_dir = track_dir / str(payload.get("stem_dir", f"{track_id}_STEMS"))
    stems = payload.get("stems") or {}
    selected: list[str] = []
    available: list[str] = []
    total: np.ndarray | None = None
    for entry in stems.values():
        instrument = str(entry.get("instrument", ""))
        filename = entry.get("filename")
        if not filename:
            continue
        label = f"{filename} ({instrument})"
        available.append(label)
        if not any(hint in instrument.lower() for hint in _DRUM_INSTRUMENT_HINTS):
            continue
        path = stem_dir / str(filename)
        if not path.is_file():
            continue
        audio = baseline_helpers._load_audio(path).as_mono_array().astype(np.float64)
        if total is None:
            total = audio
        else:
            n = min(total.size, audio.size)
            total = total[:n] + audio[:n]
        selected.append(label)
    return total, selected, available


def _markdown(result: dict) -> str:
    aggregate = result["metrics"]["aggregate"]
    lines = [
        "# MDB Drums separation + transcription baseline",
        "",
        f"- Generated: {result['generated_at']}",
        f"- Git SHA: `{result['git_sha']}`",
        f"- Dataset: {result['dataset']['name']} `{result['dataset']['version']}`",
        f"- Split: `{result['split']}` (MIREX 2017 test only)",
        f"- Tracks: {', '.join(track['track_id'] for track in result['metrics']['tracks'])}",
        "",
        "## Aggregate",
        "",
        "| Metric | Mixture | Demucs drums stem |",
        "| --- | --- | --- |",
    ]
    for key in ("macro_f1", "onset_abs_error_median", "false_positives", "misses"):
        lines.append(
            f"| transcription {key} | {aggregate['transcription_mixture'][key]} | "
            f"{aggregate['transcription_drums'][key]} |"
        )
    separation = aggregate["separation"]
    lines += ["", "| Separation metric | Value |", "| --- | --- |"]
    for key, value in separation.items():
        lines.append(f"| {key} | {value} |")
    alignment = result["alignment_protocol"]
    aligned_drumless = alignment["mean_aligned_drumless_si_sdr_db"]
    aligned_drumless_text = (
        f"{aligned_drumless} dB" if isinstance(aligned_drumless, (int, float)) else "n/a"
    )
    lines += [
        "",
        "## Alignment protocol",
        "",
        f"- {alignment['protocol']}",
        f"- Mean mixture-vs-reference-drums lag: {alignment['mean_mixture_vs_reference_drums_lag_ms']} ms "
        f"(max |lag| {alignment['max_abs_mixture_vs_reference_drums_lag_ms']} ms; "
        f"{alignment['tracks_with_abs_lag_at_least_5ms']} tracks at or above 5 ms).",
        f"- Mean drums SI-SDR: raw {alignment['mean_raw_drums_si_sdr_db']} dB, "
        f"aligned {alignment['mean_aligned_drums_si_sdr_db']} dB; "
        f"mean aligned drumless SI-SDR {aligned_drumless_text}.",
        "",
        "## Per track",
        "",
        "| Track | Duration (s) | Mixture macro F1 | Demucs-stem macro F1 | Drums SI-SDR (dB) | Drumless SI-SDR (dB) | Residual drums (dB) | LSD (dB) | Mix-vs-drum lag (ms) | Aligned drums SI-SDR (dB) | Ride events |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    def _fmt(value: object, digits: int = 2) -> str:
        return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "n/a"

    for track in result["metrics"]["tracks"]:
        separation = track["separation"]
        aux = track["separation_alignment_aux"]
        lines.append(
            f"| {track['track_id']} | {track['duration_seconds']} | "
            f"{_fmt(track['transcription_mixture']['macro_f1'], 4)} | "
            f"{_fmt(track['transcription_drums']['macro_f1'], 4)} | "
            f"{_fmt(separation['drums_si_sdr'])} | {_fmt(separation['drumless_si_sdr'])} | "
            f"{_fmt(separation['residual_drums_db'])} | {_fmt(separation['non_drum_damage_lsd_db'])} | "
            f"{_fmt(aux['mixture_vs_reference_drums_lag_ms'], 3)} | "
            f"{_fmt(aux['aligned_drums_si_sdr'])} | "
            f"{track['reference_instrument_counts'].get('ride', 0)} |"
        )
    lines += [
        "",
        "## Production diagnostics",
        "",
        "The drum-only stem is a close-miked mono track, not necessarily the drum component of the mix. "
        "`residual drums` is the drum energy left in `mixture - drum stem` (more negative is better); "
        "`stem vs multitrack sum` compares the drum-only stem with the sum of the metadata-labelled "
        "drum STEMS (RMS difference, LSD, SI-SDR).",
        "",
        "| Track | Drum/mix RMS (dB) | Residual drums in mix-minus-drum (dB) | Multitrack drum stems | Stem vs sum RMS diff (dB) | Stem vs sum LSD (dB) | Stem vs sum SI-SDR (dB) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for track in result["metrics"]["tracks"]:
        production = track["production_diagnostics"]
        lines.append(
            f"| {track['track_id']} | {_fmt(production['drum_to_mixture_rms_db'])} | "
            f"{_fmt(production['reference_drumless_residual_drums_db'])} | "
            f"{len(production['multitrack_drum_stems_selected'])} | "
            f"{_fmt(production.get('drum_stem_minus_multitrack_sum_rms_db'))} | "
            f"{_fmt(production.get('drum_stem_vs_multitrack_sum_lsd_db'))} | "
            f"{_fmt(production.get('drum_stem_vs_multitrack_sum_si_sdr_db'))} |"
        )
    ride = result["metrics"]["ride_coverage"]
    lines += [
        "",
        "## Ride-cymbal coverage",
        "",
        f"- Tracks with reference ride events: {ride['tracks_with_reference_ride']} / {ride['tracks_total']}",
        f"- Reference ride events: {ride['reference_ride_events']}; reference crash events: {ride['reference_crash_events']}",
        f"- {ride['note']}",
        "",
        "| Taxonomy view | Run | Macro F1 | Crash F1 | Ride F1 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for view in ("native", "cymbal_collapsed"):
        for run in ("mixture", "drums"):
            entry = ride[view][run]
            crash = entry.get("crash") or {}
            ride_row = entry.get("ride") or {}
            lines.append(
                f"| {view} | {run} | {_fmt(entry['macro_f1'], 4)} | "
                f"{_fmt(crash.get('f1'), 4)} | {_fmt(ride_row.get('f1'), 4)} |"
            )
    if result["failures"]:
        lines += ["", "## Failing tracks", ""]
        lines += [f"- {item['track_id']}: {item['error']}" for item in result["failures"]]
    lines += ["", "## Limitations", ""]
    lines += [f"- {item}" for item in result["limitations"]]
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--split", default="validation", choices=["development", "validation", "held-out"])
    parser.add_argument("--track", action="append", default=None)
    parser.add_argument("--demucs-python", required=True)
    parser.add_argument("--adtof-python", required=True)
    parser.add_argument("--adtof-root", required=True)
    parser.add_argument(
        "--multitrack-root",
        default=None,
        help="optional MDB Drums audio/multi-tracks directory for production diagnostics",
    )
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--markdown", default=None)
    parser.add_argument("--tolerance", type=float, default=DEFAULT_ONSET_TOLERANCE)
    parser.add_argument("--demucs-threads", type=int, default=4)
    parser.add_argument("--overlap", type=float, default=0.1)
    parser.add_argument("--reuse-cache", action="store_true")
    args = parser.parse_args()

    repository = Path(__file__).resolve().parents[2]
    scratch = Path(args.work_dir).resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    manifest = Manifest.load(args.manifest, root=args.root)
    adapter = MDBDrumsAdapter(manifest)
    wanted = set(args.track or [])
    tracks = [
        track
        for track in manifest.tracks_for_split(args.split)
        if not wanted or track.track_id in wanted
    ]
    if not tracks:
        raise SystemExit(f"no tracks selected for split {args.split!r}")

    adtof_models = Path(args.adtof_root) / "adtof" / "models"
    adtof_checkpoints = {
        path.name: {"sha256": baseline_helpers._sha256(path), "bytes": path.stat().st_size}
        for path in sorted(adtof_models.glob("Frame_RNN_adtofAll_0*"))
    }

    track_results: list[dict] = []
    failures: list[dict] = []
    native_runs = {"mixture": [], "drums": []}
    collapsed_runs = {"mixture": [], "drums": []}
    evaluations: list[TrackEvaluation] = []
    total_start = time.perf_counter()
    stage_timings: dict[str, float] = {}
    stage_rss: dict[str, float] = {}

    for track in tracks:
        track_start = time.perf_counter()
        track_work = scratch / track.track_id
        track_work.mkdir(parents=True, exist_ok=True)

        load_start = time.perf_counter()
        loaded = adapter.load_track(track)
        load_seconds = time.perf_counter() - load_start
        if loaded.mixture is None or "drums" not in loaded.stems:
            raise SystemExit(f"{track.track_id}: manifest needs mixture and drums audio")
        mixture = loaded.mixture
        reference_drums = loaded.stems["drums"]

        mixture_path = track_work / "mixture.wav"
        save_wav(mixture_path, mixture)

        separated = track_work / "separated"
        if not (args.reuse_cache and (separated / "separation-stats.json").is_file()):
            baseline_helpers._run(
                [
                    args.demucs_python,
                    str(Path(__file__).resolve().parents[1] / "baseline" / "separate_demucs.py"),
                    "--mixture",
                    str(mixture_path),
                    "--output-dir",
                    str(separated),
                    "--threads",
                    str(args.demucs_threads),
                    "--overlap",
                    str(args.overlap),
                ],
                "Demucs separation",
            )
        separation_stats = json.loads((separated / "separation-stats.json").read_text())
        estimated_drums = baseline_helpers._load_audio(separated / "drums.wav")
        estimated_drumless = baseline_helpers._load_audio(separated / "drumless.wav")

        mixture_mono = mixture.as_mono_array()
        reference_drums_mono = reference_drums.as_mono_array()
        reference = {
            "drums": reference_drums_mono,
            "drumless": mixture_mono - reference_drums_mono,
        }
        estimated = {
            "drums": estimated_drums.as_mono_array(),
            "drumless": estimated_drumless.as_mono_array(),
        }
        separation_metrics = evaluate_separation(estimated, reference)
        # Alignment protocol (recorded in the result JSON): the raw metrics
        # above are primary. The corrected views below are auxiliary, use one
        # fixed rule on every track, and never replace the raw values. Positive
        # lag means the first signal is delayed relative to the second.
        mixture_vs_drum_lag, mix_slice, drum_slice = _aligned_views(
            mixture_mono, reference_drums_mono
        )
        aligned_reference_drumless = mixture_mono[mix_slice] - reference_drums_mono[drum_slice]
        aligned_estimated_drumless = estimated["drumless"][mix_slice]
        stem_lag, aligned_drums_si_sdr = _aligned_si_sdr(reference_drums_mono, estimated["drums"])
        aligned_drumless_si_sdr = si_sdr(
            aligned_reference_drumless, aligned_estimated_drumless
        )
        multitrack_sum, multitrack_stems, available_stems = _load_multitrack_drum_sum(
            Path(args.multitrack_root) if args.multitrack_root else None, track.track_id
        )
        production = _production_diagnostics(
            mixture_mono, reference_drums_mono, multitrack_sum
        )
        production["multitrack_drum_stems_selected"] = multitrack_stems
        production["multitrack_stems_in_metadata"] = available_stems

        adtof_output = track_work / "adtof.json"
        if not (args.reuse_cache and adtof_output.is_file()):
            baseline_helpers._run(
                [
                    args.adtof_python,
                    str(Path(__file__).resolve().parents[1] / "baseline" / "transcribe_adtof.py"),
                    "--adtof-root",
                    args.adtof_root,
                    "--audio",
                    f"mixture={mixture_path}",
                    "--audio",
                    f"drums={separated / 'drums.wav'}",
                    "--output",
                    str(adtof_output),
                ],
                "ADTOF transcription",
            )
        adtof_stats = json.loads(adtof_output.read_text())
        adtof_runs = {run["label"]: run for run in adtof_stats["runs"]}

        reference_events = list(loaded.events)
        collapsed_reference = baseline_helpers._collapse_cymbals(reference_events)
        metrics = {}
        for mode, label, reference_for_mode in (
            ("mixture", "mixture", reference_events),
            ("drums", "drums", reference_events),
            ("mixture_collapsed", "mixture", collapsed_reference),
            ("drums_collapsed", "drums", collapsed_reference),
        ):
            predicted = baseline_helpers._events_from_adtof(adtof_runs[label])
            metrics[mode] = evaluate_transcription(
                predicted,
                reference_for_mode,
                tolerance=args.tolerance,
                velocity_truth_available=False,
            )
            if mode.endswith("_collapsed"):
                collapsed_runs[mode.removesuffix("_collapsed")].append(
                    (metrics[mode], predicted, reference_for_mode)
                )
            else:
                native_runs[mode].append((metrics[mode], predicted, reference_for_mode))

        timings = {
            "dataset_preprocessing": round(load_seconds, 3),
            "separation": separation_stats["separation_seconds"],
            "transcription_mixture": adtof_runs["mixture"]["predict_seconds"],
            "transcription_drums": adtof_runs["drums"]["predict_seconds"],
            "adtof_model_load": adtof_stats["model_load_seconds"],
            "demucs_model_load": separation_stats["model_load_seconds"],
            "track_total": round(time.perf_counter() - track_start, 3),
        }
        for key, value in timings.items():
            stage_timings[key] = stage_timings.get(key, 0.0) + float(value)
        for key, value in {
            "demucs": separation_stats["peak_rss_mib"],
            "adtof": adtof_stats["peak_rss_mib"],
        }.items():
            stage_rss[key] = max(stage_rss.get(key, 0.0), float(value))

        evaluation = TrackEvaluation(
            track_id=track.track_id,
            split=track.split,
            transcription_mixture=metrics["mixture"],
            transcription_drums=metrics["drums"],
            separation=separation_metrics,
            timings_seconds=timings,
        )
        evaluations.append(evaluation)
        track_results.append(
            {
                "track_id": track.track_id,
                "split": track.split,
                "mirex_2017_split": track.metadata.get("mirex_2017_split"),
                "duration_seconds": round(mixture.duration, 3),
                "sample_rate": mixture.sample_rate,
                "reference_events": len(reference_events),
                "reference_instrument_counts": {
                    instrument: sum(
                        1 for event in reference_events if event.instrument == instrument
                    )
                    for instrument in sorted({event.instrument for event in reference_events})
                },
                "annotation_diagnostics": loaded.metadata.get("annotation_diagnostics"),
                "separation": separation_metrics.to_dict(),
                "production_diagnostics": production,
                "separation_alignment_aux": {
                    "mixture_vs_reference_drums_lag_samples": mixture_vs_drum_lag,
                    "mixture_vs_reference_drums_lag_ms": round(
                        mixture_vs_drum_lag / mixture.sample_rate * 1000.0, 3
                    ),
                    "estimate_vs_reference_drums_lag_samples": stem_lag,
                    "aligned_drums_si_sdr": aligned_drums_si_sdr,
                    "aligned_drumless_si_sdr": aligned_drumless_si_sdr,
                    "note": (
                        "Auxiliary diagnostic only. Positive lag means the first signal is "
                        "delayed relative to the second. The primary separation metrics keep "
                        "the dataset's own stem alignment."
                    ),
                },
                "transcription_mixture": metrics["mixture"].to_dict(),
                "transcription_drums": metrics["drums"].to_dict(),
                "transcription_mixture_cymbal_collapsed": metrics["mixture_collapsed"].to_dict(),
                "transcription_drums_cymbal_collapsed": metrics["drums_collapsed"].to_dict(),
                "timings_seconds": timings,
                "peak_rss_mib": {
                    "demucs": separation_stats["peak_rss_mib"],
                    "adtof": adtof_stats["peak_rss_mib"],
                },
            }
        )
        print(f"{track.track_id}: done in {timings['track_total']} s", file=sys.stderr)

    aggregate = aggregate_evaluations(evaluations)

    def _finite_mean(values: list[float | None]) -> float | None:
        present = [value for value in values if value is not None and np.isfinite(value)]
        return float(np.mean(present)) if present else None

    lags_ms = [
        track["separation_alignment_aux"]["mixture_vs_reference_drums_lag_ms"]
        for track in track_results
    ]
    alignment_summary = {
        "protocol": (
            "Raw separation metrics are primary. Alignment-corrected values are auxiliary, "
            "use one fixed rule for every track (cross-correlation lag; positive means the "
            "first signal is delayed), and are never substituted for the raw values."
        ),
        "tracks": len(track_results),
        "mean_mixture_vs_reference_drums_lag_ms": _finite_mean(lags_ms),
        "max_abs_mixture_vs_reference_drums_lag_ms": (
            max(abs(value) for value in lags_ms) if lags_ms else None
        ),
        "tracks_with_abs_lag_at_least_5ms": sum(1 for value in lags_ms if abs(value) >= 5.0),
        "mean_raw_drums_si_sdr_db": aggregate["separation"]["drums_si_sdr"],
        "mean_aligned_drums_si_sdr_db": _finite_mean(
            [
                track["separation_alignment_aux"]["aligned_drums_si_sdr"]
                for track in track_results
            ]
        ),
        "mean_aligned_drumless_si_sdr_db": _finite_mean(
            [
                track["separation_alignment_aux"]["aligned_drumless_si_sdr"]
                for track in track_results
            ]
        ),
    }

    pooled = {
        "mixture": baseline_helpers._pooled_transcription(native_runs["mixture"], args.tolerance),
        "drums": baseline_helpers._pooled_transcription(native_runs["drums"], args.tolerance),
        "mixture_cymbal_collapsed": baseline_helpers._pooled_transcription(
            collapsed_runs["mixture"], args.tolerance
        ),
        "drums_cymbal_collapsed": baseline_helpers._pooled_transcription(
            collapsed_runs["drums"], args.tolerance
        ),
    }

    def _cymbal_view(mode: str) -> dict[str, object]:
        entry = pooled[mode]
        instruments = entry["per_instrument"]
        return {
            "macro_f1": entry["macro_f1"],
            "crash": instruments.get("crash"),
            "ride": instruments.get("ride"),
        }

    ride_coverage = {
        "tracks_total": len(track_results),
        "tracks_with_reference_ride": sum(
            1
            for track in track_results
            if track["reference_instrument_counts"].get("ride", 0)
        ),
        "reference_ride_events": sum(
            track["reference_instrument_counts"].get("ride", 0) for track in track_results
        ),
        "reference_crash_events": sum(
            track["reference_instrument_counts"].get("crash", 0) for track in track_results
        ),
        "native": {
            "mixture": _cymbal_view("mixture"),
            "drums": _cymbal_view("drums"),
        },
        "cymbal_collapsed": {
            "mixture": _cymbal_view("mixture_cymbal_collapsed"),
            "drums": _cymbal_view("drums_cymbal_collapsed"),
        },
        "note": (
            "ADTOF emits one merged CY+RD class. Native keeps reference ride and crash "
            "separate (ride predictions are scored as ride); cymbal_collapsed projects "
            "reference ride onto crash."
        ),
    }

    self_rss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    result = {
        "schema_version": 1,
        "kind": "mdb-drums-separation-transcription-baseline",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": get_git_sha(repository),
        "split": args.split,
        "tolerance_seconds": args.tolerance,
        "dataset": {
            "name": manifest.dataset.name,
            "version": manifest.dataset.version,
            "source_url": manifest.dataset.source_url,
            "licence": manifest.dataset.licence,
            "manifest": str(Path(args.manifest).name),
            "commit": json.loads(Path(args.manifest).read_text()).get("dataset_commit"),
            "selection": {
                "policy": (
                    "MIREX 2017 test split only; sorted by full-mix duration ascending then name; first N"
                ),
                "tracks": len(tracks),
            },
            "tracks": [
                {
                    "id": track.track_id,
                    "duration_seconds": track.metadata.get("duration_seconds"),
                    "mirex_2017_split": track.metadata.get("mirex_2017_split"),
                    "checksums": track.checksums,
                }
                for track in tracks
            ],
        },
        "models": {
            "separation": {
                "id": "demucs-htdemucs",
                "weights": json.loads(
                    (scratch / tracks[0].track_id / "separated" / "separation-stats.json").read_text()
                )["weights"],
            },
            "transcription": {
                "id": "adtof-Frame_RNN-adtofAll-fold0",
                "checkpoints": adtof_checkpoints,
            },
        },
        "taxonomy_mapping": {
            "source": "research/datasets/instrument-taxonomy.yaml (MDB subclass level)",
            "benchmark_instruments": ["kick", "snare", "hihat", "tom", "ride", "crash"],
            "adtof_gm_classes": {"35": "kick", "38": "snare", "47": "tom", "42": "hihat", "49": "crash"},
            "note": (
                "MDB subclass labels are mapped through the merged taxonomy proposal and rolled up "
                "to the benchmark's coarse instruments; non-scoring classes are dropped. ADTOF's "
                "CY+RD class merges ride and crash, so the native comparison penalises it on ride; "
                "the *_cymbal_collapsed entries project reference ride onto crash as an auxiliary view."
            ),
        },
        "alignment_protocol": alignment_summary,
        "metrics": {
            "aggregate": aggregate,
            "aggregate_pooled_transcription": pooled,
            "ride_coverage": ride_coverage,
            "tracks": track_results,
        },
        "failures": failures,
        "timings_seconds": {
            "total_wall": round(time.perf_counter() - total_start, 3),
            "summed_stages": {key: round(value, 3) for key, value in stage_timings.items()},
        },
        "peak_rss_mib": stage_rss | {"orchestrator": self_rss, "overall": max([self_rss, *stage_rss.values()])},
        "environment": {
            "python": sys.version.split()[0],
            "packages": {
                name: baseline_helpers._version(name)
                for name in ("drum-bench", "numpy", "demucs", "torch", "torchaudio", "tensorflow", "madmom")
            },
        },
        "limitations": [
            f"Only {len(tracks)} MDB Drums tracks were run; this is a bounded, directional subset, not a population estimate.",
            "All tracks come from the MIREX 2017 test split of a 23-track MedleyDB subset, so genre coverage is narrow.",
            "MDB Drums has no velocity ground truth; ADTOF also predicts no velocity, so velocity error is not reported.",
            "ADTOF emits five GM classes (BD, SD, TT, HH, CY+RD); ride is merged into its crash class in the native comparison.",
            "The reference drumless signal is the mono mixture minus the mono drum stem, not an independently mastered drumless mix.",
            "MDB Drums is CC BY-NC-SA 4.0 and is used for non-commercial research evidence only; no audio or annotations are committed.",
            "ADTOF is CC BY-NC-SA 4.0 and is used for research evidence only, not product adoption.",
            "Demucs runs with overlap 0.1 (below its 0.25 default) to keep CPU runtime bounded.",
            "CI CPU timings are not user-hardware or browser measurements.",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if args.markdown:
        markdown = Path(args.markdown)
        markdown.parent.mkdir(parents=True, exist_ok=True)
        markdown.write_text(_markdown(result))
    print(f"wrote {output}" + (f" and {args.markdown}" if args.markdown else ""), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
