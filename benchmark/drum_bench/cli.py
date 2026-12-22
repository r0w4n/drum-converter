"""Command line entry point: ``python -m drum_bench``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .datasets import (
    GATED_DATASETS,
    Manifest,
    get_adapter,
)
from .fixture import create_fixture
from .metrics import DEFAULT_ONSET_TOLERANCE, evaluate_transcription
from .models import available_models, load_separation, load_transcription
from .pipeline import aggregate_evaluations, evaluate_track
from .regression import compare_result, load_baseline
from .results import BenchmarkResult, collect_environment, get_git_sha
from .splits import (
    assignments_from_manifest,
    require_heldout_access,
    validate_splits,
    write_split_manifests,
)


def _print_json(payload: object) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _cmd_validate_manifest(args: argparse.Namespace) -> int:
    manifest = Manifest.load(args.manifest, root=args.root)
    if args.verify_files:
        manifest.verify_files(args.split)
    _print_json(
        {
            "valid": True,
            "dataset": manifest.dataset.name,
            "version": manifest.dataset.version,
            "licence": manifest.dataset.licence,
            "gated": manifest.dataset.gated,
            "tracks": len(manifest.tracks),
            "split_counts": {
                split: len(manifest.tracks_for_split(split))
                for split in ("development", "validation", "held-out")
            },
            "files_verified": bool(args.verify_files),
        }
    )
    return 0


def _cmd_splits(args: argparse.Namespace) -> int:
    manifest = Manifest.load(args.manifest, root=args.root)
    assignments = assignments_from_manifest(manifest, hash_files=args.hash_files)
    report = validate_splits(assignments)
    _print_json(report.to_dict())
    if args.output_dir:
        paths = write_split_manifests(assignments, args.output_dir)
        print(f"wrote {len(paths)} split manifests to {args.output_dir}", file=sys.stderr)
    return 0


def _dataset_payload(manifest: Manifest) -> dict[str, object]:
    return {
        "name": manifest.dataset.name,
        "version": manifest.dataset.version,
        "source_url": manifest.dataset.source_url,
        "licence": manifest.dataset.licence,
        "checksums": {
            track.track_id: dict(sorted(track.checksums.items())) for track in manifest.tracks
        },
    }


def _cmd_run(args: argparse.Namespace) -> int:
    manifest = Manifest.load(args.manifest, root=args.root)
    heldout_reason = require_heldout_access(args.split, args.allow_heldout, args.heldout_reason)
    adapter = get_adapter(manifest)
    tracks = manifest.tracks_for_split(args.split)
    if not tracks:
        print(f"no tracks in split {args.split!r}", file=sys.stderr)
        return 2

    limitations: list[str] = []
    if manifest.dataset.name == "Groove MIDI" or not adapter.requires_mixture:
        evaluations = []
        for track in tracks:
            loaded = adapter.load_track(track)
            # Symbolic plumbing baseline: the MIDI ground truth is fed back as
            # the prediction. This validates parsing and metrics only.
            metrics = evaluate_transcription(
                list(loaded.events),
                list(loaded.events),
                tolerance=args.tolerance,
                velocity_truth_available=loaded.velocity_truth,
            )
            evaluations.append(metrics.to_dict() | {"track_id": loaded.track_id})
        metrics_payload = {
            "mode": "symbolic-midi",
            "tracks": evaluations,
            "macro_f1_mean": (
                sum(item["macro_f1"] for item in evaluations) / len(evaluations) if evaluations else None
            ),
            "velocity_source": "midi-derived",
        }
        models_payload = {
            "separation": None,
            "transcription": "symbolic-oracle (non-production plumbing baseline)",
        }
        limitations.append(
            "Symbolic MIDI run: the ground-truth MIDI is fed back as the prediction. "
            "Macro F1 of 1.0 is a plumbing check, not transcription accuracy."
        )
    else:
        separator = load_separation(args.separator)
        transcriber = load_transcription(args.transcriber)
        track_evaluations = []
        for track in tracks:
            loaded = adapter.load_track(track)
            track_evaluations.append(evaluate_track(loaded, separator, transcriber, tolerance=args.tolerance))
        aggregate = aggregate_evaluations(track_evaluations)
        metrics_payload = {
            "mode": "audio-pipeline",
            "aggregate": aggregate,
            "tracks": [item.to_dict() for item in track_evaluations],
        }
        models_payload = {
            "separation": getattr(separator, "model_id", args.separator),
            "transcription": getattr(transcriber, "model_id", args.transcriber),
            "non_production_reference": True,
        }
        limitations.append(
            "Reference identity separator and spectral-flux detector are plumbing only; "
            "their scores are not separation or transcription accuracy."
        )

    limitations.append(
        "CI CPU timings are not user-hardware or browser measurements."
    )
    result = BenchmarkResult(
        git_sha=get_git_sha(Path(__file__).resolve().parents[2]),
        dataset=_dataset_payload(manifest),
        models=models_payload,
        split=args.split,
        metrics=metrics_payload,
        timings=(
            metrics_payload.get("aggregate", {}).get("timings_seconds", {})
            if metrics_payload["mode"] == "audio-pipeline"
            else {}
        ),
        limitations=limitations,
        environment=collect_environment({"manifest": str(Path(args.manifest))}),
        heldout_reason=heldout_reason,
    )
    if args.output_dir:
        output = Path(args.output_dir)
        json_path = result.write_json(output / "result.json")
        md_path = result.write_markdown(output / "result.md")
        print(f"wrote {json_path} and {md_path}", file=sys.stderr)
    _print_json(result.to_dict())
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    baseline = load_baseline(args.baseline)
    result = json.loads(Path(args.result).read_text())
    comparison = compare_result(result, baseline, key=args.key)
    _print_json(comparison.to_dict())
    return 0 if comparison.passed else 1


def _cmd_fixture(args: argparse.Namespace) -> int:
    paths = create_fixture(args.root, sample_rate=args.sample_rate, duration=args.duration)
    _print_json({key: str(value) for key, value in paths.items()})
    return 0


def _cmd_browser_self_test(args: argparse.Namespace) -> int:
    browser_dir = Path(__file__).resolve().parents[1] / "browser"
    script = browser_dir / "self-test.mjs"
    if not script.exists():
        print(f"browser harness missing: {script}", file=sys.stderr)
        return 2
    command = ["node", str(script), "--workdir", args.workdir]
    if args.chromium:
        command += ["--chromium", args.chromium]
    completed = subprocess.run(command, cwd=browser_dir)
    return completed.returncode


def _cmd_list_models(args: argparse.Namespace) -> int:
    _print_json(available_models())
    return 0


def _cmd_list_gated(args: argparse.Namespace) -> int:
    _print_json(GATED_DATASETS)
    return 0


def _cmd_separation_controls(args: argparse.Namespace) -> int:
    from .separation_controls import run_controls

    report = run_controls(raise_on_failure=args.check)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(f"wrote {output}", file=sys.stderr)
    else:
        _print_json(report)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="drum-bench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate-manifest", help="validate a dataset manifest")
    validate.add_argument("--manifest", required=True)
    validate.add_argument("--root", default=None)
    validate.add_argument("--split", default=None, choices=["development", "validation", "held-out"])
    validate.add_argument("--verify-files", action="store_true")
    validate.set_defaults(func=_cmd_validate_manifest)

    splits = sub.add_parser("splits", help="check recording-level splits and leakage")
    splits.add_argument("--manifest", required=True)
    splits.add_argument("--root", default=None)
    splits.add_argument("--hash-files", action="store_true")
    splits.add_argument("--output-dir", default=None)
    splits.set_defaults(func=_cmd_splits)

    run = sub.add_parser("run", help="run a benchmark split")
    run.add_argument("--manifest", required=True)
    run.add_argument("--root", default=None)
    run.add_argument("--split", default="development", choices=["development", "validation", "held-out"])
    run.add_argument("--separator", default="reference-identity")
    run.add_argument("--transcriber", default="reference-spectral-flux")
    run.add_argument("--tolerance", type=float, default=DEFAULT_ONSET_TOLERANCE)
    run.add_argument("--output-dir", default=None)
    run.add_argument("--allow-heldout", action="store_true")
    run.add_argument("--heldout-reason", default=None)
    run.set_defaults(func=_cmd_run)

    compare = sub.add_parser("compare", help="compare a result against a committed baseline")
    compare.add_argument("--baseline", required=True)
    compare.add_argument("--result", required=True)
    compare.add_argument("--key", default=None)
    compare.set_defaults(func=_cmd_compare)

    fixture = sub.add_parser("make-fixture", help="create a deterministic synthetic fixture")
    fixture.add_argument("--root", required=True)
    fixture.add_argument("--sample-rate", type=int, default=22050)
    fixture.add_argument("--duration", type=float, default=2.0)
    fixture.set_defaults(func=_cmd_fixture)

    browser = sub.add_parser("browser-self-test", help="run the onnxruntime-web self-test")
    browser.add_argument("--workdir", default=None)
    browser.add_argument("--chromium", default=None)
    browser.set_defaults(func=_cmd_browser_self_test)

    models = sub.add_parser("list-models", help="list registered models")
    models.set_defaults(func=_cmd_list_models)

    gated = sub.add_parser("list-gated", help="list gated datasets")
    gated.set_defaults(func=_cmd_list_gated)

    controls = sub.add_parser(
        "separation-controls",
        help="score the deterministic additive-mix ground-truth controls",
    )
    controls.add_argument("--output", default=None)
    controls.add_argument(
        "--check", action="store_true", help="exit 1 when a control assertion fails"
    )
    controls.set_defaults(func=_cmd_separation_controls)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, PermissionError, LookupError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
