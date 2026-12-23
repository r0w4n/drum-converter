#!/usr/bin/env python3
"""Compare velocity estimators and prepare a blinded dynamics trial.

The default run exercises the whole contract offline on a deterministic
fixture: fixed velocity 100, a calibrated energy heuristic and a learned
per-instrument estimator are scored on oracle, matched and common-support
views, the four requested robustness checks are reported, and level-matched
blind audition pairs are generated with a separate key.  Fixture numbers are
*contract evidence*, never dataset evidence.

Pass ``--cache`` (a feature cache written by ``run_baseline.py``) to score real
recordings instead.  GMD/E-GMD grouping uses ``--metadata`` when available and
the real matched view stays unmeasured without ADTOF events.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from dynamics import (  # noqa: E402
    ESTIMATORS,
    class_agreement,
    common_support,
    evidence_class,
    group_summary,
    make_audition,
    missing_hits,
    performance_groups,
    score_view,
    snapshot_matched_baseline,
    soft_drop,
    swap_truth,
)


# ------------------------------------------------------------------- fixtures


def fixture_table(n: int = 240, seed: int = 0) -> dict:
    """Deterministic table with a fixed transcription and three estimators.

    The predictions are hand-shaped to exercise the metrics, not to claim any
    model quality: fixed 100 is constant, the energy heuristic tracks truth
    loosely and the learned estimator tracks it closely, and both non-constant
    estimators have deliberate gaps.
    """

    rng = np.random.default_rng(seed)
    instruments = rng.choice(
        ["kick", "snare", "hihat", "tom", "ride", "crash"], size=n
    ).astype(object)
    centre = {"kick": 105, "snare": 88, "hihat": 62, "tom": 80, "ride": 72, "crash": 92}
    truth = np.clip(
        np.array([centre[instrument] for instrument in instruments])
        + rng.normal(0, 18, n),
        1,
        127,
    )
    # Ghost notes: a few deliberately soft snare hits.
    ghost = np.arange(0, n, 17)
    truth[ghost] = 20
    fixed = np.full(n, 100.0)
    energy = np.clip(0.82 * truth + 14.0 + rng.normal(0, 4, n), 1, 127)
    learned = np.clip(0.95 * truth + 2.0 + rng.normal(0, 3, n), 1, 127)
    energy_gap = np.arange(5, n, 23)
    learned_gap = np.arange(9, n, 31)
    energy[energy_gap] = np.nan
    learned[learned_gap] = np.nan
    # Fixed transcription: the same labels feed every velocity estimator.
    predicted_instruments = instruments.copy()
    confused = np.arange(4, n, 13)
    predicted_instruments[confused] = rng.choice(
        ["kick", "snare", "hihat", "tom", "ride", "crash"], size=len(confused)
    )
    # Detector view: loud onsets are more likely to be matched.
    probability = np.clip(truth / truth.max(), 0.2, 1.0)
    matched_mask = rng.random(n) < probability
    return {
        "truth": truth,
        "instruments": instruments,
        "predicted_instruments": predicted_instruments,
        "predictions": {
            "fixed_100": fixed,
            "calibrated_energy": energy,
            "learned_per_instrument": learned,
        },
        "matched_mask": matched_mask,
    }


def _predictions(table: dict) -> dict:
    return table["predictions"]


def _predicted_instruments(table: dict) -> dict:
    return {name: table["predicted_instruments"] for name in table["predictions"]}


def metadata_items(path: Path) -> list[dict]:
    """Recording rows with a split from a pinned selection or metadata file.

    Groove selection files carry a per-session split map; an explicit
    ``velocity_split`` or ``split`` wins. ``performance_id`` is kept when the
    metadata provides it so GMD and E-GMD performances can share a group.
    """

    payload = json.loads(Path(path).read_text())
    rows = payload.get("recordings", []) if isinstance(payload, dict) else payload
    split_by_session = payload.get("session_split", {}) if isinstance(payload, dict) else {}
    items = []
    for row in rows:
        session = row.get("session")
        split = (
            row.get("velocity_split")
            or row.get("split")
            or split_by_session.get(session)
            or "unknown"
        )
        items.append(
            {
                "recording": row.get("id") or row.get("recording"),
                "session": session,
                "performance_id": row.get("performance_id"),
                "dataset": row.get("dataset", "GMD"),
                "split": split,
            }
        )
    return items


def fixture_views(table: dict) -> dict:
    truth = table["truth"]
    instruments = table["instruments"]
    predictions = _predictions(table)
    predicted = _predicted_instruments(table)
    oracle = score_view("oracle", truth, predictions, instruments, predicted)
    mask = table["matched_mask"]
    matched = score_view(
        "matched",
        truth[mask],
        {name: values[mask] for name, values in predictions.items()},
        instruments[mask],
        {name: values[mask] for name, values in predicted.items()},
    )
    support = common_support(predictions)
    common = score_view(
        "common_support",
        truth[support],
        {name: values[support] for name, values in predictions.items()},
        instruments[support],
        {name: values[support] for name, values in predicted.items()},
    )
    matched_count = int(mask.sum())
    detected_count = int(matched_count * 1.2)
    detector = {
        "truth": int(len(truth)),
        "matched": matched_count,
        "detected": detected_count,
        "false_positives": detected_count - matched_count,
        "misses": int(len(truth) - matched_count),
        "precision": matched_count / detected_count if detected_count else None,
        "recall": matched_count / len(truth) if len(truth) else None,
        "note": "simulated fixture detector; not a measured transcription result",
    }
    return {"oracle": oracle, "matched": matched, "common_support": common, "detector": detector}


def fixture_robustness(table: dict) -> dict:
    truth = table["truth"]
    instruments = table["instruments"]
    predictions = _predictions(table)
    learned = predictions["learned_per_instrument"]

    dropped = missing_hits(learned, np.arange(0, len(learned), 5))
    missing = score_view(
        "missing_hits",
        truth,
        {**predictions, "learned_per_instrument": dropped},
        instruments,
    )

    confused = instruments.copy()
    confused[np.arange(3, len(confused), 7)] = "tom"
    class_confusion = class_agreement(instruments, confused)

    # Swap dynamics between adjacent accent/ghost pairs: a loud hit becomes
    # soft and a soft one loud without moving any onset.
    order = np.argsort(truth)
    pairs = [
        (int(order[index]), int(order[-1 - index]))
        for index in range(min(20, len(order) // 2))
    ]
    swapped_truth = swap_truth(truth, pairs)

    def _mae(values: np.ndarray, target: np.ndarray):
        finite = np.isfinite(values)
        return float(np.mean(np.abs(values[finite] - target[finite]))) if finite.any() else None

    swapped = {
        name: {
            "mae_original": _mae(values, truth),
            "mae_swapped_truth": _mae(values, swapped_truth),
        }
        for name, values in predictions.items()
    }

    drop = soft_drop(truth, predictions["fixed_100"], threshold=40.0)
    return {
        "missing_hits": missing,
        "class_confusion": class_confusion,
        "swapped_dynamics": {
            "pairs": len(pairs),
            "estimators": swapped,
        },
        "soft_drop_predictor": {"estimator": "fixed_100", **drop},
    }


# ------------------------------------------------------------- optional cache


def _run_cache(cache: Path, metadata: Path | None, seed: int) -> dict:
    """Score a real feature cache.  Matched evidence needs ADTOF events."""

    from run_baseline import fit_heuristic, fit_learned

    payload = json.loads(cache.read_text())
    table = {
        "X": np.asarray(payload["X"], dtype=np.float64),
        "y": np.asarray(payload["y"], dtype=np.int64),
        "instrument": np.asarray(payload["instrument"]),
        "split": np.asarray(payload["split"]),
        "dataset": np.asarray(payload["dataset"]),
        "recording": np.asarray(payload["recording"]),
        "onset": np.asarray(payload.get("onset", [np.nan] * len(payload["y"])), dtype=np.float64),
        "feature_names": tuple(payload["feature_names"]),
    }
    instruments = sorted(set(table["instrument"]))
    calibration, _ = fit_heuristic(table, instruments)
    learned = fit_learned(table, instruments, seed, per_instrument=True)
    held = table["split"] == "held-out"
    # The heuristic predictor is fit on development rows and applied to held-out.
    from velocity_features import FEATURE_NAMES

    peak_index = FEATURE_NAMES.index("peak_db")
    heuristic = np.empty(int(held.sum()))
    for row, (peak, name) in enumerate(
        zip(table["X"][held, peak_index], table["instrument"][held])
    ):
        slope, intercept = calibration.get(name, (0.0, 100.0))
        heuristic[row] = slope * peak + intercept
    heuristic = np.clip(heuristic, 1, 127)
    mask = np.ones(int(held.sum()), dtype=bool)
    predictions = {
        "fixed_100": np.full(int(held.sum()), 100.0),
        "calibrated_energy": heuristic,
        "learned_per_instrument": learned["predict"](table, held),
    }
    truth = table["y"][held].astype(np.float64)
    labels = table["instrument"][held]
    view = score_view("oracle_held_out", truth, predictions, labels)
    recordings = [{"recording": str(name)} for name in sorted(set(table["recording"][held]))]
    by_recording = {}
    if metadata:
        for item in metadata_items(metadata):
            if item.get("recording"):
                by_recording[str(item["recording"])] = item
    groups = performance_groups(
        [by_recording.get(item["recording"], item) for item in recordings]
    )
    return {
        "cache": str(cache),
        "cache_note": "generated by run_baseline.py --cache-only from the pinned Groove subset; the cache is not committed",
        "metadata": str(metadata) if metadata else None,
        "held_out_onsets": int(held.sum()),
        "split_counts": {
            split: int((table["split"] == split).sum())
            for split in ("development", "validation", "held-out")
        },
        "instruments": instruments,
        "views": {"oracle": view},
        "matched": {
            "status": "unmeasured",
            "reason": "no ADTOF events were supplied; matched scoring lives in run_matched.py",
        },
        "grouping": {
            "evidence_kind": "real-cache",
            "groups": sorted(set(groups)),
            "holds_out_separately": evidence_class("held-out"),
            "metadata_supplied": metadata is not None,
        },
    }


# ------------------------------------------------------------------- markdown


def _fmt(value) -> str:
    return "n/a" if value is None else f"{float(value):.2f}"


def _per_class_lines(view: dict) -> list[str]:
    classes = sorted(view["estimators"][ESTIMATORS[0]]["per_class"])
    lines = [
        "| Class | Onsets | "
        + " | ".join(f"{name} MAE (support/onsets)" for name in ESTIMATORS)
        + " |",
        "| --- | --- | " + " | ".join("---" for _ in ESTIMATORS) + " |",
    ]
    for name in classes:
        cells = []
        for estimator in ESTIMATORS:
            item = view["estimators"][estimator]["per_class"][name]
            cells.append(f"{_fmt(item['mae'])} ({item['support']}/{item['onsets']})")
        lines.append(
            f"| {name} | {view['estimators'][ESTIMATORS[0]]['per_class'][name]['onsets']} | "
            + " | ".join(cells)
            + " |"
        )
    return lines


def render_markdown(result: dict) -> str:
    views = result["views"]
    lines = [
        "# Velocity dynamics comparison and blind audition",
        "",
        f"Evidence kind: `{result['evidence_kind']}`. Real GMD/E-GMD evidence: "
        f"`{result['real_data_status']}`.",
        "",
        "## Oracle / matched / common support",
        "",
        "| View | Onsets | Common support | Estimator | Coverage | MAE | RMSE | Pearson r | Accent order |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for view_name in ("oracle", "matched", "common_support"):
        view = views[view_name]
        for name in ESTIMATORS:
            item = view["estimators"][name]
            lines.append(
                f"| {view_name} | {view['onsets']} | {view['common_support']} | {name} | "
                f"{_fmt(item['coverage'])} | {_fmt(item['mae_available'])} | "
                f"{_fmt(item['rmse_available'])} | {_fmt(item['pearson_available'])} | "
                f"{_fmt(item['accent_ordering']['accuracy'])} |"
            )
    detector = views["detector"]
    oracle = views["oracle"]
    lines += [
        "",
        "## Per-class MAE (oracle view)",
        "",
    ]
    lines += _per_class_lines(oracle)
    lines += [
        "",
        "Per-class values for the matched and common-support views are in the JSON artifact.",
        "",
        f"Fixture detector: {detector['matched']} matched of {detector['detected']} detected "
        f"and {detector['truth']} truth onsets (precision {_fmt(detector['precision'])}, "
        f"recall {_fmt(detector['recall'])}; {detector['false_positives']} false positives, "
        f"{detector['misses']} misses). {detector['note']}.",
        "",
        "## Robustness checks",
        "",
        f"- Missing hits: coverage falls from "
        f"{_fmt(views['oracle']['estimators']['learned_per_instrument']['coverage'])} to "
        f"{_fmt(result['robustness']['missing_hits']['estimators']['learned_per_instrument']['coverage'])}, "
        f"common support {result['robustness']['missing_hits']['common_support']}.",
        f"- Class confusion: agreement {_fmt(result['robustness']['class_confusion']['agreement'])} "
        f"on {result['robustness']['class_confusion']['n']} onsets.",
        f"- Soft-drop predictor (fixed 100, threshold "
        f"{_fmt(result['robustness']['soft_drop_predictor']['threshold'])}): MAE "
        f"{_fmt(result['robustness']['soft_drop_predictor']['mae_all_available'])} -> "
        f"{_fmt(result['robustness']['soft_drop_predictor']['mae_kept'])} while coverage falls to "
        f"{_fmt(result['robustness']['soft_drop_predictor']['coverage'])}.",
        "",
        "| Estimator | MAE, original truth | MAE, swapped dynamics |",
        "| --- | --- | --- |",
    ]
    for name, item in result["robustness"]["swapped_dynamics"]["estimators"].items():
        lines.append(
            f"| {name} | {_fmt(item['mae_original'])} | {_fmt(item['mae_swapped_truth'])} |"
        )
    baseline = result.get("baseline_snapshot") or {}
    if baseline:
        lines += [
            "",
            "## Existing matched baseline",
            "",
            f"From `{baseline['source']}` on {baseline['matched_support']} matched onsets: "
            f"constant 100 MAE {_fmt(baseline['constant_matched_mae'])}, heuristic "
            f"{_fmt(baseline['heuristic_matched_mae'])}, shared learned "
            f"{_fmt(baseline['learned_shared_matched_mae'])}, per-instrument learned "
            f"{_fmt(baseline['learned_per_instrument_matched_mae'])} "
            f"(per-instrument minus constant {_fmt(baseline['learned_minus_constant'])}).",
        ]
    audition_payload = result.get("audition")
    if audition_payload:
        audition = audition_payload["manifest"]
        lines += [
            "",
            "## Blind audition",
            "",
            f"{audition['notes']} notes, {audition['sample_rate']} Hz, "
            f"{audition['runtime_seconds']:.3f} s to render, "
            f"{audition['total_bytes_estimate']} bytes estimated. "
            f"Instrument counts: "
            f"{', '.join(f'{name} {count}' for name, count in audition['instrument_counts'].items())}. "
            f"Audio committed: {audition['audio_committed']} (written to {audition['audio_location']}). "
            "Every pair is level-matched and has identical notes, samples and onsets; "
            "the key is stored separately from the audio.",
        ]
    real = result.get("real_cache")
    if real:
        real_view = real["views"]["oracle"]
        lines += [
            "",
            "## Real GMD cache (held-out)",
            "",
            f"From `{real['cache']}`: {real['held_out_onsets']} held-out onsets, "
            f"common support {real_view['common_support']}. Matched view: "
            f"`{real['matched']['status']}` ({real['matched']['reason']}).",
            "",
            "| Estimator | Coverage | MAE | RMSE | Pearson r | Accent order |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for name in ESTIMATORS:
            item = real_view["estimators"][name]
            lines.append(
                f"| {name} | {_fmt(item['coverage'])} | {_fmt(item['mae_available'])} | "
                f"{_fmt(item['rmse_available'])} | {_fmt(item['pearson_available'])} | "
                f"{_fmt(item['accent_ordering']['accuracy'])} |"
            )
        lines += ["", "Per-class MAE (held-out):", ""]
        lines += _per_class_lines(real_view)
        lines += [
            "",
            f"Grouping: {len(real['grouping']['groups'])} held-out recording groups.",
        ]
    grouping = result.get("grouping")
    if grouping:
        counts = ", ".join(
            f"{name} {count}"
            for name, count in sorted(grouping["group_counts_by_evidence"].items())
        )
        lines += [
            "",
            "## Performance grouping",
            "",
            f"From `{grouping['source']}`: {grouping['recordings']} recordings in "
            f"{grouping['groups']} session groups ({counts}). Mixed-split groups: "
            f"{len(grouping['mixed_split_groups'])}. Datasets: "
            f"{', '.join(grouping['datasets'])}; cross-dataset evidence "
            f"`{grouping['cross_dataset']['status']}` "
            f"({grouping['cross_dataset']['reason']}).",
        ]
    deployment = result.get("deployment_feasibility")
    if deployment:
        lines += [
            "",
            "## Deployment feasibility",
            "",
            f"- Static hosting of the audition set: {deployment['static_hosting']} "
            f"({deployment['audition_bytes_estimate']} estimated bytes).",
            f"- Browser playback: {deployment['browser_playback']}; latency: "
            f"{deployment['latency']}; peak memory: {deployment['peak_memory']}; "
            f"model size: {deployment['model_size']}.",
            f"- Needed before a real assessment: "
            f"{'; '.join(deployment['needed_for_a_real_assessment'])}.",
        ]
    lines += [
        "",
        "## Limitations",
        "",
    ]
    lines += [f"- {item}" for item in result["limitations"]]
    lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------------------ main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--cache", type=Path, help="real feature cache (optional)")
    parser.add_argument("--metadata", type=Path, help="recording metadata for grouping (optional)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fixture-size", type=int, default=240)
    parser.add_argument("--audition-dir", type=Path)
    parser.add_argument("--audition-key", type=Path)
    parser.add_argument(
        "--skip-audition", action="store_true", help="do not render audition WAVs"
    )
    args = parser.parse_args()

    table = fixture_table(n=args.fixture_size, seed=args.seed)
    views = fixture_views(table)
    robustness = fixture_robustness(table)

    audition_payload = None
    if not args.skip_audition:
        audition_dir = args.audition_dir or (
            Path(os.environ.get("RUNNER_TEMP", tempfile.gettempdir()))
            / "velocity-dynamics-audition"
        )
        audition = make_audition(seed=args.seed, output_dir=audition_dir)
        audition_payload = {"key": audition.key, "manifest": audition.manifest}
        if args.audition_key:
            args.audition_key.parent.mkdir(parents=True, exist_ok=True)
            args.audition_key.write_text(
                json.dumps(audition.key, indent=2, sort_keys=True) + "\n"
            )

    baseline_path = HERE / "results" / "velocity-adtof-matched.json"
    baseline = snapshot_matched_baseline(baseline_path) if baseline_path.is_file() else None
    if baseline is not None:
        baseline["source"] = "research/velocity/results/velocity-adtof-matched.json"

    grouping_path = args.metadata or (
        HERE / "results" / "groove-subset-expanded-selection.json"
    )
    grouping = None
    if grouping_path.is_file():
        items = metadata_items(grouping_path)
        grouping = group_summary(items)
        try:
            grouping["source"] = str(grouping_path.resolve().relative_to(REPO))
        except ValueError:
            grouping["source"] = str(grouping_path)
        grouping["datasets"] = sorted({item["dataset"] for item in items})
        grouping["cross_dataset"] = {
            "status": "measured" if len(grouping["datasets"]) > 1 else "unmeasured",
            "reason": (
                "both GMD and E-GMD metadata grouped"
                if len(grouping["datasets"]) > 1
                else "no E-GMD metadata is available in this checkout; only GMD sessions were grouped"
            ),
        }

    audition_bytes = (
        audition_payload["manifest"]["total_bytes_estimate"] if audition_payload else None
    )
    deployment = {
        "audition_bytes_estimate": audition_bytes,
        "static_hosting": (
            "feasible: the audition set is under 1 MB and fits static hosting"
            if audition_bytes is not None and audition_bytes < 1_000_000
            else "unmeasured"
        ),
        "browser_playback": "unmeasured",
        "latency": "unmeasured",
        "peak_memory": "unmeasured",
        "model_size": "unmeasured",
        "needed_for_a_real_assessment": [
            "browser decode and playback latency of the audition set",
            "peak memory while playing the audition set",
            "the production velocity model size and inference cost",
        ],
    }

    result = {
        "schema_version": 1,
        "evidence_kind": (
            "fixture-contract-plus-real-gmd-cache"
            if args.cache
            else "deterministic-contract-fixture"
        ),
        "real_data_status": "unmeasured",
        "target": "per-onset MIDI velocity 1-127; MIDI-derived truth only",
        "seed": args.seed,
        "fixture": {
            "onsets": int(len(table["truth"])),
            "estimators": list(ESTIMATORS),
            "note": "hand-shaped predictions exercise the metrics; they are not model evidence",
        },
        "views": views,
        "robustness": robustness,
        "baseline_snapshot": baseline,
        "audition": audition_payload,
        "grouping": grouping,
        "deployment_feasibility": deployment,
        "limitations": [
            "Fixture predictions are hand-shaped to exercise the metrics; no dataset or model quality is claimed.",
            (
                "A real GMD feature cache was scored, but the matched-onset view and E-GMD evidence remain unmeasured."
                if args.cache
                else "GMD/E-GMD audio, MIDI and E-GMD metadata were not available, so the real oracle, matched and common-support comparison is unmeasured."
            ),
            "MIDI velocity is the performer's or renderer's MIDI value, not measured acoustic force; nothing here infers acoustic truth from a mastered record.",
            "The audition WAVs are synthetic sample renderings, not recorded drums; listening evidence belongs outside PR acceptance.",
            "Browser playback, latency and memory of the audition set were not measured; only offline render bytes and runtime are reported.",
        ],
    }
    if args.cache:
        result["real_cache"] = _run_cache(args.cache, args.metadata, args.seed)
        result["real_data_status"] = "cache-scored (matched view still unmeasured)"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(result))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
