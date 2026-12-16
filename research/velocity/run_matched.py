#!/usr/bin/env python3
"""Score velocity estimators on ADTOF-detected onsets.

The primary velocity view uses ground-truth (oracle) onsets.  This script adds
the production-transcriber view: ADTOF ``Frame_RNN`` events are matched
one-to-one to held-out ground-truth onsets, features are extracted at the
*detected* onset times, and the same four estimators are scored:

1. constant 100;
2. the per-instrument calibrated peak-level heuristic;
3. the shared learned model;
4. the per-instrument learned model.

It reports per-instrument MAE/RMSE/Pearson with support, detector
precision/recall, onset-time error, instrument agreement, and an additive
attribution of the oracle-versus-matched MAE gap into detector selection,
onset timing and instrument labelling.

ADTOF events come from ``run_adtof_events.py`` (provenance in each file).  The
feature cache must be produced by the current ``run_baseline.py`` because the
attribution joins matched truth events back to oracle rows by onset.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "benchmark"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from drum_bench.midi import load_drum_midi  # noqa: E402

from matched import (  # noqa: E402
    collapse_instrument,
    decompose_mae,
    detector_counts,
    instrument_agreement,
    load_adtof_events,
    match_events,
    onset_error_stats,
)
from run_baseline import (  # noqa: E402
    CONSTANT_VELOCITY,
    MATCH_TOLERANCE_S,
    _summary_stats,
    aggregate_seed_runs,
    assign_groove_splits,
    build_feature_table,
    fit_heuristic,
    fit_learned,
    load_groove,
    score,
)
from velocity_features import (  # noqa: E402
    FEATURE_NAMES,
    build_recording_context,
    extract_onset_features,
    load_audio,
)

ESTIMATORS = ("constant", "heuristic", "learned_shared", "learned_per_instrument")


def _rows_to_table(rows: list[dict]) -> dict:
    return {
        "X": np.asarray([row["X"] for row in rows], dtype=np.float64).reshape(
            len(rows), len(FEATURE_NAMES)
        ),
        "y": np.asarray([row["y"] for row in rows], dtype=np.int64),
        "instrument": np.asarray([row["instrument"] for row in rows], dtype=object),
        "split": np.asarray([row["split"] for row in rows], dtype=object),
        "recording": np.asarray([row["recording"] for row in rows], dtype=object),
        "onset": np.asarray([row["onset"] for row in rows], dtype=np.float64),
        "detected_instrument": np.asarray(
            [row["detected_instrument"] for row in rows], dtype=object
        ),
        "onset_error_ms": np.asarray([row["onset_error_ms"] for row in rows], dtype=np.float64),
        "oracle_index": np.asarray([row["oracle_index"] for row in rows], dtype=np.int64),
    }


def _subset(table: dict, mask: np.ndarray) -> dict:
    return {
        key: (value if key == "feature_names" else value[mask])
        for key, value in table.items()
    }


def _score_table(target: dict, predictions: np.ndarray) -> dict:
    # ``score`` masks truth and instrument to the requested split, so the
    # predictions must be masked the same way. Passing a full-length array for
    # a table that also contains development/validation rows would pair masked
    # truth with the first N predictions and silently mis-score every
    # non-uniform estimator. Matched tables are entirely held-out, so this is a
    # no-op for them.
    mask = target["split"] == "held-out"
    return score(target, {"held-out": predictions[mask]}, "held-out")


def _aggregate_scores(scores: list[dict]) -> dict:
    """Mean and population std across seeds for one estimator's score set."""

    names = sorted({name for item in scores for name in item["per_instrument"]})
    per_instrument = {}
    for name in names:
        support = None
        metrics = {}
        for metric in ("mae", "rmse", "pearson"):
            values = []
            for item in scores:
                entry = item["per_instrument"].get(name)
                if entry and entry["support"]:
                    support = int(entry["support"])
                    if entry[metric] is not None:
                        values.append(entry[metric])
            metrics[metric] = _summary_stats(values)
        per_instrument[name] = {"support": support, **metrics}
    macro = {
        metric: _summary_stats([item["summary"].get(metric) for item in scores])
        for metric in ("mae", "rmse", "macro_pearson")
    }
    return {"macro": macro, "per_instrument": per_instrument}


def _heuristic_predictions(target: dict, calibration: dict) -> np.ndarray:
    peak_index = FEATURE_NAMES.index("peak_db")
    values = np.empty(len(target["y"]), dtype=np.float64)
    for row, (peak, instrument) in enumerate(zip(target["X"][:, peak_index], target["instrument"])):
        slope, intercept = calibration.get(instrument, (0.0, float(CONSTANT_VELOCITY)))
        values[row] = slope * peak + intercept
    return np.clip(values, 1, 127)


def _predict(target: dict, name: str, calibration: dict, learned: dict[str, dict]) -> np.ndarray:
    mask = np.ones(len(target["y"]), dtype=bool)
    if name == "constant":
        return np.full(len(target["y"]), float(CONSTANT_VELOCITY))
    if name == "heuristic":
        return _heuristic_predictions(target, calibration)
    if name == "learned_shared":
        return learned["shared"]["predict"](target, mask)
    if name == "learned_per_instrument":
        return learned["per_instrument"]["predict"](target, mask)
    raise ValueError(name)


def _class_counts(events) -> Counter:
    return Counter(collapse_instrument(event.instrument) for event in events)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groove-dir", type=Path, required=True)
    parser.add_argument("--groove-midi-root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--adtof-events-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--tolerance", type=float, default=MATCH_TOLERANCE_S)
    parser.add_argument("--limit-recordings", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()

    recordings = load_groove(args.groove_dir, args.groove_midi_root)
    session_map = assign_groove_splits(recordings)
    table = build_feature_table(recordings, args.cache)
    if len(table["onset"]) != len(table["y"]) or np.isnan(table["onset"]).any():
        raise SystemExit(
            "the feature cache has no onset column; regenerate it with the current "
            "run_baseline.py before the matched ADTOF view"
        )
    instruments = sorted(set(table["instrument"]))
    calibration, _ = fit_heuristic(table, instruments)

    learned: dict[str, dict] = {}
    learned_runs: dict[str, list[dict]] = {"shared": [], "per_instrument": []}
    for seed in args.seeds:
        shared = fit_learned(table, instruments, seed, per_instrument=False)
        per = fit_learned(table, instruments, seed, per_instrument=True)
        learned[f"shared_seed{seed}"] = shared
        learned[f"per_instrument_seed{seed}"] = per
        learned_runs["shared"].append(
            {"seed": seed, "held_out": score(table, shared["predictions"], "held-out")}
        )
        learned_runs["per_instrument"].append(
            {"seed": seed, "held_out": score(table, per["predictions"], "held-out")}
        )
    seed_zero = {
        "shared": learned["shared_seed0"],
        "per_instrument": learned["per_instrument_seed0"],
    }

    # Oracle row lookup: (recording, rounded onset, instrument) -> table row.
    oracle_index: dict[tuple[str, float, str], int] = {}
    for row in range(len(table["y"])):
        key = (str(table["recording"][row]), round(float(table["onset"][row]), 6), str(table["instrument"][row]))
        oracle_index.setdefault(key, row)

    matched_rows: list[dict] = []
    matched_detected_rows: list[dict] = []
    detector_truth = detector_detected = detector_matched = 0
    per_recording = []
    skipped_no_oracle = skipped_nan = 0
    all_pairs: list[tuple[int, int]] = []
    all_detected = []
    all_truth = []

    held_out = [item for item in recordings if item["split"] == "held-out"]
    if args.limit_recordings is not None:
        held_out = held_out[: args.limit_recordings]
    for item in held_out:
        events_path = args.adtof_events_dir / (item["recording"].replace("/", "__") + ".json")
        if not events_path.is_file():
            print(f"missing ADTOF events for {item['recording']}: {events_path}", flush=True)
            continue
        detected = load_adtof_events(events_path)
        audio, sr = load_audio(str(item["audio_path"]))
        notes = load_drum_midi(item["midi_path"], velocity=True)
        truth = [event for event in notes.events if event.velocity is not None]
        pairs = match_events(detected, truth, args.tolerance)
        context = build_recording_context(audio, sr, [(event.onset, event.instrument) for event in truth])
        detector_truth += len(truth)
        detector_detected += len(detected)
        detector_matched += len(pairs)
        all_pairs.extend((len(all_detected) + di, len(all_truth) + ti) for di, ti in pairs)
        all_detected.extend(detected)
        all_truth.extend(truth)
        used = 0
        for detected_index, truth_index in pairs:
            event = truth[truth_index]
            key = (item["recording"], round(float(event.onset), 6), str(event.instrument))
            oracle_row = oracle_index.get(key)
            if oracle_row is None:
                skipped_no_oracle += 1
                continue
            features_truth = extract_onset_features(
                audio, sr, detected[detected_index].onset, event.instrument, context
            )
            features_detected = extract_onset_features(
                audio, sr, detected[detected_index].onset, detected[detected_index].instrument, context
            )
            if np.isnan(features_truth.values).any() or np.isnan(features_detected.values).any():
                skipped_nan += 1
                continue
            row = {
                "X": features_truth.values,
                "y": int(event.velocity),
                "instrument": event.instrument,
                "split": "held-out",
                "recording": item["recording"],
                "onset": detected[detected_index].onset,
                "detected_instrument": detected[detected_index].instrument,
                "onset_error_ms": (detected[detected_index].onset - event.onset) * 1000.0,
                "oracle_index": oracle_row,
            }
            matched_rows.append(row)
            matched_detected_rows.append(dict(row, X=features_detected.values))
            used += 1
        per_recording.append(
            {
                "recording": item["recording"],
                "detected": len(detected),
                "truth": len(truth),
                "matched": len(pairs),
                "scored": used,
            }
        )

    if not matched_rows:
        raise SystemExit("no matched onsets could be scored; see the missing-event messages")
    matched = _rows_to_table(matched_rows)
    matched_detected = _rows_to_table(matched_detected_rows)
    indices = matched["oracle_index"].astype(np.int64)
    oracle_matched = _subset(table, np.isin(np.arange(len(table["y"])), indices))

    detector = detector_counts(all_pairs, detector_detected, detector_truth)
    detector["onset_error"] = onset_error_stats(all_pairs, all_detected, all_truth)
    detector["instrument_agreement"] = instrument_agreement(all_pairs, all_detected, all_truth)
    detector["per_recording"] = per_recording
    detector["skipped_no_oracle_row"] = skipped_no_oracle
    detector["skipped_nan_features"] = skipped_nan
    truth_classes = _class_counts(all_truth)
    detected_classes = _class_counts(all_detected)
    matched_truth_classes = _class_counts([all_truth[ti] for _, ti in all_pairs])
    matched_detected_classes = _class_counts([all_detected[di] for di, _ in all_pairs])
    detector["per_class"] = {
        name: {
            "truth": truth_classes[name],
            "detected": detected_classes[name],
            "matched_truth": matched_truth_classes[name],
            "matched_detected": matched_detected_classes[name],
            "precision": (
                matched_detected_classes[name] / detected_classes[name] if detected_classes[name] else None
            ),
            "recall": matched_truth_classes[name] / truth_classes[name] if truth_classes[name] else None,
        }
        for name in sorted(set(truth_classes) | set(detected_classes))
    }

    estimators: dict[str, dict] = {}
    for name in ESTIMATORS:
        if name.startswith("learned"):
            scope = "shared" if name == "learned_shared" else "per_instrument"
            seed_scores = {
                "oracle_all": [],
                "oracle_matched": [],
                "matched_truth_label": [],
                "matched_detected_label": [],
            }
            for seed in args.seeds:
                obj = learned[f"{scope}_seed{seed}"]
                seed_scores["oracle_all"].append(score(table, obj["predictions"], "held-out"))
                seed_scores["oracle_matched"].append(_score_table(oracle_matched, _predict(oracle_matched, name, calibration, {scope: obj})))
                seed_scores["matched_truth_label"].append(_score_table(matched, _predict(matched, name, calibration, {scope: obj})))
                seed_scores["matched_detected_label"].append(_score_table(matched_detected, _predict(matched_detected, name, calibration, {scope: obj})))
            payload = {
                "scope": scope,
                "seeds": args.seeds,
                "variance_estimator": "population variance (ddof=0) across seeds",
                **{
                    key: {"aggregate": _aggregate_scores(values), "per_seed": values}
                    for key, values in seed_scores.items()
                },
            }
            mae = {key: values[0]["summary"]["mae"] for key, values in seed_scores.items()}
        else:
            predictions = {
                "oracle_all": _predict(table, name, calibration, {}),
                "oracle_matched": _predict(oracle_matched, name, calibration, {}),
                "matched_truth_label": _predict(matched, name, calibration, {}),
                "matched_detected_label": _predict(matched_detected, name, calibration, {}),
            }
            payload = {
                key: {"score": _score_table(table if key == "oracle_all" else (oracle_matched if key == "oracle_matched" else (matched if key == "matched_truth_label" else matched_detected)), value)}
                for key, value in predictions.items()
            }
            mae = {
                key: value["summary"]["mae"]
                for key, value in (
                    ("oracle_all", payload["oracle_all"]["score"]),
                    ("oracle_matched", payload["oracle_matched"]["score"]),
                    ("matched_truth_label", payload["matched_truth_label"]["score"]),
                    ("matched_detected_label", payload["matched_detected_label"]["score"]),
                )
            }
        payload["attribution"] = decompose_mae(
            mae["oracle_all"],
            mae["oracle_matched"],
            mae["matched_truth_label"],
            mae["matched_detected_label"],
        )
        payload["attribution"]["definition"] = (
            "oracle_all - matched_detected = (oracle_all - oracle_matched) "
            "+ (oracle_matched - matched_truth_label) "
            "+ (matched_truth_label - matched_detected)"
        )
        estimators[name] = payload

    # Error breakdown for seed 0: onset-error bucket and label agreement.
    per_estimator_abs = {}
    for name in ESTIMATORS:
        if name.startswith("learned"):
            scope = "shared" if name == "learned_shared" else "per_instrument"
            values = _predict(matched, name, calibration, {scope: learned[f"{scope}_seed0"]})
        else:
            values = _predict(matched, name, calibration, {})
        per_estimator_abs[name] = np.abs(values - matched["y"].astype(np.float64))
    buckets = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50)]
    onset_breakdown = {}
    for low, high in buckets:
        mask = (np.abs(matched["onset_error_ms"]) >= low) & (np.abs(matched["onset_error_ms"]) < high)
        onset_breakdown[f"{low}-{high} ms"] = {
            "support": int(mask.sum()),
            **{
                name: float(values[mask].mean()) if mask.any() else None
                for name, values in per_estimator_abs.items()
            },
        }
    agree = np.asarray(
        [
            collapse_instrument(detected) == collapse_instrument(truth)
            for detected, truth in zip(matched["detected_instrument"], matched["instrument"])
        ],
        dtype=bool,
    )
    agreement_breakdown = {
        "agree": {
            "support": int(agree.sum()),
            **{
                name: float(values[agree].mean()) if agree.any() else None
                for name, values in per_estimator_abs.items()
            },
        },
        "disagree": {
            "support": int((~agree).sum()),
            **{
                name: float(values[~agree].mean()) if (~agree).any() else None
                for name, values in per_estimator_abs.items()
            },
        },
    }

    index_path = args.adtof_events_dir / "index.json"
    provenance = json.loads(index_path.read_text())["transcriber"] if index_path.is_file() else {}
    result = {
        "schema_version": 1,
        "target": "per-onset MIDI velocity 1-127 on ADTOF-detected onsets",
        "split": "held-out",
        "tolerance_s": args.tolerance,
        "seeds": args.seeds,
        "transcriber": provenance,
        "transcriber_role": "production ADTOF Frame_RNN (CC BY-NC-SA 4.0, research use only)",
        "recordings": len(per_recording),
        "session_split": dict(sorted(session_map.items())),
        "detector": detector,
        "matched_support": int(len(matched["y"])),
        "estimators": estimators,
        "onset_error_breakdown_mae_seed0": onset_breakdown,
        "label_agreement_breakdown_mae_seed0": agreement_breakdown,
        "limitations": [
            "Groove MIDI velocity is the performer's MIDI velocity, not measured acoustic force.",
            "ADTOF has no velocity head; it supplies onset time and instrument class only, and the matched ground-truth event supplies the velocity target.",
            "ADTOF merges crash and ride into one CY+RD class; agreement is scored after collapsing truth ride/crash to cymbal, while velocity metrics keep the native six-class truth taxonomy.",
            "The matched subset is biased towards onsets ADTOF detects, and one-to-one greedy matching within the tolerance bounds onset-time error.",
            "Attribution is an arithmetic decomposition of support-weighted MAE, not a causal decomposition; components can share causes.",
            "ADTOF weights and Groove audio stay outside the checkout; no audio or weights are committed.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if args.markdown:
        args.markdown.write_text(render_markdown(result))
    print(
        f"matched {detector['matched']} of {detector['detected']} detected and "
        f"{detector['truth']} truth onsets; scored {result['matched_support']}"
    )
    print(f"wrote {args.output}")
    return 0


def _fmt(value) -> str:
    return "n/a" if value is None else f"{float(value):.2f}"


def _mean_std(stat: dict) -> str:
    if stat.get("mean") is None:
        return "n/a"
    return f"{stat['mean']:.2f} ± {stat['std']:.2f}"


def render_markdown(result: dict) -> str:
    detector = result["detector"]
    transcriber = result["transcriber"]
    lines = [
        "# Velocity estimation on ADTOF-detected onsets",
        "",
        f"Production transcriber: `{transcriber.get('model_id', 'unknown')}` "
        f"(commit `{transcriber.get('commit')}`). Split: {result['split']}, "
        f"matching tolerance {result['tolerance_s'] * 1000:.0f} ms, seeds {result['seeds']}.",
        "",
        f"Detector: {detector['matched']} matched of {detector['detected']} detected and "
        f"{detector['truth']} truth onsets (precision {_fmt(detector['precision'])}, "
        f"recall {_fmt(detector['recall'])}, F1 {_fmt(detector['f1'])}). "
        f"Onset error: mean abs {_fmt(detector['onset_error']['mean_abs_ms'])} ms, "
        f"signed {_fmt(detector['onset_error']['mean_signed_ms'])} ms, "
        f"p90 abs {_fmt(detector['onset_error']['p90_abs_ms'])} ms. "
        f"Instrument agreement {_fmt(detector['instrument_agreement']['agreement'])} "
        f"after collapsing ride/crash to cymbal.",
        "",
        "## Oracle versus matched",
        "",
        "| Estimator | Oracle MAE | Matched, truth label MAE | Matched, ADTOF label MAE | Selection | Timing | Labelling | Residual |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in ESTIMATORS:
        attribution = result["estimators"][name]["attribution"]
        lines.append(
            f"| {name} | {_fmt(attribution['oracle_all'])} | "
            f"{_fmt(attribution['matched_oracle_label'])} | "
            f"{_fmt(attribution['matched_detected_label'])} | "
            f"{_fmt(attribution['detector_selection'])} | "
            f"{_fmt(attribution['onset_timing'])} | "
            f"{_fmt(attribution['instrument_labelling'])} | "
            f"{_fmt(attribution['residual'])} |"
        )
    lines += ["", "## Per-instrument matched metrics (ADTOF label, seed 0)", ""]
    lines += [
        "| Estimator | Instrument | Support | MAE | RMSE | Pearson r |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name in ESTIMATORS:
        payload = result["estimators"][name]
        per = (
            payload["matched_detected_label"]["aggregate"]["per_instrument"]
            if name.startswith("learned")
            else payload["matched_detected_label"]["score"]["per_instrument"]
        )
        for instrument, metrics in sorted(per.items()):
            if not metrics["support"]:
                continue
            if name.startswith("learned"):
                mae = _mean_std(metrics["mae"])
                rmse = _mean_std(metrics["rmse"])
                pearson = _mean_std(metrics["pearson"])
            else:
                mae = _fmt(metrics["mae"])
                rmse = _fmt(metrics["rmse"])
                pearson = _fmt(metrics["pearson"])
            lines.append(f"| {name} | {instrument} | {metrics['support']} | {mae} | {rmse} | {pearson} |")
    lines += ["", "## Detector by class", "", "| Class | Truth | Detected | Matched truth | Matched detected | Precision | Recall |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, item in detector["per_class"].items():
        lines.append(
            f"| {name} | {item['truth']} | {item['detected']} | {item['matched_truth']} | "
            f"{item['matched_detected']} | {_fmt(item['precision'])} | {_fmt(item['recall'])} |"
        )
    lines += ["", "## MAE by onset-error bucket (seed 0)", "", "| Bucket | Support | " + " | ".join(ESTIMATORS) + " |", "| --- | --- | " + " | ".join("---" for _ in ESTIMATORS) + " |"]
    for bucket, values in result["onset_error_breakdown_mae_seed0"].items():
        lines.append(
            f"| {bucket} | {values['support']} | "
            + " | ".join(_fmt(values[name]) for name in ESTIMATORS)
            + " |"
        )
    lines += ["", "## MAE by instrument agreement (seed 0)", "", "| Group | Support | " + " | ".join(ESTIMATORS) + " |", "| --- | --- | " + " | ".join("---" for _ in ESTIMATORS) + " |"]
    for group, values in result["label_agreement_breakdown_mae_seed0"].items():
        lines.append(
            f"| {group} | {values['support']} | "
            + " | ".join(_fmt(values[name]) for name in ESTIMATORS)
            + " |"
        )
    lines += ["", "## Limitations", ""] + [f"- {item}" for item in result["limitations"]] + [""]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
