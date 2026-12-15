"""Velocity-estimation baseline: constant, calibrated heuristic and learned model.

Runs per dataset with recording-level development/validation/held-out splits:

* **BabySlakh** (CC BY 4.0): 16 kHz drum stems plus aligned MIDI. The audio is
  synthesised from MIDI, so velocity is MIDI-derived and partly a rendering
  artefact.
* **Groove MIDI** (CC BY 4.0): solo acoustic drum performances with human MIDI.
  Velocity is the performer's MIDI velocity, not a measured acoustic force.

The target is per-onset MIDI velocity (1-127) for the canonical benchmark
instruments. Three estimators are compared per instrument:

1. constant velocity 100 (reference);
2. a per-instrument linear calibration of onset peak level fitted on development
   data only;
3. a small feature-based regressor (ridge / gradient boosting) trained on
   development data and selected on validation data.

Onsets are scored two ways: on oracle MIDI onsets (the primary view) and, as a
secondary view, on onsets detected by the benchmark's non-production
``reference-spectral-flux`` transcriber. The transcriber emits instrument labels
but no velocity, so each estimator's velocity is compared with the MIDI velocity
of the matched reference onset.

Held-out data is scored once with the selected model; it is never used to fit or
choose anything. Feature extraction, metrics and the exact commands are in the
companion record under ``docs/research/records/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "benchmark"))

from drum_bench.audio import Audio  # noqa: E402
from drum_bench.events import DrumEvent  # noqa: E402
from drum_bench.metrics import DEFAULT_ONSET_TOLERANCE, _match_events  # noqa: E402
from drum_bench.midi import load_drum_midi  # noqa: E402
from drum_bench.models import load_transcription  # noqa: E402

from velocity_features import (  # noqa: E402
    FEATURE_NAMES,
    build_recording_context,
    extract_onset_features,
    load_audio,
)
from velocity_metrics import evaluate_predictions  # noqa: E402

CONSTANT_VELOCITY = 100
MIN_CALIBRATION_SAMPLES = 8
SPLITS = ("development", "validation", "held-out")
TRANSCRIBER_ID = "reference-spectral-flux"


# --------------------------------------------------------------------------- data


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_babyslakh(root: Path, manifest_path: Path) -> list[dict]:
    manifest = json.loads(manifest_path.read_text())
    recordings = []
    for track in manifest["tracks"]:
        files = track["files"]
        if "drums" not in files or "midi" not in files:
            continue
        audio_path = root / files["drums"]
        midi_path = root / files["midi"]
        if not audio_path.is_file() or not midi_path.is_file():
            continue
        recordings.append(
            {
                "dataset": "BabySlakh",
                "id": track["id"],
                "recording": track["recording"],
                "session": track["recording"],
                "split": track["split"],
                "official_split": track.get("official_split"),
                "audio_path": audio_path,
                "midi_path": midi_path,
                "domain": "synthetic",
            }
        )
    return recordings


def load_groove(directory: Path, midi_root: Path) -> list[dict]:
    selection = json.loads((directory / "selection.json").read_text())
    recordings = []
    for item in selection["recordings"]:
        audio_path = directory / Path(item["audio_filename"]).name
        midi_path = midi_root / item["midi_filename"]
        if not audio_path.is_file() or not midi_path.is_file():
            continue
        recordings.append(
            {
                "dataset": "Groove MIDI",
                "id": item["id"],
                "recording": item["id"],
                "session": item["session"],
                "split": None,  # assigned below
                "official_split": item["official_split"],
                "audio_path": audio_path,
                "midi_path": midi_path,
                "domain": "acoustic",
            }
        )
    return recordings


def assign_groove_splits(recordings: list[dict]) -> dict[str, str]:
    """Assign whole sessions to splits so no session leaks across splits."""

    sessions = sorted({item["session"] for item in recordings})
    mapping: dict[str, str] = {}
    for index, session in enumerate(sessions):
        remainder = index % 5
        mapping[session] = "development" if remainder < 3 else ("validation" if remainder == 3 else "held-out")
    for item in recordings:
        item["split"] = mapping[item["session"]]
    return mapping


# ----------------------------------------------------------------------- features


def reference_events(midi_path: Path) -> list[DrumEvent]:
    """MIDI reference events that carry velocity truth."""

    notes = load_drum_midi(midi_path, velocity=True)
    return [event for event in notes.events if event.velocity is not None]


def match_detected_events(
    detected: list[DrumEvent],
    reference: list[DrumEvent],
    tolerance: float = DEFAULT_ONSET_TOLERANCE,
) -> list[tuple[DrumEvent, DrumEvent]]:
    """One-to-one ``(detected, reference)`` pairs that carry MIDI velocity.

    Uses the benchmark's own greedy per-instrument matching so the secondary
    matched-onset view is consistent with the transcription metrics.
    """

    matches, _false_positives, _misses = _match_events(detected, reference, tolerance)
    return [(pred, ref) for pred, ref in matches if ref.velocity is not None]


def _feature_rows(
    audio: np.ndarray, sr: int, events: list[DrumEvent], context
) -> list[tuple[str, np.ndarray, int]]:
    rows = []
    for event in events:
        features = extract_onset_features(audio, sr, event.onset, event.instrument, context)
        if np.isnan(features.values).any():
            continue
        rows.append((event.instrument, features.values, int(event.velocity)))
    return rows


def extract_recording(item: dict, transcriber=None):
    """Return oracle rows, matched-onset rows and matching diagnostics.

    The matched rows use the detected onset time and instrument label, so they
    represent what a real transcription front end would hand to a velocity
    estimator. Velocity truth still comes from the matched MIDI reference event.
    """

    audio, sr = load_audio(str(item["audio_path"]))
    reference = reference_events(item["midi_path"])
    context = build_recording_context(audio, sr, [(event.onset, event.instrument) for event in reference])
    rows = _feature_rows(audio, sr, reference, context)

    matched_rows: list[tuple[str, np.ndarray, int]] = []
    diagnostics: dict[str, int] = {}
    if transcriber is not None:
        detected = transcriber.transcribe(Audio(audio, sr))
        pairs = match_detected_events(detected, reference)
        detected_context = build_recording_context(
            audio, sr, [(event.onset, event.instrument) for event in detected]
        )
        for pred, ref in pairs:
            features = extract_onset_features(audio, sr, pred.onset, pred.instrument, detected_context)
            if np.isnan(features.values).any():
                continue
            matched_rows.append((pred.instrument, features.values, int(ref.velocity)))
        diagnostics = {
            "reference_events": len(reference),
            "detected_events": len(detected),
            "matched_events": len(pairs),
            "matched_with_features": len(matched_rows),
        }
    return rows, matched_rows, diagnostics


def _table(rows: list[tuple[str, np.ndarray, int]]) -> dict:
    return {
        "X": np.asarray([row[1] for row in rows], dtype=np.float64).reshape(len(rows), len(FEATURE_NAMES)),
        "y": np.asarray([row[2] for row in rows], dtype=np.int64),
        "instrument": np.asarray([row[0] for row in rows], dtype=str),
        "feature_names": FEATURE_NAMES,
    }


def _table_payload(table: dict) -> dict:
    return {
        "X": table["X"].tolist(),
        "y": table["y"].tolist(),
        "instrument": table["instrument"].tolist(),
        "split": table["split"].tolist(),
        "dataset": table["dataset"].tolist(),
        "recording": table["recording"].tolist(),
        "feature_names": list(FEATURE_NAMES),
    }


def _table_from_payload(payload: dict) -> dict:
    return {
        "X": np.asarray(payload["X"], dtype=np.float64),
        "y": np.asarray(payload["y"], dtype=np.int64),
        "instrument": np.asarray(payload["instrument"], dtype=str),
        "split": np.asarray(payload["split"], dtype=str),
        "dataset": np.asarray(payload["dataset"], dtype=str),
        "recording": np.asarray(payload["recording"], dtype=str),
        "feature_names": tuple(payload["feature_names"]),
    }


def build_feature_tables(
    recordings: list[dict], cache: Path | None, transcriber=None
) -> tuple[dict, dict, dict[str, dict[str, int]]]:
    """Build the oracle and matched-onset feature tables.

    The cache stores both tables. A legacy cache without the matched table is
    recomputed so the secondary view can never silently go missing.
    """

    if cache is not None and cache.is_file():
        payload = json.loads(cache.read_text())
        if "matched" in payload:
            return (
                _table_from_payload(payload),
                _table_from_payload(payload["matched"]),
                payload.get("matched_diagnostics", {}),
            )

    oracle_rows: list[tuple[str, np.ndarray, int]] = []
    matched_rows: list[tuple[str, np.ndarray, int]] = []
    splits, datasets, recs = [], [], []
    matched_splits, matched_datasets, matched_recs = [], [], []
    diagnostics: dict[str, dict[str, int]] = {}
    for item in recordings:
        rows, matched, item_diagnostics = extract_recording(item, transcriber)
        for row in rows:
            oracle_rows.append(row)
            splits.append(item["split"])
            datasets.append(item["dataset"])
            recs.append(item["recording"])
        for row in matched:
            matched_rows.append(row)
            matched_splits.append(item["split"])
            matched_datasets.append(item["dataset"])
            matched_recs.append(item["recording"])
        diagnostics[item["recording"]] = item_diagnostics
        suffix = f", matched {item_diagnostics.get('matched_with_features', 0)}" if transcriber else ""
        print(f"  {item['dataset']}/{item['id']}: {len(rows)} onsets{suffix}", flush=True)

    table = _table(oracle_rows)
    table.update({"split": np.asarray(splits, dtype=str), "dataset": np.asarray(datasets, dtype=str), "recording": np.asarray(recs, dtype=str)})
    matched_table = _table(matched_rows)
    matched_table.update(
        {
            "split": np.asarray(matched_splits, dtype=str),
            "dataset": np.asarray(matched_datasets, dtype=str),
            "recording": np.asarray(matched_recs, dtype=str),
        }
    )
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        payload = _table_payload(table)
        payload["matched"] = _table_payload(matched_table)
        payload["matched_diagnostics"] = diagnostics
        cache.write_text(json.dumps(payload))
    return table, matched_table, diagnostics


def _aggregate_diagnostics(
    diagnostics: dict[str, dict[str, int]], dataset: str, recordings: list[dict]
) -> dict[str, int]:
    totals: dict[str, int] = {}
    for recording in sorted({item["recording"] for item in recordings if item["dataset"] == dataset}):
        for key, value in diagnostics.get(recording, {}).items():
            totals[key] = totals.get(key, 0) + int(value)
    return totals


# ------------------------------------------------------------------------- models


def instrument_one_hot(instrument: np.ndarray, instruments: list[str]) -> np.ndarray:
    matrix = np.zeros((len(instrument), len(instruments)))
    index = {name: i for i, name in enumerate(instruments)}
    for row, name in enumerate(instrument):
        if name in index:  # a detector may emit an instrument absent from training
            matrix[row, index[name]] = 1.0
    return matrix


def predictions_by_split(table: dict, predict_on) -> dict[str, np.ndarray]:
    values = predict_on(table)
    return {split: values[table["split"] == split] for split in SPLITS}


def design_matrix(table: dict, mask: np.ndarray, instruments: list[str], mean=None, std=None):
    X = table["X"][mask]
    if mean is None:
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std == 0] = 1.0
    X = (X - mean) / std
    onehot = instrument_one_hot(table["instrument"][mask], instruments)
    return np.hstack([X, onehot]), mean, std


def fit_heuristic(table, instruments):
    """Per-instrument linear calibration of peak level, fitted on development."""

    dev = table["split"] == "development"
    peak_index = FEATURE_NAMES.index("peak_db")
    calibration = {}
    global_mean = float(table["y"][dev].mean()) if dev.any() else CONSTANT_VELOCITY
    for name in instruments:
        mask = dev & (table["instrument"] == name)
        if mask.sum() < MIN_CALIBRATION_SAMPLES:
            calibration[name] = (0.0, global_mean)
            continue
        x = table["X"][mask, peak_index]
        y = table["y"][mask].astype(np.float64)
        if np.std(x) < 1e-9:
            calibration[name] = (0.0, float(y.mean()))
            continue
        slope, intercept = np.polyfit(x, y, 1)
        calibration[name] = (float(slope), float(intercept))

    def predict_on(other):
        peak = other["X"][:, peak_index]
        pred = np.empty(len(peak))
        for i, (value, name) in enumerate(zip(peak, other["instrument"])):
            slope, intercept = calibration.get(name, (0.0, global_mean))
            pred[i] = slope * value + intercept
        return np.clip(pred, 1, 127)

    return calibration, predict_on


def fit_learned(table, instruments, seed: int):
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import Ridge

    dev = table["split"] == "development"
    val = table["split"] == "validation"
    X_dev, mean, std = design_matrix(table, dev, instruments)
    y_dev = table["y"][dev].astype(np.float64)
    X_val, _, _ = design_matrix(table, val, instruments, mean, std)
    y_val = table["y"][val].astype(np.float64)

    candidates = {
        "ridge": Ridge(alpha=1.0),
        "gbr": GradientBoostingRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed
        ),
    }
    results = {}
    best_name, best_mae = None, np.inf
    for name, model in candidates.items():
        model.fit(X_dev, y_dev)
        val_pred = np.clip(model.predict(X_val), 1, 127)
        mae = float(np.mean(np.abs(val_pred - y_val))) if len(y_val) else np.inf
        results[name] = {"model": model, "val_mae": mae}
        if mae < best_mae:
            best_name, best_mae = name, mae

    chosen = results[best_name]["model"]

    def predict_on(other):
        mask = np.ones(len(other["y"]), dtype=bool)
        X, _, _ = design_matrix(other, mask, instruments, mean, std)
        return np.clip(chosen.predict(X), 1, 127)

    return {
        "selected": best_name,
        "candidates": {name: value["val_mae"] for name, value in results.items()},
        "predict": predict_on,
        "mean": mean,
        "std": std,
    }


def score(table, predictions: dict[str, np.ndarray], split: str) -> dict:
    mask = table["split"] == split
    truth: dict[str, list[int]] = {}
    pred: dict[str, list[float]] = {}
    for instrument, velocity, value in zip(table["instrument"][mask], table["y"][mask], predictions[split]):
        truth.setdefault(instrument, []).append(int(velocity))
        pred.setdefault(instrument, []).append(float(value))
    return evaluate_predictions(truth, pred)


# -------------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--babyslakh-root", type=Path)
    parser.add_argument("--babyslakh-manifest", type=Path)
    parser.add_argument("--groove-dir", type=Path)
    parser.add_argument("--groove-midi-root", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--heldout-reason", default=None)
    args = parser.parse_args()

    recordings: list[dict] = []
    if args.babyslakh_root and args.babyslakh_manifest:
        recordings.extend(load_babyslakh(args.babyslakh_root, args.babyslakh_manifest))
    if args.groove_dir and args.groove_midi_root:
        groove = load_groove(args.groove_dir, args.groove_midi_root)
        session_map = assign_groove_splits(groove)
        recordings.extend(groove)
        print(f"Groove session -> split: {json.dumps(session_map, sort_keys=True)}")
    if not recordings:
        raise SystemExit("no recordings found; pass dataset paths")

    # Recording-level leakage check.
    by_recording: dict[str, set[str]] = {}
    for item in recordings:
        by_recording.setdefault(item["recording"], set()).add(item["split"])
    leaked = {rec: splits for rec, splits in by_recording.items() if len(splits) > 1}
    if leaked:
        raise SystemExit(f"recording leakage across splits: {leaked}")

    transcriber = load_transcription(TRANSCRIBER_ID)
    print(
        f"extracting features for {len(recordings)} recordings (matched onsets: {transcriber.model_id})",
        flush=True,
    )
    table, matched_table, matched_diagnostics = build_feature_tables(recordings, args.cache, transcriber)
    instruments = sorted(set(table["instrument"]))
    print(f"{len(table['y'])} onsets, instruments={instruments}", flush=True)
    print(f"{len(matched_table['y'])} matched-onset rows", flush=True)

    def constant_predict(other):
        return np.full(len(other["y"]), CONSTANT_VELOCITY, dtype=np.float64)

    per_dataset = {}
    for dataset in sorted(set(table["dataset"])):
        subset_mask = table["dataset"] == dataset
        subset = {key: value[subset_mask] if key != "feature_names" else value for key, value in table.items()}
        instruments_subset = sorted(set(subset["instrument"]))
        split_counts = {split: int((subset["split"] == split).sum()) for split in SPLITS}
        calibration, heuristic_predict = fit_heuristic(subset, instruments_subset)
        learned = fit_learned(subset, instruments_subset, args.seed)
        per_dataset[dataset] = {
            "onsets": int(subset_mask.sum()),
            "split_counts": split_counts,
            "recordings": sorted({rec for rec, ds in zip(table["recording"], table["dataset"]) if ds == dataset}),
            "constant": {
                "calibration": None,
                "validation_mae": score(subset, predictions_by_split(subset, constant_predict), "validation")["summary"]["mae"],
                "held_out": score(subset, predictions_by_split(subset, constant_predict), "held-out"),
            },
            "heuristic": {
                "calibration": calibration,
                "validation_mae": score(subset, predictions_by_split(subset, heuristic_predict), "validation")["summary"]["mae"],
                "held_out": score(subset, predictions_by_split(subset, heuristic_predict), "held-out"),
            },
            "learned": {
                "selected": learned["selected"],
                "candidate_validation_mae": learned["candidates"],
                "validation_mae": score(subset, predictions_by_split(subset, learned["predict"]), "validation")["summary"]["mae"],
                "held_out": score(subset, predictions_by_split(subset, learned["predict"]), "held-out"),
            },
        }

        matched_mask = matched_table["dataset"] == dataset
        matched_subset = {
            key: value[matched_mask] if key != "feature_names" else value for key, value in matched_table.items()
        }
        matched_payload = None
        if len(matched_subset["y"]):
            matched_payload = {
                "transcriber": transcriber.model_id,
                "estimator_fit": "oracle development onsets (not refitted on detected onsets)",
                "onsets": int(matched_mask.sum()),
                "split_counts": {split: int((matched_subset["split"] == split).sum()) for split in SPLITS},
                "diagnostics": _aggregate_diagnostics(matched_diagnostics, dataset, recordings),
                "constant": {
                    "validation_mae": score(matched_subset, predictions_by_split(matched_subset, constant_predict), "validation")["summary"]["mae"],
                    "held_out": score(matched_subset, predictions_by_split(matched_subset, constant_predict), "held-out"),
                },
                "heuristic": {
                    "validation_mae": score(matched_subset, predictions_by_split(matched_subset, heuristic_predict), "validation")["summary"]["mae"],
                    "held_out": score(matched_subset, predictions_by_split(matched_subset, heuristic_predict), "held-out"),
                },
                "learned": {
                    "selected": learned["selected"],
                    "validation_mae": score(matched_subset, predictions_by_split(matched_subset, learned["predict"]), "validation")["summary"]["mae"],
                    "held_out": score(matched_subset, predictions_by_split(matched_subset, learned["predict"]), "held-out"),
                },
            }
        per_dataset[dataset]["matched_onsets"] = matched_payload
        print(f"{dataset}: validation MAE constant={per_dataset[dataset]['constant']['validation_mae']:.3f} "
              f"heuristic={per_dataset[dataset]['heuristic']['validation_mae']:.3f} "
              f"learned({learned['selected']})={per_dataset[dataset]['learned']['validation_mae']:.3f}", flush=True)
        if matched_payload is not None:
            matched_held = matched_payload["learned"]["held_out"]["summary"]
            print(
                f"{dataset}: matched-onset held-out MAE constant={_fmt(matched_payload['constant']['held_out']['summary']['mae'])} "
                f"heuristic={_fmt(matched_payload['heuristic']['held_out']['summary']['mae'])} "
                f"learned={_fmt(matched_held['mae'])} (n={matched_held['support']})",
                flush=True,
            )

    result = {
        "schema_version": 2,
        "target": "per-onset MIDI velocity 1-127, per instrument",
        "velocity_source": "midi-derived (not acoustic dynamics)",
        "feature_names": list(FEATURE_NAMES),
        "instruments": instruments,
        "seed": args.seed,
        "matched_onsets": {
            "transcriber": transcriber.model_id,
            "onset_tolerance_seconds": DEFAULT_ONSET_TOLERANCE,
            "primary_view": "oracle MIDI onsets",
            "secondary_view": "onsets detected by the reference transcriber, matched one-to-one per instrument",
        },
        "datasets": per_dataset,
        "limitations": [
            "BabySlakh audio is synthesised from MIDI, so velocity is partly a rendering artefact.",
            "Groove MIDI velocity is the performer's MIDI velocity, not a measured acoustic force.",
            "Overlapping simultaneous hits share one audio window, so per-onset amplitude is ambiguous.",
            "The reference-spectral-flux transcriber emits no velocity and labels instruments with a crude "
            "band-energy heuristic (kick/snare/hihat only), so tom/ride/crash matches are rare and matched-onset "
            "support is biased toward kick, snare and hihat.",
            "Matched-onset velocity is estimated by the baseline estimators, fitted on oracle development onsets, "
            "from audio features at the detected onsets, then compared with the matched MIDI reference velocity.",
            "ADTOF was not run: its benchmark adapter requires the optional 'adtof' extra (not installed here) and "
            "external pretrained weights, which this bounded CPU workflow does not fetch.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    if args.markdown:
        args.markdown.write_text(render_markdown(result))
    print(f"wrote {args.output}")
    return 0


def render_markdown(result: dict) -> str:
    lines = [
        "# Velocity-estimation baseline",
        "",
        f"Target: {result['target']}. Velocity source: {result['velocity_source']}.",
        "",
    ]
    for dataset, payload in result["datasets"].items():
        lines += [
            f"## {dataset}",
            "",
            f"Onsets: {payload['onsets']}. Split counts: {payload['split_counts']}.",
            "",
            "| Estimator | Validation MAE | Held-out MAE | Held-out RMSE | Held-out macro r |",
            "| --- | --- | --- | --- | --- |",
        ]
        for name in ("constant", "heuristic", "learned"):
            held = payload[name]["held_out"]["summary"]
            label = name if name != "learned" else f"learned ({payload['learned']['selected']})"
            lines.append(
                f"| {label} | {_fmt(payload[name]['validation_mae'])} | {_fmt(held['mae'])} | "
                f"{_fmt(held['rmse'])} | {_fmt(held['macro_pearson'])} |"
            )
        lines += ["", "Per-instrument held-out MAE (support):", ""]
        for name in ("constant", "heuristic", "learned"):
            per = payload[name]["held_out"]["per_instrument"]
            cells = ", ".join(
                f"{instrument} {_fmt(metrics['mae'])} (n={metrics['support']})"
                for instrument, metrics in sorted(per.items())
                if metrics["support"]
            )
            lines.append(f"- **{name}**: {cells or 'no support'}")
        matched = payload.get("matched_onsets")
        if matched:
            lines += [
                "",
                f"Matched-onset secondary view ({matched['transcriber']}): "
                f"{matched['onsets']} onsets, split counts {matched['split_counts']}, "
                f"diagnostics {matched['diagnostics']}.",
                "",
                "| Estimator | Validation MAE | Held-out MAE | Held-out RMSE | Held-out macro r |",
                "| --- | --- | --- | --- | --- |",
            ]
            for name in ("constant", "heuristic", "learned"):
                held = matched[name]["held_out"]["summary"]
                label = name if name != "learned" else f"learned ({matched['learned']['selected']})"
                lines.append(
                    f"| {label} | {_fmt(matched[name]['validation_mae'])} | {_fmt(held['mae'])} | "
                    f"{_fmt(held['rmse'])} | {_fmt(held['macro_pearson'])} |"
                )
        lines.append("")
    lines += ["## Limitations", ""] + [f"- {item}" for item in result["limitations"]] + [""]
    return "\n".join(lines)


def _fmt(value) -> str:
    return "n/a" if value is None else f"{float(value):.2f}"


if __name__ == "__main__":
    raise SystemExit(main())
