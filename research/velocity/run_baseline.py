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

Held-out data is scored once with the selected model; it is never used to fit or
choose anything. A secondary view re-scores the fitted estimators on held-out
onsets detected by a benchmark transcription model, matched one-to-one to MIDI
events by onset time. Feature extraction, metrics and the exact commands are in
the companion record under ``docs/research/records/``.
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
from drum_bench.midi import load_drum_midi  # noqa: E402
from drum_bench.models import load_transcription  # noqa: E402

from onset_matching import match_events  # noqa: E402
from velocity_features import (  # noqa: E402
    FEATURE_NAMES,
    build_recording_context,
    extract_onset_features,
    load_audio,
)
from velocity_metrics import evaluate_predictions  # noqa: E402

CONSTANT_VELOCITY = 100
MIN_CALIBRATION_SAMPLES = 8
MATCH_TOLERANCE_SECONDS = 0.05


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


def extract_recording(item: dict) -> list[tuple[str, np.ndarray, int]]:
    """Return ``(instrument, feature_vector, velocity)`` for one recording."""

    audio, sr = load_audio(str(item["audio_path"]))
    notes = load_drum_midi(item["midi_path"], velocity=True)
    events = [event for event in notes.events if event.velocity is not None]
    context = build_recording_context(audio, sr, [(event.onset, event.instrument) for event in events])
    rows = []
    for event in events:
        features = extract_onset_features(audio, sr, event.onset, event.instrument, context)
        if np.isnan(features.values).any():
            continue
        rows.append((event.instrument, features.values, int(event.velocity)))
    return rows


def build_feature_table(recordings: list[dict], cache: Path | None) -> dict:
    if cache is not None and cache.is_file():
        payload = json.loads(cache.read_text())
        return {
            "X": np.asarray(payload["X"], dtype=np.float64),
            "y": np.asarray(payload["y"], dtype=np.int64),
            "instrument": np.asarray(payload["instrument"]),
            "split": np.asarray(payload["split"]),
            "dataset": np.asarray(payload["dataset"]),
            "recording": np.asarray(payload["recording"]),
            "feature_names": tuple(payload["feature_names"]),
        }

    xs, ys, instruments, splits, datasets, recs = [], [], [], [], [], []
    for item in recordings:
        rows = extract_recording(item)
        for instrument, vector, velocity in rows:
            xs.append(vector)
            ys.append(velocity)
            instruments.append(instrument)
            splits.append(item["split"])
            datasets.append(item["dataset"])
            recs.append(item["recording"])
        print(f"  {item['dataset']}/{item['id']}: {len(rows)} onsets", flush=True)
    table = {
        "X": np.asarray(xs, dtype=np.float64).reshape(len(xs), len(FEATURE_NAMES)),
        "y": np.asarray(ys, dtype=np.int64),
        "instrument": np.asarray(instruments),
        "split": np.asarray(splits),
        "dataset": np.asarray(datasets),
        "recording": np.asarray(recs),
        "feature_names": FEATURE_NAMES,
    }
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(
            json.dumps(
                {
                    "X": table["X"].tolist(),
                    "y": table["y"].tolist(),
                    "instrument": table["instrument"].tolist(),
                    "split": table["split"].tolist(),
                    "dataset": table["dataset"].tolist(),
                    "recording": table["recording"].tolist(),
                    "feature_names": list(FEATURE_NAMES),
                }
            )
        )
    return table


def build_matched_table(
    recordings: list[dict],
    transcriber_name: str,
    tolerance: float = MATCH_TOLERANCE_SECONDS,
) -> tuple[dict, list[dict]]:
    """Held-out onsets detected by a transcription model, with MIDI truth.

    Only held-out recordings are transcribed: the estimators are fitted on the
    oracle development data and applied unchanged, so this is a scoring view and
    never a fitting input. The instrument label attached to each matched onset is
    the ground-truth one; the transcriber's label is kept only as a diagnostic.
    """

    transcriber = load_transcription(transcriber_name)
    xs, ys, instruments, splits, datasets, recs = [], [], [], [], [], []
    diagnostics: list[dict] = []
    for item in recordings:
        if item["split"] != "held-out":
            continue
        audio, sr = load_audio(str(item["audio_path"]))
        notes = load_drum_midi(item["midi_path"], velocity=True)
        truth = [event for event in notes.events if event.velocity is not None]
        detected = transcriber.transcribe(Audio(audio[None, :], sr))
        match = match_events(detected, truth, tolerance)
        context = build_recording_context(audio, sr, [(event.onset, event.instrument) for event in truth])
        kept = 0
        for event, reference in match.pairs:
            features = extract_onset_features(audio, sr, event.onset, reference.instrument, context)
            if np.isnan(features.values).any():
                continue
            xs.append(features.values)
            ys.append(int(reference.velocity))
            instruments.append(reference.instrument)
            splits.append(item["split"])
            datasets.append(item["dataset"])
            recs.append(item["recording"])
            kept += 1
        entry = {"dataset": item["dataset"], "recording": item["recording"], "scored_onsets": kept}
        entry.update(match.summary())
        diagnostics.append(entry)
        print(
            f"  matched {item['dataset']}/{item['id']}: {kept}/{match.matched} pairs "
            f"({match.detected} detected, {match.truth} truth)",
            flush=True,
        )
    table = {
        "X": np.asarray(xs, dtype=np.float64).reshape(len(xs), len(FEATURE_NAMES)),
        "y": np.asarray(ys, dtype=np.int64),
        "instrument": np.asarray(instruments),
        "split": np.asarray(splits),
        "dataset": np.asarray(datasets),
        "recording": np.asarray(recs),
        "feature_names": FEATURE_NAMES,
    }
    return table, diagnostics


# ------------------------------------------------------------------------- models


def instrument_one_hot(instrument: np.ndarray, instruments: list[str]) -> np.ndarray:
    """One-hot instrument design; unknown labels get an all-zero row.

    The matched-onset view can contain a held-out instrument that never occurs in
    development. Such a row is still scored (the audio features remain valid) but
    contributes no instrument indicator, rather than crashing the run.
    """

    matrix = np.zeros((len(instrument), len(instruments)))
    index = {name: i for i, name in enumerate(instruments)}
    for row, name in enumerate(instrument):
        if name in index:
            matrix[row, index[name]] = 1.0
    return matrix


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

    return calibration, {
        "development": predict_heuristic(calibration, table, table["split"] == "development"),
        "validation": predict_heuristic(calibration, table, table["split"] == "validation"),
        "held-out": predict_heuristic(calibration, table, table["split"] == "held-out"),
    }


def predict_heuristic(calibration: dict, table: dict, mask: np.ndarray | None = None) -> np.ndarray:
    """Apply a fitted per-instrument calibration to any onset table."""

    if mask is None:
        mask = np.ones(len(table["y"]), dtype=bool)
    peak_index = FEATURE_NAMES.index("peak_db")
    peak = table["X"][mask, peak_index]
    pred = np.empty(len(peak))
    for i, (value, name) in enumerate(zip(peak, table["instrument"][mask])):
        slope, intercept = calibration.get(name, (0.0, CONSTANT_VELOCITY))
        pred[i] = slope * value + intercept
    return np.clip(pred, 1, 127)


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
    fitted = {
        "selected": best_name,
        "candidates": {name: value["val_mae"] for name, value in results.items()},
        "model": chosen,
        "instruments": instruments,
        "mean": mean,
        "std": std,
    }
    fitted["predictions"] = {
        "development": predict_learned(fitted, table, dev),
        "validation": predict_learned(fitted, table, val),
        "held-out": predict_learned(fitted, table, table["split"] == "held-out"),
    }
    return fitted


def predict_learned(fitted: dict, table: dict, mask: np.ndarray | None = None) -> np.ndarray:
    """Apply a fitted learned model to any onset table."""

    if mask is None:
        mask = np.ones(len(table["y"]), dtype=bool)
    X, _, _ = design_matrix(table, mask, fitted["instruments"], fitted["mean"], fitted["std"])
    return np.clip(fitted["model"].predict(X), 1, 127)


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
    parser.add_argument(
        "--matched-transcriber",
        default="reference-spectral-flux",
        help="benchmark transcription model for the matched-onset secondary view; 'none' disables it",
    )
    parser.add_argument("--matched-tolerance", type=float, default=MATCH_TOLERANCE_SECONDS)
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

    matched_table = None
    matched_diagnostics: list[dict] = []
    if args.matched_transcriber and args.matched_transcriber.lower() != "none":
        print(
            f"detecting held-out onsets with {args.matched_transcriber} for the matched-onset view",
            flush=True,
        )
        matched_table, matched_diagnostics = build_matched_table(
            recordings, args.matched_transcriber, args.matched_tolerance
        )

    print(f"extracting features for {len(recordings)} recordings", flush=True)
    table = build_feature_table(recordings, args.cache)
    instruments = sorted(set(table["instrument"]))
    print(f"{len(table['y'])} onsets, instruments={instruments}", flush=True)

    per_dataset = {}
    for dataset in sorted(set(table["dataset"])):
        subset_mask = table["dataset"] == dataset
        subset = {key: value[subset_mask] if key != "feature_names" else value for key, value in table.items()}
        instruments_subset = sorted(set(subset["instrument"]))
        split_counts = {
            split: int((subset["split"] == split).sum()) for split in ("development", "validation", "held-out")
        }
        constant = {
            "development": np.full(int((subset["split"] == "development").sum()), CONSTANT_VELOCITY),
            "validation": np.full(int((subset["split"] == "validation").sum()), CONSTANT_VELOCITY),
            "held-out": np.full(int((subset["split"] == "held-out").sum()), CONSTANT_VELOCITY),
        }
        calibration, heuristic = fit_heuristic(subset, instruments_subset)
        learned = fit_learned(subset, instruments_subset, args.seed)
        per_dataset[dataset] = {
            "onsets": int(subset_mask.sum()),
            "split_counts": split_counts,
            "recordings": sorted({rec for rec, ds in zip(table["recording"], table["dataset"]) if ds == dataset}),
            "constant": {
                "calibration": None,
                "validation_mae": score(subset, constant, "validation")["summary"]["mae"],
                "held_out": score(subset, constant, "held-out"),
            },
            "heuristic": {
                "calibration": calibration,
                "validation_mae": score(subset, heuristic, "validation")["summary"]["mae"],
                "held_out": score(subset, heuristic, "held-out"),
            },
            "learned": {
                "selected": learned["selected"],
                "candidate_validation_mae": learned["candidates"],
                "validation_mae": score(subset, learned["predictions"], "validation")["summary"]["mae"],
                "held_out": score(subset, learned["predictions"], "held-out"),
            },
        }
        if matched_table is not None:
            matched_mask = matched_table["dataset"] == dataset
            matched_subset = {
                key: value[matched_mask] if key != "feature_names" else value
                for key, value in matched_table.items()
            }
            dataset_diagnostics = [entry for entry in matched_diagnostics if entry["dataset"] == dataset]
            per_dataset[dataset]["matched_onsets"] = {
                "transcriber": args.matched_transcriber,
                "tolerance_s": args.matched_tolerance,
                "split": "held-out",
                "instrument_source": "ground truth (transcriber label is diagnostic only)",
                "onsets": int(matched_mask.sum()),
                "recordings": dataset_diagnostics,
            }
            if int(matched_mask.sum()):
                per_dataset[dataset]["matched_onsets"].update(
                    {
                        "constant": score(
                            matched_subset,
                            {"held-out": np.full(int(matched_mask.sum()), CONSTANT_VELOCITY)},
                            "held-out",
                        ),
                        "heuristic": score(
                            matched_subset,
                            {"held-out": predict_heuristic(calibration, matched_subset)},
                            "held-out",
                        ),
                        "learned": score(
                            matched_subset,
                            {"held-out": predict_learned(learned, matched_subset)},
                            "held-out",
                        ),
                    }
                )
            else:
                per_dataset[dataset]["matched_onsets"]["status"] = "no matched held-out onsets"
        print(f"{dataset}: validation MAE constant={per_dataset[dataset]['constant']['validation_mae']:.3f} "
              f"heuristic={per_dataset[dataset]['heuristic']['validation_mae']:.3f} "
              f"learned({learned['selected']})={per_dataset[dataset]['learned']['validation_mae']:.3f}", flush=True)

    limitations = [
        "BabySlakh audio is synthesised from MIDI, so velocity is partly a rendering artefact.",
        "Groove MIDI velocity is the performer's MIDI velocity, not a measured acoustic force.",
        "Overlapping simultaneous hits share one audio window, so per-onset amplitude is ambiguous.",
    ]
    if matched_table is not None:
        limitations.append(
            f"Matched-onset view: onsets from {args.matched_transcriber} matched to MIDI events within "
            f"{args.matched_tolerance * 1000:.0f} ms; the matched ground-truth instrument is used for the "
            "velocity features, so instrument-classification error is not measured here."
        )
        limitations.append(
            "The only benchmark transcriber available without optional weights is the non-production "
            "reference-spectral-flux model; the ADTOF adapter needs the optional adtof package, an "
            "inference callable and weights."
        )
    else:
        limitations.append(
            "Matched-onset view disabled (--matched-transcriber none); only oracle onsets are evaluated."
        )

    result = {
        "schema_version": 1,
        "target": "per-onset MIDI velocity 1-127, per instrument",
        "velocity_source": "midi-derived (not acoustic dynamics)",
        "feature_names": list(FEATURE_NAMES),
        "instruments": instruments,
        "seed": args.seed,
        "datasets": per_dataset,
        "limitations": limitations,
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
                f"Matched-onset secondary view ({matched['transcriber']}, tolerance "
                f"{matched['tolerance_s'] * 1000:.0f} ms, held-out {matched['onsets']} onsets):",
                "",
            ]
            if "constant" in matched:
                lines += [
                    "| Estimator | MAE | RMSE | Macro r |",
                    "| --- | --- | --- | --- |",
                ]
                for name in ("constant", "heuristic", "learned"):
                    summary = matched[name]["summary"]
                    lines.append(
                        f"| {name} | {_fmt(summary['mae'])} | {_fmt(summary['rmse'])} | "
                        f"{_fmt(summary['macro_pearson'])} |"
                    )
            else:
                lines.append(f"- {matched.get('status', 'no matched onsets')}")
            for entry in matched["recordings"]:
                lines.append(
                    f"- `{entry['recording']}`: {entry['matched_onsets']} matched "
                    f"({entry['detected_onsets']} detected, {entry['truth_onsets']} truth), "
                    f"instrument agreement {_fmt(entry['instrument_agreement'])}"
                )
        lines.append("")
    lines += ["## Limitations", ""] + [f"- {item}" for item in result["limitations"]] + [""]
    return "\n".join(lines)


def _fmt(value) -> str:
    return "n/a" if value is None else f"{float(value):.2f}"


if __name__ == "__main__":
    raise SystemExit(main())
