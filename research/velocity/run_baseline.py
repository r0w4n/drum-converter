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

from drum_bench.midi import load_drum_midi  # noqa: E402

from velocity_features import (  # noqa: E402
    FEATURE_NAMES,
    build_recording_context,
    extract_onset_features,
    load_audio,
)
from velocity_metrics import evaluate_predictions  # noqa: E402

CONSTANT_VELOCITY = 100
MIN_CALIBRATION_SAMPLES = 8
# Matching tolerance (seconds) between a detected onset and a MIDI note for the
# secondary matched-onset view.
MATCH_TOLERANCE = 0.05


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


# ------------------------------------------------------------------------- models


def instrument_one_hot(instrument: np.ndarray, instruments: list[str]) -> np.ndarray:
    matrix = np.zeros((len(instrument), len(instruments)))
    index = {name: i for i, name in enumerate(instruments)}
    for row, name in enumerate(instrument):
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

    def predict(mask):
        return predict_heuristic(calibration, table, mask)

    return calibration, {
        "development": predict(table["split"] == "development"),
        "validation": predict(table["split"] == "validation"),
        "held-out": predict(table["split"] == "held-out"),
    }


def predict_heuristic(calibration: dict, table: dict, mask: np.ndarray) -> np.ndarray:
    peak_index = FEATURE_NAMES.index("peak_db")
    peak = table["X"][mask, peak_index]
    pred = np.empty(len(peak))
    for i, (value, name) in enumerate(zip(peak, table["instrument"][mask])):
        slope, intercept = calibration[name]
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

    def predict(mask):
        X, _, _ = design_matrix(table, mask, instruments, mean, std)
        return np.clip(chosen.predict(X), 1, 127)

    return {
        "selected": best_name,
        "candidates": {name: value["val_mae"] for name, value in results.items()},
        "predictions": {
            "development": predict(dev),
            "validation": predict(val),
            "held-out": predict(table["split"] == "held-out"),
        },
        "model": chosen,
        "mean": mean,
        "std": std,
    }


def predict_learned(learned: dict, table: dict, mask: np.ndarray, instruments: list[str]) -> np.ndarray:
    X, _, _ = design_matrix(table, mask, instruments, learned["mean"], learned["std"])
    return np.clip(learned["model"].predict(X), 1, 127)


def match_onsets(detected: list, truth: list, tolerance: float = MATCH_TOLERANCE) -> list[tuple]:
    """One-to-one nearest-time matching between detected and truth events.

    All candidate pairs within ``tolerance`` seconds are considered shortest
    first, so a detected onset is never stolen by a worse pair. Returns
    ``(detected_event, truth_event, delta_seconds)`` triples.
    """

    candidates = []
    for d_index, detected_event in enumerate(detected):
        for t_index, truth_event in enumerate(truth):
            delta = abs(float(detected_event.onset) - float(truth_event.onset))
            if delta <= tolerance:
                candidates.append((delta, d_index, t_index))
    candidates.sort()
    used_detected: set[int] = set()
    used_truth: set[int] = set()
    pairs = []
    for delta, d_index, t_index in candidates:
        if d_index in used_detected or t_index in used_truth:
            continue
        used_detected.add(d_index)
        used_truth.add(t_index)
        pairs.append((detected[d_index], truth[t_index], float(delta)))
    return pairs


def build_matched_table(recordings: list[dict], split: str = "held-out") -> tuple[dict, dict]:
    """Features on onsets *detected* by the reference transcriber.

    The detected onset time is used for feature extraction, while the matched
    MIDI note supplies the instrument label and velocity truth. This is a
    secondary view on realistic (non-oracle) onset times; it is never used for
    fitting or model selection.
    """

    from drum_bench.audio import Audio
    from drum_bench.models import load_transcription

    transcriber = load_transcription("reference-spectral-flux")
    xs, ys, instruments, splits, datasets, recs = [], [], [], [], [], []
    matched_summary: dict[str, dict] = {}
    for item in recordings:
        if item["split"] != split:
            continue
        audio, sr = load_audio(str(item["audio_path"]))
        notes = load_drum_midi(item["midi_path"], velocity=True)
        truth = [event for event in notes.events if event.velocity is not None]
        context = build_recording_context(audio, sr, [(event.onset, event.instrument) for event in truth])
        detected = transcriber.transcribe(Audio(audio, sr))
        pairs = match_onsets(detected, truth)
        for detected_event, truth_event, delta in pairs:
            features = extract_onset_features(audio, sr, detected_event.onset, truth_event.instrument, context)
            if np.isnan(features.values).any():
                continue
            xs.append(features.values)
            ys.append(int(truth_event.velocity))
            instruments.append(truth_event.instrument)
            splits.append(item["split"])
            datasets.append(item["dataset"])
            recs.append(item["recording"])
        matched_summary[f"{item['dataset']}/{item['id']}"] = {
            "detected": len(detected),
            "truth": len(truth),
            "matched": len(pairs),
            "mean_abs_delta_ms": float(np.mean([delta for _, _, delta in pairs]) * 1000.0) if pairs else None,
        }
        print(
            f"  matched {item['dataset']}/{item['id']}: detected={len(detected)} "
            f"truth={len(truth)} matched={len(pairs)}",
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
    return table, matched_summary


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
        "--matched-onsets",
        action="store_true",
        help="Also score velocity on onsets detected by reference-spectral-flux (held-out).",
    )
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

    print(f"extracting features for {len(recordings)} recordings", flush=True)
    table = build_feature_table(recordings, args.cache)
    instruments = sorted(set(table["instrument"]))
    print(f"{len(table['y'])} onsets, instruments={instruments}", flush=True)

    matched_table = None
    matched_summary: dict[str, dict] = {}
    if args.matched_onsets:
        print("scoring onsets detected by reference-spectral-flux", flush=True)
        matched_table, matched_summary = build_matched_table(recordings, split="held-out")
        print(f"{len(matched_table['y'])} matched onsets", flush=True)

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
        print(f"{dataset}: validation MAE constant={per_dataset[dataset]['constant']['validation_mae']:.3f} "
              f"heuristic={per_dataset[dataset]['heuristic']['validation_mae']:.3f} "
              f"learned({learned['selected']})={per_dataset[dataset]['learned']['validation_mae']:.3f}", flush=True)

        if matched_table is not None:
            matched_mask = matched_table["dataset"] == dataset
            if matched_mask.any():
                matched_subset = {
                    key: value[matched_mask] if key != "feature_names" else value
                    for key, value in matched_table.items()
                }
                count = int(matched_mask.sum())
                predictions = {
                    "constant": np.full(count, CONSTANT_VELOCITY),
                    "heuristic": predict_heuristic(calibration, matched_subset, np.ones(count, dtype=bool)),
                    "learned": predict_learned(
                        learned, matched_subset, np.ones(count, dtype=bool), instruments_subset
                    ),
                }
                per_dataset[dataset]["matched_onsets"] = {
                    "onsets": count,
                    "estimators": {
                        name: score(matched_subset, {"held-out": values}, "held-out")
                        for name, values in predictions.items()
                    },
                }
                print(
                    f"{dataset}: matched-onset MAE "
                    + " ".join(
                        f"{name}={per_dataset[dataset]['matched_onsets']['estimators'][name]['summary']['mae']:.3f}"
                        for name in ("constant", "heuristic", "learned")
                    ),
                    flush=True,
                )

    result = {
        "schema_version": 1,
        "target": "per-onset MIDI velocity 1-127, per instrument",
        "velocity_source": "midi-derived (not acoustic dynamics)",
        "feature_names": list(FEATURE_NAMES),
        "instruments": instruments,
        "seed": args.seed,
        "datasets": per_dataset,
        "matched_onsets": (
            {
                "transcriber": "reference-spectral-flux",
                "tolerance_ms": MATCH_TOLERANCE * 1000.0,
                "method": (
                    "Held-out onsets are detected by the benchmark's reference-spectral-flux "
                    "transcriber and matched one-to-one to MIDI notes within the tolerance, "
                    "shortest time difference first. Features are extracted at the detected "
                    "onset time; the matched MIDI note supplies the instrument label and "
                    "velocity truth. Estimators are the same ones fitted on oracle "
                    "development onsets."
                ),
                "recordings": matched_summary,
            }
            if matched_table is not None
            else None
        ),
        "limitations": [
            "BabySlakh audio is synthesised from MIDI, so velocity is partly a rendering artefact.",
            "Groove MIDI velocity is the performer's MIDI velocity, not a measured acoustic force.",
            "Overlapping simultaneous hits share one audio window, so per-onset amplitude is ambiguous.",
            (
                "The matched-onset view uses the non-production reference-spectral-flux "
                "transcriber, whose instrument labels are a crude band-energy heuristic and "
                "which does not predict velocity; it is not a production transcriber."
                if matched_table is not None
                else "Matched-onset scoring was not requested, so only oracle onsets are evaluated."
            ),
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
                f"Matched onsets from `{result['matched_onsets']['transcriber']}` "
                f"(tolerance {result['matched_onsets']['tolerance_ms']:.0f} ms): {matched['onsets']}.",
                "",
                "| Estimator | Matched-onset MAE | RMSE | Macro r |",
                "| --- | --- | --- | --- |",
            ]
            for name in ("constant", "heuristic", "learned"):
                summary = matched["estimators"][name]["summary"]
                lines.append(
                    f"| {name} | {_fmt(summary['mae'])} | {_fmt(summary['rmse'])} | "
                    f"{_fmt(summary['macro_pearson'])} |"
                )
        lines.append("")
    lines += ["## Limitations", ""] + [f"- {item}" for item in result["limitations"]] + [""]
    return "\n".join(lines)


def _fmt(value) -> str:
    return "n/a" if value is None else f"{float(value):.2f}"


if __name__ == "__main__":
    raise SystemExit(main())
