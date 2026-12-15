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
choose anything. As a secondary view, the same estimators are also scored on
onsets detected by the non-production ``reference-spectral-flux`` transcriber
and matched one-to-one to held-out ground-truth onsets within a fixed tolerance.
The transcriber supplies onset times only; the ground-truth instrument of the
matched event is used for features and per-instrument metrics because the
reference transcriber's instrument labels are a crude band-energy heuristic.
Feature extraction, metrics and the exact commands are in the companion record
under ``docs/research/records/``.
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

from velocity_features import (  # noqa: E402
    FEATURE_NAMES,
    build_recording_context,
    extract_onset_features,
    load_audio,
)
from velocity_metrics import evaluate_predictions  # noqa: E402

CONSTANT_VELOCITY = 100
MIN_CALIBRATION_SAMPLES = 8
# One-to-one onset matching tolerance for the secondary matched-onset view.
MATCH_TOLERANCE_S = 0.05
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
        peak = table["X"][mask, peak_index]
        pred = np.empty(len(peak))
        for i, (value, name) in enumerate(zip(peak, table["instrument"][mask])):
            slope, intercept = calibration[name]
            pred[i] = slope * value + intercept
        return np.clip(pred, 1, 127)

    return calibration, {
        "development": predict(table["split"] == "development"),
        "validation": predict(table["split"] == "validation"),
        "held-out": predict(table["split"] == "held-out"),
    }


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
        "model": chosen,
        "candidates": {name: value["val_mae"] for name, value in results.items()},
        "predictions": {
            "development": predict(dev),
            "validation": predict(val),
            "held-out": predict(table["split"] == "held-out"),
        },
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


# ------------------------------------------------- matched transcription onsets


def match_onsets(
    detected: list[float], truth: list[float], tolerance: float = MATCH_TOLERANCE_S
) -> list[tuple[int, int]]:
    """Greedy one-to-one nearest matching of detected to truth onsets.

    Returns ``(detected_index, truth_index)`` pairs. A pair is only formed when
    the absolute onset difference is within ``tolerance`` seconds, and each truth
    onset is used at most once.
    """

    pairs: list[tuple[int, int]] = []
    used_truth: set[int] = set()
    for detected_index, onset in enumerate(detected):
        best_index, best_distance = None, tolerance
        for truth_index, truth_onset in enumerate(truth):
            if truth_index in used_truth:
                continue
            distance = abs(truth_onset - onset)
            if distance <= best_distance:
                best_index, best_distance = truth_index, distance
        if best_index is not None:
            used_truth.add(best_index)
            pairs.append((detected_index, best_index))
    return pairs


def evaluate_matched_onsets(
    recordings: list[dict],
    split: str,
    instruments: list[str],
    calibration: dict[str, tuple[float, float]],
    learned: dict,
) -> dict:
    """Score velocity on onsets detected by the reference transcriber.

    The secondary view asks how the estimators fare when onsets are not oracle
    onsets. The transcriber supplies onset times; the ground-truth instrument of
    the matched event supplies the instrument label (the reference transcriber's
    labels are a crude band-energy heuristic and are not used) and the velocity
    truth. Detection precision/recall against the ground-truth onsets are
    recorded alongside the velocity metrics.
    """

    transcriber = load_transcription(TRANSCRIBER_ID)
    selected = [item for item in recordings if item["split"] == split]
    xs, ys, insts = [], [], []
    truth_count = detected_count = matched_count = 0
    for item in selected:
        audio, sr = load_audio(str(item["audio_path"]))
        notes = load_drum_midi(item["midi_path"], velocity=True)
        events = [event for event in notes.events if event.velocity is not None]
        detected = transcriber.transcribe(Audio(audio[None, :], sr))
        pairs = match_onsets([event.onset for event in detected], [event.onset for event in events])
        context = build_recording_context(
            audio, sr, [(event.onset, event.instrument) for event in events]
        )
        truth_count += len(events)
        detected_count += len(detected)
        matched_count += len(pairs)
        for detected_index, truth_index in pairs:
            event = events[truth_index]
            features = extract_onset_features(
                audio, sr, detected[detected_index].onset, event.instrument, context
            )
            if np.isnan(features.values).any():
                continue
            xs.append(features.values)
            ys.append(int(event.velocity))
            insts.append(event.instrument)

    table = {
        "X": np.asarray(xs, dtype=np.float64).reshape(len(xs), len(FEATURE_NAMES)),
        "y": np.asarray(ys, dtype=np.int64),
        "instrument": np.asarray(insts),
    }
    mask = np.ones(len(table["y"]), dtype=bool)
    peak_index = FEATURE_NAMES.index("peak_db")
    predictions: dict[str, np.ndarray] = {
        "constant": np.full(len(table["y"]), float(CONSTANT_VELOCITY)),
    }
    heuristic = np.empty(len(table["y"]), dtype=np.float64)
    for row, (peak, instrument) in enumerate(zip(table["X"][:, peak_index], table["instrument"])):
        slope, intercept = calibration.get(instrument, (0.0, float(CONSTANT_VELOCITY)))
        heuristic[row] = slope * peak + intercept
    predictions["heuristic"] = np.clip(heuristic, 1, 127)
    if len(table["y"]):
        X, _, _ = design_matrix(table, mask, instruments, learned["mean"], learned["std"])
        predictions["learned"] = np.clip(learned["model"].predict(X), 1, 127)
    else:
        predictions["learned"] = np.empty(0, dtype=np.float64)

    scored = {}
    for name, values in predictions.items():
        truth: dict[str, list[int]] = {}
        pred: dict[str, list[float]] = {}
        for instrument, velocity, value in zip(table["instrument"], table["y"], values):
            truth.setdefault(instrument, []).append(int(velocity))
            pred.setdefault(instrument, []).append(float(value))
        scored[name] = evaluate_predictions(truth, pred)

    return {
        "transcriber": transcriber.model_id,
        "transcriber_non_production": True,
        "tolerance_s": MATCH_TOLERANCE_S,
        "instrument_source": "ground truth of the matched event",
        "split": split,
        "recordings": sorted(item["id"] for item in selected),
        "truth_onsets": truth_count,
        "detected_onsets": detected_count,
        "matched_onsets": matched_count,
        "feature_onsets": int(len(table["y"])),
        "detection_precision": matched_count / detected_count if detected_count else None,
        "detection_recall": matched_count / truth_count if truth_count else None,
        "estimators": scored,
    }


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
        matched = evaluate_matched_onsets(
            [item for item in recordings if item["dataset"] == dataset],
            "held-out",
            instruments_subset,
            calibration,
            learned,
        )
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
            "matched_onsets": matched,
        }
        print(f"{dataset}: validation MAE constant={per_dataset[dataset]['constant']['validation_mae']:.3f} "
              f"heuristic={per_dataset[dataset]['heuristic']['validation_mae']:.3f} "
              f"learned({learned['selected']})={per_dataset[dataset]['learned']['validation_mae']:.3f}", flush=True)

    result = {
        "schema_version": 1,
        "target": "per-onset MIDI velocity 1-127, per instrument",
        "velocity_source": "midi-derived (not acoustic dynamics)",
        "feature_names": list(FEATURE_NAMES),
        "instruments": instruments,
        "seed": args.seed,
        "datasets": per_dataset,
        "limitations": [
            "BabySlakh audio is synthesised from MIDI, so velocity is partly a rendering artefact.",
            "Groove MIDI velocity is the performer's MIDI velocity, not a measured acoustic force.",
            "Overlapping simultaneous hits share one audio window, so per-onset amplitude is ambiguous.",
            "The matched-onset view uses the non-production reference-spectral-flux onset detector; "
            "its detection errors and the 50 ms matching tolerance bound the secondary scores, and "
            "the matched subset is biased towards onsets the detector finds.",
            "ADTOF was not evaluated: its optional package is not part of the pinned research "
            "environment and its adapter requires a pinned inference callable.",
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
                f"Matched-onset secondary view ({matched['transcriber']}, "
                f"±{matched['tolerance_s'] * 1000:.0f} ms, held-out): "
                f"{matched['matched_onsets']} matched of {matched['detected_onsets']} detected "
                f"and {matched['truth_onsets']} truth onsets "
                f"(precision {_fmt(matched['detection_precision'])}, recall {_fmt(matched['detection_recall'])}).",
                "",
                "| Estimator | Matched MAE | Matched RMSE | Matched macro r |",
                "| --- | --- | --- | --- |",
            ]
            for name in ("constant", "heuristic", "learned"):
                summary = matched["estimators"][name]["summary"]
                label = name if name != "learned" else f"learned ({payload['learned']['selected']})"
                lines.append(
                    f"| {label} | {_fmt(summary['mae'])} | {_fmt(summary['rmse'])} | "
                    f"{_fmt(summary['macro_pearson'])} |"
                )
        lines.append("")
    lines += ["## Limitations", ""] + [f"- {item}" for item in result["limitations"]] + [""]
    return "\n".join(lines)


def _fmt(value) -> str:
    return "n/a" if value is None else f"{float(value):.2f}"


if __name__ == "__main__":
    raise SystemExit(main())
