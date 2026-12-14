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
CACHE_SCHEMA_VERSION = 2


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


def recordings_fingerprint(recordings: list[dict]) -> str:
    """Stable fingerprint of the recordings, splits and input files.

    The feature cache is only valid for exactly the recordings that produced it:
    a changed manifest, split assignment or input file (name or size) must force
    a rebuild instead of silently mixing old features with new labels.
    """

    entries = []
    for item in sorted(recordings, key=lambda row: (row["dataset"], row["id"])):
        entry = {
            "dataset": item["dataset"],
            "id": item["id"],
            "recording": item["recording"],
            "session": item["session"],
            "split": item["split"],
            "official_split": item.get("official_split"),
        }
        for key in ("audio_path", "midi_path"):
            path = Path(item[key])
            entry[key] = path.name
            entry[f"{key}_size"] = path.stat().st_size if path.is_file() else None
        entries.append(entry)
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode("utf-8")).hexdigest()


def load_feature_cache(cache: Path, fingerprint: str) -> dict | None:
    """Return the cached feature table, or ``None`` if it is stale."""

    payload = json.loads(cache.read_text())
    if payload.get("schema_version") != CACHE_SCHEMA_VERSION:
        print(f"ignoring feature cache {cache}: schema version mismatch", file=sys.stderr)
        return None
    if payload.get("fingerprint") != fingerprint:
        print(f"ignoring feature cache {cache}: recordings fingerprint mismatch", file=sys.stderr)
        return None
    if tuple(payload.get("feature_names", ())) != FEATURE_NAMES:
        print(f"ignoring feature cache {cache}: feature names mismatch", file=sys.stderr)
        return None
    return {
        "X": np.asarray(payload["X"], dtype=np.float64),
        "y": np.asarray(payload["y"], dtype=np.int64),
        "instrument": np.asarray(payload["instrument"]),
        "split": np.asarray(payload["split"]),
        "dataset": np.asarray(payload["dataset"]),
        "recording": np.asarray(payload["recording"]),
        "feature_names": tuple(payload["feature_names"]),
    }


def build_feature_table(recordings: list[dict], cache: Path | None) -> dict:
    fingerprint = recordings_fingerprint(recordings)
    if cache is not None and cache.is_file():
        cached = load_feature_cache(cache, fingerprint)
        if cached is not None:
            return cached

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
                    "schema_version": CACHE_SCHEMA_VERSION,
                    "fingerprint": fingerprint,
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


def design_matrix_from(
    X: np.ndarray, instrument: np.ndarray, instruments: list[str], mean, std
) -> np.ndarray:
    X = (X - mean) / std
    onehot = instrument_one_hot(instrument, instruments)
    return np.hstack([X, onehot])


def design_matrix(table: dict, mask: np.ndarray, instruments: list[str], mean=None, std=None):
    X = table["X"][mask]
    if mean is None:
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std == 0] = 1.0
    return design_matrix_from(X, table["instrument"][mask], instruments, mean, std), mean, std


def heuristic_predict(calibration: dict, X: np.ndarray, instrument: np.ndarray) -> np.ndarray:
    """Apply the per-instrument peak-level calibration to arbitrary onsets."""

    peak_index = FEATURE_NAMES.index("peak_db")
    peak = X[:, peak_index]
    pred = np.empty(len(peak))
    for i, (value, name) in enumerate(zip(peak, instrument)):
        slope, intercept = calibration.get(name, (0.0, CONSTANT_VELOCITY))
        pred[i] = slope * value + intercept
    return np.clip(pred, 1, 127)


def fit_heuristic(table, instruments):
    """Per-instrument linear calibration of peak level, fitted on development."""

    dev = table["split"] == "development"
    calibration = {}
    global_mean = float(table["y"][dev].mean()) if dev.any() else CONSTANT_VELOCITY
    for name in instruments:
        mask = dev & (table["instrument"] == name)
        if mask.sum() < MIN_CALIBRATION_SAMPLES:
            calibration[name] = (0.0, global_mean)
            continue
        x = table["X"][mask, FEATURE_NAMES.index("peak_db")]
        y = table["y"][mask].astype(np.float64)
        if np.std(x) < 1e-9:
            calibration[name] = (0.0, float(y.mean()))
            continue
        slope, intercept = np.polyfit(x, y, 1)
        calibration[name] = (float(slope), float(intercept))

    return calibration, {
        split: heuristic_predict(calibration, table["X"][table["split"] == split], table["instrument"][table["split"] == split])
        for split in ("development", "validation", "held-out")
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
        "candidates": {name: value["val_mae"] for name, value in results.items()},
        "predictions": {
            "development": predict(dev),
            "validation": predict(val),
            "held-out": predict(table["split"] == "held-out"),
        },
        "mean": mean,
        "std": std,
        "model": chosen,
        "instruments": instruments,
    }


def learned_predict(learned: dict, X: np.ndarray, instrument: np.ndarray) -> np.ndarray:
    matrix = design_matrix_from(X, instrument, learned["instruments"], learned["mean"], learned["std"])
    return np.clip(learned["model"].predict(matrix), 1, 127)


def estimator_cost(calibration: dict, learned: dict, X: np.ndarray, instrument: np.ndarray, repeats: int = 20) -> dict:
    """Serialized size and measured per-onset inference time on this machine."""

    import pickle
    import time

    def per_onset_ms(predict) -> float:
        predict()  # warm up
        start = time.perf_counter()
        for _ in range(repeats):
            predict()
        elapsed = time.perf_counter() - start
        return elapsed / (repeats * max(1, len(X))) * 1000.0

    model = learned["model"]
    parameters = (
        int(len(model.coef_)) + 1
        if hasattr(model, "coef_")
        else int(getattr(model, "n_estimators_", 0))
    )
    return {
        "heuristic": {
            "serialized_bytes": len(json.dumps(calibration, sort_keys=True).encode("utf-8")),
            "parameters": 2 * len(calibration),
            "inference_ms_per_onset": per_onset_ms(
                lambda: heuristic_predict(calibration, X, instrument)
            ),
        },
        "learned": {
            "selected": learned["selected"],
            "serialized_bytes": len(pickle.dumps(model, protocol=4)),
            "parameters": parameters,
            "inference_ms_per_onset": per_onset_ms(
                lambda: learned_predict(learned, X, instrument)
            ),
        },
        "measured_onsets": int(len(X)),
        "repeats": repeats,
        "includes_feature_standardisation_and_instrument_one_hot": True,
    }


def hardware_description() -> dict:
    import platform

    cpu = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_model": cpu,
        "python": platform.python_version(),
    }


def score(table, predictions: dict[str, np.ndarray], split: str) -> dict:
    mask = table["split"] == split
    truth: dict[str, list[int]] = {}
    pred: dict[str, list[float]] = {}
    for instrument, velocity, value in zip(table["instrument"][mask], table["y"][mask], predictions[split]):
        truth.setdefault(instrument, []).append(int(velocity))
        pred.setdefault(instrument, []).append(float(value))
    return evaluate_predictions(truth, pred)


def matched_onset_view(
    recordings: list[dict],
    heuristic_calibration: dict,
    learned: dict,
    tolerance: float,
) -> dict:
    """Secondary view: estimate velocity on onsets detected by a real transcriber.

    The transcriber only supplies onset time and instrument; the velocity
    estimator supplies the velocity. Matched onsets are scored against the
    MIDI-derived velocity of the reference onset they were matched to.
    """

    from drum_bench.audio import Audio
    from drum_bench.metrics import _match_events, evaluate_transcription
    from drum_bench.models import load_transcription

    transcriber = load_transcription("reference-spectral-flux")
    held_out = [item for item in recordings if item["split"] == "held-out"]
    xs, ys, instruments = [], [], []
    per_recording = []
    reference_total = detected_total = matched_total = false_positives = misses = 0
    f1_values = []
    for item in held_out:
        audio, sr = load_audio(str(item["audio_path"]))
        detected = transcriber.transcribe(Audio(audio[None, :], sr))
        reference = [
            event for event in load_drum_midi(item["midi_path"], velocity=True).events
            if event.velocity is not None
        ]
        matches, fp, fn = _match_events(detected, reference, tolerance)
        transcription = evaluate_transcription(detected, reference, tolerance=tolerance)
        context = build_recording_context(audio, sr, [(event.onset, event.instrument) for event in detected])
        kept = 0
        for detection, truth in matches:
            features = extract_onset_features(audio, sr, detection.onset, detection.instrument, context)
            if np.isnan(features.values).any():
                continue
            xs.append(features.values)
            ys.append(int(truth.velocity))
            instruments.append(detection.instrument)
            kept += 1
        reference_total += len(reference)
        detected_total += len(detected)
        matched_total += len(matches)
        false_positives += len(fp)
        misses += len(fn)
        f1_values.append(transcription.macro_f1)
        per_recording.append(
            {
                "id": item["id"],
                "reference_onsets": len(reference),
                "detected_onsets": len(detected),
                "matched_onsets": len(matches),
                "matched_with_features": kept,
            }
        )

    table = {
        "X": np.asarray(xs, dtype=np.float64).reshape(len(xs), len(FEATURE_NAMES)),
        "y": np.asarray(ys, dtype=np.int64),
        "instrument": np.asarray(instruments),
        "split": np.asarray(["held-out"] * len(xs)),
        "dataset": np.asarray(["matched"] * len(xs)),
        "recording": np.asarray(["matched"] * len(xs)),
        "feature_names": FEATURE_NAMES,
    }
    predictions = {
        "constant": {"held-out": np.full(len(xs), CONSTANT_VELOCITY)},
        "heuristic": {"held-out": heuristic_predict(heuristic_calibration, table["X"], table["instrument"])},
        "learned": {"held-out": learned_predict(learned, table["X"], table["instrument"])},
    }
    return {
        "transcriber": transcriber.model_id,
        "transcriber_velocity_output": False,
        "velocity_source": "midi-derived",
        "tolerance_seconds": tolerance,
        "recordings": per_recording,
        "reference_onsets": reference_total,
        "detected_onsets": detected_total,
        "matched_onsets": matched_total,
        "matched_onsets_with_features": len(xs),
        "false_positives": false_positives,
        "misses": misses,
        "mean_macro_f1": float(np.mean(f1_values)) if f1_values else None,
        "estimators": {name: score(table, pred, "held-out") for name, pred in predictions.items()},
        "notes": [
            "Detected onsets are matched one-to-one per instrument within the tolerance.",
            "The transcriber labels instruments with a crude band-energy heuristic and emits no velocity.",
            "Recording context features are built from detected events, as they would be at inference.",
        ],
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
    parser.add_argument(
        "--secondary-view",
        action="store_true",
        help="also score velocity on onsets detected by the reference-spectral-flux transcriber",
    )
    parser.add_argument("--tolerance", type=float, default=0.05, help="onset matching tolerance in seconds")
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

    recordings_by_dataset = {
        dataset: [item for item in recordings if item["dataset"] == dataset]
        for dataset in sorted(set(table["dataset"]))
    }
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
        held_out_mask = subset["split"] == "held-out"
        per_dataset[dataset]["estimator_cost"] = estimator_cost(
            calibration, learned, subset["X"][held_out_mask], subset["instrument"][held_out_mask]
        )
        if args.secondary_view:
            per_dataset[dataset]["matched_onset_view"] = matched_onset_view(
                recordings_by_dataset[dataset], calibration, learned, args.tolerance
            )
        print(f"{dataset}: validation MAE constant={per_dataset[dataset]['constant']['validation_mae']:.3f} "
              f"heuristic={per_dataset[dataset]['heuristic']['validation_mae']:.3f} "
              f"learned({learned['selected']})={per_dataset[dataset]['learned']['validation_mae']:.3f}", flush=True)

    result = {
        "schema_version": 2,
        "target": "per-onset MIDI velocity 1-127, per instrument",
        "velocity_source": "midi-derived (not acoustic dynamics)",
        "feature_names": list(FEATURE_NAMES),
        "instruments": instruments,
        "seed": args.seed,
        "hardware": hardware_description(),
        "datasets": per_dataset,
        "limitations": [
            "BabySlakh audio is synthesised from MIDI, so velocity is partly a rendering artefact.",
            "Groove MIDI velocity is the performer's MIDI velocity, not a measured acoustic force.",
            "Overlapping simultaneous hits share one audio window, so per-onset amplitude is ambiguous.",
            "The primary view scores oracle MIDI onsets. The matched-onset secondary view uses "
            "reference-spectral-flux, a non-production onset detector with crude band-energy "
            "instrument labels that emits no velocity; the estimator supplies the velocity.",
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
        cost = payload.get("estimator_cost")
        if cost:
            lines += [
                "",
                f"Estimator cost on {cost['measured_onsets']} held-out onsets "
                f"({cost['repeats']} repeats, includes standardisation and one-hot):",
                "",
                "| Estimator | Serialized bytes | Parameters | ms/onset |",
                "| --- | --- | --- | --- |",
            ]
            for name in ("heuristic", "learned"):
                entry = cost[name]
                label = name if name != "learned" else f"learned ({entry['selected']})"
                lines.append(
                    f"| {label} | {entry['serialized_bytes']} | {entry['parameters']} | "
                    f"{entry['inference_ms_per_onset']:.6f} |"
                )
        view = payload.get("matched_onset_view")
        if view:
            lines += [
                "",
                f"Matched-onset secondary view ({view['transcriber']}): "
                f"{view['matched_onsets_with_features']} scored of {view['matched_onsets']} matched "
                f"({view['reference_onsets']} reference, {view['detected_onsets']} detected, "
                f"{view['false_positives']} false positives, {view['misses']} misses, "
                f"mean macro F1 {_fmt(view['mean_macro_f1'])}).",
                "",
                "| Estimator | MAE | RMSE | Macro r | Support |",
                "| --- | --- | --- | --- | --- |",
            ]
            for name in ("constant", "heuristic", "learned"):
                summary = view["estimators"][name]["summary"]
                lines.append(
                    f"| {name} | {_fmt(summary['mae'])} | {_fmt(summary['rmse'])} | "
                    f"{_fmt(summary['macro_pearson'])} | {summary['support']} |"
                )
        lines.append("")
    lines += ["## Limitations", ""] + [f"- {item}" for item in result["limitations"]] + [""]
    return "\n".join(lines)


def _fmt(value) -> str:
    return "n/a" if value is None else f"{float(value):.2f}"


if __name__ == "__main__":
    raise SystemExit(main())
