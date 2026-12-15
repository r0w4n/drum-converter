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
onsets detected by a transcriber and matched one-to-one to held-out ground-truth
onsets within a fixed tolerance. The detector is either the non-production
``reference-spectral-flux`` model or pinned production event output supplied with
``--transcriber-events`` (for example ADTOF). The transcriber supplies onset
times only; the ground-truth instrument of the matched event is used for features
and per-instrument metrics. Development onsets can optionally be re-extracted at
jittered times (``--jitter-ms``) so the learned model sees the onset-time error a
detector introduces, while validation and held-out onsets stay unchanged.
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
from velocity_metrics import HISTOGRAM_EDGES, evaluate_predictions  # noqa: E402

CONSTANT_VELOCITY = 100
MIN_CALIBRATION_SAMPLES = 8
# A per-instrument learned model is only trained when its development and
# validation support can plausibly support it; otherwise it falls back to the
# shared model and the fallback is reported.
MIN_PER_INSTRUMENT_DEVELOPMENT = 30
MIN_PER_INSTRUMENT_VALIDATION = 10
# One-to-one onset matching tolerance for the secondary matched-onset view.
MATCH_TOLERANCE_S = 0.05
TRANSCRIBER_ID = "reference-spectral-flux"
ADTOF_TRANSCRIBER_ID = "adtof-Frame_RNN-adtofAll-fold0"
# The native transcribe_adtof.py output names the model in prose; both spellings
# identify the same pinned production checkpoint.
ADTOF_TRANSCRIBER_ALIASES = {ADTOF_TRANSCRIBER_ID, "ADTOF Frame_RNN / adtofAll / fold 0"}
# Pinned provenance that a production ADTOF event file must declare. Values come
# from research/adtof/README.md, research/adtof/requirements.txt and
# docs/research/records/2026-12-13-adtof-transcription-onnx-feasibility.md.
ADTOF_PINNED_PROVENANCE = {
    "checkout_commit": "b3968fb332f69b65ee07c089fc62f436503755db",
    "checkpoint": "Frame_RNN_adtofAll_0",
    "checkpoint_data_sha256": "ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779",
    "checkpoint_index_sha256": "3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f",
    "tensorflow": "2.22.0",
    "tf_keras": "2.22.0",
    "madmom_commit": "27f032e8947204902c675e5e341a3faf5dc86dae",
}
# The production transcriber is kept explicit even when it cannot run here.
PRODUCTION_TRANSCRIBER = {
    "id": "adtof-Frame_RNN-adtofAll-fold0",
    "status": "blocked",
    "blocker": (
        "No pinned ADTOF checkout (MZehren/ADTOF b3968fb332f69b65ee07c089fc62f436503755db) "
        "or Frame_RNN_adtofAll_0 checkpoint is present in this environment, and TensorFlow/"
        "madmom are not part of the pinned velocity research environment. The reference "
        "spectral-flux detector is used only as clearly-labelled plumbing."
    ),
}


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
        # New selections keep the archive-relative path; the flat basename
        # fallback keeps the earlier bounded subset reproducible.
        audio_path = directory / item["audio_filename"]
        if not audio_path.is_file():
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


def jitter_grid(magnitudes_ms: list[int]) -> list[int]:
    """Symmetric onset-time offsets, e.g. [10, 20, 30] -> +/-10, +/-20, +/-30 ms."""

    grid = {-abs(int(m)) for m in magnitudes_ms} | {abs(int(m)) for m in magnitudes_ms}
    return sorted(grid - {0})


def draw_jitter_offsets(
    rng: np.random.Generator, magnitudes_ms: list[int], count: int
) -> list[int]:
    """Draw ``count`` offsets uniformly from the symmetric jitter grid.

    The documented distribution is discrete uniform over
    ``{-m, +m for m in magnitudes_ms}``; the seed and grid are recorded with
    every result so the draw is reproducible.
    """

    grid = jitter_grid(magnitudes_ms)
    if not grid or count <= 0:
        return []
    return [int(value) for value in rng.choice(grid, size=count, replace=True)]


def extract_recording(
    item: dict,
    jitter_magnitudes_ms: list[int] | None = None,
    jitter_replicates: int = 1,
    rng: np.random.Generator | None = None,
) -> list[tuple[str, np.ndarray, int, int]]:
    """Return ``(instrument, feature_vector, velocity, jitter_ms)`` rows.

    ``jitter_magnitudes_ms`` re-extracts each event at freshly drawn shifted
    onset times; the caller only passes it for development recordings so
    validation and held-out onsets stay unchanged.
    """

    audio, sr = load_audio(str(item["audio_path"]))
    notes = load_drum_midi(item["midi_path"], velocity=True)
    events = [event for event in notes.events if event.velocity is not None]
    context = build_recording_context(audio, sr, [(event.onset, event.instrument) for event in events])
    rows = []
    for event in events:
        offsets = [0]
        if jitter_magnitudes_ms and rng is not None:
            offsets += draw_jitter_offsets(rng, jitter_magnitudes_ms, jitter_replicates)
        for offset_ms in offsets:
            onset = event.onset + offset_ms / 1000.0
            if onset < 0:
                continue
            features = extract_onset_features(audio, sr, onset, event.instrument, context)
            if np.isnan(features.values).any():
                continue
            rows.append((event.instrument, features.values, int(event.velocity), int(offset_ms)))
    return rows


def _jitter_config(magnitudes_ms: list[int] | None, replicates: int, seed: int) -> dict:
    if not magnitudes_ms:
        return {"enabled": False}
    return {
        "enabled": True,
        "magnitudes_ms": sorted(int(m) for m in magnitudes_ms),
        "grid_ms": jitter_grid(magnitudes_ms),
        "distribution": "discrete uniform over the symmetric grid",
        "replicates": int(replicates),
        "seed": int(seed),
        "applies_to": "development split only",
    }


def build_feature_table(
    recordings: list[dict],
    cache: Path | None,
    jitter_magnitudes_ms: list[int] | None = None,
    jitter_replicates: int = 1,
    jitter_seed: int = 0,
) -> dict:
    requested_jitter = _jitter_config(jitter_magnitudes_ms, jitter_replicates, jitter_seed)
    if cache is not None and cache.is_file():
        payload = json.loads(cache.read_text())
        cached_jitter = payload.get("jitter", {"enabled": False})
        if cached_jitter != requested_jitter:
            raise SystemExit(
                f"feature cache {cache} was built with jitter={cached_jitter} but this run "
                f"requested jitter={requested_jitter}; rebuild the cache with a matching "
                "--jitter-ms/--jitter-replicates/--jitter-seed combination or use another --cache"
            )
        jitter_ms = np.asarray(payload.get("jitter_ms", [0] * len(payload["y"])), dtype=np.int64)
        return {
            "X": np.asarray(payload["X"], dtype=np.float64),
            "y": np.asarray(payload["y"], dtype=np.int64),
            "instrument": np.asarray(payload["instrument"]),
            "split": np.asarray(payload["split"]),
            "dataset": np.asarray(payload["dataset"]),
            "recording": np.asarray(payload["recording"]),
            "jitter_ms": jitter_ms,
            "jitter": cached_jitter,
            "feature_names": tuple(payload["feature_names"]),
        }

    rng = np.random.default_rng(jitter_seed)
    xs, ys, instruments, splits, datasets, recs, jitters = [], [], [], [], [], [], []
    for item in recordings:
        jitter_magnitudes = None
        if requested_jitter["enabled"] and item["split"] == "development":
            jitter_magnitudes = jitter_magnitudes_ms
        rows = extract_recording(item, jitter_magnitudes, jitter_replicates, rng)
        for instrument, vector, velocity, jitter_ms in rows:
            xs.append(vector)
            ys.append(velocity)
            instruments.append(instrument)
            splits.append(item["split"])
            datasets.append(item["dataset"])
            recs.append(item["recording"])
            jitters.append(jitter_ms)
        print(
            f"  {item['dataset']}/{item['id']}: {len(rows)} rows "
            f"({sum(1 for row in rows if row[3] == 0)} unjittered)",
            flush=True,
        )
    table = {
        "X": np.asarray(xs, dtype=np.float64).reshape(len(xs), len(FEATURE_NAMES)),
        "y": np.asarray(ys, dtype=np.int64),
        "instrument": np.asarray(instruments),
        "split": np.asarray(splits),
        "dataset": np.asarray(datasets),
        "recording": np.asarray(recs),
        "jitter_ms": np.asarray(jitters, dtype=np.int64),
        "jitter": requested_jitter,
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
                    "jitter_ms": table["jitter_ms"].tolist(),
                    "jitter": requested_jitter,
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
    """Per-instrument linear calibration of peak level, fitted on development.

    Onset-time-jittered rows are excluded from the calibration: jitter is a
    learned-model training aid, and letting it refit the heuristic comparator
    would silently change the baseline it is compared against. Jittered rows are
    still scored (they never occur in validation or held-out data).
    """

    dev = table["split"] == "development"
    jitter_ms = table.get("jitter_ms")
    if jitter_ms is not None:
        dev = dev & (jitter_ms == 0)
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


def _fit_candidates(X_dev, y_dev, X_val, y_val, seed: int):
    """Fit ridge and gradient boosting, selecting the lower validation MAE."""

    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import Ridge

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
    if best_name is None:  # no validation support: keep the deterministic model
        best_name = "ridge"
    return (
        best_name,
        {name: value["val_mae"] for name, value in results.items()},
        results[best_name]["model"],
    )


def fit_learned(
    table,
    instruments,
    seed: int,
    per_instrument: bool = False,
    min_development: int = MIN_PER_INSTRUMENT_DEVELOPMENT,
    min_validation: int = MIN_PER_INSTRUMENT_VALIDATION,
):
    """Fit the shared learned model, and optionally per-instrument models.

    A per-instrument model is trained only when that instrument has at least
    ``min_development`` unjittered development and ``min_validation`` validation
    onsets. Jittered development rows are used for training but do not count
    towards the support threshold, because they duplicate an existing onset.
    Otherwise it falls back to the shared model and the fallback, with both
    supports, is recorded. Selection is always on validation data.
    """

    dev = table["split"] == "development"
    val = table["split"] == "validation"
    jitter_ms = table.get("jitter_ms")
    support = dev if jitter_ms is None else dev & (jitter_ms == 0)
    X_dev, mean, std = design_matrix(table, dev, instruments)
    y_dev = table["y"][dev].astype(np.float64)
    X_val, _, _ = design_matrix(table, val, instruments, mean, std)
    y_val = table["y"][val].astype(np.float64)

    best_name, candidate_maes, chosen = _fit_candidates(X_dev, y_dev, X_val, y_val, seed)

    instrument_models: dict[str, dict] = {}
    if per_instrument:
        for name in instruments:
            dev_mask = dev & (table["instrument"] == name)
            val_mask = val & (table["instrument"] == name)
            dev_support = int((support & (table["instrument"] == name)).sum())
            entry: dict[str, object] = {
                "development_support": dev_support,
                "development_rows_including_jitter": int(dev_mask.sum()),
                "validation_support": int(val_mask.sum()),
            }
            if dev_support < min_development or val_mask.sum() < min_validation:
                entry.update(
                    {
                        "status": "shared-fallback",
                        "selected": None,
                        "candidate_validation_mae": {},
                    }
                )
                instrument_models[name] = entry
                continue
            X_instrument = table["X"][dev_mask]
            mean_i = X_instrument.mean(axis=0)
            std_i = X_instrument.std(axis=0)
            std_i[std_i == 0] = 1.0
            X_dev_i = (X_instrument - mean_i) / std_i
            X_val_i = (table["X"][val_mask] - mean_i) / std_i
            name_best, candidates_i, model_i = _fit_candidates(
                X_dev_i,
                table["y"][dev_mask].astype(np.float64),
                X_val_i,
                table["y"][val_mask].astype(np.float64),
                seed,
            )
            entry.update(
                {
                    "status": "per-instrument",
                    "selected": name_best,
                    "candidate_validation_mae": candidates_i,
                    "mean": mean_i,
                    "std": std_i,
                    "model": model_i,
                }
            )
            instrument_models[name] = entry

    def predict(target, mask):
        X, _, _ = design_matrix(target, mask, instruments, mean, std)
        prediction = np.clip(chosen.predict(X), 1, 127)
        if per_instrument:
            labels = target["instrument"][mask]
            for name, entry in instrument_models.items():
                if entry.get("model") is None:
                    continue
                rows = labels == name
                if not rows.any():
                    continue
                X_rows = (target["X"][mask][rows] - entry["mean"]) / entry["std"]
                prediction[rows] = np.clip(entry["model"].predict(X_rows), 1, 127)
        return prediction

    report = {
        name: {key: value for key, value in entry.items() if key not in ("model", "mean", "std")}
        for name, entry in instrument_models.items()
    }
    return {
        "scope": "per-instrument" if per_instrument else "shared",
        "selected": best_name,
        "candidate_validation_mae": candidate_maes,
        "instrument_models": report,
        "predict": predict,
        "predictions": {
            "development": predict(table, dev),
            "validation": predict(table, val),
            "held-out": predict(table, table["split"] == "held-out"),
        },
    }


def _summary_stats(values) -> dict:
    """Mean and population variance (ddof=0) of the defined values."""

    defined = [float(value) for value in values if value is not None]
    if not defined:
        return {"n": 0, "mean": None, "variance": None, "std": None}
    array = np.asarray(defined, dtype=np.float64)
    return {
        "n": int(len(array)),
        "mean": float(array.mean()),
        "variance": float(array.var(ddof=0)),
        "std": float(array.std(ddof=0)),
    }


def aggregate_seed_runs(runs: list[dict]) -> dict:
    """Aggregate held-out metrics across seeds, per instrument and macro."""

    instrument_names = sorted(
        {name for run in runs for name in run["held_out"]["per_instrument"]}
    )
    per_instrument = {}
    for name in instrument_names:
        support = None
        metrics = {}
        for metric in ("mae", "rmse", "pearson"):
            values = []
            for run in runs:
                item = run["held_out"]["per_instrument"].get(name)
                if item and item["support"]:
                    support = int(item["support"])
                    if item[metric] is not None:
                        values.append(item[metric])
            metrics[metric] = _summary_stats(values)
        per_instrument[name] = {"support": support, **metrics}
    macro = {
        metric: _summary_stats([run["held_out"]["summary"].get(metric) for run in runs])
        for metric in ("mae", "rmse", "macro_pearson")
    }
    return {
        "seeds": [run["seed"] for run in runs],
        "variance_estimator": "population variance (ddof=0) across seeds",
        "macro": macro,
        "per_instrument": per_instrument,
    }


def run_learned_seeds(table, instruments, seeds, per_instrument: bool):
    """Fit and score the learned estimator once per seed."""

    runs = []
    learned_objects = []
    for seed in seeds:
        learned = fit_learned(table, instruments, seed, per_instrument=per_instrument)
        runs.append(
            {
                "seed": seed,
                "scope": learned["scope"],
                "selected": learned["selected"],
                "candidate_validation_mae": learned["candidate_validation_mae"],
                "instrument_models": learned["instrument_models"],
                "validation_mae": score(table, learned["predictions"], "validation")["summary"]["mae"],
                "held_out": score(table, learned["predictions"], "held-out"),
            }
        )
        learned_objects.append(learned)
    return runs, learned_objects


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


def _normalise_events(events) -> list[dict]:
    """Accept ADTOF events (dicts) or bare onset numbers."""

    normalised = []
    for event in events:
        if isinstance(event, dict):
            normalised.append(
                {
                    "onset": float(event["onset"]),
                    "instrument": event.get("instrument"),
                    "class": event.get("class"),
                }
            )
        else:
            normalised.append({"onset": float(event), "instrument": None, "class": None})
    normalised.sort(key=lambda event: event["onset"])
    return normalised


def _validate_transcriber_provenance(
    transcriber_id: str, non_production: bool, provenance, source: Path
) -> None:
    """Refuse to treat unlabelled or unpinned events as production ADTOF.

    A production ADTOF file must declare the model id *and* the pinned checkout
    commit, checkpoint checksums and TensorFlow/madmom versions. Any other id is
    only accepted when it is explicitly marked ``non_production``; there is no
    silent fallback to ADTOF.
    """

    if transcriber_id in ADTOF_TRANSCRIBER_ALIASES:
        if non_production:
            raise SystemExit(
                f"transcriber events declare the production ADTOF id {transcriber_id!r} "
                "but also non_production=true; fix the declaration"
            )
        if not isinstance(provenance, dict):
            raise SystemExit(
                f"transcriber events for {transcriber_id!r} carry no provenance; a production "
                "ADTOF file must declare checkout_commit, checkpoint_data_sha256, "
                "checkpoint_index_sha256, tensorflow, tf_keras and madmom_commit "
                "(see research/adtof/README.md)"
            )
        mismatched = {
            key: {"expected": expected, "declared": provenance.get(key)}
            for key, expected in ADTOF_PINNED_PROVENANCE.items()
            if provenance.get(key) != expected
        }
        if mismatched:
            raise SystemExit(
                f"transcriber events for {transcriber_id!r} do not match the pinned ADTOF "
                f"provenance: {json.dumps(mismatched, sort_keys=True)}"
            )
    elif not non_production:
        raise SystemExit(
            f"unknown transcriber id {transcriber_id!r} in {source}; mark the file "
            "non_production=true or use the pinned ADTOF id"
        )


def load_transcriber_events(path: Path) -> dict:
    """Load production-transcriber onsets from a pinned ADTOF output JSON.

    Two schemas are accepted: the native ``transcribe_adtof.py`` output
    (``{"runs": [{"audio": ..., "events": [...]}]}``) and a compact
    ``{"transcriber": ..., "recordings": {"<recording id>": [events]}}`` file.
    Recordings are looked up by id, audio filename or filename stem.

    The file must declare its transcriber id and, for production ADTOF, the
    pinned provenance (checkout commit, checkpoint SHA-256, TensorFlow and
    madmom versions) in a ``provenance`` object. The native output does not
    embed the commit or checkpoint hashes, so it must be augmented with them
    before use rather than being trusted implicitly.
    """

    payload = json.loads(path.read_text())
    provenance = payload.get("provenance")
    declared = payload.get("transcriber") or payload.get("model")
    if not declared:
        raise SystemExit(
            f"transcriber events {path} do not declare a transcriber id; refusing to assume ADTOF"
        )
    transcriber_id = str(declared)
    non_production = bool(payload.get("non_production", False))
    _validate_transcriber_provenance(transcriber_id, non_production, provenance, path)
    recordings: dict[str, list[dict]] = {}
    if "recordings" in payload:
        for key, events in payload["recordings"].items():
            recordings[str(key)] = _normalise_events(events)
    for run in payload.get("runs", []):
        events = _normalise_events(run.get("events", []))
        audio = run.get("audio") or ""
        for key in {run.get("label"), audio, Path(audio).name, Path(audio).stem}:
            if key:
                recordings[str(key)] = events
    if not recordings:
        raise SystemExit(f"no transcriber events found in {path}")
    return {
        "meta": {
            "id": transcriber_id,
            "non_production": non_production,
            "source": str(path),
            "provenance": provenance,
            "pinned": transcriber_id in ADTOF_TRANSCRIBER_ALIASES,
            "velocity_predicted": payload.get("velocity_predicted"),
        },
        "recordings": recordings,
    }


def _lookup_detected_events(item: dict, events: dict) -> list[dict] | None:
    audio = Path(item["audio_path"])
    for key in (item["id"], item["recording"], audio.name, audio.stem):
        if key and key in events:
            return events[key]
    return None


def _lookup_detected_onsets(item: dict, events: dict) -> list[float] | None:
    found = _lookup_detected_events(item, events)
    if found is None:
        return None
    return [event["onset"] for event in found]


def matched_onset_diagnostics(pairs: list[tuple[dict, dict]]) -> dict:
    """Attribute matched-view error to onset timing versus instrument labelling.

    ``pairs`` holds ``(detected, truth)`` event dicts for every matched onset.
    Onset error is detected minus truth in milliseconds (positive = late). The
    instrument agreement is only computed where the detector supplies a label,
    so a reference detector that emits onsets only reports ``labelled = 0``
    instead of pretending perfect agreement. Confusion is keyed
    ``detected->truth`` and sorted by count descending.
    """

    errors_ms = [
        (float(detected["onset"]) - float(truth["onset"])) * 1000.0
        for detected, truth in pairs
    ]
    labelled = agreed = 0
    confusion: dict[str, int] = {}
    for detected, truth in pairs:
        detected_instrument = detected.get("instrument")
        truth_instrument = truth.get("instrument")
        if not detected_instrument or not truth_instrument:
            continue
        labelled += 1
        if detected_instrument == truth_instrument:
            agreed += 1
        else:
            key = f"{detected_instrument}->{truth_instrument}"
            confusion[key] = confusion.get(key, 0) + 1
    absolute = np.abs(np.asarray(errors_ms, dtype=np.float64))
    signed = np.asarray(errors_ms, dtype=np.float64)
    return {
        "matched": len(errors_ms),
        "onset_error_ms": {
            "bias": float(signed.mean()) if len(signed) else None,
            "mean_abs": float(absolute.mean()) if len(absolute) else None,
            "median_abs": float(np.median(absolute)) if len(absolute) else None,
            "p90_abs": float(np.percentile(absolute, 90)) if len(absolute) else None,
            "max_abs": float(absolute.max()) if len(absolute) else None,
        },
        "instrument": {
            "labelled": labelled,
            "agreement": agreed / labelled if labelled else None,
            "confusion": dict(
                sorted(confusion.items(), key=lambda item: (-item[1], item[0]))
            ),
        },
    }


def evaluate_matched_onsets(
    recordings: list[dict],
    split: str,
    instruments: list[str],
    calibration: dict[str, tuple[float, float]],
    learned: dict,
    transcriber_events: dict | None = None,
) -> dict:
    """Score velocity on onsets detected by a transcriber.

    With ``transcriber_events`` the onsets come from a pinned production
    transcriber (ADTOF) output; otherwise the non-production reference detector
    runs inline. The transcriber supplies onset times; the ground-truth
    instrument of the matched event supplies the instrument label and the
    velocity truth. Detection precision/recall against the ground-truth onsets
    are recorded alongside the velocity metrics.
    """

    transcriber = None if transcriber_events else load_transcription(TRANSCRIBER_ID)
    selected = [item for item in recordings if item["split"] == split]
    xs, ys, insts = [], [], []
    diagnostic_pairs: list[tuple[dict, dict]] = []
    truth_count = detected_count = matched_count = 0
    for item in selected:
        audio, sr = load_audio(str(item["audio_path"]))
        notes = load_drum_midi(item["midi_path"], velocity=True)
        events = [event for event in notes.events if event.velocity is not None]
        if transcriber_events:
            detected_events = _lookup_detected_events(item, transcriber_events["recordings"])
            if detected_events is None:
                raise SystemExit(
                    f"no transcriber events for recording {item['id']!r} "
                    f"({Path(item['audio_path']).name}) in {transcriber_events['meta']['source']}"
                )
            detected_onsets = [event["onset"] for event in detected_events]
        else:
            detected_onsets = [
                event.onset for event in transcriber.transcribe(Audio(audio[None, :], sr))
            ]
            # The reference detector emits onsets only; no instrument is claimed.
            detected_events = [
                {"onset": onset, "instrument": None} for onset in detected_onsets
            ]
        pairs = match_onsets(detected_onsets, [event.onset for event in events])
        context = build_recording_context(
            audio, sr, [(event.onset, event.instrument) for event in events]
        )
        truth_count += len(events)
        detected_count += len(detected_onsets)
        matched_count += len(pairs)
        for detected_index, truth_index in pairs:
            event = events[truth_index]
            diagnostic_pairs.append(
                (
                    detected_events[detected_index],
                    {"onset": event.onset, "instrument": event.instrument},
                )
            )
            features = extract_onset_features(
                audio, sr, detected_onsets[detected_index], event.instrument, context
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
        predictions["learned"] = learned["predict"](table, mask)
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

    if transcriber_events:
        transcriber_id = transcriber_events["meta"]["id"]
        non_production = transcriber_events["meta"]["non_production"]
        pinned = bool(transcriber_events["meta"].get("pinned")) and not non_production
        production = {
            "id": transcriber_id,
            "status": (
                "wired via pinned ADTOF event output"
                if pinned
                else "wired via non-production event output"
            ),
            "pinned": pinned,
            "source": transcriber_events["meta"]["source"],
            "provenance": transcriber_events["meta"]["provenance"],
        }
    else:
        transcriber_id = transcriber.model_id
        non_production = True
        production = PRODUCTION_TRANSCRIBER
    return {
        "transcriber": transcriber_id,
        "transcriber_non_production": non_production,
        "production_transcriber": production,
        "learned_scope": learned["scope"],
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
        "onset_attribution": matched_onset_diagnostics(diagnostic_pairs),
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
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="extract features into --cache and exit (useful for bounded runs)",
    )
    parser.add_argument(
        "--skip-matched",
        action="store_true",
        help="skip the matched-onset secondary view",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="run the learned selection once per seed (defaults to --seed only)",
    )
    parser.add_argument(
        "--per-instrument-learned",
        action="store_true",
        help="also train per-instrument learned models where support is sufficient",
    )
    parser.add_argument(
        "--learned-scope",
        choices=("both", "shared", "per-instrument"),
        default="both",
        help="which learned estimator(s) to fit (default: both when enabled)",
    )
    parser.add_argument(
        "--jitter-ms",
        type=int,
        nargs="+",
        default=None,
        help="train on development onsets re-extracted at +/- these millisecond offsets",
    )
    parser.add_argument(
        "--jitter-replicates",
        type=int,
        default=1,
        help="number of jittered rows drawn per development onset (default: 1)",
    )
    parser.add_argument(
        "--jitter-seed",
        type=int,
        default=0,
        help="seed for the discrete-uniform jitter draw (default: 0)",
    )
    parser.add_argument(
        "--transcriber-events",
        type=Path,
        default=None,
        help="ADTOF (or other production) onset events JSON for the matched-onset view",
    )
    parser.add_argument("--heldout-reason", default=None)
    args = parser.parse_args()
    seeds = args.seeds if args.seeds else [args.seed]

    recordings: list[dict] = []
    session_map = None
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
    table = build_feature_table(
        recordings,
        args.cache,
        jitter_magnitudes_ms=args.jitter_ms,
        jitter_replicates=args.jitter_replicates,
        jitter_seed=args.jitter_seed,
    )
    transcriber_events = (
        load_transcriber_events(args.transcriber_events) if args.transcriber_events else None
    )
    instruments = sorted(set(table["instrument"]))
    print(
        f"{len(table['y'])} rows ({int((table['jitter_ms'] == 0).sum())} unjittered), "
        f"instruments={instruments}",
        flush=True,
    )
    if args.cache_only:
        print(f"wrote feature cache {args.cache}")
        return 0

    per_dataset = {}
    for dataset in sorted(set(table["dataset"])):
        subset_mask = table["dataset"] == dataset
        subset = {
            key: value if key in ("feature_names", "jitter") else value[subset_mask]
            for key, value in table.items()
        }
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
        learned_payload: dict[str, dict] = {}
        shared_objects: list[dict] = []
        per_objects: list[dict] = []
        if args.learned_scope in ("both", "shared"):
            shared_runs, shared_objects = run_learned_seeds(
                subset, instruments_subset, seeds, per_instrument=False
            )
            learned_payload["shared"] = {
                "seed_runs": shared_runs,
                "variance": aggregate_seed_runs(shared_runs),
            }
        run_per_instrument = args.learned_scope in ("both", "per-instrument") and (
            args.per_instrument_learned or args.learned_scope == "per-instrument"
        )
        if run_per_instrument:
            per_runs, per_objects = run_learned_seeds(
                subset, instruments_subset, seeds, per_instrument=True
            )
            learned_payload["per_instrument"] = {
                "min_development_support": MIN_PER_INSTRUMENT_DEVELOPMENT,
                "min_validation_support": MIN_PER_INSTRUMENT_VALIDATION,
                "seed_runs": per_runs,
                "variance": aggregate_seed_runs(per_runs),
            }
        learned_for_matched = (per_objects or shared_objects)[0]
        matched = None
        if not args.skip_matched:
            matched = evaluate_matched_onsets(
                [item for item in recordings if item["dataset"] == dataset],
                "held-out",
                instruments_subset,
                calibration,
                learned_for_matched,
                transcriber_events=transcriber_events,
            )
        payload = {
            "onsets": int((subset_mask & (table["jitter_ms"] == 0)).sum()),
            "rows": int(subset_mask.sum()),
            "jitter": table["jitter"],
            "jittered_rows": int((subset["jitter_ms"] != 0).sum()),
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
            "learned": learned_payload,
            "matched_onsets": matched,
        }
        if dataset == "Groove MIDI" and session_map is not None:
            payload["session_split"] = dict(sorted(session_map.items()))
        per_dataset[dataset] = payload
        line = (
            f"{dataset}: validation MAE constant={payload['constant']['validation_mae']:.3f} "
            f"heuristic={payload['heuristic']['validation_mae']:.3f}"
        )
        if "shared" in learned_payload:
            shared_mae = learned_payload["shared"]["variance"]["macro"]["mae"]
            line += f" shared learned held-out MAE mean={shared_mae['mean']:.3f} std={shared_mae['std']:.3f}"
        if "per_instrument" in learned_payload:
            per_mae = learned_payload["per_instrument"]["variance"]["macro"]["mae"]
            line += f" per-instrument mean={per_mae['mean']:.3f} std={per_mae['std']:.3f}"
        print(line, flush=True)

    if transcriber_events is None:
        transcriber_limitation = PRODUCTION_TRANSCRIBER["blocker"]
    else:
        meta = transcriber_events["meta"]
        pinned = bool(meta.get("pinned")) and not meta["non_production"]
        transcriber_limitation = (
            f"Matched onsets use event output from {meta['id']} "
            f"({'pinned production ADTOF' if pinned else 'declared non-production'}); "
            "the ground-truth instrument of the matched event still supplies the "
            "velocity feature context and per-instrument grouping."
        )
    result = {
        "schema_version": 3,
        "target": "per-onset MIDI velocity 1-127, per instrument",
        "velocity_source": "midi-derived (not acoustic dynamics)",
        "feature_names": list(FEATURE_NAMES),
        "instruments": instruments,
        "seed": args.seed,
        "seeds": seeds,
        "histogram_edges": list(HISTOGRAM_EDGES),
        "groove_session_split": session_map,
        "datasets": per_dataset,
        "limitations": [
            "BabySlakh audio is synthesised from MIDI, so velocity is partly a rendering artefact.",
            "Groove MIDI velocity is the performer's MIDI velocity, not a measured acoustic force.",
            "Overlapping simultaneous hits share one audio window, so per-onset amplitude is ambiguous.",
            "Per-instrument learned models fall back to the shared model when development or "
            "validation support is below the documented thresholds; fallbacks are recorded.",
            "Seed variance is population variance across the listed seeds; deterministic models "
            "can legitimately report zero variance.",
            "Onset-time jitter is applied to development onsets only and drawn from a discrete "
            "uniform grid; validation and held-out onsets are unchanged. Jittered rows inflate "
            "development support, so per-instrument support thresholds count them.",
            "The matched-onset view is bounded by the detector's detection errors and the 50 ms "
            "matching tolerance, and the matched subset is biased towards onsets the detector finds. "
            "When --transcriber-events is not supplied it uses the non-production "
            "reference-spectral-flux detector.",
            transcriber_limitation,
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    if args.markdown:
        args.markdown.write_text(render_markdown(result))
    print(f"wrote {args.output}")
    return 0


def _mean_std(stat: dict) -> str:
    if stat.get("mean") is None:
        return "n/a"
    return f"{stat['mean']:.2f} ± {stat['std']:.2f}"


def render_markdown(result: dict) -> str:
    lines = [
        "# Velocity-estimation baseline",
        "",
        f"Target: {result['target']}. Velocity source: {result['velocity_source']}.",
        f"Seeds: {result['seeds']}.",
        "",
    ]
    for dataset, payload in result["datasets"].items():
        jitter = payload.get("jitter", {"enabled": False})
        jitter_line = (
            f" Jitter: {jitter.get('distribution')} over {jitter.get('grid_ms')} ms, "
            f"{jitter.get('replicates')} replicate(s), seed {jitter.get('seed')}, "
            f"{payload.get('jittered_rows', 0)} development rows."
            if jitter.get("enabled")
            else " Jitter: disabled."
        )
        lines += [
            f"## {dataset}",
            "",
            f"Onsets: {payload['onsets']} ({payload.get('rows', payload['onsets'])} rows). "
            f"Split counts: {payload['split_counts']}.{jitter_line}",
            "",
            "| Estimator | Validation MAE | Held-out MAE | Held-out RMSE | Held-out macro r |",
            "| --- | --- | --- | --- | --- |",
        ]
        for name in ("constant", "heuristic"):
            held = payload[name]["held_out"]["summary"]
            lines.append(
                f"| {name} | {_fmt(payload[name]['validation_mae'])} | {_fmt(held['mae'])} | "
                f"{_fmt(held['rmse'])} | {_fmt(held['macro_pearson'])} |"
            )
        for scope, label in (("shared", "learned shared"), ("per_instrument", "learned per-instrument")):
            if scope not in payload["learned"]:
                continue
            variance = payload["learned"][scope]["variance"]["macro"]
            validation = payload["learned"][scope]["seed_runs"][0]["validation_mae"]
            lines.append(
                f"| {label} | {_fmt(validation)} | {_mean_std(variance['mae'])} | "
                f"{_mean_std(variance['rmse'])} | {_mean_std(variance['macro_pearson'])} |"
            )
        if "per_instrument" in payload["learned"]:
            lines += [
                "",
                "Per-instrument held-out metrics for the per-instrument learned model "
                "(mean ± std across seeds):",
                "",
                "| Instrument | Support | MAE | RMSE | Pearson r |",
                "| --- | --- | --- | --- | --- |",
            ]
            for instrument, metrics in sorted(
                payload["learned"]["per_instrument"]["variance"]["per_instrument"].items()
            ):
                lines.append(
                    f"| {instrument} | {metrics['support']} | {_mean_std(metrics['mae'])} | "
                    f"{_mean_std(metrics['rmse'])} | {_mean_std(metrics['pearson'])} |"
                )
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
                lines.append(
                    f"| {name} | {_fmt(summary['mae'])} | {_fmt(summary['rmse'])} | "
                    f"{_fmt(summary['macro_pearson'])} |"
                )
            attribution = matched.get("onset_attribution") or {}
            error = attribution.get("onset_error_ms") or {}
            labelled = (attribution.get("instrument") or {})
            lines += [
                "",
                f"Onset attribution: {attribution.get('matched', 0)} matched pairs, "
                f"bias {_fmt(error.get('bias'))} ms, mean |error| {_fmt(error.get('mean_abs'))} ms, "
                f"P90 {_fmt(error.get('p90_abs'))} ms, max {_fmt(error.get('max_abs'))} ms; "
                f"detector instrument agreement "
                f"{_fmt(labelled.get('agreement'))} over {labelled.get('labelled', 0)} labelled pairs.",
            ]
            for name in ("constant", "heuristic", "learned"):
                per_instrument = matched["estimators"][name]["per_instrument"]
                lines += [
                    "",
                    f"Matched per-instrument metrics, {name}:",
                    "",
                    "| Instrument | Support | MAE | RMSE | Pearson r |",
                    "| --- | --- | --- | --- | --- |",
                ]
                for instrument, metrics in sorted(per_instrument.items()):
                    lines.append(
                        f"| {instrument} | {metrics['support']} | {_fmt(metrics['mae'])} | "
                        f"{_fmt(metrics['rmse'])} | {_fmt(metrics['pearson'])} |"
                    )
        lines.append("")
    lines += ["## Limitations", ""] + [f"- {item}" for item in result["limitations"]] + [""]
    return "\n".join(lines)


def _fmt(value) -> str:
    return "n/a" if value is None else f"{float(value):.2f}"


if __name__ == "__main__":
    raise SystemExit(main())
