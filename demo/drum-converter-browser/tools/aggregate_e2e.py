#!/usr/bin/env python3
"""Aggregate per-track e2e_mdb + analyze_e2e metrics across MDB recordings.

The single-track analyzer treats each run as evidence on its own. This tool
keeps that per-track evidence and adds the cross-track summary an MVP decision
needs: mean and spread for separation, transcription and browser cost, the
mixture-vs-stem direction per track and in aggregate, pooled support counts, and
the before/after taxonomy comparison (native crash/ride labels versus the
explicit merged cymbal product class, with tom kept as a distinct generic
class).

Usage:
    python tools/aggregate_e2e.py /tmp/e2e/*/metrics.json \
      --json-out /tmp/e2e/aggregate.json --markdown-out /tmp/e2e/aggregate.md

Only the metrics JSON files are read; audio, MIDI and WAV artifacts stay
outside the checkout.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path


def _parse_timing(text: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for label, value in re.findall(r"([A-Za-z][A-Za-z0-9 -]*?) ([\d.]+) s", text or ""):
        key = label.strip().lower().replace(" ", "_")
        values.setdefault(key, float(value))
    return values


def _parse_heap(text: str) -> dict[str, float]:
    patterns = {
        "wasm_mib": r"([\d.]+) MiB WASM linear memory",
        "page_heap_mib": r"([\d.]+) MiB page JS heap",
        "worker_heap_mib": r"([\d.]+) MiB worker JS heap",
    }
    values: dict[str, float] = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, text or "")
        if match:
            values[key] = float(match.group(1))
    return values


def _summary(values: list[float]) -> dict[str, float] | None:
    clean = [float(value) for value in values if value is not None and math.isfinite(value)]
    if not clean:
        return None
    mean = sum(clean) / len(clean)
    variance = sum((value - mean) ** 2 for value in clean) / len(clean)
    ordered = sorted(clean)
    return {
        "n": len(clean),
        "mean": mean,
        "std": math.sqrt(variance),
        "min": ordered[0],
        "median": ordered[len(ordered) // 2] if len(ordered) % 2 else (ordered[len(ordered) // 2 - 1] + ordered[len(ordered) // 2]) / 2,
        "max": ordered[-1],
    }


def _pool_per_instrument(views: list[dict]) -> dict[str, dict[str, float]]:
    pooled: dict[str, dict[str, float]] = {}
    for view in views:
        for name, score in view.get("per_instrument", {}).items():
            entry = pooled.setdefault(
                name,
                {"support": 0, "predicted": 0, "true_positives": 0, "false_positives": 0, "misses": 0},
            )
            for key in entry:
                entry[key] += score.get(key, 0)
    for entry in pooled.values():
        tp, fp, misses = entry["true_positives"], entry["false_positives"], entry["misses"]
        entry["precision"] = tp / (tp + fp) if tp + fp else 0.0
        entry["recall"] = tp / (tp + misses) if tp + misses else 0.0
        entry["f1"] = (
            2 * entry["precision"] * entry["recall"] / (entry["precision"] + entry["recall"])
            if entry["precision"] + entry["recall"]
            else 0.0
        )
    return pooled


def _metric(separation: dict, name: str) -> float | None:
    value = separation.get(name)
    return float(value) if isinstance(value, (int, float)) else None


def aggregate(files: list[Path]) -> dict:
    tracks = []
    for path in sorted(files):
        metrics = json.loads(path.read_text())
        transcription = metrics["transcription"]
        timing = _parse_timing(metrics["browser"]["timing"])
        heap = _parse_heap(metrics["browser"]["heap"])
        separation = metrics["separation"]
        row = {
            "track": metrics["track"],
            "audio_seconds": metrics["audio_seconds"],
            "separation": {
                "drums_si_sdr": _metric(separation, "drums_si_sdr"),
                "drumless_si_sdr": _metric(separation, "drumless_si_sdr"),
                "residual_drums_db": _metric(separation, "residual_drums_db"),
                "non_drum_damage_lsd_db": _metric(separation, "non_drum_damage_lsd_db"),
                "drums_si_sdr_aligned_aux": separation["alignment"]["drums_si_sdr_aligned_aux"],
                "drumless_si_sdr_aligned_aux": separation["alignment"]["drumless_si_sdr_aligned_aux"],
                "alignment_lag_ms": separation["alignment"]["mixture_vs_drum_stem_lag_ms"],
            },
            "transcription": {},
            "browser": {
                "end_to_end_seconds": timing.get("end-to-end"),
                "separation_seconds": timing.get("separation"),
                "adtof_seconds": timing.get("adtof"),
                "model_load_seconds": timing.get("model_load"),
                **heap,
            },
            "network": {
                "requests": metrics["network"]["requests"],
                "external": len(metrics["network"]["external"]),
                "requests_with_body": len(metrics["network"]["requests_with_body"]),
            },
            "reference_events": metrics["reference_events"],
        }
        for view in ("drum_stem", "mixture"):
            entry = transcription[view]
            native = entry.get("native_taxonomy_view", {})
            row["transcription"][view] = {
                "macro_f1": entry["macro_f1"],
                "macro_f1_native": native.get("macro_f1"),
                "true_positives": entry["true_positives"],
                "false_positives": entry["false_positives"],
                "misses": entry["misses"],
                "onset_abs_error_median": entry["onset_abs_error_median"],
                "onset_abs_error_p95": entry["onset_abs_error_p95"],
            }
        stem = row["transcription"]["drum_stem"]["macro_f1"]
        mixture = row["transcription"]["mixture"]["macro_f1"]
        stem_n = row["transcription"]["drum_stem"]["macro_f1_native"]
        mixture_n = row["transcription"]["mixture"]["macro_f1_native"]
        row["mixture_minus_stem_f1"] = mixture - stem
        row["mixture_minus_stem_f1_native"] = (
            mixture_n - stem_n if mixture_n is not None and stem_n is not None else None
        )
        tracks.append(row)

    def values(path: str) -> list[float]:
        current: object = tracks
        for part in path.split("."):
            current = [item.get(part) if isinstance(item, dict) else None for item in current]
        return [value for value in current if isinstance(value, (int, float))]

    metric_paths = [
        "separation.drums_si_sdr",
        "separation.drumless_si_sdr",
        "separation.residual_drums_db",
        "separation.non_drum_damage_lsd_db",
        "separation.drums_si_sdr_aligned_aux",
        "separation.drumless_si_sdr_aligned_aux",
        "separation.alignment_lag_ms",
        "transcription.drum_stem.macro_f1",
        "transcription.mixture.macro_f1",
        "transcription.drum_stem.macro_f1_native",
        "transcription.mixture.macro_f1_native",
        "mixture_minus_stem_f1",
        "mixture_minus_stem_f1_native",
        "browser.end_to_end_seconds",
        "browser.separation_seconds",
        "browser.adtof_seconds",
        "browser.model_load_seconds",
        "browser.wasm_mib",
        "browser.page_heap_mib",
    ]
    aggregate_summary = {path: _summary(values(path)) for path in metric_paths}

    payloads = {path: json.loads(path.read_text()) for path in sorted(files)}
    views_product = {
        view: [payload["transcription"][view] for payload in payloads.values()]
        for view in ("drum_stem", "mixture")
    }
    views_native = {
        view: [
            payload["transcription"][view]["native_taxonomy_view"]
            for payload in payloads.values()
        ]
        for view in ("drum_stem", "mixture")
    }

    native_direction = [_direction(row, "macro_f1_native") for row in tracks]
    product_direction = [_direction(row, "macro_f1") for row in tracks]
    taxonomy = {
        "note": (
            "Product view is primary: ADTOF's CY+RD activation is one explicit merged cymbal class, "
            "so reference crash and ride are pooled. Tom is a distinct generic class and is never "
            "suppressed. The native view is the before comparison and keeps crash/ride separate."
        ),
        "product": {
            view: {
                "pooled_per_instrument": _pool_per_instrument(views_product[view]),
                "macro_f1_mean": _summary([view_metrics["macro_f1"] for view_metrics in views_product[view]]),
            }
            for view in views_product
        },
        "native_before": {
            view: {
                "pooled_per_instrument": _pool_per_instrument(views_native[view]),
                "macro_f1_mean": _summary([view_metrics["macro_f1"] for view_metrics in views_native[view]]),
            }
            for view in views_native
        },
        "cymbal_support_total_product": sum(
            view_metrics.get("per_instrument", {}).get("cymbal", {}).get("support", 0)
            for view in views_product.values()
            for view_metrics in view
        ),
        "ride_support_total_native": sum(
            view_metrics.get("per_instrument", {}).get("ride", {}).get("support", 0)
            for view in views_native.values()
            for view_metrics in view
        ),
        "crash_false_positives_native": sum(
            view_metrics.get("per_instrument", {}).get("crash", {}).get("false_positives", 0)
            for view in views_native.values()
            for view_metrics in view
        ),
        "tom_false_positives_product": sum(
            view_metrics.get("per_instrument", {}).get("tom", {}).get("false_positives", 0)
            for view in views_product.values()
            for view_metrics in view
        ),
    }

    return {
        "track_count": len(tracks),
        "tracks": tracks,
        "aggregate": aggregate_summary,
        "direction": {
            "definition": "mixture minus drum stem macro F1; positive is mixture better",
            "per_track_product": product_direction,
            "per_track_native": native_direction,
            "product_mean": _summary([value for value in product_direction if value is not None]),
            "native_mean": _summary([value for value in native_direction if value is not None]),
            "product_consistent": len({value > 0 for value in product_direction if value is not None}) == 1,
            "native_consistent": len({value > 0 for value in native_direction if value is not None}) == 1,
        },
        "taxonomy": taxonomy,
    }


def _direction(row: dict, key: str) -> float | None:
    stem = row["transcription"]["drum_stem"][key]
    mixture = row["transcription"]["mixture"][key]
    return mixture - stem if mixture is not None and stem is not None else None


def _format(summary: dict[str, float] | None, digits: int = 2) -> str:
    if not summary:
        return "n/a"
    return (
        f"{summary['mean']:.{digits}f} ± {summary['std']:.{digits}f} "
        f"[{summary['min']:.{digits}f}, {summary['max']:.{digits}f}] n={summary['n']}"
    )


def markdown(result: dict) -> str:
    lines = [
        f"# Aggregate browser E2E metrics ({result['track_count']} MDB tracks)",
        "",
        "Mean ± population SD [min, max]. SI-SDR and F1: higher is better; residual drums and LSD: lower is better.",
        "",
        "| Metric | Mean ± SD [min, max] |",
        "| --- | --- |",
    ]
    labels = {
        "separation.drums_si_sdr": "Drums SI-SDR (dB)",
        "separation.drumless_si_sdr": "Drumless SI-SDR (dB)",
        "separation.residual_drums_db": "Residual drums (dB)",
        "separation.non_drum_damage_lsd_db": "Non-drum LSD (dB)",
        "separation.drums_si_sdr_aligned_aux": "Drums SI-SDR, aligned aux (dB)",
        "separation.drumless_si_sdr_aligned_aux": "Drumless SI-SDR, aligned aux (dB)",
        "separation.alignment_lag_ms": "Alignment lag (ms)",
        "transcription.drum_stem.macro_f1": "Macro F1, drum stem, product cymbal",
        "transcription.mixture.macro_f1": "Macro F1, mixture, product cymbal",
        "transcription.drum_stem.macro_f1_native": "Macro F1, drum stem, native (before)",
        "transcription.mixture.macro_f1_native": "Macro F1, mixture, native (before)",
        "mixture_minus_stem_f1": "Mixture − stem F1, product",
        "mixture_minus_stem_f1_native": "Mixture − stem F1, native",
        "browser.end_to_end_seconds": "End-to-end (s)",
        "browser.separation_seconds": "Separation (s)",
        "browser.adtof_seconds": "ADTOF, both views (s)",
        "browser.model_load_seconds": "Model load (s)",
        "browser.wasm_mib": "WASM memory (MiB)",
        "browser.page_heap_mib": "Page JS heap (MiB)",
    }
    for path, label in labels.items():
        lines.append(f"| {label} | {_format(result['aggregate'].get(path))} |")

    lines += [
        "",
        "## Per track",
        "",
        "Native is the before view (crash and ride separate); product is the after view "
        "(merged cymbal, generic tom). Absolute macro F1 is shown for both views.",
        "",
        "| Track | Seconds | Drums SI-SDR | Drumless SI-SDR | Native stem F1 | Native mixture F1 | Product stem F1 | Product mixture F1 | Native mix−stem | Product mix−stem | E2E s | WASM MiB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["tracks"]:
        def number(value: float | None, digits: int = 2) -> str:
            return "n/a" if value is None else f"{value:.{digits}f}"

        transcription = row["transcription"]
        lines.append(
            "| {track} | {audio:.1f} | {drums} | {drumless} | {stem_before} | {mix_before} | {stem_after} | {mix_after} | {delta_before} | {delta_after} | {e2e} | {wasm} |".format(
                track=row["track"],
                audio=row["audio_seconds"],
                drums=number(row["separation"]["drums_si_sdr"]),
                drumless=number(row["separation"]["drumless_si_sdr"]),
                stem_before=number(transcription["drum_stem"]["macro_f1_native"], 4),
                mix_before=number(transcription["mixture"]["macro_f1_native"], 4),
                stem_after=number(transcription["drum_stem"]["macro_f1"], 4),
                mix_after=number(transcription["mixture"]["macro_f1"], 4),
                delta_before=number(row["mixture_minus_stem_f1_native"], 4),
                delta_after=number(row["mixture_minus_stem_f1"], 4),
                e2e=number(row["browser"]["end_to_end_seconds"]),
                wasm=number(row["browser"].get("wasm_mib"), 1),
            )
        )
    direction = result["direction"]
    lines += [
        "",
        "## Mixture-vs-stem direction",
        "",
        f"- Product per track: {direction['per_track_product']}",
        f"- Product mean: {_format(direction['product_mean'], 4)}; consistent sign: {direction['product_consistent']}",
        f"- Native per track: {direction['per_track_native']}",
        f"- Native mean: {_format(direction['native_mean'], 4)}; consistent sign: {direction['native_consistent']}",
        "",
        "## Taxonomy effects",
        "",
        result["taxonomy"]["note"],
        "",
        "| View | Instrument | Support | Predicted | TP | FP | Misses | Precision | Recall | F1 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group in ("product", "native_before"):
        for view in ("drum_stem", "mixture"):
            for name, score in result["taxonomy"][group][view]["pooled_per_instrument"].items():
                lines.append(
                    f"| {group}/{view} | {name} | {int(score['support'])} | {int(score['predicted'])} | "
                    f"{int(score['true_positives'])} | {int(score['false_positives'])} | "
                    f"{int(score['misses'])} | {score['precision']:.3f} | {score['recall']:.3f} | {score['f1']:.3f} |"
                )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="+", type=Path)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    args = parser.parse_args()
    files = []
    for path in args.metrics:
        files.extend(sorted(path.glob("*/metrics.json")) if path.is_dir() else [path])
    if not files:
        raise SystemExit("no metrics JSON files found")
    result = aggregate(files)
    text = json.dumps(result, indent=2) + "\n"
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text)
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown(result))
    print(markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
