"""Unit tests for the per-track before/after reporting in aggregate_e2e.

The browser protocol itself needs the pinned MDB audio, annotations and ONNX
models, so it cannot run in a model-free checkout. These tests cover the part
that can run anywhere: given per-track metrics JSON, the markdown table must
show absolute native (before) and product (after) macro F1 for both the drum
stem and the mixture, not only the mixture-minus-stem deltas.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import aggregate_e2e


def _view(macro_f1: float | None, native_f1: float | None) -> dict:
    view = {
        "macro_f1": macro_f1,
        "true_positives": 3,
        "false_positives": 1,
        "misses": 2,
        "onset_abs_error_median": 10.0,
        "onset_abs_error_p95": 20.0,
        "per_instrument": {},
    }
    if native_f1 is not None:
        view["native_taxonomy_view"] = {
            "macro_f1": native_f1,
            "per_instrument": {},
        }
    return view


def _metrics(track: str, stem: tuple[float, float], mixture: tuple[float, float]) -> dict:
    return {
        "track": track,
        "audio_seconds": 12.5,
        "browser": {
            "timing": "end-to-end 5.0 s; separation 2.0 s; adtof 1.0 s; model load 0.5 s",
            "heap": "100.0 MiB WASM linear memory; 8.0 MiB page JS heap",
        },
        "separation": {
            "drums_si_sdr": -3.0,
            "drumless_si_sdr": 4.0,
            "residual_drums_db": -12.0,
            "non_drum_damage_lsd_db": 6.0,
            "alignment": {
                "drums_si_sdr_aligned_aux": -2.0,
                "drumless_si_sdr_aligned_aux": 3.0,
                "mixture_vs_drum_stem_lag_ms": 1.5,
            },
        },
        "transcription": {
            "drum_stem": _view(*stem),
            "mixture": _view(*mixture),
        },
        "network": {"requests": 4, "external": [], "requests_with_body": []},
        "reference_events": 20,
    }


class PerTrackBeforeAfterTest(unittest.TestCase):
    def _markdown(self, payloads: list[dict]) -> str:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = []
            for payload in payloads:
                path = root / f"{payload['track']}.json"
                path.write_text(json.dumps(payload))
                files.append(path)
            return aggregate_e2e.markdown(aggregate_e2e.aggregate(files))

    def test_table_reports_absolute_native_and_product_f1(self) -> None:
        text = self._markdown(
            [_metrics("TrackA", stem=(0.70, 0.60), mixture=(0.80, 0.65))]
        )
        self.assertIn("Native stem F1", text)
        self.assertIn("Native mixture F1", text)
        self.assertIn("Product stem F1", text)
        self.assertIn("Product mixture F1", text)
        row = next(line for line in text.splitlines() if line.startswith("| TrackA |"))
        # Native (before) values come first, then product (after) values.
        self.assertEqual(
            row.split("|")[5:9],
            [" 0.6000 ", " 0.6500 ", " 0.7000 ", " 0.8000 "],
        )
        self.assertEqual(row.split("|")[9:11], [" 0.0500 ", " 0.1000 "])

    def test_rows_stay_per_track(self) -> None:
        text = self._markdown(
            [
                _metrics("TrackB", stem=(0.40, 0.30), mixture=(0.45, 0.35)),
                _metrics("TrackC", stem=(0.90, 0.80), mixture=(0.85, 0.75)),
            ]
        )
        rows = {
            line.split("|")[1].strip(): line.split("|")[5:9]
            for line in text.splitlines()
            if line.startswith("| Track")
        }
        self.assertEqual(rows["TrackB"], [" 0.3000 ", " 0.3500 ", " 0.4000 ", " 0.4500 "])
        self.assertEqual(rows["TrackC"], [" 0.8000 ", " 0.7500 ", " 0.9000 ", " 0.8500 "])


if __name__ == "__main__":
    unittest.main()
