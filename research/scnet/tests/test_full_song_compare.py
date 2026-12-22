#!/usr/bin/env python3
"""Offline contract tests for the full-song SCNet comparison.

No checkpoint, ONNX graph, audio dataset or Open-Unmix weights are needed.
Run with::

    python3 -m unittest discover -s research/scnet/tests -v
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))

import compare_full_song as compare  # noqa: E402

REPO = HERE.parents[3]
FIXTURE = HERE.parent / "fixtures" / "fixture-song.json"
OPENUNMIX_DRUMS = (
    REPO / "research" / "separation-strategy" / "logs" / "openunmix-mdb-quality-drums0.json"
)
OPENUNMIX_FOUR = (
    REPO / "research" / "separation-strategy" / "logs" / "openunmix-mdb-quality-4target.json"
)


def identity_separator(segment: np.ndarray) -> np.ndarray:
    return np.repeat(segment[None, :, :], len(compare.SOURCE_ORDER), axis=0)


class SegmentationTest(unittest.TestCase):
    def test_pinned_window_contract(self):
        metadata = compare.load_metadata()
        self.assertEqual(compare.configured_source_order(metadata), compare.SOURCE_ORDER)
        self.assertEqual(compare.model_window_samples(metadata), 132300)

    def test_plan_covers_a_non_divisible_tail(self):
        plan = compare.plan_segments(5000, 2048, 1024)
        self.assertEqual(plan.starts, [0, 1024, 2048, 2952])
        self.assertEqual(plan.padded_tail_samples, 0)
        self.assertEqual(plan.segments, 4)
        self.assertGreater(plan.coverage_min, 0.0)
        self.assertEqual(plan.total, 5000)

    def test_short_signal_is_padded_to_one_window(self):
        plan = compare.plan_segments(700, 2048, 1024)
        self.assertEqual(plan.starts, [0])
        self.assertEqual(plan.padded_tail_samples, 2048 - 700)

    def test_identity_overlap_add_is_exact_and_keeps_the_length(self):
        rng = np.random.default_rng(7)
        signal = rng.standard_normal((2, 5000), dtype=np.float32)
        result = compare.segmented_separate(identity_separator, signal, 2048, 1024)
        self.assertEqual(result.stems.shape, (4, 2, 5000))
        self.assertEqual(set(result.segment_input_lengths), {2048})
        for source in range(4):
            np.testing.assert_allclose(result.stems[source], signal, atol=2e-6)

    def test_separator_never_receives_the_full_song(self):
        seen: list[int] = []

        def recorder(segment: np.ndarray) -> np.ndarray:
            seen.append(int(segment.shape[1]))
            return identity_separator(segment)

        signal = np.zeros((2, 5000), dtype=np.float32)
        compare.segmented_separate(recorder, signal, 2048, 1024)
        self.assertEqual(set(seen), {2048})
        self.assertNotIn(5000, seen)

    def test_full_song_is_rejected_by_the_fixed_window_guard(self):
        with self.assertRaisesRegex(compare.ComparisonError, "do not feed"):
            compare.fixed_window_guard(132300, 30 * 44100)

    def test_seam_statistic_detects_a_boundary_step(self):
        plan = compare.plan_segments(5000, 2048, 1024)
        stems = np.zeros((4, 2, 5000), dtype=np.float32)
        stems[:, :, plan.starts[1] :] = 1.0
        stats = compare.seam_stats(stems, plan)
        self.assertGreater(stats["max_step_ratio_db"], 20.0)
        clean = compare.seam_stats(np.zeros_like(stems), plan)
        self.assertLess(clean["max_step_ratio_db"], 1.0)


class SourceOrderTest(unittest.TestCase):
    def setUp(self):
        self.known = compare.make_order_probe_signals(2048, 8000)

    def test_exact_output_matches_order_and_stereo_layout(self):
        analysis = compare.source_order_analysis(self.known, self.known)
        self.assertTrue(analysis["order_ok"])
        self.assertTrue(analysis["channel_layout_ok"])
        for row in analysis["per_source"]:
            self.assertAlmostEqual(row["gain"], 1.0, places=5)

    def test_scaled_output_still_matches_but_gain_is_reported(self):
        analysis = compare.source_order_analysis(2.5 * self.known, self.known)
        self.assertTrue(analysis["order_ok"])
        for row in analysis["per_source"]:
            self.assertAlmostEqual(row["gain"], 2.5, places=5)

    def test_deliberate_permutation_is_detected(self):
        permuted = self.known[[2, 0, 3, 1]]
        analysis = compare.source_order_analysis(permuted, self.known)
        self.assertFalse(analysis["order_ok"])
        self.assertEqual([row["matches"] for row in analysis["per_source"]], [False] * 4)

    def test_swapped_stereo_channels_are_detected(self):
        swapped = self.known[:, ::-1, :]
        analysis = compare.source_order_analysis(swapped, self.known)
        self.assertFalse(analysis["channel_layout_ok"])

    def test_known_probe_signals_prove_order_and_gain(self):
        known = compare.make_order_probe_signals(2048, 8000)
        probe = compare.probe_source_order(
            lambda segment: 1.3 * known,
            2048,
            8000,
            known_signals=known,
        )
        self.assertTrue(probe["analysis"]["order_ok"])
        self.assertTrue(probe["analysis"]["channel_layout_ok"])
        for row in probe["analysis"]["per_source"]:
            self.assertAlmostEqual(row["gain"], 1.3, places=5)
        self.assertFalse(probe["deliberately_permuted_output"]["order_ok"])

    def test_probe_always_reports_the_permuted_control(self):
        probe = compare.probe_source_order(
            lambda segment: np.stack(
                [segment * (0.5 + 0.1 * index) for index in range(4)]
            ),
            2048,
            8000,
        )
        self.assertIn("analysis", probe)
        self.assertFalse(probe["deliberately_permuted_output"]["order_ok"])


class NativeContextTest(unittest.TestCase):
    def test_pointwise_context_matches_segmented_output(self):
        rng = np.random.default_rng(11)
        signal = rng.standard_normal((2, 5000), dtype=np.float32)
        result = compare.segmented_separate(identity_separator, signal, 2048, 1024)
        native = np.repeat(signal[None, :, :], 4, axis=0)
        comparison = compare.compare_native_reference(native, result.stems)
        self.assertLess(comparison["max_abs_error"], 3e-6)
        for source in compare.SOURCE_ORDER:
            self.assertAlmostEqual(
                comparison["per_source"][source]["gain_segmented_vs_native"],
                1.0,
                places=5,
            )

    def test_context_dependent_model_is_reported_not_hidden(self):
        rng = np.random.default_rng(13)
        signal = rng.standard_normal((2, 5000), dtype=np.float32)

        def context(segment: np.ndarray) -> np.ndarray:
            ramp = 1.0 + 0.5 * np.linspace(0.0, 1.0, segment.shape[-1])
            return np.stack([segment * ramp for _ in range(4)])

        result = compare.segmented_separate(context, signal, 2048, 1024)
        native = np.stack([signal * (1.0 + 0.5 * np.linspace(0.0, 1.0, signal.shape[-1]))] * 4)
        comparison = compare.compare_native_reference(native, result.stems)
        self.assertGreater(comparison["max_abs_error"], 1e-3)
        for source in compare.SOURCE_ORDER:
            self.assertIsNotNone(comparison["per_source"][source]["si_sdr"])


class MetricsTest(unittest.TestCase):
    def setUp(self):
        self.fixture = compare.make_fixture_song()
        self.mixture = self.fixture["mixture"]
        self.stems = self.fixture["sources"]

    def test_additive_sources_reconstruct_the_mixture(self):
        metrics = compare.compute_song_metrics(
            self.mixture,
            self.stems,
            self.fixture["reference_drums"],
            sample_rate=self.fixture["sample_rate"],
        )
        reconstruction = metrics["mixture_reconstruction"]
        self.assertLess(reconstruction["max_abs_error"], 2e-7)
        self.assertAlmostEqual(reconstruction["gain_sum_vs_mixture"], 1.0, places=5)
        self.assertTrue(math.isinf(metrics["separation"]["drums_si_sdr"]))
        self.assertTrue(math.isinf(metrics["separation"]["drumless_si_sdr"]))
        self.assertIn("secondary", metrics)
        self.assertIn("aligned", metrics["secondary"])
        self.assertIn("mono", metrics["secondary"])

    def test_primary_metrics_are_independent_of_the_aligned_secondary_view(self):
        metrics = compare.compute_song_metrics(
            self.mixture,
            self.stems,
            self.fixture["reference_drums"],
            sample_rate=self.fixture["sample_rate"],
        )
        direct = compare.evaluate_separation(
            {
                "drums": self.stems[0],
                "drumless": self.mixture - self.stems[0],
            },
            {
                "drums": self.fixture["reference_drums"],
                "drumless": self.mixture - self.fixture["reference_drums"],
            },
        ).to_dict()
        for key in (
            "drums_si_sdr",
            "drumless_si_sdr",
            "residual_drums_db",
            "non_drum_damage_lsd_db",
        ):
            self.assertEqual(metrics["separation"][key], direct[key])

    def test_clipping_is_reported_per_source(self):
        loud = self.stems.copy()
        loud[0, 0, 10] = 1.5
        stats = compare.clipping_stats(
            {"drums": loud[0], "mixture": self.mixture}
        )
        self.assertEqual(stats["drums"]["samples_abs_gt_1"], 1)
        self.assertAlmostEqual(stats["drums"]["peak_abs"], 1.5, places=5)

    def test_delayed_drums_are_reported_as_quality_not_runtime(self):
        delayed = np.roll(self.stems, 100, axis=-1)
        metrics = compare.compute_song_metrics(
            self.mixture,
            delayed,
            self.fixture["reference_drums"],
            sample_rate=self.fixture["sample_rate"],
        )
        self.assertIsNotNone(metrics["separation"]["drums_si_sdr"])
        self.assertIsNotNone(
            metrics["secondary"]["aligned"]["aligned_drums_si_sdr"]
        )


class ReportSchemaTest(unittest.TestCase):
    def setUp(self):
        self.report = compare.fixture_report()

    def test_fixture_report_is_valid_and_deterministic(self):
        compare.validate_report(self.report)
        self.assertEqual(self.report, compare.fixture_report())
        self.assertTrue(self.report["complete"])
        self.assertFalse(self.report["winner"]["declared"])

    def test_input_hashes_are_identical_between_runs(self):
        first = compare.fixture_report()["inputs"]["songs"]
        second = compare.fixture_report()["inputs"]["songs"]
        self.assertEqual(first, second)
        self.assertEqual(
            first, self.report["inputs"]["songs"]
        )

    def test_incomplete_run_cannot_declare_a_winner(self):
        report = copy.deepcopy(self.report)
        song = report["songs"][0]
        song["status"] = "runtime_failure"
        song["failure"] = {"kind": "runtime", "type": "ComparisonError", "message": "boom"}
        report["complete"] = False
        report["winner"] = {
            "declared": True,
            "model": "scnet",
            "scores": {"scnet": 1.0, "openunmix": 0.0},
        }
        with self.assertRaisesRegex(compare.ComparisonError, "incomplete run"):
            compare.validate_report(report)

    def test_winner_is_not_declared_for_an_incomplete_run(self):
        songs = [
            {"track_id": "a", "status": "runtime_failure"},
            {"track_id": "b", "status": "ok"},
        ]
        winner = compare.select_winner(songs, complete=False)
        self.assertFalse(winner["declared"])
        self.assertIn("incomplete", winner["reason"])

    def test_quality_result_can_still_declare_a_winner_when_complete(self):
        songs = [
            {
                "track_id": "a",
                "status": "ok",
                "openunmix_comparison": {
                    "status": "ok",
                    "scnet_mono": {"drums_si_sdr": -20.0},
                    "openunmix": {"drums_si_sdr": -10.0},
                },
            }
        ]
        winner = compare.select_winner(songs, complete=True)
        self.assertTrue(winner["declared"])
        self.assertEqual(winner["model"], "openunmix")

    def test_mismatched_input_hash_is_rejected(self):
        report = copy.deepcopy(self.report)
        hashes = dict(report["inputs"]["songs"]["fixture"])
        hashes["mixture"] = "0" * 64
        report["inputs"]["songs"]["fixture"] = hashes
        with self.assertRaisesRegex(compare.ComparisonError, "input hashes differ"):
            compare.validate_report(report)

    def test_duplicate_track_is_rejected(self):
        report = copy.deepcopy(self.report)
        report["songs"].append(copy.deepcopy(report["songs"][0]))
        with self.assertRaisesRegex(compare.ComparisonError, "duplicate track"):
            compare.validate_report(report)

    def test_report_is_strict_json(self):
        text = json.dumps(compare.json_safe(self.report), allow_nan=False)
        self.assertNotIn("Infinity", text)
        self.assertNotIn("NaN", text)


class OpenUnmixBaselineTest(unittest.TestCase):
    def test_unchanged_drums_only_baseline_is_accepted(self):
        baseline = compare.load_openunmix_baseline(OPENUNMIX_DRUMS)
        self.assertEqual(baseline["configuration"]["targets"], ["drums"])
        self.assertEqual(len(baseline["tracks"]), 11)

    def test_four_target_baseline_is_rejected(self):
        with self.assertRaisesRegex(compare.ComparisonError, "drums-only"):
            compare.load_openunmix_baseline(OPENUNMIX_FOUR)

    def test_join_keeps_the_two_models_separate(self):
        baseline = compare.load_openunmix_baseline(OPENUNMIX_DRUMS)
        track = next(iter(baseline["tracks"]))
        entry = baseline["tracks"][track]
        joined = compare.join_openunmix(
            {
                "drums_si_sdr": entry["separation"]["drums_si_sdr"] + 1.0,
                "drumless_si_sdr": entry["separation"]["drumless_si_sdr"],
                "residual_drums_db": entry["separation"]["residual_drums_db"],
                "non_drum_damage_lsd_db": entry["separation"]["non_drum_damage_lsd_db"],
            },
            entry,
        )
        self.assertEqual(joined["status"], "ok")
        self.assertAlmostEqual(
            joined["delta_scnet_minus_openunmix"]["drums_si_sdr"], 1.0, places=5
        )


class MdbRunTest(unittest.TestCase):
    """Run the MDB orchestration with a fake fixed-window graph."""

    class FakeSeparator:
        fail = False

        def __init__(
            self,
            path,
            expected_window,
            source_order=compare.SOURCE_ORDER,
            channels=2,
            input_name=None,
            output_name=None,
        ):
            self.window = int(expected_window)
            self.source_order = tuple(source_order)
            self.channels = int(channels)

        def __call__(self, segment):
            compare.fixed_window_guard(self.window, segment.shape[1])
            if type(self).fail:
                raise compare.ComparisonError("synthetic runtime failure")
            return np.stack(
                [segment * 0.5, segment * 0.2, segment * 0.2, segment * 0.1]
            )

        def run_native(self, samples):
            compare.fixed_window_guard(self.window, samples.shape[1])
            if type(self).fail:
                raise compare.ComparisonError("synthetic runtime failure")
            return np.stack(
                [samples * 0.5, samples * 0.2, samples * 0.2, samples * 0.1]
            )

    def _dataset(self, root: Path) -> tuple[Path, Path, Path]:
        from drum_bench.audio import Audio, save_wav

        rng = np.random.default_rng(21)
        mixture = (0.05 * rng.standard_normal((2, 140000))).astype(np.float32)
        drums = (0.35 * mixture + 0.01 * rng.standard_normal(mixture.shape)).astype(
            np.float32
        )
        (root / "audio").mkdir(parents=True)
        save_wav(root / "audio" / "mix.wav", Audio(mixture, 44100))
        save_wav(root / "audio" / "drums.wav", Audio(drums, 44100))
        manifest = {
            "schema_version": 1,
            "dataset": {
                "name": "MDB Drums",
                "version": "github-test",
                "source_url": "https://example.invalid/mdb",
                "licence": "CC BY-NC-SA 4.0",
                "licence_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
            },
            "dataset_commit": "b29e2d63c3a023506f4bf353c5b2e8a558eed135",
            "tracks": [
                {
                    "id": "MusicDelta_Hendrix",
                    "recording": "MusicDelta_Hendrix",
                    "split": "validation",
                    "files": {
                        "mixture": "audio/mix.wav",
                        "drums": "audio/drums.wav",
                    },
                    "checksums": {
                        "mixture": "sha256:" + compare.sha256_file(root / "audio" / "mix.wav"),
                        "drums": "sha256:" + compare.sha256_file(root / "audio" / "drums.wav"),
                    },
                }
            ],
        }
        manifest_path = root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest))
        model = root / "scnet-3s.onnx"
        model.write_bytes(b"fake fixed graph")
        native = root / "scnet-native.onnx"
        native.write_bytes(b"fake native graph")
        return manifest_path, model, native

    def _args(self, root: Path, manifest: Path, model: Path, native: Path):
        return argparse.Namespace(
            manifest=manifest,
            root=root,
            model=model,
            native_model=native,
            openunmix_baseline=OPENUNMIX_DRUMS,
            metadata=compare.DEFAULT_METADATA,
            track=[],
            hop_samples=132300 // 2,
        )

    def test_complete_mdb_run_joins_the_baseline_and_declares_a_winner(self):
        with tempfile.TemporaryDirectory(
            dir=os.environ.get("RUNNER_TEMP") or None
        ) as tmp:
            root = Path(tmp)
            manifest, model, native = self._dataset(root)
            with mock.patch.object(compare, "OnnxSeparator", self.FakeSeparator):
                report = compare.run_mdb(self._args(root, manifest, model, native))
        compare.validate_report(report)
        self.assertTrue(report["complete"])
        self.assertTrue(report["winner"]["declared"])
        song = report["songs"][0]
        self.assertEqual(song["status"], "ok")
        self.assertEqual(song["segmentation"]["output_samples"], song["samples"])
        self.assertEqual(song["openunmix_comparison"]["status"], "ok")
        self.assertEqual(song["native_context"]["status"], "ok")
        self.assertLess(
            song["native_context"]["comparison"]["max_abs_error"], 1e-3
        )

    def test_runtime_failure_is_distinct_from_quality_and_blocks_a_winner(self):
        with tempfile.TemporaryDirectory(
            dir=os.environ.get("RUNNER_TEMP") or None
        ) as tmp:
            root = Path(tmp)
            manifest, model, native = self._dataset(root)
            with mock.patch.object(compare, "OnnxSeparator", self.FakeSeparator):
                self.FakeSeparator.fail = True
                try:
                    report = compare.run_mdb(
                        self._args(root, manifest, model, native)
                    )
                finally:
                    self.FakeSeparator.fail = False
        compare.validate_report(report)
        self.assertFalse(report["complete"])
        self.assertFalse(report["winner"]["declared"])
        song = report["songs"][0]
        self.assertEqual(song["status"], "runtime_failure")
        self.assertEqual(song["failure"]["kind"], "runtime")
        self.assertNotIn("separation", song)


class CommittedFixtureTest(unittest.TestCase):
    def test_committed_fixture_matches_the_deterministic_generator(self):
        fixture = compare.make_fixture_song()
        plan = compare.plan_segments(
            fixture["mixture"].shape[1], fixture["window"], fixture["window"] // 2
        )
        expected = {
            "schema_version": 1,
            "sample_rate": fixture["sample_rate"],
            "window_samples": fixture["window"],
            "hop_samples": fixture["window"] // 2,
            "total_samples": int(fixture["mixture"].shape[1]),
            "starts": plan.starts,
            "padded_tail_samples": plan.padded_tail_samples,
            "coverage_min": round(plan.coverage_min, 6),
            "mixture_sha256": compare.sha256_array(fixture["mixture"]),
            "reference_drums_sha256": compare.sha256_array(
                fixture["reference_drums"]
            ),
            "sources_sha256": compare.sha256_array(fixture["sources"]),
        }
        committed = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.assertEqual(committed, expected)

    def test_committed_fixture_report_is_valid_and_hashes_match(self):
        report = json.loads(
            (FIXTURE.parent / "fixture-report.json").read_text(encoding="utf-8")
        )
        compare.validate_report(report)
        self.assertEqual(
            report["inputs"]["songs"],
            compare.fixture_report()["inputs"]["songs"],
        )


if __name__ == "__main__":
    unittest.main()
