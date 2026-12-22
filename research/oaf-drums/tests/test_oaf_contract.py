"""Contract tests for the E-GMD Onsets and Frames drums mapping.

Standard library only: no ONNX graph, audio download or model runtime.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "evaluation"))

from compare_oaf_adtof import build_report, disjoint_reference, reference_events  # noqa: E402
from run_onnx import _mib, peak_rss_bytes  # noqa: E402
from verify_checkpoint import MANIFEST_MEMBER, verify_archive  # noqa: E402
from oaf_contract import (  # noqa: E402
    AMBIGUOUS_INSTRUMENTS,
    ContractError,
    PITCH_ORDER,
    chunk_plan,
    column_mapping,
    covered_frames,
    decode_output,
    frame_count,
    frame_time,
    mapping_hazards,
    product_class,
    sorted_column_mapping,
    validate_waveform,
    velocity_to_midi,
)


class PitchOrderTests(unittest.TestCase):
    def test_pitch_order_matches_the_model_card_and_is_not_sorted(self) -> None:
        self.assertEqual(PITCH_ORDER, (36, 38, 48, 42, 51, 53, 49, 75))
        self.assertNotEqual(PITCH_ORDER, tuple(sorted(PITCH_ORDER)))

    def test_sorting_shifts_the_columns(self) -> None:
        correct = column_mapping()
        naive = sorted_column_mapping()
        # Column 4 is pitch 51 (ride) and column 6 is pitch 49 (crash).
        self.assertEqual(correct[4], "ride")
        self.assertEqual(correct[6], "crash")
        # Sorting turns column 4 into crash and moves ride to column 5.
        self.assertEqual(naive[4], "crash")
        self.assertEqual(naive[5], "ride")
        self.assertEqual(naive[6], "ride_bell")
        # Hi-hat and tom are swapped too, so this is not only a cymbal issue.
        self.assertEqual((correct[3], correct[2]), ("hihat", "tom"))
        self.assertEqual((naive[3], naive[2]), ("tom", "hihat"))

    def test_hazard_report_lists_every_swapped_column(self) -> None:
        hazards = mapping_hazards()
        self.assertFalse(hazards["ascending_order"])
        swapped = hazards["swapped_by_sorting"]
        self.assertEqual(sorted(swapped), ["2", "3", "4", "5", "6"])
        self.assertEqual(swapped["4"]["correct"], "ride")
        self.assertEqual(swapped["4"]["naive"], "crash")

    def test_bell_is_ambiguous_but_projects_to_cymbal(self) -> None:
        self.assertIn("ride_bell", AMBIGUOUS_INSTRUMENTS)
        self.assertEqual(product_class("ride_bell"), "cymbal")
        self.assertEqual(product_class("ride"), "cymbal")
        self.assertEqual(product_class("crash"), "cymbal")
        self.assertIsNone(product_class("clave"))


class VelocityTests(unittest.TestCase):
    def test_missing_is_never_zero(self) -> None:
        self.assertIsNone(velocity_to_midi(None))
        self.assertIsNone(velocity_to_midi(float("nan")))
        self.assertIsNone(velocity_to_midi(float("inf")))

    def test_raw_output_is_clipped_before_scaling(self) -> None:
        # The measured graph emitted values below 0 and above 1.
        self.assertEqual(velocity_to_midi(-1.02), 0)
        self.assertEqual(velocity_to_midi(0.0), 0)
        self.assertEqual(velocity_to_midi(0.5), 63)
        self.assertEqual(velocity_to_midi(1.0), 127)
        self.assertEqual(velocity_to_midi(1.6), 127)


class FrameTests(unittest.TestCase):
    def test_frame_count_is_samples_over_441_plus_one(self) -> None:
        self.assertEqual(frame_count(2049), 5)
        self.assertEqual(frame_count(44100), 101)
        self.assertEqual(frame_count(88200), 201)

    def test_time_origin_is_frame_zero_at_zero_seconds(self) -> None:
        self.assertEqual(frame_time(0), 0.0)
        self.assertAlmostEqual(frame_time(100), 1.0)
        with self.assertRaises(ContractError):
            frame_time(-1)


class WaveformTests(unittest.TestCase):
    def test_accepts_the_documented_minimum(self) -> None:
        contract = validate_waveform(samples=2049, peak=1.0)
        self.assertEqual(contract.frames, 5)

    def test_rejects_wrong_rate_channels_length_and_amplitude(self) -> None:
        cases = [
            dict(samples=44100, sample_rate=48000),
            dict(samples=44100, channels=2),
            dict(samples=2048),
            dict(samples=44100, peak=1.01),
            dict(samples=44100, peak=float("nan")),
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ContractError):
                validate_waveform(**case)

    def test_measured_acceptance_below_the_documented_minimum_is_not_a_contract(self) -> None:
        # A measured run accepted 2048 samples, but the published minimum is
        # 2049 and the contract keeps the stricter documented bound.
        with self.assertRaises(ContractError):
            validate_waveform(samples=2048)


class DecodeTests(unittest.TestCase):
    def _row(self, *indices: int) -> list[float]:
        row = [0.0] * 8
        for index in indices:
            row[index] = 0.9
        return row

    def test_columns_decode_in_card_order(self) -> None:
        events = decode_output([self._row(4, 6)], [[0.5] * 8])
        by_pitch = {event["pitch"]: event for event in events}
        self.assertEqual(by_pitch[51]["instrument"], "ride")
        self.assertEqual(by_pitch[49]["instrument"], "crash")
        self.assertEqual(by_pitch[51]["onset"], 0.0)
        self.assertEqual(by_pitch[51]["velocity"], 63)

    def test_threshold_is_strictly_greater_than(self) -> None:
        row = [0.0] * 8
        row[0] = 0.5
        self.assertEqual(decode_output([row], None), [])

    def test_missing_velocity_branch_stays_missing(self) -> None:
        events = decode_output([self._row(0, 1)], None)
        self.assertEqual(len(events), 2)
        self.assertTrue(all(event["velocity"] is None for event in events))
        self.assertTrue(all(event["velocity_missing"] for event in events))

    def test_short_velocity_matrix_stays_missing(self) -> None:
        events = decode_output([self._row(0), self._row(1)], [[0.8] * 8])
        self.assertEqual(events[0]["velocity"], 101)
        self.assertIsNone(events[1]["velocity"])

    def test_frame_offset_is_absolute(self) -> None:
        events = decode_output([self._row(0)], None, frame_offset=100)
        self.assertEqual(events[0]["frame"], 100)
        self.assertEqual(events[0]["onset"], 1.0)

    def test_rejects_wrong_width_and_non_finite(self) -> None:
        with self.assertRaises(ContractError):
            decode_output([[0.0] * 7], None)
        bad = [0.0] * 8
        bad[0] = math.nan
        with self.assertRaises(ContractError):
            decode_output([bad], None)


class ChunkPlanTests(unittest.TestCase):
    def test_plan_covers_every_frame_exactly_once(self) -> None:
        for total, size, overlap, margin in [
            (88200, 44100, 0, 0),
            (88200, 22050, 4410, 2),
            (2049, 2049, 0, 0),
            (100000, 30000, 5000, 5),
        ]:
            with self.subTest(total=total, size=size, overlap=overlap, margin=margin):
                plan = chunk_plan(total, size, overlap, edge_margin_frames=margin)
                self.assertEqual(covered_frames(plan), list(range(frame_count(total))))
                for chunk in plan:
                    self.assertLessEqual(chunk.owned_frame_start, chunk.owned_frame_end)

    def test_plan_rejects_invalid_inputs(self) -> None:
        for kwargs in [
            dict(total_samples=2048, chunk_samples=2049),
            dict(total_samples=44100, chunk_samples=2048),
            dict(total_samples=44100, chunk_samples=10000, overlap_samples=10000),
            dict(total_samples=44100, chunk_samples=10000, overlap_samples=-1),
            dict(total_samples=44100, chunk_samples=10000, edge_margin_frames=-1),
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ContractError):
                chunk_plan(**kwargs)


class CostTests(unittest.TestCase):
    def test_peak_rss_is_bytes_or_none(self) -> None:
        value = peak_rss_bytes()
        if value is not None:
            self.assertIsInstance(value, int)
            self.assertGreater(value, 0)

    def test_mib_conversion_keeps_missing_values_missing(self) -> None:
        self.assertEqual(_mib(1024 * 1024), 1.0)
        self.assertIsNone(_mib(None))


class ComparisonTests(unittest.TestCase):
    def test_report_is_deterministic(self) -> None:
        self.assertEqual(build_report(), build_report())

    def test_disjoint_truth_drops_bell_and_unknown_cymbal(self) -> None:
        kept, excluded = disjoint_reference(reference_events())
        self.assertTrue(all(event.instrument in ("ride", "crash") for event in kept))
        self.assertEqual(excluded["ride_bell"], 2)
        self.assertEqual(excluded["cymbal_unknown"], 1)

    def test_detail_exposes_the_swap_that_five_class_hides(self) -> None:
        report = build_report()
        detail = report["detailed_disjoint_truth"]["views"]
        correct = detail["oaf_ride_crash"]["macro_f1_mean_over_tracks"]
        naive = detail["oaf_naive_ride_crash"]["macro_f1_mean_over_tracks"]
        self.assertGreater(correct, naive)
        five = report["common_five_class"]["views"]
        self.assertGreater(
            five["oaf"]["macro_f1_mean_over_tracks"],
            five["oaf_naive_pitch_order"]["macro_f1_mean_over_tracks"],
        )

    def test_clave_is_excluded_from_the_five_class_view(self) -> None:
        report = build_report()
        five = report["common_five_class"]
        self.assertEqual(five["excluded_events"]["oaf"], 1)
        for view in ("oaf", "oaf_naive_pitch_order", "adtof"):
            self.assertNotIn("clave", five["views"][view]["pooled_per_instrument"])
        # The macro F1 is the mean over exactly the five product classes.
        oaf = five["views"]["oaf"]
        per_class = [entry["f1"] for entry in oaf["pooled_per_instrument"].values()]
        self.assertEqual(len(per_class), 5)
        self.assertAlmostEqual(oaf["macro_f1_mean_over_tracks"], sum(per_class) / 5, places=6)

    def test_bell_is_not_scored(self) -> None:
        bell = build_report()["detailed_disjoint_truth"]["bell_ambiguity"]
        self.assertFalse(bell["scored"])
        self.assertEqual(bell["reference_ride_bell"], 2)

    def test_velocity_coverage_counts_missing(self) -> None:
        coverage = build_report()["velocity_coverage"]
        self.assertEqual(coverage["missing"], 1)
        self.assertEqual(coverage["oaf_events"], 16)
        self.assertAlmostEqual(coverage["fraction_present"], 15 / 16)


class CheckpointProvenanceTests(unittest.TestCase):
    def _archive(self, directory: str, payload: dict[str, bytes]) -> Path:
        path = Path(directory) / "checkpoint.zip"
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in payload.items():
                archive.writestr(name, data)
        return path

    def test_matching_archive_members_and_manifest_verify(self) -> None:
        manifest = 'model_checkpoint_path: "model.ckpt-1"\n'
        weights = b"weights"
        payload = {MANIFEST_MEMBER: manifest.encode(), "model.ckpt-1.data": weights}
        with tempfile.TemporaryDirectory() as directory:
            path = self._archive(directory, payload)
            report = verify_archive(
                path,
                archive_size=path.stat().st_size,
                archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                members={
                    "model.ckpt-1.data": (
                        len(weights),
                        hashlib.sha256(weights).hexdigest(),
                    )
                },
                manifest_text=manifest,
                manifest_sha256=hashlib.sha256(manifest.encode()).hexdigest(),
            )
        self.assertTrue(report["verified"])
        self.assertEqual(report["errors"], [])

    def test_corrupted_member_and_manifest_are_reported(self) -> None:
        manifest = 'model_checkpoint_path: "model.ckpt-1"\n'
        with tempfile.TemporaryDirectory() as directory:
            path = self._archive(
                directory,
                {MANIFEST_MEMBER: b"tampered\n", "model.ckpt-1.data": b"weights"},
            )
            report = verify_archive(
                path,
                archive_size=path.stat().st_size,
                archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                members={"model.ckpt-1.data": (7, "0" * 64)},
                manifest_text=manifest,
                manifest_sha256=hashlib.sha256(manifest.encode()).hexdigest(),
            )
        self.assertFalse(report["verified"])
        self.assertFalse(report["manifest"]["verified"])
        self.assertFalse(report["members"][0]["verified"])
        self.assertTrue(any("model.ckpt-1.data SHA-256" in e for e in report["errors"]))

    def test_unexpected_member_is_reported(self) -> None:
        manifest = 'model_checkpoint_path: "model.ckpt-1"\n'
        with tempfile.TemporaryDirectory() as directory:
            path = self._archive(
                directory,
                {MANIFEST_MEMBER: manifest.encode(), "extra.bin": b"x"},
            )
            report = verify_archive(
                path,
                archive_size=path.stat().st_size,
                archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                members={},
                manifest_text=manifest,
                manifest_sha256=hashlib.sha256(manifest.encode()).hexdigest(),
            )
        self.assertFalse(report["verified"])
        self.assertIn("unexpected member extra.bin", report["errors"])


if __name__ == "__main__":
    unittest.main()
