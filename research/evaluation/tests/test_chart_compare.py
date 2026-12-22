"""Deterministic contract tests for the chart comparison tool."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chart_compare import (  # noqa: E402
    AUXILIARY_TOLERANCES,
    PRIMARY_TOLERANCE,
    ChartEvent,
    ChartTrack,
    account_events,
    build_chart_fixture,
    class_merge_test,
    compare_charts,
    load_chart_package,
    score_view,
    write_chart_package,
)


class MatchingAndAccountingTests(unittest.TestCase):
    def test_flam_and_fast_double_across_tolerances(self):
        reference = [
            ChartEvent(1.000, "snare"),
            ChartEvent(1.030, "snare"),  # flam, 30 ms
            ChartEvent(2.000, "hihat"),
            ChartEvent(2.060, "hihat"),  # fast double, 60 ms
        ]
        predicted = [ChartEvent(1.000, "snare"), ChartEvent(2.000, "hihat")]

        primary, _ = account_events(predicted, reference, PRIMARY_TOLERANCE)
        self.assertEqual(primary.matched, 2)
        self.assertEqual(primary.dropped, 2)

        auxiliary, _ = account_events(predicted, reference, 0.02)
        self.assertEqual(auxiliary.matched, 2)  # only exact hits at 20 ms
        self.assertEqual(auxiliary.dropped, 2)

    def test_simultaneous_cross_instrument_events_are_counted_and_matched(self):
        reference = [ChartEvent(1.000, "kick"), ChartEvent(1.000, "hihat")]
        predicted = [ChartEvent(1.000, "kick"), ChartEvent(1.000, "hihat")]
        accounting, matches = account_events(predicted, reference)
        self.assertEqual(len(matches), 2)  # one-to-one per instrument
        self.assertEqual(accounting.simultaneous_reference, 2)
        self.assertEqual(accounting.coincident_cross_instrument_reference, 2)
        self.assertEqual(accounting.dropped, 0)
        self.assertEqual(accounting.false_hits, 0)

    def test_duplicate_and_false_hit_are_distinguished(self):
        reference = [ChartEvent(1.000, "kick")]
        predicted = [ChartEvent(1.000, "kick"), ChartEvent(1.010, "kick"), ChartEvent(5.000, "kick")]
        accounting, matches = account_events(predicted, reference)
        self.assertEqual(len(matches), 1)
        self.assertEqual(accounting.duplicate, 1)
        self.assertEqual(accounting.false_hits, 2)  # duplicates are a subset
        self.assertEqual(accounting.dropped, 0)

    def test_signed_bias_and_absolute_errors(self):
        reference = [ChartEvent(1.000, "kick"), ChartEvent(2.000, "snare")]
        predicted = [ChartEvent(1.010, "kick"), ChartEvent(1.980, "snare")]
        view = score_view(
            [ChartTrack("t", 4.0, reference, {"drums": predicted})], "drums", PRIMARY_TOLERANCE
        )
        errors = view["pooled_onset_errors"]
        self.assertEqual(errors["matches"], 2)
        self.assertAlmostEqual(errors["signed_bias_seconds"], -0.005)
        self.assertAlmostEqual(errors["median_absolute_seconds"], 0.015)
        self.assertEqual(errors["late"], 1)
        self.assertEqual(errors["early"], 1)

    def test_tolerance_boundary_17ms(self):
        reference = [ChartEvent(1.000, "hihat")]
        predicted = [ChartEvent(1.017, "hihat")]
        track = [ChartTrack("t", 2.0, reference, {"drums": predicted})]
        twenty = score_view(track, "drums", 0.02)["pooled_per_instrument"]["hihat"]
        ten = score_view(track, "drums", 0.01)["pooled_per_instrument"]["hihat"]
        self.assertEqual(twenty["true_positives"], 1)
        self.assertEqual(ten["true_positives"], 0)


class AggregateAndTaxonomyTests(unittest.TestCase):
    def test_per_track_macro_and_pooled_instrument_support(self):
        tracks = [
            ChartTrack(
                "a",
                4.0,
                [ChartEvent(1.0, "kick"), ChartEvent(2.0, "snare")],
                {"drums": [ChartEvent(1.0, "kick"), ChartEvent(2.0, "snare")]},
            ),
            ChartTrack(
                "b",
                4.0,
                [ChartEvent(1.0, "kick")] * 3,
                {"drums": [ChartEvent(1.0, "kick")]},
            ),
        ]
        view = score_view(tracks, "drums", PRIMARY_TOLERANCE)
        self.assertEqual(len(view["per_track"]), 2)
        self.assertEqual(view["pooled_per_instrument"]["kick"]["support"], 4)
        self.assertEqual(view["pooled_per_instrument"]["kick"]["true_positives"], 2)
        self.assertEqual(view["pooled_per_instrument"]["snare"]["support"], 1)
        # per-track macro is the mean of per-track means, not the pooled F1
        self.assertNotAlmostEqual(
            view["macro_f1_mean_over_tracks"], view["pooled_macro_f1"]
        )

    def test_product_view_keeps_five_classes_and_native_six(self):
        report = compare_charts(build_chart_fixture(), ["drums"])
        entry = report["views"]["drums"][f"{PRIMARY_TOLERANCE:.3f}"]
        self.assertEqual(
            sorted(entry["product"]["pooled_per_instrument"]),
            ["cymbal", "hihat", "kick", "snare", "tom"],
        )
        self.assertIn("ride", entry["native"]["pooled_per_instrument"])
        self.assertIn("crash", entry["native"]["pooled_per_instrument"])

    def test_class_merge_raises_f1_without_moving_onsets(self):
        reference = [ChartEvent(1.0, "crash"), ChartEvent(2.0, "ride"), ChartEvent(3.0, "kick")]
        predicted = [ChartEvent(1.0, "crash"), ChartEvent(2.0, "crash"), ChartEvent(3.0, "kick")]
        test = class_merge_test(predicted, reference, {"crash": "cymbal", "ride": "cymbal"})
        self.assertTrue(test["onset_multisets_unchanged"])
        self.assertTrue(test["merge_raises_f1"])
        self.assertGreater(test["macro_f1_delta"], 0)

    def test_merge_reports_no_gain_when_labels_already_agree(self):
        events = [ChartEvent(1.0, "kick"), ChartEvent(2.0, "snare")]
        test = class_merge_test(events, events, {"kick": "kick"})
        self.assertTrue(test["onset_multisets_unchanged"])
        self.assertFalse(test["merge_raises_f1"])
        self.assertEqual(test["macro_f1_delta"], 0)

    def test_views_are_explicit_no_default(self):
        with self.assertRaises(ValueError):
            compare_charts(build_chart_fixture(), [])


class PackageAndDeterminismTests(unittest.TestCase):
    def test_package_round_trip(self):
        track = build_chart_fixture()[0]
        with tempfile.TemporaryDirectory() as directory:
            path = write_chart_package(
                Path(directory) / "track.json", track, metadata={"source": "fixture"}
            )
            payload = json.loads(path.read_text())
            self.assertEqual(payload["kind"], "drum-chart")
            self.assertEqual(payload["metadata"], {"source": "fixture"})
            loaded = load_chart_package(path)
        self.assertEqual(loaded.track_id, track.track_id)
        self.assertEqual(loaded.reference, track.reference)
        self.assertEqual(loaded.predictions, track.predictions)

    def test_fixture_report_is_deterministic(self):
        first = compare_charts(build_chart_fixture(), ["drums", "mixture"])
        second = compare_charts(build_chart_fixture(), ["drums", "mixture"])
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))

    def test_correction_burden_is_false_hits_plus_misses(self):
        report = compare_charts(build_chart_fixture(), ["drums"])
        entry = report["views"]["drums"][f"{PRIMARY_TOLERANCE:.3f}"]["native"]
        self.assertEqual(
            entry["correction_burden"],
            entry["accounting_totals"]["false_hits"] + entry["accounting_totals"]["dropped"],
        )

    def test_auxiliary_tolerances_are_the_frozen_pair(self):
        self.assertEqual(AUXILIARY_TOLERANCES, (0.02, 0.01))
        self.assertEqual(PRIMARY_TOLERANCE, 0.05)


if __name__ == "__main__":
    unittest.main()
