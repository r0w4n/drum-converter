"""Contract tests for the beat/downbeat suggestion experiment.

Standard library only::

    python3 -m unittest discover -s research/beat-suggestions/tests -v
"""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import beat_suggestions as bs  # noqa: E402

SPEC = bs.load_spec()


class FixtureTests(unittest.TestCase):
    def test_spec_covers_every_required_scenario(self):
        scenarios = " ".join(fixture["scenario"] for fixture in SPEC["fixtures"]).lower()
        for required in (
            "half/double",
            "syncopation",
            "swing",
            "tempo change",
            "pickup",
            "long intro",
            "missing drums",
            "late drift",
        ):
            self.assertIn(required, scenarios)

    def test_splits_are_development_or_held_out(self):
        splits = {fixture["split"] for fixture in SPEC["fixtures"]}
        self.assertEqual(splits, {"development", "held-out"})
        self.assertTrue(any(fixture["split"] == "held-out" for fixture in SPEC["fixtures"]))

    def test_fixture_generation_is_deterministic(self):
        for fixture_spec in SPEC["fixtures"]:
            first = bs.generate_fixture(SPEC, fixture_spec)
            second = bs.generate_fixture(SPEC, fixture_spec)
            self.assertEqual(first, second, fixture_spec["id"])

    def test_truth_beats_increase_and_mark_downbeats(self):
        for fixture_spec in SPEC["fixtures"]:
            fixture = bs.generate_fixture(SPEC, fixture_spec)
            samples = [beat["sample"] for beat in fixture["beats"]]
            self.assertEqual(samples, sorted(set(samples)), fixture_spec["id"])
            self.assertTrue(fixture["downbeats"], fixture_spec["id"])
            for downbeat in fixture["downbeats"]:
                self.assertIn(downbeat, samples)


class SuggestionTests(unittest.TestCase):
    def test_suggestion_never_moves_original_hit_samples(self):
        for fixture_spec in SPEC["fixtures"]:
            fixture = bs.generate_fixture(SPEC, fixture_spec)
            before = copy.deepcopy(fixture["onsets"])
            suggestion = bs.suggest(
                fixture["onsets"], fixture["duration_s"], fixture["sample_rate"], SPEC["hop_ms"] / 1000
            )
            self.assertEqual(fixture["onsets"], before, fixture_spec["id"])
            self.assertTrue(suggestion["onsets_unchanged"], fixture_spec["id"])
            mapping = bs.map_hits_to_beats(fixture["onsets"], suggestion["beats"])
            self.assertEqual(len(mapping), len(before), fixture_spec["id"])
            self.assertEqual(
                [entry["hit_sample"] for entry in mapping],
                [onset["sample"] for onset in before],
                fixture_spec["id"],
            )
            self.assertEqual(fixture["onsets"], before, fixture_spec["id"])

    def test_empty_input_abstains(self):
        suggestion = bs.suggest([], 10.0, 44100)
        self.assertTrue(suggestion["abstain"]["tempo"])
        self.assertTrue(suggestion["abstain"]["downbeat"])
        self.assertEqual(suggestion["beats"], [])
        self.assertEqual(suggestion["downbeats"], [])

    def test_ambiguous_fixtures_abstain(self):
        for fixture_spec in SPEC["fixtures"]:
            expected = fixture_spec["expected"]
            if not (expected["tempo_abstain"] or expected["downbeat_abstain"]):
                continue
            fixture = bs.generate_fixture(SPEC, fixture_spec)
            suggestion = bs.suggest(
                fixture["onsets"], fixture["duration_s"], fixture["sample_rate"], SPEC["hop_ms"] / 1000
            )
            if expected["tempo_abstain"]:
                self.assertTrue(suggestion["abstain"]["tempo"], fixture_spec["id"])
            if expected["downbeat_abstain"]:
                self.assertTrue(suggestion["abstain"]["downbeat"], fixture_spec["id"])


class MetricTests(unittest.TestCase):
    def test_match_events_hand_computed(self):
        matches, false_positives, misses = bs.match_events([0, 1000], [20, 1020, 2000], 50)
        self.assertEqual(matches, [(0, 20), (1000, 1020)])
        self.assertEqual(false_positives, [2000])
        self.assertEqual(misses, [])

    def test_match_events_counts_misses(self):
        matches, false_positives, misses = bs.match_events([0, 1000], [20], 50)
        self.assertEqual(matches, [(0, 20)])
        self.assertEqual(false_positives, [])
        self.assertEqual(misses, [1000])

    def test_event_metrics_empty_is_null_not_zero(self):
        metrics = bs.event_metrics([], [], 50)
        self.assertIsNone(metrics["f1"])
        self.assertIsNone(metrics["precision"])
        self.assertIsNone(metrics["recall"])
        self.assertEqual(metrics["truth"], 0)

    def test_event_metrics_hand_computed(self):
        metrics = bs.event_metrics([0, 1000], [20, 1020, 2000], 50, sample_rate=1000)
        self.assertEqual(metrics["matched"], 2)
        self.assertEqual(metrics["false_positives"], 1)
        self.assertEqual(metrics["misses"], 0)
        self.assertAlmostEqual(metrics["precision"], 2 / 3, places=4)
        self.assertAlmostEqual(metrics["recall"], 1.0, places=4)
        self.assertAlmostEqual(metrics["mean_abs_error_ms"], 20.0, places=2)

    def test_correction_burden_is_zero_for_an_exact_grid(self):
        beats = [0, 250, 500, 750, 1000, 1250, 1500, 1750]
        truth_downbeats = [0, 1000]
        corrections = bs.correction_burden(
            truth_downbeats, beats, truth_downbeats, 50, {"tempo": False, "downbeat": False}
        )
        self.assertEqual(corrections["total"], 0)
        self.assertEqual(corrections["transform"], "identity")

    def test_tempo_abstention_falls_back_to_manual(self):
        corrections = bs.correction_burden(
            [0, 1000], [], [], 50, {"tempo": True, "downbeat": True}
        )
        self.assertEqual(corrections["transform"], "manual-fallback")
        self.assertEqual(corrections["total"], 2)


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = bs.evaluate_spec(SPEC)

    def test_report_is_machine_readable_and_complete(self):
        json.dumps(self.results)
        self.assertEqual(self.results["schema_version"], bs.SCHEMA_VERSION)
        self.assertIn("spec_sha256", self.results)
        self.assertIn(self.results["decision"]["outcome"], {"go", "no-go"})
        self.assertTrue(self.results["fixtures"])
        for fixture in self.results["fixtures"]:
            self.assertIn("overall", fixture)
            self.assertIn("beat", fixture["overall"])
            self.assertIn("downbeat", fixture["overall"])
            self.assertIn("editing_time", fixture)
            self.assertIn("saved_s", fixture["editing_time"])
            names = {region["name"] for region in fixture["regions"]}
            self.assertIn("start", names)
            self.assertIn("middle", names)
            self.assertIn("end", names)
            self.assertTrue(any(name.startswith("loop-boundary-") for name in names))

    def test_no_go_decision_carries_a_reason(self):
        decision = self.results["decision"]
        if decision["outcome"] == "no-go":
            self.assertTrue(decision["reasons"])


if __name__ == "__main__":
    unittest.main()
