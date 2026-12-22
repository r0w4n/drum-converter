"""Deterministic offline tests for the DC02 evaluation protocol contract."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

EVALUATION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVALUATION))

import validate_protocol as vp  # noqa: E402

PROTOCOL_PATH = EVALUATION / "protocol-v1.json"
MANIFEST_PATH = EVALUATION / "manifests" / "synthetic.manifest.json"


class ContractTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.protocol = vp.load_json(PROTOCOL_PATH)
        cls.manifest = vp.load_json(MANIFEST_PATH)

    def fixture(self, manifest: dict, fixture_id: str) -> dict:
        return next(item for item in manifest["fixtures"] if item["id"] == fixture_id)

    def gate(self, protocol: dict, gate_id: str) -> dict:
        return next(item for item in protocol["release_gates"] if item["id"] == gate_id)

    def assert_protocol_rejected(self, mutate) -> None:
        protocol = copy.deepcopy(self.protocol)
        mutate(protocol)
        with self.assertRaises(vp.ProtocolError):
            vp.validate_protocol(protocol)

    def assert_manifest_rejected(self, mutate, error: type[Exception] = vp.ManifestError) -> None:
        manifest = copy.deepcopy(self.manifest)
        mutate(manifest)
        with self.assertRaises(error):
            vp.validate_manifest(self.protocol, manifest)


class ProtocolFreezeTest(ContractTestCase):
    def test_committed_protocol_is_valid(self) -> None:
        vp.validate_protocol(self.protocol)

    def test_primary_tolerance_is_frozen(self) -> None:
        def mutate(protocol: dict) -> None:
            protocol["metrics"]["matching"]["primary_tolerance_ms"] = 100

        self.assert_protocol_rejected(mutate)

    def test_auxiliary_tolerances_are_frozen(self) -> None:
        def mutate(protocol: dict) -> None:
            protocol["metrics"]["matching"]["auxiliary_tolerances_ms"] = [20]

        self.assert_protocol_rejected(mutate)

    def test_model_size_threshold_is_frozen(self) -> None:
        def mutate(protocol: dict) -> None:
            self.gate(protocol, "B1-first-result-model-size")["limit"] = 100

        self.assert_protocol_rejected(mutate)

    def test_wasm_memory_thresholds_are_frozen(self) -> None:
        def mutate(protocol: dict) -> None:
            self.gate(protocol, "B2-wasm-memory-mobile")["limit"] = 1024

        self.assert_protocol_rejected(mutate)

    def test_separation_threshold_is_frozen(self) -> None:
        def mutate(protocol: dict) -> None:
            self.gate(protocol, "B3b-desktop-separation-time")["limit"] = 60

        self.assert_protocol_rejected(mutate)

    def test_full_conversion_is_strictly_less_than_90_seconds(self) -> None:
        def mutate(protocol: dict) -> None:
            self.gate(protocol, "B7-full-180s-conversion")["operator"] = "<="

        self.assert_protocol_rejected(mutate)

    def test_runs_require_at_least_three(self) -> None:
        def mutate(protocol: dict) -> None:
            protocol["metrics"]["runs"]["count"] = 2
            protocol["metrics"]["runs"]["seeds"] = [0, 1]

        self.assert_protocol_rejected(mutate)

    def test_mdb_must_stay_regression_only(self) -> None:
        def mutate(protocol: dict) -> None:
            protocol["splits"]["mdb_regression_only"] = False

        self.assert_protocol_rejected(mutate)

    def test_mdb_must_not_fill_missing_material(self) -> None:
        def mutate(protocol: dict) -> None:
            protocol["splits"]["mdb_fills_missing_material"] = True

        self.assert_protocol_rejected(mutate)


class ManifestContractTest(ContractTestCase):
    def test_synthetic_manifest_is_valid(self) -> None:
        report = vp.validate_manifest(self.protocol, self.manifest)
        self.assertEqual(report.fixtures, 34)
        self.assertEqual(report.pilot.passages, 12)
        self.assertEqual(report.pilot.recordings, 6)
        self.assertEqual(report.pilot.full_songs, 4)
        self.assertEqual(report.pilot.usable, 11)
        self.assertEqual(report.pilot.candidate_wins, 8)
        self.assertEqual(report.pilot.formerly_usable_lost, 1)
        statuses = {gate.gate_id: gate.status for gate in report.gates}
        self.assertEqual(statuses["B4b-warm-load"], "unknown")
        self.assertNotIn("fail", statuses.values())

    def test_mdb_is_regression_only(self) -> None:
        mdb = [item for item in self.manifest["fixtures"] if item["dataset"] == "MDB Drums"]
        self.assertEqual(len(mdb), 11)
        self.assertEqual({item["split"] for item in mdb}, {"regression"})

    def test_cross_split_recording_relative_is_rejected(self) -> None:
        def mutate(manifest: dict) -> None:
            self.fixture(manifest, "pilot-r1-p1")["split"] = "evaluation"

        self.assert_manifest_rejected(mutate, vp.SplitViolation)

    def test_shared_midi_performance_across_splits_is_rejected(self) -> None:
        def mutate(manifest: dict) -> None:
            self.fixture(manifest, "dev-excerpt-1")["midi_performance"] = "pilot-midi-1"

        self.assert_manifest_rejected(mutate, vp.SplitViolation)

    def test_medleydb_relative_outside_regression_is_rejected(self) -> None:
        def mutate(manifest: dict) -> None:
            self.fixture(manifest, "medleydb-beatles-relative")["split"] = "validation"

        self.assert_manifest_rejected(mutate, vp.SplitViolation)

    def test_mdb_outside_regression_is_rejected(self) -> None:
        def mutate(manifest: dict) -> None:
            self.fixture(manifest, "mdb-beatles")["split"] = "validation"

        self.assert_manifest_rejected(mutate, vp.SplitViolation)

    def test_unlicensed_fixture_is_rejected(self) -> None:
        for licence in ("", "unknown", "unlicensed", "none", "proprietary"):
            with self.subTest(licence=licence):
                def mutate(manifest: dict, licence: str = licence) -> None:
                    self.fixture(manifest, "evaluation-1")["rights"]["licence"] = licence

                self.assert_manifest_rejected(mutate, vp.RightsViolation)

    def test_uncleared_fixture_is_rejected(self) -> None:
        def mutate(manifest: dict) -> None:
            self.fixture(manifest, "evaluation-1")["rights"]["cleared"] = False

        self.assert_manifest_rejected(mutate, vp.RightsViolation)

    def test_missing_pretraining_overlap_is_rejected(self) -> None:
        def mutate(manifest: dict) -> None:
            del self.fixture(manifest, "evaluation-1")["pretraining_overlap"]

        self.assert_manifest_rejected(mutate, vp.ManifestError)

    def test_unknown_pretraining_overlap_is_recorded_not_rejected(self) -> None:
        manifest = copy.deepcopy(self.manifest)
        self.fixture(manifest, "evaluation-1")["pretraining_overlap"] = "unknown"
        vp.validate_manifest(self.protocol, manifest)

    def test_protocol_version_mismatch_is_rejected(self) -> None:
        def mutate(manifest: dict) -> None:
            manifest["protocol_version"] = "dc02-v0"

        self.assert_manifest_rejected(mutate, vp.ManifestError)


class PilotGateTest(ContractTestCase):
    def test_passage_count_is_fixed(self) -> None:
        def mutate(manifest: dict) -> None:
            manifest["pilot"]["passage_ids"].pop()

        self.assert_manifest_rejected(mutate, vp.PilotViolation)

    def test_minimum_recordings_is_enforced(self) -> None:
        def mutate(manifest: dict) -> None:
            for fixture_id in manifest["pilot"]["passage_ids"]:
                self.fixture(manifest, fixture_id)["recording"] = "pilot-rec-1"

        self.assert_manifest_rejected(mutate, vp.PilotViolation)

    def test_repeated_click_is_rejected(self) -> None:
        def mutate(manifest: dict) -> None:
            self.fixture(manifest, "pilot-r1-p1")["artifacts"] = ["repeated_click"]

        self.assert_manifest_rejected(mutate, vp.PilotViolation)

    def test_sustained_drift_is_rejected(self) -> None:
        def mutate(manifest: dict) -> None:
            self.fixture(manifest, "pilot-r2-p2")["artifacts"] = ["sustained_drift"]

        self.assert_manifest_rejected(mutate, vp.PilotViolation)

    def test_usable_count_is_enforced(self) -> None:
        def mutate(manifest: dict) -> None:
            manifest["pilot"]["results"]["usable_ids"] = manifest["pilot"]["passage_ids"][:8]

        self.assert_manifest_rejected(mutate, vp.PilotViolation)

    def test_candidate_wins_are_enforced(self) -> None:
        def mutate(manifest: dict) -> None:
            manifest["pilot"]["results"]["candidate_wins"] = 7

        self.assert_manifest_rejected(mutate, vp.PilotViolation)

    def test_formerly_usable_loss_is_enforced(self) -> None:
        def mutate(manifest: dict) -> None:
            manifest["pilot"]["results"]["usable_ids"] = manifest["pilot"]["passage_ids"][:10]

        self.assert_manifest_rejected(mutate, vp.PilotViolation)

    def test_tie_requires_a_qualifying_baseline(self) -> None:
        def mutate(manifest: dict) -> None:
            manifest["pilot"]["results"]["baseline_qualifies"] = False

        self.assert_manifest_rejected(mutate, vp.PilotViolation)

    def test_win_loss_tie_accounting_is_enforced(self) -> None:
        def mutate(manifest: dict) -> None:
            manifest["pilot"]["results"]["ties"] = 0

        self.assert_manifest_rejected(mutate, vp.PilotViolation)


class ReleaseGateTest(ContractTestCase):
    def statuses(self, evidence: dict) -> dict[str, str]:
        manifest = copy.deepcopy(self.manifest)
        manifest["release_evidence"] = evidence
        return {
            gate.gate_id: gate.status
            for gate in vp.evaluate_release_gates(self.protocol, manifest)
        }

    def test_threshold_boundaries(self) -> None:
        cases = (
            ("B1-first-result-model-size", 50.0, "pass"),
            ("B1-first-result-model-size", 50.0001, "fail"),
            ("B2-wasm-memory-desktop", 1024.0, "pass"),
            ("B2-wasm-memory-desktop", 1024.1, "fail"),
            ("B2-wasm-memory-mobile", 512.0, "pass"),
            ("B2-wasm-memory-mobile", 512.1, "fail"),
            ("B3b-desktop-separation-time", 30.0, "pass"),
            ("B3b-desktop-separation-time", 30.1, "fail"),
            ("B5-browser-parity", 40.0, "pass"),
            ("B5-browser-parity", 39.9, "fail"),
        )
        for gate_id, value, expected in cases:
            with self.subTest(gate=gate_id, value=value):
                self.assertEqual(
                    self.statuses({gate_id: {"value": value}})[gate_id], expected
                )

    def test_full_conversion_boundary_is_strict(self) -> None:
        self.assertEqual(
            self.statuses({"B7-full-180s-conversion": {"value": 89.999}})[
                "B7-full-180s-conversion"
            ],
            "pass",
        )
        self.assertEqual(
            self.statuses({"B7-full-180s-conversion": {"value": 90.0}})[
                "B7-full-180s-conversion"
            ],
            "fail",
        )

    def test_missing_evidence_is_unknown(self) -> None:
        self.assertEqual(set(self.statuses({}).values()), {"unknown"})

    def test_null_evidence_is_unknown(self) -> None:
        self.assertEqual(
            self.statuses({"B1-first-result-model-size": None})[
                "B1-first-result-model-size"
            ],
            "unknown",
        )

    def test_non_numeric_evidence_is_unknown(self) -> None:
        self.assertEqual(
            self.statuses({"B1-first-result-model-size": {"value": "50 MB"}})[
                "B1-first-result-model-size"
            ],
            "unknown",
        )


if __name__ == "__main__":
    unittest.main()
