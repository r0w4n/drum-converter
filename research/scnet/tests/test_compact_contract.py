#!/usr/bin/env python3
"""Offline contract tests for the compact spectral SCNet export.

These tests read the committed manifest and exercise the pure contract
functions. They never download a model, and they need neither ONNX, NumPy nor
Torch. Run with::

    python3 -m unittest discover -s research/scnet/tests -p 'test_compact_contract.py' -v
"""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compact_contract as compact  # noqa: E402


def complete_manifest():
    return {
        "schema_version": 1,
        "provenance": {
            "code": {"licence": "MIT", "commit": "a" * 40, "evidence": ["code"]},
            "weights": {"licence": "MIT", "sha256": "b" * 64, "evidence": ["weights"]},
            "training_material": {
                "licence": "cleared",
                "terms": "resolved",
                "evidence": ["training"],
            },
            "conversion": {
                "licence": "MIT",
                "procedure": "export then compact",
                "producing_commit": "c" * 40,
                "evidence": ["conversion"],
            },
        },
        "equivalence": {
            "status": "verified",
            "tensor_comparison": {"max_abs": 0.0},
        },
    }


class ManifestTest(unittest.TestCase):
    def setUp(self):
        self.metadata = compact.load_metadata()

    def test_pins_are_well_formed(self):
        candidate = self.metadata["candidate"]
        self.assertRegex(candidate["sha256"], r"^[0-9a-f]{64}$")
        self.assertGreater(candidate["size_bytes"], 0)
        self.assertRegex(candidate["revision"], r"^[0-9a-f]{40}$")
        self.assertEqual(self.metadata["graph_contract"]["source_order"], list(compact.SOURCE_ORDER))
        self.assertEqual(
            self.metadata["measured"]["artifact"]["sha256"], candidate["sha256"]
        )
        self.assertEqual(
            self.metadata["measured"]["artifact"]["size_bytes"],
            candidate["size_bytes"],
        )

    def test_candidate_checkpoint_differs_from_reference(self):
        reference = self.metadata["reference"]["checkpoint_sha256"]
        weights = self.metadata["provenance"]["weights"]["sha256"]
        self.assertNotEqual(reference, weights)
        self.assertFalse(self.metadata["equivalence"]["substitution_allowed"])
        self.assertEqual(self.metadata["equivalence"]["status"], "unknown")

    def test_metadata_rejects_unknown_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metadata.json"
            path.write_text(json.dumps({"schema_version": 99}))
            with self.assertRaises(compact.CompactContractError):
                compact.load_metadata(path)


class ArtifactVerificationTest(unittest.TestCase):
    def test_missing_pin_is_a_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.onnx"
            path.write_bytes(b"x")
            with self.assertRaisesRegex(compact.CompactContractError, "missing evidence"):
                compact.verify_artifact(path, {"size_bytes": 1})

    def test_wrong_size_and_hash_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.onnx"
            path.write_bytes(b"abc")
            with self.assertRaisesRegex(compact.CompactContractError, "size"):
                compact.verify_artifact(
                    path, {"size_bytes": 2, "sha256": "0" * 64}
                )
            with self.assertRaisesRegex(compact.CompactContractError, "SHA-256"):
                compact.verify_artifact(
                    path, {"size_bytes": 3, "sha256": "0" * 64}
                )

    def test_missing_file_is_rejected(self):
        with self.assertRaisesRegex(compact.CompactContractError, "not found"):
            compact.verify_artifact(
                Path("/nonexistent/model.onnx"),
                {"size_bytes": 1, "sha256": "0" * 64},
            )


class ProvenanceTest(unittest.TestCase):
    def test_pinned_manifest_does_not_allow_a_substitution_claim(self):
        status = compact.provenance_status(compact.load_metadata())
        self.assertFalse(status["substitution_allowed"])
        self.assertFalse(status["equivalence_verified"])
        self.assertFalse(status["items"]["training_material"]["complete"])
        self.assertFalse(status["items"]["conversion"]["complete"])
        with self.assertRaisesRegex(compact.CompactContractError, "substitution"):
            compact.require_substitution_evidence(compact.load_metadata())

    def test_complete_evidence_allows_the_claim(self):
        status = compact.provenance_status(complete_manifest())
        self.assertTrue(status["substitution_allowed"])
        self.assertEqual(
            compact.require_substitution_evidence(complete_manifest())["items"][
                "weights"
            ]["missing"],
            [],
        )

    def test_missing_conversion_evidence_fails_closed(self):
        metadata = complete_manifest()
        del metadata["provenance"]["conversion"]["procedure"]
        status = compact.provenance_status(metadata)
        self.assertFalse(status["substitution_allowed"])
        with self.assertRaises(compact.CompactContractError):
            compact.require_substitution_evidence(metadata)

    def test_unverified_equivalence_fails_closed(self):
        metadata = complete_manifest()
        metadata["equivalence"] = {"status": "unknown", "tensor_comparison": None}
        self.assertFalse(compact.provenance_status(metadata)["substitution_allowed"])


class GraphContractTest(unittest.TestCase):
    def setUp(self):
        self.metadata = compact.load_metadata()
        self.expected = self.metadata["graph_contract"]

    def test_inspected_shapes_derive_the_contract(self):
        contract = compact.derive_shape_contract(
            [1, 4, 2049, 476], [1, 16, 2049, 476]
        )
        self.assertEqual(contract["n_fft"], 4096)
        self.assertEqual(contract["bins"], 2049)
        self.assertEqual(contract["frames"], 476)
        self.assertEqual(contract["sources"], 4)
        self.assertTrue(contract["input_packed"])
        self.assertTrue(contract["output_packed"])
        self.assertEqual(compact.scnet_frames(485100, 1024), 476)
        self.assertEqual(compact.scnet_frames(132300, 1024), 132)

    def test_wrong_complex_channel_count_is_rejected(self):
        with self.assertRaisesRegex(compact.CompactContractError, "output"):
            compact.derive_shape_contract([1, 4, 2049, 476], [1, 8, 2049, 476])
        with self.assertRaisesRegex(compact.CompactContractError, "input"):
            compact.derive_shape_contract([1, 8, 2049, 476], [1, 16, 2049, 476])

    def test_full_observed_contract_passes(self):
        observed = {key: value for key, value in self.expected.items() if key != "evidence"}
        result = compact.validate_graph_contract(observed, self.expected)
        self.assertTrue(result["ok"], result["mismatches"])
        self.assertEqual(result["unobserved"], [])

    def test_channel_swap_fails(self):
        observed = {key: value for key, value in self.expected.items() if key != "evidence"}
        observed["complex_input_layout"] = ["R_re", "R_im", "L_re", "L_im"]
        result = compact.validate_graph_contract(observed, self.expected)
        self.assertFalse(result["ok"])
        self.assertEqual(result["mismatches"][0]["field"], "complex_input_layout")

    def test_other_contract_changes_fail(self):
        for field, value in (
            ("source_order", ["bass", "drums", "other", "vocals"]),
            ("normalized", False),
            ("window", "hann"),
            ("pad_mode", "zero"),
            ("hop_length", 512),
            ("n_fft", 2048),
            ("trim", "fixed 11 s"),
        ):
            observed = {
                key: value for key, value in self.expected.items() if key != "evidence"
            }
            observed[field] = value
            result = compact.validate_graph_contract(observed, self.expected)
            self.assertFalse(result["ok"], field)

    def test_unobserved_fields_are_reported_not_passed(self):
        result = compact.validate_graph_contract(
            {"input_shape": [1, 4, 2049, 476]}, self.expected
        )
        self.assertTrue(result["ok"])
        self.assertIn("normalized", result["unobserved"])
        self.assertIn("complex_input_layout", result["unobserved"])


class DemixSegmentationTest(unittest.TestCase):
    def test_plan_matches_the_pinned_pipeline(self):
        plan = compact.plan_demix(1_000_000)
        self.assertEqual(plan.segment, 485100)
        self.assertEqual(plan.hop, 121275)
        self.assertEqual(plan.fade, 48510)
        self.assertEqual(plan.border, 363825)
        self.assertTrue(plan.wide)
        self.assertEqual(plan.starts[0], 0)
        self.assertGreaterEqual(plan.starts[-1] + plan.segment, 1_000_000 + 2 * plan.border)

    def test_identity_reconstructs_exact_length_for_non_integral_tail(self):
        signal = [
            (index * 37 % 101) / 101.0 - 0.5 for index in range(1003)
        ]
        plan = compact.plan_demix(1003, 100)
        rebuilt = compact.reconstruct_demix(signal, plan)
        self.assertEqual(len(rebuilt), len(signal))
        for want, got in zip(signal, rebuilt):
            self.assertAlmostEqual(want, got, places=12)

    def test_identity_reconstructs_a_song_with_seams(self):
        signal = [
            __import__("math").sin(index / 13.0) for index in range(4000)
        ]
        plan = compact.plan_demix(4000, 500)
        rebuilt = compact.reconstruct_demix(signal, plan)
        self.assertEqual(len(rebuilt), 4000)
        for want, got in zip(signal, rebuilt):
            self.assertAlmostEqual(want, got, places=12)

    def test_short_input_uses_one_segment_and_trims(self):
        signal = [float(index) for index in range(80)]
        plan = compact.plan_demix(80, 100)
        self.assertFalse(plan.wide)
        self.assertEqual(plan.starts, (0,))
        self.assertEqual(compact.reconstruct_demix(signal, plan), signal)

    def test_first_and_last_segments_do_not_fade_outside(self):
        first = compact.demix_weights(0, 3, 100, 10)
        last = compact.demix_weights(2, 3, 100, 10)
        middle = compact.demix_weights(1, 3, 100, 10)
        self.assertEqual(first[:10], [1.0] * 10)
        self.assertEqual(last[-10:], [1.0] * 10)
        self.assertEqual(middle[0], 0.0)
        self.assertEqual(middle[-1], 0.0)


class ParityTest(unittest.TestCase):
    def _case(self, offset):
        return [offset + value for value in (1, 2, 3, 4, 5, 6, 7, 8)]

    def _cases(self):
        return {
            name: self._case(10 * index)
            for index, name in enumerate(compact.REQUIRED_PARITY_CASES)
        }

    def test_identical_outputs_pass_and_swap_is_rejected(self):
        reference = self._cases()
        report = compact.parity_report(reference, copy.deepcopy(reference))
        self.assertTrue(report["ok"])
        self.assertEqual(sorted(report["cases"]), sorted(compact.REQUIRED_PARITY_CASES))
        for case in report["cases"].values():
            self.assertTrue(case["channel_swap_rejected"])

    def test_channel_swapped_candidate_fails(self):
        reference = self._cases()
        candidate = {
            name: compact.swap_stereo_channels(values)
            for name, values in reference.items()
        }
        report = compact.parity_report(reference, candidate)
        self.assertFalse(report["ok"])
        for case in report["cases"].values():
            self.assertFalse(case["passed"])
            self.assertFalse(case["channel_swap_rejected"])

    def test_missing_case_is_a_failure(self):
        reference = self._cases()
        candidate = dict(reference)
        del candidate["tail"]
        with self.assertRaisesRegex(compact.CompactContractError, "tail"):
            compact.parity_report(reference, candidate)

    def test_length_mismatch_is_rejected(self):
        reference = self._cases()
        candidate = {name: values[:-1] for name, values in reference.items()}
        with self.assertRaisesRegex(compact.CompactContractError, "length"):
            compact.parity_report(reference, candidate)


class SizeAccountingTest(unittest.TestCase):
    def test_serialized_transferred_and_initialised_are_separate(self):
        summary = compact.size_summary(
            100,
            external_data_bytes=20,
            initializer_elements={
                "int8": 10,
                "float16": 2,
                "float32": 3,
                "int64": 1,
            },
        )
        self.assertEqual(summary["serialized_bytes"], 100)
        self.assertEqual(summary["transferred_bytes"], 120)
        self.assertEqual(summary["folded_compute_bytes"], (10 + 2 + 3) * 4 + 8)
        self.assertNotEqual(
            summary["serialized_bytes"], summary["folded_compute_bytes"]
        )


if __name__ == "__main__":
    unittest.main()
