#!/usr/bin/env python3
"""Offline contract tests for the SCNet ONNX export.

These tests never download the checkpoint or the upstream source, and the
metadata/pin tests do not need torch. Run with::

    python3 -m unittest discover -s research/scnet/tests -v
"""

import json
import sys
import tempfile
import unittest
from importlib import util
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import export_onnx  # noqa: E402


class MetadataContractTest(unittest.TestCase):
    def setUp(self):
        self.metadata = export_onnx.load_metadata()

    def test_upstream_and_checkpoint_pins_are_well_formed(self):
        upstream = self.metadata["upstream"]
        checkpoint = self.metadata["checkpoint"]
        self.assertRegex(upstream["commit"], r"^[0-9a-f]{40}$")
        self.assertRegex(checkpoint["sha256"], r"^[0-9a-f]{64}$")
        self.assertGreater(checkpoint["size_bytes"], 0)
        self.assertEqual(checkpoint["state_dict_key"], "best_state")
        for name, digest in upstream["source_sha256"].items():
            self.assertTrue(name.endswith(".py") or name.endswith(".yaml"))
            self.assertRegex(digest, r"^[0-9a-f]{64}$")

    def test_model_contract(self):
        model = self.metadata["model"]
        self.assertEqual(model["sources"], ["drums", "bass", "other", "vocals"])
        self.assertEqual(model["audio_channels"], 2)
        self.assertEqual(model["sample_rate"], 44100)
        self.assertEqual(model["config"]["sources"], model["sources"])
        self.assertEqual(model["config"]["audio_channels"], 2)
        self.assertEqual(model["config"]["hop_size"], 1024)
        self.assertEqual(model["config"]["nfft"], 4096)

    def test_export_shape_contract(self):
        export = self.metadata["export"]
        self.assertEqual(export["input_shape"], [1, 2, "samples"])
        self.assertEqual(export["output_shape"], [1, 4, 2, "samples"])
        self.assertEqual(export["variants"], ["fp32", "int8"])
        self.assertEqual(
            export_onnx.fixture_samples(3, export["sample_rate"]), 132300
        )
        self.assertEqual(
            export_onnx.fixture_frames(3, export["sample_rate"], 1024), 132
        )
        self.assertEqual(
            export_onnx.expected_output_shape(self.metadata, 3),
            [1, 4, 2, 132300],
        )

    def test_exact_sample_length_round_trips_for_a_native_graph(self):
        sample_rate = self.metadata["export"]["sample_rate"]
        samples = 875000
        seconds = samples / sample_rate
        self.assertEqual(export_onnx.fixture_samples(seconds, sample_rate), samples)
        self.assertGreater(export_onnx.fixture_frames(seconds, sample_rate, 1024), 0)

    def test_metadata_rejects_unknown_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metadata.json"
            path.write_text(json.dumps({"schema_version": 99}))
            with self.assertRaises(export_onnx.ExportError):
                export_onnx.load_metadata(path)


class CheckpointVerificationTest(unittest.TestCase):
    def setUp(self):
        self.metadata = export_onnx.load_metadata()
        self.checkpoint = self.metadata["checkpoint"]

    def test_wrong_size_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scnet-base.th"
            path.write_bytes(b"x" * (self.checkpoint["size_bytes"] - 1))
            with self.assertRaisesRegex(export_onnx.ExportError, "size"):
                export_onnx.verify_checkpoint(path, self.checkpoint)

    def test_wrong_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scnet-base.th"
            path.write_bytes(b"x" * self.checkpoint["size_bytes"])
            with self.assertRaisesRegex(export_onnx.ExportError, "SHA-256"):
                export_onnx.verify_checkpoint(path, self.checkpoint)

    def test_missing_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(export_onnx.ExportError, "not found"):
                export_onnx.verify_checkpoint(
                    Path(tmp) / "absent.th", self.checkpoint
                )


class SourceVerificationTest(unittest.TestCase):
    def test_missing_and_tampered_source_are_rejected(self):
        upstream = {
            "commit": "0" * 40,
            "source_sha256": {"scnet/SCNet.py": "0" * 64},
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(export_onnx.ExportError, "missing"):
                export_onnx.verify_source(root, upstream)
            target = root / "scnet" / "SCNet.py"
            target.parent.mkdir()
            target.write_text("tampered")
            with self.assertRaisesRegex(export_onnx.ExportError, "SHA-256"):
                export_onnx.verify_source(root, upstream)

    def test_matching_source_is_accepted(self):
        import hashlib

        content = b"pinned"
        digest = hashlib.sha256(content).hexdigest()
        upstream = {"commit": "0" * 40, "source_sha256": {"conf/config.yaml": digest}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "conf").mkdir()
            (root / "conf" / "config.yaml").write_bytes(content)
            self.assertEqual(
                export_onnx.verify_source(root, upstream),
                {"conf/config.yaml": digest},
            )


class OutputLocationTest(unittest.TestCase):
    def test_repository_paths_are_refused(self):
        with self.assertRaises(export_onnx.ExportError):
            export_onnx.ensure_outside_repo(export_onnx.REPO_ROOT / "models")

    def test_temp_paths_are_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(
                export_onnx.ensure_outside_repo(Path(tmp) / "export"),
                (Path(tmp) / "export").resolve(),
            )


@unittest.skipUnless(
    util.find_spec("onnx") and util.find_spec("onnxruntime"),
    "onnx and onnxruntime are optional research dependencies",
)
class OnnxShapeAssertionTest(unittest.TestCase):
    """Exercises the runtime shape assertion against tiny synthetic graphs."""

    def _write_model(self, path, output_shape):
        import onnx
        from onnx import helper, TensorProto

        samples = 3 * 44100
        shape = helper.make_tensor(
            "target_shape",
            TensorProto.INT64,
            [4],
            output_shape,
        )
        reshape_shape = helper.make_tensor(
            "reshape_shape", TensorProto.INT64, [4], [1, 1, 2, samples]
        )
        graph = helper.make_graph(
            [
                helper.make_node("Reshape", ["mix", "reshape_shape"], ["flat"]),
                helper.make_node("Expand", ["flat", "target_shape"], ["stems"]),
            ],
            "shape_probe",
            [helper.make_tensor_value_info("mix", TensorProto.FLOAT, [1, 2, samples])],
            [helper.make_tensor_value_info("stems", TensorProto.FLOAT, output_shape)],
            [reshape_shape, shape],
        )
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_opsetid("", 18)],
            ir_version=10,
        )
        onnx.save(model, str(path))

    def test_matching_output_shape_is_accepted(self):
        metadata = export_onnx.load_metadata()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ok.onnx"
            self._write_model(path, [1, 4, 2, 132300])
            contract = export_onnx.assert_io_contract(path, metadata, 3)
        self.assertEqual(contract["output_runtime"], [1, 4, 2, 132300])

    def test_wrong_output_shape_is_rejected(self):
        metadata = export_onnx.load_metadata()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.onnx"
            self._write_model(path, [2, 4, 2, 132300])
            with self.assertRaisesRegex(export_onnx.ExportError, "runtime output shape"):
                export_onnx.assert_io_contract(path, metadata, 3)


if __name__ == "__main__":
    unittest.main()
