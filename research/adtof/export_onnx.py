#!/usr/bin/env python3
"""Export the pinned ADTOF Frame_RNN checkpoint to ONNX.

Requires the pinned ADTOF checkout on PYTHONPATH and TF_USE_LEGACY_KERAS=1
because ADTOF is written against the Keras 2 API.

The output must be outside the repository. After export the script records the
file size and SHA-256 in a sidecar JSON manifest next to the model and compares
them with previously recorded exports. ONNX export is *not* byte-deterministic:
the same pinned checkpoint/opset has produced 1,817,439, 1,817,507 and 1,817,549
byte files with different checksums, and later runs produced six more distinct
sizes. The differing files are semantically identical (same op multiset,
bit-identical ONNX Runtime outputs); only tf2onnx-generated tensor names and
initializer order differ, and PYTHONHASHSEED=0 does not stabilise them.
Numerical parity is verified separately by smoke_parity.py.

Usage:
    TF_USE_LEGACY_KERAS=1 python export_onnx.py OUTPUT.onnx [OPSET]
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import tensorflow as tf

from adtof.model.model import Model

OPSET = 17
# Frame rate is 100 fps and each frame is 84 log-frequency bins, mono.
INPUT_SIGNATURE = (tf.TensorSpec((None, None, 84, 1), tf.float32, name="x"),)
REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# Exports recorded by earlier runs of this same pinned checkpoint and opset.
# They differ in both size and bytes, which is why export determinism is not
# claimed. Sources are the dated records under docs/research/records/.
RECORDED_EXPORTS = {
    "3fe9cbcd5d7d6ac59b608600e241126ae61b1b4a1f53eb32c04ca5784056a05c": (
        1817439, "2026-12-14-adtof-browser-latency-memory.md"),
    "889f34f65d46d27d30019f4e9ca7876947c01cc5b4f6f05780bec4b666ca5754": (
        1817507, "2026-12-14-adtof-browser-transcription-demo.md"),
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_outside_repo(output_path):
    resolved = Path(output_path).expanduser().resolve()
    if resolved == REPO_ROOT or REPO_ROOT in resolved.parents:
        raise SystemExit(
            f"refusing to write {resolved} inside the repository; "
            "exported models and manifests are scratch artifacts")
    return resolved


def main(output_path, opset=OPSET):
    import tf2onnx

    output_path = ensure_outside_repo(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model, _ = Model.modelFactory(modelName="Frame_RNN", scenario="adtofAll", fold=0)
    assert model.weightLoadedFlag, "pretrained weights were not loaded"
    onnx_model, _ = tf2onnx.convert.from_keras(
        model.model,
        input_signature=INPUT_SIGNATURE,
        opset=opset,
        output_path=str(output_path),
    )

    size = os.path.getsize(output_path)
    digest = sha256(output_path)
    manifest = {
        "model": output_path.name,
        "bytes": size,
        "sha256": digest,
        "opset": opset,
        "graph_nodes": len(onnx_model.graph.node),
        "tensorflow": tf.__version__,
        "tf2onnx": tf2onnx.__version__,
        "recorded_match": RECORDED_EXPORTS.get(digest, [None, None])[1],
        "byte_deterministic": False,
    }
    manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    print(f"exported {output_path} (opset {opset}, {len(onnx_model.graph.node)} nodes)")
    print(f"onnx bytes: {size}")
    print(f"onnx sha256: {digest}")
    print(f"manifest: {manifest_path}")
    if digest in RECORDED_EXPORTS:
        expected_size, source = RECORDED_EXPORTS[digest]
        print(f"matches recorded export ({expected_size} bytes) from {source}")
    else:
        known = ", ".join(f"{size} B {sha[:12]}" for sha, (size, _) in RECORDED_EXPORTS.items())
        print("does not match a recorded export; ONNX bytes are not deterministic "
              f"(known exports: {known}, plus a 1817549 B export with no recorded sha256)")
        print("verify numerical parity with: python smoke_parity.py OUTPUT.onnx parity.json")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        print(__doc__)
        raise SystemExit(2)
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) == 3 else OPSET)
