#!/usr/bin/env python3
"""Export the pinned ADTOF Frame_RNN checkpoint to ONNX.

Requires the pinned ADTOF checkout on PYTHONPATH and TF_USE_LEGACY_KERAS=1
because ADTOF is written against the Keras 2 API.

Usage:
    TF_USE_LEGACY_KERAS=1 python export_onnx.py OUTPUT.onnx [OPSET]
"""
import sys

import tensorflow as tf

from adtof.model.model import Model

OPSET = 17
# Frame rate is 100 fps and each frame is 84 log-frequency bins, mono.
INPUT_SIGNATURE = (tf.TensorSpec((None, None, 84, 1), tf.float32, name="x"),)


def main(output_path, opset=OPSET):
    import tf2onnx

    model, _ = Model.modelFactory(modelName="Frame_RNN", scenario="adtofAll", fold=0)
    assert model.weightLoadedFlag, "pretrained weights were not loaded"
    onnx_model, _ = tf2onnx.convert.from_keras(
        model.model,
        input_signature=INPUT_SIGNATURE,
        opset=opset,
        output_path=output_path,
    )
    print(f"exported {output_path} (opset {opset}, {len(onnx_model.graph.node)} nodes)")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        print(__doc__)
        raise SystemExit(2)
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) == 3 else OPSET)
