#!/usr/bin/env python3
"""Export the pinned ADTOF Frame_RNN checkpoint to ONNX for the browser demo.

The ADTOF weights are CC BY-NC-SA 4.0 and are NOT distributed in this
repository. Obtain the pinned checkout yourself:

    git clone https://github.com/MZehren/ADTOF.git
    git -C ADTOF checkout b3968fb332f69b65ee07c089fc62f436503755db

Then, from this directory, with ADTOF on PYTHONPATH:

    PYTHONPATH=/path/to/ADTOF TF_USE_LEGACY_KERAS=1 python tools/export_model.py model/adtof.onnx

`model/` is gitignored. The same export is used by research/adtof/export_onnx.py.
"""
import os
import sys

import tensorflow as tf

from adtof.model.model import Model

OPSET = 17
# 100 fps, 84 log-frequency bins, mono input.
INPUT_SIGNATURE = (tf.TensorSpec((None, None, 84, 1), tf.float32, name="x"),)


def main(output_path, opset=OPSET):
    import tf2onnx

    model, _ = Model.modelFactory(modelName="Frame_RNN", scenario="adtofAll", fold=0)
    assert model.weightLoadedFlag, "pretrained weights were not loaded"
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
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
