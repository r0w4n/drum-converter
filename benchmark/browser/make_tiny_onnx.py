#!/usr/bin/env python3
"""Generate a tiny ONNX model for the browser self-test.

The graph is ``Relu(X + 1)`` with fixed shape ``[1, 4]``. It contains no
pretrained weights and is generated on demand; it is never committed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build_model() -> onnx.ModelProto:
    constant = numpy_helper.from_array(np.ones((1, 4), dtype=np.float32), name="one")
    nodes = [
        helper.make_node("Add", ["x", "one"], ["sum"], name="add"),
        helper.make_node("Relu", ["sum"], ["y"], name="relu"),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny_relu_add",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
        [constant],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build_model(), output)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
