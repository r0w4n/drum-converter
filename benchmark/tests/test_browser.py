import json
import os
from pathlib import Path
import subprocess

import pytest

BROWSER_DIR = Path(__file__).resolve().parents[1] / "browser"


def test_browser_assets_are_pinned():
    package = json.loads((BROWSER_DIR / "package.json").read_text())
    assert package["dependencies"]["onnxruntime-web"] == "1.31.1"
    assert package["dependencies"]["puppeteer-core"] == "24.34.0"
    page = (BROWSER_DIR / "page.html").read_text()
    assert "validated: false" in page
    assert "navigator.gpu" in page


def test_tiny_onnx_model_generates(tmp_path):
    pytest.importorskip("onnx")
    import sys

    sys.path.insert(0, str(BROWSER_DIR))
    import make_tiny_onnx

    model = make_tiny_onnx.build_model()
    assert [node.op_type for node in model.graph.node] == ["Add", "Relu"]
    assert model.graph.input[0].type.tensor_type.shape.dim[1].dim_value == 4


@pytest.mark.skipif(
    os.environ.get("DRUM_BENCH_BROWSER_TEST") != "1",
    reason="set DRUM_BENCH_BROWSER_TEST=1 with node_modules installed to run Chromium",
)
def test_browser_self_test(tmp_path):
    completed = subprocess.run(
        ["node", "self-test.mjs", "--workdir", str(tmp_path)],
        cwd=BROWSER_DIR,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert '"passed": true' in completed.stdout
