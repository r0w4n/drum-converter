import json

from drum_bench.cli import main
from drum_bench.fixture import create_fixture
from drum_bench.regression import flatten_metrics
from drum_bench.results import load_result


def test_audio_pipeline_end_to_end(tmp_path, capsys):
    paths = create_fixture(tmp_path / "data")
    output = tmp_path / "out"
    code = main(
        [
            "run",
            "--manifest",
            str(paths["babyslakh_manifest"]),
            "--root",
            str(paths["root"]),
            "--separator",
            "reference-identity",
            "--transcriber",
            "reference-spectral-flux",
            "--output-dir",
            str(output),
        ]
    )
    assert code == 0
    result = load_result(output / "result.json")
    assert result["metrics"]["mode"] == "audio-pipeline"
    assert result["metrics"]["aggregate"]["tracks"] == 1
    assert result["dataset"]["name"] == "BabySlakh"
    assert (output / "result.md").is_file()
    assert "plumbing" in (output / "result.md").read_text()


def test_groove_symbolic_end_to_end(tmp_path):
    paths = create_fixture(tmp_path / "data")
    output = tmp_path / "out"
    code = main(
        [
            "run",
            "--manifest",
            str(paths["groove_manifest"]),
            "--root",
            str(paths["root"]),
            "--output-dir",
            str(output),
        ]
    )
    assert code == 0
    result = load_result(output / "result.json")
    assert result["metrics"]["mode"] == "symbolic-midi"
    assert result["metrics"]["macro_f1_mean"] == 1.0
    assert result["metrics"]["velocity_source"] == "midi-derived"


def test_heldout_lock_via_cli(tmp_path):
    paths = create_fixture(tmp_path / "data")
    code = main(
        [
            "run",
            "--manifest",
            str(paths["babyslakh_manifest"]),
            "--root",
            str(paths["root"]),
            "--split",
            "held-out",
        ]
    )
    assert code == 2
    code = main(
        [
            "run",
            "--manifest",
            str(paths["babyslakh_manifest"]),
            "--root",
            str(paths["root"]),
            "--split",
            "held-out",
            "--allow-heldout",
            "--heldout-reason",
            "final report",
            "--output-dir",
            str(tmp_path / "heldout"),
        ]
    )
    # Fixture has no held-out tracks, so the lock opens but the split is empty.
    assert code == 2


def test_compare_cli_exit_codes(tmp_path):
    paths = create_fixture(tmp_path / "data")
    output = tmp_path / "out"
    assert main(
        [
            "run",
            "--manifest",
            str(paths["babyslakh_manifest"]),
            "--root",
            str(paths["root"]),
            "--output-dir",
            str(output),
        ]
    ) == 0
    result = json.loads((output / "result.json").read_text())
    key = "model=reference-spectral-flux|dataset=BabySlakh|split=development"
    flat = flatten_metrics(result["metrics"])
    baseline = {"schema_version": 1, "entries": {key: {"metrics": flat}}}
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps(baseline))
    assert main(["compare", "--baseline", str(baseline_path), "--result", str(output / "result.json"), "--key", key]) == 0

    baseline["entries"][key]["metrics"]["aggregate.transcription_mixture.macro_f1"] = 1.0
    baseline_path.write_text(json.dumps(baseline))
    assert main(["compare", "--baseline", str(baseline_path), "--result", str(output / "result.json"), "--key", key]) == 1
