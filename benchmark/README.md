# Drum benchmark

A reproducible, model-independent harness for drum separation and transcription.
It implements the provisional protocol in
[`../docs/research/benchmark-methodology.md`](../docs/research/benchmark-methodology.md)
and is deliberately usable without Demucs or ADTOF being adopted.

> **Status: research plumbing.** The bundled reference models are non-production
> fixtures. Synthetic scores are never accuracy evidence. No baseline has been
> established for a real model yet.

## Layout

| Path | Purpose |
| --- | --- |
| `drum_bench/models.py` | `SeparationModel`/`TranscriptionModel` protocols, registry and reference models |
| `drum_bench/adapters.py` | Optional Demucs/ADTOF adapters (lazy imports only) |
| `drum_bench/datasets.py` | Manifest validation, checksums, BabySlakh/Groove MIDI/E-GMD adapters, gated schemas |
| `drum_bench/splits.py` | Recording-level splits, leakage checks, held-out lock |
| `drum_bench/metrics.py` | Per-instrument transcription and separation metrics |
| `drum_bench/pipeline.py` | Combined mixture/separated-stem evaluation |
| `drum_bench/results.py` | Versioned JSON result plus Markdown summary |
| `drum_bench/regression.py` | Baseline comparison and regression gates |
| `browser/` | `onnxruntime-web` headless-Chromium measurement harness |
| `tests/` | Hand-computed metric tests, leakage/lock tests, network-free end-to-end fixture |

## Install

Python 3.11+ and NumPy are required. The pinned set was verified on Python 3.14.

```bash
cd benchmark
python3 -m venv .venv
.venv/bin/pip install -r requirements.lock.txt
.venv/bin/pip install -e .
```

Optional extras are never required: `pip install -e '.[onnx]'` for the browser
self-test generator, and Demucs/ADTOF installed separately from their own pinned
repositories if a research run explicitly uses them.

## Quick start (network-free fixture)

```bash
cd benchmark
.venv/bin/python -m drum_bench make-fixture --root /tmp/drum-bench-fixture
.venv/bin/python -m drum_bench validate-manifest \
  --manifest /tmp/drum-bench-fixture/babyslakh-fixture.manifest.json \
  --root /tmp/drum-bench-fixture --verify-files
.venv/bin/python -m drum_bench splits \
  --manifest /tmp/drum-bench-fixture/babyslakh-fixture.manifest.json \
  --root /tmp/drum-bench-fixture --hash-files
.venv/bin/python -m drum_bench run \
  --manifest /tmp/drum-bench-fixture/babyslakh-fixture.manifest.json \
  --root /tmp/drum-bench-fixture \
  --separator reference-identity --transcriber reference-spectral-flux \
  --output-dir /tmp/drum-bench-out
.venv/bin/python -m drum_bench run \
  --manifest /tmp/drum-bench-fixture/groove-fixture.manifest.json \
  --root /tmp/drum-bench-fixture --output-dir /tmp/drum-bench-groove
```

The fixture is generated audio: it tests parsing, splits, metrics and reporting
only. Its scores must not be cited as separation or transcription accuracy.

## Dataset manifests

A manifest is JSON (`schema_version: 1`) with a dataset identity, licence and
tracks. Every declared file must have a SHA-256 checksum; paths are relative to
`--root` and may not escape it.

```json
{
  "schema_version": 1,
  "dataset": {
    "name": "BabySlakh",
    "version": "1.0",
    "source_url": "https://zenodo.org/records/3553458",
    "licence": "CC BY 4.0",
    "licence_url": "https://creativecommons.org/licenses/by/4.0/"
  },
  "download": {
    "url": "https://example.invalid/babyslakh.zip",
    "sha256": "<64 hex characters>",
    "filename": "babyslakh.zip"
  },
  "tracks": [
    {
      "id": "Track00001",
      "recording": "Track00001",
      "split": "development",
      "files": {
        "mixture": "audio/Track00001/mix.wav",
        "drums": "audio/Track00001/drums.wav",
        "midi": "midi/Track00001/drums.mid"
      },
      "checksums": {
        "mixture": "sha256:<hex>",
        "drums": "sha256:<hex>",
        "midi": "sha256:<hex>"
      }
    }
  ]
}
```

Adapters:

| Dataset | Required file roles | Notes |
| --- | --- | --- |
| BabySlakh | `mixture`; optional `drums`, `bass`, `other`, `vocals`, `midi` | Audio + aligned MIDI; CC BY 4.0 |
| Groove MIDI | `midi` | MIDI-only; velocity truth is MIDI-derived |
| E-GMD | `midi` | Optional MIDI-only adapter |
| MUSDB18, MDB Drums, ENST-Drums | none | **Gated**: see below |

`download_dataset` refuses to run without `acknowledge_licence=True`, verifies the
archive SHA-256 before extraction, and writes only under a cache directory outside
the repository. There is no implicit download.

### Gated / non-commercial datasets

MUSDB18, MDB Drums and ENST-Drums are represented only as documented schemas.
They have no download code and are never used by default. Access requires an
explicit local path and acknowledgement:

```python
from drum_bench.datasets import GatedDatasetAdapter
adapter = GatedDatasetAdapter(
    "MUSDB18",
    local_path="/data/musdb18",       # must already exist
    licence_acknowledged=True,        # explicit review acknowledgement
)
```

In CLI terms, a follow-up must add a `--local-path`/`--acknowledge-licence` path;
the current CLI intentionally does not expose gated data. `python -m drum_bench
list-gated` prints the recorded terms and reasons.

## Splits, leakage and held-out lock

`python -m drum_bench splits ...` enforces:

- one split per **recording** (a recording appearing in two splits is an error);
- unique track IDs;
- warnings for duplicate audio/MIDI content hashes;
- warnings when related datasets (for example Groove MIDI and E-GMD, or
  MedleyDB/MUSDB18/DSD100) appear in different splits.

The held-out split is locked. `run` requires both `--allow-heldout` and a
non-empty `--heldout-reason`; the reason is recorded in the result provenance.
Split manifests can be written with `--output-dir`.

## Metrics

### Transcription

One-to-one greedy nearest matching **per instrument** within an onset tolerance
(default **±50 ms**, `--tolerance`). Metrics: per-instrument precision, recall,
F1 and support; macro F1 over instruments with reference support or predictions;
onset absolute-error median and 95th percentile for matched pairs; false
positives and misses. Velocity MAE is reported **only** when the dataset has
reliable velocity truth (MIDI-derived), and is labelled `velocity_source:
"midi-derived"`.

Edge cases are explicit: precision is 0 with no predictions, recall is 0 with no
references, F1 is 0 when either is 0, and an entirely empty reference and
prediction gives macro F1 1.0. No matches means onset error is `null`.

### Separation

- **SI-SDR** per target stem, in dB (scale-invariant).
- **SDR** optionally, in dB.
- **Residual drums**: the drumless estimate is projected onto the true drum
  signal; `10 log10(||projection||² / ||true drums||²)` dB, lower (more negative)
  is better.
- **Non-drum damage**: SI-SDR of the drumless estimate against the true non-drum
  signal, plus symmetric log-spectral distance (LSD, dB) as a distortion guard.
- Silent references return `null` rather than a fabricated number.

### Separation ground-truth controls

`drum_bench/separation_controls.py` builds a deterministic stereo fixture whose
drum and non-drum buses are known exactly and summed to the mixture. It scores
the original mixture, true backing, silence, delayed drums, 1.1x
over-subtraction, damaged bass, anti-phase channel damage and a seam click. Each
case reports the existing metric keys unchanged plus explicit backing/drums
SI-SDR, residual projection, non-drum LSD, peak/clipping, seam step and channel
damage (with a mono fold-down for comparison). Silent references or estimates
are reported as `None` with a reason, never as a number. Time-aligned values are
auxiliary and never decide an assertion.

```bash
cd benchmark
python -m drum_bench separation-controls \
  --output records/2026-12-22-separation-ground-truth-controls.json --check
```

The committed report is the machine-readable output; the `--check` flag exits
non-zero if any control assertion fails. This validates metric behaviour on
synthetic additive mixes only; it is not separation accuracy.

### Combined pipeline

`run` transcribes both the mixture and the separated `drums` stem and reports
both, so a pipeline that only looks good after separation is visible.

## Results

`run --output-dir DIR` writes `result.json` (schema v1, see
`schema/result.schema.json`) and `result.md`. Both include git SHA, timestamp,
environment and package versions, dataset versions and checksums, model IDs,
split, metrics, timings and limitations. Held-out access adds the recorded
reason.

## Regression gates

A baseline is keyed by model, dataset and split:

```json
{
  "schema_version": 1,
  "entries": {
    "model=reference-spectral-flux|dataset=BabySlakh|split=validation": {
      "metrics": {"macro_f1": 0.8, "residual_drums_db": -20.0}
    }
  }
}
```

`python -m drum_bench compare --baseline baseline.json --result result.json
[--key KEY]` exits **0** when unchanged/improved and **1** on regression.

Documented absolute tolerances: **0.01** for primary metrics and **0.01** for
guard metrics. A primary metric (macro F1, drums/drumless SI-SDR) dropping more
than 0.01 fails; a guard metric (residual drums, LSD, onset median/p95, false
positives, misses, velocity MAE) worsening more than 0.01 fails. A baseline
metric missing from the current result fails conservatively. Directions are
declared per metric in `regression.py`.

## Browser harness

```bash
cd benchmark/browser
npm ci
node self-test.mjs --workdir /tmp/drum-bench-browser \
  --python ../.venv/bin/python --chromium /usr/bin/chromium
```

`self-test.mjs` generates a tiny `Relu(x + 1)` ONNX graph (no weights), loads it
with `onnxruntime-web` under **WASM** in headless Chromium, checks the output and
prints load time, real-clock inference time, memory (where exposed), Chromium
version and WebGPU status. WebGPU is reported **unvalidated** unless an
adapter-backed session actually runs (`--try-webgpu` attempts it). A WASM run
never validates WebGPU.

Generic harness use:

```bash
node harness.mjs --onnx /path/model.onnx \
  --input '{"shape":[1,4],"data":[1,2,-3,4]}' --backend wasm
```

No model weights are committed.

## Practical subset

`docs/research/records/2026-12-13-drum-benchmark-framework.md` records the
practical-subset runs, measured runtime, dataset checksums and limitations. Full
dataset runs are out of scope for CI; a bounded subset is the intended use.

## Limitations

- Reference models are plumbing fixtures, not product candidates.
- The core WAV reader supports PCM WAV only; other formats need an adapter.
- CI CPU timings are not user hardware or browser latency.
- Demucs/ADTOF adapters are optional and untested without those extras.
- MIDI-derived velocity is annotation truth, not measured acoustic velocity.
- Gated datasets are documented but not used.
