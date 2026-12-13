# Experiment: reproducible drum benchmark framework

- **Status:** complete (framework + practical subset; no product baseline)
- **Owner / issue:** r0w4n/drum-converter issue #20
- **Date:** 2026-12-13
- **Related decision:** none; no model or dataset is adopted by this record

## Hypothesis

A model-independent benchmark can be built from manifest-driven dataset
adapters, recording-level splits, hand-tested metrics, versioned results and a
baseline comparator, and can run a bounded real-data subset on a CPU-only GitHub
Actions runner without depending on Demucs or ADTOF.

This is supported for the harness and the practical subset. It is **not** a
claim that any model is accurate: the bundled reference separator/detector are
plumbing fixtures.

## Baseline

There is no prior benchmark in this repository, so there is no product baseline
to regress. The provisional protocol in
[`../benchmark-methodology.md`](../benchmark-methodology.md) is the reference
design. The reference models are:

| Reference | ID | Nature |
| --- | --- | --- |
| Identity separator | `reference-identity` | Returns the mixture as `drums`, silence as `drumless`; non-production |
| Spectral-flux detector | `reference-spectral-flux` | Deterministic onset picker with a crude band-energy instrument label; no velocity; non-production |

Demucs and ADTOF adapters exist in `benchmark/drum_bench/adapters.py` but import
their heavy dependencies only inside their constructors. They were not
installed or run.

## Implementation

The package is `benchmark/drum_bench/`:

- model protocols, registry and reference models;
- manifest validation with required per-file SHA-256 checksums and path-escape
  refusal;
- BabySlakh, Groove MIDI and optional E-GMD adapters; MUSDB18, MDB Drums and
  ENST-Drums are gated schemas with no download code;
- recording-level split validation, duplicate audio/MIDI hash warnings, shared
  ancestry warnings and a held-out lock requiring both a flag and a reason;
- per-instrument transcription metrics, onset median/p95, SI-SDR, SDR, residual
  drum energy, non-drum damage (SI-SDR and log-spectral distance);
- versioned JSON results plus Markdown summaries with git SHA, environment,
  package versions, dataset checksums, model IDs, timings and limitations;
- baseline regression comparison with documented 0.01 absolute tolerances;
- a headless-Chromium `onnxruntime-web` harness and WASM self-test.

`benchmark/README.md` documents exact commands and manifest schemas.

## Dataset and model versions

| Item | Version / source | Checksum | Licence |
| --- | --- | --- | --- |
| BabySlakh | `16k-zenodo-4603870`, <https://zenodo.org/records/4603870> | archive 882,818,115 B, SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` (Zenodo MD5 `311096dc2bde7d61c97e930edbfc7f78`) | CC BY 4.0 |
| Groove MIDI | `v1.0.0-midionly`, <https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip> | 3,260,318 B, SHA-256 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e` | CC BY 4.0 |
| Chromium | 158.0.8127.0, headless | n/a | n/a |
| onnxruntime-web | 1.31.1 (npm, pinned) | `benchmark/browser/package-lock.json` | MIT |

The practical subset used 3 of the 20 BabySlakh tracks (`Track00001`–
`Track00003`, development) and 20 Groove MIDI files from `drummer1`
(development). Groove recordings were defined as `drummer/session` directories
and split by drummer, with `drummer2` validation and `drummer3` held-out
represented in the manifest but not run.

## Execution environment

- Linux x86_64, 4 vCPU, 15 GiB RAM, CPU only (no GPU).
- Python 3.14.4, NumPy 2.5.5, pytest 9.2.0, onnx 1.23.2, onnxruntime 1.32.0.
- Node 24.22.3, Chromium 158.0.8127.0.
- No audio, archives or weights were written into the repository; datasets
  lived under `/tmp/opencode/datasets` and were not committed.

## Exact commands

```bash
# Unit, leakage, regression and end-to-end tests
cd benchmark
python -m pytest -q

# Bounded BabySlakh audio run
python -m drum_bench validate-manifest --manifest babyslakh-manifest.json \
  --root babyslakh_16k --verify-files
python -m drum_bench splits --manifest babyslakh-manifest.json \
  --root babyslakh_16k --hash-files
python -m drum_bench run --manifest babyslakh-manifest.json \
  --root babyslakh_16k --split development \
  --separator reference-identity --transcriber reference-spectral-flux \
  --output-dir babyslakh-out

# Groove MIDI symbolic run
python -m drum_bench run --manifest groove-manifest.json --root groove \
  --split development --output-dir groove-out

# Browser WASM self-test (node_modules installed from the committed lock)
cd benchmark/browser
node self-test.mjs --workdir browser-work --python ../../venv/bin/python \
  --chromium /usr/bin/chromium
```

## Metrics

| Run | Metric | Value | Note |
| --- | --- | --- | --- |
| BabySlakh subset | tracks | 3 | bounded subset |
| BabySlakh subset | runtime / peak RSS | 3.23 s / 291,548 KiB | single CI CPU run |
| BabySlakh subset | mixture macro F1 | 0.1402 | reference detector |
| BabySlakh subset | drums-stem macro F1 | 0.1402 | identity separator |
| BabySlakh subset | drums SI-SDR | -5.79 dB | identity separator; not quality |
| BabySlakh subset | residual drums | `null` (per-track `-inf`) | zero drumless estimate; aggregate filters non-finite |
| BabySlakh subset | separation / mixture transcription / drums transcription | 1.05 ms / 307.9 ms / 300.9 ms | mean per track |
| Groove MIDI subset | tracks | 20 | development |
| Groove MIDI subset | runtime / peak RSS | 0.26 s / 42,872 KiB | single CI CPU run |
| Groove MIDI subset | macro F1 mean | 1.0 | symbolic oracle, plumbing only |
| Browser self-test | WASM load / inference | 585.8–840.8 ms / 9.6–16.4 ms | two runs, no warm-up; indicative |
| Browser self-test | max absolute error | 0.0 | tiny generated `Relu(x+1)` model |
| Browser self-test | WebGPU | **unvalidated** | no adapter-backed session ran |
| Tests | pytest | 41 passed, 1 skipped | Chromium test skipped unless explicitly enabled |

Compact machine-readable evidence:
[`benchmark/records/2026-12-13-practical-subset.json`](../../../benchmark/records/2026-12-13-practical-subset.json).

## Regressions

Against the BabySlakh subset metrics, an unchanged baseline **passes**. Setting
the baseline `aggregate.transcription_mixture.macro_f1` to `0.9` makes the
comparison **fail** with:

```json
{
  "metric": "aggregate.transcription_mixture.macro_f1",
  "kind": "primary",
  "baseline": 0.9,
  "current": 0.14019026216843472,
  "delta": -0.7598097378315654,
  "reason": "primary metric dropped beyond tolerance 0.01"
}
```

Full pass/fail output:
[`benchmark/records/2026-12-13-regression-demo.json`](../../../benchmark/records/2026-12-13-regression-demo.json).
A committed plumbing baseline for the deterministic synthetic fixture is
`benchmark/baselines/reference-fixture.json`; it is explicitly **not** accuracy
evidence.

## Results

**Measured:**

- Manifests for both real datasets validated; all declared track checksums
  verified; recording-level split checks produced no leakage warnings.
- The bounded BabySlakh audio pipeline and the Groove MIDI symbolic pipeline
  both completed and emitted JSON + Markdown results.
- The regression comparator passes an unchanged baseline and exits non-zero on
  a deliberately worsened primary metric.
- The browser harness generated a tiny ONNX model, loaded it under WASM and
  reproduced the expected output exactly in headless Chromium.

**Not measured / negative:**

- No real separation or transcription model was benchmarked; there is no
  accuracy baseline.
- WebGPU was not validated.
- The full BabySlakh archive (20 tracks, 883 MB) was not run; only 3 tracks.
- Browser latency is a single-run figure from a CPU-only runner, not user
  hardware.

## Limitations

- The practical subset is small and the reference models are intentionally
  weak; the scores say nothing about model quality.
- Groove MIDI velocity is MIDI annotation truth, not acoustic velocity.
- The BabySlakh adapter is manifest-driven: drum stems and MIDI had to be
  selected from Slakh metadata when building the manifest.
- WAV PCM is the only audio format in the core; FLAC/MP3 need an adapter.
- The Groove manifest used a drummer-based split for the subset; the full
  dataset needs a reviewed recording-level split.
- CI currently only checks `README.md` and whitespace, so the benchmark is not
  yet wired into CI. That is a follow-up, not part of this issue.

## Recommendation

The harness is ready for the next baseline task: run a licensed reference
separation and transcription model over a fixed bounded BabySlakh/Groove subset,
record its metrics as the first real baseline, and only then begin
evidence-driven optimisation. Keep the practical subset bounded and document
any run that exceeds the CI budget instead of weakening it.
