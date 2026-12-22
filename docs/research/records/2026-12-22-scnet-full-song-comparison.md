# Experiment: Full-song SCNet comparison against Open-Unmix and backing truth

- **Status:** complete (offline contract); real MDB-11 comparison unmeasured
- **Owner / issue:** r0w4n/drum-converter issue 153 (DC08); primary dependency issue 140 closed as completed, admission dependency issue 152
- **Date:** 2026-12-22
- **Related decision:** [`ADR-0004-separation-model-strategy.md`](../decisions/ADR-0004-separation-model-strategy.md) (proposed) and [`ADR-0002-dataset-roles-and-split-policy.md`](../decisions/ADR-0002-dataset-roles-and-split-policy.md) (proposed)
- **Machine-readable output:** [`research/scnet/tests/fixtures/fixture-report.json`](../../../research/scnet/tests/fixtures/fixture-report.json) and its input hash contract [`fixture-song.json`](../../../research/scnet/tests/fixtures/fixture-song.json)

> This record validates the comparison harness on a deterministic fixture. It
> reports no SCNet separation accuracy, runs no SCNet model and reads no
> third-party audio. The MDB-11 command is pinned but its output is unmeasured
> here.

## Hypothesis

If the comparison harness is sound, then a full song can be processed through
the fixed 3 s SCNet export without ever passing the full song to that graph;
overlap-add with a padded non-divisible tail returns exactly the input length;
source order and stereo layout can be proved from known signals and a
deliberately permuted control is rejected; and a report that records a runtime
failure cannot declare a winner even when some songs produced metrics.

**Outcome: supported for the deterministic fixture.** The harness controls pass;
the real SCNet-versus-Open-Unmix MDB-11 comparison was not run in this task.

## Baseline

The pinned SCNet export is fixed-length: input `mix` `[1, 2, 132300]`, output
`stems` `[1, 4, 2, 132300]` for the 3 s fixture
([ONNX export record](2026-12-21-scnet-onnx-export.md)). The unchanged
Open-Unmix drums-only baseline on the same MDB test manifest is the recorded
`umxhq`, `targets: ["drums"]`, `niter: 0` result in
`research/separation-strategy/logs/openunmix-mdb-quality-drums0.json`
([Open-Unmix MDB quality record](2026-12-15-openunmix-mdb-quality-and-transcription.md)).
No prior full-song SCNet comparison existed, and the earlier web harness only
ran a 3 s clip.

The metric definitions are the existing `drum_bench.metrics` functions, not new
definitions: SI-SDR, SDR, residual drum projection and log-spectral distance.

## Change

Added `research/scnet/compare_full_song.py` with two modes:

- `fixture`: a deterministic additive stereo song and a context-free stand-in
  separator, plus known-signal source-order and native-context controls.
- `mdb`: reads the committed MDB manifest, verifies each track's checksums,
  runs the fixed-window SCNet ONNX graph segment by segment, optionally runs a
  separate native-context graph exported for the song length, and joins the
  unchanged Open-Unmix drums-only baseline.

`export_onnx.py` also gains an explicit `--samples` length option so a
native-context graph can match a song's exact sample count; the default 3 s
export path is unchanged. The single comparison variable is the harness.
Production code, the SCNet checkpoint, the default exported graph, the
Open-Unmix baseline and the benchmark metrics are unchanged.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | MDB Drums | Manifest commit `b29e2d63c3a023506f4bf353c5b2e8a558eed135`; 11 MIREX 2017 test tracks | CC BY-NC-SA 4.0 | validation manifest label; held-out material untouched |
| Dataset (fixture) | Repository-generated additive stereo fixture | seed-free deterministic signals; hash contract `dee5cb8b...42a8` | Repository-generated; no third-party material | N/A - synthetic fixture |
| Separation model | SCNet base, pinned ONNX export | Checkpoint SHA-256 `f8aff3bc...5ff5`; 3 s graph window 132300 samples | MIT for weights per the author's statement; MUSDB18-HQ training terms unresolved | Pretrained; no fine-tuning |
| Baseline | Open-Unmix `umxhq`, drums only | Baseline JSON SHA-256 `01a2264f...f2a4`; `niter=0`, `wiener_win_len=300` | Open-Unmix weights/training terms unresolved elsewhere | Same MDB tracks |
| Comparison harness | `research/scnet/compare_full_song.py` | Fixture report SHA-256 `58b8f24c...25bc` | Repository code | N/A |

No recording appears in more than one split. The MDB manifest is the existing
validation-labelled MIREX test set; no held-out audio is read.

## Parameters

| Parameter | Value |
| --- | --- |
| Fixed SCNet window | 132300 samples (3 s at 44.1 kHz) |
| Segmentation hop | 66150 samples (50% overlap) for the MDB command; 1024 for the fixture |
| Synthesis window | Raised cosine with a 0.05 floor, normalised by the summed weights |
| Tail policy | Zero-pad only the final window; trim to the exact input length |
| Source order | `drums`, `bass`, `other`, `vocals`, checked against `metadata.json` |
| Primary metrics | Raw stereo SI-SDR/SDR, residual drums, non-drum LSD |
| Secondary metrics | Mono fold-down for Open-Unmix comparability; lag-aligned drums/drumless |
| Winner rule | Mean mono drums SI-SDR over complete songs; no winner unless every requested song and comparison is complete |
| Fixture | 8000 Hz, 5000 samples, 2048-sample window, 1024 hop |
| Defaults left unchanged | SCNet checkpoint, graph, source order, sample rate, Open-Unmix baseline and benchmark metric definitions |

## Execution environment

- Code commit: this issue's checkout; the trusted workflow owns branches and commits
- OS / hardware: Linux x86_64, Central AI Workflow CI runner, CPU only
- Browser and version: none; no browser ran in this task
- Runtime: CPython 3.14.4 with NumPy 2.5.5 for the focused offline tests
- Dependencies and versions: `numpy==2.5.5`; ONNX Runtime and Torch were not available in this focused environment, so the real model command was not run
- Exact command(s): see [Exact commands](#exact-commands)

## Reproducibility

- Random seeds: the MDB path has no randomness; the fixture is generated from
  fixed signals, and test-only signals use fixed `numpy.random.default_rng`
  seeds (7, 11, 13, 21).
- Number of runs and aggregation: one deterministic fixture run; report floats
  are rounded to six decimals. The real MDB run is one pass per song with no
  repeat or spread.
- Raw artifacts and logs location: `$RUNNER_TEMP` for the generated fixture
  report and any MDB report; only the two small fixture JSON files are committed.
- Steps for another agent to reproduce: install NumPy, run the fixture command
  and the focused tests. For real audio, export the 3 s ONNX graph and run the
  pinned MDB command with an authorised MDB root.
- Known nondeterminism: none in the fixture hash contract. BLAS reductions can
  reorder across CPU or thread counts, so the committed fixture report is
  validated for schema and input hashes rather than exact floats. ONNX Runtime
  and model weights are the remaining real-run variables.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Exact output length | Padded overlap-add output trimmed to the song length | Fixed graph returns 3 s only | 5000 in / 5000 out on the fixture | Contract control |
| Overlap-add identity | Reconstruct a signal through a pointwise separator | No full-song path | Max abs below 2e-6 in the test | Contract control |
| Non-divisible tail | Last segment starts at `total - window` | No tail policy | Starts `[0, 1024, 2048, 2952]`, padded tail 0 | Contract control |
| Source order | Gain-invariant correlation matrix against known sources | No full-song probe | Fixture order `True`, stereo layout `True`, recovered gain 1.3 | Contract control |
| Permuted control | Deliberately permute the estimated sources | None | `order_ok = False` | Negative control |
| Mixture reconstruction | Sum of sources versus mixture | No full-song path | Max abs 0.0, gain 1.0, relative error -147.13 dB on the fixture | Contract control |
| Backing comparison | `mixture - estimated drums` versus sum of other sources | No full-song path | SI-SDR `inf`, LSD 0.21 dB on the fixture | Contract control |
| Drums SI-SDR | Raw stereo drums estimate versus MDB drum stem | Open-Unmix mono -8.51 dB mean | Fixture -4.09 dB; MDB unmeasured | Not a model result |
| Drumless SI-SDR | Mixture minus estimated drums versus backing truth | Open-Unmix mono 5.01 dB mean | Fixture 4.00 dB; MDB unmeasured | Not a model result |
| Residual drums | Projection of drumless estimate on the true drums | Open-Unmix mono -16.52 dB mean | Fixture -6.08 dB; MDB unmeasured | Not a model result |
| Non-drum damage | Symmetric log-spectral distance on the backing | Open-Unmix mono 10.37 dB mean | Fixture 50.98 dB; MDB unmeasured | Not a model result |
| Clipping | Peak and samples at or above full scale | Not previously reported per song | Fixture peak 0.644, zero clipped samples | Contract control |
| Seams | Boundary step relative to the local median step | Not previously reported | Fixture max 2.46 dB, mean -5.14 dB over 3 seams | Contract control |
| Native versus segmented | Separate native-context graph versus overlap-add | No prior comparison | Pointwise max abs below 3e-6; context-dependent control max abs 0.722 and SI-SDR 23.55 dB | Harness control, not SCNet |

## Regressions

None observed. The change is additive research code and tests. The existing
SCNet export contract tests still pass, and no benchmark metric definition,
baseline or tolerance was edited.

## Results

- The fixed-window path never passed a full song to the separator: the
  recording test observed only 2048-sample calls, and the guard rejects a
  30 s input against the 3 s graph.
- Overlap-add reconstructed the fixture exactly within float tolerance, with
  the exact input length and a non-divisible tail.
- The known-signal probe proved the configured source order, recovered a known
  1.3 gain and verified the stereo layout. The deliberately permuted output was
  rejected, and swapped channels were detected.
- The additive fixture reconstructed its mixture with zero maximum error and
  gain 1.0. The backing from the other sources matched `mixture - drums` with
  SI-SDR `inf`.
- A context-dependent stand-in separator produced a finite native-versus-
  segmented comparison (max abs 0.722), while a pointwise separator matched to
  below 3e-6. These are harness controls, not SCNet results.
- The report schema rejects duplicate tracks, mismatched input hashes and any
  declared winner on an incomplete run. An integration test drives the MDB
  orchestration with a fake fixed-window graph: a complete run joins the
  Open-Unmix baseline and may declare a winner, while a raised runtime failure
  is recorded as `runtime_failure` and cannot declare one.
- The focused suite ran 48 tests: 46 passed and 2 ONNX-dependent export tests
  skipped because ONNX Runtime was absent from this environment.

## Limitations

- The real SCNet-on-MDB comparison was **not run**: this checkout has no
  checkpoint, ONNX graph or MDB audio. Its metrics and any winner are
  unmeasured, not zero.
- The fixture uses a deterministic stand-in separator. It validates
  segmentation, ordering, metric plumbing and report rules, not separation
  quality.
- The Open-Unmix values come from a recorded mono baseline, not a same-process
  rerun. SCNet stereo and Open-Unmix mono are kept in separate report fields,
  and the mono fold-down is secondary.
- Native-context comparison needs a separate graph exported at exactly the
  song length; it is not the fixed 3 s graph and it was not exported here.
- Seam statistics are a local step ratio, not a listening test; no perceptual
  or device evidence is claimed.
- MDB Drums is gated and non-commercial. The SCNet checkpoint's MUSDB18-HQ
  training-data terms remain unresolved.

## Adoption recommendation

Adopt the harness and the fixture hash contract as the reproducible offline
baseline for DC08. Do not adopt a separation model or claim a winner from this
record. The next step is to run the pinned MDB-11 command on authorised compute
with the existing 3 s export and the unchanged Open-Unmix baseline, then
record the real per-song metrics and limitations. If the native-context graph
cannot improve the backing comparison, record the no-go and stop further
expensive optimisation.

## Exact commands

```bash
# Focused environment outside the checkout (ONNX Runtime is installed by the
# SCNet CI job, not needed for these offline tests).
python3 -m venv "$RUNNER_TEMP/scnet-compare-venv"
"$RUNNER_TEMP/scnet-compare-venv/bin/pip" install numpy==2.5.5 pytest==9.2.0

# Deterministic fixture report and focused suite.
"$RUNNER_TEMP/scnet-compare-venv/bin/python" research/scnet/compare_full_song.py fixture \
  --json-out "$RUNNER_TEMP/scnet-full-song-fixture.json"
"$RUNNER_TEMP/scnet-compare-venv/bin/python" -m unittest discover \
  -s research/scnet/tests -v

# Optional native-context graph for one song, at its exact sample count.
"$RUNNER_TEMP/scnet-compare-venv/bin/python" research/scnet/export_onnx.py \
  --samples <song-samples> --out-dir "$RUNNER_TEMP/scnet-native"

# Pinned MDB-11 command (requires authorised MDB audio and the exported graph).
"$RUNNER_TEMP/scnet-compare-venv/bin/python" research/scnet/compare_full_song.py mdb \
  --manifest research/mdb-drums/output/mdb-manifest.json \
  --root "$ROOT" \
  --model "$RUNNER_TEMP/scnet-export/scnet-base-3s-fp32.onnx" \
  --openunmix-baseline research/separation-strategy/logs/openunmix-mdb-quality-drums0.json \
  --hop-samples 66150 \
  --json-out "$RUNNER_TEMP/scnet-mdb-full-song.json"

# Record linting.
python3 scripts/lint_research_records.py
python3 scripts/lint_research_records.py --strict \
  docs/research/records/2026-12-22-scnet-full-song-comparison.md
```

## Citations

1. [SCNet ONNX export](2026-12-21-scnet-onnx-export.md).
2. [SCNet ONNX Runtime Web inference harness](2026-12-21-scnet-web-inference-harness.md).
3. [Open-Unmix MDB quality and transcription](2026-12-15-openunmix-mdb-quality-and-transcription.md).
4. [Separation-metric ground-truth controls](2026-12-22-separation-metric-ground-truth-controls.md).
5. [`ADR-0004`: separation model strategy](../decisions/ADR-0004-separation-model-strategy.md).
