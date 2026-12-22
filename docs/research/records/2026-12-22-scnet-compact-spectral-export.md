# Experiment: Compact spectral SCNet export against the float reference

- **Status:** complete (provenance and offline contract); float parity, tensor equivalence and paired music deltas unmeasured
- **Owner / issue:** r0w4n/drum-converter issue 154 (DC09); primary dependency issue 153 closed as completed
- **Date:** 2026-12-22
- **Related decision:** [`ADR-0004-separation-model-strategy.md`](../decisions/ADR-0004-separation-model-strategy.md) (proposed)

> This record measures the published compact artifact's provenance, shapes,
> size and one-run CPU cost, and validates the demix segmentation math offline.
> It does **not** establish that the compact export is equivalent to the float
> reference, and it makes no separation-quality claim.

## Hypothesis

The 12.9 MB compact spectral SCNet export can stand in for this repository's
float reference only if (a) its weights trace to the same underlying tensors,
(b) its STFT/demix interface matches the documented contract, and (c) float
parity holds before quantisation on quiet, transient, non-integral-tail and
seam inputs. If any of those is unknown or false, the compact file is a
separate model and no substitution claim is allowed.

**Outcome: the substitution hypothesis is not supported.** The compact file
comes from a different checkpoint than the reference (SHA-256 `1bc0d1ab...`
versus `f8aff3bc...`) and exposes a spectral core rather than the reference
waveform graph. Its artifact pin, shapes and size were verified, but tensor
equivalence and float parity were not reproduced.

## Baseline

The unmodified float reference is the pinned SCNet base export in
[`2026-12-21-scnet-onnx-export.md`](2026-12-21-scnet-onnx-export.md): checkpoint
`scnet-base.th`, 42,434,545 B, SHA-256
`f8aff3bc8dd816aad392800d9d69519add719a2fbd22550af6f8cb2138d25ff5`, exported as
a waveform graph `mix` `[1, 2, L]` to `stems` `[1, 4, 2, L]`, 110,999,670 B in
fp32. The compact candidate is the published 12,900,277 B int8 file
`scnet.int8.onnx`, SHA-256
`98228931494151762a1c4ab1ec7899a894b1f81fd4a509921a9d2f9bacc50845`, with input
`mix_spec` `[1, 4, 2049, 476]` and output `stems_spec` `[1, 16, 2049, 476]`.

## Change

Added `research/scnet/compact_contract.py`, its pinned manifest
`research/scnet/compact-metadata.json`, and offline tests
`research/scnet/tests/test_compact_contract.py`. The harness:

- verifies a local artifact by size and SHA-256 and fails on missing pins;
- reports provenance completeness separately for code, weights, training
  material and conversion, and allows a substitution claim only with complete
  evidence plus a recorded tensor comparison;
- checks the spectral shape contract (4096-point FFT, 2049 bins, 476 frames,
  stereo complex pairs, four sources) and rejects a swapped complex channel
  order or changed normalization, window, padding, hop or source order;
- reimplements the pinned `demix()` segmentation (25% hop, 10% linear fades,
  reflected borders and tails, exact-length trimming) and proves identity
  reconstruction on non-integral and seamed inputs;
- compares parity cases and requires a channel-swapped candidate to be
  rejected;
- keeps serialized/transferred size separate from folded compute memory.

No production code, default model, checkpoint or download changed. Nothing is
downloaded by default; the ONNX file was an explicit scratch input.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | MUSDB18-HQ | Upstream training data named by the model card; not accessed in this task | Educational/non-commercial; unresolved for the weights | upstream training only |
| Separation code | `starrytong/SCNet` | Commit `5d95bf96b19c3eede63248d171efeca8e3abb948` | MIT | Not applicable |
| Separation code | `ZFTurbo/Music-Source-Separation-Training` | Commit `84b1eac0887756b4f1a9d7a1ff49105939749ed2` | MIT | Not applicable |
| Separation code | `audiojs/neural` | Commit `9df52c7e71f3ddcd5e627a6fff8a12641c282863` inspected; not proven to be the producing commit | MIT | Not applicable |
| Separation model | Compact spectral SCNet, int8 | 12,900,277 B, SHA-256 `98228931...845`, HF revision `af9bf78fdf676109a67211b32a3b54a1069acd40` | MIT for the artifact; training terms unresolved | Pretrained |
| Separation model | Compact source checkpoint | `scnet_checkpoint_musdb18.ckpt`, 42,434,986 B, SHA-256 `1bc0d1ab...e2aa` | MIT checkpoint release; training terms unresolved | Pretrained |
| Separation model (reference) | SCNet base float reference | `scnet-base.th`, 42,434,545 B, SHA-256 `f8aff3bc...5ff5` | MIT weights; training terms unresolved | Pretrained |
| Transcription model | None | Not applicable: no transcription ran | Not applicable | Not applicable |

No audio was read. The compact checkpoint is not the reference checkpoint,
so no development, validation or held-out split question arises here. Both
checkpoint repositories say the model was trained on MUSDB18-HQ, whose terms
remain unresolved.

## Parameters

| Parameter | Value |
| --- | --- |
| Compact artifact | `scnet.int8.onnx`, 12,900,277 B, int8 weights with float32 compute |
| Graph input | `mix_spec` `[1, 4, 2049, 476]`: L re, L im, R re, R im |
| Graph output | `stems_spec` `[1, 16, 2049, 476]`: source, channel, re, im |
| Source order | `drums`, `bass`, `other`, `vocals` |
| STFT | 4096-point FFT, hop 1024, no window ("ones"), normalized by `1/sqrt(4096)`, centred with reflect padding |
| Segment | 485,100 samples (11 s), 476 frames, hop 121,275 samples (25%, 2.75 s) |
| Fades | 48,510 samples (10%) linear; first segment does not fade in, last does not fade out |
| Border/tail | Reflect `segment - hop` at each side when the song is long; reflect a tail when more than half is input, else zero-pad; trim to exact input length |
| Normalisation | Whole input less its mean over the mono-mean deviation (ddof 1, `+1e-8`); sources scaled back with no mean added, so DC stays in the residual |
| Parity cases | Quiet (input × 1e-3), transient, non-integral tail, seam; tolerance 1e-4 |
| Size accounting | Serialized bytes; transferred bytes (serialized + external data); folded float32 compute bytes |
| Defaults left unchanged | Reference checkpoint, export graph, source order, sample rate, production code and downloads |

## Execution environment

- Code commit: this issue's checkout; the trusted workflow owns branches and commits
- OS / hardware: Linux x86_64, Central AI Workflow CI runner, CPU only
- Browser and version: none - no browser ran
- Runtime: CPython 3.14.4; `onnx` 1.24.0, `onnxruntime` 1.32.0, `numpy` 2.5.5 in a scratch virtual environment
- Dependencies and versions: no repository dependency changed; the base environment ran the pure-Python tests without ONNX or NumPy
- Exact command(s): see [Exact commands](#exact-commands)

## Reproducibility

- Random seeds: `numpy.random.default_rng(0)` for the ONNX Runtime probe input; the pure-Python parity and segmentation fixtures are deterministic without a seed.
- Number of runs and aggregation: one artifact hash; five inference runs, median reported; one RSS sample; one session load. No repeat across runners.
- Raw artifacts and logs location: `$RUNNER_TEMP/scnet-compact/` (ONNX file, checkpoint and generated report); never committed.
- Steps for another agent to reproduce: download the pinned artifact explicitly, hash it, install the recorded Python packages, run the harness command, then run the offline suite. No default download exists.
- Known nondeterminism: latency and RSS vary with runner, thread scheduling and ONNX Runtime version; ONNX serialization is not byte-deterministic across dependency versions. The artifact SHA-256 and the shape contract are the stable pins. The model card's own quality numbers are third-party claims and were not reproduced.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Artifact size / hash | Bytes and SHA-256 of the local ONNX file | Reference fp32 export 110,999,670 B | 12,900,277 B / `98228931...845` | 98,099,393 B smaller; different model, not a valid substitution |
| Serialized / transferred size | File bytes / bytes moved (no external data) | Reference export is one file | 12,900,277 / 12,900,277 B | No external tensor data |
| Stored initializer bytes | Sum of ONNX initializer payloads | Not reported for the reference | 12,836,340 B (int8 10,432,512; float32 2,231,444; float16 171,008; int64 1,376) | 63,937 B of file overhead |
| Folded compute memory | Float32 weights after `Cast`+`Mul` folding, plus int64 shape constants | Not reported for the reference | 44,304,884 B | About 3.4× the file size |
| Session RSS delta | `VmRSS` after session minus before | Not measured for the reference here | 123,342,848 B (one run; 128,806,912 B on a repeat) | Includes runtime and activations, not just weights |
| Session load | Wall time around session creation | Not measured for the reference here | 0.207 s | One sample |
| Inference latency | One 11 s spectral segment, CPU, median of 5 | Not measured for the reference here | 3.864 s (samples 3.850, 3.864, 4.785, 3.862, 3.914) | One runner, not a device claim |
| Output contract | Runtime shape and finiteness | Reference `[1, 4, 2, L]` | `[1, 16, 2049, 476]`, all finite, range -19.062 to 20.375 | Shape matches the declared contract |
| Channel-swap control | Output change when L/R complex pairs are swapped | None | Max abs 27.711, 1.360× the output peak | The graph is channel-sensitive; a swapped candidate is rejected |
| Probe finiteness | Silence, quiet, transient and seam inputs | None | All finite; max abs 0.211, 0.211, 14.579, 23.601 | Contract observation, not quality |
| Graph contract fields | Shape-derived fields checked against the pin | Reference contract | FFT 4096, 2049 bins, 476 frames, 2 channels, 4 sources: match | 15 pipeline fields (window, normalization, padding, layout, source order, hop, fades, trim) are source-declared and were not observable from the graph alone |
| Demix segmentation | Identity separator through the planned hop/fades/reflect/trim | No prior compact-path test | Exact reconstruction to 1e-12 on 1003- and 4000-sample inputs | Contract control |
| Provenance | Code, weights, training material, conversion | Reference record has unresolved training terms | Code and weights complete; training terms unresolved; producing commit absent | Substitution not allowed |
| Tensor equivalence | Underlying weights versus the reference checkpoint | Same reference checkpoint | Not compared; checkpoint hashes differ | Unknown |
| Float parity | Compact float32 (before int8) versus reference on the four cases | Reference export | Not run: the package's float32 export is not published at the pinned revision | Unmeasured |
| Paired music deltas | Per-song metric differences on MDB Drums | Open-Unmix/SCNet reference baseline | Not run: no authorised audio or reference metrics in this task | Unmeasured |

## Regressions

None observed in the repository. The change adds research code, a manifest,
tests and a record; it edits no production path, model default, metric
definition or gate. The full focused SCNet suite ran 74 tests and all passed
(26 new pure-Python contract tests plus the existing 48), with no assertion
weakened or skipped. The compact artifact's own non-zero silence output and its
int8 rounding are properties of that artifact, not regressions of an existing
guard metric.

## Results

- The compact artifact was downloaded explicitly to `$RUNNER_TEMP` and verified
  at 12,900,277 B with SHA-256 `98228931...845`, matching the published model
  card. The Hugging Face repository revision was `af9bf78f...`.
- The ONNX graph declares `mix_spec` `[1, 4, 2049, 476]` and `stems_spec`
  `[<symbolic>, 16, <symbolic>, <symbolic>]`, opset 17, producer
  `pytorch 2.14.0`, 1230 nodes and 459 initializers. Its 2049 bins imply a
  4096-point FFT, and 476 frames is exactly what SCNet's even-frame padding
  produces from 485,100 samples at hop 1024. Runtime output was
  `[1, 16, 2049, 476]` and all values were finite.
- The compact source checkpoint was downloaded to `$RUNNER_TEMP` and verified
  at 42,434,986 B with SHA-256 `1bc0d1ab...e2aa`, matching its model card. It is
  a different checkpoint from the float reference (`f8aff3bc...5ff5`, 42,434,545 B),
  so a substitution claim would need a tensor comparison that was not
  reproduced.
- The compact graph is the network between STFT and iSTFT. The pinned
  `audiojs/neural` code at `9df52c7e...` documents the surrounding pipeline:
  no window, `1/sqrt(4096)` scaling, reflect padding, 25% segment hop, 10% fades,
  whole-input normalization without adding the mean back, and exact trimming.
  These are source-declared properties, not facts the ONNX graph alone proves;
  the harness reports them as unobserved when they are not supplied.
- The demix segmentation was reimplemented and tested offline. An identity
  separator reconstructs non-integral and seamed inputs exactly to 1e-12,
  including reflected borders and tails.
- The parity harness rejects a channel-swapped candidate and requires the
  quiet, transient, non-integral-tail and seam cases. On the real artifact, a
  swapped input changed the output by 1.36× its peak. No compact-versus-reference
  parity run was possible because no float32 export of this package exists at the
  pinned revision and the reference checkpoint is different.
- The strict harness command exits 1 while training-material terms, the
  producing conversion commit and equivalence remain unverified. The JSON
  report records `status: unverified` rather than treating shape matches as
  model equivalence.

## Limitations

- The compact artifact is built from a different checkpoint and exposes a
  different interface from the float reference. Nothing here proves their
  outputs are comparable; unknown equivalence explicitly disallows the
  substitution claim.
- Float parity before quantisation was not measured: only the int8 file is
  published at the pinned revision. The model card's calibration SNR figures
  are third-party evidence and were not reproduced.
- The compact graph declares a symbolic batch, frequency and time axis for its
  output. Frequency and time were tied to the concrete input and the runtime
  output was measured, but the declaration alone does not prove them.
- Latency and RSS are single-run CPU numbers from one CI runner. They are not
  browser, WebGPU, mobile or device measurements, and no listening test ran.
- MUSDB18-HQ training-data terms remain unresolved for both checkpoint
  families. MIT on code and released weights does not settle them.
- Paired music deltas were not computed, so the compact file has no measured
  separation quality in this record.

## Adoption recommendation

Do not adopt or substitute the compact spectral export. Keep the float
reference and the existing export pipeline unchanged. The compact file is
reproducible and much smaller, but its provenance is a different checkpoint,
its interface is different, and neither tensor equivalence nor float parity was
reproduced; file size alone is not evidence.

If this line is pursued, the next experiment is a bounded tensor comparison
between the ZFTurbo checkpoint and the reference checkpoint, followed by a
float32 export of the compact package and a four-case parity run through the
same STFT/demix pipeline. Until then the result is a supported exclusion from
substitution, not a quality verdict on the model.

## Exact commands

```bash
# Explicit scratch download at the pinned revision; no default download was added.
mkdir -p "$RUNNER_TEMP/scnet-compact" && cd "$RUNNER_TEMP/scnet-compact"
curl -sSL -o scnet.int8.onnx \
  https://huggingface.co/square-zero-labs/scnet/resolve/af9bf78fdf676109a67211b32a3b54a1069acd40/scnet.int8.onnx
sha256sum scnet.int8.onnx   # 98228931...845, 12,900,277 B

# Scratch environment (versions recorded above; no repository dependency changed).
python3 -m venv "$RUNNER_TEMP/scnet-compact/venv"
"$RUNNER_TEMP/scnet-compact/venv/bin/pip" install onnx numpy onnxruntime

# Compact contract report. Strict exits 1 while equivalence is unknown.
"$RUNNER_TEMP/scnet-compact/venv/bin/python" research/scnet/compact_contract.py \
  --onnx "$RUNNER_TEMP/scnet-compact/scnet.int8.onnx" \
  --json-out "$RUNNER_TEMP/scnet-compact/compact-report.json"
"$RUNNER_TEMP/scnet-compact/venv/bin/python" research/scnet/compact_contract.py \
  --onnx "$RUNNER_TEMP/scnet-compact/scnet.int8.onnx" --strict   # expected exit 1

# Offline focused suite (no ONNX, NumPy or Torch needed for the new tests).
python3 -m unittest discover -s research/scnet/tests -p 'test_compact_contract.py' -v
python3 -m unittest discover -s research/scnet/tests

# Record linting.
python3 scripts/lint_research_records.py
python3 scripts/lint_research_records.py --strict \
  docs/research/records/2026-12-22-scnet-compact-spectral-export.md
```

## Citations

1. [SCNet base ONNX export](2026-12-21-scnet-onnx-export.md).
2. [Full-song SCNet comparison](2026-12-22-scnet-full-song-comparison.md).
3. [SCNet separation candidate exploration](2026-12-17-scnet-separation-model-exploration.md).
4. [SCNet compact model card](https://huggingface.co/square-zero-labs/scnet).
5. [`ADR-0004`: separation model strategy](../decisions/ADR-0004-separation-model-strategy.md).
