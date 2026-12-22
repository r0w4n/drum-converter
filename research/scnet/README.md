# SCNet ONNX export

Export of the pinned SCNet base checkpoint to ONNX, in fp32 and int8, for the
in-browser separation research. Nothing here is a production runtime, and no
weights or exported graphs are committed.

- `metadata.json` is the authoritative pin: upstream commit and source file
  hashes, checkpoint size/SHA-256, model config, opset and the input/output
  shape contract.
- `export_onnx.py` verifies those pins, builds the upstream model, exports ONNX
  and asserts the output shapes.
- `tests/` holds the offline contract tests (no weights, no torch required for
  the metadata/pin tests).

The dated evidence is
[`docs/research/records/2026-12-21-scnet-onnx-export.md`](../../docs/research/records/2026-12-21-scnet-onnx-export.md)
for the export and
[`docs/research/records/2026-12-22-scnet-full-song-comparison.md`](../../docs/research/records/2026-12-22-scnet-full-song-comparison.md)
for the full-song comparison contract.

## Pinned inputs

| Item | Pin |
| --- | --- |
| Upstream code | `starrytong/SCNet` commit `5d95bf96b19c3eede63248d171efeca8e3abb948` (MIT) |
| Checkpoint | `scnet-base.th`, 42,434,545 B, SHA-256 `f8aff3bc8dd816aad392800d9d69519add719a2fbd22550af6f8cb2138d25ff5` |
| Checkpoint licence | MIT for the released weights per the author's statement in `starrytong/SCNet#35`; trained on MUSDB18-HQ, whose terms remain unresolved |
| Model | SCNet base, 10,578,768 parameters, 4 sources, stereo, 44.1 kHz |
| Export | ONNX opset 18, legacy TorchScript exporter, fixed-length input |

The checkpoint and source archive are downloaded to
`$RUNNER_TEMP/scnet-assets` on first use and verified before anything runs.
They are never written into the checkout.

## Reproduction

Heavy dependencies and artifacts stay outside the checkout.

```bash
python3 -m venv "$RUNNER_TEMP/scnet-venv"
"$RUNNER_TEMP/scnet-venv/bin/pip" install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.16.0+cpu
"$RUNNER_TEMP/scnet-venv/bin/pip" install -r research/scnet/requirements-cpu.txt

"$RUNNER_TEMP/scnet-venv/bin/python" research/scnet/export_onnx.py \
  --out-dir "$RUNNER_TEMP/scnet-export"

# Offline contract tests (the torch-dependent tests skip when torch is absent).
"$RUNNER_TEMP/scnet-venv/bin/python" -m unittest discover \
  -s research/scnet/tests -v
```

The same contract tests and full export run in the path-filtered `SCNet export`
job in `.github/workflows/ci.yml` for changes under `research/scnet/`.

Reusing already downloaded inputs:

```bash
"$RUNNER_TEMP/scnet-venv/bin/python" research/scnet/export_onnx.py \
  --checkpoint "$RUNNER_TEMP/scnet-assets/scnet-base.th" \
  --source "$RUNNER_TEMP/scnet-assets/SCNet-5d95bf96b19c3eede63248d171efeca8e3abb948" \
  --out-dir "$RUNNER_TEMP/scnet-export"
```

## Shape contract

For the 3 s fixture (132,300 samples), the exported graph is:

| Tensor | Shape |
| --- | --- |
| input `mix` | `[1, 2, 132300]` |
| output `stems` | `[1, 4, 2, 132300]` |

The four sources are `drums`, `bass`, `other`, `vocals`; the channel order is the
upstream model order. The graph is fixed-length because the upstream padding and
band splits are traced from the input length: re-run the export with
`--seconds N` for another length.

## What the export wrapper changes

The legacy exporter cannot translate `torch.stft(return_complex=True)`,
`torch.istft` or the complex `rfft`/`irfft` in `FeatureConversion`. The wrapper
therefore:

1. calls `torch.stft(return_complex=False)`, which maps to the ONNX `STFT` op;
2. replaces the dual-path `rfft`/`irfft` with equivalent real-valued MatMul DFT
   matrices for the fixed time length;
3. replaces `torch.istft` with a real-valued inverse DFT and explicit
   overlap-add using the same rectangular window as the upstream call.

This is numerically equivalent, not bit-exact: the recorded fp32 parity against
PyTorch is max abs 5.5e-4, mean abs 3.0e-5 on the deterministic fixture.

## int8 scope

`quantize_dynamic` is applied only to `MatMul` weights, with the DFT and
inverse-STFT MatMul constants excluded. Quantising every operator (including
LSTM) was measured to be numerically unusable, and quantising the DFT constants
amplified the error further. The exported int8 graph therefore has fp32
convolutions and fp32 FFT matrices; it is a partial int8 export, and its parity
is recorded in the manifest rather than claimed as a quality result.

## Web inference harness

The ONNX Runtime Web harness lives in the browser demo:
[`demo/drum-converter-browser/src/scnet.js`](../../demo/drum-converter-browser/src/scnet.js),
with the probe at `tools/scnet_probe.mjs` and regression tests at
`test/scnet.test.mjs`. It reuses the demo's checksum-verified session seam, runs a
deterministic 3 s stereo clip and asserts the finite `[1, 4, 2, 132300]` output
and 3 s duration in WASM. Latency and memory are single-run samples, not device
claims; the `SCNet web harness` CI job (#184) runs the harness and probe against
the exported fp32 artifact and publishes the probe JSON in its job summary. The
probe verifies the pinned export digest (or `--sha256`) rather than the file's
own digest. The evidence is
[`docs/research/records/2026-12-21-scnet-web-inference-harness.md`](../../docs/research/records/2026-12-21-scnet-web-inference-harness.md).

```bash
cd demo/drum-converter-browser
node tools/scnet_probe.mjs --model "$RUNNER_TEMP/scnet-export/scnet-base-3s-fp32.onnx"
```

## Full-song comparison against Open-Unmix and backing truth

`compare_full_song.py` runs the fixed-length export over whole songs without
ever passing a full song to the 3 s graph. It splits the song into
132,300-sample windows (50% overlap by default), zero-pads only the final
window, and overlap-adds the four source estimates with a positive synthesis
window and explicit weight normalisation. The output length equals the input
length exactly. A separate native-context graph, exported for the song length,
can be supplied for the secondary native-versus-segmented comparison.

The report records, per song:

- the segment starts, padded tail, coverage and exact output length;
- source-order correlations, per-source gain and a stereo-layout check from a
  known four-source probe, with a deliberately permuted control;
- mixture reconstruction error and the backing comparison
  (`mixture - estimated drums` versus the sum of the other sources);
- raw stereo drums/drumless SI-SDR, residual drums and non-drum damage;
- clipping per source and seam step statistics at every segment boundary;
- secondary mono and alignment views kept separate from the primary metrics;
- the unchanged Open-Unmix drums-only baseline joined per track, and a winner
  that can only be declared when the run is complete.

A runtime failure is recorded as `status: runtime_failure` with a failure
kind; poor separation quality stays a normal `ok` result with low metrics.
An incomplete run, a missing Open-Unmix comparison or a native-context
failure cannot declare a winner.

### Deterministic fixture (CI)

```bash
python research/scnet/compare_full_song.py fixture \
  --json-out "$RUNNER_TEMP/scnet-full-song-fixture.json"
python -m unittest discover -s research/scnet/tests -v
```

The committed fixture hash contract is
`tests/fixtures/fixture-song.json`; the tests regenerate it, exercise
non-divisible tails, exact overlap-add, the fixed-window guard, a deliberately
permuted source output, swapped stereo channels, native-context comparison,
report-schema validation, identical input hashes, and an incomplete run that
cannot declare a winner.

### Pinned MDB-11 local command

The MDB manifest is the committed 11-track MIREX 2017 test set and the audio
root is the licensed local extraction (outside the checkout). The Open-Unmix
input is the unchanged drums-only recorded baseline, not a rerun.

```bash
ROOT=/path/to/MDBDrums-b29e2d63c3a023506f4bf353c5b2e8a558eed135

python research/scnet/compare_full_song.py mdb \
  --manifest research/mdb-drums/output/mdb-manifest.json \
  --root "$ROOT" \
  --model "$RUNNER_TEMP/scnet-export/scnet-base-3s-fp32.onnx" \
  --openunmix-baseline research/separation-strategy/logs/openunmix-mdb-quality-drums0.json \
  --hop-samples 66150 \
  --json-out "$RUNNER_TEMP/scnet-mdb-full-song.json"
```

`--track NAME` restricts the run. For the native-context comparison, export a
separate graph at exactly that song's length and run one track at a time, since
the graph is fixed-length:

```bash
# <song-samples> is the exact sample count of the WAV, e.g. 875,000.
python research/scnet/export_onnx.py --samples <song-samples> \
  --out-dir "$RUNNER_TEMP/scnet-native" --cache-dir "$RUNNER_TEMP/scnet-assets"
python research/scnet/compare_full_song.py mdb \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$ROOT" \
  --model "$RUNNER_TEMP/scnet-export/scnet-base-3s-fp32.onnx" \
  --native-model "$RUNNER_TEMP/scnet-native/scnet-base-<song-samples>samples-fp32.onnx" \
  --track MusicDelta_Hendrix \
  --openunmix-baseline research/separation-strategy/logs/openunmix-mdb-quality-drums0.json \
  --json-out "$RUNNER_TEMP/scnet-mdb-native.json"
```

The 3 s graph is never given the full song: `OnnxSeparator` checks the graph's
declared fixed length and `fixed_window_guard` rejects any mismatch.

## Compact spectral candidate

`compact_contract.py` checks the published 12.9 MB int8 spectral export at
`huggingface.co/square-zero-labs/scnet` against the documented graph and demix
contract. It is **not** a substitute for the float reference: the compact file
comes from a different checkpoint (ZFTurbo release v.1.0.6) and exposes the
network between STFT and iSTFT, while the reference export is a waveform graph.
`compact-metadata.json` pins the artifact, checkpoints, source commits, licences
and measured facts. Nothing is downloaded by default.

```bash
# Explicit local artifact; strict exits 1 while equivalence is unknown.
python3 research/scnet/compact_contract.py \
  --onnx "$RUNNER_TEMP/scnet-compact/scnet.int8.onnx" \
  --json-out "$RUNNER_TEMP/scnet-compact/compact-report.json"
python3 -m unittest discover -s research/scnet/tests -p 'test_compact_contract.py' -v
```

The harness verifies size/SHA-256, reports provenance per item, checks the
4096-point FFT shape contract, rejects a swapped complex channel order or
changed normalization/window/padding/hop/source order, reimplements the demix
hop, fades, reflection and trimming, and requires a channel-swapped parity
candidate to fail. Float parity before quantisation and paired music deltas are
unmeasured. Evidence:
[`docs/research/records/2026-12-22-scnet-compact-spectral-export.md`](../../docs/research/records/2026-12-22-scnet-compact-spectral-export.md).

## Not claimed

No separation quality, latency, browser compatibility or device envelope is
measured here. The checkpoint's MUSDB18-HQ training-data terms remain
unresolved.
