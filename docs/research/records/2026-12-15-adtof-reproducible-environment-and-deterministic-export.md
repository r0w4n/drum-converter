# Experiment: Reproducible ADTOF research environment and deterministic export

- **Status:** complete
- **Owner / issue:** [#100](https://github.com/r0w4n/drum-converter/issues/100)
- **Date:** 2026-12-15
- **Related decision:** [ADR-0001](../decisions/ADR-0001-noncommercial-distribution-policy.md) (research use only; no adoption)

## Hypothesis

The pinned ADTOF checkpoint can be run from a clean checkout with one
documented, sudo-free bootstrap that installs the locked Python/TensorFlow/
madmom stack, checks out the pinned ADTOF commit, verifies the checkpoint
checksums, exports ONNX outside the repository, and records smoke-inference
parity against the TensorFlow reference. ONNX byte output is expected to be
non-deterministic; numerical parity is expected to stay within float32 noise.

## Baseline

The unmodified reference is ADTOF commit
`b3968fb332f69b65ee07c089fc62f436503755db` with its checked-in
`Frame_RNN_adtofAll_0` checkpoint, run on the lock in
`research/adtof/requirements.lock.txt`. Before this record the environment was
only described as a manual sequence in `research/adtof/README.md`, and every
re-run had to repeat the discovery of the `tf_keras` shim, the madmom source
build and the missing-audio-tool workarounds. There was no bootstrap script, no
environment check and no recorded export manifest.

## Change

Single variable: package the already-known environment into one reproducible
bootstrap plus an export/parity record. No model, threshold or dependency pin
was changed; `requirements.lock.txt` is untouched.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | none (synthetic 8 s pattern and a deterministic tensor fixture) | n/a | n/a | n/a |
| Separation model | none | n/a | n/a | n/a |
| Transcription model | ADTOF `Frame_RNN` / `adtofAll` / fold 0 | commit `b3968fb332f69b65ee07c089fc62f436503755db`; data `sha256 ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`; index `sha256 3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f` | CC BY-NC-SA 4.0 | pretrained, not re-split |

No dataset is used, so there is no development/validation/held-out leak to
check. The synthetic signal cannot establish accuracy.

## Parameters

- Frame rate 100 fps, 84 log-frequency bins, mono input `(1, frames, 84, 1)`.
- ONNX opset 17; export through `tf2onnx.convert.from_keras`.
- Parity fixture: `float32(sin(0.01 * t + 0.1 * f) * 0.5)`, 400 frames, seedless
  and fully deterministic.
- Parity tolerance: maximum absolute difference `1e-4` (float32 noise bound).
- Peak-picking thresholds are ADTOF defaults, unchanged.

## Execution environment

- Code commit: this repository's snapshot for issue #100; ADTOF
  `b3968fb332f69b65ee07c089fc62f436503755db`; madmom
  `27f032e8947204902c675e5e341a3faf5dc86dae`.
- OS / hardware: Ubuntu CI runner, x86_64, 4 vCPU, 15 GiB RAM, CPU only, no GPU.
- Browser: not used in this record.
- Runtime: Python 3.14.4; TensorFlow 2.22.0; tf-keras 2.22.0; keras 3.16.0;
  madmom 0.17.dev0; onnx 1.23.2; onnxruntime 1.32.0; tf2onnx 1.17.0; numpy 2.5.5;
  imageio-ffmpeg 0.8.2 (static ffmpeg 9.0.2, because the host has no system
  ffmpeg).
- Exact command(s): the block below, run from the repository root after
  `source "$ADTOF_CACHE/env.sh"`.

```bash
# bootstrap (cache outside the checkout; default ~/.cache/adtof)
research/adtof/bootstrap_env.sh
source "${ADTOF_CACHE:-$HOME/.cache/adtof}/env.sh"

# verify without downloading
research/adtof/bootstrap_env.sh --check
python research/adtof/check_environment.py --require

# focused unit test for the check script
cd research/adtof && python3 -m unittest discover -s tests -p 'test_check_environment.py'

# export (twice, to observe byte determinism) and record the sidecar manifest
python research/adtof/export_onnx.py /tmp/adtof_frame_rnn.onnx 17
python research/adtof/export_onnx.py /tmp/adtof_frame_rnn2.onnx 17

# parity against the TensorFlow reference
python research/adtof/smoke_parity.py /tmp/adtof_frame_rnn.onnx /tmp/parity.json

# end-to-end smoke inference on the deterministic synthetic pattern
python research/adtof/make_synthetic.py /tmp/synthetic.wav
python research/adtof/run_inference.py /tmp/synthetic.wav /tmp/inference-out
```

## Reproducibility

- Random seeds: none needed; the synthetic generator uses numpy seed 0 and the
  parity input is a closed-form function.
- Runs and aggregation: one bootstrap, two exports, one parity run, one
  inference run. No timing aggregation is claimed.
- Raw artifacts and logs: ONNX models, manifests and parity JSON were written
  under `/tmp/opencode/adtof-run/` and are not committed. Only text manifests
  and this record are kept.
- Steps for another agent: run the exact commands above with `ADTOF_CACHE`
  outside the checkout; `bootstrap_env.sh --check` prints `SKIP` with a reason
  when no cache exists.
- Known nondeterminism: ONNX serialization bytes (see Results), last-bit
  floating-point differences between TensorFlow and ONNX Runtime, and CPU
  timing.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Bootstrap success | pinned stack installed and `check_environment.py --require` exits 0 | manual, undocumented | exit 0, all key packages match the lock | reproducible |
| Checkpoint integrity | SHA-256 of data and index files | recorded `ff611129…` / `3fe35e42…` | both match exactly | 0 |
| ADTOF commit | `git rev-parse HEAD` | pinned `b3968fb…` | matches | 0 |
| ONNX export size | bytes on disk, opset 17 | 1,817,439 / 1,817,507 / 1,817,549 (prior records) | 1,817,491 / 1,817,498 / 1,817,479 / 1,817,451 / 1,817,460 / 1,817,504 (six exports, two runs) | not byte-deterministic |
| ONNX export SHA-256 | SHA-256 of exported model | `3fe9cbcd…`, `889f34f6…` (prior records) | eight distinct hashes (see Results) | all different |
| Export semantic parity | ORT output of export A vs export B, fixed input | n/a | max abs difference 0.0, bit-identical | byte order only |
| Parity max abs | ONNX Runtime vs TensorFlow, same input | TF reference (0) | 9.686e-07 | within float32 noise |
| Parity mean abs | as above | 0 | 1.029e-07 | within float32 noise |
| Smoke inference | synthetic 8 s pattern through ADTOF | n/a | 800 frames, MIDI written | succeeded |
| Disk | cache size after bootstrap | 0 | 3.5 GiB (3.2 GiB venv + 256 MiB ADTOF) | n/a |
| Time | clone / dependency install + madmom build | n/a | 6.1 s / 114 s | n/a |

## Regressions

None observed: no product code, workflow, existing record or dependency pin was
changed. The research-record linter is the only guard that applies and passes.

## Results

**Measured in this run:**

- The pinned ADTOF checkout cloned in 6.1 s and both checkpoint files matched
  the recorded SHA-256 values exactly.
- The sudo-free bootstrap completed: the lock's packages (TensorFlow 2.22.0,
  tf-keras 2.22.0, onnxruntime 1.32.0, and the remaining locked packages) installed, madmom
  `27f032e` built from source (`madmom-0.17.dev0`), the pinned static ffmpeg was
  linked into the cache `bin/`, and `check_environment.py --require` verified
  every key version against the lock.
- Dependency install plus madmom build took 114 s from virtualenv creation to
  the install marker; the whole cold bootstrap was under three minutes wall
  clock on this 4-vCPU runner. The cache occupies 3.5 GiB (3.2 GiB venv, 256 MiB
  ADTOF checkout), well inside the documented ~6 GiB prerequisite.
- Two exports in the same environment produced **different** models:
  1,817,491 B `sha256 bb5038da3461d58bb7cc5ed333312c676b058db31edc51e0f3325da29ff999f3`
  and 1,817,498 B
  `sha256 395cf3cd2104bb6eb2c5aaf1d76dfead41b5c6dd7609ee37587bc54df21fdd0e`.
  A re-validation run on the same pinned stack produced 1,817,479 B
  `sha256 75b12096c2f6c0a2167e36cc0f6ff211efa0a288c1e115a719b3059a9a0ba800`
  and 1,817,451 B
  `sha256 8d00901efe265171d13ec98df33a0a695f1c0649cf48fcd2a2275636c5519728`.
  Prior records noted 1,817,439 B `3fe9cbcd…`, 1,817,507 B `889f34f6…` and
  1,817,549 B with no recorded hash. ONNX byte output is therefore **not
  deterministic**.
- The difference is serialization, not the model. The two re-validated exports
  have the same 87 nodes with an identical op-type multiset (4 Conv, 4
  BatchNormalization, 3 GRU, 1 MatMul, ...) and 48 initializers, but tf2onnx
  assigns different generated tensor names (for example `const_ends__223`
  versus `model/bidirectional/backward_gru/zeros/Const:0`) and serializes the
  initializers in a different order. ONNX Runtime outputs for the same input
  are **bit-identical** (max absolute difference 0.0), and both models give the
  same parity against TensorFlow (ONNX output SHA-256 `92874df2…` in both
  cases). `PYTHONHASHSEED=0` did **not** make the bytes reproducible
  (1,817,460 B `e3d064ec…` and 1,817,504 B `559e02f5…`), so Python string-hash
  randomisation is ruled out; the remaining cause is inside tf2onnx's graph
  rewriting/serialization order rather than the checkpoint weights.
- Numerical parity on the deterministic fixture passed: max absolute
  difference 9.686e-07 (per class
  `[4.470e-07, 6.072e-07, 9.334e-08, 9.388e-07, 9.686e-07]`), mean 1.029e-07,
  against a 1e-4 tolerance. Input SHA-256
  `912edbf3ae4b6f0318f1d432f96bd5ef4adf6f7177cf29f4802cd57427fa06fc`,
  TensorFlow reference output
  `1f43bbb83f9365aac527706218826f25cdc44120716a2172b27420342b179974`,
  ONNX output `92874df2b7abe3d33a60c9018e3e897abb2d986e4843e5ad066f4bf4c56d61e1`.
- End-to-end inference on the 8 s synthetic pattern produced 800 frames and a
  MIDI transcription (fixed velocity 100, since ADTOF has no velocity head).

**Not measured / not claimed:**

- No accuracy, precision/recall/F1 or velocity claim: the material is synthetic.
- No browser latency or memory measurement in this record.
- Python 3.11 was not tried; the lock is only validated on 3.14.4.

## Limitations

- Byte-identical ONNX export cannot be promised. Consumers must compare
  numerical parity (as `smoke_parity.py` does), not file hashes. A sidecar
  manifest records size, SHA-256 and library versions for each export.
  Differing exports are semantically identical (same op multiset, bit-identical
  ONNX Runtime outputs); only tf2onnx-generated tensor names and initializer
  order differ, and `PYTHONHASHSEED=0` does not stabilise them.
- The environment is CPU-only and PyPI/GitHub availability is assumed; the
  bootstrap needs network access the first time.
- madmom is a development build (`0.17.dev0`) because release 0.16.1 does not
  import on Python >= 3.10; its version is not pinned by a release number, only
  by commit.
- The bootstrap was validated on Python 3.14.4 only. Other Python versions may
  resolve different wheels even though the lock pins package versions.
- CI does not yet run the research-record linter or these research scripts;
  validation here was local and focused.
- No weights, ONNX models, audio or virtualenvs are committed; the cache lives
  outside the checkout by construction.

## Adoption recommendation

**Adopt as research tooling.** Use `bootstrap_env.sh` for every ADTOF experiment,
treat the ONNX hash as an observation rather than a gate, and gate on
`smoke_parity.py` parity. This does not change ADTOF's licensing conclusion
(CC BY-NC-SA 4.0, research use only, no product adoption).

A caller such as #83 can obtain ADTOF events for an audio file with:

```bash
source "${ADTOF_CACHE:-$HOME/.cache/adtof}/env.sh"
python research/adtof/run_inference.py INPUT.wav OUT_DIR
# OUT_DIR/transcription.mid, activations.csv, summary.txt
```
