# Experiment: permissively licensed drum-transcription alternative (Omnizart) against ADTOF

- **Status:** complete (bounded three-track run; four candidates desk-assessed)
- **Owner / issue:** r0w4n/drum-converter issue #50
- **Date:** 2026-12-14
- **Related decision:** [`ADR-0001-noncommercial-distribution-policy.md`](../decisions/ADR-0001-noncommercial-distribution-policy.md).
  This record does **not** adopt or substitute any model. Any substitution needs
  human approval.
- **Code and metrics:** [`research/transcription-alternatives/`](../../../research/transcription-alternatives/)
- **Reference baselines:**
  [`2026-12-14-babyslakh-separation-transcription-baseline.md`](2026-12-14-babyslakh-separation-transcription-baseline.md)
  (ADTOF mixture and Demucs stem on the same three tracks) and
  [`2026-12-14-mdb-drums-separation-transcription-baseline.md`](2026-12-14-mdb-drums-separation-transcription-baseline.md)
  (real acoustic material, not used in this run).

## Hypothesis

At least one drum-aware transcription model with a permissive **code** licence
can be run on the established BabySlakh material and scored with the existing
benchmark. If its accuracy is comparable to or better than ADTOF and its weight
and training-data terms are clearer, it would materially reduce distribution
risk. If it is comparable but its weight/training-data terms remain unresolved,
it does not reduce that risk.

**Outcome:** supported for the first half and **not** supported for the second.
Omnizart is drum-aware, runs on CPU, and reaches essentially the same average
per-track macro F1 as ADTOF (0.2772 vs 0.2761), with a very different error
profile (far better hi-hat, no tom/ride/crash output at all). Its checkpoint
terms are still ambiguous and its training data is undocumented/YouTube-derived,
so it does **not** reduce distribution risk. No substitution is recommended.

## Baseline

The unmodified reference is the recorded ADTOF `Frame_RNN` / `adtofAll` / fold 0
run on the **mixture** of BabySlakh `Track00001`-`Track00003`, using the same
ground-truth MIDI, the same ±50 ms greedy one-to-one per-instrument matching and
the same benchmark taxonomy. Recorded values:

| Metric | ADTOF on mixture |
| --- | --- |
| Mean per-track macro F1 | 0.2761 |
| Pooled macro F1 | 0.2683 |
| True positives / false positives / misses | 1337 / 1746 / 3787 |
| Onset abs error median / p95 (s) | 0.00066 / 0.0348 |
| Velocity | not predicted |

The same record also has ADTOF on the Demucs drum stem (mean macro F1 0.2535,
pooled 0.2326). That is a different input, so it is quoted only as context and
is never mixed into the mixture-versus-mixture comparison below.

## Change

The single variable is the **transcriber**: Omnizart `drum_keras` from
`omnizart==0.6.3` instead of ADTOF. The dataset, three tracks, ground truth,
matching tolerance, taxonomy roll-up and metric code are unchanged. No threshold
tuning was done.

## Candidate survey and licence matrix

Primary sources were read for each code licence. "Unknown" is a blocker, not a
permission. The reference row is included so the alternatives are compared with
the thing they would replace.

| Candidate | Drum-aware output | Code licence | Weight licence | Training-data provenance | Measured size | ONNX / browser path | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ADTOF (reference) | 5 GM classes: kick, snare, tom, hi-hat, crash+ride merged; no velocity | CC BY-NC-SA 4.0 | CC BY-NC-SA 4.0 claimed by repository; unresolved | None stated; restricted Zenodo data | ONNX 1.73 MiB | Published ONNX export; WASM parity measured in its record | Reference only |
| **Omnizart** (MCTLab) | Internal 13 classes, but official inference writes only kick (35), snare (38), hi-hat (42) merged closed/open/pedal; no velocity | **MIT** (`LICENSE`, Copyright 2020 MCTLab) | No separate weight licence or model card; checkpoints ship in the MIT repository. Whether MIT covers binary weights is unresolved | Drum model uses the "Pop" dataset of `ytd_audio` (YouTube audio) aligned to MIDI; no dataset licence or public release found | **32.93 MB / 31.4 MiB** checkpoint (31,090,686 B variables + 1,829,175 B graph + index/config) | No ONNX serialisation published; conversion not attempted in this run | **Run as best available permissive-code drum-aware candidate** |
| Basic Pitch (Spotify) | Instrument-agnostic note events with pitch/onset/amplitude; **no drum class identity** | Apache-2.0 | No separate weight licence; model serialisations ship in the Apache-2.0 package, so weight coverage is unresolved | Paper lists Molina, GuitarSet, MAESTRO, Slakh, Phenicx, iKala, MedleyDB; mixed, includes NC material | ~16.8 k parameters; ONNX 230,444 B in repository | ONNX, TFLite, CoreML and a TypeScript sibling exist | **Reject for this task**: not drum-aware |
| madmom (CPJKU) | No pretrained drum-transcription checkpoint identified; it is ADTOF's beat/feature dependency | BSD-3-Clause for source code | **Model/data files are CC BY-NC-SA 4.0** per `LICENSE` | Per-model; the bundled model data is NC-SA | N/A | Python/NumPy; no browser path | **Reject**: NC model data, no permissive drum checkpoint |
| YourMT3 (mimbres) | Multi-instrument including drums | **GPL-3.0** (`LICENSE`) | Not verified in this run | Not verified in this run | N/A | Python | **Reject from a permissive-licence survey**: copyleft, not permissive |

### Why Omnizart was the one run

The criteria were, in order: (1) genuinely drum-aware instrument output,
(2) permissive **code** licence, (3) a published checkpoint that can actually be
run on CPU, (4) a usable GM taxonomy, (5) size/browser path, (6) published drum
accuracy. Omnizart is the only candidate that satisfies 1-3. Basic Pitch
satisfies 2 and 5 but fails 1. madmom fails 1 and 2 (its model data is NC-SA).
YourMT3 fails 2. Omnizart's weight and training-data terms remain unresolved,
which is recorded below as a blocker for distribution, not as permission.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | BabySlakh 16 kHz, Zenodo 4603870 | archive SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` (882,818,115 B) | CC BY 4.0 | development (no official split) |
| Subset | `Track00001`-`Track00003` (drum sources S01, S09, S06) | per-file SHA-256 in [`research/baseline/output/babyslakh-manifest.json`](../../../research/baseline/output/babyslakh-manifest.json) | CC BY 4.0 | development |
| Transcriber | Omnizart `drum_keras` | `omnizart==0.6.3`; checkpoint `saved_model.pb` SHA-256 `6536f2fd67472cf8fcaea89888410eb6c09b4e3ac72664cb9fffe7441aa6559b`; `variables.data-00000-of-00001` SHA-256 `9e5105215ec8bdee5ebba57c2eef8655a310de99da9f3169b3f857e2185ab464`; `variables.index` SHA-256 `dde6e23dd1a5d2452a8c62cc08ea3e73b8a482d7f285103870587cf0ac958600` | Code MIT; weights unresolved; training data unresolved | none |
| Scoring | `benchmark/drum_bench` | checkout at this commit | repository terms | N/A |

The three tracks are the same ones used by the ADTOF baseline. No recording
outside that subset was used, and the MDB Drums material was not re-run.

## Parameters

- Omnizart: shipped defaults (`BassDrumTh=0.85`, `SnareTh=1.2`, `HihatTh=0.17`),
  no retuning. Its inference normalises each class activation and peak-picks it.
- Taxonomy: Omnizart MIDI is 35 → `kick`, 38 → `snare`, 42 → `hihat`
  (closed, pedal and open merged by `get_3inst_ary`). Ground truth uses the
  benchmark `GM_DRUM_MAP`, exactly as in the ADTOF baseline.
- Matching: benchmark default ±50 ms, greedy nearest one-to-one per instrument.
- Macro F1: mean over instruments with support or predictions. All six
  instruments have support on this subset, so Omnizart's three structurally
  absent instruments contribute three zeros.

## Execution environment

- Code commit: the issue #50 checkout.
- OS / hardware: Linux, 4 vCPU, 15 GiB RAM, CPU only.
- Runtime: Python 3.11.18 (Omnizart is not supported on the repository's
  Python 3.14 by its stable TensorFlow pin).
- Dependencies (measured): `omnizart 0.6.3`, `tensorflow-cpu 2.15.0`,
  `tf-keras 2.15.0`, `keras 2.15.0`, `librosa 0.10.1`, `madmom 0.16.1`,
  `numpy 1.26.4`, `scipy 1.17.1`, `pretty_midi 0.2.11.post0`,
  `soundfile 0.14.0`.
- The Omnizart build imports `pyaudio` at install time. PortAudio headers are
  absent in this container and `sudo` is disabled, so an empty temporary
  `pyaudio.py` stub was used **only to get through the build-time import** and
  was removed immediately afterwards. No runtime behaviour depends on it.
- Exact commands (paths outside the checkout are under `$BASE`):

```bash
BASE=/home/runner/work/_temp/alt

# 1. Isolated environment (the only container-specific workaround is noted above)
/opt/hostedtoolcache/Python/3.11.18/x64/bin/python3.11 -m venv "$BASE/venv"
"$BASE/venv/bin/pip" install -U pip setuptools wheel
"$BASE/venv/bin/pip" install madmom==0.16.1
printf '' > "$BASE/venv/lib/python3.11/site-packages/pyaudio.py"
"$BASE/venv/bin/pip" install --no-build-isolation --no-deps omnizart==0.6.3
rm "$BASE/venv/lib/python3.11/site-packages/pyaudio.py"
"$BASE/venv/bin/pip" install tensorflow-cpu==2.15.0 tf-keras==2.15.0 \
  librosa==0.10.1 pretty_midi soundfile click jsonschema pillow pyyaml \
  mir_eval pyfluidsynth sherpa-onnx

# 2. Dataset outside the checkout
mkdir -p "$BASE/data"
curl -sSL -o "$BASE/data/babyslakh_16k.tar.gz" \
  https://zenodo.org/api/records/4603870/files/babyslakh_16k.tar.gz/content
sha256sum "$BASE/data/babyslakh_16k.tar.gz"   # 6490dc83...
tar xzf "$BASE/data/babyslakh_16k.tar.gz" -C "$BASE/data/extracted"

# 3. Published checkpoints into the external venv
"$BASE/venv/bin/omnizart" download-checkpoints

# 4. Transcribe each mixture (same three tracks as the ADTOF baseline)
for t in Track00001 Track00002 Track00003; do
  TF_CPP_MIN_LOG_LEVEL=2 "$BASE/venv/bin/omnizart" drum transcribe \
    "$BASE/data/extracted/babyslakh_16k/$t/mix.wav" -o "$BASE/out/$t.mid"
done

# 5. Score with the existing benchmark metric implementation
cd /home/runner/work/drum-converter/drum-converter
PYTHONPATH=benchmark "$BASE/venv/bin/python" \
  research/transcription-alternatives/evaluate_omnizart.py \
  --root "$BASE/data/extracted/babyslakh_16k" \
  --predictions "$BASE/out" \
  --output "$BASE/out/omnizart-metrics.json"
```

## Reproducibility

- Random seeds: none. Omnizart inference is deterministic given the checkpoint
  and fixed input.
- Runs and aggregation: one inference per track, three tracks. Per-instrument
  counts are pooled by summing the per-track counts; onset errors are pooled
  across tracks and summarised with NumPy median/percentile.
- Raw artifacts: audio, the extracted dataset, the checkpoint and the venv stay
  under `$BASE` outside the checkout. Only the script and the compact metrics
  JSON are kept in `research/transcription-alternatives/`.
- Reproduction: follow the commands above. The checkpoint archive is downloaded
  live, so the recorded file hashes are the pin; there is no repository-side
  checksum manifest for it.
- Known nondeterminism: CPU timings and peak memory were not recorded reliably,
  and floating-point reductions may differ slightly across hardware.

## Metrics

### Per track (Omnizart official 3-class output)

| Track | Macro F1 | TP | FP | Misses |
| --- | --- | --- | --- | --- |
| Track00001 | 0.2982 | 320 | 610 | 739 |
| Track00002 | 0.4445 | 1109 | 159 | 1135 |
| Track00003 | 0.0891 | 354 | 1154 | 1467 |
| **Mean** | **0.2772** | 594.3 | 641.0 | 1113.7 |

For the same tracks, ADTOF mixture per-track macro F1 was 0.3724, 0.3879 and
0.0681 (**mean 0.2761**). The track-level ranking flips in both directions; the
mean is essentially identical.

### Pooled across the three tracks

| Metric | Omnizart | ADTOF mixture (recorded) |
| --- | --- | --- |
| Macro F1 (per-instrument pooled) | **0.2527** | **0.2683** |
| True positives | 1783 | 1337 |
| False positives | 1923 | 1746 |
| Misses | 3341 | 3787 |
| Onset abs error median (s) | 0.0000 | 0.00066 |
| Onset abs error p95 (s) | 0.03165 | 0.0348 |
| Velocity MAE | **not reported** | **not reported** |

Velocity is not reported because Omnizart's inference writes a fixed MIDI
velocity of 100 and does not estimate velocity. BabySlakh ground truth is
MIDI-derived, but there is no model prediction to compare with it. This is not a
zero-error result.

### Per instrument (pooled)

| Instrument | Omnizart P / R / F1 (support) | ADTOF mixture P / R / F1 (support) |
| --- | --- | --- |
| kick | 0.554 / 0.600 / **0.576** (810) | 0.565 / 0.595 / **0.580** (810) |
| snare | 0.432 / 0.386 / **0.408** (642) | 0.276 / 0.673 / **0.391** (642) |
| hihat | 0.465 / 0.621 / **0.532** (1688) | 0.200 / 0.001 / **0.002** (1688) |
| tom | 0.000 / 0.000 / **0.000** (452) | 0.153 / 0.093 / **0.116** (452) |
| ride | 0.000 / 0.000 / **0.000** (456) | 0.000 / 0.000 / **0.000** (456) |
| crash | 0.000 / 0.000 / **0.000** (1076) | 0.997 / 0.352 / **0.521** (1076) |

The three zeros are **structural**: Omnizart's official inference never writes
toms, ride or crash to MIDI, even though its internal head has 13 classes. They
are not evidence that the internal model cannot detect those classes; the
internal 13-class output was not separately evaluated in this run.

### Comparison with ADTOF

- Aggregate accuracy is comparable: mean per-track macro F1 0.2772 vs 0.2761;
  pooled macro F1 0.2527 vs 0.2683 (Omnizart 0.0156 lower).
- Omnizart finds more true positives (1783 vs 1337) and has fewer misses (3341 vs
  3787), but also more false positives (1923 vs 1746).
- The error profiles are complementary rather than equivalent. Omnizart is far
  better on hi-hat (0.532 vs 0.002) and slightly better on snare (0.408 vs
  0.391); ADTOF is far better on crash (0.521 vs 0.000) and tom (0.116 vs 0.000).
  Kick is effectively tied (0.576 vs 0.580).
- Onset p95 is slightly better for Omnizart (31.6 ms vs 34.8 ms); its median is
  exactly zero, which reflects many exact-grid matches and should not be read as
  sub-millisecond physical accuracy.
- Neither model predicts velocity.

## Browser feasibility

| Item | Measurement |
| --- | --- |
| Model size | **32.93 MB / 31.4 MiB** (31,090,686 B variables + 1,829,175 B graph + 5,018 B index + 4,183 B config) |
| Format | TensorFlow SavedModel (Keras), not ONNX |
| ONNX availability | No ONNX serialisation is published. Conversion was **not attempted** in this bounded run, so convertibility is unverified. |
| WASM load / real-clock inference / memory | **Not measured.** No ONNX artefact exists to load, and Python execution is not a browser measurement. |
| WebGPU | **Unvalidated.** It did not run. |
| Relative cost | About 18× the ADTOF ONNX size (1.73 MiB) before any browser runtime or feature-extraction cost. |

The Omnizart pipeline also needs CQT feature extraction and beat tracking before
the drum model. A browser port would have to reproduce that preprocessing, not
just the 32.9 MB network. This is an open engineering gap, not a measured
capability.

## Regressions

Compared with the recorded ADTOF mixture baseline on the same tracks:

| Guard | Change |
| --- | --- |
| Pooled macro F1 | 0.2683 → 0.2527 (−0.0156) |
| Crash F1 | 0.521 → 0.000 |
| Tom F1 | 0.116 → 0.000 |
| False positives | 1746 → 1923 (+177) |
| Hi-hat F1 | 0.002 → 0.532 (improvement) |
| Snare F1 | 0.391 → 0.408 (improvement) |
| True positives | 1337 → 1783 (improvement) |
| Misses | 3787 → 3341 (improvement) |
| Onset p95 | 0.0348 → 0.03165 s (improvement) |

## Results

Measured on the same three BabySlakh mixtures as the ADTOF baseline:

- Omnizart's shipped inference is drum-aware but writes only kick, snare and
  hi-hat. It reaches mean per-track macro F1 0.2772 and pooled macro F1 0.2527.
- ADTOF reaches 0.2761 mean and 0.2683 pooled on the same tracks, so the
  aggregate result is a near-tie with a different error profile, not a win.
- The hi-hat weakness that dominates ADTOF is absent for Omnizart (F1 0.532 vs
  0.002), while Omnizart emits no tom, ride or crash events at all (three zeros
  against ADTOF's 0.116 tom and 0.521 crash).
- No velocity is predicted, so there is no velocity result to report.
- No ONNX export was produced, so there is no browser load, inference or memory
  result. The browser rows are an open gap, not a measured capability.

The negative result is informative: the best permissive-code drum-aware
candidate found is accuracy-comparable to ADTOF but does not improve the
licence position, because its weights and training data remain unresolved.

## Limitations

- Only three synthesized BabySlakh tracks were used, the same bounded subset as
  the ADTOF baseline. No MDB Drums acoustic track was run because of bounded
  runtime. Three tracks cannot establish a population effect.
- Omnizart's official output is only three classes. The internal 13-class head
  was not evaluated, so the tom/ride/crash zeros measure the shipped pipeline,
  not the model's full capability.
- Hi-hat is merged across closed, pedal and open, so the hi-hat score is coarser
  than the dataset's ground truth.
- No velocity comparison is possible from the model output.
- The ADTOF comparison is with a previously recorded run on the same tracks and
  metric code, not a re-run in this session.
- Browser feasibility is unverified: no ONNX export, no WASM measurement and no
  WebGPU measurement. Python runtime numbers are not browser numbers.
- The checkpoint and training-data licences are unresolved. The code licence is
  MIT, but that does not establish rights in the weights or the training data.
- The container needed a temporary build-time `pyaudio` stub because PortAudio
  headers were unavailable; this is an environment workaround, not a change to
  Omnizart.

## Adoption recommendation

**Reject for adoption or substitution; keep as a research comparator only.**

Omnizart is the strongest permissively licensed *code* drum-aware candidate
found, and its aggregate accuracy is essentially tied with ADTOF on this subset.
It is nevertheless not an improvement for the product decision: it has a
complementary error profile (better hi-hat, no cymbals/toms), no velocity, a
32.9 MB TensorFlow checkpoint with no validated browser path, and unresolved
weight and training-data terms. Comparable accuracy with unresolved rights does
not reduce distribution risk.

The named gap to investigate is a drum-transcription model with a permissive
**code and weight** licence, documented training-data provenance, full
kick/snare/hi-hat/tom/cymbal taxonomy and velocity output. None was found in
this survey. Any future substitution still requires human approval.
