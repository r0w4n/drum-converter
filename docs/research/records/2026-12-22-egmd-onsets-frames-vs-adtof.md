# Experiment: compare E-GMD Onsets and Frames drums with ADTOF

- **Status:** complete for the offline contract, graph front end (including the mel filterbank), mapping, deterministic fixtures, CPU probe cost and checkpoint provenance; weight redistribution rights, hop provenance, real identical-stem comparison, disjoint evaluation, browser cost and corrected-chart burden are unmeasured or unconfirmed
- **Owner / issue:** [r0w4n/drum-converter#161](https://github.com/r0w4n/drum-converter/issues/161), under DC16; primary dependency [#160](https://github.com/r0w4n/drum-converter/issues/160) (DC15) is **closed as completed** (state `closed`, reason `completed`, closed 2026-12-22T16:57:24Z; checked against the GitHub issue API on 2026-12-22)
- **Date:** 2026-12-22
- **Related decision:** [`ADR-0001-noncommercial-distribution-policy.md`](../decisions/ADR-0001-noncommercial-distribution-policy.md) (accepted) and [`ADR-0003-browser-runtime-and-delivery-architecture.md`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md) (proposed). No model or dataset is adopted here.
- **Tool:** [`research/oaf-drums/oaf_contract.py`](../../../research/oaf-drums/oaf_contract.py), [`research/oaf-drums/compare_oaf_adtof.py`](../../../research/oaf-drums/compare_oaf_adtof.py), [`research/oaf-drums/run_onnx.py`](../../../research/oaf-drums/run_onnx.py) and [`research/oaf-drums/check_mel.py`](../../../research/oaf-drums/check_mel.py)
- **Machine-readable reports:** [`research/oaf-drums/output/2026-12-22-oaf-drums-onnx-probe.json`](../../../research/oaf-drums/output/2026-12-22-oaf-drums-onnx-probe.json), [`research/oaf-drums/output/2026-12-22-oaf-mel-filterbank-check.json`](../../../research/oaf-drums/output/2026-12-22-oaf-mel-filterbank-check.json) and [`research/oaf-drums/output/2026-12-22-oaf-adtof-fixture-comparison.json`](../../../research/oaf-drums/output/2026-12-22-oaf-adtof-fixture-comparison.json)
- **Protocol:** [`research/evaluation/protocol-v1.json`](../../../research/evaluation/protocol-v1.json) (`dc02-v1`) for the 50 ms primary matching rule

## Hypothesis

The E-GMD Onsets and Frames drums export can be compared with ADTOF on identical stems under the frozen 50 ms matching rule, but only after its non-sorted output column order, ride/crash identity, ambiguous bell class and missing velocity are handled explicitly. The hypothesis is falsified if sorting the columns does not change ride/crash scores, if bell truth can be scored without guessing, or if chunked inference reproduces single-pass output exactly.

## Baseline

ADTOF is the current transcription reference: one merged CY+RD cymbal class, no velocity head, and the `dc02-v1` matching rule at +/-50 ms with 20/10 ms auxiliary views. The five-class product view (kick, snare, hi-hat, tom, cymbal) is scored first so the common classes are not distorted by cymbal detail. The native six-class view keeps ride and crash separate.

| Baseline | Value | Source |
| --- | --- | --- |
| Primary tolerance | 50 ms | [`protocol-v1.json`](../../../research/evaluation/protocol-v1.json) |
| Matching | greedy one-to-one, per instrument | [`chart_compare.py`](../../../research/evaluation/chart_compare.py) |
| Product classes | kick, snare, hihat, tom, cymbal | [`taxonomy.json`](../../../demo/drum-converter-browser/src/adtof/taxonomy.json) |
| ADTOF cymbal detail | one merged CY+RD class | [chart-error record](2026-12-22-adtof-chart-error-comparison.md) |

## Change

One variable: add the E-GMD Onsets and Frames drums export as a second transcription candidate and compare it with ADTOF under the same event contract. Its eight output columns are mapped to the product five classes, and ride, crash and bell are handled separately. Production, ADTOF, the matching rule and the tolerances are unchanged.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | Expanded Groove MIDI Dataset (E-GMD), 444 hours | archive not downloaded here; the ONNX `NOTICE.md` names E-GMD | CC BY 4.0 per `NOTICE.md`; derives from Groove MIDI | training data of the checkpoint; no split used here |
| Transcription model | Magenta Onsets and Frames drums, E-GMD `model.ckpt-569400` | `e-gmd_checkpoint.zip` 25,658,703 bytes, SHA-256 `09765ae0ff19c7d769a3c20e158eba3b9cd279429b02e498b1e911d16f82e2c0`; members: model.ckpt-569400.data-00000-of-00001 27,793,012 bytes `6312cd6f8e29ee6f21f4a763822d554f46393e0e336812ba4a8cb324d2e8b0b5`, index 2,713 bytes `475ca21993e102d52e2e6c7066b598b9b9e9a097bfb2fa6b770d40eedaa6139a`, meta 3,640,417 bytes `e36105b27c17f2367292682df825b8ad16eb887ccad465bbb5ddf955ef75d422`; manifest `model_checkpoint_path: "model.ckpt-569400"`; verified 2026-12-22 | The archive states no licence. Magenta code is Apache-2.0 and E-GMD data is CC BY 4.0; neither establishes weight redistribution rights | none (pretrained) |
| Magenta source | `magenta/magenta` | commit `c15687ebd1c1cc12658cd468c737d3c24c02b918` (main on 2026-12-22) | Apache-2.0 code | none |
| ONNX export | `thebluescreen/oaf-drums-onnx` | repo commit `771fd5529062b9f6f0b58f01cc4b9819db046f4a`; `oaf_drums.onnx` 5,966,247 bytes, SHA-256 `23d4b05ce7e9715bdb4396823d68bc886e8a958fa9f6266c0f7132b78098b521` | card declares `apache-2.0`; a card claim does not settle weight rights, and the repository returned HTTP 404 on 2026-12-22 | none |
| Export tool | `Sillybit-io/audio-to-midi-app`, `scripts/drums/` | repository URL returned HTTP 404 on 2026-12-22 | unverified because the repository is unreachable | none |
| ADTOF (comparison material) | `Frame_RNN`/`adtofAll`/fold 0 | checkpoint data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779` | CC BY-NC-SA 4.0 | none (pretrained) |
| Comparison fixture | Deterministic event charts in `compare_oaf_adtof.py` | schema 1, fixed constants | repository code, no third-party payload | contract fixture, not a dataset split |

Development, validation and held-out data are not used here: the only inputs are a synthetic waveform and hand-written event charts. E-GMD derives from Groove MIDI, so any future evaluation must group by recording and exclude overlapping Groove performances from independent claims. The checkpoint URL is documented in the OAF README at the pinned Magenta commit; the archive was downloaded to a temporary directory outside the repository only to hash it, and no weights are committed. Its bytes are pinned, but its rights are not: Magenta's Apache-2.0 is a code licence, E-GMD's CC BY 4.0 is a data licence, and the archive states no licence of its own. Archived upstream risk: Magenta is pinned at `main` with no release tag used here, the converter repository and the ONNX source repository are dead links, and the E-GMD documentation URL returned 404 on 2026-12-22. Independent ONNX reproduction is not feasible from this checkout because TensorFlow, ONNX and ONNX Runtime are not installed and the ONNX artifact is not committed, so there is no reference to validate against.

## Parameters

- Input contract: mono, 44.1 kHz, float32 in `[-1, 1]`, at least 2049 samples. The documented minimum is enforced even though the measured graph accepted 2048 samples.
- Output contract: `samples // 441 + 1` frames at 100 fps; frame `i` is `i / 100` s as a package convention; eight columns in the order 36, 38, 48, 42, 51, 53, 49, 75. Inspecting the pinned ONNX graph (SHA-256 above) on 2026-12-22 shows a reflect pad of 1024 samples on each side, an STFT with frame length 2048, hop 441, periodic Hann window and one-sided output, a 250-bin mel matrix of shape 1025x250, then `10*log10(max(mel, 1e-10))` and a per-input max normalisation with an 80 dB floor. The pinned Magenta `drums` config (`c15687e`) sets `sample_rate=44100`, `spec_type='mel'`, `spec_mel_htk=True`, `spec_log_amplitude=True`, `spec_n_bins=250`, `spec_fmin=30.0`, `hop_length=441` and the inherited default `spec_hop_length=512`; `data.wav_to_spec` uses `librosa.feature.melspectrogram` (n_fft default 2048, `hop_length=spec_hop_length`, centred framing) then `librosa.power_to_db`. The export's window length, centred framing, mel bands and dB floor are consistent with that Magenta path, but its 441-sample hop matches `hop_length`, not the `spec_hop_length` that `data.wav_to_spec` reads, and the export's reflect padding is not asserted to equal librosa's version-dependent pad mode. The graph's 1025x250 mel matrix was compared with the filters those Magenta parameters imply: HTK spacing with librosa's default Slaney area normalisation matches to float32 rounding (max absolute difference 3.38e-9, relative Frobenius error 3.44e-8, Pearson r 1.0), while Slaney spacing differs by 0.083 and HTK without area normalisation by 0.995 (see the mel filterbank check JSON). The converter repository is unreachable, so the 441-sample hop choice remains unconfirmed against the converter even though the mel coefficients now match.
- Onset threshold 0.5, strictly greater. Velocity `int(clip(v, 0, 1) * 127)`; missing or non-finite velocity stays `null`.
- Product projection: kick, snare, tom, hi-hat stay; ride, ride bell and crash become cymbal; clave is excluded because it is not a product class.
- Detailed truth is disjoint: only reference ride and crash events are scored. Reference ride bell is excluded as ambiguous, and an unlabeled cymbal is not ride or crash truth.
- Comparison tolerances are the frozen 50 ms primary and 20/10 ms auxiliary views. The deterministic event fixture uses fixed constants and no random seed; the ONNX fixture uses a fixed seed 0.
- Chunk probe: 0.5 s chunks with no overlap, compared frame-by-frame with the single-pass run at 1e-5.

## Execution environment

- Code commit: the central workflow snapshot for issue 161, revision head `d660971` on base `8feb59f`.
- OS / hardware: Central AI Workflow CI runner, Linux x86_64, CPU only.
- Browser and version: not applicable; no browser run.
- Runtime: Python 3.14.4 for the stdlib contract; ONNX Runtime 1.32.0 with NumPy 2.5.5 in a scratch virtualenv under `/tmp` for the optional graph probe.
- Dependencies and versions: standard library only for committed checks; the probe additionally used `onnxruntime` 1.32.0 and `numpy` 2.5.5, both outside the checkout.
- Exact command(s): in the next section.

## Exact commands

Run from the repository root:

```bash
# Contract and comparison tests (27 tests, stdlib unittest).
python3 -m unittest discover -s research/oaf-drums/tests -p 'test_oaf_contract.py' -v

# Regenerate the committed deterministic comparison report.
python3 research/oaf-drums/compare_oaf_adtof.py \
  --output research/oaf-drums/output/2026-12-22-oaf-adtof-fixture-comparison.json

# Optional real-graph probe (weights are never committed; SKIP without them).
/tmp/oafenv/bin/python research/oaf-drums/run_onnx.py \
  --model /tmp/oaf/oaf_drums.onnx \
  --output research/oaf-drums/output/2026-12-22-oaf-drums-onnx-probe.json

# Optional mel filterbank comparison against the Magenta parameters
# (needs numpy + onnx and the same cached ONNX file; SKIPs without them).
/tmp/oafenv/bin/python research/oaf-drums/check_mel.py \
  --model /tmp/oaf/oaf_drums.onnx \
  --output research/oaf-drums/output/2026-12-22-oaf-mel-filterbank-check.json

# Checkpoint provenance. Downloads the weights to a temp dir outside the
# repository and hashes them; nothing is committed. The expected archive hash
# is 09765ae0ff19c7d769a3c20e158eba3b9cd279429b02e498b1e911d16f82e2c0.
work=$(mktemp -d)
curl -sS -o "$work/e-gmd_checkpoint.zip" \
  https://storage.googleapis.com/magentadata/models/onsets_frames_transcription/e-gmd_checkpoint.zip
sha256sum "$work/e-gmd_checkpoint.zip"
unzip -q "$work/e-gmd_checkpoint.zip" -d "$work/extracted"
sha256sum "$work"/extracted/model.ckpt-569400.*
cat "$work/extracted/checkpoint"

# Record lint before submission.
python3 scripts/lint_research_records.py
python3 scripts/lint_research_records.py --strict docs/research/records/2026-12-22-egmd-onsets-frames-vs-adtof.md
```

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Precision / recall / F1 | Pooled per class at 50 ms | ADTOF merged cymbal | OAF five-class and native detail | five-class OAF macro F1 0.975; naive sorted columns 0.575. Clave is excluded, so OAF is a mean of five classes like ADTOF |
| Onset error | Signed bias and absolute error on matches | ADTOF chart comparison | OAF event fixture | OAF ride/crash detail macro F1 0.392857 versus naive 0.2 |
| False positives / misses | Unmatched predictions and references, plus correction burden | ADTOF chart comparison | OAF event fixture | OAF five-class correction burden 2 events; naive 8 |
| Velocity error | Only with reliable truth | ADTOF predicts none | OAF raw velocity measured, no truth | 15 of 16 fixture events carry velocity; one missing stays null |
| SDR / SI-SDR | Separation quality | not applicable because this is event and graph contract work | not applicable because no separation runs | not measured |
| Residual drums | Separation quality | not applicable because no separator runs | not applicable because no separator runs | not measured |
| Non-drum damage | Separation quality | not applicable because no separator runs | not applicable because no separator runs | not measured |
| Latency / peak memory / model size | Runtime cost | ADTOF browser records exist elsewhere | OAF model size and CPU probe cost measured; browser latency and memory not | 5,966,247 bytes; CPU probe peak RSS 93.223 MiB and 0.0240 s per 2 s audio (real-time factor 0.012); browser latency and memory unmeasured |
| Compatibility / GPU vs CPU | Runtime coverage | ADTOF Chromium and Firefox | OAF CPU ONNX Runtime only | browser, WebGPU and device unmeasured |

## Regressions

- No production code, model, threshold, matching rule or protocol changed. All new files are research-side.
- The five-class view can look acceptable while ride and crash are swapped; the detailed view is therefore reported separately instead of relying on the merged score.
- Naive chunking is a regression against single-pass parity: every compared frame changed. The tool records that and does not adopt chunking.
- No guard metric was weakened, and no failing check was skipped or given a longer timeout.

## Results

### Contract and graph probe

The probe verified the pinned size and SHA-256 before loading. On the deterministic 2 s fixture (88,200 samples, peak 0.5174) both outputs were `[1, 201, 8]`, matching `88200 // 441 + 1`; two runs were bit-exact for onset and velocity.

| Probe | Measured | Contract |
| --- | --- | --- |
| Output frames | 201 onset, 201 velocity | 201 expected |
| Columns | 8 | 8 trained pitches |
| Raw velocity range | -1.019548 to 1.129432 | must be clipped to 0..1 |
| Raw velocity above 1 / below 0 | 10 / 299 values | clipping is required |
| Non-finite velocity | 0 | never fabricate a value |
| Determinism | bit-exact | required |
| Naive 0.5 s chunk parity | false: 204 of 204 frames over 1e-5, max onset difference 0.323498 | single pass is the reference |
| Amplitude 1.0 versus 0.5 | onset mean 0.009164 versus 0.012917 | the log-mel front end is not amplitude invariant |

Column maxima on the synthetic fixture are not musical detections: no column exceeded 0.5 there. They are recorded only to show the graph runs in the pinned order, which the mapping tests then exercise independently.

### Mel filterbank versus the Magenta parameters

The `frontend.mel` initializer is a 1025x250 float32 matrix (2031 non-zero values, maximum 0.083164). It was compared with mel filters computed from `sample_rate=44100`, `n_fft=2048`, `n_mels=250`, `fmin=30`, `fmax=22050` for both mel scales and both normalisation choices:

| Spacing / normalisation | Max absolute difference | Relative Frobenius | Pearson r |
| --- | ---: | ---: | ---: |
| HTK / Slaney area (Magenta parameters) | 3.38e-9 | 3.44e-8 | 1.0 |
| HTK / none | 0.9954 | 0.9887 | 0.6385 |
| Slaney / Slaney area | 0.08316 | 1.343 | 0.0499 |
| Slaney / none | 0.9999 | 0.9997 | 0.0246 |

The match is discriminative: only HTK spacing with Slaney area normalisation reproduces the graph, and the residual 3.38e-9 is float32 rounding. This confirms the mel filter coefficients and spacing. It does not settle the hop: the graph uses 441 samples while `data.wav_to_spec` reads `spec_hop_length=512`, and the converter repository is unreachable.

### Checkpoint provenance and rights

The E-GMD drums checkpoint is documented at the pinned Magenta README (`c15687e`) as `https://storage.googleapis.com/magentadata/models/onsets_frames_transcription/e-gmd_checkpoint.zip`. On 2026-12-22 the archive was downloaded to a temporary directory outside the repository and hashed:

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `e-gmd_checkpoint.zip` | 25,658,703 | `09765ae0ff19c7d769a3c20e158eba3b9cd279429b02e498b1e911d16f82e2c0` |
| `model.ckpt-569400.data-00000-of-00001` | 27,793,012 | `6312cd6f8e29ee6f21f4a763822d554f46393e0e336812ba4a8cb324d2e8b0b5` |
| `model.ckpt-569400.index` | 2,713 | `475ca21993e102d52e2e6c7066b598b9b9e9a097bfb2fa6b770d40eedaa6139a` |
| `model.ckpt-569400.meta` | 3,640,417 | `e36105b27c17f2367292682df825b8ad16eb887ccad465bbb5ddf955ef75d422` |

The `checkpoint` manifest names `model.ckpt-569400`. This pins the checkpoint bytes and identifies them as the documented E-GMD drums weights. It does not settle rights: the archive contains no licence, Magenta's Apache-2.0 is a code licence and E-GMD's CC BY 4.0 is a data licence, so neither establishes permission to redistribute the weights. The checkpoint permission therefore remains a documented rights limitation, not a clearance.

Independent ONNX reproduction was not feasible here: TensorFlow, ONNX and ONNX Runtime are not installed, both the converter and the ONNX source repository return HTTP 404, and the ONNX artifact is not committed. With no artifact or converter there is no reference to reproduce, so this is recorded as unmeasured rather than attempted with a doomed install.

### CPU probe cost

The probe now records whole-process peak resident memory (`resource.ru_maxrss`) and wall time, so cost is not inferred from the model file size. These are single-run numbers on one CPU CI runner, not a latency guarantee.

| Measure | Value |
| --- | ---: |
| Model file | 5,966,247 bytes (5.690 MiB) |
| Peak RSS before the session | 53.852 MiB |
| Peak RSS after the session loaded | 73.051 MiB |
| Additional peak after loading (runtime and model) | 19.199 MiB |
| Whole-process peak RSS | 93.223 MiB |
| Single pass, 2 s audio | 0.023995 s |
| Single-pass real-time factor | 0.011997 |
| Four 0.5 s chunks | 0.032994 s |

Peak RSS covers the Python process including the NumPy and ONNX Runtime imports, so the 19.199 MiB session delta is a lower bound on what the runtime and model add rather than an isolated graph measurement. Audio decode, browser memory, WebGPU transfer and UI cost are outside this probe.

### Common five-class comparison first

The deterministic event fixture has one track of 10 s. Values are at the 50 ms primary tolerance.

| View | Macro F1 | Pooled F1 | Correction burden |
| --- | ---: | ---: | ---: |
| ADTOF merged cymbal | 0.975000 | 0.975000 | 2 |
| OAF correct column order | 0.975000 | 0.975000 | 2 |
| OAF naive ascending columns | 0.575000 | 0.575000 | 8 |

The fixture's single clave prediction is dropped before scoring, so every OAF macro F1 here is a mean over the same five product classes as ADTOF; the exclusion count (one for OAF, zero for ADTOF) is recorded in the report. The five-class view already penalises the naive order through the hi-hat/tom swap, but it cannot show a ride/crash swap because both project to cymbal.

### Detailed ride, crash and bell on disjoint truth

The reference fixture has ride support 3, crash support 2, two ride-bell events and one unlabeled cymbal. Only ride and crash are scored; the bell and unlabeled events are counted as excluded.

| View | Macro F1 | Ride F1 | Crash F1 | Correction burden |
| --- | ---: | ---: | ---: | ---: |
| OAF correct column order | 0.392857 | 0.285714 | 0.500000 | 7 |
| OAF naive ascending columns | 0.200000 | 0.400000 | 0.000000 | 7 |
| ADTOF merged cymbal | 0.000000 | 0.000000 | 0.000000 | 13 |

The ADTOF row is not an accuracy verdict: ADTOF emits one merged cymbal class, so it cannot match ride or crash truth natively. It is included to show that the detailed view is only meaningful for a model that emits the distinction.

### Bell ambiguity and missing velocity

Pitch 53 is GM ride bell, but the model card names both ride bell and cowbell. The fixture has two reference bell events and one bell prediction; they are reported as unscorable rather than assigned to either identity. Velocity was present for 15 of 16 fixture events (0.9375). The single missing value stayed `null`, and a raw value of 1.6 was clipped to MIDI 127.

### Explicit gaps

| Required evidence | Status | Why |
| --- | --- | --- |
| Identical-stem OAF versus ADTOF metrics | unmeasured | No ADTOF runtime or authorised E-GMD audio run in this checkout |
| Disjoint held-out evaluation | unmeasured | Needs the protocol lock, an authorised run and held-out access |
| CPU probe peak memory and cost | measured | One CPU ONNX Runtime run: whole-process peak RSS 93.223 MiB (19.199 MiB of it added after the session loaded) and 0.0240 s wall time for a 2 s single pass |
| Browser latency, end-to-end cost | unmeasured | No browser or device run; the CPU probe excludes audio decode, browser and UI cost |
| Real corrected-chart burden | unmeasured | Fixture burden is not a user study |
| Checkpoint provenance and rights | provenance pinned; rights unresolved | The documented archive and its members match by size and SHA-256, but the archive declares no licence: Apache-2.0 code and CC BY 4.0 data do not establish weight redistribution rights. The converter and ONNX source repositories return HTTP 404, so converter terms remain unread |
| Independent ONNX reproduction | unmeasured | TensorFlow, ONNX and ONNX Runtime are not installed, both upstream repositories return HTTP 404, and the ONNX artifact is not committed, so there is no reference to reproduce |
| Feature extraction front end | mel filterbank verified; hop provenance unconfirmed | Graph inspection gives a 2048-sample periodic Hann STFT at hop 441 with 1024-sample reflect padding, 250 mel bins, log10 dB and an 80 dB floor. The graph mel matrix matches HTK spacing with Slaney area normalisation at the Magenta parameters to float32 rounding (max absolute difference 3.38e-9). The Magenta `drums` config also defines `hop_length=441`, but `data.wav_to_spec` reads `spec_hop_length=512`; the unreachable converter prevents confirming which hop value was exported |
| Primary dependency #160 | satisfied | GitHub reports #160 `closed` with reason `completed` (closed 2026-12-22T16:57:24Z); the checkout itself carries no issue state |

## Limitations

- The ONNX probe uses synthetic click/noise audio, not drum music. Its onset and velocity values are contract evidence, not accuracy evidence.
- The mel comparison covers only the filterbank matrix, using `fmax` defaulted to 22050 Hz. STFT window, padding, hop and the dB floor are read from the graph but not cross-checked against a Magenta runtime, and hop provenance remains unconfirmed.
- The event comparison uses hand-written deterministic charts, not model output. The OAF and ADTOF rows do not measure either model on real audio.
- Only one CPU runtime was probed. Its peak RSS and wall time are single-run values on shared CI hardware and show order of magnitude, not a latency guarantee. Browser, WebGPU, mobile and user hardware cost remain unmeasured.
- Ride bell and cowbell cannot be distinguished from the model output, so bell metrics are excluded rather than guessed.
- ADTOF's merged cymbal class makes native ride/crash comparison impossible; only the merged view is meaningful for ADTOF.
- E-GMD derives from Groove MIDI. Overlapping Groove performances must be excluded from independent claims, and no split was used here.
- The checkpoint archive is pinned by size and SHA-256 and its members were verified here, but the archive states no licence of its own. Magenta's Apache-2.0 code licence and E-GMD's CC BY 4.0 data licence do not establish weight redistribution rights, and the converter's terms remain unread because its repository returns HTTP 404.
- The probe JSON was regenerated on the CI runner. Repeated runs on one machine are bit-exact, but a few last-bit float values differ from the earlier committed run (at most 1.2e-7) because ONNX Runtime CPU kernels are not bit-identical across hardware; every value quoted in this record is unchanged at its reported precision.
- No weights or audio are committed. The probe JSON is reproducible only with the pinned ONNX file in a local cache.

## Adoption recommendation

Select the OAF drums export as an **evaluation-only candidate** and exclude it from product adoption until the weight licence and the converter terms are independently established; the checkpoint bytes are pinned, but no permission to redistribute the weights has been shown. Adopt the contract module, the column-order counter-example, the disjoint-truth split and the deterministic fixtures as the reusable comparison harness. Do not adopt chunked inference: it was measurably not parity-equivalent. Next step: an authorised run that exports OAF and ADTOF on identical drum stems and scores the common five classes first, then ride and crash on disjoint truth; until then the real-audio rows remain unmeasured.
