# Experiment: MDB Drums separation + transcription baseline on real acoustic audio

- **Status:** complete (first real-acoustic baseline; bounded three-track subset)
- **Owner / issue:** r0w4n/drum-converter issue #33
- **Date:** 2026-12-14
- **Related decision:** [`ADR-0001-noncommercial-distribution-policy.md`](../decisions/ADR-0001-noncommercial-distribution-policy.md)
  permits non-commercial research use of NC-licensed material. No model or
  dataset is adopted by this record.
- **Code and results:** [`research/mdb-drums/`](../../../research/mdb-drums/)
- **Synthesized comparison baseline:** [`2026-12-14-babyslakh-separation-transcription-baseline.md`](2026-12-14-babyslakh-separation-transcription-baseline.md)
- **Taxonomy source:** [`research/datasets/instrument-taxonomy.yaml`](../../../research/datasets/instrument-taxonomy.yaml) and [`2026-12-14-ground-truth-taxonomy.md`](2026-12-14-ground-truth-taxonomy.md)

## Hypothesis

Running the same reference pipeline (Demucs `htdemucs`, ADTOF `Frame_RNN`) on
real acoustic MDB Drums mixtures will produce reproducible separation and
transcription metrics on non-synthesized material. On real recordings with
bleed, cymbals and expressive dynamics, both the separation score and the
mixture-versus-stem transcription relationship may differ from the synthesized
BabySlakh baseline.

**Outcome:** supported for reproducibility and for producing metrics. The
mixture-versus-stem direction **reversed**: on this subset transcribing the
Demucs drum stem is better than transcribing the mixture, while separation
SI-SDR is much lower than on BabySlakh. Three tracks cannot establish a
population effect.

## Baseline

The unmodified reference baseline is the BabySlakh record above: same Demucs
`htdemucs` and ADTOF `Frame_RNN`/`adtofAll`/fold 0, same benchmark matching
(±50 ms, greedy one-to-one per instrument), same `--overlap 0.1` demucs setting.
Its recorded aggregate was drums SI-SDR 10.02 dB, drumless SI-SDR 15.91 dB,
residual drums -26.29 dB, non-drum LSD 11.86 dB, transcription macro F1 0.2761
(mixture) and 0.2535 (Demucs stem).

## Change

The single changed variable is the **material and its ground truth**: real
acoustic MDB Drums mixtures, real drum-only stems and human class/subclass
annotations, instead of synthesized 16 kHz BabySlakh audio with MIDI-derived
events. Models, thresholds, matching and tolerance are unchanged.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | MDB Drums (MedleyDB subset) | commit `b29e2d63c3a023506f4bf353c5b2e8a558eed135` (2018-03-12); source archive SHA-256 `e797b2c8548e62433b8dcc2cecf018c23c441ece238b2ab086a6466e34abc0e3` (1,480,096,337 B); GitHub API size 1,359,042 KiB (~1.30 GiB); extracted 1.9 GiB | CC BY-NC-SA 4.0 | MIREX 2017 **test** only |
| Subset | `MusicDelta_Hendrix`, `MusicDelta_Punk`, `MusicDelta_Country1` (19.844 s, 28.763 s, 34.743 s) | per-file SHA-256 in [`research/mdb-drums/output/mdb-manifest.json`](../../../research/mdb-drums/output/mdb-manifest.json) | CC BY-NC-SA 4.0 | validation |
| Separation model | Demucs `htdemucs` (`demucs==4.0.1`) | weights `955717e8-8726e21a.th`, 84,141,911 B, SHA-256 `8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4` | Code MIT; weight terms unstated upstream | none |
| Transcription model | ADTOF `Frame_RNN`/`adtofAll`/fold 0, commit `b3968fb332f69b65ee07c089fc62f436503755db` | source archive SHA-256 `dceac326b4e8fcb017254adb277f7be81cbd30771dc099c5750ba8c04bdd4751`; checkpoint data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779` (5,419,973 B); index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f` (8,569 B) | CC BY-NC-SA 4.0 | none |

The 12 training tracks of the MIREX split were **not** used. The three tracks
come from the 11-track test split of the 23-track subset, so no recording is
shared between selection and any training material here.

### Licence acknowledgement

MDB Drums is CC BY-NC-SA 4.0. Use here is non-commercial research only, under
ADR-0001. Attribution: MDB Drums by Carl Southall, built from MedleyDB
(NYU MARL). No MDB audio or annotation file is committed; only this
repository's own scripts, a manifest of relative paths plus checksums, and
small metric tables are kept. No derived annotation file is redistributed, so
the share-alike obligation is not triggered by this record; any future
redistribution of derived annotations would have to be CC BY-NC-SA 4.0 with
attribution.

## Parameters

- Demucs: `htdemucs`, CPU, `shifts=0`, `split=True`, `overlap=0.1` (below the
  0.25 default to bound CPU time; same as the BabySlakh baseline).
- ADTOF: published per-class peak-picking thresholds from its hparams, no
  retuning. Five GM classes: BD 35, SD 38, TT 47, HH 42, CY+RD 49.
- Matching: benchmark default ±50 ms, greedy nearest one-to-one per
  instrument.
- Taxonomy: MDB subclass labels mapped through the merged taxonomy proposal
  and rolled up to the benchmark's coarse `kick, snare, hihat, tom, ride,
  crash`. No threshold or metric definition was changed.

## Execution environment

- Code commit at run time: `59cb5794a757289763f40fdc97d77849c876b06c`
  (`59cb579`, reported by the result JSON).
- OS / hardware: Linux, 4 vCPU, 15 GiB RAM, CPU only.
- Runtime: CPU (PyTorch and TensorFlow).
- Dependencies: Python 3.14.4; Demucs venv with `torch 2.15.0+cpu`,
  `torchaudio 2.11.1+cpu`, `demucs 4.0.1`, `numpy 2.5.5`, `soundfile 0.14.0`;
  ADTOF venv with `tensorflow 2.22.0`, `tf-keras 2.22.0`,
  `madmom 0.17.dev0`, `librosa 1.0.1`, `soxr`, `numpy 2.5.5`.
- Exact commands:

```bash
BASE=$RUNNER_TEMP/mdb
ROOT=$BASE/data/extracted/MDBDrums-b29e2d63c3a023506f4bf353c5b2e8a558eed135

# 1. Dataset: pinned official GitHub archive, kept outside the checkout
curl -sSL -o "$BASE/data/MDBDrums-b29e2d6.tar.gz" \
  https://codeload.github.com/CarlSouthall/MDBDrums/tar.gz/b29e2d63c3a023506f4bf353c5b2e8a558eed135
sha256sum "$BASE/data/MDBDrums-b29e2d6.tar.gz"   # e797b2c8...
tar xzf "$BASE/data/MDBDrums-b29e2d6.tar.gz" -C "$BASE/data/extracted"

# 2. Deterministic bounded manifest + benchmark validation
"$BASE/venv-demucs/bin/python" research/mdb-drums/build_manifest.py \
  --root "$ROOT" --tracks 3 --output research/mdb-drums/output/mdb-manifest.json
"$BASE/venv-demucs/bin/python" -m drum_bench validate-manifest \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$ROOT" --verify-files

# 3. Baseline (real models, CPU)
"$BASE/venv-demucs/bin/python" research/mdb-drums/run_mdb_baseline.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$ROOT" \
  --demucs-python "$BASE/venv-demucs/bin/python" \
  --adtof-python "$BASE/venv-adtof/bin/python" \
  --adtof-root "$BASE/ADTOF" \
  --work-dir "$BASE/work-mdb-final" --overlap 0.1 \
  --output research/mdb-drums/output/mdb-baseline.json \
  --markdown research/mdb-drums/output/mdb-baseline.md

# 4. Focused checks
cd research/mdb-drums && "$BASE/venv-demucs/bin/python" -m pytest -q tests
```

The two pinned environments are built exactly as in
[`research/baseline/README.md`](../../../research/baseline/README.md), adding
`soundfile` to the Demucs venv and `soxr`/`pytest` to the ADTOF venv.

## Reproducibility

- Random seeds: none. htdemucs runs in eval mode with `shifts=0`; ADTOF
  inference is deterministic given its weights.
- Runs and aggregation: one clean final invocation over three tracks (no
  `--reuse-cache`). Aggregate separation and macro F1 are means over tracks;
  the pooled transcription table sums per-instrument counts and pools matched
  onset errors.
- Raw artifacts: audio, separated stems, ADTOF outputs and weights stay under
  `$RUNNER_TEMP/mdb` outside the checkout. Only
  `research/mdb-drums/output/mdb-manifest.json`, `mdb-baseline.json` and
  `mdb-baseline.md` are kept.
- Reproduction: build the two environments, fetch the pinned archive, then run
  the commands above.
- Known nondeterminism: CPU timings and peak RSS vary with the runner;
  floating-point reductions may differ slightly across hardware.

## Metrics

### Annotation mapping

The MDB subclass file is authoritative; the class file is a cross-check at the
same onsets. Both files round onsets independently, so the cross-check allows
1 ms (observed differences are below 0.1 ms), far below the 50 ms matching
tolerance. Class labels are ambiguous for `HH`, `TT` and `CY` by design, so the
cross-check is skipped for those and the subclass resolves them.

| MDB label(s) | Internal class | Benchmark instrument | Status |
| --- | --- | --- | --- |
| KD | kick | kick | verified |
| SD, SDB, SDD, SDF, SDG, SDNS | snare | snare | verified |
| CHH | hihat_closed | hihat | verified |
| OHH | hihat_open | hihat | verified |
| PHH | hihat_pedal | hihat | verified |
| HIT | tom_high | tom | verified |
| MHT | tom_mid | tom | partially-verified (tier collapse is a decision) |
| HFT | tom_mid | tom | partially-verified (floor tom in the mid tier) |
| LFT | tom_low | tom | verified |
| RDC, RDB | ride | ride | verified |
| CRC, CHC, SPC | crash | crash | verified |
| SST, TMB | other | not scored | verified |

Class-level `HH`, `TT` and `CY` map to non-scoring generic classes and are only
cross-checks; `OT` covers the non-scoring `other` events. Across all 23 tracks
this parses **7,994 rows** into **7,924 scoring events plus 70 `other` rows**,
matching the published 7,994 onsets. Coarse totals over the whole dataset:
snare 2,654, hihat 2,639, kick 1,539, ride 851, crash 151, tom 90. There is no
velocity field; events carry `velocity=None`.

### Separation (Demucs htdemucs, per track)

| Track | Drums SI-SDR (dB) | Drumless SI-SDR (dB) | Non-drum SI-SDR (dB) | Residual drums (dB) | Non-drum LSD (dB) |
| --- | --- | --- | --- | --- | --- |
| MusicDelta_Hendrix | -16.55 | -1.98 | -1.98 | -31.76 | 8.45 |
| MusicDelta_Punk | -8.80 | 3.34 | 3.34 | -14.09 | 16.31 |
| MusicDelta_Country1 | -6.39 | 6.20 | 6.20 | -11.17 | 3.32 |
| **Mean** | **-10.58** | **2.52** | **2.52** | **-19.01** | **9.36** |

`non_drum_damage_si_sdr` is defined by the merged benchmark as the
drumless-stem SI-SDR, so it repeats that column; LSD is the independent
non-drum damage guard. The reference drumless signal is `mono(mixture) -
mono(drum stem)`, because MDB provides no independently mastered drumless mix.

**Alignment diagnostic (auxiliary, not the primary metric).** In two of three
tracks the drum-only stem is not sample-aligned with the full mix: the mix is
delayed relative to the stem by 462 samples (10.48 ms, Hendrix) and 454 samples
(10.29 ms, Punk); Country1 is -78 samples (-1.77 ms). This is a dataset
artifact. Re-aligning the reference before scoring gives drums SI-SDR of
-7.14, -6.85 and -3.34 dB. Even aligned, real-acoustic separation is poor by
this metric; the raw values are reported as primary because changing alignment
would be a protocol change.

### Transcription (ADTOF, coarse six-class comparison)

Per-track macro F1 (mean over instruments with support or predictions):

| Track | Mixture macro F1 | Demucs drums stem macro F1 |
| --- | --- | --- |
| MusicDelta_Hendrix | 0.9440 | 0.9974 |
| MusicDelta_Punk | 0.8198 | 0.8719 |
| MusicDelta_Country1 | 0.4022 | 0.6621 |
| **Mean** | **0.7220** | **0.8438** |

Pooled across the three tracks (403 reference events):

| Metric | Mixture | Demucs drums stem |
| --- | --- | --- |
| Macro F1 (per-instrument pooled) | 0.7751 | 0.8697 |
| True positives | 364 | 379 |
| False positives | 111 | 43 |
| Misses | 39 | 24 |
| Onset abs error median (s) | 0.0100 | 0.0100 |
| Onset abs error p95 (s) | 0.0205 | 0.0221 |

Per-instrument pooled scores:

| Instrument | Mixture P / R / F1 (support) | Demucs stem P / R / F1 (support) |
| --- | --- | --- |
| kick | 0.926 / 1.000 / 0.961 (137) | 0.913 / 1.000 / 0.955 (137) |
| snare | 0.624 / 0.851 / 0.720 (74) | 0.750 / 0.892 / 0.815 (74) |
| hihat | 0.720 / 0.901 / 0.800 (151) | 0.987 / 0.974 / 0.980 (151) |
| tom | 1.000 / 0.500 / 0.667 (8) | 1.000 / 0.750 / 0.857 (8) |
| crash | 0.727 / 0.727 / 0.727 (33) | 0.793 / 0.697 / 0.742 (33) |
| ride | no support | no support |

The auxiliary cymbal-collapsed projection is **identical** to the native table,
because this subset contains no ride events (whole-dataset ride truth is 851
events, but none in these three tracks). ADTOF's merged CY+RD class therefore
costs nothing here, unlike on BabySlakh.

### Mixture vs separated drum stem

- On this subset the Demucs stem is **better** for transcription: macro F1
  rises on all three tracks (mean 0.7220 → 0.8438; pooled 0.7751 → 0.8697),
  false positives fall 111 → 43 and misses 39 → 24.
- The gain is largest on Country1 (0.4022 → 0.6621), the track with the fewest
  reference events (69) and only kick/hihat plus 32 non-scoring `other`.
- Onset median is unchanged (10 ms) and p95 is slightly worse on the stem
  (20.5 → 22.1 ms).
- This is the **opposite direction** to the BabySlakh baseline, where the stem
  was worse (0.2761 → 0.2535). The two subsets differ in material, annotation
  source, class support and sample rate, so this is not a controlled comparison.

### Real acoustic vs synthesized (directional only)

| Metric | BabySlakh (synthesized) | MDB Drums (real acoustic) |
| --- | --- | --- |
| Drums SI-SDR (dB) | 10.02 | -10.58 |
| Drumless SI-SDR (dB) | 15.91 | 2.52 |
| Residual drums (dB) | -26.29 | -19.01 |
| Non-drum LSD (dB) | 11.86 | 9.36 |
| Mixture macro F1 | 0.2761 | 0.7220 |
| Demucs-stem macro F1 | 0.2535 | 0.8438 |
| Mixture → stem direction | worse | better |

What changes: on real acoustic material the separation SI-SDR is far lower
(and even the alignment-corrected values stay negative), while transcription
scores are far higher and improve on the separated stem. What cannot be
concluded: any of this could come from the dataset's own stem mastering and
alignment, from MDB's sparser human annotations versus BabySlakh's dense MIDI
truth, from the 16 kHz BabySlakh round trip, or from the different instrument
support. Three tracks per side cannot separate those causes.

### Runtime, memory and model size

| Stage | Per track (mean) | Total |
| --- | --- | --- |
| Demucs separation | 15.40 s | 46.21 s |
| ADTOF on mixture | 1.47 s | 4.41 s |
| ADTOF on drums stem | 0.42 s | 1.27 s |
| Demucs model load | — | 1.06 s |
| ADTOF model load | — | 3.05 s |
| Dataset adapter preprocessing | — | 0.05 s |
| **Total wall** | — | **77.30 s** |

Audio is 83.35 s in total, so separation runs at about 0.55× real time on four
CPU threads. Peak RSS: overall **1,268.3 MiB** (ADTOF/TensorFlow process),
Demucs **1,255.0 MiB**, orchestrator 265.4 MiB. These are per-process
high-water marks; the overall figure is their maximum because stages run
sequentially. Model sizes: htdemucs 84,141,911 B; ADTOF checkpoint data
5,419,973 B plus 8,569 B index.

## Regressions

There is no registered MDB baseline to regress against and no gate was changed.
The comparison with BabySlakh is directional, not a regression gate. No
benchmark metric definition or threshold was modified. The benchmark test suite
was not re-run here because `benchmark/` is untouched; CI owns that check.

## Results

**Measured:**

- Three real acoustic MDB Drums tracks from the MIREX test split ran
  end-to-end with real Demucs and ADTOF models.
- The dataset archive, every manifest file, the htdemucs weights and both ADTOF
  checkpoint checksums match their recorded values.
- Separation, transcription, mixture-versus-stem comparison, runtime and peak
  RSS are recorded per track and in aggregate.
- The annotation mapping parses all 23 tracks into 7,994 rows: 7,924 scoring
  events plus 70 non-scoring `other`.
- Focused checks: `20 passed` for the annotation-mapping unit tests; manifest
  validation reports `valid: true`, `gated: true`, three validation tracks;
  the final baseline invocation exited 0.

**Not measured / negative:**

- Only three of 23 tracks ran; this is not a population estimate.
- Drums SI-SDR is negative on all three tracks (-16.55 to -6.39 dB), and stays
  negative after alignment correction (-7.14 to -3.34 dB).
- No velocity error: MDB has no velocity truth and ADTOF predicts none.
- No ride events occur in the subset, so the ride/crash taxonomy question is
  untested here.
- Browser latency, ONNX/WebAssembly paths and the full regression suite were
  not run.

## Limitations

- Three short excerpts, all from one dataset's test split, with a narrow genre
  spread; the numbers are directional.
- The MDB drum-only stem is not sample-aligned with the mix on two tracks
  (~10.5 ms), which penalises SI-SDR. The aligned values are auxiliary only.
- The drum-only stem is a close-miked mono track, not the exact drum component
  of the stereo mix, so separation metrics partly measure production
  differences rather than model error. The reference drumless signal inherits
  this.
- Human annotations are sparse relative to MIDI truth and may under-annotate
  ghost notes or fast hi-hat; this can inflate apparent precision and deflate
  apparent misses.
- ADTOF predicts five GM classes and merges ride and crash; this subset has no
  ride, so the mismatch is not exercised.
- MDB has no velocity field; acoustic velocity remains unavailable.
- `--overlap 0.1` is below the Demucs default and may reduce separation
  quality.
- Peak RSS is per process; the overall value is a maximum, not a sum.
- CI CPU timings are not user-hardware or browser measurements.
- MDB Drums and ADTOF are both CC BY-NC-SA 4.0; nothing here is product
  adoption or a commercial-use claim.

## Recommendation

Repeat with a larger MDB subset (for example all 11 test tracks) before treating
the mixture-versus-stem reversal as real, and diagnose the low drums SI-SDR:
verify stem alignment as a protocol decision, compare the drum-only stem with
the sum of drum-related multitrack stems, and report alignment-corrected scores
alongside raw ones. Also add a subset containing ride cymbals to exercise the
ADTOF CY+RD taxonomy. Do not register a regression baseline from three tracks.
