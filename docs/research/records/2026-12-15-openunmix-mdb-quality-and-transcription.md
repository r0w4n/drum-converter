# Experiment: Open-Unmix MDB Drums separation quality and transcription impact

- **Status:** complete (all 11 MDB Drums MIREX 2017 test tracks; Open-Unmix separation and ADTOF transcription measured; Demucs comparison uses the recorded 11-track baseline)
- **Owner / issue:** [r0w4n/drum-converter#85](https://github.com/r0w4n/drum-converter/issues/85)
- **Date:** 2026-12-15
- **Related decision:** [`ADR-0004-separation-model-strategy.md`](../decisions/ADR-0004-separation-model-strategy.md)
  (proposed; Option D and gate 1), [`ADR-0003-browser-runtime-and-delivery-architecture.md`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md)
  (proposed; budgets B1-B5), [`ADR-0001-noncommercial-distribution-policy.md`](../decisions/ADR-0001-noncommercial-distribution-policy.md).
  **No model is adopted by this record.**
- **Code and logs:** [`research/separation-strategy/`](../../../research/separation-strategy/)
- **Prior evidence:** [`2026-12-15-openunmix-full-pipeline-parity-and-mdb-quality.md`](2026-12-15-openunmix-full-pipeline-parity-and-mdb-quality.md)
  (Open-Unmix parity and browser cost), [`2026-12-14-mdb-drums-full-test-split-alignment-production.md`](2026-12-14-mdb-drums-full-test-split-alignment-production.md)
  (Demucs 11-track baseline, alignment protocol and erratum)

## Hypothesis

On the same 11 MDB Drums MIREX test tracks and protocol, the pinned Python
Open-Unmix `umxhq` separator is close enough to Demucs `htdemucs` in drums
SI-SDR and ADTOF stem-transcription macro F1 that an owner-accepted tolerance
could close ADR-0004's quality gate for Option B, while its browser cost already
meets B1, B2 and B3b. This is falsifiable per criterion: a large quality gap on
any criterion falsifies the "close enough" part for that criterion.

## Baseline

Recorded, not rerun: Demucs `htdemucs` on the same 11 tracks with `--overlap 0.1`,
the same MDB manifest, the same reference definition (`mono(mixture) - mono(drum
stem)`) and the same ADTOF checkpoint and thresholds
([`mdb-baseline.json`](../../../research/mdb-drums/output/mdb-baseline.json),
[`2026-12-14-mdb-drums-full-test-split-alignment-production.md`](2026-12-14-mdb-drums-full-test-split-alignment-production.md)):

| Metric (mean of 11 MDB tracks) | Demucs `htdemucs` |
| --- | --- |
| Drums SI-SDR, raw | -7.40 dB |
| Drums SI-SDR, aligned (auxiliary) | -1.19 dB |
| Drumless SI-SDR | 5.64 dB |
| Residual drums | -22.91 dB |
| Non-drum LSD | 12.99 dB |
| ADTOF stem macro F1 | 0.6281 |
| ADTOF pooled native stem F1 | 0.5193 |
| ADTOF pooled collapsed stem F1 | 0.7555 |

The Demucs stems themselves were not re-generated: only their recorded metrics
exist. The ADTOF **mixture** row is the environment cross-check: this run
reproduces it exactly (macro F1 0.6078, pooled native 0.5116, pooled collapsed
0.7486), so the transcription harness and checkpoint behave identically.

## Change

The single changed variable is the **separator**: Open-Unmix `umxhq` replaces
Demucs. Track set, manifest, reference definition, metric code, ADTOF checkpoint,
thresholds, matching tolerance (±50 ms) and taxonomy are unchanged.

- Primary configuration: drums target only, `niter=0`, `filterbank="torch"` -
  the same drums-only configuration whose full browser pipeline was costed in
  the prior record.
- Sensitivity configuration: all four targets (`drums bass other vocals`),
  `niter=1`, `wiener_win_len=300` - the full documented separator, which uses
  the EM/Wiener post-processing that the drums-only path skips.

The new scripts are
[`fetch_mdb_pinned.py`](../../../research/separation-strategy/fetch_mdb_pinned.py)
(pinned-commit fetch with manifest checksum verification),
[`openunmix_mdb_quality.py`](../../../research/separation-strategy/openunmix_mdb_quality.py)
(separation plus `drum_bench` scoring and the fixed alignment rule) and
[`transcribe_mdb_views.py`](../../../research/separation-strategy/transcribe_mdb_views.py)
(ADTOF on mixture and Open-Unmix stem, native and cymbal-collapsed). No
`benchmark/` or existing record was modified.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | MDB Drums (MedleyDB subset) | pinned commit `b29e2d63c3a023506f4bf353c5b2e8a558eed135`; 44 files fetched and SHA-256 verified against the committed manifest; official archive SHA-256 `e797b2c8548e62433b8dcc2cecf018c23c441ece238b2ab086a6466e34abc0e3` (1,480,096,337 B) | CC BY-NC-SA 4.0 | MIREX 2017 **test**, 11 tracks, 637.903 s |
| Separation model | Open-Unmix `umxhq` (`openunmix==1.3.0`) | drums `9619578f885c54737cb0234f9f9a4a679ee4f31438fd77fd1dbe02bb16c2da0a`, bass `8d85a5bd3f996a8867fca0e8442e077e5a3f5ec747a6112742452a8f347b39c8`, other `b52fbbf76479e752bd72e02304c602ac7802aa5bfbfb9cd12054b2695d5093ab`, vocals `b62c91cedbc7a066f1778ead5b5cecb377aa3a46a31af1cce7c5c8769339d083`; 35,637,796 B each (recomputed this run, matching the prior record) | Code MIT; `umxhq` weights MIT (Zenodo 3370489); trained on MUSDB18-HQ (non-commercial terms) | Pretrained, not retrained |
| Transcription model | ADTOF `Frame_RNN`/`adtofAll`/fold 0, commit `b3968fb332f69b65ee07c089fc62f436503755db` | checkpoint data `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779` (5,419,973 B); index `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f` | CC BY-NC-SA 4.0 | none |

MDB audio, Open-Unmix weights and ADTOF checkpoints stay outside the checkout.
No audio or weight is committed. The manifest's 11 tracks are exactly the 11
MIREX 2017 test tracks used by the Demucs baseline, so the dataset and clip are
equivalent for the comparison.

### Licence acknowledgement

MDB Drums is CC BY-NC-SA 4.0 (Carl Southall, built from MedleyDB / NYU MARL);
use here is non-commercial research under ADR-0001. Open-Unmix code and `umxhq`
weights are MIT but the model was trained on MUSDB18-HQ, whose terms are
non-commercial; the question of whether they attach to the weights is unresolved.
No redistribution of audio or weights occurs.

## Parameters

- Open-Unmix: `umxhq`, 44,100 Hz, `n_fft=4096`, `n_hop=1024`, periodic Hann,
  `center=True`, `pad_mode="reflect"`, eval mode, CPU.
  - Primary: `targets=["drums"]`, `niter=0`.
  - Sensitivity: `targets=["drums","bass","other","vocals"]`, `niter=1`,
    `wiener_win_len=300`.
- Estimated drumless: `mono(mixture) - mono(Open-Unmix drums)`.
- Reference drums: MDB `drum_only` stem; reference drumless:
  `mono(mixture) - mono(reference drums)`.
- Alignment auxiliary: full-signal cross-correlation lag, positive means the
  first signal is delayed; raw metrics remain primary.
- ADTOF: published per-class peak-picking thresholds, no retuning; GM classes
  BD 35, SD 38, TT 47, HH 42, CY+RD 49; ±50 ms greedy nearest one-to-one
  matching; cymbal-collapsed view projects ride onto crash.

## Execution environment

- Central AI Workflow CI runner: Linux x86_64, 4 vCPU, 15 GiB RAM, CPU only.
- Python 3.14.4; Open-Unmix venv: `torch 2.15.0+cpu`, `torchaudio 2.11.1+cpu`,
  `openunmix 1.3.0`, `numpy 2.5.5`, `soundfile 0.14.0`, `tqdm 4.70.1`,
  `drum-bench 0.1.0` (editable `benchmark/`).
- ADTOF venv: `tensorflow 2.22.0`, `tf_keras 2.22.0`, `madmom 0.17.dev0`
  (pinned commit), `librosa 1.0.1`, `numpy 2.5.5`, `pandas 3.1.2`,
  `scikit-learn 1.10.0`, `soundfile 0.14.0`, `drum-bench 0.1.0`.
- ADTOF checkout at the pinned commit with its published checkpoint.

## Commands

`$BASE` is scratch space outside the checkout.

```bash
# 1. Pinned MDB files (44 files, checksum-verified)
"$BASE/venv/bin/python" research/separation-strategy/fetch_mdb_pinned.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$BASE/mdb"

# 2. Open-Unmix separation + drum_bench scoring, drums-only niter=0
TORCH_HOME="$BASE/torch-home" "$BASE/venv/bin/python" \
  research/separation-strategy/openunmix_mdb_quality.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$BASE/mdb" \
  --output research/separation-strategy/logs/openunmix-mdb-quality-drums0.json \
  --work-dir "$BASE/work" --targets drums --niter 0

# 3. Four-target niter=1 sensitivity
TORCH_HOME="$BASE/torch-home" "$BASE/venv/bin/python" \
  research/separation-strategy/openunmix_mdb_quality.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$BASE/mdb" \
  --output research/separation-strategy/logs/openunmix-mdb-quality-4target.json \
  --work-dir "$BASE/work-4t" --targets drums,bass,other,vocals --niter 1

# 4. ADTOF on the mixture and the Open-Unmix drum stem
PYTHONPATH="$BASE/ADTOF" TF_USE_LEGACY_KERAS=1 "$BASE/venv-adtof/bin/python" \
  research/separation-strategy/transcribe_mdb_views.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$BASE/mdb" \
  --stems-dir "$BASE/work" \
  --adtof-python "$BASE/venv-adtof/bin/python" --adtof-root "$BASE/ADTOF" \
  --output research/separation-strategy/logs/openunmix-mdb-transcription-drums0.json \
  --work-dir "$BASE/adtof-work"
```

## Reproducibility

- Seeds: none; Open-Unmix eval-mode inference and ADTOF inference are
  deterministic given the weights. ADTOF runs were cached per track after the
  first successful pass and re-aggregated from the cache.
- Runs: one drums-only pass and one four-target pass over all 11 tracks; one
  ADTOF pass per track on two views (mixture, Open-Unmix stem).
- Aggregation: per-track metrics, then an arithmetic mean across tracks for the
  separation table; pooled per-instrument counts for transcription
  (`_pooled_transcription` from the audited baseline helper). Pooled onset error
  is not reconstructable after merging and is reported per track plus pooled
  where the run kept predictions.
- Raw artefacts (audio, separated stems, ADTOF JSON, weights, venvs) stay under
  `$BASE` outside the checkout. Only small JSON logs are kept in
  [`research/separation-strategy/logs/`](../../../research/separation-strategy/logs/).
- Known nondeterminism: CPU timings and peak RSS vary with the runner;
  floating-point reductions may differ slightly across hardware.

## Metrics

Separation uses the merged `drum_bench.metrics` definitions: SI-SDR for drums and
drumless, residual drum energy in dB (projection of the drumless estimate onto
the true drums; more negative is better), and symmetric log-spectral distance in
dB (lower is better). Transcription uses ±50 ms per-instrument matching,
macro F1 over instruments present, and pooled counts. No metric definition was
changed.

## Separation results

### Per track (Open-Unmix drums-only `niter=0`)

| Track | Drums SI-SDR (dB) | Aligned drums SI-SDR (dB) | Drumless SI-SDR (dB) | Residual drums (dB) | Non-drum LSD (dB) | Demucs drums SI-SDR (dB) |
| --- | --- | --- | --- | --- | --- | --- |
| MusicDelta_Hendrix | -18.73 | -7.41 | -2.55 | -26.62 | 7.94 | -16.55 |
| MusicDelta_Punk | -9.45 | -7.06 | 2.60 | -13.81 | 13.61 | -8.80 |
| MusicDelta_Country1 | -6.91 | -3.73 | 5.88 | -9.37 | 4.52 | -6.39 |
| MusicDelta_SpeedMetal | -5.48 | -5.48 | 0.93 | -12.71 | 10.36 | -3.27 |
| MusicDelta_Beatles | -2.73 | -2.73 | 5.11 | -10.46 | 7.36 | -2.00 |
| MusicDelta_Grunge | -23.39 | -3.45 | -1.53 | -17.08 | 8.25 | -24.91 |
| MusicDelta_LatinJazz | -1.44 | -1.44 | -2.93 | -22.30 | 20.68 | 1.69 |
| MusicDelta_Gospel | -5.51 | -5.51 | 5.00 | -15.16 | 10.23 | -4.73 |
| MusicDelta_SwingJazz | 0.18 | 1.71 | 14.04 | -12.06 | 13.53 | 2.43 |
| MusicDelta_ModalJazz | 1.17 | 1.17 | 14.38 | -8.24 | 6.75 | 5.90 |
| MusicDelta_FreeJazz | -21.39 | -0.79 | 14.11 | -33.90 | 10.83 | -24.70 |

Open-Unmix is better than Demucs on raw drums SI-SDR on 1 of 11 tracks
(Grunge, -23.39 vs -24.91). The large negative raw values on FreeJazz and Grunge
shrink after alignment for both models, confirming the production/alignment
effect recorded in the Demucs record rather than a model-specific failure.

### Aggregate

| Metric (mean of 11) | Open-Unmix drums-only `niter=0` | Open-Unmix four-target `niter=1` | Demucs `htdemucs` | OU - Demucs |
| --- | --- | --- | --- | --- |
| Drums SI-SDR (dB) | -8.51 | -8.46 | -7.40 | -1.11 |
| Aligned drums SI-SDR (dB, aux) | -3.15 | -3.18 | -1.19 | -1.96 |
| Drumless SI-SDR (dB) | 5.01 | 5.29 | 5.64 | -0.64 |
| Residual drums (dB) | -16.52 | -15.27 | -22.91 | +6.39 |
| Non-drum LSD (dB) | 10.37 | 11.29 | 12.99 | -2.62 (better) |

The four-target EM/Wiener configuration changes the drums SI-SDR by +0.05 dB
and residual drums by +1.25 dB (worse), so EM does not close the gap. Open-Unmix
is 1.11 dB behind Demucs on raw drums SI-SDR and 6.39 dB behind on residual
drums, but 2.62 dB better on non-drum LSD and close on drumless SI-SDR.

## Transcription results

### Per track (ADTOF macro F1)

| Track | Mixture | Open-Unmix stem | Demucs stem |
| --- | --- | --- | --- |
| MusicDelta_Hendrix | 0.9440 | 0.9697 | 0.9974 |
| MusicDelta_Punk | 0.8198 | 0.8639 | 0.8719 |
| MusicDelta_Country1 | 0.4022 | 0.5619 | 0.6621 |
| MusicDelta_SpeedMetal | 0.9267 | 0.9009 | 0.6449 |
| MusicDelta_Beatles | 0.5979 | 0.5953 | 0.5881 |
| MusicDelta_Grunge | 0.8480 | 0.8959 | 0.8240 |
| MusicDelta_LatinJazz | 0.4301 | 0.4339 | 0.4479 |
| MusicDelta_Gospel | 0.7201 | 0.6854 | 0.7334 |
| MusicDelta_SwingJazz | 0.4818 | 0.4608 | 0.4965 |
| MusicDelta_ModalJazz | 0.2225 | 0.2260 | 0.3027 |
| MusicDelta_FreeJazz | 0.2922 | 0.2731 | 0.3405 |
| **Mean** | **0.6078** | **0.6243** | **0.6281** |

The Demucs stem column is read from the recorded baseline; the mixture column is
reproduced exactly by this run.

### Pooled counts and onset error

| View | Separator | Macro F1 | TP | FP | Misses | Onset median | Onset p95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| native | mixture | 0.5116 | 2587 | 1314 | 1487 | 10.0 ms | 20.0 ms |
| native | Open-Unmix stem | 0.5118 | 2595 | 1220 | 1479 | 10.0 ms | 22.2 ms |
| native | Demucs stem | 0.5193 | 2741 | 1086 | 1333 | not retained | not retained |
| collapsed | mixture | 0.7486 | 3169 | 732 | 905 | 10.0 ms | 20.0 ms |
| collapsed | Open-Unmix stem | 0.7464 | 3152 | 663 | 922 | 10.0 ms | 20.2 ms |
| collapsed | Demucs stem | 0.7555 | 3311 | 516 | 763 | not retained | not retained |

The Demucs baseline JSON kept pooled counts but not pooled onset errors, so
its onset columns are genuinely unavailable rather than zero; the ±50 ms
tolerance is far above every measured onset error.

### Per-instrument, native taxonomy (pooled)

Precision / recall / F1 over all 11 tracks. The reference has no ADTOF ride
class (ADTOF emits the merged CY+RD), so ride is always a miss and is shown in
the collapsed table instead.

| Instrument | Mixture P/R/F1 | Open-Unmix stem P/R/F1 | Demucs stem P/R/F1 |
| --- | --- | --- | --- |
| crash | 0.098 / 0.862 / 0.176 | 0.094 / 0.787 / 0.168 | 0.101 / 0.872 / 0.181 |
| hihat | 0.857 / 0.702 / 0.772 | 0.818 / 0.705 / 0.757 | 0.876 / 0.720 / 0.790 |
| kick | 0.788 / 0.921 / 0.850 | 0.794 / 0.928 / 0.856 | 0.907 / 0.969 / 0.937 |
| ride | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| snare | 0.828 / 0.690 / 0.752 | 0.902 / 0.696 / 0.786 | 0.897 / 0.766 / 0.826 |
| tom | 0.520 / 0.520 / 0.520 | 0.529 / 0.480 / 0.503 | 0.389 / 0.373 / 0.381 |

The Open-Unmix stem mostly reshuffles errors rather than adding information:
crash false positives fall (746→713) and kick F1 rises slightly, snare
precision rises (0.828→0.902) with recall flat (0.690→0.696), and tom F1 is
essentially unchanged. The Demucs stem improves kick, snare and hihat F1 but is markedly
worse on tom (0.381 vs 0.520), so the aggregate gap is not uniform per
instrument.

In the native taxonomy the Open-Unmix stem is flat versus the mixture
(0.5116→0.5118) and 0.0075 behind the Demucs stem. In the collapsed view it is
0.0022 **worse** than the mixture while Demucs is 0.0069 better. The per-track
mean tells a slightly more positive story (0.6078→0.6243) than the pooled count,
because macro-averaging over tracks gives small tracks equal weight; both are
reported and neither shows a robust stem improvement.

## Gate evaluation (ADR-0004)

Gate 1 (Option B: Open-Unmix primary) requires the full drums-only pipeline
within B1, B2 and B3b **and** drums SI-SDR and stem-transcription macro F1 within
an owner-accepted tolerance relative to Demucs on the same 11 tracks.

| Criterion | Evidence | Status |
| --- | --- | --- |
| B1 download <= 50 MB | drums core 35.6 MB (prior record); four targets ~142.6 MB (inferred) | **Met** for drums-only; gap for four targets |
| B2 WASM memory | 184.8 MiB browser WASM for the drums-only pipeline (prior record); this Python run peaked at 1697.7 MiB RSS (drums-only) and 3689.5 MiB (four-target), which is not a browser measurement | **Met** in the browser (desktop); mobile unvalidated |
| B3b separation <= 30 s/min | 6.65 s/min browser (prior record); Python here 23.0 s for 637.9 s audio (~2.17 s/min, drums-only) and 235.4 s (~22.1 s/min, four-target) | **Met** |
| Drums SI-SDR within tolerance | -8.51 vs Demucs -7.40 dB (1.11 dB gap; aligned 1.96 dB gap) | **Owner tolerance needed** |
| Drumless SI-SDR within tolerance | 5.01 vs 5.64 dB (0.64 dB gap) | **Owner tolerance needed** (small) |
| Residual drums within tolerance | -16.52 vs -22.91 dB (6.39 dB gap) | **Owner tolerance needed** (largest gap) |
| Non-drum LSD within tolerance | 10.37 vs 12.99 dB (Open-Unmix better) | **Met** |
| Stem transcription macro F1 within tolerance | per-track mean 0.6243 vs 0.6281 (0.0039 gap); pooled native 0.5118 vs 0.5193 (0.0075); collapsed 0.7464 vs 0.7555 (0.0091) | **Owner tolerance needed** (small) |

**Verdict:** no gate is automatically met or missed. Cost gates are met for the
drums-only pipeline; every quality criterion is either met (LSD) or within a
small-to-moderate gap that the owner must accept or reject. The residual-drums
gap (6.39 dB) is the one that most needs an explicit tolerance decision. The
quality comparison remains directional: 11 tracks from one dataset.

## Regressions

- No benchmark metric definition, threshold or gate was changed, and
  `benchmark/` was not modified.
- The ADTOF mixture row reproduces the recorded baseline exactly, so the
  transcription comparison is not confounded by an environment change.
- Open-Unmix does not improve stem transcription over the mixture in the pooled
  collapsed view, unlike Demucs; that is a measured negative result, not a
  harness regression.
- No MDB regression baseline is registered for Open-Unmix.

## Results

**Measured:**

- All 11 MIREX 2017 test tracks separated by Open-Unmix and transcribed by ADTOF
  on the mixture and the Open-Unmix drum stem.
- Open-Unmix drums-only `niter=0` aggregate: drums SI-SDR -8.51 dB (aligned
  -3.15), drumless 5.01 dB, residual drums -16.52 dB, non-drum LSD 10.37 dB.
- Four-target `niter=1` aggregate: drums -8.46 dB (aligned -3.18), drumless
  5.29 dB, residual -15.27 dB, LSD 11.29 dB - no material improvement.
- ADTOF stem macro F1 0.6243 (vs mixture 0.6078, Demucs stem 0.6281); pooled
  native 0.5118 (Demucs 0.5193); pooled collapsed 0.7464 (Demucs 0.7555).
- Runtime and peak RSS recorded for both Open-Unmix configurations; weight
  checksums recomputed and identical to the prior record.

**Negative / not measured:**

- Demucs stems were not regenerated; the Demucs transcription comparison uses
  the recorded per-track metrics. The mixture cross-check matches exactly.
- No browser run was made in this task; browser cost figures are cited from the
  prior record.
- No velocity error: MDB has no velocity truth and ADTOF predicts none.
- No aligned drumless/production auxiliary values were regenerated for Demucs
  (still withdrawn in the baseline record); Open-Unmix aligned values are
  reported as auxiliary only.
- Whether MDB overlaps Open-Unmix's MUSDB18 training material remains
  unverified.

## Limitations

- Eleven tracks from one dataset remain directional, not a population estimate.
- The MDB drum-only stem is a close-miked stem that is not the drum component of
  the mix, so separation SI-SDR partly measures production for both models; the
  comparison is like-for-like but the absolute values are depressed.
- Demucs was run with `--overlap 0.1` in the baseline, below its default; the
  Demucs numbers may understate its quality.
- The Demucs stem transcription was not rerun in this environment; it is reused
  because the mixture cross-check reproduced exactly, but a changed environment
  could still affect the stem row differently.
- Peak RSS is a per-process high-water mark for the Python run, not browser WASM
  memory and not a true peak instrumented across stages.
- CI CPU timings vary per runner.
- MDB and ADTOF are CC BY-NC-SA 4.0; nothing here is product adoption or a
  commercial-use claim.

## Adoption recommendation

**Keep Option D. Do not adopt a model.** The evidence now closes ADR-0004's
named 11-track quality gap for Open-Unmix: the drums-only browser pipeline meets
B1, B2 and B3b, and its quality is close to Demucs on drums SI-SDR (1.11 dB),
drumless SI-SDR (0.64 dB) and ADTOF stem macro F1 (0.0039), better on non-drum
LSD, but 6.39 dB worse on residual drums. Whether that is acceptable is an
explicit owner tolerance decision, not an automatic gate pass. The Open-Unmix
stem does not reliably improve transcription over the mixture, which weakens the
"separation adequacy for transcription" criterion for Option B.

Any material model choice still needs human approval. If the owner accepts the
quality tolerance, Option B becomes defensible on cost and quality grounds; if
not, Option D continues and the remaining gap is the residual-drums and
stem-transcription behaviour.
