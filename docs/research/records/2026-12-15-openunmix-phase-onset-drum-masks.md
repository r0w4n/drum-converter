# Experiment: phase-aware and onset-aware drum-likelihood masks for Open-Unmix

- **Status:** complete (negative result: no phase-aware or onset-aware mask met the pre-registered validation guards; baseline retained; no model or product adoption)
- **Owner / issue:** [r0w4n/drum-converter#98](https://github.com/r0w4n/drum-converter/issues/98)
- **Date:** 2026-12-15
- **Related decision:** [`ADR-0004-separation-model-strategy.md`](../decisions/ADR-0004-separation-model-strategy.md) (proposed; no model adopted), [`ADR-0003-browser-runtime-and-delivery-architecture.md`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md) (budgets B2/B3b), [`ADR-0001-noncommercial-distribution-policy.md`](../decisions/ADR-0001-noncommercial-distribution-policy.md)
- **Code and logs:** [`research/separation-strategy/`](../../../research/separation-strategy/) (mask script `openunmix_phase_onset_masks.py`, aggregate [`logs/openunmix-mdb-phase-onset-masks.json`](../../../research/separation-strategy/logs/openunmix-mdb-phase-onset-masks.json))
- **Prior evidence:** [`2026-12-15-openunmix-postfilter-heldout-selection.md`](2026-12-15-openunmix-postfilter-heldout-selection.md) (the named gap this follows up), [`2026-12-15-openunmix-residual-drum-leakage-variants.md`](2026-12-15-openunmix-residual-drum-leakage-variants.md), [`2026-12-15-openunmix-mdb-quality-and-transcription.md`](2026-12-15-openunmix-mdb-quality-and-transcription.md) (recorded baseline and ADTOF stem F1), [`2026-12-15-openunmix-full-pipeline-parity-and-mdb-quality.md`](2026-12-15-openunmix-full-pipeline-parity-and-mdb-quality.md) (browser cost).

## Hypothesis

A drum-likelihood weight built from phase consistency or an onset envelope,
used in place of the plain magnitude ratio `|D| / |X|`, removes more residual
drum leakage without the drums-SI-SDR and non-drum-LSD damage that the #96
gain/TF post-filters showed. Falsified if no candidate passes the validation
guards, or if the selected candidate does not hold its direction on held-out.

The split, the three validation guards and the ranking rule are imported
unchanged from `openunmix_postfilter_selection.py` (#96). The mask grid was
written into the new script before the 11-track run and was not changed
afterwards.

## Baseline

The recorded drums-only `niter=0`, `filterbank="torch"` Open-Unmix `umxhq`
protocol: stereo mixture, reference drums = MDB `drum_only` stem, reference
drumless = `mono(mixture) - mono(reference drums)`, estimated drumless =
`mono(mixture) - mono(Open-Unmix drums)`. This run reproduces the #96 baseline
to within 1e-4 dB:

| Split (tracks) | Drums SI-SDR (dB) | Drumless SI-SDR (dB) | Residual drums (dB) | Non-drum LSD (dB) |
| --- | --- | --- | --- | --- |
| Development (5) | -7.245 | 4.840 | -15.623 | 10.533 |
| Validation (3) | -17.231 | 6.156 | -20.116 | 7.866 |
| Held-out (3) | -1.914 | 4.131 | -14.418 | 12.596 |

The all-11 baseline reproduces the recorded values (#85/#92): drums SI-SDR
-8.515 dB, drumless 5.005 dB, residual drums -16.520 dB, LSD 10.368 dB.

## Change

One mask family per candidate, applied after the unchanged Open-Unmix drums
estimate. With mono mixture and drums STFTs `X` and `D`, residual `L = X - D`,
magnitude confidence `c_mag = clip(|D| / (|X| + eps), 0, 1)` and family weight
`w` in [0, 1]:

```
c  = c_mag * w
m  = max(floor, 1 - alpha * c ** power)
L' = m * L
D' = X - L'
```

so the suppressed energy is returned to the drums stem and the stems still sum
to the mixture. `alpha`, `power` and `floor` are the same suppression parameters
as the #96 TF grid, with the anchor `alpha = 0.8`, `power = 1.0`, `floor = 0.2`.

- **Phase-aware, `phase_w<W>_p<P>`:** temporal phase consistency of the
  mixture. For bin `k` with hop `H` and FFT `N`, the expected stationary advance
  is `step_k = 2*pi*k*H/N`. With
  `delta[t,k] = wrap(angle(X[t,k] * conj(X[t-1,k])) - step_k)` and a centred
  moving mean over `2W+1` frames,
  `coh[t,k] = |mean(exp(j * delta[t,k]))|` and `w = (1 - coh) ** P`. Stable or
  tonal phase is coherent and therefore protected; transients are incoherent
  and receive weight. The first frame has no increment and gets `w = 0`.
  A direct `angle(D) - angle(X)` coherence is not usable: `niter=0` with
  `softmask=False` reconstructs `D` with the mixture phase exactly, so it would
  be identically one. This temporal measure is the informative phase quantity.
- **Onset-aware, `onset_p<P>`:** mixture spectral flux
  `flux[t] = sum_k max(0, |X[t,k]| - |X[t-1,k]|)`, normalised by its per-track
  95th percentile and clipped to [0, 1]; `w[t] = onset[t] ** P` is broadcast
  over bins. Suppression is concentrated on onsets, so sustained or tonal
  frames are not suppressed.
- **Combination, `combo_phase_w<W>_p<P>_onset_p<Q>`:** the single simple
  combination `w = w_phase * w_onset`.

The bounded grid is nine candidates including the baseline: four phase points
(`W` in {1, 3} times `P` in {1, 2}), three onset points (`P` in {1, 2} and one
`alpha = 0.5` variation), and one combination. Within each family one variable
changes at a time; the combination is the only cross-family candidate. No
training, fine-tuning, model change, UI change or metric change is involved.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | MDB Drums (MedleyDB subset) | pinned commit `b29e2d63c3a023506f4bf353c5b2e8a558eed135`; 44 files SHA-256 verified against the committed manifest | CC BY-NC-SA 4.0 | MIREX 2017 test, 11 tracks, 637.903 s |
| Separation model | Open-Unmix `umxhq`, drums checkpoint | `drums-9619578f.pth`, SHA-256 `9619578f885c54737cb0234f9f9a4a679ee4f31438fd77fd1dbe02bb16c2da0a` (verified), `openunmix==1.3.0` | Code MIT; `umxhq` weights MIT (Zenodo 3370489); trained on MUSDB18-HQ (non-commercial terms) | Pretrained, not retrained |
| Transcription model | ADTOF `Frame_RNN`/`adtofAll`/fold 0 | commit `b3968fb332f69b65ee07c089fc62f436503755db`; checkpoint data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779` | CC BY-NC-SA 4.0 | none |

The 11 tracks are split by recording into whole tracks, unchanged from #96:

| Split | Tracks | Total duration (s) |
| --- | --- | --- |
| Development | SwingJazz, Gospel, Beatles, Punk, Hendrix | 250.22 |
| Validation | FreeJazz, Grunge, Country1 | 180.91 |
| Held-out | ModalJazz, LatinJazz, SpeedMetal | 206.76 |

## Parameters

- Open-Unmix: `umxhq`, 44,100 Hz, `n_fft=4096`, `n_hop=1024`, periodic Hann,
  `center=True`, `pad_mode="reflect"`, eval mode, CPU, `filterbank="torch"`,
  `targets=["drums"]`, `niter=0`.
- Selection criterion (pre-registered, unchanged): a candidate is eligible only
  if, on the validation mean, it has residual drums improvement of at least
  1.0 dB, drums SI-SDR regression at most 0.5 dB and non-drum LSD regression at
  most 1.0 dB versus the baseline. Eligible candidates are ranked by drumless
  SI-SDR, then lower residual drums, then lower separation time, then name. If
  none is eligible, the baseline is retained.
- Mask anchor: `alpha = 0.8`, `power = 1.0`, `floor = 0.2`; `eps = 1e-10`.
  Phase window `W` in {1, 3} frames, phase weight exponent `P` in {1, 2}, onset
  weight exponent `P` in {1, 2}, and one onset `alpha = 0.5` variation.
- Onset normalisation uses the per-track 95th percentile of the flux, which is
  a non-causal offline statistic; it is a research mask, not a streaming one.
- ADTOF: published per-class thresholds, no retuning; GM classes BD 35, SD 38,
  TT 47, HH 42, CY+RD 49; ±50 ms greedy one-to-one matching; native and
  cymbal-collapsed views.

## Execution environment

- Central AI Workflow CI runner: Linux x86_64, 4 vCPU, 15 GiB RAM, CPU only.
- Checkout commit `73ffba4` (issue #98 start on `b14e0c8`); Python 3.14.4.
- Separation venv: `torch 2.15.0+cpu`, `torchaudio 2.11.1+cpu`,
  `openunmix 1.3.0`, `numpy 2.5.5`, `soundfile 0.14.0`, `tqdm 4.70.1`,
  `drum-bench 0.1.0` (editable).
- Peak process RSS for the merge step: 311.0 MiB (includes the loaded model).

## Commands

`$BASE` is scratch space outside the checkout (`/tmp/opencode/os98`).

```bash
# Pinned MDB files (44 files, checksum-verified)
python3 research/separation-strategy/fetch_mdb_pinned.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$BASE/mdb"

# Separation environment
python3 -m venv "$BASE/venv"
"$BASE/venv/bin/pip" install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.15.0+cpu torchaudio==2.11.1+cpu
"$BASE/venv/bin/pip" install numpy==2.5.5 soundfile==0.14.0 tqdm==4.70.1
"$BASE/venv/bin/pip" install --no-deps openunmix==1.3.0
"$BASE/venv/bin/pip" install -e benchmark

# All 11 tracks, one process, per-track records
TORCH_HOME="$BASE/torch-home" "$BASE/venv/bin/python" \
  research/separation-strategy/openunmix_phase_onset_masks.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$BASE/mdb" \
  --records-dir "$BASE/records"

# Merge, select on validation, save the selected stems
TORCH_HOME="$BASE/torch-home" "$BASE/venv/bin/python" \
  research/separation-strategy/openunmix_phase_onset_masks.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$BASE/mdb" \
  --merge-records "$BASE/records" \
  --output research/separation-strategy/logs/openunmix-mdb-phase-onset-masks.json \
  --stems-dir "$BASE/stems-selected"
```

## Reproducibility

- Seeds: none; Open-Unmix eval-mode inference is deterministic given the
  weights.
- Runs: one pass over the 11 tracks and all nine candidates, then one merge. No
  candidate was re-run after the selection.
- Raw artefacts (audio, weights, per-track records, stems, venv) stay under
  `$BASE` outside the checkout. The committed log keeps every
  development/validation candidate and the held-out baseline/selected pair.
- Aggregation: per-track metrics, then an arithmetic mean across the tracks of
  a split.
- Known nondeterminism: CPU timings vary with the runner; floating-point
  reductions may differ slightly across hardware.

## Metrics

Unchanged `drum_bench.metrics` definitions: SI-SDR for drums and drumless,
residual drum energy in dB (projection of the drumless estimate onto the true
drums; more negative is better), symmetric log-spectral distance in dB (lower is
better), and ADTOF ±50 ms per-instrument matching with macro F1 and pooled
counts. No metric definition, threshold or gate was changed.

## Results

### Development (5 tracks; not used for selection)

| Candidate | Drums SI-SDR | Drumless SI-SDR | Residual drums | Non-drum LSD | Separation (s) |
| --- | --- | --- | --- | --- | --- |
| baseline | -7.245 | 4.840 | -15.623 | 10.533 | 11.80 |
| phase_w1_p1.0 | -7.189 | 4.769 | -16.143 | 11.217 | 13.74 |
| phase_w1_p2.0 | -7.224 | 4.813 | -15.826 | 10.807 | 13.61 |
| phase_w3_p1.0 | -7.128 | 4.708 | -16.637 | 11.722 | 13.83 |
| phase_w3_p2.0 | -7.193 | 4.786 | -16.053 | 10.999 | 13.76 |
| onset_p1.0 | -6.996 | 4.533 | -17.990 | 12.352 | 13.16 |
| onset_p2.0 | -7.043 | 4.616 | -17.388 | 11.634 | 13.15 |
| onset_p1.0_a0.5 | -7.077 | 4.663 | -17.024 | 11.539 | 13.12 |
| combo_phase_w1_p1.0_onset_p1.0 | -7.204 | 4.801 | -15.959 | 10.804 | 13.83 |

### Validation (3 tracks; the only split used for selection)

| Candidate | Drums SI-SDR | Drumless SI-SDR | Residual drums | Non-drum LSD | Separation (s) |
| --- | --- | --- | --- | --- | --- |
| baseline | -17.231 | 6.156 | -20.116 | 7.866 | 8.43 |
| phase_w1_p1.0 | -17.509 | 6.079 | -20.457 | 8.443 | 10.14 |
| phase_w1_p2.0 | -17.355 | 6.124 | -20.264 | 8.098 | 10.08 |
| phase_w3_p1.0 | -17.657 | 6.022 | -20.581 | 8.862 | 10.21 |
| phase_w3_p2.0 | -17.426 | 6.100 | -20.344 | 8.261 | 10.28 |
| onset_p1.0 | -18.127 | 5.858 | -21.072 | 9.071 | 9.64 |
| onset_p2.0 | -17.898 | 5.944 | -20.775 | 8.537 | 9.65 |
| onset_p1.0_a0.5 | -17.779 | 5.978 | -20.676 | 8.558 | 9.63 |
| combo_phase_w1_p1.0_onset_p1.0 | -17.400 | 6.113 | -20.283 | 8.057 | 10.29 |

Eligibility versus baseline on validation:

| Candidate | Residual delta (dB) | Drums delta (dB) | LSD delta (dB) | Eligible |
| --- | --- | --- | --- | --- |
| phase_w1_p1.0 | -0.341 | -0.278 | +0.577 | no: residual improvement below 1.0 dB |
| phase_w1_p2.0 | -0.148 | -0.124 | +0.232 | no: residual improvement below 1.0 dB |
| phase_w3_p1.0 | -0.465 | -0.426 | +0.996 | no: residual improvement below 1.0 dB |
| phase_w3_p2.0 | -0.228 | -0.195 | +0.395 | no: residual improvement below 1.0 dB |
| onset_p1.0 | -0.956 | -0.896 | +1.205 | no: residual below 1.0 dB, drums and LSD guards |
| onset_p2.0 | -0.659 | -0.667 | +0.671 | no: residual below 1.0 dB, drums guard |
| onset_p1.0_a0.5 | -0.560 | -0.548 | +0.692 | no: residual below 1.0 dB, drums guard |
| combo_phase_w1_p1.0_onset_p1.0 | -0.167 | -0.169 | +0.190 | no: residual improvement below 1.0 dB |

No candidate met all three guards, so the pre-registered rule retains the
baseline. Every mask also regressed both drums SI-SDR and non-drum LSD, and none
reached the 1.0 dB residual improvement: the best residual gain is 0.956 dB
(`onset_p1.0`), which simultaneously loses 0.896 dB drums SI-SDR and 1.205 dB
LSD.

### Held-out (3 tracks; reported once, after selection)

Because the selected candidate is the baseline, the pre-registered single-use
held-out report contains only the baseline:

| Candidate | Drums SI-SDR | Drumless SI-SDR | Residual drums | Non-drum LSD | Separation (s) |
| --- | --- | --- | --- | --- | --- |
| baseline (selected) | -1.914 | 4.131 | -14.418 | 12.596 | 9.70 |
| Delta (selected - baseline) | 0.000 | 0.000 | 0.000 | 0.000 | 0.00 |

No held-out mask result was used for selection. Per the #96 protocol only the
baseline/selected pair is reported. The merge helper's held-out filter was
corrected after this run: it emitted every held-out candidate when the baseline
was selected, so the committed log was pruned to the same pair with the baseline
values unchanged.

### ADTOF for the selected candidate (baseline)

The selected candidate is the unchanged baseline stem, so its ADTOF values are
the recorded #92 Open-Unmix-stem results and no new ADTOF run was made (the stem
is deterministic and identical):

| View | Macro F1 | Pooled F1 |
| --- | --- | --- |
| Drums, native | 0.6243 | 0.5118 |
| Drums, cymbal-collapsed | 0.7029 | 0.7464 |
| Mixture, native (environment cross-check) | 0.6078 | 0.5116 |

Macro F1 is the mean over instruments; pooled F1 is computed from the pooled
counts. Provenance: `2026-12-15-openunmix-mdb-quality-and-transcription.md` and
the committed `logs/openunmix-mdb-transcription-drums0.json`. No mask was
selected, so there is no mask-stem ADTOF number to report.

### Browser cost impact

No browser run was made in this task; the JS pipeline was not rerun. Cost is
classified from the operation change and the Python post-filter timing against
ADR-0003 B2 (1 GiB desktop, 512 MiB mobile) and B3b (30 s/min):

| Candidate family | Added work | Measured post-filter cost | B2 / B3b implication |
| --- | --- | --- | --- |
| Phase-aware | `atan2`, wrapped differences, `cos`/`sin`, two moving means, `sqrt` over every frame x bin | validation 3 tracks: 8.43 s baseline to 10.08-10.28 s, so about +0.5 s/min of audio | B3b unaffected (far below 30 s/min). B2 mobile is at risk: each frame x bin float32 array is about 106 MB for 5 min at 44.1 kHz, and several are live at once (roughly 500-800 MB), over the 512 MiB mobile budget and near the desktop budget unless chunked |
| Onset-aware | magnitude, one difference, a sum over bins, one percentile | validation 3 tracks: 8.43 s to 9.63-9.65 s, about +0.4 s/min | B3b unaffected. B2: two frame x bin arrays (magnitude and the per-frame operand), about 110-210 MB for 5 min, within desktop and plausibly within mobile but unmeasured |
| Combination | phase and onset work together | validation 3 tracks: 8.43 s to 10.29 s, about +0.6 s/min | B3b unaffected; B2 inherits the phase-aware risk |

These are Python CPU measurements and operation-count extrapolations, not
browser WASM measurements.

## Regressions

- No benchmark metric definition, threshold or gate was changed, and
  `benchmark/` was not modified.
- The baseline reproduces the recorded #96 per-split values to within 1e-4 dB
  on all 11 tracks (the differences are floating-point reduction noise).
- Every mask candidate regressed drums SI-SDR and non-drum LSD on validation;
  none improved residual drums by the required 1.0 dB.

## Measured and unmeasured results

**Measured:**

- All nine candidates on all 11 tracks, with per-track metrics for development
  and validation and a single held-out report for the baseline/selected pair.
- Selection: no candidate passes the three validation guards; baseline
  retained.
- Separation time: baseline 8.43 s on the 3 validation tracks; masks 9.6-10.3 s.

**Negative / not measured:**

- No browser rerun; B2/B3b statements for the mask families are extrapolations
  from operation counts and Python timing.
- No new ADTOF run: the selected candidate is the unchanged baseline, whose
  recorded F1 is reported.
- No velocity error: MDB has no velocity truth and ADTOF predicts none.
- Whether MDB overlaps Open-Unmix's MUSDB18 training material remains
  unverified.

## Limitations

- Eleven tracks from one dataset remain directional, not a population
  estimate; validation and held-out have three tracks each.
- The MDB drum-only stem is close-miked and is not the drum component of the
  mixture, so separation metrics partly measure production for every model.
- The mask grid is small (nine points) and anchored at one suppression setting;
  the weights multiply the magnitude confidence, which shrinks the effective
  suppression, and a mask that gates only the floor or replaces the confidence
  could behave differently.
- The onset normalisation uses a non-causal per-track percentile.
- The phase measure is temporal phase consistency, not a direct mixture/drums
  phase comparison, because the latter is identically one for `niter=0`.
- The residual metric rewards over-subtraction and is non-monotonic across
  tracks; the guards partly, but not fully, expose that.
- CI CPU timings vary per runner.

## Adoption recommendation

**Reject the phase-aware and onset-aware masks for now; no product adoption.**

Neither family reaches the pre-registered residual improvement, and both trade
that small residual gain for drums-SI-SDR and LSD damage. The onset family is
the stronger residual reducer (up to 0.956 dB) but is also the most damaging;
the phase family is milder but nearly inert. The combination is the least
damaging and also the least effective.

Named gap: a drum-likelihood estimate that is sharper than these weights, for
example a learned drum classifier or a phase model that does not collapse to
the mixture phase, plus a larger track sample. The 11-track MDB sample is too
small to select a post-filter reliably. Any product or model choice still needs
human approval.
