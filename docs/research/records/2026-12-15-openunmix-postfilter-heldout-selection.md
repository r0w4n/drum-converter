# Experiment: held-out-selected Open-Unmix drums post-filter

- **Status:** complete (pre-registered selection on 3 validation tracks; one held-out report; no model or product adoption)
- **Owner / issue:** [r0w4n/drum-converter#96](https://github.com/r0w4n/drum-converter/issues/96)
- **Date:** 2026-12-15
- **Related decision:** [`ADR-0004-separation-model-strategy.md`](../decisions/ADR-0004-separation-model-strategy.md) (proposed; no model adopted), [`ADR-0003-browser-runtime-and-delivery-architecture.md`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md) (budgets B2/B3b), [`ADR-0001-noncommercial-distribution-policy.md`](../decisions/ADR-0001-noncommercial-distribution-policy.md)
- **Code and logs:** [`research/separation-strategy/`](../../../research/separation-strategy/) (selection script `openunmix_postfilter_selection.py`, aggregate [`logs/openunmix-mdb-postfilter-selection.json`](../../../research/separation-strategy/logs/openunmix-mdb-postfilter-selection.json), compact ADTOF aggregate [`logs/openunmix-mdb-adtof-selected.json`](../../../research/separation-strategy/logs/openunmix-mdb-adtof-selected.json))
- **Prior evidence:** [`2026-12-15-openunmix-residual-drum-leakage-variants.md`](2026-12-15-openunmix-residual-drum-leakage-variants.md) (no clean variant; recommends a held-out-selected post-filter), [`2026-12-15-openunmix-mdb-quality-and-transcription.md`](2026-12-15-openunmix-mdb-quality-and-transcription.md) (recorded baseline), [`2026-12-15-openunmix-full-pipeline-parity-and-mdb-quality.md`](2026-12-15-openunmix-full-pipeline-parity-and-mdb-quality.md) (browser cost).

## Hypothesis

A post-filter chosen on a pre-registered criterion that guards drums SI-SDR and
non-drum LSD while rewarding residual-drum reduction and drumless SI-SDR can
avoid the over-subtraction that residual drums alone rewards. Falsified if no
candidate passes the validation guards, or if the selected candidate does not
hold its direction on the held-out tracks.

The selection criterion, split and candidate grid were written into the script
and this plan before the 11-track run; the run was executed once per track and
merged. The held-out split was reported once, after selection, for the baseline
and the selected candidate only; its per-candidate metrics were computed with the
other splits but did not influence selection.

## Baseline

The recorded drums-only `niter=0`, `filterbank="torch"` Open-Unmix `umxhq`
protocol: stereo mixture, reference drums = MDB `drum_only` stem, reference
drumless = `mono(mixture) - mono(reference drums)`, estimated drumless =
`mono(mixture) - mono(Open-Unmix drums)`.

| Split (tracks) | Drums SI-SDR (dB) | Drumless SI-SDR (dB) | Residual drums (dB) | Non-drum LSD (dB) |
| --- | --- | --- | --- | --- |
| Development (5) | -7.245 | 4.840 | -15.623 | 10.533 |
| Validation (3) | -17.231 | 6.156 | -20.116 | 7.866 |
| Held-out (3) | -1.914 | 4.131 | -14.418 | 12.596 |

The all-11 baseline reproduces the recorded values (#85/#92): drums SI-SDR
-8.515 dB, drumless 5.005 dB, residual drums -16.520 dB, LSD 10.368 dB.

## Change

One post-filter family per candidate, applied after the unchanged Open-Unmix
drums estimate. With mono mixture and drums STFTs `X` and `D`, residual
`L = X - D`, and gain `g`:

- **Fixed gain:** `D' = g * D`, `L' = X - g * D`. Grid
  `g` in {0.9, 1.0, 1.1, 1.2, 1.3, 1.4}; `g = 1.0` is a baseline sanity check.
- **Time-frequency mask:** confidence `c = clip(|D| / (|X| + eps), 0, 1)`,
  suppression `m = max(floor, 1 - alpha * c ^ power)`, filtered drumless
  `L' = m * (X - g * D)`, and `D' = X - L'` so the suppressed energy is returned
  to the drums stem and the stems still sum to the mixture. Grid
  `(alpha, power, floor)` in {(0.5, 1, 0.5), (0.5, 2, 0.5), (0.8, 1, 0.2),
  (0.8, 2, 0.2)} with `g = 1.0`.
- **Hybrid (one):** `g = 1.1` followed by the mask `(alpha, power, floor) =
  (0.5, 1, 0.5)`.

Twelve candidates in total, including the baseline. No training, fine-tuning,
model change, UI change or metric change is involved.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | MDB Drums (MedleyDB subset) | pinned commit `b29e2d63c3a023506f4bf353c5b2e8a558eed135`; 44 files SHA-256 verified against the committed manifest | CC BY-NC-SA 4.0 | MIREX 2017 test, 11 tracks, 637.903 s |
| Separation model | Open-Unmix `umxhq`, drums checkpoint | `drums-9619578f.pth`, SHA-256 `9619578f885c54737cb0234f9f9a4a679ee4f31438fd77fd1dbe02bb16c2da0a` (verified this run), `openunmix==1.3.0` | Code MIT; `umxhq` weights MIT (Zenodo 3370489); trained on MUSDB18-HQ (non-commercial terms) | Pretrained, not retrained |
| Transcription model | ADTOF `Frame_RNN`/`adtofAll`/fold 0 | commit `b3968fb332f69b65ee07c089fc62f436503755db`; `Frame_RNN_adtofAll_0.data-00000-of-00001` SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`; `.index` SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f` | CC BY-NC-SA 4.0 | none |

The 11 tracks are split by recording into whole tracks, so no recording appears
in more than one split:

| Split | Tracks | Total duration (s) |
| --- | --- | --- |
| Development | SwingJazz, Gospel, Beatles, Punk, Hendrix | 250.22 |
| Validation | FreeJazz, Grunge, Country1 | 180.91 |
| Held-out | ModalJazz, LatinJazz, SpeedMetal | 206.76 |

The split is a deterministic duration-balanced greedy assignment of tracks in
descending duration order to the split with the smallest accumulated duration
and remaining capacity (tie order: validation, held-out, development). It was
fixed before any result was inspected.

## Parameters

- Open-Unmix: `umxhq`, 44,100 Hz, `n_fft=4096`, `n_hop=1024`, periodic Hann,
  `center=True`, `pad_mode="reflect"`, eval mode, CPU, `filterbank="torch"`,
  `targets=["drums"]`, `niter=0`.
- Selection criterion (pre-registered): a candidate is eligible only if, on the
  validation mean, it has residual drums improvement of at least 1.0 dB,
  drums SI-SDR regression at most 0.5 dB and non-drum LSD regression at most
  1.0 dB versus the baseline. Eligible candidates are ranked by drumless
  SI-SDR, then lower residual drums, then lower separation time, then name. If
  none is eligible, the baseline is retained.
- Post-filter mask: `eps = 1e-10`; confidence from the un-gained drums estimate
  `D`, so the mask is a property of model confidence and not of the gain.
- ADTOF: published per-class thresholds, no retuning; GM classes BD 35, SD 38,
  TT 47, HH 42, CY+RD 49; ±50 ms greedy one-to-one matching; native and
  cymbal-collapsed views.

## Execution environment

- Central AI Workflow CI runner: Linux x86_64, 4 vCPU, 15 GiB RAM, CPU only.
- Base checkout commit `16d9a6b`; Python 3.14.4.
- Separation venv: `torch 2.15.0+cpu`, `torchaudio 2.11.1+cpu`,
  `openunmix 1.3.0`, `numpy 2.5.5`, `soundfile 0.14.0`, `tqdm 4.70.1`,
  `drum-bench 0.1.0` (editable).
- ADTOF venv: `tensorflow 2.22.0`, `tf_keras 2.22.0`, `madmom 0.17.dev0`
  (pinned commit `27f032e`), `librosa 1.0.1`, `numpy 2.5.5`, `pandas 3.1.2`,
  `scikit-learn 1.10.0`, `soundfile 0.14.0`, `drum-bench 0.1.0`.
- `TF_USE_LEGACY_KERAS=1`, `PYTHONPATH` set to the pinned ADTOF checkout.

## Commands

`$BASE` is scratch space outside the checkout (`/home/runner/work/_temp/os96`).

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

# One process per track (six in parallel) writing per-track records
TORCH_HOME="$BASE/torch-home" "$BASE/venv/bin/python" \
  research/separation-strategy/openunmix_postfilter_selection.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$BASE/mdb" \
  --track "$TRACK" --records-dir "$BASE/records"

# Merge all 11 records, select on validation, save the selected stems
TORCH_HOME="$BASE/torch-home" "$BASE/venv/bin/python" \
  research/separation-strategy/openunmix_postfilter_selection.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$BASE/mdb" \
  --merge-records "$BASE/records" \
  --output research/separation-strategy/logs/openunmix-mdb-postfilter-selection.json \
  --stems-dir "$BASE/stems-selected"

# ADTOF environment (pinned), then transcription of mixture and selected stem
git clone https://github.com/MZehren/ADTOF.git "$BASE/ADTOF"
git -C "$BASE/ADTOF" checkout b3968fb332f69b65ee07c089fc62f436503755db
python3 -m venv "$BASE/venv-adtof"
"$BASE/venv-adtof/bin/pip" install tensorflow==2.22.0 tf_keras==2.22.0 \
  librosa==1.0.1 numpy==2.5.5 pandas==3.1.2 scikit-learn==1.10.0 \
  matplotlib==3.11.2 pretty_midi==0.2.11.post0 mir_eval==0.8.2 \
  jellyfish==1.3.0 pyunpack==0.3 ffmpeg-python==0.2.0 beautifulsoup4==4.15.0 \
  soundfile==0.14.0 soxr pyyaml
"$BASE/venv-adtof/bin/pip" install "setuptools<81" "cython<4"
"$BASE/venv-adtof/bin/pip" install --no-build-isolation \
  "madmom @ git+https://github.com/CPJKU/madmom@27f032e8947204902c675e5e341a3faf5dc86dae"
"$BASE/venv-adtof/bin/pip" install -e benchmark

PYTHONPATH="$BASE/ADTOF" TF_USE_LEGACY_KERAS=1 "$BASE/venv-adtof/bin/python" \
  research/separation-strategy/transcribe_mdb_views.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$BASE/mdb" \
  --stems-dir "$BASE/stems-selected" \
  --adtof-python "$BASE/venv-adtof/bin/python" --adtof-root "$BASE/ADTOF" \
  --output "$BASE/adtof-selected.json" --work-dir "$BASE/adtof-work"
```

## Reproducibility

- Seeds: none; Open-Unmix eval-mode inference and ADTOF inference are
  deterministic given the weights.
- Runs: one pass per track over all 12 candidates, then one merge. No candidate
  was re-run after the selection.
- Raw artefacts (audio, weights, per-track records, full ADTOF JSON, venvs) stay
  under `$BASE` outside the checkout. The committed selection log keeps every
  development/validation candidate and the held-out baseline/selected pair; the
  committed ADTOF log keeps the aggregate.
- Aggregation: per-track metrics, then an arithmetic mean across the tracks of
  a split. ADTOF macro F1 is the per-track mean; pooled values sum
  per-instrument true positives, false positives and misses across tracks.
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
| baseline | -7.245 | 4.840 | -15.623 | 10.533 | 26.64 |
| gain_0.9 | -7.245 | 5.910 | -12.707 | 8.354 | 26.65 |
| gain_1.1 | -7.245 | 3.748 | -20.536 | 11.466 | 26.64 |
| gain_1.2 | -7.245 | 2.639 | -26.040 | 11.655 | 26.64 |
| gain_1.3 | -7.245 | 1.516 | -27.549 | 11.881 | 26.66 |
| gain_1.4 | -7.245 | 0.378 | -20.508 | 12.178 | 26.66 |
| tf_a0.5_p1.0_f0.5 | -7.047 | 4.511 | -17.846 | 13.146 | 30.70 |
| tf_a0.5_p2.0_f0.5 | -7.090 | 4.711 | -16.774 | 12.284 | 30.20 |
| tf_a0.8_p1.0_f0.2 | -6.968 | 4.265 | -19.520 | 15.716 | 30.17 |
| tf_a0.8_p2.0_f0.2 | -7.010 | 4.618 | -17.547 | 13.906 | 29.64 |
| hybrid_gain1.1_tf_a0.5_p1.0_f0.5 | -7.032 | 3.902 | -21.079 | 14.132 | 29.84 |

### Validation (3 tracks; the only split used for selection)

| Candidate | Drums SI-SDR | Drumless SI-SDR | Residual drums | Non-drum LSD | Separation (s) |
| --- | --- | --- | --- | --- | --- |
| baseline | -17.231 | 6.156 | -20.116 | 7.866 | 13.38 |
| gain_0.9 | -17.231 | 7.336 | -20.011 | 6.634 | 13.40 |
| gain_1.1 | -17.231 | 4.947 | -24.064 | 8.838 | 13.37 |
| gain_1.2 | -17.231 | 3.680 | -19.039 | 9.641 | 13.37 |
| gain_1.3 | -17.231 | 2.306 | -15.844 | 10.452 | 13.38 |
| gain_1.4 | -17.231 | 0.734 | -13.830 | 11.273 | 13.36 |
| tf_a0.5_p1.0_f0.5 | -18.151 | 5.821 | -21.081 | 10.019 | 15.74 |
| tf_a0.5_p2.0_f0.5 | -17.613 | 6.028 | -20.247 | 9.092 | 15.76 |
| tf_a0.8_p1.0_f0.2 | -18.739 | 5.588 | -21.824 | 11.949 | 15.71 |
| tf_a0.8_p2.0_f0.2 | -17.853 | 5.944 | -20.369 | 10.100 | 15.50 |
| hybrid_gain1.1_tf_a0.5_p1.0_f0.5 | -18.204 | 5.160 | -22.619 | 11.035 | 15.57 |

Eligibility versus baseline on validation (`gain_1.0` is the baseline sanity
row and is omitted):

| Candidate | Residual delta (dB) | Drums delta (dB) | LSD delta (dB) | Eligible |
| --- | --- | --- | --- | --- |
| gain_0.9 | +0.105 | 0.000 | -1.232 | no: residual worsened |
| gain_1.1 | -3.948 | 0.000 | +0.971 | **yes** |
| gain_1.2 | +1.077 | 0.000 | +1.775 | no: residual worsened, LSD guard |
| gain_1.3 | +4.272 | 0.000 | +2.586 | no: residual worsened, LSD guard |
| gain_1.4 | +6.286 | 0.000 | +3.407 | no: residual worsened, LSD guard |
| tf_a0.5_p1.0_f0.5 | -0.965 | -0.920 | +2.153 | no: residual, drums and LSD guards |
| tf_a0.5_p2.0_f0.5 | -0.131 | -0.381 | +1.225 | no: residual and LSD guards |
| tf_a0.8_p1.0_f0.2 | -1.708 | -1.507 | +4.083 | no: drums and LSD guards |
| tf_a0.8_p2.0_f0.2 | -0.253 | -0.622 | +2.234 | no: residual, drums and LSD guards |
| hybrid_gain1.1_tf_a0.5_p1.0_f0.5 | -2.503 | -0.973 | +3.169 | no: drums and LSD guards |

Only `gain_1.1` is eligible, so it is selected by the pre-registered rule. Its
LSD delta (+0.971 dB) is only 0.03 dB inside the 1.0 dB guard.

### Held-out (3 tracks; reported once, after selection)

| Candidate | Drums SI-SDR | Drumless SI-SDR | Residual drums | Non-drum LSD | Separation (s) |
| --- | --- | --- | --- | --- | --- |
| baseline | -1.914 | 4.131 | -14.418 | 12.596 | 17.59 |
| gain_1.1 (selected) | -1.914 | 3.774 | -16.289 | 13.237 | 17.59 |
| Delta (selected - baseline) | 0.000 | -0.356 | -1.872 | +0.640 | 0.00 |

The held-out direction agrees with validation for residual drums (improvement)
and LSD (regression), but drumless SI-SDR also regresses. By the same three
guards it would just pass (residual 1.87 dB better, drums unchanged, LSD
+0.64 dB), yet it is **not a clean improvement**: two of the three perceptual
guard metrics are worse.

### ADTOF for the selected variant (`gain_1.1`)

| View | Macro F1 | Baseline stem (#92) |
| --- | --- | --- |
| Drums, native | 0.6235 | 0.6243 |
| Drums, cymbal-collapsed | 0.7026 | not recorded |
| Mixture, native | 0.6078 | 0.6078 |
| Pooled drums, native | 0.5116 | 0.5118 |
| Pooled drums, cymbal-collapsed | 0.7470 | 0.7464 |

The mixture row reproduces the recorded 0.6078, so the ADTOF environment is
unchanged. The selected gain leaves transcription essentially flat
(-0.0008 macro F1), so it does not recover the transcription benefit Demucs
shows.

### Browser cost impact

No browser run was made in this task; the JS pipeline was not rerun. Cost is
classified from the operation change and the Python post-filter timing:

| Candidate family | Added work | Measured post-filter cost | B2 / B3b implication |
| --- | --- | --- | --- |
| Fixed gain (selected `gain_1.1`) | one scalar multiply on the drums waveform | about 0.03 s for 3 held-out tracks | None: B2 and B3b unchanged from the recorded drums-only pipeline (6.65 s/min, 184.8 MiB, within B2 desktop and B3b) |
| TF mask | magnitude, confidence, mask and one extra iSTFT over all frames | +2.3 s for the 3 validation tracks (about +0.8 s/min of audio) | B3b stays comfortably under 30 s/min; but the mask adds O(frames x bins) float arrays (about 106 MB each for a 5 min song at 44.1 kHz), so B2 desktop is plausible while B2 mobile (512 MiB) is at risk unless the mask is computed in chunks |

## Regressions

- No benchmark metric definition, threshold or gate was changed, and
  `benchmark/` was not modified.
- The baseline on all 11 tracks reproduces the recorded drums-only values, and
  the ADTOF mixture F1 reproduces 0.6078.
- The selected `gain_1.1` regresses held-out drumless SI-SDR by 0.356 dB and
  non-drum LSD by 0.640 dB; on validation the same regressions are 1.209 dB and
  0.971 dB.
- Every TF candidate regresses drums SI-SDR (0.38 to 1.51 dB) and non-drum LSD
  (1.23 to 4.08 dB) on validation; none is eligible.
- `gain_0.9` improves validation drumless SI-SDR (+1.18 dB) and LSD (-1.23 dB)
  but worsens residual drums (+0.105 dB), so the residual guard rejects it.
- Residual drums is non-monotonic in the gain: on development `gain_1.4`
  (-20.51 dB) is worse than `gain_1.3` (-27.55 dB), and on validation
  `gain_1.2` (-19.04 dB) is worse than `gain_1.1` (-24.06 dB). The projection
  metric is unstable across tracks, which is why it is never optimised alone.

## Measured and unmeasured results

**Measured:**

- All 12 candidates on all 11 tracks, with per-track metrics for development
  and validation and a single held-out report for the baseline and the
  selected candidate.
- Selection: only `gain_1.1` passes the three validation guards.
- Held-out: residual drums improves 1.872 dB, drums SI-SDR is unchanged,
  drumless SI-SDR drops 0.356 dB and LSD rises 0.640 dB.
- ADTOF for `gain_1.1`: drums macro F1 0.6235 (baseline 0.6243), pooled native
  0.5116 (0.5118), pooled collapsed 0.7470 (0.7464).
- Separation time: baseline 13.38 s for the 3 validation tracks; TF candidates
  15.5 to 15.8 s. The gain is free.

**Negative / not measured:**

- No browser rerun; B2/B3b statements for the TF family are extrapolations from
  operation counts and Python timing, not measurements.
- ADTOF was run for the selected variant only.
- No velocity error: MDB has no velocity truth and ADTOF predicts none.
- Whether MDB overlaps Open-Unmix's MUSDB18 training material remains
  unverified.

## Limitations

- Eleven tracks from one dataset remain directional, not a population
  estimate; validation and held-out have three tracks each.
- The MDB drum-only stem is close-miked and is not the drum component of the
  mixture, so separation metrics partly measure production for every model.
  The prior record measured the reference drumless itself at -9.09 dB residual
  projection.
- The residual metric rewards over-subtraction and is non-monotonic across
  tracks; the guards partly, but not fully, expose that.
- `gain_1.1` was eligible by a 0.03 dB LSD margin on validation, so the
  selection is fragile to the track sample.
- The gain grid is coarse (0.1 steps) and the TF grid is four points; a better
  point may exist between grid values.
- The TF mask confidence uses the drums estimate magnitude only; it does not
  model phase confidence.
- Demucs stems were not regenerated; its numbers are the recorded baseline.
- CI CPU timings vary per runner.

## Adoption recommendation

**Do not adopt the post-filter in the product; continue with a named gap.**

`gain_1.1` is the only validation-eligible candidate and it is not a clean
improvement: it reduces residual drums by 3.95 dB on validation and 1.87 dB on
held-out, but costs drumless SI-SDR and non-drum LSD on both, with flat ADTOF F1.
The TF family is rejected on this grid because it damages drums SI-SDR and LSD
more than it reduces residual. The residual metric alone would have picked a
much more damaging gain, confirming that the pre-registered criterion is
necessary.

Named gap: the confidence mask needs a better drum-likelihood estimate than the
`niter=0` magnitude ratio (for example a phase-aware or onset-aware mask), and
the 11-track sample is too small to select a post-filter reliably. Any product
or model choice still needs human approval.
