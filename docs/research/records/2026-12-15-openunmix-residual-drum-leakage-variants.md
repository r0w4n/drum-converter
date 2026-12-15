# Experiment: Open-Unmix residual drum leakage - bounded one-variable variants

- **Status:** complete (bounded variant search; 11 MDB test tracks; H1/H3 isolated in a rerun; no browser rerun; no model adopted)
- **Owner / issue:** [r0w4n/drum-converter#92](https://github.com/r0w4n/drum-converter/issues/92)
- **Date:** 2026-12-15
- **Related decision:** [`ADR-0004-separation-model-strategy.md`](../decisions/ADR-0004-separation-model-strategy.md)
  (proposed; Option B/D and gate 1), [`ADR-0003-browser-runtime-and-delivery-architecture.md`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md)
  (proposed; budgets B1-B5), [`ADR-0001-noncommercial-distribution-policy.md`](../decisions/ADR-0001-noncommercial-distribution-policy.md).
  **No model or variant is adopted by this record.**
- **Code and logs:** [`research/separation-strategy/`](../../../research/separation-strategy/)
- **Prior evidence:** [`2026-12-15-openunmix-mdb-quality-and-transcription.md`](2026-12-15-openunmix-mdb-quality-and-transcription.md)
  (baseline residual drums -16.52 dB and ADTOF stem F1 0.6243),
  [`2026-12-15-openunmix-full-pipeline-parity-and-mdb-quality.md`](2026-12-15-openunmix-full-pipeline-parity-and-mdb-quality.md)
  (JS/Python parity and browser cost).

## Hypothesis

The 11-track comparison left Open-Unmix 6.39 dB behind Demucs on residual drums
(-16.52 dB versus -22.91 dB) while drums SI-SDR, drumless SI-SDR, LSD and stem
transcription were close. Residual drums is the metric that most affects an
owner tolerance decision for Option B, so the question is whether a bounded,
one-variable change can reduce it without materially damaging the other
metrics or browser cost.

Five falsifiable hypotheses were stated before running the variants:

- **H1 - Wiener/EM iterations.** One EM iteration on the single drums target
  (keeping `mixture - drums` as the drumless estimate) reduces residual drums.
  This is isolated by `wiener_niter1`.
- **H2 - mask type/sharpening.** Replacing the magnitude-with-mixture-phase
  reconstruction by a sharpened ratio mask changes the residual.
- **H3 - drumless stem subtraction.** Forming drumless from the separator's
  residual target instead of `mixture - drums` changes the result. This is
  isolated by `wiener_residual` (residual target, zero EM iterations).
- **H4 - post-filter residual suppression.** The drumless estimate is
  under-subtracted, so a fixed gain above one on the drums estimate reduces
  residual.
- **H5 - channel/close-miked-stem mismatch.** Mono downmix or the close-miked
  mono MDB stem explains the gap.

Each is falsified if the variant does not improve residual drums, or if it
improves it only by materially damaging drums SI-SDR, drumless SI-SDR, LSD,
transcription or cost. `wiener_niter1_residual` combines H1 and H3 and is kept
only as a joint check, not as evidence for either hypothesis alone.

## Baseline

The baseline is the recorded drums-only `niter=0`, `filterbank="torch"`
Open-Unmix `umxhq` protocol on all 11 MDB Drums MIREX 2017 test tracks (stereo
mixture, reference drums = MDB `drum_only` stem, reference drumless =
`mono(mixture) - mono(reference drums)`, estimated drumless =
`mono(mixture) - mono(Open-Unmix drums)`).

This run **reproduced the recorded baseline exactly**:

| Metric (mean of 11) | Recorded (#85) | This run | Demucs `htdemucs` (recorded) |
| --- | --- | --- | --- |
| Drums SI-SDR (dB) | -8.51 | **-8.515** | -7.40 |
| Aligned drums SI-SDR (dB, aux) | -3.15 | **-3.155** | -1.19 |
| Drumless SI-SDR (dB) | 5.01 | **5.005** | 5.64 |
| Residual drums (dB) | -16.52 | **-16.520** | -22.91 |
| Non-drum LSD (dB) | 10.37 | **10.368** | 12.99 |
| ADTOF stem macro F1 | 0.6243 | not rerun for baseline | 0.6281 |

The separation run took 15.8 s for 637.9 s of audio in the rerun that produced
this revision (the earlier run recorded 30.2 s on a more loaded runner; absolute
seconds vary, so variant ratios are the meaningful cost proxy).

## Change

Each isolating variant changes one factor; the dataset, manifest, reference
definition, metric code and alignment auxiliary rule are unchanged. The joint
EM/residual variant is a combined check only. The script is
[`openunmix_variant_search.py`](../../../research/separation-strategy/openunmix_variant_search.py).

| Variant | Changed variable |
| --- | --- |
| `baseline` | none; recorded stereo protocol |
| `mono_downmix` | mixture averaged to mono before separation (H5) |
| `wiener_niter1` | one EM/Wiener iteration on the single drums target; drumless stays `mixture - drums` (H1) |
| `wiener_residual` | residual target formed with zero EM iterations; drumless is the residual target (H3) |
| `wiener_niter1_residual` | one EM iteration **and** the residual target; drumless is the residual target (joint H1+H3, not one variable) |
| `ratio_mask_p1` | ratio mask `abs(drums_hat)/abs(mixture)` instead of magnitude with mixture phase; mathematically an identity for one target (H2 sanity check) |
| `ratio_mask_p2` | the same ratio mask squared, i.e. mask sharpening (H2) |
| `drums_gain_1_1` | baseline drums estimate multiplied by 1.1 before `mixture - drums` (H4) |
| `drums_gain_1_2` | baseline drums estimate multiplied by 1.2 before `mixture - drums` (H4) |

`mono_downmix` and the reference-drumless projection also probe H5. No
training, fine-tuning, product UI or model adoption is involved.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | MDB Drums (MedleyDB subset) | pinned commit `b29e2d63c3a023506f4bf353c5b2e8a558eed135`; 44 files fetched and SHA-256 verified against the committed manifest this run | CC BY-NC-SA 4.0 | MIREX 2017 **test**, 11 tracks, 637.903 s |
| Separation model | Open-Unmix `umxhq` (`openunmix==1.3.0`), drums target | drums weight SHA-256 `9619578f885c54737cb0234f9f9a4a679ee4f31438fd77fd1dbe02bb16c2da0a`, 35,637,796 B (recomputed this run, identical to #85); other targets not downloaded | Code MIT; `umxhq` weights MIT (Zenodo 3370489); trained on MUSDB18-HQ (non-commercial terms) | Pretrained, not retrained |
| Transcription model | ADTOF `Frame_RNN`/`adtofAll`/fold 0, commit `b3968fb332f69b65ee07c089fc62f436503755db` | checkpoint data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779` (5,419,973 B); index `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f` (recorded in #85, not recomputed here) | CC BY-NC-SA 4.0 | none |

MDB audio, Open-Unmix weights and ADTOF checkpoints stay outside the
checkout. No audio or weight is committed.

### Licence acknowledgement

MDB Drums is CC BY-NC-SA 4.0 and ADTOF is CC BY-NC-SA 4.0; this is
non-commercial research under ADR-0001. Open-Unmix code and `umxhq` weights are
MIT but were trained on MUSDB18-HQ, whose terms are non-commercial; whether
those terms attach to the weights is unresolved. No redistribution of audio or
weights occurs.

## Parameters

- Open-Unmix: `umxhq`, 44,100 Hz, `n_fft=4096`, `n_hop=1024`, periodic Hann,
  `center=True`, `pad_mode="reflect"`, eval mode, CPU, `filterbank="torch"`.
- Baseline and gain variants: `targets=["drums"]`, `niter=0`.
- EM variants: `targets=["drums"]`, `wiener_win_len=300`; `wiener_niter1`
  uses `niter=1, residual=False`; `wiener_residual` uses
  `niter=0, residual=True`; `wiener_niter1_residual` uses
  `niter=1, residual=True`.
- Ratio-mask variants: `targets=["drums"]`, `niter=0`, mask power 1 or 2,
  applied per channel to the complex mixture STFT.
- Estimated drumless: `mono(mixture) - mono(Open-Unmix drums)` unless the
  variant uses the residual target.
- Reference drums: MDB `drum_only` stem; reference drumless:
  `mono(mixture) - mono(reference drums)`.
- ADTOF: published per-class thresholds, no retuning; GM classes BD 35, SD 38,
  TT 47, HH 42, CY+RD 49; ±50 ms greedy one-to-one matching; native and
  cymbal-collapsed views.

## Execution environment

- Central AI Workflow CI runner: Linux x86_64, 4 vCPU, CPU only.
- Python 3.14.4; separation venv: `torch 2.15.0+cpu`,
  `torchaudio 2.11.1+cpu`, `openunmix 1.3.0`, `numpy 2.5.5`,
  `soundfile 0.14.0`, `tqdm 4.70.1`, `drum-bench 0.1.0` (editable).
- ADTOF venv: `tensorflow 2.22.0`, `tf_keras 2.22.0`, `madmom 0.17.dev0`
  (pinned commit `27f032e`), `librosa 1.0.1`, `numpy 2.5.5`,
  `pandas 3.1.2`, `scikit-learn 1.10.0`, `soundfile 0.14.0`,
  `drum-bench 0.1.0`.
- ADTOF checkout at the pinned commit with its published checkpoint.

## Commands

`$BASE` is scratch space outside the checkout
(`/home/runner/work/_temp/os92-rev` for the rerun that produced this revision;
the earlier run used `/home/runner/work/_temp/os92`).

```bash
# Environment (separation)
python3 -m venv "$BASE/venv"
"$BASE/venv/bin/pip" install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.15.0+cpu torchaudio==2.11.1+cpu
"$BASE/venv/bin/pip" install numpy==2.5.5 soundfile==0.14.0 tqdm==4.70.1
"$BASE/venv/bin/pip" install --no-deps openunmix==1.3.0
"$BASE/venv/bin/pip" install -e benchmark

# Pinned MDB files (44 files, checksum-verified)
python3 research/separation-strategy/fetch_mdb_pinned.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$BASE/mdb"

# Baseline reproduction (#85 protocol)
TORCH_HOME="$BASE/torch-home" "$BASE/venv/bin/python" \
  research/separation-strategy/openunmix_mdb_quality.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$BASE/mdb" \
  --output "$BASE/baseline.json" --work-dir "$BASE/work-baseline" \
  --targets drums --niter 0

# Variants (split into bounded groups to respect the CI shell time cap).
# Group wall times in the rerun: 126.4 s, 105.5 s and 100.1 s including model load.
TORCH_HOME="$BASE/torch-home" "$BASE/venv/bin/python" \
  research/separation-strategy/openunmix_variant_search.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$BASE/mdb" \
  --output "$BASE/variants-a.json" \
  --variants baseline,mono_downmix,ratio_mask_p1,ratio_mask_p2
TORCH_HOME="$BASE/torch-home" "$BASE/venv/bin/python" \
  research/separation-strategy/openunmix_variant_search.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$BASE/mdb" \
  --output "$BASE/variants-b.json" \
  --variants drums_gain_1_1,drums_gain_1_2,wiener_residual
TORCH_HOME="$BASE/torch-home" "$BASE/venv/bin/python" \
  research/separation-strategy/openunmix_variant_search.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$BASE/mdb" \
  --output "$BASE/variants-c.json" \
  --variants wiener_niter1,wiener_niter1_residual

# Compact per-track log from the three group outputs (the group JSONs kept all
# per-track records; only this metric subset is committed):
"$BASE/venv/bin/python" - "$BASE" <<'PY'
import json, sys
from pathlib import Path
base = Path(sys.argv[1])
runs = {}
for group in "abc":
    data = json.loads((base / f"variants-{group}.json").read_text())
    for record in data["tracks"]:
        runs.setdefault(record["variant"], {})[record["track"]] = {
            "drums_si_sdr_db": round(record["separation"]["drums_si_sdr"], 4),
            "drumless_si_sdr_db": round(record["separation"]["drumless_si_sdr"], 4),
            "residual_drums_db": round(record["separation"]["residual_drums_db"], 4),
            "non_drum_damage_lsd_db": round(record["separation"]["non_drum_damage_lsd_db"], 4),
            "separation_seconds": round(record["separation_seconds"], 3),
        }
payload = {
    "schema_version": 1,
    "kind": "openunmix-mdb-variant-search-per-track",
    "date": "2026-12-15",
    "issue": "r0w4n/drum-converter#92",
    "note": (
        "Compact per-track metrics from the three bounded variant-search groups. "
        "Full run JSONs (with alignment auxiliaries) stayed in scratch; this file "
        "keeps the issue-required per-track spread."
    ),
    "dataset_commit": "b29e2d63c3a023506f4bf353c5b2e8a558eed135",
    "tracks_count": 11,
    "variants": runs,
}
Path("research/separation-strategy/logs/openunmix-mdb-variant-search-per-track.json").write_text(
    json.dumps(payload, indent=2, sort_keys=True) + "\n"
)
PY

# ADTOF environment (pinned)
git clone https://github.com/MZehren/ADTOF.git "$BASE/ADTOF"
git -C "$BASE/ADTOF" checkout b3968fb332f69b65ee07c089fc62f436503755db
python3 -m venv "$BASE/venv-adtof"
"$BASE/venv-adtof/bin/pip" install tensorflow==2.22.0 tf_keras==2.22.0 \
  librosa==1.0.1 numpy==2.5.5 pandas==3.1.2 scikit-learn==1.10.0 \
  matplotlib==3.11.2 pretty_midi==0.2.11.post0 mir_eval==0.8.2 \
  jellyfish==1.3.0 pyunpack==0.3 ffmpeg-python==0.2.0 \
  beautifulsoup4==4.15.0 soundfile==0.14.0 soxr pyyaml
"$BASE/venv-adtof/bin/pip" install "setuptools<81" "cython<4"
"$BASE/venv-adtof/bin/pip" install --no-build-isolation \
  "madmom @ git+https://github.com/CPJKU/madmom@27f032e8947204902c675e5e341a3faf5dc86dae"
"$BASE/venv-adtof/bin/pip" install -e benchmark

# Best-variant stem (gain 1.2): the cached baseline stem from
# $BASE/work-baseline/<track>/openunmix-drums.npy multiplied by 1.2.
# The original one-liner was not retained; this is the equivalent operation.
"$BASE/venv/bin/python" - "$BASE/work-baseline" "$BASE/stems-gain12" <<'PY'
import sys
from pathlib import Path
import numpy as np
source, destination = map(Path, sys.argv[1:])
for stem in source.glob("*/openunmix-drums.npy"):
    target = destination / stem.parent.name / stem.name
    target.parent.mkdir(parents=True, exist_ok=True)
    np.save(target, np.load(stem) * 1.2)
PY

# ADTOF scoring with the existing harness. The first batch command is retained:
PYTHONPATH="$BASE/ADTOF" TF_USE_LEGACY_KERAS=1 "$BASE/venv-adtof/bin/python" \
  research/separation-strategy/transcribe_mdb_views.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$BASE/mdb" \
  --stems-dir "$BASE/stems-gain12" \
  --adtof-python "$BASE/venv-adtof/bin/python" --adtof-root "$BASE/ADTOF" \
  --output "$BASE/adtof-gain12.json" --work-dir "$BASE/adtof-work-gain12" \
  --track MusicDelta_Hendrix --track MusicDelta_Punk \
  --track MusicDelta_Country1 --track MusicDelta_SpeedMetal
# The exact split of the remaining seven tracks into two further batches was
# not retained. Batching only respects the shell time cap, and the work
# directory caches each completed track, so the same scores are reproduced by
# one run without --track filters:
PYTHONPATH="$BASE/ADTOF" TF_USE_LEGACY_KERAS=1 "$BASE/venv-adtof/bin/python" \
  research/separation-strategy/transcribe_mdb_views.py \
  --manifest research/mdb-drums/output/mdb-manifest.json --root "$BASE/mdb" \
  --stems-dir "$BASE/stems-gain12" \
  --adtof-python "$BASE/venv-adtof/bin/python" --adtof-root "$BASE/ADTOF" \
  --output "$BASE/adtof-gain12-all.json" --work-dir "$BASE/adtof-work-gain12"
```

The `--track` filter added to `transcribe_mdb_views.py` only limits which
manifest tracks are processed; it does not change scoring. The ADTOF and total
wall runtimes were not retained in the earlier run, and the exact command that
combined the three batch outputs into the committed macro/pooled F1 was not
retained either; the committed numbers cannot be re-inspected from the summary
alone. The pooling convention itself is documented under Reproducibility.

## Reproducibility

- Seeds: none; Open-Unmix eval-mode inference and ADTOF inference are
  deterministic given the weights.
- Runs: one 11-track pass per separation variant (nine variants in three
  bounded groups, group wall times 126.4 s, 105.5 s and 100.1 s), and ADTOF on
  the gain-1.2 stem in three track batches. The ADTOF work directory cached
  each completed track.
- Aggregation: per-track metrics, then an arithmetic mean across tracks. The
  committed aggregate values are the mean of the committed per-track values
  (maximum difference 0.0005 dB, rounding only). ADTOF macro F1 is the
  per-track mean; pooled values sum per-instrument
  true positives, false positives and misses across tracks and then average
  per-instrument F1 (the audited baseline helper convention, implemented in
  `_pooled_transcription` in `research/baseline/run_baseline.py`). The exact
  command that combined the three ADTOF batch outputs was not retained.
- Raw artefacts (audio, stems, JSON runs, weights, venvs) stay under `$BASE`
  outside the checkout. The compact aggregate, ADTOF table and per-track
  variant metrics are kept in
  [`research/separation-strategy/logs/openunmix-mdb-variant-search.json`](../../../research/separation-strategy/logs/openunmix-mdb-variant-search.json)
  and
  [`research/separation-strategy/logs/openunmix-mdb-variant-search-per-track.json`](../../../research/separation-strategy/logs/openunmix-mdb-variant-search-per-track.json).
- Known nondeterminism: CPU timings vary with the runner; floating-point
  reductions may differ slightly across hardware.

## Metrics

Unchanged `drum_bench.metrics` definitions: SI-SDR for drums and drumless,
residual drum energy in dB (projection of the drumless estimate onto the true
drums; more negative is better), symmetric log-spectral distance in dB (lower
is better), and ADTOF ±50 ms per-instrument matching with macro F1 and pooled
counts. No metric definition, threshold or gate was changed.

## Results

### Variant aggregate (mean of 11 tracks)

| Variant | Drums SI-SDR (dB) | Drumless SI-SDR (dB) | Residual drums (dB) | Non-drum LSD (dB) | Separation (s) |
| --- | --- | --- | --- | --- | --- |
| `baseline` | -8.515 | 5.005 | -16.520 | 10.368 | 15.8 |
| `mono_downmix` | -8.518 | 5.008 | -16.691 | 10.406 | 15.7 |
| `wiener_niter1` (H1) | **-12.867** | **-0.760** | -44.328 | **19.861** | 25.4 |
| `wiener_residual` (H3) | -8.515 | 5.005 | -16.520 | 10.368 | 20.1 |
| `wiener_niter1_residual` (H1+H3) | -8.197 | 5.076 | -17.065 | **26.109** | 38.4 |
| `ratio_mask_p1` | -8.515 | 5.005 | -16.520 | 10.368 | 12.7 |
| `ratio_mask_p2` | -8.587 | 5.097 | -14.055 | **8.214** | 12.6 |
| `drums_gain_1_1` | -8.515 | 4.082 | -20.340 | 11.232 | 15.7 |
| `drums_gain_1_2` | -8.515 | 3.112 | -22.151 | 11.696 | 16.3 |
| Demucs `htdemucs` (recorded) | -7.40 | 5.64 | -22.91 | 12.99 | browser baseline |

Bold marks a material regression (H1: drums, drumless and LSD; joint: LSD) or,
for `ratio_mask_p2`, the LSD improvement that comes with a worse residual. The
H1 residual is the most negative value in the table but is not an improvement
to adopt: it comes with a 4.35 dB worse drums SI-SDR and a 5.77 dB worse
drumless SI-SDR.

- `ratio_mask_p1` is numerically identical to `baseline`, confirming that the
  mask implementation is the same reconstruction for one target; it is not a
  distinct hypothesis result.
- H3 (`wiener_residual`): forming drumless from the residual target with zero
  EM iterations is numerically identical to the baseline on every track (max
  per-track difference: 0.000005 dB residual, 0.000002 dB drumless SI-SDR,
  0.0009 dB LSD, a floating-point artefact). **Not supported as an independent
  cause**: the residual-target choice alone changes nothing.
- H1 (`wiener_niter1`): one EM iteration on the drums target alone lowers
  residual from -16.52 to -44.33 dB (27.81 dB) but costs 4.35 dB drums SI-SDR,
  5.77 dB drumless SI-SDR and 9.49 dB LSD. **Rejected**: the residual win is
  bought by a badly damaged drums estimate, which confirms that residual drums
  alone is gameable.
- H1+H3 joint (`wiener_niter1_residual`): residual improves 0.55 dB and drums
  0.32 dB, but LSD rises from 10.37 to 26.11 dB (+15.74). **Rejected**. Since
  H3 alone is an identity, the LSD damage is attributable to the EM iteration,
  not to residual-target formation. The LSD is 0.04 dB from the earlier run's
  26.15 dB, a floating-point/threading difference on otherwise identical
  aggregates.
- H2: mask sharpening (power 2) improved LSD by 2.15 dB but worsened residual
  by 2.46 dB. **Rejected** as a residual fix; it is a damage/LSD trade.
- H4: fixed gains reduce residual monotonically (3.82 dB at 1.1, 5.63 dB at
  1.2) while drums SI-SDR is unchanged (SI-SDR is scale invariant) but drumless
  SI-SDR falls (0.92 dB and 1.89 dB) and LSD rises (0.86 dB and 1.33 dB).
  **Partially supported**, with a real trade-off; gain 1.2 nearly reaches the
  Demucs residual while remaining 2.53 dB behind on drumless SI-SDR.
- H5: mono downmix changes residual by only -0.17 dB and leaves the other
  metrics within 0.04 dB. **Not supported** as the explanation of the gap.
  The reference-drumless projection is a separate diagnostic: its 11-track
  mean is -9.09 dB (range -28.74 dB on SwingJazz to +6.74 dB on Country1), so
  the close-miked stem does not match the mixture's drum component on many
  tracks and the reference itself is not drum-free under this projection.
  Positive values mean the true drumless signal still contains
  drum-correlated energy.

### ADTOF for the best variant (`drums_gain_1_2`)

The best variant is defined as the largest residual reduction with unchanged
drums SI-SDR. The mixture row reproduces the recorded mixture mean exactly
(0.6078), so the environment is unchanged.

| Track | Mixture | Baseline stem (#85) | Gain-1.2 stem | Delta |
| --- | --- | --- | --- | --- |
| MusicDelta_Hendrix | 0.9440 | 0.9697 | 0.9724 | +0.0027 |
| MusicDelta_Punk | 0.8198 | 0.8639 | 0.8628 | -0.0011 |
| MusicDelta_Country1 | 0.4022 | 0.5619 | 0.5619 | 0.0000 |
| MusicDelta_SpeedMetal | 0.9267 | 0.9009 | 0.8833 | -0.0176 |
| MusicDelta_Beatles | 0.5979 | 0.5953 | 0.5953 | 0.0000 |
| MusicDelta_Grunge | 0.8480 | 0.8959 | 0.8834 | -0.0126 |
| MusicDelta_LatinJazz | 0.4301 | 0.4339 | 0.4376 | +0.0037 |
| MusicDelta_Gospel | 0.7201 | 0.6854 | 0.6869 | +0.0015 |
| MusicDelta_SwingJazz | 0.4818 | 0.4608 | 0.4657 | +0.0049 |
| MusicDelta_ModalJazz | 0.2225 | 0.2260 | 0.2259 | 0.0000 |
| MusicDelta_FreeJazz | 0.2922 | 0.2731 | 0.2858 | +0.0127 |
| **Mean** | **0.6078** | **0.6243** | **0.6237** | **-0.0005** |

Pooled per-instrument macro F1: gain-1.2 native **0.5109** (baseline 0.5118)
and cymbal-collapsed **0.7460** (baseline 0.7464). The gain changes ADTOF
outputs slightly (the model is not exactly level invariant) but the aggregate
is flat within 0.001.

### Browser cost impact

No browser run was made in this task. The prior full-pipeline record measured
6.65 s/min, 184.8 MiB WASM and a 35.6 MB drums core for the drums-only
`niter=0` pipeline, within B1, B2 and B3b. Cost impact here is classified from
the operation change and the Python timing proxy:

| Variant | Added work | Cost impact | B3b implication |
| --- | --- | --- | --- |
| `baseline` | none (recorded protocol) | none | unchanged |
| `mono_downmix` | O(n) channel mean; model still receives two channels after preprocessing | negligible | unchanged |
| `wiener_niter1` | one EM/Wiener iteration over all frames on one target | 1.6x separation time (25.4 vs 15.8 s) | extrapolated ~10.7 s/min, under 30 s/min but **unmeasured** |
| `wiener_residual` | no EM; one extra target ISTFT | small (20.1 vs 15.8 s, runner variance) | unchanged to small, **unmeasured** |
| `wiener_niter1_residual` | one EM/Wiener iteration over all frames plus one extra source | 2.4x separation time (38.4 vs 15.8 s) | extrapolated ~16.2 s/min, under 30 s/min but **unmeasured** |
| `ratio_mask_p1` | per-bin divide and multiply (identity for one target) | negligible (12.7 vs 15.8 s, within noise) | unchanged |
| `ratio_mask_p2` | per-bin divide, square and multiply | negligible (12.6 vs 15.8 s, within noise) | unchanged |
| `drums_gain_1_1` / `_1_2` | one scalar multiply over the drum waveform | negligible | unchanged |

The extrapolation multiplies the Python separation-time ratio by the recorded
browser baseline of 6.65 s/min. It is a rough proxy only: the JS EM cost is not
the Python cost, and no browser measurement was made.

## Regressions

- No benchmark metric definition, threshold or gate was changed, and
  `benchmark/` was not modified.
- The baseline aggregate reproduces #85 exactly, and the ADTOF mixture mean
  reproduces 0.6078, so the comparison is not confounded by an environment
  change.
- `wiener_niter1` is a measured regression on drums SI-SDR (-4.35 dB),
  drumless SI-SDR (-5.77 dB) and non-drum LSD (+9.49 dB) despite a 27.81 dB
  residual reduction.
- `wiener_niter1_residual` is a measured regression on non-drum LSD
  (+15.74 dB), despite small gains on residual and drums SI-SDR.
- `ratio_mask_p2` is a measured regression on residual drums (+2.46 dB)
  despite its LSD improvement.
- The gain variants are measured regressions on drumless SI-SDR and LSD; they
  are residual wins, not free improvements.
- ADTOF stem macro F1 is flat (0.6237 versus 0.6243), so the gain does not
  recover the transcription benefit that Demucs shows.

## Measured and unmeasured results

**Measured:**

- Baseline reproduced exactly: drums SI-SDR -8.515 dB, drumless 5.005 dB,
  residual drums -16.520 dB, non-drum LSD 10.368 dB.
- Nine separation variants (including two identity checks) on all 11 tracks,
  each with drums/drumless SI-SDR, residual drums, LSD, a cost classification
  and committed per-track metrics. H1 and H3 are isolated by separate variants
  and the joint EM/residual variant is a combined check.
- H1 alone drives residual to -44.33 dB but costs 4.35 dB drums SI-SDR,
  5.77 dB drumless SI-SDR and 9.49 dB LSD.
- H3 alone is numerically identical to the baseline (residual-target formation
  with no EM iteration changes nothing).
- The joint EM/residual variant improves residual by 0.55 dB but destroys LSD
  (26.11 dB).
- Mask sharpening improves LSD by 2.15 dB but worsens residual by 2.46 dB.
- Fixed drums gains of 1.1 and 1.2 reduce residual by 3.82 and 5.63 dB with
  unchanged drums SI-SDR, at 0.92/1.89 dB drumless SI-SDR and 0.86/1.33 dB LSD
  cost.
- Mono downmix is within 0.17 dB on residual and 0.04 dB elsewhere.
- ADTOF for gain 1.2: macro F1 0.6237 (baseline stem 0.6243), pooled native
  0.5109 (0.5118), collapsed 0.7460 (0.7464).
- The reference drumless itself projects at -9.09 dB mean onto the true drums,
  showing that the residual metric is not a clean "drum-free" oracle.

**Negative / not measured:**

- No browser rerun; B2/B3b statements for the EM variants are extrapolations,
  not measurements.
- ADTOF was run only for the gain-1.2 variant, not for every variant.
- No velocity error: MDB has no velocity truth and ADTOF predicts none.
- ADTOF and total wall runtimes were not retained; only separation seconds are
  recorded. The exact ADTOF batch split and the command that combined the batch
  outputs into the committed pooled F1 were also not retained.
- The Open-Unmix drums weight checksum was recomputed this run (and matches
  #85); the ADTOF checkpoint checksums are cited from #85 and were not
  recomputed.
- Whether MDB overlaps Open-Unmix's MUSDB18 training material remains
  unverified.

## Limitations

- Eleven tracks from one dataset remain directional, not a population
  estimate.
- The MDB drum-only stem is close-miked and is not the drum component of the
  mixture; separation SI-SDR and residual drums partly measure production for
  every model. The reference-drumless projection confirms that this mismatch is
  large on several tracks.
- The residual metric rewards over-subtraction: a gain can lower it by making
  the drumless estimate anti-correlated with the true drums, which is a form of
  drum damage that drumless SI-SDR and LSD partly, but not fully, expose.
- The gain values were chosen and evaluated on the same 11 tracks; they are not
  a tuned or cross-validated result.
- Demucs stems were not regenerated; its numbers are the recorded baseline.
- No browser measurement was made; the EM cost extrapolates from Python timing
  and the prior browser baseline.
- CI CPU timings vary per runner; the rerun was faster in absolute seconds than
  the earlier run, so only ratios are comparable.
- The joint EM/residual LSD differs by 0.04 dB from the earlier run while every
  other aggregate reproduced exactly; that is within floating-point/threading
  variation and does not change any verdict.

## Adoption recommendation

**Keep Option D. Do not adopt a model or a variant.**

No tested variant is a clean improvement. The isolating run shows why the
residual gap is not a simple bug: residual-target formation alone is an
identity (H3), while the EM iteration (H1) can push residual to -44.33 dB only
by badly damaging the drums estimate, drumless SI-SDR and LSD. Mask sharpening
trades LSD for a worse residual. A fixed drums gain is the only change that
substantially reduces the largest gap while keeping drums SI-SDR, and gain 1.2
reaches -22.15 dB residual (within 0.76 dB of Demucs) with flat ADTOF F1, but it
costs 1.89 dB drumless SI-SDR and 1.33 dB LSD and is not a free win. Because the
residual metric rewards over-subtraction, it should not be optimised alone.

Continue with a named follow-up rather than adopting a gain: a bounded sweep
that selects the post-filter from a held-out criterion combining residual
drums, drumless SI-SDR and LSD, or a time-frequency post-filter that suppresses
only bins where the drum model is confident. Any product or model choice still
needs human approval.
