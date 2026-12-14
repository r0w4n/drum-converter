# ADR-0002: Dataset roles and split policy for benchmark evaluation

- Status: proposed
- Date: 2026-12-14
- Issue: [r0w4n/drum-converter#43](https://github.com/r0w4n/drum-converter/issues/43)
- Supersedes / superseded by: none
- Approver: Project owner (required before dataset roles become commitments)

> This record proposes roles for evaluation data. It does **not** adopt any
> dataset. The manifests it relies on are metadata-only pins; see the
> [manifest record](../records/2026-12-14-benchmark-manifests-and-split-policy.md).

## Context

The dataset survey established which drum datasets are legally usable and what
truth they carry, but no split manifests were committed. Each experiment
rebuilt a small subset ad hoc, so results were not comparable and held-out data
could leak into development. The benchmark already supports manifest
validation, recording-level split checks and a held-out lock, and
[`ADR-0001`](ADR-0001-noncommercial-distribution-policy.md) permits CC BY-NC
research while the product is free and non-commercial.

Committed manifests now exist for BabySlakh (CC BY 4.0), Groove MIDI
(CC BY 4.0) and the MDB Drums MIREX 2017 test split (CC BY-NC-SA 4.0). The
remaining question is which dataset plays which role, and which roles need
human approval.

## Decision

Adopt the following **proposed** role matrix. It becomes effective only after
the project owner approves it.

| Dataset | Proposed role | Metrics | Why |
| --- | --- | --- | --- |
| BabySlakh | Development and validation for separation and synthetic transcription; a held-out slice stays locked | SI-SDR per stem, residual drums, non-drum damage, mixture vs stem transcription | CC BY 4.0, mixture plus stems plus aligned MIDI, CI-feasible; synthesized, not acoustic |
| Groove MIDI | Development and validation for symbolic transcription and velocity; the official test split is held-out and locked | Per-instrument P/R/F1, support, onset errors, velocity MAE labelled `midi-derived` | CC BY 4.0, full GM percussion with velocity and hi-hat articulations; electronic drum-only audio |
| MDB Drums MIREX test | Held-out real-acoustic transcription only | Per-instrument P/R/F1, macro F1, onset median/p95, false positives and misses; velocity unavailable | Only committed real acoustic mixture with per-hit instrument truth; CC BY-NC-SA under ADR-0001; small |
| E-GMD | Not adopted; if added, must reuse Groove MIDI's split per shared performance | As Groove MIDI | Same performances as Groove MIDI, so it is not independent evidence |
| MUSDB18 | Not adopted; separation held-out only if access and licence are resolved | Separation metrics only | Access is contradictory and the licence is non-commercial; no drum truth |
| ENST-Drums | Not adopted | Transcription/separation after lawful access | Gated by a signed research agreement |

Split policy:

- development for iteration, validation for model and parameter selection,
  held-out for final reporting only;
- one split per recording, with the recording unit documented per dataset;
- held-out access requires both `--allow-heldout` and a recorded reason;
- related datasets (Groove MIDI/E-GMD; MedleyDB/MDB Drums/MUSDB18) must share a
  split, and cross-dataset divergence is a leakage review, not a warning to
  ignore.

## Alternatives considered

| Alternative | Evidence | Why not chosen |
| --- | --- | --- |
| Adopt everything the survey shortlisted | Survey and catalogue | MUSDB18 access is unresolved, ENST is gated, and no dataset has acoustic velocity truth; adoption would overstate the evidence |
| Permissive-only evaluation (BabySlakh and Groove MIDI) | Catalogue; manifest record | Avoids NC terms but drops the only real acoustic mixture with per-hit truth (MDB Drums), leaving no acoustic validation |
| Use the MDB Drums test split for validation instead of held-out | Existing baseline records used it for validation | It is the official test split and would lose its held-out value; earlier tuning on it is a reason to lock it now, not to reuse it |
| Treat E-GMD as independent from Groove MIDI | Survey and catalogue | E-GMD re-records the same GMD performances; independent splits would leak |
| Use the whole MDB Drums repository | Catalogue | Only the MIREX test split is needed for held-out evaluation; the rest is training material outside this task |

## Evidence

- [Manifest record and checksum verification](../records/2026-12-14-benchmark-manifests-and-split-policy.md).
- [Dataset survey](../records/2026-12-13-drum-dataset-survey.md) and [`research/datasets/catalogue.yaml`](../../../research/datasets/catalogue.yaml).
- [Ground-truth taxonomy](../records/2026-12-14-ground-truth-taxonomy.md) and [`research/datasets/instrument-taxonomy.yaml`](../../../research/datasets/instrument-taxonomy.yaml).
- [Benchmark framework](../records/2026-12-13-drum-benchmark-framework.md) and [`benchmark/README.md`](../../../benchmark/README.md).
- [ADR-0001](ADR-0001-noncommercial-distribution-policy.md).
- `benchmark/manifests/*.manifest.json` and `benchmark/tests/test_committed_manifests.py`.

This is documentary and metadata evidence. No model was run and no accuracy
result is claimed.

## Consequences

- Positive:
  - Evaluation cells stop rebuilding ad hoc subsets: the same pinned tracks and
    splits are used by every run.
  - Held-out data is locked before tuning, which makes later reports honest.
  - Related datasets have an explicit inheritance rule, so E-GMD or MUSDB18
    cannot silently introduce leakage.
- Negative:
  - The real-acoustic sample is small (11 tracks, no velocity) and MDB Drums is
    non-commercial, so acoustic conclusions stay limited.
  - Groove MIDI and BabySlakh are drum-only electronic or synthesized material,
    not the product's acoustic mixtures.
  - Using MDB Drums held-out means it cannot also serve as a validation set.
- Follow-up work:
  - Resolve MUSDB18 access and complete the MedleyDB/MUSDB18 name-level overlap
    audit.
  - Add E-GMD only with the Groove MIDI split inherited.
  - Review the ENST-Drums contract if the project ever seeks access.
  - Adopt or revise the internal instrument taxonomy before per-instrument
    scores are compared across datasets.
- Risks and mitigations:
  - *Risk:* treating proposed roles as adoption. *Mitigation:* this record stays
    `proposed` and no dataset is marked adopted.
  - *Risk:* tuning on MDB Drums because it was used before. *Mitigation:* it is
    held-out and locked; any access needs a recorded reason.
  - *Risk:* mixing Groove MIDI and E-GMD splits. *Mitigation:* the validation
    test encodes the ancestry group and flags cross-dataset divergence.

## Approval

This record is **proposed**. It requires human approval from the project owner
for dataset role adoption, the held-out policy, and use of the CC BY-NC-SA
MDB Drums data under ADR-0001. No approval has been recorded yet.
