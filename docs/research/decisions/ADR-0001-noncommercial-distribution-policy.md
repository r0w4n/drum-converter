# ADR-0001: Non-commercial distribution policy for Drum Converter

- Status: accepted
- Date: 2026-12-14
- Issue: [r0w4n/drum-converter#24](https://github.com/r0w4n/drum-converter/issues/24)
- Supersedes / superseded by: none
- Approver: Project owner (the owner is the approving human)

> This is a technical reading of published licence terms, not legal advice. It
> records an owner decision and its conditions; it does not establish that any
> particular use is legally compliant.

## Context

Drum Converter is a standalone browser product: audio is processed entirely
on-device, hosting is static, and no audio is uploaded. The product is intended
to output drumless audio and MIDI with instrument identity, onset timing and
estimated velocity.

The feasibility records found licensing to be a blocking uncertainty:

- ADTOF code and weights are CC BY-NC-SA 4.0 and its training data has no stated
  licence
  ([ADTOF feasibility record](../records/2026-12-13-adtof-transcription-onnx-feasibility.md)).
- Demucs code is MIT but its pretrained-weight terms are unstated and its
  training data includes MUSDB18-HQ, which is non-commercial
  ([Demucs feasibility record](../records/2026-12-13-demucs-onnx-browser-feasibility.md),
  [export rewrite record](../records/2026-12-13-demucs-onnx-export-rewrite.md)).
- The dataset survey found that the datasets with real acoustic drums,
  mixtures and per-hit ground truth (MDB Drums, ENST-Drums) are non-commercial
  or gated, while the permissively licensed datasets lack a real acoustic
  mixture or velocity truth
  ([dataset survey](../records/2026-12-13-drum-dataset-survey.md)).

The owner has therefore decided the product's intended distribution model. The
purpose of this record is to make that decision durable, state its conditions and
list what still needs legal review before release.

## Decision

The intended distribution of Drum Converter is a **free, non-commercial web
application**.

Subject to that intended distribution:

- **CC BY-NC material may be used while the product remains non-commercial.**
- The permission is **conditional**, not a general licence clearance. Any
  monetisation, advertising, commercial distribution or paid service requires a
  fresh licensing review **before** any NC-derived model or data is shipped.

This decision does not adopt any dataset or model. ADTOF, Demucs, MUSDB18, MDB
Drums, ENST-Drums, IDMT-SMT-Drums, E-GMD, Groove MIDI and Slakh2100 remain
unadopted candidates.

## Alternatives considered

| Alternative | Evidence | Why not chosen |
| --- | --- | --- |
| Permissive-only (CC BY 4.0, MIT, Apache-2.0) | Dataset survey: E-GMD, Groove MIDI, Slakh2100/BabySlakh are CC BY 4.0; Demucs code is MIT | Safest for a future commercial pivot, but excludes MDB Drums, ENST-Drums, MUSDB18 and the ADTOF weights, which are the only real-acoustic mixture and per-hit truth available. It would materially limit benchmark quality now. |
| NC for research only, never shipped | Feasibility records: ADTOF and Demucs redistribution terms are unresolved | Keeps research access but forbids shipping any NC-derived model, so the product would need a different, permissively licensed model. Not necessary if the product stays non-commercial. |
| NC shipped in a non-commercial product (chosen) | Owner decision 2026-12-14; CC BY-NC-SA 4.0 text: NC limits use to "not primarily intended for or directed towards commercial advantage or monetary compensation" | Permits the best available research material in a free product, at the cost of share-alike, attribution and legal uncertainty, and blocks monetisation without re-review. |
| Commercial licensing path | MUSDB18 terms require express permission for commercial use; ADTOF/Demucs weights unresolved | Not applicable while the product is non-commercial. Must be revisited on any commercial pivot. |

## Evidence

- [`research/licensing/licence-obligations.md`](../../../research/licensing/licence-obligations.md)
  and [`licence-obligations.yaml`](../../../research/licensing/licence-obligations.yaml):
  the per-candidate obligations matrix, the CC BY-NC-SA 4.0 question analysis and
  the permissive-alternative assessment.
- [Dataset survey record](../records/2026-12-13-drum-dataset-survey.md) and
  [`research/datasets/catalogue.yaml`](../../../research/datasets/catalogue.yaml).
- [ADTOF feasibility record](../records/2026-12-13-adtof-transcription-onnx-feasibility.md).
- [Demucs feasibility record](../records/2026-12-13-demucs-onnx-browser-feasibility.md)
  and [export rewrite record](../records/2026-12-13-demucs-onnx-export-rewrite.md).
- Primary licence texts: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode),
  [ADTOF repository](https://github.com/MZehren/ADTOF),
  [Demucs repository](https://github.com/facebookresearch/demucs),
  [MUSDB18](https://zenodo.org/records/1117372).

This is documentary and desk-research evidence only. No model or dataset was
downloaded, converted or benchmarked for this decision.

## Consequences

- Positive:
  - Research can use the best real-acoustic drum truth (MDB Drums, ENST after a
    signed agreement) and the existing ADTOF/Demucs feasibility work while the
    product is free.
  - The product can be delivered without a paid service or backend, consistent
    with the static-hosting and on-device constraints.
  - The decision is explicit, so a later monetisation proposal is a documented
    re-review rather than an accidental licence breach.
- Negative:
  - NC material carries attribution and share-alike obligations, and the
    share-alike scope for converted weights and model outputs is unresolved.
  - Several weights and training-data terms are unknown, so NC permission does
    not by itself make redistribution lawful.
  - A commercial pivot becomes materially harder: NC-derived models and data
    would have to be dropped or separately licensed.
- Follow-up work:
  - Obtain legal review of the questions marked counsel-required in the
    licensing matrix before shipping any NC-derived artifact.
  - Resolve MUSDB18 access (the SigSep page says request-required; Zenodo shows
    open download) before using it.
  - Obtain and review the ENST-Drums contract before requesting access.
  - Re-run this review if advertising, payment, sponsorship, a paid tier or any
    commercial distribution is proposed.
- Risks and mitigations:
  - *Risk:* treating "free" as automatically non-commercial. *Mitigation:* the
    `NonCommercial` definition is about purpose and monetary compensation, and
    any revenue mechanism triggers re-review.
  - *Risk:* shipping NC-derived ONNX weights or MIDI without share-alike
    compliance. *Mitigation:* keep NC-derived artifacts out of release builds
    until counsel resolves the adaptation question.
  - *Risk:* training-data rights (ADTOF, Demucs, Omnizart) are not covered by the
    code/weight licence. *Mitigation:* record them as blocking and do not
    redistribute training data.

## Conditions and review triggers

Conditions that hold while this decision is in effect:

1. Distribution is free of charge and has no advertising, sponsorship,
   subscription, paid tier or other monetary compensation tied to the product.
2. NC-derived material is attributed, and any shared adaptation carries a
   CC BY-NC-SA-compatible licence if share-alike applies.
3. NC-derived weights or outputs are not redistributed until the
   share-alike/adaptation questions are resolved or accepted by counsel.
4. No dataset or model is treated as adopted merely because it is listed here.

Review is **required** before any of the following:

- enabling advertising, donations tied to the product, sponsorship, a paid tier
  or any commercial distribution;
- shipping a converted/quantised model derived from NC weights;
- shipping model outputs (MIDI or drumless audio) derived from NC models or data
  as a product feature;
- redistributing MUSDB18, ENST-Drums, IDMT-SMT-Drums or ADTOF training data;
- accepting a dataset or model whose licence is unknown, as unknown terms are not
  permission.

## Approval

Approved by the project owner on 2026-12-14 as a product-constraint and
licensing decision. Under `AGENTS.md` and
[`docs/research/decisions/README.md`](README.md), material licensing risks and
product-constraint changes require human approval; the owner is that human.

The approval covers the **non-commercial distribution policy only**. It does not
approve the redistribution of any specific model or dataset, and it is not legal
clearance. The unresolved legal questions are listed in
[`research/licensing/licence-obligations.md`](../../../research/licensing/licence-obligations.md).
