# Research Decisions

This directory records durable research and architecture decisions for Drum
Converter. A decision record explains **why** a choice was made and what evidence
supported it; it does not replace an experiment record. See
[`../README.md`](../README.md) for the research process.

[ADR-0001](ADR-0001-noncommercial-distribution-policy.md) records an **accepted**
distribution policy; the other records are **proposed**. An accepted policy is
not an adoption: no model or dataset is adopted by any record here. Reference
candidates such as Demucs, ADTOF, ONNX Runtime Web, WebGPU, WebAssembly CPU
fallback, Web Audio API, `@tonejs/midi`, Python, GitHub Pages, ENST-Drums, MDB
Drums and MUSDB18 remain **unvalidated as choices** until a record with evidence
and approval says otherwise.

## When a decision record is required

Create one for choices that are expensive to reverse or that constrain future work:

- production architecture, runtime or hosting;
- model, dataset or library selection (including licence implications);
- product constraints such as on-device processing or supported input formats;
- metric definitions and quality gates;
- adopting a paid service or significant computational cost.

Material architecture changes, product constraint changes, paid services, material
licensing risks, weaker quality gates and higher concurrency require **human
approval**. Do not record a decision as accepted without that approval where it
applies.

## Process

1. Open or link an issue describing the question.
2. Gather comparative evidence (experiment records, licence reviews, feasibility
   notes). Alternatives must be compared, not merely listed.
3. Draft the record in this directory using the template below.
4. Review with the local R&D lead and, where required, a human approver.
5. Set the status. If rejected, keep the record and explain why.
6. Link the record from the issue and from any experiment it relies on.

## Status values

- **proposed** - under discussion, no authority yet.
- **accepted** - approved and in effect.
- **rejected** - considered and declined; rationale retained.
- **superseded** - replaced by a newer record (link it).
- **deprecated** - no longer recommended but not yet replaced.

## Record template

```markdown
# ADR-NNNN: <title>

- Status: proposed
- Date: YYYY-MM-DD
- Issue: <link>
- Supersedes / superseded by: <link or none>
- Approver: <role / human approval if required>

## Context

<The problem, constraints and forces. Include the product constraints
(on-device processing, static hosting, no upload) where relevant.>

## Decision

<The choice being made, stated precisely.>

## Alternatives considered

| Alternative | Evidence | Why not chosen |
| --- | --- | --- |
|  |  |  |

## Evidence

<Links to experiments, benchmarks, licence reviews or public documentation.
Distinguish measured evidence from expectations.>

## Consequences

- Positive:
- Negative:
- Follow-up work:
- Risks and mitigations:

## Approval

<Who approved, when, and for which of the cases requiring human approval
(architecture, product constraint, cost, licensing, quality gates, concurrency).>
```

## Index

| ID | Title | Status | Date | Summary (adopts nothing) |
| --- | --- | --- | --- | --- |
| [ADR-0001](ADR-0001-noncommercial-distribution-policy.md) | Non-commercial distribution policy for Drum Converter | accepted | 2026-12-14 | Free, non-commercial distribution; CC BY-NC use is conditional and no model or dataset is adopted. |
| [ADR-0002](ADR-0002-dataset-roles-and-split-policy.md) | Dataset roles and split policy for benchmark evaluation | proposed | 2026-12-14 | Proposes dataset roles and recording-level splits; no dataset is adopted and owner approval is pending. |
| [ADR-0003](ADR-0003-browser-runtime-and-delivery-architecture.md) | Browser runtime and delivery architecture | proposed | 2026-12-14 | Proposes a static, worker-based, WASM-first architecture with budgets; no model is adopted, WebGPU is experimental and owner approval is pending. |
| [ADR-0004](ADR-0004-separation-model-strategy.md) | Separation-model strategy | proposed | 2026-12-14 | Compares Demucs, Open-Unmix, a tiered combination and continued investigation; recommends a bounded experiment, adopts no model and requires owner approval. |
