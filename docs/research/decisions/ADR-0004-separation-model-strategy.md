# ADR-0004: Separation-model strategy for Drum Converter

- Status: proposed
- Date: 2026-12-14
- Issue: [r0w4n/drum-converter#70](https://github.com/r0w4n/drum-converter/issues/70)
- Supersedes / superseded by: none
- Approver: Project owner (required before this strategy is accepted)

> This record **proposes** a separation-model strategy. It is not accepted, it
> **adopts no model**, and it changes no product code or UI. Every number is
> linked to the record that measured or estimated it; measured, inferred and
> unmeasured values are labelled. Metrics from different datasets or clips are
> never compared without saying so. No inference, training or dataset download
> was performed for this task.

## Context

Drum Converter is a standalone browser product: the user selects an audio file
and receives drumless audio plus MIDI with instrument identity, onset timing and
estimated velocity. The product constraints are fixed by
[`AGENTS.md`](../../../AGENTS.md) and the [research README](../README.md): all
audio processing and inference run **on-device in the browser**, there is **no
audio upload, backend processing or remote inference**, and hosting is
**static**.

Separation is the remaining architectural uncertainty. The project has now
measured two separator families in the browser and on real acoustic material:

- **Demucs `htdemucs`** - the best-scoring separator measured here, but very
  heavy: a 171 MB four-stem ONNX graph, ~19 s single-thread WASM inference for a
  3 s clip and ~2.7 GB of WASM memory
  ([cost reduction](../records/2026-12-14-demucs-browser-cost-reduction.md),
  [export rewrite](../records/2026-12-13-demucs-onnx-export-rewrite.md)).
- **Open-Unmix `umxhq`** - far smaller and faster in the browser (35.6 MB drums
  core, 88 ms, 134 MB), but lower drum-separation quality
  ([separation alternatives](../records/2026-12-14-separation-alternatives-browser-viability.md)).

A third candidate family was assessed and no clearly better permissive
alternative was found: Spleeter and MDX-Net were rejected before running because
their weight and training-data terms are unknown, which is blocking, not
permission ([separation alternatives](../records/2026-12-14-separation-alternatives-browser-viability.md)).

Two adjacent decisions constrain this one:

- [ADR-0001](ADR-0001-noncommercial-distribution-policy.md) (accepted) sets a
  free, non-commercial distribution policy under which CC BY-NC material may be
  used conditionally. It adopts no model or dataset and is not legal clearance.
- [ADR-0003](ADR-0003-browser-runtime-and-delivery-architecture.md) (proposed)
  sets proposed performance budgets B1-B6 for a static, worker-based,
  WASM-first browser architecture. It also adopts no model.

The purpose of this record is to make the separation trade-off explicit, apply
the ADR-0003 budgets as criteria, and write down exactly what evidence is
missing before a separator is chosen - rather than drifting toward whichever
model a demo happens to use.

## Decision

**Recommendation: Option D - continue investigating before choosing a
separator, under a bounded experiment and explicit decision gates. No separator
is adopted.**

The evidence does not yet support picking a primary separator:

- Demucs has the better measured separation quality but exceeds the proposed
  browser size, memory and separation-time budgets by large margins
  ([ADR-0003](ADR-0003-browser-runtime-and-delivery-architecture.md) budget
  table), and its licence terms remain unresolved.
- Open-Unmix fits the budgets for its drums core model, but it scores worse on
  drums, residual drums and non-drum LSD, has only three-track real-acoustic
  evidence, and its full browser pipeline (STFT + Wiener filter + iSTFT) has not
  been measured.

Choosing either now would hide a known gap. The recommendation is therefore a
bounded experiment, not a deferral for its own sake:

> **Bounded experiment (the next separation task).** Run the **Open-Unmix
> drums-only full pipeline** (STFT + mask + iSTFT/Wiener, not just the LSTM
> graph) in `onnxruntime-web` WASM, on the **same 11 MDB Drums MIREX test
> tracks** used for the Demucs full-split run, and report browser load,
> inference, WASM memory, drums SI-SDR, drumless SI-SDR, residual drums,
> non-drum LSD and ADTOF macro F1 on the separated stem versus the mixture and
> versus the Demucs stem. In parallel, measure Demucs chunked long-song peak
> memory and separation time on a 3-5 min licensed clip. Both measurements are
> already named as open items 5 and 7 in
> [ADR-0003](ADR-0003-browser-runtime-and-delivery-architecture.md).

### What would change this recommendation

The decision moves off Option D only when one of these gates is met:

1. **Select Option B (Open-Unmix primary)** if the bounded experiment shows the
   full drums-only pipeline stays within B1, B2 and B3b, and its drums SI-SDR
   and stem-transcription macro F1 are within a tolerance the owner accepts
   relative to Demucs on the same 11 tracks.
2. **Select Option A (Demucs primary)** if chunked Demucs meets B2 and B3b on a
   long song (or the owner explicitly raises the separation budget), **and**
   legal review resolves the weight and training-data terms.
3. **Select Option C (tiered)** if the default-fast half passes gate 1 and the
   high-quality half passes gate 2; the tier boundary and download policy must
   then be approved separately.
4. **Keep Option D** if neither passes; the next record must name the missing
   evidence again rather than adopting the cheaper model by default.

## Alternatives considered

The four strategies required by the issue are compared below. Cost and quality
cells summarise the model-level evidence in [Evidence](#evidence); each is a
pointer, not a substitute for the record.

| Option | Strategy | Default model(s) | Browser size / cost | Drum-separation quality | Licence implications | Engineering complexity | Long-song behaviour | Why chosen / not chosen now |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | **Demucs primary** | Demucs `htdemucs` | 171.4 MB graph; 3.02 s load (1 thread); 19.41 s for a 3 s clip (1 thread), 9.98 s (4 threads); 2.71 GB WASM memory ([cost reduction](../records/2026-12-14-demucs-browser-cost-reduction.md)) | Best measured: drums SI-SDR 19.08 dB synthetic, -10.58 dB on 3 MDB tracks, -7.40 dB raw on 11 MDB tracks ([feasibility](../records/2026-12-13-demucs-onnx-browser-feasibility.md), [MDB 3-track](../records/2026-12-14-mdb-drums-separation-transcription-baseline.md), [MDB 11-track](../records/2026-12-14-mdb-drums-full-test-split-alignment-production.md)) | Code MIT; **weights unstated**; trained on MUSDB HQ + 800 songs (NC / undocumented) - blocking | Lower than C: one model, one graph, already exported | 2.7 GB already for 3 s; scaling unmeasured, but B2 is exceeded before scaling | **Not chosen now:** exceeds B1 (~3.4x), B2 (>2x desktop, >5x mobile) and B3b (>= 2.6x best case) per [ADR-0003](ADR-0003-browser-runtime-and-delivery-architecture.md); licence unresolved |
| B | **Open-Unmix primary** | Open-Unmix `umxhq` (four targets; drums core measured) | Drums core 35.6 MB; 0.914 s load; 87.8 ms for a 3 s clip; 134.5 MB WASM memory; four-target ~142.6 MB **inferred** ([separation alternatives](../records/2026-12-14-separation-alternatives-browser-viability.md)) | Lower: drums SI-SDR 12.06 dB synthetic, -12.22 dB on 3 MDB tracks; drumless 2.65 dB; residual -13.27 dB; LSD 9.73 dB (same record) | Code MIT; `umxhq` weights MIT (Zenodo 3370489); trained on MUSDB18-HQ (NC terms) - legal question whether they attach | Medium: four target models, plus STFT/Wiener/iSTFT must be implemented in JS (unmeasured) | Best of the model options: 134.5 MB and 1.76 s/min for the drums core, but excludes the JS DSP stages | **Not chosen now:** quality is worse on every drum metric and the full pipeline and 11-track evidence are missing; only 3 real-acoustic tracks measured |
| C | **Tiered: fast default + optional high quality** | Open-Unmix default, Demucs opt-in | Default as B; optional mode adds Demucs's 171.4 MB and 2.71 GB if cached/loaded | Default as B; optional mode as A | **Union of A and B** obligations, plus two models to attribute and possibly share-alike - widest licence surface | Highest: two model families, two pipelines, capability gating, two cache entries, two fallback paths | Default bounded like B; high-quality mode inherits A's memory risk | **Not chosen now:** it needs *both* halves to be viable, and the high-quality half currently fails B2/B3b; it compounds unresolved licensing |
| D | **Keep investigating** | none | none new | none new | No new redistribution; research use stays under ADR-0001 | Lowest now, but the decision is delayed | Unchanged (still unmeasured) | **Recommended:** evidence is insufficient; the bounded experiment above is the cheapest way to decide |

No option violates the browser-local constraint in principle - all inference
stays on-device - but Options A and C may fail the practical memory budget on
mobile and long songs.

## Criteria and their basis

Each criterion is derived from a product constraint or an existing proposed
budget, not from preference. The "role" column says how it is used.

| Criterion | Basis | Why it matters | Role in this decision |
| --- | --- | --- | --- |
| User-visible latency | [ADR-0003](ADR-0003-browser-runtime-and-delivery-architecture.md) B3b: separation <= 30 s/min (real-time factor <= 0.5) on desktop | A long pre-result wait makes a browser tool unusable; 5 min should finish in <= 2.5 min with progress | **Hard gate** for A/B/C; measured for model cores, full pipeline unmeasured |
| Peak memory | ADR-0003 B2: <= 1 GiB desktop, <= 512 MiB mobile | WASM memory can crash the tab; mobile is far tighter | **Hard gate**; Demucs 2.71 GB fails, Open-Unmix 134.5 MB passes |
| Initial download size | ADR-0003 B1: <= 50 MB for a first result | Constrained mobile connections and cache footprint | **Hard gate**; Demucs 171.4 MB fails; Open-Unmix drums core passes, four targets fail (inferred) |
| Cold / warm load | ADR-0003 B4a <= 5 s, B4b <= 1.5 s | Perceived startup on first and repeat visits | Soft gate; both models pass B4a, Demucs misses B4b |
| Parity with the reference | ADR-0003 B5: >= 40 dB SNR or float32 noise | A converted graph must compute the same model | Gate; both pass (Demucs 58.35 dB SI-SDR, Open-Unmix 126.17 dB) |
| Separation adequacy for transcription | Product requirement (MIDI with instrument identity/onset) and the measured mixture-vs-stem records | SI-SDR is not the product; what matters is whether the stem improves drum transcription | **Decisive quality criterion**; currently dataset-dependent |
| Separation quality (drums, drumless, residual, non-drum damage) | [benchmark methodology](../benchmark-methodology.md) and the metric definitions in the records | Directly measures how much drum signal is removed and how much non-drum audio is damaged | Comparative; used with the dataset caveats |
| Licence obligations | [ADR-0001](ADR-0001-noncommercial-distribution-policy.md) and weight/training-data terms in the records | A technically good model that cannot be distributed is not a product option | **Hard gate for shipping**; none resolves today |
| Engineering complexity | Product scope and ADR-0003's worker/export design | More models and pipelines mean more failure modes and maintenance | Tie-breaker; favours A < B < C |
| Long-song behaviour | ADR-0003 D6 and open measurement 5 | Chunking, overlap-add and memory caps must be proven, not assumed | Gate for production; **unmeasured for all options** |
| Maturity | Records' status fields | How much of the claim is measured versus planned | Informative; Demucs has more real-acoustic tracks, Open-Unmix has a cheaper core |

The browser budgets are *proposed product limits*, not accepted ones; changing
them is an owner approval item (see [Approval](#approval)).

## Evidence

All browser numbers below were measured in headless Chromium on the CPU-only CI
runner (Linux x86_64, 4 vCPU, 15 GiB RAM), not on user hardware. "WASM mem" is
`WebAssembly.Memory.buffer.byteLength` at checkpoints, not a true peak. The
quality metrics come from Python/PyTorch runs on CPU.

### 1. Cost in the browser

These compare a **four-stem Demucs graph** with an **Open-Unmix drums core
model** (one target, LSTM graph only). The scopes differ and the ratios are
qualified as such in the source record.

| Metric | Demucs `htdemucs` (4 stems) | Open-Unmix `umxhq` (drums core) | Source |
| --- | --- | --- | --- |
| ONNX size | 171,377,772 B | 35,637,614 B; ~142.6 MB for four targets (inferred) | [cost reduction](../records/2026-12-14-demucs-browser-cost-reduction.md), [separation alternatives](../records/2026-12-14-separation-alternatives-browser-viability.md) |
| WASM load, 1 thread | 3.02 +/- 0.16 s | 914.4 +/- 17.9 ms | same |
| WASM inference, 3 s input, 1 thread | 19.41 +/- 0.83 s | 87.8 +/- 0.4 ms | same |
| WASM inference, 4 threads | 9.98 +/- 0.07 s | not measured | [cost reduction](../records/2026-12-14-demucs-browser-cost-reduction.md) |
| WASM memory after run | 2.71 GB (1 thread), 2.70 GB (4 threads) | 134.5 MB | same |
| Parity | 58.24 dB SNR / 58.35 dB SI-SDR | 129.36 dB SNR / 126.17 dB SI-SDR | same |
| CPU separation, 4 threads | 3.604 s, 1038 MiB peak RSS (3 s clip) | 0.831 s, 551 MiB (3 s clip) | [feasibility](../records/2026-12-13-demucs-onnx-browser-feasibility.md), [separation alternatives](../records/2026-12-14-separation-alternatives-browser-viability.md) |

Precision reduction did not fix Demucs's cost: fp16 lost parity (3.11 dB
SI-SDR), int8 did not load in the browser, int4 was rejected, and constant
folding was a no-op ([cost reduction](../records/2026-12-14-demucs-browser-cost-reduction.md)).
WebGPU has never completed an adapter-backed session for either model, so GPU
acceleration is unvalidated for both
([cost reduction](../records/2026-12-14-demucs-browser-cost-reduction.md)).

### 2. Separation quality on the same real-acoustic tracks

The only common real-acoustic comparison is the **three MDB Drums tracks**
`MusicDelta_Hendrix`, `MusicDelta_Punk` and `MusicDelta_Country1`, scored with
the same metric code, the same manifest and the same reference definition
(`mixture - drum-only stem`). More negative residual drums is better; lower LSD
is better.

| Metric (mean of 3 MDB tracks) | Demucs `htdemucs` | Open-Unmix `umxhq` | Note |
| --- | --- | --- | --- |
| Drums SI-SDR | -10.58 dB | -12.22 dB | Open-Unmix 1.64 dB worse |
| Drumless SI-SDR | 2.52 dB | 2.65 dB | Open-Unmix 0.13 dB better |
| Residual drums | -19.01 dB | -13.27 dB | Open-Unmix 5.74 dB worse |
| Non-drum LSD | 9.36 dB | 9.73 dB | Open-Unmix 0.37 dB worse |
| Aligned drums SI-SDR (auxiliary) | -5.78 dB | -6.01 dB | cross-correlation view only |

Source: [separation alternatives](../records/2026-12-14-separation-alternatives-browser-viability.md)
(the Demucs values are read from the merged three-track baseline,
[MDB 3-track](../records/2026-12-14-mdb-drums-separation-transcription-baseline.md)).
These absolute values are depressed for both models because the MDB drum-only
stem is a close-miked stem that is not the exact drum component of the mix and is
misaligned by ~10.5 ms on two of three tracks; the comparison is still
like-for-like because both models consume the same reference. Three tracks are
not a population benchmark.

On the **shared 3 s synthetic clip** the gap is larger: drums SI-SDR 19.08 dB
(Demucs) versus 12.06 dB (Open-Unmix), drumless 14.62 versus 7.46 dB, residual
drums -48.44 versus -28.83 dB
([feasibility](../records/2026-12-13-demucs-onnx-browser-feasibility.md),
[separation alternatives](../records/2026-12-14-separation-alternatives-browser-viability.md)).
This is a different dataset and must not be averaged with the MDB values.

### 3. Demucs on the full 11-track MDB split - not comparable to Open-Unmix

| Metric (mean of 11 MDB tracks) | Demucs `htdemucs` |
| --- | --- |
| Drums SI-SDR, raw | -7.40 dB |
| Drums SI-SDR, aligned (auxiliary) | -1.19 dB |
| Drumless SI-SDR | 5.64 dB |
| Residual drums | -22.91 dB |
| Non-drum LSD | 12.99 dB |

Source: [MDB 11-track](../records/2026-12-14-mdb-drums-full-test-split-alignment-production.md).
**Open-Unmix has no 11-track run**, so these numbers cannot be placed beside the
three-track Open-Unmix row above. The 11-track record also withdrew some aligned
auxiliary values pending regeneration, so only the raw values and the
`_aligned_si_sdr` drums value are current.

### 4. Budget check against ADR-0003

| Budget | Target | Demucs | Open-Unmix (drums core) |
| --- | --- | --- | --- |
| B1 size | <= 50 MB | 171.4 MB - **gap** | 35.6 MB - **met**; four targets ~142.6 MB (inferred) - gap |
| B2 memory | <= 1 GiB desktop / 512 MiB mobile | 2.70-2.71 GB - **gap on both** | 134.5 MB - **met** |
| B3b separation time | <= 30 s/min | 380 s/min naive or ~146 s/min normalised (inferred); 4 threads halve it - **gap, >= 2.6x best case** | 1.76 s/min for the core - **met for the core**, but excludes STFT/Wiener/iSTFT |
| B4a cold load | <= 5 s | 3.02 s - met | 0.914 s - met |
| B4b warm load | <= 1.5 s | ~3.0 s - **gap** (warm path unvalidated) | 0.914 s - met (warm path unvalidated) |
| B5 parity | >= 40 dB SNR | 58.24 dB - met | 129.36 dB - met |
| B6 mobile | unvalidated | **unvalidated** | **unvalidated** |

The per-minute figures and the B-family targets are from
[ADR-0003](ADR-0003-browser-runtime-and-delivery-architecture.md); the underlying
cost measurements are from the records in section 1. The Open-Unmix "met" rows
cover only the LSTM graph - the JavaScript DSP around it is unmeasured, so they
are an optimistic bound.

### 5. Separation adequacy for transcription

The product cares about drum transcription, not SI-SDR alone, and the measured
direction is dataset-dependent:

| Dataset | ADTOF macro F1, mixture | ADTOF macro F1, Demucs stem | Direction |
| --- | --- | --- | --- |
| BabySlakh, 3 tracks | 0.2761 | 0.2535 | stem worse |
| MDB Drums, 3 tracks | 0.7220 | 0.8438 | stem better |
| MDB Drums, 11 tracks | 0.6078 | 0.6281 | stem marginally better; reverses on Beatles, Grunge and SpeedMetal |

Sources: [BabySlakh baseline](../records/2026-12-14-babyslakh-separation-transcription-baseline.md),
[MDB 3-track](../records/2026-12-14-mdb-drums-separation-transcription-baseline.md),
[MDB 11-track](../records/2026-12-14-mdb-drums-full-test-split-alignment-production.md).
On BabySlakh the drop was primarily an input-level artefact - the stem was
6.80 dB quieter, and RMS matching recovered about 71% of the gap - with residual
class-specific separation damage
([mixture-vs-stem diagnosis](../records/2026-12-14-mixture-vs-stem-transcription-diagnosis.md));
fixed RMS normalisation removes the mixture/stem ordering, and the crash loss is
not explained by the 16 kHz/44.1 kHz round trip
([normalised transcription](../records/2026-12-14-normalized-transcription-and-cymbal-loss-isolation.md)).
No equivalent transcription comparison exists for Open-Unmix, so its adequacy for
the product is unmeasured.

### 6. Measured, inferred and unmeasured

- **Measured:** every browser cost row; the synthetic and MDB quality rows; the
  transcription rows; parity.
- **Inferred (labelled):** the four-target Open-Unmix size (4 x a measured
  single-target file); the per-minute separation figures (from a 3 s measurement);
  Demucs's per-minute cost normalised by its 7.8 s internal segment.
- **Unmeasured:** the full Open-Unmix STFT/Wiener/iSTFT pipeline in the browser;
  Open-Unmix on the 11-track MDB split; Open-Unmix transcription; long-song
  separation for any model; true WASM peak; warm-cache load; WebGPU; Firefox,
  Safari, mobile and user hardware; velocity for any separator.

## Consequences

- **Positive**
  - The strategy is explicit: no separator is adopted by accident or by demo
    inertia, and the cheapest model is not chosen merely because it fits a budget.
  - The comparison applies the existing proposed budgets as criteria, so the
    quality-versus-cost trade-off is visible rather than implicit.
  - The bounded experiment closes the two measurements that most reduce risk
    (Open-Unmix full-pipeline cost/quality and Demucs long-song memory), reusing
    ADR-0003's open items 5 and 7.
  - All four strategies keep inference on-device; none proposes an upload or a
    backend.
- **Negative**
  - No separator is chosen, so product integration remains blocked behind this
    and the bounded experiment.
  - Open-Unmix has only three-track real-acoustic evidence and no transcription
    evidence, so Option B's quality case is weak today.
  - Demucs's memory and time mean Option A may never be viable on constrained
    devices, even after chunking.
  - The licence questions are untouched by any technical result.
- **Follow-up work**
  - Run the bounded experiment in [Decision](#decision).
  - Re-score separation against the summed multi-track drum STEMS, as
    recommended by the [MDB 11-track record](../records/2026-12-14-mdb-drums-full-test-split-alignment-production.md),
    so production differences are separated from model error.
  - Obtain legal review of Demucs weight terms and Open-Unmix's MUSDB-derived
    training-data terms before shipping either.
  - Revisit this ADR when a gate in [Decision](#decision) is met, or when
    WebGPU / mobile measurements change the budget picture.
- **Risks and mitigations**
  - *Risk:* the cheaper model is adopted by default and the product ships worse
    separation. *Mitigation:* the quality criterion requires a transcription
    comparison, not just a budget pass.
  - *Risk:* a budget is quietly relaxed to justify Demucs. *Mitigation:* B1-B6
    are owner-approval items; a measured gap is recorded, not redefined.
  - *Risk:* the tiered option doubles licensing exposure. *Mitigation:* it is
    gated on both halves being viable and on a separate download-policy approval.
  - *Risk:* Open-Unmix's optimistic core-only budget hides the JS DSP cost.
    *Mitigation:* the bounded experiment measures the full pipeline.

## Approval

This record is **proposed** and has no authority yet. Human approval from the
project owner is required for:

- **Any material model selection or substitution** (Option A, B or C) - required
  by [`AGENTS.md`](../../../AGENTS.md) and the
  [decision process](README.md); this ADR adopts none.
- **The separation memory and latency budget** - B2 and B3b are proposed product
  limits in [ADR-0003](ADR-0003-browser-runtime-and-delivery-architecture.md);
  accepting them, or raising them for separation, is an owner decision.
- **Licence acceptance** - using Demucs weights (unstated terms) or Open-Unmix's
  MUSDB18-HQ-derived weights, and any redistribution or share-alike obligation,
  under [ADR-0001](ADR-0001-noncommercial-distribution-policy.md).
- **A tiered architecture** (Option C), including which model is the default and
  what may be downloaded, if the gates ever favour it.

No approval has been recorded. Until one is, this ADR changes nothing: no model
is adopted, no budget is accepted, and no licence is cleared.
