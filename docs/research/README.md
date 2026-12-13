# Research

This directory holds the research process, protocols and records for Drum Converter.
It is documentation only: nothing here establishes that a model, dataset or browser
technology is feasible, licensed for use, or benchmarked. Treat every candidate and
every protocol as **provisional** until reproducible evidence says otherwise.

Repository-wide agent instructions live in [`AGENTS.md`](../../AGENTS.md).

## Product target

A standalone browser tool: the user selects an MP3, WAV or other supported audio file
and receives drumless audio and MIDI with instrument identity, onset timing and
estimated velocity. All production audio processing and inference must run on-device in
the browser, with no audio upload, backend processing or remote inference. Hosting is
static. Python is allowed for research, conversion and benchmarking, not production
runtime.

## Phase sequence and dependencies

Each phase depends on the evidence from the previous one. Do not skip a phase or
present a later phase as complete because a protocol exists.

1. **Feasibility and legal ground truth** - candidate datasets, models and libraries
   are identified, their licences and availability are verified, and the browser
   runtime constraints are understood. Output: a recorded assessment, not a claim of
   feasibility.
2. **Reproducible automated benchmark** - a deterministic evaluation harness with
   pinned versions, fixed splits and recorded commands. Depends on phase 1.
3. **Reference baseline** - run the unmodified reference system through the benchmark
   and record all metrics and failures. Depends on phase 2.
4. **Evidence-driven optimisation** - change one variable at a time against the
   baseline, keeping the benchmark and gates fixed. Depends on phase 3.
5. **Browser product delivery** - integrate the validated pipeline into the browser
   product with latency, memory and compatibility measurements. Depends on phase 4.

A phase may end in a documented negative result. Negative results and limitations are
first-class records and must not be discarded.

## Reference candidates (unvalidated)

- Separation: Demucs
- Transcription: ADTOF
- Browser inference: ONNX Runtime Web, WebGPU, WebAssembly CPU fallback
- Audio and MIDI: Web Audio API, `@tonejs/midi`
- Research and tooling: Python, GitHub Pages for static hosting
- Datasets: ENST-Drums, MDB Drums, MUSDB18

These are candidates for investigation, not decisions. See
[`decisions/README.md`](decisions/README.md) before treating any of them as chosen.

## Research integrity rules

- Sequence work as described above; do not optimise before a baseline exists.
- Keep development, validation and held-out evaluation data separate. Split by
  recording, not by clip, and check for recording leakage.
- Report per-instrument precision, recall and F1, onset errors, false positives and
  misses, and velocity error only where reliable ground truth exists.
- Report residual drums and non-drum damage, and SDR/SI-SDR where appropriate.
- Measure browser latency, peak memory, model size, compatibility, and GPU/CPU
  performance.
- Compare transcription from original audio with transcription from separated stems.
- Never fabricate results, silently change a metric definition, make unsupported
  claims, or weaken a gate to obtain a pass. Record limitations and negative results.

## Research records and index

Records use a dated, descriptive name (for example
`records/2026-01-01-musdb18-licence-review.md`) once a record exists. Until then, this
index lists only the process documents:

| Document | Purpose | Status |
| --- | --- | --- |
| [`benchmark-methodology.md`](benchmark-methodology.md) | Initial evaluation protocol | Provisional |
| [`experiment-template.md`](experiment-template.md) | Template for individual experiments | Provisional |
| [`decisions/README.md`](decisions/README.md) | Decision process and record template | Active process |

No benchmark, feasibility study or experiment record has been completed yet. The
absence of records is not evidence of success.

## Conducting authorised research

Central AI implementation agents authorised by an issue may implement and run scoped
research or QA in their workflow environment. The local R&D lead commissions and
reviews but does not implement. Every experiment should fill in
[`experiment-template.md`](experiment-template.md), link its raw artifacts, and state
its limitations honestly.
