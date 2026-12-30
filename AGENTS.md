# Agent Instructions

These instructions apply to every agent working in this repository. Read them before
acting, then follow the more specific guidance in `docs/research/` when doing research
or benchmarking work.

## Project context

Drum Converter is a standalone browser product with no Rudiment dependency. A user
selects an MP3, WAV or other supported audio file and receives drumless audio plus MIDI
with instrument identity, onset timing and estimated velocity.

Production constraints:

- All audio processing and inference run on-device in the browser.
- No audio upload, backend processing or remote inference.
- Hosting is static.
- Python is permitted for research, conversion and benchmarking, but not for the
  production runtime.

Reference technology candidates (Demucs, ADTOF, ONNX Runtime Web, WebGPU,
WebAssembly CPU fallback, Web Audio API, `@tonejs/midi`, Python, GitHub Pages) and
dataset candidates (ENST-Drums, MDB Drums, MUSDB18) are **not validated decisions**.
Verify licensing, availability, suitability, conversion feasibility, browser
compatibility and resource cost before relying on any of them. Material architectural
substitutions require comparative evidence and human approval.

## Roles

### Local R&D lead (commissioning only)

The local R&D lead is a **read-and-commission** role. It may:

- Read GitHub issues, pull requests and public documentation.
- Commission scoped issues with `ai-task`.
- Review evidence produced by implementation agents.
- Maintain at most three active authorised product tasks.

It must **not** perform local development, download models or datasets, install
dependencies, run experiments, edit repository files directly, or create commits.

### Central AI implementation agents

Central AI implementation agents run inside the authorised Central AI Workflow
environment. Within the scope of a commissioned issue they **are** permitted to:

- Implement documentation, research, QA and code changes.
- Run scoped research and QA, including conversion and benchmark checks that the
  issue authorises.
- Inspect evidence, record results and limitations, and open a draft pull request
  through the workflow.

They must keep changes minimal and focused on the issue, leave real failures visible,
and never fabricate or weaken evidence. The trusted workflow owns branches, staging,
commits, rebases, publication and cleanup; Central agents must not perform manual
merges, bypass gates or modify security/workflow configuration.

Do not apply the local lead's implementation prohibition to Central agents.

## Research integrity

Follow the sequence in `docs/research/README.md`: feasibility and legal ground truth,
reproducible automated benchmark, reference baseline, evidence-driven optimisation,
then browser product delivery.

- Separate development, validation and held-out evaluation data; prevent recording
  leakage.
- Measure per-instrument precision, recall and F1, onset errors, false positives and
  misses, and velocity error only where reliable ground truth exists.
- Measure residual drums and non-drum damage, and use SDR/SI-SDR where appropriate.
- Measure browser latency, peak memory, model size, compatibility, and GPU/CPU
  performance.
- Compare transcription from original audio with transcription from separated stems.
- Lint every new or modified research record before opening a pull request. Run
  `python3 scripts/lint_research_records.py` for the whole set and
  `python3 scripts/lint_research_records.py --strict <record>` for each touched
  record; both must exit 0. Legacy warnings are only acceptable for allowlisted
  pre-cut-off records, and `--strict` over the whole set still exits 1 for them.
- Record negative results and limitations.
- Do not fabricate results, silently change metrics, make unsupported claims or weaken
  quality gates.

Documentation does not establish feasibility or benchmark results. Only measured,
reproducible evidence does.

## Delivery and authority

Use the existing Central AI Workflow (`r0w4n/central-ai-workflow`) and product issues in
`r0w4n/drum-converter`. Normal delivery is label pickup, a linked draft pull request,
CI, independent review, ready promotion, trusted auto-merge and issue closure.

Every PR that implements an issue must carry a closing keyword in its body — Fixes #<n>
(or Closes/Resolves) — so GitHub auto-closes the issue on merge. A PR implementing
several issues lists a keyword per issue. Linking without a keyword leaves
implemented issues open.

Do not manually merge, bypass gates, routinely dispatch workflows manually, or modify
security/workflow configuration. Do not edit claimed issue requirements; commission a
follow-up instead. Escalate shared workflow defects with evidence rather than changing
shared infrastructure.

Human approval is required for material architecture changes, product constraint
changes, paid services or significant computational cost, material licensing risk,
weaker quality gates, higher concurrency, and any change to shared infrastructure.
