# Benchmark Methodology (Provisional)

> **Status: provisional.** This protocol is an initial proposal. It must be revised
> once datasets, licences and feasibility are established. No benchmark has been run
> and no result is claimed here.

## Purpose

Define a reproducible, comparable evaluation of drum separation and MIDI
transcription so that optimisation is measured against a stable baseline rather than
anecdote. See [`README.md`](README.md) for phase dependencies.

## Scope

Evaluate, separately and as a combined pipeline:

1. Drum separation (mixture to drumless audio, optionally per-stem).
2. Transcription (audio or stems to instrument identity, onset time and velocity).
3. Browser delivery (the validated pipeline running on-device).

Always report transcription from **original audio** alongside transcription from
**separated stems**. A pipeline that looks better only after separation must show that
comparison explicitly.

## Evaluation data

- Use development data for iteration, validation data for model/parameter selection,
  and a held-out test set touched only for final reporting.
- Split by recording. Never place clips from the same recording in more than one
  split; document the split files so leakage can be audited.
- Record dataset name, version, checksum, licence, source URL and preprocessing.
- Report per-instrument support counts so rare instruments are not hidden by averages.
- Do not use held-out data to tune thresholds, prompts or model choice.

## Ground truth and feasibility

Before benchmarking, confirm that each dataset's annotations cover the instruments,
onsets and velocities being scored, and that its licence permits this use. Where
velocity ground truth is unreliable or absent, do not report velocity error as if it
were measured; say that it is unavailable.

## Metrics

Report at minimum, with definitions and units:

- **Transcription:** per-instrument precision, recall and F1; onset timing error
  (median and tail); false positives and misses; velocity error only where reliable
  ground truth exists.
- **Separation:** SDR/SI-SDR where appropriate, residual drum energy in the drumless
  output, and non-drum damage (e.g. melodic/spectral artifacts introduced by removal).
- **Browser delivery:** end-to-end latency, peak memory, model size, supported
  browsers and devices, and GPU versus CPU performance.
- **Combined:** the metrics above for the full user flow, not only isolated stages.

State the matching tolerance for onsets and the instrument mapping before running.
Changing a metric, tolerance or mapping is a protocol change and must be recorded as
such, never applied silently.

## Procedure

1. Pin dataset versions, model versions, code commit, dependency versions and random
   seeds.
2. Record the exact command, hardware, operating system, browser version and runtime
   (CPU/GPU/WASM) for every run.
3. Warm up browser timings, then take repeated measurements and report the median and
   spread.
4. Run the baseline unmodified before any optimisation.
5. Change one variable at a time. Keep the benchmark and gates fixed.
6. Save raw outputs and logs alongside the summary so results can be reproduced.
7. Report failures and negative results, not only the best run.

## Gates and adoption

A change is adoptable only if it improves the agreed primary metric without an
unacceptable regression in any guard metric (residual drums, non-drum damage,
latency, memory or compatibility). Do not weaken a gate to make a change pass.

## Reporting template

Use [`experiment-template.md`](experiment-template.md) for each run. Include:

- hypothesis and expected effect;
- baseline and change;
- dataset/model versions and parameters;
- execution environment and commands;
- reproducibility notes and seeds;
- metrics with definitions and uncertainty;
- regressions and failure cases;
- results and limitations;
- adoption recommendation.

## Open questions (to resolve before a full benchmark)

- Which datasets are licensed and usable, and do their annotations match our target
  instruments and velocity scale?
- Which instrument taxonomy and onset tolerance are appropriate?
- How should separated-stem transcription be scored against original-audio
  transcription?
- What browser/device matrix is representative? This protocol will be revised when
  these questions have evidence-backed answers.
