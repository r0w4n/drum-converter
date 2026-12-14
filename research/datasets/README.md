# Dataset metadata catalogue

This directory holds **metadata only** for the drum datasets surveyed for Drum
Converter. No audio, archives or model weights belong here.

- `catalogue.yaml` is the machine-readable survey produced by
  [`docs/research/records/2026-12-13-drum-dataset-survey.md`](../../docs/research/records/2026-12-13-drum-dataset-survey.md).
- Every entry records its primary source URLs under `evidence`.
- Fields that could not be verified from a primary source are `unknown` and carry
  an `unknown_reason`; they are not estimates.
- Licences are recorded as published by the dataset owner. Nothing here is an
  adoption decision or legal advice.
- `instrument-taxonomy.yaml` is the proposed internal taxonomy and per-dataset
  instrument mappings.
- `build_benchmark_manifests.py` regenerates the committed metadata manifests in
  `benchmark/manifests/` from local dataset payloads. The manifests pin track
  IDs, file roles, SHA-256 checksums and development/validation/held-out splits;
  no payload is committed. See
  [`docs/research/records/2026-12-14-benchmark-manifests-and-split-policy.md`](../../docs/research/records/2026-12-14-benchmark-manifests-and-split-policy.md).

To re-verify a record, use the commands in the "Metadata verification commands"
section of the survey record.
