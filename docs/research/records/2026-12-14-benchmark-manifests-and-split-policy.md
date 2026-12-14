# Benchmark manifests, split policy and dataset diversity

- **Status:** complete (manifests pinned and payload-verified; no benchmark run)
- **Owner / issue:** r0w4n/drum-converter issue 43
- **Date:** 2026-12-14
- **Related decision:** [`ADR-0002`](../decisions/ADR-0002-dataset-roles-and-split-policy.md)
  (proposed; no dataset is adopted)
- **Machine-readable outputs:**
  [`benchmark/manifests/`](../../../benchmark/manifests),
  [`research/datasets/build_benchmark_manifests.py`](../../../research/datasets/build_benchmark_manifests.py)
  and [`benchmark/tests/test_committed_manifests.py`](../../../benchmark/tests/test_committed_manifests.py)

> This record pins metadata and verifies checksums against downloaded payloads.
> It reports no separation or transcription accuracy. Audio, MIDI and annotation
> payloads were kept outside the checkout and are not committed.

## Hypothesis

The dataset survey's legally usable drum data can be turned into durable,
checksum-pinned evaluation manifests with an explicit recording-level
development / validation / held-out policy, without committing payloads, and
the policy can be validated in CI from metadata alone.

**Outcome: supported for manifest durability and validation; not sufficient
for dataset adoption.** MUSDB18 access and ENST-Drums gating remain unresolved,
and no dataset supplies acoustic velocity truth.

## Datasets and pinned payloads

| Dataset | Pinned identity | Payload used | Archive / source checksum | Licence |
| --- | --- | --- | --- | --- |
| BabySlakh | Zenodo record 4603870, `16k-zenodo-4603870` | `babyslakh_16k.tar.gz`, 882,818,115 B | SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` (Zenodo MD5 `311096dc2bde7d61c97e930edbfc7f78`) | CC BY 4.0 |
| Groove MIDI | `v1.0.0-midionly` | `groove-v1.0.0-midionly.zip`, 3,260,318 B | SHA-256 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e` | CC BY 4.0 |
| MDB Drums | GitHub commit `b29e2d63c3a023506f4bf353c5b2e8a558eed135`, `github-b29e2d6` | 11 MIREX 2017 test tracks: mixture, drums, class and subclass annotations (162 MiB) | Per-file SHA-256 pins in the manifest; they independently match `research/mdb-drums/output/mdb-manifest.json` | CC BY-NC-SA 4.0 |

Only metadata and SHA-256 pins are committed. The MDB Drums payload is
non-commercial and is used as research under
[`ADR-0001`](../decisions/ADR-0001-noncommercial-distribution-policy.md); it is
not redistributed. The full MDB Drums repository (about 1.30 GiB) was **not**
downloaded in this task: exactly the MIREX test-split files listed in the
manifest were fetched from the pinned commit. BabySlakh and Groove MIDI were
downloaded in full.

## Manifest contents

| Manifest | Tracks | File roles per track | development | validation | held-out |
| --- | --- | --- | --- | --- | --- |
| `babyslakh.manifest.json` | 20 | `mixture`, `drums`, `midi` | 12 | 4 | 4 |
| `groove-midi.manifest.json` | 1150 | `midi` | 897 | 124 | 129 |
| `mdb-drums-test.manifest.json` | 11 | `mixture`, `drums`, `class_annotations`, `subclass_annotations` | 0 | 0 | 11 |

Every declared file has a `sha256:` pin. BabySlakh declares the archive download
and Groove MIDI declares the MIDI-only archive; MDB Drums is gated and declares
no download. Each BabySlakh track has exactly one drum source, recorded as
`drum_source_id`.

## Split policy

The policy is recording-level and is encoded in the builder, so it can be
regenerated and audited.

- **BabySlakh (no official split).** Track directories are sorted numerically
  and assigned by `index % 5`: three development, then validation, then
  held-out, repeating. For the pinned 20 tracks this is 12 / 4 / 4. `recording`
  is the Slakh track id. The policy is deterministic but is not hash-stable:
  inserting a track can reassign later tracks, so the pinned dataset version is
  part of the identity.
- **Groove MIDI (official split).** The official `train`, `validation` and
  `test` labels map to development, validation and held-out. `recording` is one
  MIDI performance, which is the unit the official split separates. The same
  drummer and session appear in more than one split by design; this is the
  published split, not an accidental recording overlap. It is still a
  limitation for claims of drummer independence.
- **MDB Drums (official test split).** Only the MIREX 2017 test tracks are
  included, and all are held-out. `recording` is the MedleyDB recording name
  (`MusicDelta_*`). Held-out access remains locked behind both `--allow-heldout`
  and a recorded reason.

## Leakage audit

| Relationship | Evidence | Status in this manifest set |
| --- | --- | --- |
| Groove MIDI / E-GMD share performances | E-GMD re-records GMD performances on 43 kits (survey; catalogue) | E-GMD is not committed. Policy: any E-GMD manifest must reuse the Groove MIDI split for the shared performance, never an independent split. The validation test encodes the ancestry group and flags a cross-dataset divergence. |
| MedleyDB / MDB Drums / MUSDB18 | MDB Drums is a 23-track MedleyDB subset; MUSDB18 contains 46 MedleyDB tracks (survey; catalogue) | MDB Drums test tracks are all held-out. MUSDB18 was not downloaded because access is unresolved, so a name-level overlap count against MUSDB18 could not be completed. Track names are MedleyDB recording names, so the audit is possible once MUSDB18 metadata is lawfully available. The validation test extends the ancestry group to include MDB Drums and flags cross-dataset split divergence. |
| Slakh2100 duplicate MIDI | The redux release documents duplicates across its original splits and ships an `omitted` directory | BabySlakh is a Slakh subset. This task pins BabySlakh only, uses one entry per track, and does not use Slakh's original splits. Cross-checking the Slakh2100 `omitted` list was not possible from the BabySlakh payload alone. |
| MUSDB18 stem bleed | Published errata (survey; catalogue) | MUSDB18 is not committed, so the errata cannot be applied here. |
| Groove MIDI / E-GMD drummer overlap | Official Groove split is performance-level | Documented above; it is a dataset-design limitation, not a manifest defect. |

Within the committed set there is no recording name in two splits and no
cross-dataset ancestry warning. The validation test proves that a deliberately
duplicated track and a recording placed in two splits are both rejected.

## Diversity and representativeness

| Dataset | Nature | Genres / styles | Tempo | Kits and recording conditions | Annotation density | Instrument coverage | Velocity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BabySlakh | Synthesized mixtures from Lakh MIDI; 16 kHz | Varied Lakh MIDI material; distribution not published | Embedded in MIDI; not published or verified here | Sample-library instrument patches, not acoustic drums | Aligned per-source MIDI; drum event count not re-measured here | MIDI drum notes; the drum-to-GM mapping is unverified (taxonomy record) | MIDI-derived only |
| Groove MIDI | Electronic Roland TD-11 drum performance; drum-only | 18 top-level styles and 76 style labels, e.g. rock 341, funk 160, jazz 101, latin 97, hiphop 95 | 50-290 BPM, median 110 | 10 drummers, 25 sessions, one electronic kit model | Full MIDI note events with velocity; the taxonomy record parsed all 1150 files and counted 133,078 hi-hat note events (42/46/44/22/26) | GM percussion including hi-hat closed/open/pedal, toms, crash and ride (taxonomy record) | MIDI-derived only |
| MDB Drums | Real acoustic MedleyDB recordings | Mixed MedleyDB styles (rock, jazz, latin, gospel, punk, metal and others indicated by track names) | Not published; beat annotations exist but tempo was not verified here | Real acoustic kits in varied rooms | 4,138 class onsets over 637.9 s of test audio, about 6.5 onsets/s | Kick (878), snare (1350), hi-hat (1036; CHH/OHH/PHH), toms (75), cymbals (735; crash/ride), other (64) | **None** |

Additional measured facts:

- Groove MIDI covers 13.582 h across 1150 performances; the official splits are
  10.808 h / 1.370 h / 1.405 h. Time signatures are overwhelmingly 4-4 (1138),
  with 6-8 (5), 3-4 (5), 5-4 (1) and 5-8 (1).
- MDB Drums test tracks total 637.9 s across 11 recordings. Class and subclass
  files have the same number of rows per track, with no velocity column.
- BabySlakh contains 20 tracks; the extracted 20-track payload is about 1.7 GiB,
  while the manifest pins only the mixture, drums and MIDI files.

## Explicit gaps

- **MUSDB18:** access is contradictory between the SigSep page and Zenodo, and
  the licence is non-commercial. It was not downloaded. It would add separation
  targets but no drum transcription truth.
- **ENST-Drums:** gated by a signed research agreement. Not downloaded and not
  represented in a manifest.
- **No acoustic velocity truth:** velocity exists only as MIDI input for Groove
  MIDI, E-GMD and Slakh/BabySlakh. MDB Drums has none. Velocity error must be
  labelled `midi-derived` and never presented as acoustic strike force.
- **No permissive real acoustic mixture with per-hit truth:** MDB Drums is
  non-commercial; ENST is gated; MUSDB18 has no per-hit truth.
- **Synthesized vs real:** BabySlakh is synthesized and Groove MIDI is
  electronic. Only MDB Drums is real acoustic drums in this set.
- **Small real-acoustic sample:** 11 MDB tracks, 10.6 minutes, a single
  annotation source and no velocity.
- **E-GMD and MUSDB18 are not manifested here:** E-GMD is related to Groove MIDI
  and MUSDB18 is related to MDB Drums/MedleyDB, so their future manifests must
  inherit these splits.
- **Hi-hat openness:** MDB uses CHH/OHH/PHH, Groove MIDI uses GM notes and CC4.
  The proposed internal taxonomy is not yet adopted by the benchmark.

## Recommended first stable evaluation matrix

| Evaluation cell | Dataset and split | Metrics |
| --- | --- | --- |
| Symbolic transcription plumbing | Groove MIDI development and validation | Per-instrument precision/recall/F1, support, macro F1, velocity MAE labelled `midi-derived` |
| Symbolic held-out report | Groove MIDI held-out (official test), locked | Same, reported once with a recorded reason |
| Real-acoustic transcription | MDB Drums held-out (MIREX test), locked | Per-instrument P/R/F1, macro F1, onset median/p95, false positives and misses; velocity unavailable |
| Separation | BabySlakh development and validation | SI-SDR per stem, residual drums, non-drum damage (SI-SDR and LSD) |
| Combined pipeline | BabySlakh development and validation | Mixture versus separated-stem transcription, plus separation guards |
| Browser delivery | `benchmark/browser` harness | Latency, memory, model size, WASM/WebGPU status |

Each cell must report per-instrument support. Held-out cells are reported once
and never used for tuning. Any E-GMD or MUSDB18 addition must reuse the related
dataset's split before it can enter the matrix.

## Exact commands

Payload acquisition ran in a scratch directory outside the checkout.

```bash
# BabySlakh (20 tracks)
curl -sSL -o babyslakh_16k.tar.gz \
  https://zenodo.org/api/records/4603870/files/babyslakh_16k.tar.gz/content
sha256sum babyslakh_16k.tar.gz
# 6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0
tar -xzf babyslakh_16k.tar.gz -C babyslakh

# Groove MIDI (MIDI-only archive)
curl -sSL -o groove-v1.0.0-midionly.zip \
  https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip
sha256sum groove-v1.0.0-midionly.zip
# 651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e
unzip -q groove-v1.0.0-midionly.zip -d groove

# MDB Drums: MIREX2017.md plus the 11 test tracks' 4 files each, at the pinned commit.
# URL pattern (spaces in "MDB Drums" are %20):
# https://raw.githubusercontent.com/CarlSouthall/MDBDrums/b29e2d63c3a023506f4bf353c5b2e8a558eed135/MDB%20Drums/<path>
# Tracks: Beatles Country1 FreeJazz Gospel Grunge Hendrix LatinJazz ModalJazz Punk SpeedMetal SwingJazz
```

```bash
# Build the manifests from the extracted payloads
python research/datasets/build_benchmark_manifests.py \
  --babyslakh-root /tmp/opencode/dc43/babyslakh/babyslakh_16k \
  --groove-root /tmp/opencode/dc43/groove/groove \
  --mdb-root /tmp/opencode/dc43/mdb \
  --output-dir benchmark/manifests

# Verify every pinned file against the payload (exit 0 each)
cd benchmark
python -m drum_bench validate-manifest --manifest manifests/babyslakh.manifest.json \
  --root /tmp/opencode/dc43/babyslakh/babyslakh_16k --verify-files
python -m drum_bench validate-manifest --manifest manifests/groove-midi.manifest.json \
  --root /tmp/opencode/dc43/groove/groove --verify-files
python -m drum_bench validate-manifest --manifest manifests/mdb-drums-test.manifest.json \
  --root /tmp/opencode/dc43/mdb --verify-files

# CI-safe manifest validation (no payloads, no network)
python -m pytest tests/test_committed_manifests.py -q
```

## Verification results

| Check | Result |
| --- | --- |
| BabySlakh archive SHA-256 | Matches the pinned value |
| Groove MIDI archive SHA-256 | Matches the pinned value |
| BabySlakh manifest `--verify-files` | `valid: true`, 20 tracks, 12/4/4, exit 0 |
| Groove MIDI manifest `--verify-files` | `valid: true`, 1150 tracks, 897/124/129, exit 0 |
| MDB Drums manifest `--verify-files` | `valid: true`, gated, 11 tracks, 0/0/11, exit 0 |
| `pytest tests/test_committed_manifests.py -q` | 9 passed |

The MDB per-file checksums also match the earlier
`research/mdb-drums/output/mdb-manifest.json` exactly, which is an independent
cross-check from a different task.

## Limitations

- No model was run. This record says nothing about separation or transcription
  accuracy.
- MUSDB18 overlap and errata could not be audited because the payload is not
  lawfully available here.
- Groove MIDI is drum-only electronic audio; BabySlakh is synthesized. Neither
  represents acoustic ensemble recordings.
- MDB Drums is a small, non-commercial, single-annotation-source test split with
  no velocity truth.
- Tempo is published for Groove MIDI but not for MDB Drums or BabySlakh; those
  fields remain unknown rather than estimated.
- Annotation density for Groove MIDI is reported only for hi-hat note events
  from the existing taxonomy record; a full event count was not re-measured.
- The manifests pin file checksums, not dataset-level semantic versions beyond
  the recorded archive and commit identities.

## Adoption recommendation

**No dataset is adopted by this record.** The evidence supports using the
committed manifests as the durable starting point for the first evaluation
matrix, with MDB Drums held out. Dataset roles, the held-out policy and any
NC dataset adoption require the human approval described in
[`ADR-0002`](../decisions/ADR-0002-dataset-roles-and-split-policy.md).

## Citations

1. [Drum dataset survey](../records/2026-12-13-drum-dataset-survey.md) and [`research/datasets/catalogue.yaml`](../../../research/datasets/catalogue.yaml).
2. [Ground-truth taxonomy](../records/2026-12-14-ground-truth-taxonomy.md) and [`research/datasets/instrument-taxonomy.yaml`](../../../research/datasets/instrument-taxonomy.yaml).
3. [Benchmark framework record](../records/2026-12-13-drum-benchmark-framework.md) and [`benchmark/README.md`](../../../benchmark/README.md).
4. [ADR-0001: non-commercial distribution policy](../decisions/ADR-0001-noncommercial-distribution-policy.md).
5. Zenodo. *BabySlakh*, record 4603870. <https://zenodo.org/records/4603870> (accessed 2026-12-14).
6. Magenta. *Groove MIDI Dataset*. <https://magenta.tensorflow.org/datasets/groove> (accessed 2026-12-14).
7. C. Southall. *MDB Drums*. <https://github.com/CarlSouthall/MDBDrums> (accessed 2026-12-14).
8. SigSep. *MUSDB18*. <https://sigsep.github.io/datasets/musdb.html> (accessed 2026-12-14).
9. ADASP, Télécom Paris. *ENST-Drums*. <https://perso.telecom-paristech.fr/grichard/ENST-Drums/> (accessed 2026-12-14).
