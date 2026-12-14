# Drum ground-truth validation, instrument taxonomy and leakage audit plan

- **Status:** complete (metadata/annotation-only research; no benchmark run)
- **Owner / issue:** r0w4n/drum-converter issue 23
- **Date:** 2026-12-14
- **Builds on:** [`2026-12-13-drum-dataset-survey.md`](2026-12-13-drum-dataset-survey.md) and [`research/datasets/catalogue.yaml`](../../../research/datasets/catalogue.yaml)
- **Machine-readable mappings:** [`research/datasets/instrument-taxonomy.yaml`](../../../research/datasets/instrument-taxonomy.yaml)
- **Benchmark taxonomy today:** [`benchmark/drum_bench/events.py`](../../../benchmark/drum_bench/events.py)

> This record uses documentation, text annotations and MIDI metadata only. No
> audio payload was downloaded or committed. It proposes a taxonomy; it does
> not adopt one and does not change the benchmark.

## Summary

1. Velocity truth exists only as **MIDI-derived** velocity (E-GMD, Groove MIDI,
   Slakh2100). MDB Drums, the main real-acoustic transcription set, has **no**
   velocity field. ENST-Drums and IDMT-SMT-Drums are **unknown**, not verified
   absent.
2. Hi-hat articulation is explicitly represented for Groove MIDI, E-GMD and MDB
   Drums. IDMT has one undifferentiated hi-hat. Slakh2100, ENST-Drums,
   MUSDB18 and MedleyDB remain unverified or not applicable.
3. A 15-class internal taxonomy is proposed with non-scoring classes for
   ambiguous labels, plus per-dataset mappings whose verification status and
   evidence are recorded in the YAML.
4. Leakage detection is specified for MedleyDB/MDB Drums/MUSDB18,
   DSD100/Mixing Secrets, Groove MIDI/E-GMD and Slakh duplicate MIDI. Only the
   MedleyDB/MUSDB18 and DSD100/Mixing Secrets audio checks need gated data.

## Method and evidence rules

- Only primary documentation, small annotation files and MIDI-only archives
  were read. The two MIDI-only archives are CC BY 4.0 and were parsed in a
  scratch directory outside the repository.
- A dataset's velocity or articulation is marked `unknown`/`unverified` when
  the available documentation does not state it. Absence is never inferred
  from silence in the documentation.
- Source label meanings are quoted from the dataset authors where possible.
  Where a mapping is a proposal rather than a published fact, it is marked
  `partially-verified`.
- No audio was listened to, and no annotation quality was measured.

## Sources inspected for this record

| ID | Source | What it established |
| --- | --- | --- |
| S1 | [MDB Drums README](https://raw.githubusercontent.com/CarlSouthall/MDBDrums/master/README.md) | 23 MedleyDB tracks, CC BY-NC-SA 4.0, 6 class / 21 subclass labels, 7994 onsets |
| S2 | [MDB Drums annotations](https://github.com/CarlSouthall/MDBDrums/tree/master/MDB%20Drums/annotations) | All 23 class and 23 subclass files parsed: 15,988 rows, exactly two fields |
| S3 | [MDB Drums ISMIR 2017 paper](https://carlsouthall.files.wordpress.com/2017/12/ismir2017mdbdrums.pdf) | Table 1 defines every class/subclass; no velocity |
| S4 | [MDB Drums MIREX 2017 split](https://raw.githubusercontent.com/CarlSouthall/MDBDrums/master/MIREX2017.md) | Track IDs for the 12/11 split; note the `Zepplin` spelling differs from the annotation `Zeppelin` |
| S5 | [Groove MIDI page](https://magenta.tensorflow.org/datasets/groove) | TD-11 mapping, GM comparison, CC4 pedal, CC BY 4.0, velocity |
| S6 | [Groove MIDI-only archive](https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip) | SHA-256 `651cbc…1dcc1e`; 1,150 files parsed |
| S7 | [E-GMD page](https://magenta.tensorflow.org/datasets/e-gmd) | Expansion of GMD, 43 kits, MIDI-only archive, CC BY 4.0 |
| S8 | [E-GMD MIDI-only archive](https://storage.googleapis.com/magentadata/datasets/e-gmd/v1.0.0/e-gmd-v1.0.0-midi.zip) | SHA-256 `5e70a6…844d3`; 45,537 files parsed |
| S9 | [ENST-Drums official page](https://perso.telecom-paristech.fr/grichard/ENST-Drums/) | Fully annotated sequences; research-only access; dead paper link |
| S10 | [ENST-Drums licence agreement](https://perso.telecom-paristech.fr/grichard/ENST-Drums/ENST_Drums_License.pdf) | Scientific use only, no commercial use, no redistribution or derivatives without consent; no annotation fields |
| S11 | [IDMT-SMT-Drums page](https://www.idmt.fraunhofer.de/en/publications/datasets/drums.html) | 608 WAVs, kick/snare/hi-hat only, manual XML/SVL onsets, CC BY-NC-ND 4.0 |
| S12 | [SigSep MUSDB18 page](https://sigsep.github.io/datasets/musdb.html) | 150 tracks, stems only, no per-hit truth, 46 MedleyDB tracks, 100 DSD100 tracks, errata |
| S13 | [Slakh2100 Zenodo record](https://zenodo.org/records/4599666) | 2,100 tracks, aligned MIDI, drums as one class, duplicate-MIDI warning, `omitted` |
| S14 | [slakh-utils metadata documentation](https://github.com/ethman/slakh-utils#metadata) | `metadata.yaml` exposes `is_drum`, `program_num`, `midi_program_name`; no drum-note map |
| S15 | [MedleyDB site](http://medleydb.weebly.com/) | Melody f0 and instrument activations; permission request for audio |

The ENST paper was attempted at the URL published on S9
(`http://www.enst.fr/~gillet/pdf/ISMIR2006.pdf`) but returned an HTML error, so
its annotation fields could not be checked.

## Velocity verification

| Dataset | Velocity | Kind | Status | Evidence | Detail |
| --- | --- | --- | --- | --- | --- |
| ENST-Drums | **unknown** | acoustic candidate | unverified | S9, S10 | Page says fully annotated; licence and page do not list fields; paper unreachable. Not claimed absent. |
| MDB Drums | **no** | none | verified | S1, S2, S3 | Annotation rows are `time <tab> label`; no velocity column. |
| MUSDB18 / -HQ | **no** | none | verified | S12 | No per-hit drum annotations at all. |
| E-GMD | **yes** | MIDI-derived | verified | S7, S8 | Note-on velocity from human-performance MIDI; not acoustic force. |
| Groove MIDI | **yes** | MIDI-derived | verified | S5, S6 | Note-on velocity from TD-11 performance MIDI. |
| Slakh2100 / BabySlakh | **yes** | MIDI-derived | partially-verified | S13, S14 | Aligned MIDI has velocities; drum metadata schema is not a note map. |
| IDMT-SMT-Drums | **unknown** | unknown | unverified | S11 | XML/SVL onset annotations documented; velocity not stated; archive not downloaded. |
| MedleyDB | **no** | none | not-applicable | S15 | Activation annotations, not per-hit drum events. |

**Distinction that must survive into reporting:** a MIDI velocity is controller
input or performance data. It is not a measurement of acoustic strike force and
must always be labelled `midi-derived`. Acoustic velocity ground truth is
currently unsupported by any verified source.

## Hi-hat and pedal articulation

| Dataset | Closed | Open | Pedal | Pedal CC | Status |
| --- | --- | --- | --- | --- | --- |
| Groove MIDI | GM 42, Roland 22 | GM 46, Roland 26 | GM 44 | Controller 4 | verified |
| E-GMD | GM 42, Roland 22 | GM 46, Roland 26 | GM 44 | Controller 4 | verified |
| MDB Drums | CHH | OHH | PHH | n/a | verified |
| IDMT-SMT-Drums | not distinguished | not distinguished | not distinguished | not documented | unverified |
| Slakh2100 | unverified | unverified | unverified | unverified | unverified |
| ENST-Drums | unknown | unknown | unknown | unknown | unverified |
| MUSDB18 | n/a | n/a | n/a | n/a | not-applicable |
| MedleyDB | n/a | n/a | n/a | n/a | not-applicable |

Measured in the open MIDI-only archives:

- **Groove MIDI (1,150 files):** note 42 = 31,724 hits, 46 = 3,906, 44 =
  52,345, 22 = 34,857, 26 = 10,246; controller 4 = 508,117 events with values
  0-127.
- **E-GMD (45,537 files):** note 42 = 1,082,015 hits, 46 = 77,240, 44 =
  1,520,239, 22 = 948,207, 26 = 286,160; controller 4 = 17,482,338 events with
  values 0-90.

The counts confirm that the hi-hat pedal is a real, frequent event in both
datasets, and that the open/closed edge notes (22/26) are non-GM Roland values
that a naive GM-only mapper would silently drop.

MDB Drums class `HH` is ambiguous by itself, but the subclass resolves it:
`CHH` closed (1,847), `OHH` open (269), `PHH` pedal (523), as defined in Table 1
of S3 and observed in S2.

## Proposed internal taxonomy

The proposal has 15 classes. The scoring subset is:

`kick`, `snare`, `hihat_closed`, `hihat_open`, `hihat_pedal`, `tom_high`,
`tom_mid`, `tom_low`, `crash`, `ride`.

Non-scoring classes preserve ambiguity instead of inventing a label:
`hihat_unknown`, `tom_unknown`, `cymbal_unknown`, `other`, `unresolved`.

Rationale:

- The current benchmark has six coarse instruments (`kick`, `snare`, `hihat`,
  `tom`, `ride`, `crash`). All hi-hat variants roll up to `hihat`, and all tom
  tiers to `tom`, so existing metrics stay comparable.
- Hi-hat openness and pedal are musically and technically distinct events, and
  both open MIDI sources encode them. Collapsing them at annotation time loses
  evidence that cannot be recovered later.
- Three tom tiers match what GM and MDB Drums can actually support. MDB's
  four-way tom split is collapsed with an explicit note rather than silently.
- Generic labels (`HH`, `TT`, `CY`) are non-scoring until the finer level is
  used. Counting them as a specific instrument would fabricate precision.
- `other` and `unresolved` are never matched against the current benchmark's
  scoring instruments.

This is a proposal only. The benchmark's `INSTRUMENTS`, `GM_DRUM_MAP` and
`canonical_instrument` are unchanged by this task.

## Per-dataset mappings

Every mapping, its status and its evidence reference are in
[`instrument-taxonomy.yaml`](../../../research/datasets/instrument-taxonomy.yaml).
Summary of what is verified:

- **Groove MIDI:** all 22 observed note numbers mapped from the published TD-11/GM
  table; tom tiering is the only proposal-level interpretation.
- **E-GMD:** all 25 observed note numbers mapped. Notes 39 (clap), 54
  (tambourine) and 56 (cowbell) are marked `other` with partial verification
  because they are outside the GMD drum-mapping table; the current benchmark
  maps 39 to snare and 54/56 to crash, so the proposal deliberately differs.
- **MDB Drums:** every class and subclass defined by S3 is mapped. Class-level
  `HH`, `TT` and `CY` are ambiguous; the subclass level resolves them.
- **IDMT-SMT-Drums:** kick, snare and one undifferentiated hi-hat.
- **Slakh2100:** the drums source is `unresolved` until a drum MIDI file is
  inspected; no GM mapping is documented in its metadata.
- **ENST-Drums:** `unresolved`; annotation classes are not published.
- **MUSDB18 / MedleyDB:** `not-applicable`; no per-hit drum truth.

## Leakage audit plan

The plan separates checks that can run on public metadata from checks that need
gated audio. "Gated" means MUSDB18 access approval or MedleyDB permission.

### 1. MedleyDB tracks shared by MDB Drums and MUSDB18

- **Public metadata (runs now):** collect the 23 MDB track IDs from S4, and the
  MUSDB18 track list plus MedleyDB IDs from the public `musdb` package metadata
  and the MedleyDB metadata repository. Normalise names (case, punctuation,
  `Zepplin`/`Zeppelin`). The MUSDB18 page already states that 46 tracks come
  from MedleyDB, so overlap is known even if individual pairs are not.
- **Gated audio (needs access):** for each candidate pair, compare a Chromaprint
  fingerprint of the decoded mixture, and compare stem durations and a
  normalised cross-correlation of the drums stem against the MedleyDB drum
  track. Name matching alone cannot prove identity because MUSDB18 renames
  tracks by artist and title.
- **Decision rule:** any recording identified in both must live in exactly one
  split across MDB Drums, MUSDB18 and MedleyDB. If identity is uncertain, treat
  it as overlapping.

### 2. DSD100 / Mixing Secrets overlap

- **Public metadata (runs now):** MUSDB18 states that 100 tracks come from
  DSD100, which derives from the Mixing Secrets multitrack library (S12).
  Match the public DSD100 track list against the Mixing Secrets song list after
  normalisation.
- **Gated audio (needs access):** fingerprint ambiguous name matches against
  MUSDB18. Mixing Secrets audio is publicly downloadable but large; only
  fingerprints or short features need to be stored.
- **Decision rule:** a MUSDB18 track with a DSD100/Mixing Secrets ancestor must
  not be split against another copy of the same recording.

### 3. Groove MIDI / E-GMD shared performances

- **Public metadata (fully open, runs now):** both MIDI-only archives are
  CC BY 4.0. Canonicalise every sequence to a sorted tuple of
  `(onset_ticks, note, velocity, channel)` and hash it. Also match the
  drummer/session/sequence identifiers in the filenames and CSV metadata.
  E-GMD is an expansion of GMD, so a match should be the norm, not an exception.
- **Gated data:** none.
- **Decision rule:** never place the same underlying performance in different
  splits. The simplest policy is to use the GMD split for both datasets, or to
  use only one of them in a given experiment.

### 4. Slakh2100 duplicate MIDI across splits

- **Public metadata (fully open, runs now):** use `duplicates.json`,
  `redux.json` and `splits_v2.json` from
  [slakh-utils](https://github.com/ethman/slakh-utils/tree/master/splits), and
  exclude the `omitted` directory. Independently hash each track's MIDI
  (`all_src.mid` and per-source `MIDI/SXX.mid`) after canonicalising tempo and
  note events. The full MIDI is inside the public 104 GB archive, so this needs
  external storage, not gated access; BabySlakh can validate the method on a
  smaller public subset.
- **Gated data:** none.
- **Decision rule:** any hash appearing in more than one split is removed from
  training/evaluation or assigned to one split.

### 5. Related contamination checks

- **MUSDB18 errata (public):** apply the published errata list (stem bleed) and
  flag or exclude the affected tracks from separation scoring.
- **ENST third-party mirror:** not a leakage check. It is unauthorised and must
  not be used, regardless of convenience.

## Erratum to the merged survey

The merged survey's negative finding said:

> "No dataset provides human-annotated **velocity** for real acoustic drum
> performances."

**Qualified statement:** no *verified* dataset provides acoustic velocity ground
truth for real acoustic drum performances. The original wording overgeneralised
from MDB Drums (which has no velocity) to every real-acoustic dataset.

- MDB Drums: verified **no** velocity field (S1-S3).
- ENST-Drums: **unknown**, not absent. The page and public licence do not
  document annotation fields, and the published paper link is dead (S9, S10).
- IDMT-SMT-Drums: **unknown**, not absent. The page documents onset annotations
  but not velocity (S11).
- E-GMD, Groove MIDI and Slakh2100 have **MIDI-derived** velocity only.

The merged survey is intentionally not edited. This erratum and the evidence in
the taxonomy YAML supersede the overgeneralised sentence for future readers.

## Recommendation

Before any baseline is reported:

1. **Approve the taxonomy as a protocol decision.** Minimum scoring set: kick,
   snare, closed/open/pedal hi-hat, high/mid/low tom, crash, ride. Keep generic
   and other classes non-scoring.
2. **Approve the velocity policy:** report velocity only for MIDI-derived truth,
   labelled as such, and report acoustic velocity as unavailable. Do not treat
   MIDI velocity as acoustic force.
3. **Run the public-metadata leakage checks** for all four cases, and schedule
   the gated fingerprint checks before cross-dataset splits are used.

Follow-up work (out of scope here): implement the mapping in the benchmark,
add tests for the ambiguous/non-scoring classes, and re-run the existing metric
tests against the unchanged coarse default.

## Limitations

- Documentation and metadata only. No audio was listened to, no annotation
  quality was measured, and no model was run.
- The ENST-Drums ISMIR 2006 paper could not be fetched; ENST velocity and
  articulation remain unknown.
- The IDMT archive was not downloaded, so its XML/SVL fields were not inspected
  directly.
- Slakh2100 drum note numbers were not inspected; only its metadata schema and
  dataset documentation were.
- MDB Drums mappings come from the dataset paper and the annotation files. The
  tom-tier collapse is a proposal, not a published fact.
- MIDI velocity is not acoustic velocity, regardless of how the audio was
  rendered.
- Track-name matching for leakage is a screening step; only audio comparison
  can confirm identity for renamed tracks.

## Citations

1. C. Southall. *MDB Drums* repository, README, annotations and MIREX 2017 split. https://github.com/CarlSouthall/MDBDrums (accessed 2026-12-14).
2. C. Southall, C. Wu, A. Lerch, J. Hockman. *MDB Drums: An Annotated Subset of MedleyDB for Automatic Drum Transcription.* ISMIR 2017. https://carlsouthall.files.wordpress.com/2017/12/ismir2017mdbdrums.pdf (accessed 2026-12-14).
3. J. Gillick et al. *Groove MIDI Dataset.* Magenta. https://magenta.tensorflow.org/datasets/groove (accessed 2026-12-14).
4. L. Callender, C. Hawthorne, J. Engel. *The Expanded Groove MIDI Dataset.* Magenta. https://magenta.tensorflow.org/datasets/e-gmd (accessed 2026-12-14).
5. ADASP, Télécom Paris. *ENST-Drums* page and user licence agreement. https://perso.telecom-paristech.fr/grichard/ENST-Drums/ (accessed 2026-12-14).
6. Fraunhofer IDMT. *IDMT-SMT-Drums.* https://www.idmt.fraunhofer.de/en/publications/datasets/drums.html (accessed 2026-12-14).
7. SigSep. *MUSDB18 dataset page.* https://sigsep.github.io/datasets/musdb.html (accessed 2026-12-14).
8. E. Manilow et al. *Slakh2100.* Zenodo. https://doi.org/10.5281/zenodo.4599666 (accessed 2026-12-14).
9. E. Manilow et al. *slakh-utils metadata documentation.* https://github.com/ethman/slakh-utils#metadata (accessed 2026-12-14).
10. NYU MARL. *MedleyDB.* http://medleydb.weebly.com/ (accessed 2026-12-14).
