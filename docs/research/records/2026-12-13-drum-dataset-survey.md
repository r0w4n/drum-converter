# Drum dataset survey: legal usability and ground-truth coverage

- **Status:** complete (metadata-only feasibility survey; no benchmark run)
- **Owner / issue:** r0w4n/drum-converter issue 14
- **Date:** 2026-12-13
- **Related decision:** none yet; dataset adoption still needs a decision record and, where licensing is material, human approval
- **Machine-readable catalogue:** [`research/datasets/catalogue.yaml`](../../../research/datasets/catalogue.yaml)

> This record assesses documentation and published metadata only. No audio,
> archive or model weight was downloaded or committed, and no separation or
> transcription result is claimed here.

## Hypothesis

A legally obtainable combination of drum datasets can supply both a drumless
separation target and per-instrument onset/velocity ground truth for Drum
Converter evaluation without gated access.

**Outcome: partially rejected.** The legally clean, non-interactive datasets
either lack a musical mixture (E-GMD, Groove MIDI) or lack per-hit drum truth
(MUSDB18), and the datasets that pair real acoustic drums with mixtures and
onset annotations are non-commercial and/or access-gated (MDB Drums,
ENST-Drums).

## Method and evidence rules

- Only primary sources were used: official dataset pages, the maintainers'
  repositories, and the Zenodo/GitHub metadata APIs.
- A field is recorded as `unknown` with a reason when it could not be verified.
  No licence, size or coverage value was inferred from memory or a secondary
  summary.
- Datasets requiring registration or a signed agreement were assessed from
  documentation only and were not downloaded.
- Metadata for openly downloadable datasets was inspected through the URL
  fetch tool used by this workflow. No dataset payload was fetched; only HTML
  pages, JSON metadata, READMEs and individual annotation text files.
- Sizes are as published by the source (Zenodo file sizes, GitHub repository
  size, or the official page). Download times were **not measured** and are
  deliberately not estimated as if measured.

### Sources checked

| Source | What it verified |
| --- | --- |
| [1] ENST-Drums official page | Content, research-only licence summary, signed-contract access |
| [2] MDB Drums README | 23 MedleyDB tracks, CC BY-NC-SA 4.0, 7994 onsets, 6/21 label sets, stems |
| [3] MDB Drums MIREX2017.md | 12/11 train/test split |
| [4] MDB class and subclass annotation files | Plain `time <tab> label` rows, no velocity, observed labels |
| [5] MUSDB18 SigSep page | 150 tracks, stems, 44.1 kHz, access request note, errata |
| [6] MUSDB18 Zenodo record | 4.7 GB file, DOI, "Other (Non-Commercial)" |
| [7] MUSDB18-HQ Zenodo record | 22.7 GB file, same licence terms |
| [8] E-GMD Magenta page | 444.5 h, 90 GB / 132 GB, 43 kits, CC BY 4.0, velocity, splits |
| [9] Groove MIDI Magenta page | 13.6 h, 4.76 GB / 3.11 MB, CC BY 4.0, velocity, splits |
| [10] Slakh2100 Zenodo metadata | 2100 tracks, 145 h, 104.3 GB, CC BY 4.0, duplicate-MIDI warning |
| [11] BabySlakh Zenodo metadata | 883 MB debug subset, CC BY 4.0 |
| [12] IDMT-SMT-Drums official page | 2:10 h, 608 WAV, kick/snare/hi-hat, CC BY-NC-ND 4.0 |
| [13] IDMT Zenodo metadata | 287 MB file, open access, same licence |
| [14] MedleyDB site and Zenodo metadata | 196 tracks, permission request, annotations on GitHub |
| [15] GitHub hosted-runner reference | ubuntu-latest: 4 CPU, 16 GB RAM, 14 GB SSD |

## Experiment-template fields not applicable

This is a feasibility survey, not an experiment, so the template's `Baseline`,
`Change`, `Parameters`, `Metrics` and `Regressions` fields do not apply and no
result is claimed. The applicable fields are recorded here: `Hypothesis`,
`Limitations` and `Adoption recommendation`. No dataset or model version was
pinned because nothing was run.

## Dataset assessments

Full fields are in the catalogue. The conclusions are summarised here.

### ENST-Drums

Real professional drummers, three kits, eight individual channels plus
accompaniment, about 75 minutes per drummer, fully annotated [1]. The official
page states the public subset is available at diffusion cost for **research
only, no commercial use**, after signing a contract and receiving a personal
access code [1]. The exact contract text, annotation classes, sample rate and
archive size were not reviewed, so those fields are `unknown` in the catalogue.
It cannot be obtained non-interactively in CI. A third-party GitHub mirror of
ENST material exists, but its authorisation is unverified and it must not be
used.

**Conclusion:** strongest acoustic realism among the candidates, but gated and
research-only. Candidate for validation or held-out only after a signed
agreement and a licence review.

### MDB Drums

Twenty-three tracks from MedleyDB with drum-only audio, full mix, original
multitracks, class (6) and subclass (21) onset annotations, 7994 onsets in
total, published under **CC BY-NC-SA 4.0** [2]. The MIREX 2017 split is 12
training and 11 test tracks [3]. Inspection of the annotation files shows rows
of `time <tab> label` with no velocity field [4]. The repository is about
1.30 GiB (GitHub API size 1,359,042 KiB), which fits a 14 GB runner.

**Conclusion:** the best verified real-acoustic onset/instrument truth. Its
non-commercial share-alike terms must be accepted before use, and it has no
velocity truth.

### MUSDB18 / MUSDB18-HQ

One hundred and fifty full tracks with mixture, drums, bass, other and vocals
stems at 44.1 kHz [5]. It has no per-hit drum instrument, onset or velocity
annotations; it supports separation metrics only. The licence is a custom
**educational/non-commercial** term [5][6][7]. The SigSep page says Zenodo
access is requested and manually approved for academic use [5], while the
Zenodo records display "Open" with direct download links [6][7]. That conflict
is unresolved, so access is treated as restricted until clarified. Published
errata list stem bleed, and 46 tracks come from MedleyDB [5].

**Conclusion:** the reference for drum separation, but it cannot supply
transcription ground truth and cannot be fetched unattended without a licence
decision.

### E-GMD (Expanded Groove MIDI Dataset)

444.5 hours of drum-only audio from 43 kits, 45,537 sequences, aligned MIDI
with human performance onsets, GM instrument identity and **velocity**;
**CC BY 4.0**; official train/validation/test splits [8]. The full archive is
90 GB (132 GB uncompressed) and cannot fit a 14 GB runner; the MIDI-only
archive is 103 MB [8]. It has no mixture or drumless target. The authors note
some unusable tracks from the semi-manual pipeline [8].

**Conclusion:** primary permissive velocity/onset source for transcription.
Use the MIDI-only archive in CI, and a subset of audio outside CI if needed.

### Groove MIDI Dataset (GMD)

13.6 hours, 1150 MIDI files, 10 drummers, 18 styles, human-performance MIDI
with velocity, **CC BY 4.0**, official splits; 4.76 GB audio or 3.11 MB
MIDI-only [9]. The audio is synthesized Roland TD-11 output, not acoustic
drums, and there is no mixture.

**Conclusion:** excellent tiny, permissive development set for symbolic
transcription logic. It shares performances with E-GMD, so their splits must
not be mixed.

### Slakh2100 (redux) and BabySlakh

2100 synthesized multitracks, 145 hours, mixture plus per-source audio and
aligned MIDI, 34 instrument classes including drums, **CC BY 4.0** [10]. The
full download is 104.3 GB (about 500 GB as WAV), too large for a 14 GB runner;
BabySlakh is 883 MB [10][11]. The dataset documents duplicate MIDI across the
original splits and provides an `omitted` directory in the redux release [10].

**Conclusion:** the best permissive option that provides both separation stems
and MIDI-derived transcription truth. BabySlakh is the CI-feasible
development subset; the full set needs external storage.

### IDMT-SMT-Drums

2:10 hours, 608 mono WAV files at 44.1 kHz, 104 polyphonic loops plus training
files, kick/snare/hi-hat only, manual onset annotations in XML/SVL, and
isolated single-instrument stems for 64 loops; **CC BY-NC-ND 4.0** [12][13].
The 287 MB archive fits a runner. No velocity is documented, and there is no
official split.

**Conclusion:** a small sanity check for three instruments only. The
NoDerivatives term makes converted annotations or audio legally risky, so it
is not recommended as a core benchmark.

### MedleyDB (parent corpus)

196 multitrack recordings with melody, instrument-activation and genre
annotations; full audio requires a permission request [14]. It has no per-hit
drum annotations. Its exact licence text was not verified; MUSDB18 and a
downstream Zenodo record state CC BY-NC-SA 4.0 for MedleyDB audio [5][6].

**Conclusion:** not a benchmark candidate. It matters because MDB Drums is a
MedleyDB subset and MUSDB18 includes 46 MedleyDB tracks, which creates a
cross-dataset leakage risk.

## Comparison matrix

| Dataset | Access | Primary licence | Drums stem | Mixture / drumless | Onset + instrument truth | Velocity truth | Size | Fits 14 GB CI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ENST-Drums | Signed contract | Research only, no commercial [1] | Yes | Yes / partial | Yes | Unknown | Unknown | No |
| MDB Drums | Direct GitHub | CC BY-NC-SA 4.0 [2] | Yes | Yes / derivable | Yes | No | ~1.30 GiB | Yes |
| MUSDB18 | Request (conflict) | Non-commercial educational [5][6] | Yes | Yes / derivable | No | No | 4.7 GB / 22.7 GB | Standard only |
| MUSDB18-HQ | Request (conflict) | Non-commercial educational [5][7] | Yes | Yes / derivable | No | No | 22.7 GB | No |
| E-GMD | Direct | CC BY 4.0 [8] | Drum-only | No | Yes | Yes | 90 GB / 103 MB MIDI | MIDI only |
| Groove MIDI | Direct | CC BY 4.0 [9] | Drum-only | No | Yes | Yes | 4.76 GB / 3.11 MB MIDI | Yes |
| Slakh2100 | Direct | CC BY 4.0 [10] | Yes | Yes / derivable | Yes (MIDI) | Yes (MIDI) | 104.3 GB | No |
| BabySlakh | Direct | CC BY 4.0 [11] | Yes | Yes / derivable | Yes (MIDI) | Yes (MIDI) | 883 MB | Yes |
| IDMT-SMT-Drums | Direct | CC BY-NC-ND 4.0 [12] | Partial | Partial | Yes (3 instruments) | Unknown | 287 MB | Yes |
| MedleyDB | Request | Reported CC BY-NC-SA 4.0 [5][6][14] | Yes | Yes / derivable | Activation only | No | Unknown | No |

## Ground truth mapped to product needs

The product needs instrument identity, onset time and estimated velocity for
kick, snare, hi-hat (including openness), toms and cymbals, plus a drumless
target for separation.

| Product need | Datasets with usable truth | Gap |
| --- | --- | --- |
| Kick, snare, hi-hat onsets | MDB Drums, E-GMD, Groove MIDI, Slakh2100, IDMT, ENST | Taxonomies differ; IDMT has only these three |
| Toms and cymbals | E-GMD, Groove MIDI, Slakh2100, MDB Drums (class/subclass) | MDB label list not fully enumerated; Slakh drum-to-GM mapping unverified |
| Hi-hat openness / pedal | E-GMD, Groove MIDI (GM + CC4 pedal on GMD) | MDB uses CHH/OHH but pedal is unclear; others unknown |
| Velocity | E-GMD, Groove MIDI, Slakh2100 (MIDI-derived) | **No human velocity truth for real acoustic drums**; MDB Drums has none |
| Drumless target | MUSDB18, MDB Drums, Slakh2100, MedleyDB, ENST | No permissive dataset pairs a real acoustic drumless target with per-hit truth |
| Isolated drums | All assessed datasets provide drum-only audio or a drums stem | Real acoustic ensemble mixtures only in MDB Drums, MUSDB18 and ENST-Drums |

### Taxonomy notes

- MDB Drums has two levels: class (6) and subclass (21). Inspected files use
  class labels `KD`, `SD`, `HH`, `CY` and subclass labels such as `CHH`,
  `OHH`, `CRC` [4]. The remaining labels are defined by the dataset/paper and
  were not enumerated here.
- E-GMD and Groove MIDI use General MIDI percussion with a published simplified
  mapping (kick, snare, toms, hi-hat closed/open/pedal, crash, ride) [8][9].
- Slakh2100 has 34 source classes with drums as one class and note-level MIDI
  [10]; whether its drum notes follow GM percussion was not verified.
- IDMT covers only kick, snare and hi-hat [12].

A single internal taxonomy must be defined before benchmarking, and every
dataset mapping must be recorded as a protocol decision. Changing it later is a
protocol change, not an implementation detail.

## Splits, duplication and leakage hazards

1. **MedleyDB is shared ancestry.** MDB Drums is a MedleyDB subset [2] and
   MUSDB18 contains 46 MedleyDB tracks [5]. A track-level overlap audit is
   mandatory before using them in different splits.
2. **MUSDB18 and DSD100.** 100 MUSDB tracks derive from DSD100 / Mixing
   Secrets [5]; other DSD100-derived datasets would overlap too.
3. **Slakh2100 duplicates.** The maintainers document duplicate MIDI across the
   original train/test/validation splits and provide an `omitted` directory
   [10]. Use the redux split and exclude `omitted`.
4. **Groove MIDI and E-GMD.** E-GMD expands the same GMD performances with 43
   kits [8][9]. Their splits are aligned but must not be treated as independent
   evidence.
5. **MUSDB errata.** Stem bleed is documented for several tracks [5], which
   contaminates separation targets.
6. **ENST mirror.** A third-party mirror exists but is not an authorised source.

No dataset except Slakh2100 documents an internal leakage audit. Splits must be
defined by recording, and the split file must list track IDs so leakage can be
audited.

## Redistribution of derived MIDI or examples

| Dataset | Redistribute derived MIDI? | Basis |
| --- | --- | --- |
| E-GMD, Groove MIDI, Slakh2100 | Yes, with attribution | CC BY 4.0 [8][9][10] |
| MDB Drums | Non-commercial, share-alike, with attribution | CC BY-NC-SA 4.0 [2] |
| MUSDB18 | No, not without permission | Educational/non-commercial [5][6] |
| ENST-Drums | Unknown, likely no | Research-only contract [1] |
| IDMT-SMT-Drums | Legally risky (NoDerivatives) | CC BY-NC-ND 4.0 [12] |
| MedleyDB | No | Restricted / reported NC-SA [14] |

Committing even a few seconds of audio or a derived annotation file is a
redistribution act. Only CC BY 4.0 material could be committed with
attribution, and even then audio should stay out of the repository under the
product's constraints.

## GitHub Actions constraints

`ubuntu-latest` provides 4 CPUs, 16 GB RAM and a 14 GB SSD [15]. Download times
were not measured; only sizes are evidence-based.

| Dataset | Download | Verdict on a 14 GB runner |
| --- | --- | --- |
| MDB Drums | ~1.30 GiB repo | Feasible, but NC-SA licence |
| E-GMD MIDI-only | 103 MB | Feasible |
| E-GMD audio | 90 GB (132 GB expanded) | Not feasible |
| Groove MIDI | 4.76 GB (3.11 MB MIDI-only) | Feasible |
| Slakh2100 | 104.3 GB | Not feasible |
| BabySlakh | 883 MB | Feasible |
| IDMT-SMT-Drums | 287 MB | Feasible, but ND/NC |
| MUSDB18 | 4.7 GB | Size fits, access/licence does not |
| MUSDB18-HQ | 22.7 GB | Not feasible |
| ENST-Drums | Unknown | Not obtainable non-interactively |

A CI job that downloads a dataset must also have time to unpack and process it
within the job timeout; that budget is not established here. Caching is not a
licence workaround: a cached NC dataset is still NC.

## Recommendations

These are evidence-based shortlists, not adoption decisions. No dataset is
approved.

### Development

- **Transcription logic:** Groove MIDI MIDI-only (3.11 MB, CC BY 4.0,
  velocity truth) and the E-GMD MIDI-only archive (103 MB, CC BY 4.0, 444.5 h)
  [8][9]. Fast, permissive, no gated access.
- **Separation pipeline:** BabySlakh (883 MB, CC BY 4.0, mixture plus stems)
  [11]. It exercises mixture-to-drums and drumless construction without a
  storage problem.
- **Real acoustic sanity checks:** MDB Drums only if the non-commercial terms
  are acceptable for the project [2].

### Validation

- **Transcription:** MDB Drums (real acoustic drums, onset/instrument truth,
  published split) [2][3], accepting the NC-SA terms, or the E-GMD validation
  split for permissive velocity coverage [8].
- **Separation:** MUSDB18 train tracks for development **only if access and a
  non-commercial licence are approved**, keeping the test split held out
  [5][6]. Otherwise use Slakh2100 or BabySlakh stems.

### Held-out

- **Permissive held-out:** E-GMD test split (transcription, velocity) and the
  Slakh2100 redux test split (separation), both CC BY 4.0 [8][10].
- **Real-acoustic held-out:** the MDB Drums MIREX test tracks [3], or ENST-Drums
  after a signed agreement [1]. Do not use both in development.
- **Separation held-out:** the MUSDB18 test split, untouched, if licensed [5].

### Not recommended as core benchmarks

- **IDMT-SMT-Drums:** only three instruments, no velocity, no split, and
  NoDerivatives makes derived MIDI risky [12].
- **MedleyDB:** no per-hit drum truth and gated access [14].
- **ENST third-party mirror:** unauthorised; never use.

## Negative findings

- No dataset provides human-annotated **velocity** for real acoustic drum
  performances. Velocity truth exists only for MIDI performances or
  MIDI-synthesized audio (E-GMD, Groove MIDI, Slakh2100).
- MUSDB18, the standard separation dataset, has **no drum transcription
  ground truth** at all.
- The datasets with real acoustic drum mixtures and per-hit onset truth
  (MDB Drums, ENST) are both non-commercial; ENST is also gated.
- IDMT-SMT-Drums does not cover toms, cymbals or velocity.
- ENST-Drums cannot be obtained unattended; MUSDB18 access is contradictory
  between its official page and Zenodo.
- No permissively licensed dataset combines a **real acoustic** drumless
  target with per-instrument onset and velocity truth.

## Gaps and follow-up work

1. Decide, with human approval, whether non-commercial datasets may be used at
   all for this product. This is a licensing decision, not an engineering one.
2. Audit MedleyDB track overlap between MDB Drums and MUSDB18 before any
   cross-dataset split.
3. Read the MDB Drums paper and enumerate its full class/subclass taxonomy.
4. Review the ENST-Drums contract text and obtain a copy lawfully if the
   project qualifies.
5. Clarify MUSDB18 access with the maintainers; do not rely on the Zenodo
   "Open" badge.
6. Define the internal drum taxonomy and onset matching tolerance before the
   benchmark.
7. Establish whether any source can supply acoustic velocity truth; otherwise
   report velocity only on MIDI-backed datasets and state the limitation.
8. Measure download and preprocessing time on the actual runner rather than
   estimating it.

## Limitations

- Documentation-only: no audio was listened to and no annotation quality was
  measured. Tempo distributions are not published by the sources, so tempo is
  recorded as `unknown` with a reason in the catalogue rather than estimated.
- The MDB Drums and ENST-Drums papers are PDFs and were not machine-read; some
  fields remain `unknown`.
- MedleyDB's exact licence text was not found on its primary page and is
  reported from downstream sources.
- Zenodo and GitHub metadata can change; sizes and licences must be re-checked
  when a dataset is actually pinned.
- Download-time and preprocessing-cost figures are absent, not zero.
- No separation or transcription benchmark was run, as required by the issue.

## Adoption recommendation

**No dataset is adopted.** The evidence supports a conditional plan:

- start development with **Groove MIDI / E-GMD MIDI-only** (transcription) and
  **BabySlakh** (separation), all CC BY 4.0 and CI-feasible;
- use **MDB Drums** for real-acoustic validation only if the project accepts
  CC BY-NC-SA 4.0;
- keep **MUSDB18** as the separation reference only after access and licensing
  are resolved;
- treat **ENST-Drums** as a held-out acoustic option after a signed agreement.

A decision record in `docs/research/decisions/` and human approval are required
before any of these become project commitments.

## Metadata verification commands

These are the shell equivalents of the requests made through the workflow URL
fetch tool. They were **not** run as shell downloads of dataset payloads; only
metadata pages and small annotation files were read.

```bash
# Zenodo metadata (licence, size, checksum, access)
curl -sS https://zenodo.org/api/records/1117372 | jq '{title:.metadata.title, license:.metadata.license, access:.metadata.access_right, files:[.files[]|{key,size,checksum}]}'
curl -sS https://zenodo.org/api/records/3338373 | jq '{title:.metadata.title, license:.metadata.license, access:.metadata.access_right, files:[.files[]|{key,size,checksum}]}'
curl -sS https://zenodo.org/api/records/4599666 | jq '{title:.metadata.title, license:.metadata.license, access:.metadata.access_right, files:[.files[]|{key,size,checksum}]}'
curl -sS https://zenodo.org/api/records/4603870 | jq '{title:.metadata.title, license:.metadata.license, access:.metadata.access_right, files:[.files[]|{key,size,checksum}]}'
curl -sS https://zenodo.org/api/records/7544164 | jq '{title:.metadata.title, license:.metadata.license, access:.metadata.access_right, files:[.files[]|{key,size,checksum}]}'
curl -sS https://zenodo.org/api/records/1715175 | jq '{title:.metadata.title, access:.metadata.access_right, license:.metadata.license, files:[.files[]?|{key,size,checksum}]}'

# Official documentation pages
curl -sSL https://perso.telecom-paristech.fr/grichard/ENST-Drums/
curl -sSL https://sigsep.github.io/datasets/musdb.html
curl -sSL https://magenta.tensorflow.org/datasets/e-gmd
curl -sSL https://magenta.tensorflow.org/datasets/groove
curl -sSL https://www.idmt.fraunhofer.de/en/publications/datasets/drums.html
curl -sSL http://medleydb.weebly.com/

# Maintainer repositories and annotation format
curl -sS https://api.github.com/repos/CarlSouthall/MDBDrums/contents
curl -sSL https://raw.githubusercontent.com/CarlSouthall/MDBDrums/master/README.md
curl -sSL https://raw.githubusercontent.com/CarlSouthall/MDBDrums/master/MIREX2017.md
curl -sSL https://raw.githubusercontent.com/CarlSouthall/MDBDrums/master/MDB%20Drums/annotations/class/MusicDelta_Disco_class.txt

# Runner resources
curl -sSL https://docs.github.com/en/actions/reference/runners/github-hosted-runners
```

## Citations

1. ADASP, Télécom Paris. *ENST-Drums*. https://perso.telecom-paristech.fr/grichard/ENST-Drums/ (accessed 2026-12-13).
2. C. Southall. *MDB Drums* repository and README. https://github.com/CarlSouthall/MDBDrums (accessed 2026-12-13).
3. C. Southall. *MIREX 2017 Drum Transcription Task Splits*. https://github.com/CarlSouthall/MDBDrums/blob/master/MIREX2017.md (accessed 2026-12-13).
4. C. Southall. *MDB Drums class and subclass annotations*. https://github.com/CarlSouthall/MDBDrums/tree/master/MDB%20Drums/annotations (accessed 2026-12-13).
5. SigSep. *MUSDB18 dataset page*. https://sigsep.github.io/datasets/musdb.html (accessed 2026-12-13).
6. Z. Rafii et al. *MUSDB18, a corpus for music separation*. Zenodo. https://doi.org/10.5281/zenodo.1117372 (accessed 2026-12-13).
7. Z. Rafii et al. *MUSDB18-HQ, an uncompressed version of MUSDB18*. Zenodo. https://doi.org/10.5281/zenodo.3338373 (accessed 2026-12-13).
8. L. Callender, C. Hawthorne, J. Engel. *The Expanded Groove MIDI Dataset*. Magenta. https://magenta.tensorflow.org/datasets/e-gmd (accessed 2026-12-13).
9. J. Gillick et al. *Groove MIDI Dataset*. Magenta. https://magenta.tensorflow.org/datasets/groove (accessed 2026-12-13).
10. E. Manilow et al. *Slakh2100*. Zenodo. https://doi.org/10.5281/zenodo.4599666 (accessed 2026-12-13).
11. E. Manilow et al. *BabySlakh*. Zenodo. https://doi.org/10.5281/zenodo.4603870 (accessed 2026-12-13).
12. Fraunhofer IDMT. *IDMT-SMT-Drums*. https://www.idmt.fraunhofer.de/en/publications/datasets/drums.html (accessed 2026-12-13).
13. F. Weber et al. *IDMT-SMT-Drums Dataset*. Zenodo. https://doi.org/10.5281/zenodo.7544164 (accessed 2026-12-13).
14. NYU MARL. *MedleyDB*. http://medleydb.weebly.com/ and Zenodo https://doi.org/10.5281/zenodo.1715175 (accessed 2026-12-13).
15. GitHub. *GitHub-hosted runners reference*. https://docs.github.com/en/actions/reference/runners/github-hosted-runners (accessed 2026-12-13).
