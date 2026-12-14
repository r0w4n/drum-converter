# Licence obligations for a free non-commercial Drum Converter

- **Date:** 2026-12-14
- **Issue:** [r0w4n/drum-converter#24](https://github.com/r0w4n/drum-converter/issues/24)
- **Decision record:** [`docs/research/decisions/ADR-0001-noncommercial-distribution-policy.md`](../../docs/research/decisions/ADR-0001-noncommercial-distribution-policy.md)
- **Machine-readable matrix:** [`licence-obligations.yaml`](licence-obligations.yaml)
- **Status:** desk research only; no dataset or model adopted, downloaded or run

> **This is a technical reading of published terms, not legal advice.** A licence
> label on a repository does not establish that the weights, the outputs or the
> training data are licensed. Unknown terms are recorded as unknown; permission
> is never inferred from silence.

## Scope and method

Only primary sources were used: licence files, READMEs, dataset pages and
Zenodo/API metadata. The merged feasibility and dataset records supplied the
measurements and model facts that already exist in this repository. Where a
term could not be verified it is marked `unknown`.

The owner's decision (2026-12-14) is that Drum Converter is intended as a
**free, non-commercial web application**, and that **CC BY-NC material may be
used while the product remains non-commercial**. Monetisation, advertising,
commercial distribution or a paid service requires re-review before any
NC-derived model or data is shipped. See the ADR; this document does not extend
that decision.

## Obligations matrix - models and model components

`SA` = share-alike, `NC` = non-commercial, `ND` = no-derivatives. Redistribution
refers to shipping the artifact to users, not local research use.

| Candidate | Component | Licence | Attribution | SA | NC | ND | Access gating | Redistribution | Primary source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ADTOF | code | CC BY-NC-SA 4.0 | required | yes if shared | yes | no | none | allowed only under NC-SA | [LICENSE](https://github.com/MZehren/ADTOF/blob/master/LICENSE) |
| ADTOF | pretrained weights | CC BY-NC-SA 4.0 claimed by repository README | required | yes if shared | yes | no | none | **conditional / unresolved**: whether weights are licensed material and whether ONNX conversion is an adaptation | [README](https://github.com/MZehren/ADTOF) |
| ADTOF | training data | **none stated**, restricted access | unknown | unknown | unknown | unknown | request (Zenodo) | no (no licence) | [Zenodo 10084511](https://doi.org/10.5281/zenodo.10084511) |
| Demucs | code | MIT | required | no | no | no | none | allowed with notice | [LICENSE](https://github.com/facebookresearch/demucs/blob/main/LICENSE) |
| Demucs | `htdemucs` weights | **unstated** | unknown | unknown | unknown | unknown | none | **unknown** | [README](https://github.com/facebookresearch/demucs) |
| Demucs | training data | MUSDB18-HQ (NC educational) + 800 undocumented songs | unknown | partial (CC components) | partial | unknown | request for MUSDB | no | [MUSDB18-HQ](https://zenodo.org/records/3338373) |

Notes:

- ADTOF `setup.py` claims GPLv3 while `LICENSE` is CC BY-NC-SA 4.0. The
  `LICENSE` file is treated as authoritative, but the conflict is unresolved.
- Demucs' README says "Demucs is released under the MIT license"; no separate
  weight licence or model card was found. MIT is **not** assumed to cover the
  binary weights.
- Neither model's training-data rights are granted by its code or weight
  licence.

## Obligations matrix - datasets

| Dataset | Licence | Attribution | SA | NC | ND | Access gating | Redistribute audio | Redistribute derived MIDI | Primary source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MUSDB18 | custom non-commercial/educational (`other-nc`) | required for CC components | for CC components | yes | no | **conflict**: SigSep says request; Zenodo shows open | no | not applicable (no annotations) | [Zenodo 1117372](https://zenodo.org/records/1117372) |
| MUSDB18-HQ | same as MUSDB18 | required for CC components | for CC components | yes | no | **conflict** | no | not applicable | [Zenodo 3338373](https://zenodo.org/records/3338373) |
| MDB Drums | CC BY-NC-SA 4.0 | required | yes | yes | no | none | yes under NC-SA | yes under NC-SA | [README](https://github.com/CarlSouthall/MDBDrums) |
| ENST-Drums | research-only, no commercial use (contract) | required (cite dataset + paper) | unknown | yes | unknown | signed agreement | no / unknown | unknown | [Official page](https://perso.telecom-paristech.fr/grichard/ENST-Drums/) |
| IDMT-SMT-Drums | CC BY-NC-ND 4.0 | required | no | yes | yes | none | verbatim only, NC + attribution | **no** (derivatives) | [IDMT page](https://www.idmt.fraunhofer.de/en/publications/datasets/drums.html), [Zenodo 7544164](https://zenodo.org/records/7544164) |
| E-GMD | CC BY 4.0 | required | no | no | no | none | yes | yes | [E-GMD](https://magenta.tensorflow.org/datasets/e-gmd) |
| Groove MIDI | CC BY 4.0 | required | no | no | no | none | yes | yes | [Groove](https://magenta.tensorflow.org/datasets/groove) |
| Slakh2100 | CC BY 4.0 | required | no | no | no | none | yes | yes | [Zenodo 4599666](https://zenodo.org/records/4599666) |
| BabySlakh | CC BY 4.0 | required | no | no | no | none | yes | yes | [Zenodo 4603870](https://zenodo.org/records/4603870) |
| MedleyDB (parent) | reported CC BY-NC-SA 4.0 | required | yes | yes | no | permission request | no | not applicable | [MedleyDB](http://medleydb.weebly.com/) |

Notes:

- MUSDB18 is a custom permission-based term, not a standard CC licence. Its
  description says it is for educational purposes and requires the copyright
  holders' permission for commercial use. Attribution is not explicitly required
  by the custom term, but the embedded CC BY-NC-SA components keep their
  attribution and share-alike conditions.
- MUSDB18 access is contradictory: the SigSep page describes a manually approved
  request, while Zenodo shows open download links. Treat it as restricted until
  clarified with the maintainers.
- ENST-Drums' full contract text was not reviewed, so SA/ND/redistribution are
  genuinely unknown, not permitted.
- The three CC BY 4.0 datasets allow redistribution with attribution, but the
  product constraint still favours keeping audio out of the repository.

## CC BY-NC-SA 4.0: the specific questions

Source text: [CC BY-NC-SA 4.0 legal code](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode).
Short quotes only.

Key definitions:

- **Adapted Material** is material "derived from or based upon the Licensed
  Material and in which the Licensed Material is translated, altered, arranged,
  transformed, or otherwise modified" (section 1(a)).
- **NonCommercial** "means not primarily intended for or directed towards
  commercial advantage or monetary compensation" (section 1(k)).
- **Share** means providing material to the public in a way that requires
  permission, including distribution and communication (section 1(l)).
- Section 2(a)(4) says "simply making modifications authorized by this Section
  2(a)(4) never produces Adapted Material" for technical modifications necessary
  to exercise the licensed rights.
- Section 3(b) applies share-alike "if You Share Adapted Material You produce".

### (a) Inference use of a licensed model

**Status: unresolved; counsel recommended for outputs.**

The licence grants reproduction and sharing of the Licensed Material for
NonCommercial purposes. Running a model locally may involve reproducing it in
memory, which is within the NC grant, and no `Share` occurs if nothing is
distributed. The text does not address machine inference or who owns its
outputs. If the model is never shared, the clearest obligations are the NC limit
and any attribution that accompanies sharing. Whether inference outputs are
derivative works is a separate question (see (c)).

### (b) Distribution of converted ONNX weights (adaptation?)

**Status: counsel-required.**

Two questions are conflated. First, whether binary weights are copyrightable
"Licensed Material" at all. Second, if they are, whether a format conversion is
an adaptation. Section 2(a)(4) supports the reading that a purely technical
conversion does not produce Adapted Material, but a conversion that rewrites the
graph (as this repository's Demucs export did) is harder to call "simply"
technical. If the converted weights are Adapted Material and are shared, the
adapter's licence must be BY-NC-SA-compatible, with attribution and change
indications (section 3(a)-(b)). If they are not adapted, sharing is still an NC
distribution subject to attribution. Either way, the NC limit applies.

### (c) Distribution of model outputs such as MIDI or drumless audio

**Status: unresolved; counsel-required.**

The licence text does not say whether outputs of a model are copies of, or
adaptations of, the weights. If the output is not Adapted Material, share-alike
does not attach to it, though the NC purpose limit still governs the project's
use of the model. If it is adapted, share-alike would require a
BY-NC-SA-compatible licence on the output. There is also a separate risk that an
output contains recognisable material from the training data, in which case the
training-data rights (not the model licence) govern. This must not be assumed
either way.

### (d) What changes on a commercial pivot

**Status: the NC limit is resolved by the text; whether a specific revenue
model is commercial is counsel-required.**

The `NonCommercial` definition is the boundary. Advertising, sponsorship, a
paid tier or commercial distribution are very likely outside it, and the owner
decision requires re-review before any NC-derived model or data is shipped.
On a pivot, NC-derived artifacts must be dropped, separately licensed, or the
product must remain demonstrably non-commercial under counsel's advice.
Share-alike obligations already incurred on shared adaptations do not disappear
when the business model changes.

## Permissive transcription alternatives

Both alternatives were assessed from primary sources. No weights were
downloaded and no model was run.

### Basic Pitch (Spotify)

Primary sources: [repository and README](https://github.com/spotify/basic-pitch),
[LICENSE](https://github.com/spotify/basic-pitch/blob/main/LICENSE),
[ICASSP 2022 paper](https://arxiv.org/abs/2203.09893).

| Field | Finding |
| --- | --- |
| Code licence | Apache-2.0 (verified in `LICENSE`, Copyright 2022 Spotify AB) |
| Weight licence | **No separate weight licence found.** TensorFlow, CoreML, TensorFlowLite and ONNX serialisations ship with the Apache-2.0 package; whether Apache-2.0 covers the weights is unresolved |
| Training-data provenance | Paper Table 1 lists Molina, GuitarSet, MAESTRO, Slakh, Phenicx, iKala and MedleyDB. Slakh is CC BY 4.0; MedleyDB is reported CC BY-NC-SA 4.0; the other datasets' terms were not verified in this task. **Mixed, partly non-commercial provenance** |
| Output | Polyphonic note events with pitch, onset, offset, amplitude (velocity proxy) and pitch bend; instrument-agnostic, so it has **no drum class identity or GM percussion mapping** |
| Model size | 16,782 parameters (paper); very small, with an ONNX serialisation and a TypeScript/browser sibling |
| Credible ADTOF alternative? | **Partly.** Credible for onset/velocity research and browser deployment because it is tiny and permissive at the code level. Not a credible drum-transcription replacement for instrument identity (kick/snare/toms/hi-hat/cymbals) without a drum-specific mapping layer and drum-specific evaluation |

### Omnizart (MCTLab)

Primary sources: [repository and README](https://github.com/Music-and-Culture-Technology-Lab/omnizart),
[LICENSE](https://github.com/Music-and-Culture-Technology-Lab/omnizart/blob/main/LICENSE),
[drum inference source](https://github.com/Music-and-Culture-Technology-Lab/omnizart/blob/main/omnizart/drum/inference.py),
[drum app source](https://github.com/Music-and-Culture-Technology-Lab/omnizart/blob/main/omnizart/drum/app.py),
[Zenodo software record](https://zenodo.org/records/5769022).

| Field | Finding |
| --- | --- |
| Code licence | MIT (verified in `LICENSE`, Copyright 2020 MCTLab) |
| Weight licence | Checkpoints are shipped inside the same MIT repository (`omnizart/checkpoints/drum/drum_keras`; `saved_model.pb` is 1,829,175 bytes plus variable shards). **No separate weight licence.** Same weights-ambiguity as Demucs |
| Training-data provenance | The drum model trains on the "Pop" dataset of `ytd_audio` (YouTube audio) aligned to MIDI (`align_mid`). No dataset licence, access terms or public release was found. The model paper describes large-scale audio-to-MIDI aligned data. **Not redistributable and provenance unresolved** |
| Output | 13-class frame activations, but inference writes only kick (35), snare (38) and hi-hat (42) to MIDI with **fixed velocity 100** and a fixed 50 ms duration. No velocity estimate; no toms or cymbals in the output |
| Model size | Small checkpoint (about 1.8 MB graph plus variables) |
| Credible ADTOF alternative? | **No, not as a full replacement.** It is drum-specific and MIT at the code level, but outputs only three instruments with no velocity, and its weights/training data are unresolved. ADTOF outputs five classes (kick, snare, tom, hi-hat, cymbal) and is equally velocity-less |

## Recommendations

These distinguish research use, use distributable under the owner policy, and
use that needs legal review. None of them adopts a model or dataset.

### Research use now (no product distribution)

- **E-GMD MIDI-only, Groove MIDI and BabySlakh**: CC BY 4.0, CI-feasible,
  suitable for transcription logic and separation prototyping.
- **MDB Drums**: real acoustic onset/instrument truth under CC BY-NC-SA, for
  evaluation while the product is non-commercial, keeping derived files under
  the same licence.
- **ADTOF and Demucs**: continue feasibility and benchmark work under their NC
  terms, without redistributing weights or NC-derived outputs.
- **Basic Pitch and Omnizart**: usable as research baselines because their code
  is permissive, but their weight and training-data terms must be treated as
  unresolved.
- **MUSDB18/ENST-Drums/IDMT-SMT-Drums**: only after access is clarified (MUSDB),
  a signed agreement is obtained (ENST), or the ND constraint is accepted
  (IDMT).

### Distributable under the owner policy

- Artifacts derived from **CC BY 4.0** datasets (E-GMD, Groove MIDI,
  Slakh2100/BabySlakh), with attribution.
- **CC BY-NC-SA** artifacts (MDB Drums and any ADTOF-derived weights) **only**
  while the product is free and non-commercial, with attribution and a
  BY-NC-SA-compatible licence on shared adaptations, and only after the
  adaptation questions below are resolved or accepted by counsel.
- The product itself must stay free of advertising, sponsorship, subscriptions
  and paid tiers.

### Legal review required before release

1. Whether binary model weights are copyrightable material covered by the
   repository licence (ADTOF, Demucs, Basic Pitch, Omnizart).
2. Whether ONNX conversion/quantisation of NC weights is an adaptation that
   triggers share-alike.
3. Whether shipped MIDI or drumless-audio outputs are adaptations, and who owns
   them.
4. Whether models trained on NC or restricted data (ADTOF, Demucs, Basic Pitch,
   Omnizart) may be redistributed at all.
5. MUSDB18's access terms and the commercial-use permission requirement.
6. ENST-Drums' contract terms.
7. Any commercial pivot, including advertising or a paid tier.

## Remaining legal uncertainties

- Weight copyrightability and the scope of repository licences over binary
  weights.
- Adaptation status of format conversion, quantisation and graph rewrites.
- Ownership and licence status of model outputs.
- Training-data rights for ADTOF (none stated), Demucs (MUSDB + 800
  undocumented songs), Basic Pitch (mixed, includes MedleyDB) and Omnizart
  (YouTube-derived Pop dataset).
- MUSDB18 access conflict and permission-based commercial terms.
- ENST-Drums contract text (share-alike, no-derivatives, redistribution).
- Whether a "free" product with any revenue mechanism is still NonCommercial.
- MedleyDB's exact licence text.

## Citations (primary sources)

1. Creative Commons. *Attribution-NonCommercial-ShareAlike 4.0 International Public License*. https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode (accessed 2026-12-14).
2. M. Zehren. *ADTOF repository, LICENSE and README*. https://github.com/MZehren/ADTOF (accessed 2026-12-14).
3. ADTOF datasets. Zenodo, DOI 10.5281/zenodo.10084511. https://doi.org/10.5281/zenodo.10084511 (accessed 2026-12-14).
4. Meta Platforms. *Demucs repository, LICENSE and README*. https://github.com/facebookresearch/demucs (accessed 2026-12-14).
5. Z. Rafii et al. *MUSDB18*. Zenodo 1117372. https://zenodo.org/records/1117372 (accessed 2026-12-14).
6. Z. Rafii et al. *MUSDB18-HQ*. Zenodo 3338373. https://zenodo.org/records/3338373 (accessed 2026-12-14).
7. C. Southall. *MDB Drums README*. https://github.com/CarlSouthall/MDBDrums (accessed 2026-12-14).
8. ADASP, Telecom Paris. *ENST-Drums*. https://perso.telecom-paristech.fr/grichard/ENST-Drums/ (accessed 2026-12-14).
9. Fraunhofer IDMT. *IDMT-SMT-Drums*. https://www.idmt.fraunhofer.de/en/publications/datasets/drums.html and Zenodo 7544164 (accessed 2026-12-14).
10. Google LLC / Magenta. *Expanded Groove MIDI Dataset*. https://magenta.tensorflow.org/datasets/e-gmd (accessed 2026-12-14).
11. Google LLC / Magenta. *Groove MIDI Dataset*. https://magenta.tensorflow.org/datasets/groove (accessed 2026-12-14).
12. E. Manilow et al. *Slakh2100*. Zenodo 4599666. https://zenodo.org/records/4599666 (accessed 2026-12-14).
13. E. Manilow et al. *BabySlakh*. Zenodo 4603870. https://zenodo.org/records/4603870 (accessed 2026-12-14).
14. NYU MARL. *MedleyDB*. http://medleydb.weebly.com/ (accessed 2026-12-14).
15. Spotify. *Basic Pitch repository and LICENSE*. https://github.com/spotify/basic-pitch (accessed 2026-12-14).
16. R. M. Bittner et al. *A Lightweight Instrument-Agnostic Model for Polyphonic Note Transcription and Multipitch Estimation*. ICASSP 2022. https://arxiv.org/abs/2203.09893 (accessed 2026-12-14).
17. MCTLab. *Omnizart repository and LICENSE*. https://github.com/Music-and-Culture-Technology-Lab/omnizart (accessed 2026-12-14).
18. MCTLab. *Omnizart: A General Toolbox for Automatic Music Transcription*. Zenodo 5769022. https://zenodo.org/records/5769022 (accessed 2026-12-14).
