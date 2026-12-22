# Model licences, attribution and provenance

The Drum Converter browser alpha runs two pretrained models. **The model assets
are licensed separately from the application source code.** This document
describes the model assets only; it does not add or change any licence for the
application source.

The application is free, non-commercial research software. It is not a product,
and it is distributed under the non-commercial policy in
[ADR-0001](../../docs/research/decisions/ADR-0001-noncommercial-distribution-policy.md).

Owner decision: on 2026-12-16 the repository owner approved **Option B** for the
non-commercial research alpha: both models may be hosted for the alpha. Weight
files are still never committed to this repository. The manifest records
`redistribution: "approved-noncommercial-alpha"` for that bounded approval.

Neither model licence resolves third-party training-data rights. Both models
are used as published, pretrained artifacts; this project does not retrain,
relicense or claim ownership of them.

## Open-Unmix drums core (`drums-core.onnx`)

| Field | Value |
| --- | --- |
| Upstream | Open-Unmix, `sigsep/open-unmix-pytorch` |
| Weights | `umxhq`, drums target, Zenodo record [3370489](https://zenodo.org/records/3370489), DOI [10.5281/zenodo.3370489](https://doi.org/10.5281/zenodo.3370489) |
| Code licence | MIT, `sigsep/open-unmix-pytorch` |
| Checkpoint | `drums-9619578f.pth`, 35,637,796 bytes, SHA-256 `9619578f885c54737cb0234f9f9a4a679ee4f31438fd77fd1dbe02bb16c2da0a` |
| Converted graph | `drums-core.onnx`, 35,638,364 bytes, SHA-256 `d62281c730631782421473afbad76229cfae5159ce175a69c29053c80c93fa3d` (recorded identity of this export) |
| Upstream licence | MIT for code and the published weights, as recorded in the Zenodo record's `mit-license` field |
| Training data | MUSDB18-HQ and other material; MUSDB18-HQ terms are non-commercial |
| Distribution scope | Hosted only for the free non-commercial alpha under ADR-0001; this is not a general redistribution approval |

**MIT notice.** The Open-Unmix code and the published `umxhq` weights are
distributed under MIT terms by their authors. The full upstream MIT text is at
<https://github.com/sigsep/open-unmix-pytorch/blob/v1.3.0/LICENSE>. Copyright
remains with the Open-Unmix authors. This project's ONNX export is a conversion
of those weights and is provided under the same MIT terms as the weights, with
the training-data caveat below.

Attribution: Open-Unmix, SigSep, <https://github.com/sigsep/open-unmix-pytorch>.

Training-data caveat: MIT covers the weights as published. It does not grant
rights to MUSDB18-HQ or to any other training material, and it does not resolve
third-party training-data claims.

## ADTOF (`adtof.onnx`)

| Field | Value |
| --- | --- |
| Upstream | ADTOF, `MZehren/ADTOF`, commit `b3968fb332f69b65ee07c089fc62f436503755db` |
| Code licence | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for repository content |
| Checkpoint | `Frame_RNN_adtofAll_0` data SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`; index SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f` |
| Converted graph | `adtof.onnx`; the TensorFlow-to-ONNX export is not byte-deterministic, so the manifest records the SHA-256 and size of the specific exported file |
| Upstream licence | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for repository content, including the checkpoint |
| Training data | Restricted, with no clear licence; separate and unresolved |
| Distribution scope | Non-commercial alpha only; the derived ONNX is shared under CC BY-NC-SA 4.0 terms |

**Attribution and share-alike.** The ADTOF ONNX file is derived from ADTOF
repository content. If it is redistributed, it is distributed under
**CC BY-NC-SA 4.0**: you must give appropriate credit to the ADTOF authors,
provide a link to the licence, indicate changes, use it for non-commercial
purposes only, and share adaptations under the same licence. The ONNX conversion
is a change: the TensorFlow checkpoint was exported to ONNX with `tf2onnx` and
opset 17. Copyright remains with the ADTOF authors.

Attribution: ADTOF, M. Zehren et al.,
<https://github.com/MZehren/ADTOF/tree/b3968fb332f69b65ee07c089fc62f436503755db>.

Training-data caveat: CC BY-NC-SA 4.0 covers the repository content as
published. It does not grant rights to the training data, which is restricted
and has no clear licence.

## Bundled runtime

ONNX Runtime Web 1.23.2 (`onnxruntime-web` and `onnxruntime-common`) is bundled
from `node_modules/onnxruntime-web/dist` under **MIT**, Copyright (c) Microsoft
Corporation. The lockfile and the upstream `v1.23.2` notice agree; the full text
ships in [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md).

## Not distributed: SCNet

SCNet is **evaluation-only**. Its code and author-confirmed weights are MIT, but
the MUSDB18-HQ training-data terms remain unresolved, and no SCNet artifact is
part of this alpha or this notice's distribution scope
([exploration](../../docs/research/records/2026-12-17-scnet-separation-model-exploration.md),
[ONNX export](../../docs/research/records/2026-12-21-scnet-onnx-export.md)).

## Provenance and conversion

| Step | Tool / version | Notes |
| --- | --- | --- |
| Acquire Open-Unmix drums checkpoint | `research/assets/assets.py` (`openunmix-umxhq-drums`) | Size and SHA-256 verified before use |
| Export drums core | `research/separation-strategy/reference_pipeline.py --targets drums --niter 0 --export-onnx` | torch 2.15.0+cpu, torchaudio 2.11.1+cpu, openunmix 1.3.0, onnx 1.23.2; dynamic frame constants rewritten; opset 17 |
| Acquire ADTOF source and checkpoint | `research/adtof/bootstrap_env.sh` | Pinned commit and checkpoint SHA-256 verified |
| Export ADTOF | `research/adtof/export_onnx.py` | TensorFlow 2.22.0, tf-keras 2.22.0, tf2onnx 1.17.0, onnx 1.23.2; opset 17 |

The reproducible entry point is
[`tools/export-models.sh`](tools/export-models.sh). It writes only to the
gitignored `model/` directory or an external work directory. The manifest is
written by [`tools/model-manifest.mjs`](tools/model-manifest.mjs) and records the
ONNX SHA-256 and size, source-checkpoint SHA-256, licence and licence URL,
attribution, training-data caveat and conversion tool versions for each model.

ADTOF ONNX serialisation is not byte-deterministic: identical inputs have
produced several byte sizes and checksums that are numerically equivalent. The
ONNX checksum in the manifest is therefore an identity for the specific
exported file, not a reproducible upstream constant.

## What this document does not claim

- It does not claim that either model licence resolves training-data rights.
- It does not relicense ADTOF or Open-Unmix content, or change the application
  source licence.
- It does not permit commercial use of the ADTOF-derived model or of weights
  derived from non-commercial training data.
