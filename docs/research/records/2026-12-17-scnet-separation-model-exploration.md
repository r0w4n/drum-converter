# Experiment: SCNet as an in-browser separation candidate

- **Status:** partial - the licence and provenance question is answered from primary sources; an ONNX export attempt was made and did not produce an ONNX file, so the browser prototype, MDB Drums quality, runtime, memory and iPad envelope remain unmeasured.
- **Owner / issue:** [r0w4n/drum-converter#132](https://github.com/r0w4n/drum-converter/issues/132)
- **Date:** 2026-12-17
- **Related decision:** [`ADR-0004-separation-model-strategy.md`](../decisions/ADR-0004-separation-model-strategy.md) (proposed), [`ADR-0001-noncommercial-distribution-policy.md`](../decisions/ADR-0001-noncommercial-distribution-policy.md) (accepted), [`ADR-0003-browser-runtime-and-delivery-architecture.md`](../decisions/ADR-0003-browser-runtime-and-delivery-architecture.md) (proposed)
- **Related records:** [`2026-12-14-separation-alternatives-browser-viability.md`](2026-12-14-separation-alternatives-browser-viability.md), [`2026-12-16-model-export-and-licence-provenance.md`](2026-12-16-model-export-and-licence-provenance.md)

## Hypothesis

SCNet is a credible replacement for Open-Unmix only if all four of these hold: its pretrained weights are redistributable under a permissive licence; its graph exports to ONNX and runs in `onnxruntime-web` within the proposed browser budgets; it separates drums better than Open-Unmix on the same MDB Drums evaluation set; and it degrades gracefully rather than crashing on an iPad-sized device. This is falsifiable per clause. Only the first clause is evaluated here, and it is supported with a training-data caveat. The remaining clauses need the bounded prototype described under [Adoption recommendation](#adoption-recommendation).

## Baseline

Recorded, not re-run here:

| Baseline | Value | Source |
| --- | --- | --- |
| Open-Unmix `umxhq`, drums core ONNX | 35,637,614 B, 87.8 ms WASM inference for a 3 s clip, 134.5 MB WASM memory | [separation alternatives](2026-12-14-separation-alternatives-browser-viability.md) |
| Open-Unmix `umxhq`, MDB Drums (3 tracks) | drums SI-SDR -12.22 dB, drumless 2.65 dB, residual drums -13.27 dB, non-drum LSD 9.73 dB | same record |
| Demucs `htdemucs`, MDB Drums (3 tracks) | drums SI-SDR -10.58 dB, drumless 2.52 dB, residual drums -19.01 dB, non-drum LSD 9.36 dB | [MDB 3-track baseline](2026-12-14-mdb-drums-separation-transcription-baseline.md) |
| Open-Unmix `umxhq`, published MUSDB18 SDR, drums | 6.04 dB | Open-Unmix model card, as cited in the separation alternatives record |

The Open-Unmix and Demucs rows use the same metric code and the same MDB manifest. The published MUSDB18 values are a different benchmark and must not be averaged with the MDB values.

## Change

The candidate separation-model family is SCNet instead of Open-Unmix or Demucs. No repository code, model or pipeline was changed. This record adds the verified licence and provenance evidence and a bounded plan; it does not substitute the model.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | MDB Drums (MedleyDB subset, MIREX 2017 test) | Not used here: no audio was processed in this task; the manifest is pinned in the existing MDB records | CC BY-NC-SA 4.0 | held-out evaluation |
| Dataset | MUSDB18-HQ | Used upstream for SCNet training; not accessed here | Non-commercial / educational per the existing dataset survey | upstream training only |
| Separation code | `starrytong/SCNet` official implementation | Commit `5d95bf96b19c3eede63248d171efeca8e3abb948` (2025-09-08) | MIT (`LICENSE`, copyright 2024 starrytong) | not applicable |
| Separation model | SCNet base checkpoint | Google Drive file ID `1CdEIIqsoRfHn1SJ7rccPfyYioW3BlXcW` from the official README; downloaded here, 42,434,545 B, SHA-256 `f8aff3bc8dd816aad392800d9d69519add719a2fbd22550af6f8cb2138d25ff5` | MIT for the released weights per the author's written statement; trained on MUSDB18-HQ | pretrained |
| Separation model | SCNet-large checkpoint | Google Drive link in the official README; no checksum is published there | MIT for the released weights per the author's written statement; trained on MUSDB18-HQ | pretrained |
| Runtime | `onnxruntime-web` | 1.23.2, pinned by the browser demo's `package-lock.json` | Apache-2.0 | not applicable |
| ONNX export | None official | Upstream publishes no ONNX file; third-party exports exist but were not validated here | Not verified for those exports | not applicable |

No development, validation or held-out audio split was touched. No weights, audio or ONNX file were added to the repository.

## Parameters

Official SCNet configuration read from `conf/config.yaml` at the pinned commit:

- Sample rate 44,100 Hz, stereo, 11 s training segments with a 1 s shift, four sources (`drums`, `bass`, `other`, `vocals`).
- STFT 4096-point FFT, 1024 hop, 4096 window, normalised input.
- Base `dims` `[4, 32, 64, 128]`, three sparse down/up-sampling bands with strides `[1, 4, 16]`, six dual-path RNN layers.
- The paper reports 10.08 M parameters for SCNet and 41.2 M for SCNet-large.

Proposed browser prototype parameters for the follow-up (not run here): fp32 and int8 ONNX exports of the official base checkpoint; the product's existing 30 s separation chunks with 2 s overlap; `onnxruntime-web` 1.23.2 single-thread WASM as the mandatory path and WebGPU only where an adapter-backed session actually completes; the same 11 MDB Drums test tracks, manifest and metric code used for the Demucs and Open-Unmix runs.

## Execution environment

- Code commit: `46c395e` (this task's checkout; the trusted workflow owns branches and commits).
- OS / hardware: Linux x86_64, 4 vCPU, 15 GiB RAM, Central AI Workflow runner.
- Browser and version: none - no browser test ran in this task.
- Runtime: a later revision attempt installed `torch` 2.16.0+cpu (CPU wheel), `onnx`, `onnxruntime`, `onnxscript`, `numpy`, `soundfile`, `einops`, `pyyaml` and `gdown` in a virtual environment under the runner temp directory, fetched the pinned SCNet commit, and re-downloaded the base checkpoint (SHA-256 matched the value above). The ONNX export did not complete (see [Results](#results)); no audio was processed.
- Dependencies and versions: no ML dependency was installed. The browser demo pins `onnxruntime-web` 1.23.2.
- Exact command(s): the primary-source retrieval and record-lint commands are listed in the code block below.

```bash
# Primary sources retrieved on 2026-12-17 (equivalent to the fetches made during the task).
curl -s https://raw.githubusercontent.com/starrytong/SCNet/main/README.md
curl -s https://raw.githubusercontent.com/starrytong/SCNet/main/LICENSE
curl -s https://raw.githubusercontent.com/starrytong/SCNet/main/conf/config.yaml
curl -s https://api.github.com/repos/starrytong/SCNet/commits/main
curl -s https://api.github.com/repos/starrytong/SCNet/issues/35
curl -s https://api.github.com/repos/starrytong/SCNet/issues/35/comments
curl -s https://arxiv.org/abs/2401.13276
curl -s https://ar5iv.labs.arxiv.org/html/2401.13276
# Checkpoint provenance (downloaded to RUNNER_TEMP, never committed).
gdown 1CdEIIqsoRfHn1SJ7rccPfyYioW3BlXcW -O scnet-base.th
sha256sum scnet-base.th
# Record lint.
python3 scripts/lint_research_records.py
python3 scripts/lint_research_records.py --strict docs/research/records/2026-12-17-scnet-separation-model-exploration.md
```

The revision's export attempt used this environment (all under the runner temp directory, none committed):

```bash
python3 -m venv scnet-venv
scnet-venv/bin/pip install torch==2.16.0+cpu onnx onnxruntime onnxscript numpy soundfile einops pyyaml gdown
curl -sL https://codeload.github.com/starrytong/SCNet/tar.gz/5d95bf96b19c3eede63248d171efeca8e3abb948 -o scnet.tar.gz && tar xzf scnet.tar.gz
scnet-venv/bin/gdown 1CdEIIqsoRfHn1SJ7rccPfyYioW3BlXcW -O scnet-base.th
# Load SCNet() with the official config defaults, load best_state, then:
torch.onnx.export(model, (torch.randn(1, 2, 132300),), "scnet-base-fp32.onnx",
                  opset_version=17, input_names=["mixture"], output_names=["stems"],
                  do_constant_folding=True, dynamo=False)  # and separately dynamo=True
```

## Reproducibility

- Random seeds: not applicable because no model ran.
- Number of runs and aggregation: one documentary review; no measurements to aggregate.
- Raw artifacts and logs location: the primary-source text is public at the URLs above. No artifact was generated.
- Steps for another agent to reproduce: fetch the URLs with the commands above and confirm the `LICENSE`, the README checkpoint links and the author's 2026-07-17 comment in issue #35. Then run the prototype commands listed under [Adoption recommendation](#adoption-recommendation).
- Known nondeterminism: upstream issue comments and Google Drive files can change; the commit hash pins the code, and the base checkpoint is pinned by the recorded SHA-256.

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Code licence | SPDX terms in the official repository `LICENSE` | Not recorded for SCNet | MIT | Verified from primary source |
| Weight licence | Written statement by the weights' copyright holder | Not recorded for SCNet | MIT for SCNet and SCNet-large, including ONNX conversions, with attribution | Verified in issue #35 on 2026-07-17 |
| Training-data terms | Terms of the dataset named by the authors | MUSDB18-HQ is non-commercial / educational | SCNet was trained on MUSDB18-HQ (README and paper) | Unresolved; no change |
| Published separation quality | museval SDR on MUSDB18-HQ test | Open-Unmix `umxhq` drums 6.04 dB | SCNet drums 10.51 dB; SCNet-large drums 10.98 dB (paper Table 2) | +4.47 dB for SCNet vs the Open-Unmix published value; different models, benchmark and evaluation code |
| Model size | Parameter count, then serialized ONNX bytes | Open-Unmix drums core 35,637,614 B ONNX | 10.08 M parameters (SCNet), 41.2 M (SCNet-large); base checkpoint 42,434,545 B | ONNX byte sizes, including the claimed int8 sizes, were not measured here |
| Browser latency / memory | WASM inference time and `WebAssembly.Memory` after the run | Open-Unmix 87.8 ms / 134.5 MB | Not measured | Unverified |
| MDB Drums quality | Same metric code and manifest as the baselines | Open-Unmix drums SI-SDR -12.22 dB | Not measured | No comparison |
| iPad envelope | Whether conversion completes without a tab crash on iPad-class memory | Not measured | Not measured | Unverified |

## Regressions

None observed. No code, model or pipeline changed, so there is no guard metric to regress. The unresolved training-data terms are a pre-existing licensing uncertainty, not a measured regression.

## Results

**Verified from primary sources:**

- The official SCNet implementation is `starrytong/SCNet`, MIT-licensed in its `LICENSE` file (copyright 2024 starrytong), at commit `5d95bf96b19c3eede63248d171efeca8e3abb948`.
- The base checkpoint downloaded from the README's Google Drive link is 42,434,545 B with SHA-256 `f8aff3bc8dd816aad392800d9d69519add719a2fbd22550af6f8cb2138d25ff5`, confirming the value third parties reported in issue #35. The file was kept in the runner temp directory and was not committed.
- The README distributes the base checkpoint and the SCNet-large checkpoint through Google Drive links. It states the checkpoint was trained on the MUSDB dataset.
- In [issue #35](https://github.com/starrytong/SCNet/issues/35), the repository owner `starrytong` wrote on 2026-07-17: "I confirm that the released SCNet and SCNet-large pretrained weights are distributed under the MIT License, consistent with the source code. You are welcome to redistribute the original checkpoints and format-converted versions, including ONNX exports, as part of your MIT-licensed tool, with appropriate attribution." This is the primary evidence behind the issue's "author-confirmed 2026" claim.
- The paper ([arXiv:2401.13276](https://arxiv.org/abs/2401.13276), ICASSP 2024) reports 9.0 dB mean SDR on MUSDB18-HQ without extra data, with drums SDR 10.51 dB; SCNet-large reaches 9.69 dB mean and 10.98 dB drums (Table 2). It also reports CPU RTF 0.669 for SCNet against 1.38 for HT Demucs, and 10.08 M parameters (41.2 M for the large version).
- The same issue thread contains later unanswered follow-ups asking whether the MIT grant covers commercial use and how MUSDB18-HQ's non-commercial terms apply to the trained weights. No author reply resolves those questions.

**Unverified claims from the issue text:**

- The int8 ONNX size (~12.9 MB), the drums SDR ~9.44 dB and the SCNet-large ~45 MB / 10.27 dB figures have no primary source recorded here. The parameter counts make the int8 size arithmetically plausible (roughly one byte per parameter plus overhead), and the lower SDR could be a quantised measurement, but neither was reproduced. The paper's float drums SDR is 10.51 dB, not 9.44 dB.

**Export attempt (revision, negative result):**

- With the pinned SCNet code and base checkpoint loaded (`missing 0 unexpected 0`), the PyTorch forward pass produced `(1, 4, 2, 132300)` for a 3 s stereo input.
- The TorchScript ONNX exporter (`torch.onnx.export(..., dynamo=False, opset_version=17)`) failed with `torch.onnx.errors.SymbolicValueError: STFT does not currently support complex types`, raised at the model's `torch.stft(..., return_complex=True)` path. No ONNX file was written.
- The dynamo exporter (`dynamo=True`, `onnxscript` installed) did not finish within the 5-minute command budget and was killed (exit 124). No ONNX file was written.
- Because no fp32 ONNX file existed, int8 dynamic quantization and any `onnxruntime-web` session were not attempted. The export needs model-code changes (a real-valued STFT/ISTFT representation or an exporter-compatible rewrite) before it can be measured.

**Not run:**

- No `onnxruntime-web` session, no WebGPU probe, no MDB Drums separation, no drumless play-along judgement and no iPad/Safari test. This record makes no claim about them.

## Limitations

- This is a documentary review. It measures no separation quality, latency, memory or compatibility, so it cannot by itself justify replacing Open-Unmix.
- The paper's SDR values are on MUSDB18-HQ, the same corpus SCNet trained on (its official test split, but still the same dataset), and use museval SDR rather than the repository's SI-SDR-based drum metrics. They are not comparable to the MDB Drums numbers.
- MIT on the weights does not resolve the training-data rights. MUSDB18-HQ is non-commercial / educational, and the author has not answered the downstream questions about it. This is the same class of unresolved legal question recorded for Open-Unmix's MUSDB-derived weights, so SCNet does not remove that risk.
- The checkpoint checksum is now verified (see [Results](#results)), but the claimed int8 ONNX size and quality were not reproduced: the export attempt failed before an ONNX file existed, so no browser, latency, memory or MDB measurement could follow.
- Third-party ONNX exports (for example the MIT `demixr/scnet-executorch` release and the Hugging Face `nero23123/tymbra-scnet` file) exist, but their weights provenance and numerical parity were not validated here.
- The issue's browser and iPad claims are about ONNX Runtime Web and Safari support, which change over time and were not checked against current vendor documentation or hardware in this task.
- Only one checkpoint family and one paper revision were reviewed.

## Adoption recommendation

**No-go on replacing Open-Unmix today; go for a bounded prototype.** The licence clause is now satisfied for the weights (MIT, author-confirmed, ONNX redistribution allowed with attribution), which is stronger than most separation candidates recorded so far. But there is no browser, memory, latency, MDB-quality or iPad evidence, and the MUSDB18-HQ training-data question remains open exactly as it does for Open-Unmix. On the paper's published MUSDB18 numbers SCNet is clearly the stronger separator, so the prototype is worth doing.

Exact next experiment, in order:

1. Export the official base checkpoint to ONNX (fp32 and int8) outside the checkout, publish SHA-256 for both the checkpoint and the exports, and check numerical parity against PyTorch on the fixed synthetic clip.
2. Run the exports in `onnxruntime-web` 1.23.2 single-thread WASM on the browser demo's 3 s synthetic clip and record load time, inference time and WASM memory against the Open-Unmix baseline (35.6 MB, 87.8 ms, 134.5 MB for the drums core).
3. Score drums, drumless, residual drums and non-drum LSD on the same 11 MDB Drums test tracks with the existing metric code, then compare transcription macro F1 from the SCNet stem against the mixture and the Open-Unmix stem.
4. Judge drumless usability for play-along (how quiet the drums are and how much the music is damaged), not just SDR.
5. Only then test an iPad/Safari envelope and decide whether the product is convert-on-desktop, practise-on-iPad, or both.
