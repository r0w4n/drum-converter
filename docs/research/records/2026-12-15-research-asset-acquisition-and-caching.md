# Experiment: reproducible research asset acquisition and caching

- **Status:** complete
- **Owner / issue:** [r0w4n/drum-converter issue #101](https://github.com/r0w4n/drum-converter/issues/101)
- **Date:** 2026-12-15
- **Related decision:** [ADR-0001](../decisions/ADR-0001-noncommercial-distribution-policy.md)

## Hypothesis

If every dataset archive, checkpoint, weight file and source archive the blocked
experiments need is pinned in one manifest with URL, licence, access method, size
and SHA-256 where a primary source provides one, and one CLI verifies a payload
before exposing it in a reusable cache, then "asset unavailable" failures become
either a one-command fetch or an explicit refusal. The hypothesis holds if the
manifest covers the listed assets, the CLI lists, fetches, verifies, caches and
reports them, a checksum mismatch and an unacknowledged gated asset are refused,
cache reuse works without the source, and the offline tests pass.

## Baseline

Before this change there was no shared acquisition layer. Each experiment carried
its own instructions: `curl` snippets in `research/velocity/README.md` and
`research/baseline/README.md` for BabySlakh and Groove MIDI, the HTTP-range
`research/velocity/fetch_groove_subset.py`, `research/separation-strategy/fetch_mdb_pinned.py`,
`git clone` for ADTOF, and `TORCH_HOME` downloads for Demucs and Open-Unmix. The
blocked velocity (#83) and demo (#94) tasks failed because ADTOF
weights/TensorFlow and Groove audio were not available in their run environments.

There is no numeric baseline metric: the baseline is the absence of a manifest, a
cache contract and offline tests. The existing records, committed benchmark
manifests and scripts are the source of every pinned value below.

## Change

One enabling change, with no existing file modified:

- `research/assets/assets.json`: a schema-versioned manifest with 12 entries
  covering BabySlakh 16k, Groove MIDI-only and Groove audio, MDB Drums, ADTOF
  source plus both checkpoint files, Demucs `htdemucs` and the four Open-Unmix
  `umxhq` weights. Each entry has URL, licence, access method, size, SHA-256 (or
  an explicit null with a reason), source evidence and intended consumers.
- `research/assets/assets.py`: a standard-library CLI with
  `list`, `fetch NAME`, `verify` and `doctor`. It downloads atomically into an
  external cache, verifies size and SHA-256 before the final rename, reuses a
  verified entry, refuses gated assets without acknowledgement plus a local path,
  and refuses any asset without a pinned checksum.
- `research/assets/README.md`: cache layout, one-command consumer recipes for
  velocity, demo, ADTOF, Demucs and Open-Unmix, disk bounding and licence handling.
- `research/assets/tests/`: 20 offline tests and one tiny ASCII fixture.

No model was run, no dataset was downloaded and no research record was edited.

## Dataset and model versions

| Item | Name | Version / checksum | Licence | Split |
| --- | --- | --- | --- | --- |
| Dataset | BabySlakh 16k | Zenodo 4603870; 882,818,115 B; SHA-256 `6490dc83d8b59ccbe7e9e0304023af8e585d2065f9a5f5921952a273fac4a9b0` | CC BY 4.0 | research corpus; split policy in `benchmark/manifests/babyslakh.manifest.json` |
| Dataset | Groove MIDI-only | v1.0.0; 3,260,318 B; SHA-256 `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e` | CC BY 4.0 | official split recorded in `benchmark/manifests/groove-midi.manifest.json` |
| Dataset | Groove audio | v1.0.0; 5,111,599,714 B; no whole-archive SHA-256 (never downloaded whole) | CC BY 4.0 | bounded HTTP-range subset only |
| Dataset | MDB Drums | commit `b29e2d63c3a023506f4bf353c5b2e8a558eed135`; 1,480,096,337 B; SHA-256 `e797b2c8548e62433b8dcc2cecf018c23c441ece238b2ab086a6466e34abc0e3` | CC BY-NC-SA 4.0 | MIREX 2017 test split |
| Source | ADTOF checkout | commit `b3968fb332f69b65ee07c089fc62f436503755db`; archive SHA-256 `dceac326b4e8fcb017254adb277f7be81cbd30771dc099c5750ba8c04bdd4751`; size not pinned | CC BY-NC-SA 4.0 | n/a |
| Transcription model | ADTOF checkpoint | data 5,419,973 B SHA-256 `ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779`; index 8,569 B SHA-256 `3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f` | CC BY-NC-SA 4.0 | pretrained |
| Separation model | Demucs `htdemucs` | `955717e8-8726e21a.th`; 84,141,911 B; SHA-256 `8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4` | unstated upstream (code MIT) | pretrained |
| Separation model | Open-Unmix `umxhq` | four files, 35,637,796 B each; SHA-256 drums `9619578f885c54737cb0234f9f9a4a679ee4f31438fd77fd1dbe02bb16c2da0a`, bass `8d85a5bd3f996a8867fca0e8442e077e5a3f5ec747a6112742452a8f347b39c8`, other `b52fbbf76479e752bd72e02304c602ac7802aa5bfbfb9cd12054b2695d5093ab`, vocals `b62c91cedbc7a066f1778ead5b5cecb377aa3a46a31af1cce7c5c8769339d083` | MIT weights; MUSDB18-HQ training data non-commercial | pretrained |

No audio or model was loaded here, so there is no development, validation or
held-out split to leak. The manifest records the split policy of each consumer but
does not change it.

## Parameters

- Cache resolution: `--cache-dir`, then `DRUM_ASSETS_CACHE`, then
  `$RUNNER_TEMP/drum-converter-assets`, then the system temp directory.
- Cache layout: `<cache>/<asset-name>/<filename>`; the cache is always outside
  the checkout.
- Atomic install: write to a hidden `.part` file in the destination directory,
  verify size, then SHA-256, then `os.replace`; delete the partial file on any
  failure.
- Reuse: an existing entry is re-hashed. A valid entry is reused without touching
  the source; an invalid entry is refused unless `--force` is passed.
- Access methods: `direct`, `acknowledgement`, `local-only`.
  `acknowledgement` requires `--acknowledge-licence` and `--from-local PATH`;
  `local-only` requires `--from-local PATH`.
- Verification policy: an asset with `sha256: null` is refused rather than
  trusted. The Groove audio entry is subset-only for this reason.
- Manifest schema: version 1; required fields `name`, `description`, `kind`,
  `url`, `filename`, `access`, `licence`, `size_bytes`, `sha256`,
  `intended_consumers`, `source_evidence`; names match `[a-z0-9][a-z0-9-]*`.
- Download timeout: 60 s. No seeds or thresholds apply because no model runs.

## Execution environment

- Code commit: `7df8e2c` (clean base snapshot for this task)
- OS / hardware: Linux CI runner
- Browser and version (if applicable): n/a, no browser code
- Runtime: CPython 3.14.4, standard library only
- Dependencies and versions: none beyond the Python standard library
- Exact commands: recorded in the Exact commands section below

## Exact commands

```bash
python3 -m unittest discover -s research/assets/tests -v
python3 research/assets/assets.py list
DRUM_ASSETS_CACHE=/tmp/opencode/assets-cache python3 research/assets/assets.py doctor
DRUM_ASSETS_CACHE=/tmp/opencode/assets-cache python3 research/assets/assets.py verify
python3 scripts/lint_research_records.py
python3 scripts/lint_research_records.py --strict docs/research/records/2026-12-15-research-asset-acquisition-and-caching.md
```

## Metrics

| Metric | Definition | Baseline | Change | Delta |
| --- | --- | --- | --- | --- |
| Required assets covered | Manifest entries for the assets listed by the issue | 0 | 12 | +12 |
| Offline tests passing | `unittest` cases under `research/assets/tests` | 0 | 20 | +20 |
| Checksum-mismatch refusal | Test that a wrong SHA-256 leaves no exposed file | absent | 1 | +1 |
| Cache-reuse demonstration | Test that a second fetch succeeds after the source is deleted | absent | 1 | +1 |
| Gated refusal | Test that acknowledgement and local path are both required | absent | 1 | +1 |
| No-network fetch | Test using a `file://` fake asset | absent | 1 | +1 |
| Payloads committed | Bytes of non-metadata fixtures in the repository | 0 | 34 B ASCII fixture | +34 B |
| Known pinned payload bytes | Sum of the manifest sizes that are known | 0 | 7,709,896,121 B | +7,709,896,121 B described, 0 downloaded |
| Real downloads performed | Network payload fetches in this run | 0 | 0 | 0 |

Download times are not reported because no payload was downloaded. Sizes are
from the committed manifests, dated records and Zenodo metadata, not re-measured
here.

## Regressions

None observed. No existing record, script, workflow or test was edited, so no
existing assertion changed. The real manifest loads under the strict schema, the
CLI refuses unverified and gated payloads, and the offline suite passes. The only
added payload is the 34-byte ASCII test fixture.

## Results

`python3 -m unittest discover -s research/assets/tests -v` ran 20 tests and
reported `OK` in 0.042 s. The suite proves:

- The real manifest covers all 12 required names, records MDB Drums as
  `acknowledgement`, leaves Groove audio without a whole-archive checksum but
  with a documented subset strategy, and gives every asset a consumer and source.
- Missing fields, duplicate names, an unknown access method, a malformed
  checksum, a zero size, empty consumers and an unsupported schema version are
  rejected.
- A `file://` fake asset is fetched and verified with no network.
- A second fetch after deleting the source reports `reused`, proving cache reuse.
- A wrong SHA-256 or size is refused, exits 1 and leaves neither the final file
  nor a `.part` file behind.
- An invalid cached entry is refused until `--force` replaces it.
- An asset with no pinned checksum is refused.
- A gated asset is refused without `--acknowledge-licence`, then without
  `--from-local`, and succeeds only with both; a local-only asset needs a path.
- `verify` distinguishes `ok`, `missing` and `invalid`, and unnamed missing
  assets are tolerated.

`python3 research/assets/assets.py list` prints all 12 entries with access,
cache status, size, checksum prefix and licence. `doctor` on a scratch cache
reports the manifest path, schema 1, 12 assets, a writable cache, 0 cached and 0
invalid, and notes the Groove subset strategy and the MDB acknowledgement.
`verify` on the empty cache reports all 12 as `missing` and exits 0.

No real payload was fetched, so the HTTPS transport and upstream availability
are not demonstrated by this run.

## Limitations

- Only the local `file://` acquisition path is tested; the HTTPS download path
  was not exercised because no real payload was fetched here.
- A SHA-256 pins integrity, not provenance: it cannot prove the upstream file is
  the publisher's intended artifact.
- Groove audio has no whole-archive checksum and is deliberately subset-only.
  The ADTOF source archive has no pinned size because codeload returns a chunked
  response without Content-Length.
- Sizes and checksums are transcribed from existing manifests, records and
  Zenodo metadata; they were not independently re-measured.
- The gated MDB Drums payload was not fetched, and no consumer experiment was run
  end to end; the consumer recipes are documented, not executed.
- The cache is disposable and unencrypted; it inherits the runner's filesystem
  permissions and must stay outside the checkout.

## Adoption recommendation

Adopt as the shared acquisition entry point for the velocity and demo work that
was blocked, and for ADTOF, Demucs and Open-Unmix experiments. Keep payloads out
of git and keep the gated and non-commercial licences visible in the manifest.
Repeat the HTTPS path once network access is available in a run, and add new
pinned entries when a consumer needs them. This is research tooling only: it
adopts no model or dataset for the product and does not change any licence
conclusion.
