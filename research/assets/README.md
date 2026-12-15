# Research asset acquisition and caching

Reproducible acquisition, verification, caching and reuse of the datasets,
model weights and source archives the research experiments need. Metadata only:
no payload is stored in this repository.

- `assets.json` is the machine-readable manifest.
- `assets.py` is the CLI (`list`, `fetch`, `verify`, `doctor`).
- `tests/` holds the offline tests and the tiny fake fixture.

The dated record is
[`docs/research/records/2026-12-15-research-asset-acquisition-and-caching.md`](../../docs/research/records/2026-12-15-research-asset-acquisition-and-caching.md).

## Manifest coverage

| Asset | Licence | Access | Size (B) | SHA-256 pinned | Intended consumers |
| --- | --- | --- | --- | --- | --- |
| `babyslakh-16k` | CC BY 4.0 | direct | 882,818,115 | yes | velocity, baseline, benchmark |
| `groove-midi-only` | CC BY 4.0 | direct | 3,260,318 | yes | velocity, benchmark |
| `groove-audio` | CC BY 4.0 | direct | 5,111,599,714 | no (archive never fully downloaded) | velocity (range subset) |
| `mdb-drums-archive` | CC BY-NC-SA 4.0 | acknowledgement | 1,480,096,337 | yes | mdb-drums, separation, Open-Unmix, Demucs |
| `adtof-source` | CC BY-NC-SA 4.0 | direct | not pinned | yes | ADTOF, baseline, mdb-drums |
| `adtof-checkpoint-data` | CC BY-NC-SA 4.0 | direct | 5,419,973 | yes | ADTOF, baseline, mdb-drums |
| `adtof-checkpoint-index` | CC BY-NC-SA 4.0 | direct | 8,569 | yes | ADTOF, baseline, mdb-drums |
| `demucs-htdemucs` | unstated upstream (code MIT) | direct | 84,141,911 | yes | Demucs, baseline, mdb-drums |
| `openunmix-umxhq-drums` | MIT weights; MUSDB18-HQ training data non-commercial | direct | 35,637,796 | yes | Open-Unmix, demo, separation |
| `openunmix-umxhq-bass` | as above | direct | 35,637,796 | yes | Open-Unmix, demo, separation |
| `openunmix-umxhq-other` | as above | direct | 35,637,796 | yes | Open-Unmix, demo, separation |
| `openunmix-umxhq-vocals` | as above | direct | 35,637,796 | yes | Open-Unmix, demo, separation |

Every entry also records its URL, source evidence and consumer list. Sizes and
checksums come from the committed benchmark manifests, the dated research
records, or the primary Zenodo metadata; they are never estimated. `null`
means "not verified", with a `size_note`/`checksum_note` explaining why.

## Cache location and layout

The cache is always outside the checkout:

```text
$DRUM_ASSETS_CACHE/<asset-name>/<filename>
```

`DRUM_ASSETS_CACHE` overrides the location; otherwise the cache is
`$RUNNER_TEMP/drum-converter-assets`, falling back to the system temp
directory. `--cache-dir PATH` overrides it per command.

Files appear only after the size and SHA-256 have been verified: a download
goes to a hidden `.part` file in the same directory and is atomically renamed
on success. A mismatch deletes the partial file and exits non-zero, so a
truncated or corrupted payload is never exposed under the final name.

## CLI

```bash
# What is pinned, and what is already cached?
python3 research/assets/assets.py list
python3 research/assets/assets.py list --json

# Fetch and verify one or more assets (reuses a verified cache entry).
python3 research/assets/assets.py fetch babyslakh-16k
python3 research/assets/assets.py fetch adtof-source adtof-checkpoint-data adtof-checkpoint-index

# Re-hash cached assets. Named assets must exist; unnamed ones may be missing.
python3 research/assets/assets.py verify
python3 research/assets/assets.py verify babyslakh-16k

# Environment, cache and per-asset status.
python3 research/assets/assets.py doctor
```

Exit codes are `0` success, `1` an asset/verification/refusal failure or an
invalid manifest, and `2` an `argparse` usage error.

## One-command usage per consumer experiment

Set a cache once, then run the relevant line.

```bash
export DRUM_ASSETS_CACHE="${RUNNER_TEMP:-/tmp}/drum-converter-assets"
```

| Consumer | One command | Then |
| --- | --- | --- |
| Velocity (BabySlakh) | `python3 research/assets/assets.py fetch babyslakh-16k` | extract and run `research/velocity/run_baseline.py` |
| Velocity (Groove MIDI) | `python3 research/assets/assets.py fetch groove-midi-only` | unzip, then use the bounded audio subset below |
| Demo (`demo/drum-converter-browser`) | `python3 research/assets/assets.py fetch openunmix-umxhq-drums openunmix-umxhq-bass openunmix-umxhq-other openunmix-umxhq-vocals adtof-checkpoint-data adtof-checkpoint-index` | export the ONNX models as `demo/drum-converter-browser/README.md` describes |
| ADTOF (`research/adtof`) | `python3 research/assets/assets.py fetch adtof-source adtof-checkpoint-data adtof-checkpoint-index` | extract the source and place the checkpoint pair as `adtof/models/Frame_RNN_adtofAll_0` |
| Demucs (`research/demucs`) | `python3 research/assets/assets.py fetch demucs-htdemucs` | point `TORCH_HOME`/`get_model` at the cached file |
| Open-Unmix (`research/separation-alternatives`) | `for t in drums bass other vocals; do python3 research/assets/assets.py fetch "openunmix-umxhq-$t"; done` | set `TORCH_HOME` to the cache and run the script |
| MDB Drums (gated) | `python3 research/assets/assets.py fetch mdb-drums-archive --acknowledge-licence --from-local "$MDB_ARCHIVE"` | extract, then use `research/mdb-drums/` |

The Groove audio archive is deliberately not fetchable by `fetch`: no
whole-archive SHA-256 is pinned because the 5.1 GB payload was never downloaded
whole. Use the bounded range-subset script instead:

```bash
mkdir -p "$DRUM_ASSETS_CACHE/groove-midi"
unzip -q "$DRUM_ASSETS_CACHE/groove-midi-only/groove-v1.0.0-midionly.zip" \
  -d "$DRUM_ASSETS_CACHE/groove-midi"
python3 research/velocity/fetch_groove_subset.py \
  --info-csv "$DRUM_ASSETS_CACHE/groove-midi/groove/info.csv" \
  --out-dir "$DRUM_ASSETS_CACHE/groove-subset" --count 24
```

Its per-member SHA-256 values and selection policy are written to
`selection.json`; the expanded selection is committed at
`research/velocity/results/groove-subset-expanded-selection.json`.

## Bounding disk use

The pinned payloads total about **7.18 GiB** (about 2.42 GiB without the Groove
audio archive): Groove audio 4.9 GiB, MDB Drums 1.4 GiB, BabySlakh 842 MiB,
Open-Unmix 136 MiB, Demucs 80 MiB, ADTOF checkpoint 5.2 MiB, Groove MIDI 3.1 MiB.
The ADTOF source archive has no pinned size.

```bash
du -sh "$DRUM_ASSETS_CACHE"/*
rm -rf "$DRUM_ASSETS_CACHE/groove-audio"      # drop one entry
export DRUM_ASSETS_CACHE=/tmp/bounded-assets # or use a smaller/scratch cache
```

- Fetch only what a run needs; `fetch` accepts an explicit asset list.
- Prefer the HTTP-range Groove subset over the full audio archive.
- Archives stay compressed in the cache; extract into a separate work dir and
  delete that work dir when done.
- The cache is disposable: `verify` re-checks anything reused, so a wiped
  entry is simply fetched again.

## Licence handling

- `direct` assets are publicly downloadable, but that does not mean
  unrestricted: ADTOF is CC BY-NC-SA 4.0 and the Demucs weight terms are
  unstated. Check the licence noted by `list` before use.
- `acknowledgement` assets (MDB Drums) are refused unless
  `--acknowledge-licence` is passed and a locally obtained payload is supplied
  with `--from-local`. The CLI never downloads a gated payload and never
  bypasses an access agreement.
- Non-commercial research use follows
  [`ADR-0001`](../../docs/research/decisions/ADR-0001-noncommercial-distribution-policy.md).
  MIT code or weights do not clear non-commercial training data; product use
  still needs legal review.
- An asset with no pinned SHA-256 is refused rather than trusted.

## Tests

```bash
python3 -m unittest discover -s research/assets/tests -v
```

The 20 offline tests cover manifest schema rejection, checksum and size
mismatch, cache reuse with the source removed, gated refusal, local-only access,
missing-checksum refusal, verify states and the real manifest's required
coverage. `tests/fixtures/fake-asset.bin` is the only payload in the repository.

## Limitations

- A SHA-256 pins integrity, not provenance: it proves the bytes match the
  recorded value, not that the upstream file is what its publisher intended.
- The Groove audio archive and the ADTOF source archive have no pinned size;
  Groove audio also has no whole-archive checksum.
- No asset is downloaded by the test suite, so the network path itself
  (`urllib` over HTTPS) is exercised only by real fetches, not unit tests.
- Sizes are recorded from manifests/records/Zenodo metadata, not re-measured
  here; a changed upstream artifact is detected by the checksum, not the size.
