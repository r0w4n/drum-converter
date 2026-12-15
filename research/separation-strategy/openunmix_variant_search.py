#!/usr/bin/env python3
"""Bounded one-variable variants of the drums-only Open-Unmix separation.

This script keeps the MDB protocol of ``openunmix_mdb_quality.py`` (same
manifest, same reference definition, same ``drum_bench`` metrics and the same
alignment auxiliary rule) and changes one hypothesis factor per variant, with
the joint EM/residual variant kept only as a combined check:

- ``baseline``: the recorded protocol (stereo mixture), drums-only ``niter=0``,
  magnitude estimate with mixture phase.
- ``mono_downmix``: the same algorithm after averaging the mixture to mono.
- ``wiener_niter1``: one EM (Wiener) iteration on the single drums target,
  keeping ``mixture - drums`` as the drumless estimate (isolates H1).
- ``wiener_residual``: the residual target is formed from the mixture with no
  EM iteration, and the drumless estimate is that residual target (isolates
  H3). Because ``filtering.wiener`` is linear here, this is an identity check
  for the residual-target formation alone.
- ``wiener_niter1_residual``: one EM iteration together with the residual
  target (a joint H1+H3 check, not a one-variable test).
- ``ratio_mask_p1``: replace the magnitude-with-mixture-phase reconstruction
  by the ratio mask ``|drums_hat| / |mixture|`` applied to the mixture STFT.
- ``ratio_mask_p2``: the same ratio mask raised to the power two
  (mask sharpening).
- ``drums_gain_1_1`` / ``drums_gain_1_2``: keep the baseline drums estimate and
  scale it by 1.1 / 1.2 before forming ``mixture - drums`` (a post-filter test
  of whether the drumless estimate is under-subtracted).

MDB audio and Open-Unmix weights stay outside the checkout. Only a small JSON
result is written.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from drum_bench.audio import Audio, load_wav
from drum_bench.metrics import evaluate_separation, residual_drum_energy_db, si_sdr

from openunmix_mdb_quality import _aligned_views, _load_track, _separate

EPS = 1e-10

VARIANTS = (
    "baseline",
    "mono_downmix",
    "wiener_niter1",
    "wiener_residual",
    "wiener_niter1_residual",
    "ratio_mask_p1",
    "ratio_mask_p2",
    "drums_gain_1_1",
    "drums_gain_1_2",
)

GAINS = {"drums_gain_1_1": 1.1, "drums_gain_1_2": 1.2}


def _load_separator(niter: int, residual: bool):
    from openunmix import utils

    separator = utils.load_separator(
        model_str_or_path="umxhq",
        targets=["drums"],
        niter=niter,
        residual=residual,
        wiener_win_len=300,
        device="cpu",
        pretrained=True,
        filterbank="torch",
    )
    separator.freeze()
    return separator


def _stft_parts(separator, audio: torch.Tensor):
    """Return mixture STFT and target magnitude spectrograms in wiener layout."""

    if audio.ndim == 2:
        audio = audio.unsqueeze(0)
    mix_stft = separator.stft(audio)
    magnitude = separator.complexnorm(mix_stft)
    spectrograms = []
    for target_module in separator.target_models.values():
        spectrograms.append(target_module(magnitude.detach().clone()))
    stacked = torch.stack(spectrograms, dim=-1)
    # (frames, bins, channels, sources) as expected by openunmix.filtering
    spectrograms = stacked.permute(0, 3, 2, 1, 4)
    mix_stft = mix_stft.permute(0, 3, 2, 1, 4)
    return mix_stft, spectrograms


def _istft(separator, stft: torch.Tensor, length: int) -> torch.Tensor:
    # (nb_samples, nb_frames, nb_bins, nb_channels, complex, nb_sources)
    stft = stft.permute(0, 5, 3, 2, 1, 4).contiguous()
    return separator.istft(stft, length=length)


def _channel_mean(estimate: torch.Tensor) -> np.ndarray:
    array = estimate.detach().cpu().numpy()
    if array.ndim == 1:
        return array.astype(np.float64)
    return array.reshape(-1, array.shape[-1]).mean(axis=0).astype(np.float64)


def _mono_waveform(audio: torch.Tensor) -> np.ndarray:
    return audio.detach().cpu().numpy().reshape(-1, audio.shape[-1]).mean(axis=0).astype(np.float64)


def _waveform(separator, audio: torch.Tensor, variant: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (drums estimate, drumless estimate) for one variant."""

    from openunmix import filtering

    length = audio.shape[-1]
    mix_stft, spectrograms = _stft_parts(separator, audio)
    # openunmix.filtering works without the batch dimension.
    mix_batch, specs_batch = mix_stft[0], spectrograms[0]
    if variant in {"baseline", "mono_downmix"}:
        stft = filtering.wiener(specs_batch, mix_batch, 0, softmask=False, residual=False)
        drums = _channel_mean(_istft(separator, stft.unsqueeze(0), length))
        mixture_mono = _mono_waveform(audio)
        return drums, mixture_mono - drums
    if variant in {"wiener_niter1", "wiener_residual", "wiener_niter1_residual"}:
        iterations = 0 if variant == "wiener_residual" else 1
        residual = variant != "wiener_niter1"
        stft = filtering.wiener(
            specs_batch, mix_batch, iterations, softmask=False, residual=residual
        )
        drums = _channel_mean(_istft(separator, stft[..., 0:1].unsqueeze(0), length))
        if residual:
            drumless = _channel_mean(_istft(separator, stft[..., 1:2].unsqueeze(0), length))
        else:
            drumless = _mono_waveform(audio) - drums
        return drums, drumless
    if variant in {"ratio_mask_p1", "ratio_mask_p2"}:
        power = 1.0 if variant == "ratio_mask_p1" else 2.0
        target_magnitude = specs_batch[..., 0]
        mixture_magnitude = torch.sqrt(mix_batch[..., 0] ** 2 + mix_batch[..., 1] ** 2)
        mask = (target_magnitude / (mixture_magnitude + EPS)) ** power
        stft = (mix_batch * mask[..., None]).unsqueeze(0).unsqueeze(-1)
        drums = _channel_mean(_istft(separator, stft, length))
        mixture_mono = _mono_waveform(audio)
        return drums, mixture_mono - drums
    if variant in GAINS:
        stft = filtering.wiener(specs_batch, mix_batch, 0, softmask=False, residual=False)
        drums = _channel_mean(_istft(separator, stft.unsqueeze(0), length)) * GAINS[variant]
        mixture_mono = _mono_waveform(audio)
        return drums, mixture_mono - drums
    raise ValueError(f"unknown variant {variant}")


def _score(track_id: str, drums: np.ndarray, drumless: np.ndarray, mixture, reference_drums):
    n = min(drums.size, mixture.size, reference_drums.size)
    drums = drums[:n]
    drumless = drumless[:n]
    mixture = mixture[:n]
    reference_drums = reference_drums[:n]
    reference = {
        "drums": reference_drums,
        "drumless": mixture - reference_drums,
    }
    estimated = {"drums": drums, "drumless": drumless}
    metrics = evaluate_separation(estimated, reference)
    _, mix_slice, drum_slice = _aligned_views(mixture, reference_drums)
    aligned_drumless_reference = mixture[mix_slice] - reference_drums[drum_slice]
    aligned_drumless_estimate = drumless[mix_slice]
    _, ref_slice, est_slice = _aligned_views(reference_drums, drums)
    return {
        "track": track_id,
        "separation": metrics.to_dict(),
        "separation_alignment_aux": {
            "aligned_drums_si_sdr": si_sdr(reference_drums[ref_slice], drums[est_slice]),
            "aligned_drumless_si_sdr": si_sdr(
                aligned_drumless_reference, aligned_drumless_estimate
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--track", action="append", default=None)
    parser.add_argument("--variants", default=",".join(VARIANTS))
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    root = Path(args.root).resolve()
    wanted = set(args.track or [])
    variants = [name.strip() for name in args.variants.split(",") if name.strip()]
    for name in variants:
        if name not in VARIANTS:
            raise SystemExit(f"unknown variant {name}; choose from {VARIANTS}")

    # The separator is stateless across tracks. One instance per hypothesis
    # configuration is loaded so each variant is named next to the Open-Unmix
    # settings it represents; _waveform then calls openunmix.filtering directly
    # with the same settings (the instances share the same weights and only
    # supply stft/istft, complexnorm and the target model).
    separators = {
        "baseline": _load_separator(0, False),
        "wiener_niter1": _load_separator(1, False),
        "wiener_residual": _load_separator(0, True),
        "wiener_niter1_residual": _load_separator(1, True),
    }

    records: list[dict] = []
    reference_floor: list[dict] = []
    started = time.perf_counter()
    for track in manifest["tracks"]:
        track_id = track["id"]
        if wanted and track_id not in wanted:
            continue
        mixture = _load_track(root / track["files"]["mixture"])
        reference_drums = _load_track(root / track["files"]["drums"])
        mixture_mono = mixture.as_mono_array().astype(np.float64)
        reference_drums_mono = reference_drums.as_mono_array().astype(np.float64)
        from openunmix import utils

        mixture_tensor = torch.from_numpy(
            np.ascontiguousarray(mixture.samples, dtype=np.float32)
        )
        if mixture_tensor.ndim == 1:
            mixture_tensor = mixture_tensor.unsqueeze(0)
        model_rate = float(separators["baseline"].sample_rate)
        stereo_tensor = utils.preprocess(mixture_tensor, mixture.sample_rate, model_rate)
        mono_tensor = utils.preprocess(
            mixture_tensor.mean(dim=0, keepdim=True), mixture.sample_rate, model_rate
        )

        # Oracle floor: how much close-miked-stem mismatch the reference
        # drumless signal itself leaves behind (not a model result).
        n = min(mixture_mono.size, reference_drums_mono.size)
        reference_floor.append(
            {
                "track": track_id,
                "reference_drumless_residual_db": residual_drum_energy_db(
                    mixture_mono[:n] - reference_drums_mono[:n], reference_drums_mono[:n]
                ),
            }
        )

        for variant in variants:
            separator = separators.get(variant) or separators["baseline"]
            audio = mono_tensor if variant == "mono_downmix" else stereo_tensor
            track_start = time.perf_counter()
            drums, drumless = _waveform(separator, audio, variant)
            elapsed = time.perf_counter() - track_start
            record = _score(track_id, drums, drumless, mixture_mono, reference_drums_mono)
            record["variant"] = variant
            record["separation_seconds"] = elapsed
            records.append(record)
            print(json.dumps({"variant": variant, "track": track_id, "seconds": elapsed}), flush=True)

    def _mean(values):
        values = [value for value in values if value is not None]
        return float(np.mean(values)) if values else None

    aggregates = {}
    for variant in variants:
        rows = [record for record in records if record["variant"] == variant]
        aggregates[variant] = {
            "tracks": len(rows),
            "separation": {
                key: _mean([row["separation"][key] for row in rows])
                for key in (
                    "drums_si_sdr",
                    "drumless_si_sdr",
                    "residual_drums_db",
                    "non_drum_damage_lsd_db",
                )
            },
            "separation_alignment_aux": {
                key: _mean([row["separation_alignment_aux"][key] for row in rows])
                for key in ("aligned_drums_si_sdr", "aligned_drumless_si_sdr")
            },
            "separation_seconds": float(sum(row["separation_seconds"] for row in rows)),
        }

    result = {
        "schema_version": 1,
        "kind": "openunmix-mdb-variant-search",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": manifest["dataset"],
        "dataset_commit": manifest["dataset_commit"],
        "configuration": {
            "model": "umxhq",
            "targets": ["drums"],
            "filterbank": "torch",
            "device": "cpu",
            "estimated_drumless": "mono(mixture) - mono(Open-Unmix drums) unless the variant says otherwise",
            "reference_drumless": "mono(mixture) - mono(MDB drum-only stem)",
        },
        "variants": variants,
        "tracks": records,
        "aggregate": aggregates,
        "reference_floor": {
            "tracks": reference_floor,
            "mean_reference_drumless_residual_db": _mean(
                [row["reference_drumless_residual_db"] for row in reference_floor]
            ),
        },
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "wall_seconds": time.perf_counter() - started,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(aggregates, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
