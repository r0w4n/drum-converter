#!/usr/bin/env python3
"""Compare the pinned ONNX graph's mel filterbank with Magenta's parameters.

Magenta's ``drums`` config sets ``spec_mel_htk=True``, ``spec_n_bins=250``,
``spec_fmin=30.0`` and ``spec_sample_rate=44100``, and ``data.wav_to_spec``
calls ``librosa.feature.melspectrogram`` with an ``n_fft`` of 2048.  This script
extracts the ``frontend.mel`` initializer from the pinned graph and compares it
with the HTK mel filters those parameters imply, including librosa's default
Slaney area normalisation.

It also scores the plausible alternatives (Slaney mel spacing, no area
normalisation) so the match is discriminative rather than a single number.

This is an optional graph probe: it needs ``numpy`` and ``onnx`` plus a locally
cached ``oaf_drums.onnx``.  Without them it prints SKIP and exits 0.  Weights
are never committed.  Hop provenance is *not* settled here: the graph uses a
441-sample hop while Magenta's ``data.wav_to_spec`` reads
``spec_hop_length=512``, and the converter repository is unreachable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_onnx import MODEL_REPO_COMMIT, MODEL_SHA256, MODEL_SIZE, MODEL_URL, sha256  # noqa: E402

SAMPLE_RATE = 44100
N_FFT = 2048
N_MELS = 250
FMIN = 30.0
FMAX = SAMPLE_RATE / 2


def _hz_to_mel(frequencies, htk: bool):
    import numpy as np

    values = np.asarray(frequencies, dtype=np.float64)
    if htk:
        return 2595.0 * np.log10(1.0 + values / 700.0)
    # Slaney's piecewise linear/log scale, as librosa implements it.
    f_sp = 200.0 / 3
    mels = values / f_sp
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(
        values >= min_log_hz,
        min_log_mel + np.log(np.maximum(values, 1e-10) / min_log_hz) / logstep,
        mels,
    )


def _mel_to_hz(mels, htk: bool):
    import numpy as np

    values = np.asarray(mels, dtype=np.float64)
    if htk:
        return 700.0 * (10.0 ** (values / 2595.0) - 1.0)
    f_sp = 200.0 / 3
    frequencies = values * f_sp
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(
        values >= min_log_mel,
        min_log_hz * np.exp(logstep * (values - min_log_mel)),
        frequencies,
    )


def mel_filterbank(*, htk: bool, slaney_norm: bool):
    """``[1025, 250]`` librosa-style mel matrix with no file or weight access."""

    import numpy as np

    fft_frequencies = np.linspace(0.0, SAMPLE_RATE / 2, 1 + N_FFT // 2)
    mel_frequencies = _mel_to_hz(
        np.linspace(_hz_to_mel(FMIN, htk), _hz_to_mel(FMAX, htk), N_MELS + 2), htk
    )
    differences = np.diff(mel_frequencies)
    ramps = np.subtract.outer(mel_frequencies, fft_frequencies)
    weights = np.zeros((N_MELS, 1 + N_FFT // 2), dtype=np.float64)
    for index in range(N_MELS):
        lower = -ramps[index] / differences[index]
        upper = ramps[index + 2] / differences[index + 1]
        weights[index] = np.maximum(0.0, np.minimum(lower, upper))
    if slaney_norm:
        weights *= (2.0 / (mel_frequencies[2 : N_MELS + 2] - mel_frequencies[:N_MELS]))[:, None]
    return weights.T


def _graph_mel(model: Path):
    import numpy as np
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(str(model), load_external_data=False)
    for initializer in graph.graph.initializer:
        if initializer.name == "frontend.mel":
            return numpy_helper.to_array(initializer).astype(np.float64)
    raise SystemExit("graph has no frontend.mel initializer")


def _score(graph_mel, candidate) -> dict[str, object]:
    import numpy as np

    difference = np.abs(graph_mel - candidate)
    return {
        "max_abs_diff": float(difference.max()),
        "mean_abs_diff": float(difference.mean()),
        "relative_frobenius": float(
            np.linalg.norm(graph_mel - candidate) / np.linalg.norm(candidate)
        ),
        "pearson_r": float(np.corrcoef(graph_mel.ravel(), candidate.ravel())[0, 1]),
    }


def probe(model: Path) -> dict[str, object]:
    if model.stat().st_size != MODEL_SIZE:
        raise SystemExit(f"model size {model.stat().st_size} != pinned {MODEL_SIZE}")
    digest = sha256(model)
    if digest != MODEL_SHA256:
        raise SystemExit(f"model sha256 {digest} != pinned {MODEL_SHA256}")

    graph_mel = _graph_mel(model)
    candidates = {
        "htk_slaney_norm": mel_filterbank(htk=True, slaney_norm=True),
        "htk_no_norm": mel_filterbank(htk=True, slaney_norm=False),
        "slaney_slaney_norm": mel_filterbank(htk=False, slaney_norm=True),
        "slaney_no_norm": mel_filterbank(htk=False, slaney_norm=False),
    }
    scores = {name: _score(graph_mel, value) for name, value in candidates.items()}
    best = min(scores, key=lambda name: scores[name]["max_abs_diff"])
    selected = scores["htk_slaney_norm"]
    return {
        "schema_version": 1,
        "kind": "oaf-drums-mel-filterbank-check",
        "model": {
            "url": MODEL_URL,
            "huggingface_repo_commit": MODEL_REPO_COMMIT,
            "size_bytes": MODEL_SIZE,
            "sha256": MODEL_SHA256,
            "verified_before_load": True,
        },
        "graph_mel": {
            "initializer": "frontend.mel",
            "shape": list(graph_mel.shape),
            "dtype_in_graph": "float32",
            "min": float(graph_mel.min()),
            "max": float(graph_mel.max()),
            "nonzero": int((graph_mel != 0).sum()),
        },
        "magenta_parameters": {
            "sample_rate": SAMPLE_RATE,
            "n_fft": N_FFT,
            "n_mels": N_MELS,
            "fmin": FMIN,
            "fmax": FMAX,
            "mel_scale": "htk",
            "area_normalisation": "slaney",
            "source": "pinned magenta drums config plus librosa.feature.melspectrogram defaults",
        },
        "candidates": scores,
        "best_candidate": best,
        "matches_htk_slaney_norm": bool(selected["max_abs_diff"] < 1e-6),
        "hop_provenance": "unconfirmed: graph hop 441 versus data.wav_to_spec spec_hop_length 512; converter repository unreachable",
        "limitations": [
            "The comparison covers the mel matrix only, not STFT window, padding, hop or dB floor.",
            "FMAX is the default sample_rate/2; Magenta passes no explicit spec_fmax.",
            "No audio or accuracy evidence: this is a graph-parameter check.",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=None, help="path to a cached oaf_drums.onnx")
    parser.add_argument("--output", default=None, help="JSON output path")
    args = parser.parse_args(argv)

    try:
        import numpy  # noqa: F401
        import onnx  # noqa: F401
    except ImportError as error:
        print(f"SKIP: {error.name} is not installed (optional mel filterbank check)")
        return 0
    if not args.model:
        print("SKIP: pass --model with a cached oaf_drums.onnx (weights are not in the repository)")
        return 0
    model = Path(args.model)
    if not model.is_file():
        print(f"SKIP: model not found at {model}")
        return 0

    payload = json.dumps(probe(model), indent=2, sort_keys=True) + "\n"
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload)
        print(f"wrote {output}")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
