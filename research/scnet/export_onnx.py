#!/usr/bin/env python3
"""Export the pinned SCNet base checkpoint to ONNX (fp32 and int8).

The checkpoint, upstream source and exported graphs stay outside the
repository. ``metadata.json`` next to this script pins the upstream commit,
the source file hashes, the checkpoint size/SHA-256 and the export contract
(opset, input/output names and shapes, int8 scope).

The export uses the legacy TorchScript exporter (``dynamo=False``) because the
dynamo exporter did not finish within the runner's five-minute project-check
budget for this graph. The upstream model uses ``torch.stft``/``torch.istft``
and complex FFTs in its dual-path layers, which the legacy exporter cannot
translate directly, so a thin export wrapper:

* uses ``torch.stft(return_complex=False)``, which the exporter maps to ONNX
  ``STFT``;
* replaces the complex ``rfft``/``irfft`` in ``FeatureConversion`` with
  equivalent real-valued MatMul DFT matrices (fixed time length);
* replaces ``torch.istft`` with a real-valued inverse DFT plus an explicit
  overlap-add.

The graph is therefore fixed-length: re-run the export for another fixture
length. ``--seconds`` defaults to the 3 s fixture pinned in ``metadata.json``.

Usage::

    python research/scnet/export_onnx.py --out-dir "$RUNNER_TEMP/scnet-export"

The checkpoint and pinned source are downloaded into the cache on first use
(``$RUNNER_TEMP/scnet-assets`` by default) and verified before the export.
Nothing is written inside the checkout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA = Path(__file__).resolve().with_name("metadata.json")
CHUNK = 1 << 20
USER_AGENT = "drum-converter-scnet-export/1"


class ExportError(Exception):
    """A pin, download, export or shape-verification failure."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def load_metadata(path: Path = DEFAULT_METADATA) -> dict[str, Any]:
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ExportError(f"cannot read metadata {path}: {error}") from error
    if metadata.get("schema_version") != 1:
        raise ExportError("metadata schema_version must be 1")
    return metadata


def fixture_samples(seconds: float, sample_rate: int) -> int:
    return int(round(seconds * sample_rate))


def fixture_frames(seconds: float, sample_rate: int, hop_length: int) -> int:
    """Frames produced by the upstream STFT after its even-frame padding."""
    length = fixture_samples(seconds, sample_rate)
    padding = hop_length - length % hop_length
    if (length + padding) // hop_length % 2 == 0:
        padding += hop_length
    return (length + padding) // hop_length + 1


def expected_output_shape(metadata: dict[str, Any], seconds: int) -> list[int]:
    export = metadata["export"]
    sources = len(metadata["model"]["sources"])
    channels = metadata["model"]["audio_channels"]
    return [1, sources, channels, fixture_samples(seconds, export["sample_rate"])]


def verify_checkpoint(path: Path, checkpoint: dict[str, Any]) -> dict[str, Any]:
    if not path.is_file():
        raise ExportError(f"checkpoint not found: {path}")
    size = path.stat().st_size
    if size != checkpoint["size_bytes"]:
        raise ExportError(
            f"checkpoint size {size} B does not match the pinned "
            f"{checkpoint['size_bytes']} B: {path}"
        )
    digest = sha256_file(path)
    if digest != checkpoint["sha256"]:
        raise ExportError(
            f"checkpoint SHA-256 {digest} does not match the pinned "
            f"{checkpoint['sha256']}: {path}"
        )
    return {"filename": path.name, "size_bytes": size, "sha256": digest}


def verify_source(source_dir: Path, upstream: dict[str, Any]) -> dict[str, str]:
    verified = {}
    for relative, expected in sorted(upstream["source_sha256"].items()):
        path = source_dir / relative
        if not path.is_file():
            raise ExportError(f"pinned source file missing: {path}")
        digest = sha256_file(path)
        if digest != expected:
            raise ExportError(
                f"source file {relative} has SHA-256 {digest}, expected {expected} "
                f"for upstream commit {upstream['commit']}"
            )
        verified[relative] = digest
    return verified


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response, partial.open(
        "wb"
    ) as handle:
        shutil.copyfileobj(response, handle, CHUNK)
    partial.replace(destination)


def ensure_checkpoint(path: Path | None, checkpoint: dict[str, Any], cache: Path) -> Path:
    if path is not None:
        return path
    cached = cache / checkpoint["filename"]
    if not cached.is_file():
        download(checkpoint["download_url"], cached)
    return cached


def ensure_source(source: Path | None, upstream: dict[str, Any], cache: Path) -> Path:
    if source is not None:
        return source
    commit = upstream["commit"]
    root = cache / f"SCNet-{commit}"
    if not root.is_dir():
        archive = cache / f"SCNet-{commit}.tar.gz"
        if not archive.is_file():
            download(upstream["archive_url"], archive)
        cache.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as tar:
            tar.extractall(cache, filter="data")
    return root


def ensure_outside_repo(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if resolved == REPO_ROOT or REPO_ROOT in resolved.parents:
        raise ExportError(
            f"refusing to write {resolved} inside the repository; exported models "
            "and manifests are scratch artifacts"
        )
    return resolved


# ---------------------------------------------------------------------------
# Torch-dependent graph work. Imported lazily so the metadata/pin helpers above
# stay importable in an environment without torch (as in GitHub Actions).
# ---------------------------------------------------------------------------


def _matrix_pair(size: int, inverse: bool):
    import torch

    bins = size // 2 + 1
    angle = (
        2
        * math.pi
        * torch.outer(
            torch.arange(bins, dtype=torch.float64),
            torch.arange(size, dtype=torch.float64),
        )
        / size
    )
    cosine = torch.cos(angle)
    sine = torch.sin(angle)
    if inverse:
        factor = torch.full((bins,), 2.0, dtype=torch.float64)
        factor[0] = 1.0
        factor[-1] = 1.0
        scale = 1.0 / math.sqrt(size)  # torch.fft.irfft(norm="ortho")
        return (factor[:, None] * cosine * scale).float(), (
            -factor[:, None] * sine * scale
        ).float()
    scale = 1.0 / math.sqrt(size)  # torch.fft.rfft(norm="ortho")
    return (cosine * scale).float(), (-sine * scale).float()


def build_wrapper(model, seconds: float, sample_rate: int, hop_length: int):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    frames = fixture_frames(seconds, sample_rate, hop_length)

    class RealFeatureConversion(nn.Module):
        """Real-valued equivalent of ``scnet.separation.FeatureConversion``."""

        def __init__(self, channels: int, inverse: bool):
            super().__init__()
            self.inverse = inverse
            self.channels = channels
            cosine, sine = _matrix_pair(frames, inverse)
            self.register_buffer("cosine", cosine)
            self.register_buffer("sine", sine)

        def forward(self, x):
            if self.inverse:
                half = self.channels // 2
                return torch.matmul(x[:, :half], self.cosine) + torch.matmul(
                    x[:, half:], self.sine
                )
            return torch.cat(
                [torch.matmul(x, self.cosine.t()), torch.matmul(x, self.sine.t())],
                dim=1,
            )

    class ExportWrapper(nn.Module):
        """Runs the upstream SCNet with exportable STFT/iSTFT/FFT operations."""

        def __init__(self, wrapped):
            super().__init__()
            self.model = wrapped
            self.n_fft = wrapped.stft_config["n_fft"]
            self.hop = wrapped.stft_config["hop_length"]
            self.center = wrapped.stft_config["center"]
            self.frames = frames
            for index, conversion in enumerate(
                wrapped.separation_net.feature_conversion
            ):
                wrapped.separation_net.feature_conversion[index] = (
                    RealFeatureConversion(conversion.channels, conversion.inverse)
                )
            cosine, sine = _matrix_pair(self.n_fft, inverse=True)
            self.register_buffer("istft_cosine", cosine)
            self.register_buffer("istft_sine", sine)
            envelope = torch.zeros(self.n_fft + self.hop * (frames - 1))
            for index in range(frames):
                envelope[
                    index * self.hop : index * self.hop + self.n_fft
                ] += 1.0
            self.register_buffer("envelope", envelope)

        def forward(self, x):
            from collections import deque

            model = self.model
            padding = self.hop - x.shape[-1] % self.hop
            if (x.shape[-1] + padding) // self.hop % 2 == 0:
                padding += self.hop
            x = F.pad(x, (0, padding))
            length = x.shape[-1]
            x = x.reshape(-1, length)
            stft_config = dict(model.stft_config)
            stft_config["return_complex"] = False
            x = torch.stft(x, **stft_config)
            x = x.permute(0, 3, 1, 2).reshape(
                x.shape[0] // model.audio_channels,
                x.shape[3] * model.audio_channels,
                x.shape[1],
                x.shape[2],
            )
            batch, _, freq, time = x.shape
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            std = x.std(dim=(1, 2, 3), keepdim=True)
            x = (x - mean) / (1e-5 + std)

            skips, lengths, original_lengths = deque(), deque(), deque()
            for block in model.encoder:
                x, skip, block_lengths, block_original = block(x)
                skips.append(skip)
                lengths.append(block_lengths)
                original_lengths.append(block_original)
            x = model.separation_net(x)
            for fusion, upsample in model.decoder:
                x = fusion(x, skips.pop())
                x = upsample(x, lengths.pop(), original_lengths.pop())

            sources = model.dims[0]
            x = x.view(batch, sources, -1, freq, time)
            x = x * std[:, None] + mean[:, None]
            x = x.reshape(-1, 2, freq, time).permute(0, 2, 3, 1)
            real, imag = x[..., 0], x[..., 1]

            frames = torch.matmul(real.transpose(1, 2), self.istft_cosine) + torch.matmul(
                imag.transpose(1, 2), self.istft_sine
            )
            frames = frames.transpose(1, 2)
            count = frames.shape[0]
            total = self.n_fft + self.hop * (time - 1)
            audio = torch.zeros(count, total, dtype=frames.dtype)
            for index in range(time):
                audio = audio + F.pad(
                    frames[:, :, index],
                    (
                        index * self.hop,
                        total - index * self.hop - self.n_fft,
                    ),
                )
            audio = audio / self.envelope
            start = self.n_fft // 2 if self.center else 0
            end = total - self.n_fft // 2 if self.center else total
            audio = audio[:, start:end]
            audio = audio.reshape(
                batch, len(model.sources), model.audio_channels, -1
            )
            return audio[:, :, :, :-padding]

    return ExportWrapper(model)


def build_model(source: Path, checkpoint: Path, metadata: dict[str, Any]):
    import torch
    import yaml

    sys.path.insert(0, str(source))
    from scnet.SCNet import SCNet  # noqa: PLC0415

    config = yaml.safe_load((source / "conf" / "config.yaml").read_text())[
        "model"
    ]
    if config != metadata["model"]["config"]:
        raise ExportError("upstream model config differs from metadata.json")
    model = SCNet(**config)
    payload = torch.load(
        checkpoint, map_location="cpu", weights_only=True
    )
    state = payload[metadata["checkpoint"]["state_dict_key"]]
    model.load_state_dict(state)
    model.eval()
    parameters = sum(value.numel() for value in model.state_dict().values())
    if parameters != metadata["model"]["parameters"]:
        raise ExportError(
            f"model has {parameters} parameters, metadata pins "
            f"{metadata['model']['parameters']}"
        )
    return model


def _session(path: Path):
    import onnxruntime

    return onnxruntime.InferenceSession(
        str(path), providers=["CPUExecutionProvider"]
    )


def assert_io_contract(path: Path, metadata: dict[str, Any], seconds: float) -> dict:
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    export = metadata["export"]
    inputs = [
        (item.name, [dim.dim_value or dim.dim_param for dim in item.type.tensor_type.shape.dim])
        for item in model.graph.input
    ]
    outputs = [
        (item.name, [dim.dim_value or dim.dim_param for dim in item.type.tensor_type.shape.dim])
        for item in model.graph.output
    ]
    samples = fixture_samples(seconds, export["sample_rate"])
    expected_input = [1, metadata["model"]["audio_channels"], samples]
    if len(inputs) != 1 or inputs[0] != (export["input_name"], expected_input):
        raise ExportError(f"unexpected ONNX inputs: {inputs}")
    if len(outputs) != 1 or outputs[0][0] != export["output_name"]:
        raise ExportError(f"unexpected ONNX outputs: {outputs}")
    if len(outputs[0][1]) != 4:
        raise ExportError(f"output must be rank 4, got {outputs[0][1]}")

    session = _session(path)
    import numpy as np

    fixture = np.random.default_rng(0).standard_normal(
        expected_input, dtype=np.float32
    )
    result = session.run(None, {export["input_name"]: fixture})[0]
    expected_output = expected_output_shape(metadata, seconds)
    if list(result.shape) != expected_output:
        raise ExportError(
            f"runtime output shape {list(result.shape)} != expected {expected_output}"
        )
    return {
        "inputs": inputs,
        "outputs_declared": outputs,
        "output_runtime": list(result.shape),
    }


def export_variants(
    model,
    wrapper,
    out_dir: Path,
    metadata: dict[str, Any],
    seconds: float,
) -> dict[str, Any]:
    import numpy as np
    import torch

    export = metadata["export"]
    samples = fixture_samples(seconds, export["sample_rate"])
    fixture_np = np.random.default_rng(0).standard_normal(
        (1, metadata["model"]["audio_channels"], samples), dtype=np.float32
    )
    fixture = torch.from_numpy(fixture_np)
    with torch.no_grad():
        reference = model(fixture).numpy()
    expected_output = expected_output_shape(metadata, seconds)
    if list(reference.shape) != expected_output:
        raise ExportError(
            f"PyTorch output shape {list(reference.shape)} != expected {expected_output}"
        )

    label = (
        f"{int(seconds)}s"
        if float(seconds).is_integer()
        else f"{fixture_samples(seconds, export['sample_rate'])}samples"
    )
    stem = f"scnet-base-{label}"
    fp32_path = out_dir / f"{stem}-fp32.onnx"
    torch.onnx.export(
        wrapper,
        (fixture,),
        str(fp32_path),
        opset_version=export["opset"],
        input_names=[export["input_name"]],
        output_names=[export["output_name"]],
        dynamo=False,
    )
    fp32_session = _session(fp32_path)
    fp32 = fp32_session.run(None, {export["input_name"]: fixture_np})[0]
    if list(fp32.shape) != expected_output:
        raise ExportError(
            f"fp32 ONNX output shape {list(fp32.shape)} != expected {expected_output}"
        )
    fp32_error = np.abs(fp32 - reference)
    atol, rtol = export["parity"]["atol"], export["parity"]["rtol"]
    if not np.allclose(fp32, reference, atol=atol, rtol=rtol):
        raise ExportError(
            "fp32 ONNX parity failed: "
            f"max abs error {fp32_error.max():.6g}, atol {atol}, rtol {rtol}"
        )

    variants = {
        "fp32": {
            "path": fp32_path.name,
            "bytes": fp32_path.stat().st_size,
            "sha256": sha256_file(fp32_path),
            "output_shape": list(fp32.shape),
            "parity_vs_torch": {
                "max_abs": float(fp32_error.max()),
                "mean_abs": float(fp32_error.mean()),
            },
        }
    }

    int8_path = out_dir / f"{stem}-int8.onnx"
    from onnxruntime.quantization import QuantType, quantize_dynamic

    dft_nodes = [
        f"/separation_net/feature_conversion.{index}/MatMul{suffix}"
        for index in range(6)
        for suffix in ("", "_1")
    ] + ["/MatMul", "/MatMul_1"]
    quantize_dynamic(
        str(fp32_path),
        str(int8_path),
        weight_type=QuantType.QInt8,
        per_channel=export["int8"]["per_channel"],
        op_types_to_quantize=["MatMul"],
        nodes_to_exclude=dft_nodes,
    )
    int8 = _session(int8_path).run(None, {export["input_name"]: fixture_np})[0]
    if list(int8.shape) != expected_output:
        raise ExportError(
            f"int8 ONNX output shape {list(int8.shape)} != expected {expected_output}"
        )
    int8_error = np.abs(int8 - fp32)
    variants["int8"] = {
        "path": int8_path.name,
        "bytes": int8_path.stat().st_size,
        "sha256": sha256_file(int8_path),
        "output_shape": list(int8.shape),
        "parity_vs_fp32": {
            "max_abs": float(int8_error.max()),
            "mean_abs": float(int8_error.mean()),
            "max_abs_relative_to_fp32_peak": float(
                int8_error.max() / (np.abs(fp32).max() + 1e-9)
            ),
        },
        "scope": {
            "op_types": ["MatMul"],
            "excluded_nodes": dft_nodes,
            "note": "weight-only dynamic quantization of the dual-path linear layers; DFT and inverse-STFT matrices stay fp32",
        },
    }
    return variants


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--checkpoint", type=Path, help="pinned scnet-base.th")
    parser.add_argument("--source", type=Path, help="pinned SCNet checkout")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seconds", type=int)
    parser.add_argument(
        "--samples",
        type=int,
        help="exact input length in samples (for a song-length native-context graph)",
    )
    parser.add_argument("--opset", type=int)
    args = parser.parse_args(argv)

    metadata = load_metadata(args.metadata)
    export = metadata["export"]
    if args.seconds is not None and args.samples is not None:
        parser.error("use --seconds or --samples, not both")
    if args.samples is not None:
        if args.samples <= 0:
            parser.error("--samples must be positive")
        seconds = args.samples / export["sample_rate"]
        if fixture_samples(seconds, export["sample_rate"]) != args.samples:
            parser.error("--samples does not round-trip at the pinned sample rate")
    else:
        seconds = args.seconds or export["fixture_seconds"]
    if args.opset:
        export["opset"] = args.opset
    out_dir = ensure_outside_repo(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = args.cache_dir or Path(
        os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()
    ) / "scnet-assets"

    checkpoint_path = ensure_checkpoint(
        args.checkpoint, metadata["checkpoint"], cache
    )
    checkpoint = verify_checkpoint(checkpoint_path, metadata["checkpoint"])
    source_path = ensure_source(args.source, metadata["upstream"], cache)
    source = verify_source(source_path, metadata["upstream"])

    model = build_model(source_path, checkpoint_path, metadata)
    hop = model.stft_config["hop_length"]
    wrapper = build_wrapper(
        model, seconds, export["sample_rate"], hop
    ).eval()

    variants = export_variants(model, wrapper, out_dir, metadata, seconds)
    contract = assert_io_contract(
        out_dir / variants["fp32"]["path"], metadata, seconds
    )
    contract_int8 = assert_io_contract(
        out_dir / variants["int8"]["path"], metadata, seconds
    )

    import onnx
    import onnxruntime
    import torch

    manifest = {
        "model": metadata["model"]["name"],
        "variant": metadata["model"]["variant"],
        "issue": metadata["issue"],
        "upstream_commit": metadata["upstream"]["commit"],
        "source_sha256": source,
        "checkpoint": checkpoint,
        "fixture": {
            "seconds": seconds,
            "samples": fixture_samples(seconds, export["sample_rate"]),
            "sample_rate": export["sample_rate"],
            "seed": 0,
            "input_shape": [
                1,
                metadata["model"]["audio_channels"],
                fixture_samples(seconds, export["sample_rate"]),
            ],
        },
        "opset": export["opset"],
        "exporter": export["exporter"],
        "io_contract": {"fp32": contract, "int8": contract_int8},
        "variants": variants,
        "environment": {
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": onnxruntime.__version__,
        },
        "byte_deterministic": False,
        "byte_determinism_note": "ONNX serialization and quantization are not guaranteed byte-identical across dependency versions; the pinned checkpoint/source hashes and the shape/parity checks are the reproducibility contract.",
    }
    label = (
        f"{int(seconds)}s"
        if float(seconds).is_integer()
        else f"{fixture_samples(seconds, export['sample_rate'])}samples"
    )
    manifest_path = out_dir / f"scnet-base-{label}-export.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"checkpoint: {checkpoint['size_bytes']} B {checkpoint['sha256']}")
    for name, variant in variants.items():
        print(
            f"{name}: {variant['bytes']} B {variant['sha256']} "
            f"shape {variant['output_shape']} -> {out_dir / variant['path']}"
        )
    print(f"manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ExportError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
