#!/usr/bin/env python3
"""Offline contract test for a compact spectral SCNet export against the float reference.

The compact candidate pinned in ``compact-metadata.json`` is the 12.9 MB int8
ONNX file at ``huggingface.co/square-zero-labs/scnet``. It is the SCNet network
*between* its STFT and iSTFT (``mix_spec`` [1, 4, 2049, 476] in,
``stems_spec`` [1, 16, 2049, 476] out), while this repository's float reference
export is a waveform graph (``mix`` [1, 2, L] in, ``stems`` [1, 4, 2, L] out).
The candidate also comes from a different checkpoint (ZFTurbo release v.1.0.6)
than the reference (starrytong's ``scnet-base.th``). Equivalence is therefore
unknown until tensors or a reproduced pipeline prove it.

Nothing is downloaded by default: this script reads local files only. Inspect a
local copy of the ONNX file with::

    python3 research/scnet/compact_contract.py --onnx /path/to/scnet.int8.onnx \
        --json-out "$RUNNER_TEMP/scnet-compact-report.json"

``--strict`` exits nonzero unless the provenance, equivalence and graph
contract are all verified. Without a local ONNX file the script only reports
the manifest's provenance status.

The pure functions below (provenance, shape contract, demix segmentation,
parity and size accounting) are exercised offline by ``tests/`` without ONNX,
NumPy or Torch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA = Path(__file__).resolve().with_name("compact-metadata.json")
CHUNK = 1 << 20
SOURCE_ORDER = ("drums", "bass", "other", "vocals")
PROVENANCE_ITEMS = ("code", "weights", "training_material", "conversion")
REQUIRED_PARITY_CASES = ("quiet", "transient", "tail", "seam")


class CompactContractError(Exception):
    """A pin, provenance, graph-contract, parity or size-accounting failure."""


# ---------------------------------------------------------------------------
# Manifest, artifact pins and provenance
# ---------------------------------------------------------------------------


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
        raise CompactContractError(f"cannot read metadata {path}: {error}") from error
    if metadata.get("schema_version") != 1:
        raise CompactContractError("metadata schema_version must be 1")
    return metadata


def verify_artifact(path: Path, expected: dict[str, Any]) -> dict[str, Any]:
    """Verify a local artifact against pinned size and SHA-256, failing closed."""

    if not path.is_file():
        raise CompactContractError(f"artifact not found: {path}")
    size, digest = expected.get("size_bytes"), expected.get("sha256")
    if not size or not digest:
        raise CompactContractError(
            "artifact pin is missing size_bytes or sha256: missing evidence is a failure"
        )
    actual_size = path.stat().st_size
    if actual_size != size:
        raise CompactContractError(
            f"artifact size {actual_size} B does not match pinned {size} B: {path}"
        )
    actual_digest = sha256_file(path)
    if actual_digest != digest:
        raise CompactContractError(
            f"artifact SHA-256 {actual_digest} does not match pinned {digest}: {path}"
        )
    return {"path": str(path), "size_bytes": actual_size, "sha256": actual_digest}


def provenance_status(metadata: dict[str, Any]) -> dict[str, Any]:
    """Per-item evidence completeness and whether a substitution claim is allowed.

    A substitution claim needs code, weights, training-material and conversion
    evidence *and* a recorded tensor/equivalence comparison. Missing evidence or
    an unknown equivalence is reported as not allowed, never assumed.
    """

    provenance = metadata.get("provenance") or {}
    items: dict[str, Any] = {}
    for name in PROVENANCE_ITEMS:
        item = provenance.get(name) or {}
        missing: list[str] = []
        if not item.get("licence"):
            missing.append("licence")
        if not item.get("evidence"):
            missing.append("evidence")
        if name == "code" and not item.get("commit"):
            missing.append("commit")
        if name == "weights" and not item.get("sha256"):
            missing.append("sha256")
        if name == "training_material" and item.get("terms") in (None, "", "unresolved"):
            missing.append("resolved training-material terms")
        if name == "conversion" and not item.get("procedure"):
            missing.append("conversion procedure")
        if name == "conversion" and not item.get("producing_commit"):
            missing.append("producing commit")
        items[name] = {"complete": not missing, "missing": missing}
    equivalence = metadata.get("equivalence") or {}
    equivalence_verified = (
        equivalence.get("status") == "verified"
        and bool(equivalence.get("tensor_comparison"))
    )
    substitution_allowed = (
        all(item["complete"] for item in items.values()) and equivalence_verified
    )
    return {
        "items": items,
        "equivalence_status": equivalence.get("status", "unknown"),
        "equivalence_verified": equivalence_verified,
        "substitution_allowed": substitution_allowed,
    }


def require_substitution_evidence(metadata: dict[str, Any]) -> dict[str, Any]:
    status = provenance_status(metadata)
    if not status["substitution_allowed"]:
        reasons = [
            f"{name}: {', '.join(item['missing'])}"
            for name, item in status["items"].items()
            if not item["complete"]
        ]
        if not status["equivalence_verified"]:
            reasons.append(
                f"equivalence: {status['equivalence_status']} (a tensor comparison is required)"
            )
        raise CompactContractError(
            "substitution claim is not supported: " + "; ".join(reasons)
        )
    return status


# ---------------------------------------------------------------------------
# Graph and pipeline contract
# ---------------------------------------------------------------------------


def scnet_frames(samples: int, hop_length: int = 1024) -> int:
    """Frames after SCNet.forward's even-frame padding, as the export records it."""

    if samples <= 0 or hop_length <= 0:
        raise CompactContractError("samples and hop_length must be positive")
    padding = hop_length - samples % hop_length
    if (samples + padding) // hop_length % 2 == 0:
        padding += hop_length
    return (samples + padding) // hop_length + 1


def derive_shape_contract(
    input_shape: Sequence[int | None],
    output_shape: Sequence[int | None],
    *,
    channels: int = 2,
    sources: int = len(SOURCE_ORDER),
) -> dict[str, Any]:
    """Facts the graph's declared shapes alone prove.

    A symbolic batch dimension is reported as ``None`` and is not treated as a
    value. The other axes must be concrete.
    """

    if len(input_shape) != 4 or len(output_shape) != 4:
        raise CompactContractError(
            f"expected rank-4 spectral shapes, got {input_shape} and {output_shape}"
        )
    if input_shape[0] not in (1, None) or output_shape[0] not in (1, None):
        raise CompactContractError("the compact graph must have batch size 1")
    if any(value is None for value in input_shape[1:]):
        raise CompactContractError(
            f"input channel, frequency and time axes must be concrete: {input_shape}"
        )
    if output_shape[1] is None:
        raise CompactContractError(f"output channel axis must be concrete: {output_shape}")
    resolved_output = [
        output_shape[0],
        output_shape[1],
        input_shape[2] if output_shape[2] is None else output_shape[2],
        input_shape[3] if output_shape[3] is None else output_shape[3],
    ]
    if input_shape[2:] != resolved_output[2:]:
        raise CompactContractError(
            f"input and output must share frequency/time axes: {input_shape} vs {output_shape}"
        )
    bins, frames = int(input_shape[2]), int(input_shape[3])
    if bins < 2:
        raise CompactContractError("frequency axis is too short for an FFT")
    expected_in = 2 * channels
    expected_out = 2 * channels * sources
    if int(input_shape[1]) != expected_in:
        raise CompactContractError(
            f"input has {input_shape[1]} channels, expected {expected_in} complex pairs"
        )
    if int(output_shape[1]) != expected_out:
        raise CompactContractError(
            f"output has {output_shape[1]} channels, expected {expected_out}"
        )
    contract = {
        "bins": bins,
        "frames": frames,
        "n_fft": 2 * (bins - 1),
        "channels": channels,
        "sources": sources,
        "input_packed": int(input_shape[1]) == 2 * channels,
        "output_packed": int(output_shape[1]) == 2 * channels * sources,
        "batch_ok": True,
        "output_axes_symbolic": any(
            value is None for value in output_shape[1:]
        ),
    }
    if all(value is not None for value in input_shape):
        contract["input_shape"] = [int(value) for value in input_shape]
    if all(value is not None for value in output_shape):
        contract["output_shape"] = [int(value) for value in output_shape]
    return contract


def validate_graph_contract(
    observed: dict[str, Any], expected: dict[str, Any]
) -> dict[str, Any]:
    """Compare observed contract fields with the pinned expectation.

    Fields absent from ``observed`` are reported as unobserved rather than
    passing silently. A mismatch (for example a swapped complex channel order)
    fails the contract.
    """

    mismatches, matched, unobserved = [], {}, []
    for field, want in expected.items():
        if field == "evidence":
            continue
        if field not in observed:
            unobserved.append(field)
            continue
        got = observed[field]
        if got != want:
            mismatches.append({"field": field, "expected": want, "observed": got})
        else:
            matched[field] = got
    return {
        "ok": not mismatches,
        "matched": matched,
        "mismatches": mismatches,
        "unobserved": unobserved,
    }


# ---------------------------------------------------------------------------
# demix() segmentation: hop, fades, reflect padding and exact trimming
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DemixPlan:
    total: int
    segment: int
    hop: int
    fade: int
    border: int
    wide: bool
    starts: tuple[int, ...]


def plan_demix(
    total: int,
    segment: int = 485100,
    *,
    step: float = 0.25,
    fade_fraction: float = 0.1,
) -> DemixPlan:
    """Plan ZFTurbo demix()'s segments, as the pinned pipeline runs them."""

    if total <= 0 or segment <= 0:
        raise CompactContractError("total and segment must be positive")
    if not 0 < step <= 1:
        raise CompactContractError("step must be in (0, 1]")
    hop = max(1, int(segment * step))
    border = segment - hop
    wide = border > 0 and total > 2 * border
    span = total + 2 * border if wide else total
    count = max(1, -(-(span - segment) // hop) + 1)
    fade = max(1, int(segment * fade_fraction))
    return DemixPlan(
        total=total,
        segment=segment,
        hop=hop,
        fade=fade,
        border=border,
        wide=wide,
        starts=tuple(index * hop for index in range(count)),
    )


def demix_weights(index: int, count: int, length: int, fade: int) -> list[float]:
    """Linear fades: the first segment does not fade in, the last does not fade out."""

    weights = [1.0] * length
    denominator = fade - 1
    if index > 0 and denominator > 0:
        for offset in range(fade):
            weights[offset] = offset / denominator
    if index < count - 1 and denominator > 0:
        for offset in range(fade):
            position = length - fade + offset
            weights[position] = min(
                weights[position], (length - 1 - position) / denominator
            )
    return weights


def _reflect_index(index: int, length: int) -> int:
    if length == 1:
        return 0
    period = 2 * (length - 1)
    index = ((index % period) + period) % period
    return index if index < length else period - index


def reconstruct_demix(signal: Sequence[float], plan: DemixPlan) -> list[float]:
    """Run an identity separator through the planned demix() and trim to input."""

    total = len(signal)
    if total != plan.total:
        raise CompactContractError(f"signal has {total} samples, plan has {plan.total}")
    border = plan.border if plan.wide else 0
    if plan.wide:
        padded = [
            signal[_reflect_index(index - border, total)]
            for index in range(total + 2 * border)
        ]
    else:
        padded = list(signal)
    span = len(padded)
    accumulator = [0.0] * span
    weight_sum = [0.0] * span
    count = len(plan.starts)
    for index, start in enumerate(plan.starts):
        length = min(plan.segment, span - start)
        if length <= 0:
            continue
        part = padded[start : start + length]
        if length < plan.segment:
            if length > plan.segment // 2:
                part = part + [
                    padded[start + _reflect_index(offset, length)]
                    for offset in range(length, plan.segment)
                ]
            else:
                part = part + [0.0] * (plan.segment - length)
        weights = demix_weights(index, count, plan.segment, plan.fade)
        for offset in range(length):
            accumulator[start + offset] += part[offset] * weights[offset]
            weight_sum[start + offset] += weights[offset]
    result = [
        accumulator[index] / weight_sum[index] if weight_sum[index] > 0 else 0.0
        for index in range(span)
    ]
    return result[border : border + total]


# ---------------------------------------------------------------------------
# Parity controls and size accounting
# ---------------------------------------------------------------------------


def swap_stereo_channels(values: Sequence[float], block: int = 2) -> list[float]:
    """Swap the two channels of a flat stereo sequence grouped as [C0 block, C1 block]."""

    if len(values) % (2 * block):
        raise CompactContractError(
            f"{len(values)} values cannot be grouped into stereo blocks of {block}"
        )
    swapped: list[float] = []
    for base in range(0, len(values), 2 * block):
        first = values[base : base + block]
        second = values[base + block : base + 2 * block]
        swapped.extend(second)
        swapped.extend(first)
    return swapped


def _error(reference: Sequence[float], candidate: Sequence[float]) -> dict[str, float]:
    if len(reference) != len(candidate):
        raise CompactContractError(
            f"length mismatch: reference {len(reference)}, candidate {len(candidate)}"
        )
    if not reference:
        raise CompactContractError("empty parity array")
    differences = [float(a) - float(b) for a, b in zip(reference, candidate)]
    signal = sum(float(value) ** 2 for value in reference)
    noise = sum(value**2 for value in differences)
    snr = math.inf if noise == 0 else 10 * math.log10(max(signal, 1e-300) / noise)
    return {
        "max_abs": max(abs(value) for value in differences),
        "mean_abs": sum(abs(value) for value in differences) / len(differences),
        "snr_db": snr,
    }


def parity_report(
    reference: dict[str, Sequence[float]],
    candidate: dict[str, Sequence[float]],
    *,
    required: Sequence[str] = REQUIRED_PARITY_CASES,
    tolerance: float = 1e-4,
    block: int = 2,
) -> dict[str, Any]:
    """Compare each case and require a channel-swapped candidate to be rejected."""

    missing = [name for name in required if name not in reference or name not in candidate]
    if missing:
        raise CompactContractError(f"missing parity cases: {', '.join(missing)}")
    cases: dict[str, Any] = {}
    for name in sorted(set(reference) & set(candidate)):
        ref, cand = list(reference[name]), list(candidate[name])
        normal = _error(ref, cand)
        swapped = _error(ref, swap_stereo_channels(cand, block))
        cases[name] = {
            **normal,
            "passed": normal["max_abs"] <= tolerance,
            "channel_swap_max_abs": swapped["max_abs"],
            "channel_swap_rejected": swapped["max_abs"] > tolerance,
        }
    ok = bool(cases) and all(
        case["passed"] and case["channel_swap_rejected"] for case in cases.values()
    )
    return {"ok": ok, "tolerance": tolerance, "cases": cases}


def size_summary(
    serialized_bytes: int,
    *,
    external_data_bytes: int = 0,
    initializer_elements: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Keep serialized/transferred size separate from initialised compute memory."""

    elements = initializer_elements or {}
    folded = (
        (elements.get("int8", 0) + elements.get("float16", 0) + elements.get("float32", 0))
        * 4
        + elements.get("int64", 0) * 8
    )
    return {
        "serialized_bytes": int(serialized_bytes),
        "transferred_bytes": int(serialized_bytes) + int(external_data_bytes),
        "initializer_elements": {key: int(value) for key, value in elements.items()},
        "folded_compute_bytes": int(folded),
        "external_data_bytes": int(external_data_bytes),
    }


# ---------------------------------------------------------------------------
# Optional ONNX / ONNX Runtime inspection (no download)
# ---------------------------------------------------------------------------


def inspect_onnx(path: Path) -> dict[str, Any]:
    """Declared shapes and stored initializer facts from a local ONNX file."""

    import onnx  # noqa: PLC0415
    from onnx import TensorProto  # noqa: PLC0415

    model = onnx.load(str(path), load_external_data=False)
    graph = model.graph
    input_shape = [
        dim.dim_value if dim.dim_value else None
        for dim in graph.input[0].type.tensor_type.shape.dim
    ]
    output_shape = [
        dim.dim_value if dim.dim_value else None
        for dim in graph.output[0].type.tensor_type.shape.dim
    ]
    names = {value: key for key, value in TensorProto.DataType.items()}
    itemsize = {"float32": 4, "float16": 2, "int8": 1, "int64": 8}
    elements: dict[str, int] = {}
    stored: dict[str, int] = {}
    external_files: set[Path] = set()
    external_tensors = 0
    for tensor in graph.initializer:
        raw = names.get(tensor.data_type, str(tensor.data_type)).lower()
        dtype = {"float": "float32", "double": "float64"}.get(raw, raw)
        count = math.prod(tensor.dims) if tensor.dims else 1
        elements[dtype] = elements.get(dtype, 0) + int(count)
        if tensor.data_location == TensorProto.EXTERNAL:
            external_tensors += 1
            location = next(
                (item.value for item in tensor.external_data if item.key == "location"),
                None,
            )
            if location:
                external_files.add(path.parent / location)
            continue
        stored[dtype] = stored.get(dtype, 0) + int(count) * itemsize.get(dtype, 0)
    external = sum(
        item.stat().st_size for item in external_files if item.is_file()
    )
    shape = derive_shape_contract(input_shape, output_shape)
    summary = size_summary(
        path.stat().st_size,
        external_data_bytes=external,
        initializer_elements=elements,
    )
    ops: dict[str, int] = {}
    for node in graph.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1
    return {
        "sha256": sha256_file(path),
        "opset": [int(item.version) for item in model.opset_import],
        "ir_version": int(model.ir_version),
        "producer": f"{model.producer_name} {model.producer_version}".strip(),
        "input_name": graph.input[0].name,
        "output_name": graph.output[0].name,
        "shape_contract": shape,
        "node_count": len(graph.node),
        "initializer_count": len(graph.initializer),
        "ops": dict(sorted(ops.items(), key=lambda item: (-item[1], item[0]))),
        "stored_bytes_by_dtype": stored,
        "external_tensors": external_tensors,
        "sizes": summary,
    }


def _rss_bytes() -> int | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def measure_session(
    path: Path, *, runs: int = 3, seed: int = 0
) -> dict[str, Any]:
    """Load a local graph and record latency, RSS delta and a channel-swap probe.

    These are single-run CPU numbers from this runner, not device claims.
    """

    import numpy as np  # noqa: PLC0415
    import onnxruntime as ort  # noqa: PLC0415

    if runs < 1:
        raise CompactContractError("runs must be positive")
    before = _rss_bytes()
    options = ort.SessionOptions()
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    started = __import__("time").perf_counter()
    session = ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )
    load_seconds = __import__("time").perf_counter() - started
    after = _rss_bytes()
    spec = session.get_inputs()[0]
    shape = [int(dim) for dim in spec.shape]
    rng = np.random.default_rng(seed)
    sample = rng.standard_normal(shape, dtype=np.float32)
    output = session.run(None, {spec.name: sample})[0]
    latencies = []
    for _ in range(runs):
        started = __import__("time").perf_counter()
        session.run(None, {spec.name: sample})
        latencies.append(__import__("time").perf_counter() - started)
    swapped = sample.copy()
    if swapped.shape[1] % 4:
        raise CompactContractError("input channels are not stereo complex pairs")
    for index in range(0, swapped.shape[1], 4):
        swapped[:, [index, index + 1, index + 2, index + 3]] = swapped[
            :, [index + 2, index + 3, index, index + 1]
        ]
    swapped_output = session.run(None, {spec.name: swapped})[0]
    peak = float(np.abs(output).max())
    return {
        "input_name": spec.name,
        "input_shape": shape,
        "output_shape": [int(value) for value in output.shape],
        "output_finite": bool(np.isfinite(output).all()),
        "output_min": float(output.min()),
        "output_max": float(output.max()),
        "load_seconds": load_seconds,
        "inference_seconds": {
            "runs": runs,
            "samples": latencies,
            "median": statistics.median(latencies),
        },
        "rss_before_bytes": before,
        "rss_after_session_bytes": after,
        "rss_delta_bytes": None if before is None or after is None else after - before,
        "channel_swap": {
            "max_abs": float(np.abs(swapped_output - output).max()),
            "relative_to_output_peak": float(
                np.abs(swapped_output - output).max() / (peak + 1e-12)
            ),
        },
    }


# ---------------------------------------------------------------------------
# Report and CLI
# ---------------------------------------------------------------------------


def build_report(
    metadata: dict[str, Any],
    onnx_path: Path | None,
    *,
    runs: int = 3,
    with_session: bool = True,
) -> dict[str, Any]:
    provenance = provenance_status(metadata)
    report: dict[str, Any] = {
        "schema_version": 1,
        "kind": "scnet-compact-contract",
        "issue": metadata.get("issue"),
        "candidate": metadata.get("candidate"),
        "provenance": provenance,
        "graph": None,
        "session": None,
        "checks": {},
        "limitations": list(metadata.get("unmeasured") or []),
    }
    if onnx_path is None:
        report["status"] = (
            "substitution-supported" if provenance["substitution_allowed"] else "unverified"
        )
        return report
    artifact = verify_artifact(onnx_path, metadata["candidate"])
    graph = inspect_onnx(onnx_path)
    session = None
    if with_session:
        session = measure_session(onnx_path, runs=runs)
    expected = metadata["graph_contract"]
    observed = dict(graph["shape_contract"])
    if session:
        observed["input_shape"] = session["input_shape"]
        observed["output_shape"] = session["output_shape"]
    observed["segment_frames"] = scnet_frames(
        expected["segment_samples"], expected["hop_length"]
    )
    contract = validate_graph_contract(observed, expected)
    report.update(
        {
            "artifact": artifact,
            "graph": {**graph, "contract": contract},
            "session": session,
        }
    )
    report["checks"] = {
        "artifact_pin": True,
        "shape_contract": contract["ok"],
        "frames_match_segment": observed["segment_frames"] == expected["segment_frames"],
        "provenance_complete": all(
            item["complete"] for item in provenance["items"].values()
        ),
        "equivalence_verified": provenance["equivalence_verified"],
        "substitution_allowed": provenance["substitution_allowed"],
    }
    report["status"] = (
        "substitution-supported"
        if all(report["checks"].values())
        else "unverified"
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument(
        "--onnx",
        type=Path,
        help="local compact ONNX file; nothing is downloaded when omitted",
    )
    parser.add_argument("--json-out", type=Path)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 unless provenance, equivalence and the graph contract are verified",
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--no-session", action="store_true")
    args = parser.parse_args(argv)

    try:
        metadata = load_metadata(args.metadata)
        report = build_report(
            metadata, args.onnx, runs=args.runs, with_session=not args.no_session
        )
    except CompactContractError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")

    provenance = report["provenance"]
    print(
        f"provenance: substitution_allowed={provenance['substitution_allowed']} "
        f"equivalence={provenance['equivalence_status']}"
    )
    for name, item in provenance["items"].items():
        state = "complete" if item["complete"] else "missing: " + ", ".join(item["missing"])
        print(f"  {name}: {state}")
    if report["graph"]:
        contract = report["graph"]["contract"]
        print(
            f"graph: shapes ok={contract['ok']} "
            f"unobserved={len(contract['unobserved'])} "
            f"serialized={report['graph']['sizes']['serialized_bytes']} B "
            f"folded={report['graph']['sizes']['folded_compute_bytes']} B"
        )
        for mismatch in contract["mismatches"]:
            print(f"  mismatch {mismatch['field']}: {mismatch['observed']} != {mismatch['expected']}")
    if report["session"]:
        session = report["session"]
        print(
            f"session: load={session['load_seconds']:.3f}s "
            f"median inference={session['inference_seconds']['median']:.3f}s "
            f"rss_delta={session['rss_delta_bytes']} B"
        )
    print(f"status: {report['status']}")
    if args.strict and report["status"] != "substitution-supported":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
