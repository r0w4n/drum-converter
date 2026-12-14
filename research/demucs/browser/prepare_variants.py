#!/usr/bin/env python3
"""Build browser cost-reduction variants of the rewritten htdemucs ONNX graph.

Starting from the dynamo-exported rewrite graph (which writes weights to an
external-data sidecar), this inlines the weights and emits single-file variants:

  fp32  - the baseline graph, unchanged;
  fp16  - weights cast to float16 with float32 inputs/outputs kept;
  int8  - dynamic int8 weight quantisation (MatMul/Gemm-style ops);
  int4  - dynamic 4-bit weight quantisation, where the quantizer accepts it.

Each variant is validated with onnxruntime on CPU against the unmodified
PyTorch reference before it is ever handed to the browser probe, so a graph
that cannot even load is recorded as a failure with its exception. The
deterministic mixture and the PyTorch reference are written once for the page.

Everything is written outside the repository; no weights or audio are committed.

Usage:
    python prepare_variants.py --onnx rewrite.onnx --input mixture.wav \
        --out-dir browser-variants
"""

import argparse
import json
import os
import traceback

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
import torch
from demucs.pretrained import get_model


def single_file(model, path):
    onnx.external_data_helper.convert_model_from_external_data(model)
    onnx.save(model, path)
    return path


def si_sdr(reference, estimate):
    """Scale-invariant SDR (dB) of estimate against reference, as a 1-D array pair."""
    alpha = float((reference * estimate).sum() / ((reference * reference).sum() + 1e-12))
    target = alpha * reference
    noise = estimate - target
    return 10 * np.log10((target * target).sum() / ((noise * noise).sum() + 1e-12) + 1e-12)


def cpu_parity(path, input_name, feed, reference):
    """Run one variant on CPU and return per-stem SNR / max abs error or an error."""
    try:
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        output = sess.run(None, {input_name: feed})[0]
    except Exception:
        return {"loads": False, "error": traceback.format_exc(limit=3)}
    ref = reference.reshape(output.shape[0], -1)
    got = output.reshape(output.shape[0], -1)
    stems = []
    for s in range(ref.shape[0]):
        r = ref[s].astype(np.float64)
        g = got[s].astype(np.float64)
        err = g - r
        stems.append({
            "snr_db": float(10 * np.log10((r * r).sum() / ((err * err).sum() + 1e-12) + 1e-12)),
            "si_sdr_db": float(si_sdr(r, g)),
            "max_abs_error": float(np.abs(err).max()),
            "ref_rms": float(np.sqrt((r * r).mean())),
        })
    return {
        "loads": True,
        "overall_snr_db": float(10 * np.log10((ref * ref).sum() / (((got - ref) ** 2).sum()) + 1e-12)),
        "overall_si_sdr_db": float(si_sdr(ref.reshape(-1), got.reshape(-1))),
        "max_abs_error": float(np.abs(got - ref).max()),
        "per_stem": stems,
        "onnx_bytes": os.path.getsize(path),
    }


def cpu_parity_isolated(path, input_name, feed, reference):
    """Run cpu_parity in a forked child so an ONNX Runtime abort is a recorded
    failure rather than a crash of the whole variant build."""
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:  # child
        os.close(read_fd)
        try:
            result = cpu_parity(path, input_name, feed, reference)
        except BaseException as exc:  # noqa: BLE001 - report anything
            result = {"loads": False, "error": repr(exc)}
        os.write(write_fd, json.dumps(result).encode())
        os.close(write_fd)
        os._exit(0)
    os.close(write_fd)
    chunks = []
    while True:
        chunk = os.read(read_fd, 65536)
        if not chunk:
            break
        chunks.append(chunk)
    os.close(read_fd)
    _, status = os.waitpid(pid, 0)
    if os.WIFSIGNALED(status):
        return {"loads": False,
                "error": f"ONNX Runtime child process crashed with signal {os.WTERMSIG(status)}"}
    if not chunks:
        return {"loads": False,
                "error": f"ONNX Runtime child exited {os.WEXITSTATUS(status)} without a result"}
    return json.loads(b"".join(chunks))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True, help="rewritten htdemucs ONNX (may be external data)")
    parser.add_argument("--input", required=True, help="deterministic mixture WAV")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--variants", default="fp32,fp16,int8,int4")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    def load_base():
        # Reload per variant: float16 conversion mutates the graph it is given.
        m = onnx.load(args.onnx)
        onnx.external_data_helper.convert_model_from_external_data(m)
        return m

    base = load_base()
    audio, sr = sf.read(args.input, always_2d=True, dtype="float32")
    mix = torch.from_numpy(audio.T)[None]
    input_name = base.graph.input[0].name
    output_name = base.graph.output[0].name
    feed = mix.numpy().astype(np.float32)
    mix.numpy().astype(np.float32).tofile(os.path.join(args.out_dir, "input.bin"))

    bag = get_model("htdemucs")
    bag.eval()
    ref_model = bag.models[0]
    assert sr == ref_model.samplerate
    with torch.no_grad():
        expected = ref_model(mix)
    expected.numpy().astype(np.float32).tofile(os.path.join(args.out_dir, "reference.bin"))
    reference = expected.numpy().astype(np.float32)
    meta = {
        "input_shape": list(mix.shape),
        "output_shape": list(expected.shape),
        "sources": list(ref_model.sources),
        "samplerate": sr,
        "input_name": input_name,
        "output_name": output_name,
    }

    requested = [v.strip() for v in args.variants.split(",") if v.strip()]
    manifest = {"base_meta": meta, "variants": {}}
    for variant in requested:
        entry = {"variant": variant}
        path = os.path.join(args.out_dir, f"model-{variant}.onnx")
        try:
            if variant == "fp32":
                single_file(load_base(), path)
                entry["transform"] = "none (baseline)"
            elif variant == "fp16":
                from onnxruntime.transformers.float16 import convert_float_to_float16
                fp16 = convert_float_to_float16(load_base(), keep_io_types=True)
                single_file(fp16, path)
                entry["transform"] = "float16 weights, float32 io"
            elif variant == "fp16b":
                from onnxruntime.transformers.float16 import convert_float_to_float16
                # Keep ScatterND in float32: its MLFloat16 CPU/WASM kernel with
                # reduction="add" is missing and aborts the session.
                fp16 = convert_float_to_float16(load_base(), keep_io_types=True,
                                               op_block_list=["ScatterND"])
                single_file(fp16, path)
                entry["transform"] = "float16 weights, float32 io, ScatterND kept fp32"
            elif variant in ("int8", "int4"):
                from onnxruntime.quantization import QuantType, quantize_dynamic
                qtype = QuantType.QInt8 if variant == "int8" else QuantType.QInt4
                quantize_dynamic(load_base(), path, weight_type=qtype,
                                 per_channel=False, reduce_range=False,
                                 use_external_data_format=False)
                entry["transform"] = f"dynamic {variant} weight quantisation"
            else:
                entry["skipped"] = "unknown variant"
                manifest["variants"][variant] = entry
                continue
        except Exception:
            entry["built"] = False
            entry["error"] = traceback.format_exc(limit=4)
            manifest["variants"][variant] = entry
            print(f"[{variant}] BUILD FAILED")
            continue
        entry["built"] = True
        entry["onnx_bytes"] = os.path.getsize(path)
        entry["cpu_check"] = cpu_parity_isolated(path, input_name, feed, reference)
        manifest["variants"][variant] = entry
        status = "loads" if entry["cpu_check"].get("loads") else "LOAD FAILED"
        print(f"[{variant}] {entry['onnx_bytes']} bytes, CPU {status}")

    with open(os.path.join(args.out_dir, "variants.json"), "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
