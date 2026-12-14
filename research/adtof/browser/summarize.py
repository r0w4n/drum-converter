#!/usr/bin/env python3
"""Summarise ADTOF browser results against the Python ONNX Runtime reference.

Reads ``reference.json`` from the fixture directory and one or more browser
result JSON files produced by ``run_browser.mjs``, then prints a Markdown table
with browser latency, Python CPU latency, the browser/Python ratio, WASM memory
and parity.

Usage:
    python summarize.py FIXTURE_DIR BROWSER_RESULT.json [MORE.json ...]
"""
import json
import os
import sys


def load(path):
    with open(path) as fh:
        return json.load(fh)


def fmt(value, suffix=""):
    return "n/a" if value is None else f"{value:.1f}{suffix}"


def main(fixture_dir, result_paths):
    reference = load(os.path.join(fixture_dir, "reference.json"))
    print(f"Model: `{reference['model']}` ({reference['model_bytes']} bytes, "
          f"sha256 `{reference['model_sha256'][:12]}…`), onnxruntime {reference['onnxruntime']}")
    print()
    for result_path in result_paths:
        wrapper = load(result_path)
        result = wrapper.get("result", wrapper)
        print(f"### {wrapper.get('label', result_path)}")
        print()
        print(f"Chromium: {wrapper.get('chromium', 'n/a')}; threads requested "
              f"{wrapper.get('threads')}; COOP/COEP: {wrapper.get('coop_coep')}; "
              f"crossOriginIsolated: {result.get('crossOriginIsolated')}; "
              f"SharedArrayBuffer: {result.get('sharedArrayBufferPresent')}; "
              f"hardwareConcurrency: {result.get('hardwareConcurrency')}")
        print(f"Session load: {fmt(result.get('load_ms'), ' ms')}; "
              f"WASM memory after load: {result.get('memory_after_load', {}).get('wasm_bytes')} bytes")
        print()
        print("| frames | audio s | browser median ms | browser min/max ms | python median ms | browser/python | max abs diff | WASM bytes after |")
        print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for entry in result.get("lengths", []):
            python = reference["python"].get(str(entry["frames"]), {})
            python_median = python.get("median_ms")
            ratio = None
            if python_median:
                ratio = entry["median_ms"] / python_median
            print(f"| {entry['frames']} | {entry['audio_seconds']:.0f} | "
                  f"{entry['median_ms']:.1f} | {entry['min_ms']:.1f}/{entry['max_ms']:.1f} | "
                  f"{fmt(python_median)} | {fmt(ratio, 'x')} | "
                  f"{entry['max_abs_diff']:.2e} | "
                  f"{entry.get('memory_after', {}).get('wasm_bytes')} |")
        webgpu = result.get("webgpu", {})
        print()
        print(f"WebGPU: validated={webgpu.get('validated')} "
              f"(navigator.gpu={webgpu.get('navigator_gpu_present')}, "
              f"adapter={webgpu.get('adapter_obtained')}, "
              f"session={webgpu.get('session_created')}) - {webgpu.get('note')}")
        if result.get("status") != "ok":
            print(f"Status: {result.get('status')} - {result.get('message')}")
        print()
    print("Browser and Python numbers are from the same CPU-only CI machine; "
          "they are not user-hardware results.")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        raise SystemExit(2)
    main(sys.argv[1], sys.argv[2:])
