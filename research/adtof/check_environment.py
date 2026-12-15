#!/usr/bin/env python3
"""Lightweight ADTOF environment check: pinned versions and checkpoint checksums.

This never downloads anything and never imports TensorFlow. When the ADTOF cache
is absent it prints a SKIP line with the reason and exits 0, so it is safe to run
in CI or from the repository root before the environment exists. Run it with the
bootstrap virtualenv's Python to verify installed package versions.

Usage:
    python check_environment.py [--cache DIR] [--require]
    ADTOF_CACHE=/path/to/cache python check_environment.py --require

Exit codes:
    0   everything present was verified (or the cache is absent and --require
        was not given)
    1   a checksum or version mismatch, a missing package when --require is set,
        or the cache is absent with --require
    2   usage error
"""
import argparse
import hashlib
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path

ADTOF_COMMIT = "b3968fb332f69b65ee07c089fc62f436503755db"
CHECKPOINT = {
    "Frame_RNN_adtofAll_0.data-00000-of-00001": "ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779",
    "Frame_RNN_adtofAll_0.index": "3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f",
}
# Versions that matter for reproducing the recorded results. madmom is a git
# build without a stable release version, so only its presence is required.
KEY_PACKAGES = (
    "tensorflow",
    "tf-keras",
    "keras",
    "librosa",
    "numpy",
    "pandas",
    "scikit-learn",
    "onnx",
    "onnxruntime",
    "tf2onnx",
    "soundfile",
    "pretty-midi",
    "madmom",
)
HERE = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(name):
    return name.lower().replace("_", "-").replace(".", "-")


def locked_versions(lock_path):
    """Parse `name==version` pins from requirements.lock.txt."""
    pins = {}
    if not lock_path.is_file():
        return pins
    for line in lock_path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" not in line or line.startswith(("-", "git+")):
            continue
        name, version = line.split("==", 1)
        if " @ " in name:  # `madmom @ git+...`
            continue
        pins[canonical(name.strip())] = version.strip()
    return pins


def check_checkout(adtof_dir):
    problems = []
    models = adtof_dir / "adtof" / "models"
    for name, expected in CHECKPOINT.items():
        path = models / name
        if not path.is_file():
            problems.append(f"missing checkpoint file {path}")
            continue
        actual = sha256(path)
        if actual != expected:
            problems.append(f"checkpoint {name} sha256 {actual}, want {expected}")
        else:
            print(f"PASS checkpoint {name} sha256 {actual}")
    if (adtof_dir / ".git").is_dir():
        head = subprocess.run(
            ["git", "-C", str(adtof_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=False,
        ).stdout.strip()
        if head != ADTOF_COMMIT:
            problems.append(f"ADTOF commit {head or 'unknown'}, want {ADTOF_COMMIT}")
        else:
            print(f"PASS ADTOF commit {head}")
    else:
        print("SKIP ADTOF commit (no .git directory; checksums still verified)")
    return problems


def check_versions(require):
    pins = locked_versions(HERE / "requirements.lock.txt")
    installed = {}
    missing = []
    for name in KEY_PACKAGES:
        try:
            installed[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            missing.append(name)

    if len(missing) == len(KEY_PACKAGES):
        print("SKIP package versions (none installed; run with the bootstrap virtualenv Python)")
        return [] if not require else ["no key packages installed"]

    problems = []
    for name in missing:
        # Without --require a partial environment is only skipped: the check is
        # documented as safe to run from the repository root before the
        # bootstrap virtualenv exists.
        if require:
            problems.append(f"missing package {name}")
        else:
            print(f"SKIP {name} (not installed)")
    for name, version in sorted(installed.items()):
        expected = pins.get(canonical(name))
        if expected and version != expected:
            problems.append(f"{name} {version}, want {expected}")
        else:
            print(f"PASS {name} {version}" + (f" (lock {expected})" if expected else ""))
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", default=os.environ.get("ADTOF_CACHE") or str(Path.home() / ".cache" / "adtof"),
                        help="ADTOF cache directory (default: $ADTOF_CACHE or ~/.cache/adtof)")
    parser.add_argument("--require", action="store_true",
                        help="fail instead of skipping when the cache or packages are absent")
    args = parser.parse_args(argv)

    cache = Path(args.cache).expanduser().resolve()
    adtof_dir = cache / "ADTOF"
    checkpoint_present = (adtof_dir / "adtof" / "models" / next(iter(CHECKPOINT))).is_file()

    problems = []
    if not checkpoint_present:
        message = f"SKIP ADTOF cache absent at {cache} (run research/adtof/bootstrap_env.sh)"
        print(message)
        if args.require:
            problems.append(message)
    else:
        problems += check_checkout(adtof_dir)
    problems += check_versions(args.require)

    if problems:
        for problem in problems:
            print(f"FAIL {problem}")
        return 1
    print("OK environment check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
