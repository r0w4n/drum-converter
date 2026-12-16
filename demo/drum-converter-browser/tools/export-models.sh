#!/usr/bin/env bash
# Export the two ONNX models used by the Drum Converter browser alpha.
#
# This is the reproducible in-CI path: it bootstraps the pinned ADTOF
# environment, creates the pinned Open-Unmix environment, verifies the source
# checkpoints against the checksums recorded in the research records, and
# writes only the exported models. Every payload lives outside the checkout or
# under the gitignored model/ directory, so nothing here can enter a commit.
#
# Usage (normally called by the owner Pages workflow):
#
#   demo/drum-converter-browser/tools/export-models.sh
#   demo/drum-converter-browser/tools/export-models.sh --out /tmp/models
#   demo/drum-converter-browser/tools/export-models.sh --check
#   demo/drum-converter-browser/tools/export-models.sh --force
#
# Options:
#   --out DIR        where to write drums-core.onnx / adtof.onnx
#                    (default: demo/drum-converter-browser/model, gitignored)
#   --work-dir DIR   scratch environment and intermediate files
#                    (default: $RUNNER_TEMP/drum-converter-model-export)
#   --force          re-export even when an output already exists
#   --skip-adtof     only export the Open-Unmix drums core
#   --skip-drums     only export ADTOF
#   --check          verify existing outputs and cached checkpoints, no install
#   -h, --help       show this help
#
# Environment overrides:
#   DRUM_ASSETS_CACHE  research asset cache (default: $RUNNER_TEMP/drum-converter-assets)
#   ADTOF_CACHE        ADTOF bootstrap cache (default: <work-dir>/adtof-cache)
#   TORCH_HOME         Open-Unmix weight cache (default: <work-dir>/torch-home)
#   DRUM_UNMIX_VENV    Open-Unmix virtualenv (default: <work-dir>/openunmix-venv)
#   PYTHON             Python interpreter for new virtualenvs (default: python3)
#
# Exit codes: 0 success, 1 export/verification failure, 2 usage error.
#
# Licences: Open-Unmix umxhq weights are MIT as published but trained on
# MUSDB18-HQ (non-commercial); ADTOF is CC BY-NC-SA 4.0. See
# MODEL-LICENSES.md. This script grants no redistribution rights.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEMO_DIR="$(cd "$HERE/.." && pwd)"
REPO_ROOT="$(cd "$DEMO_DIR/../.." && pwd)"

ASSETS_PY="$REPO_ROOT/research/assets/assets.py"
ADTOF_BOOTSTRAP="$REPO_ROOT/research/adtof/bootstrap_env.sh"
ADTOF_EXPORT="$REPO_ROOT/research/adtof/export_onnx.py"
REFERENCE_PIPELINE="$REPO_ROOT/research/separation-strategy/reference_pipeline.py"
MAKE_SIGNAL="$REPO_ROOT/research/separation-strategy/make_test_signal.py"

# Pinned payload identities. Sources:
#   docs/research/records/2026-12-14-separation-alternatives-browser-viability.md
#   docs/research/records/2026-12-15-adtof-reproducible-environment-and-deterministic-export.md
UNMIX_DRUMS_FILE="drums-9619578f.pth"
UNMIX_DRUMS_SHA256="9619578f885c54737cb0234f9f9a4a679ee4f31438fd77fd1dbe02bb16c2da0a"
UNMIX_DRUMS_BYTES="35637796"
ADTOF_DATA_FILE="Frame_RNN_adtofAll_0.data-00000-of-00001"
ADTOF_INDEX_FILE="Frame_RNN_adtofAll_0.index"
ADTOF_DATA_SHA256="ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779"
ADTOF_INDEX_SHA256="3fe35e421c448c395984168cd3aa1f979def902df784b6766291e55bb9aa069f"

# Pinned Python packages, matching the versions in the research records and
# demo README. Do not float these.
TORCH_PACKAGE="torch==2.15.0+cpu"
TORCHVISION_AUDIO_PACKAGE="torchaudio==2.11.1+cpu"
UNMIX_PACKAGES=(
  "numpy==2.5.5"
  "onnx==1.23.2"
  "onnxruntime==1.32.0"
  "soundfile==0.14.0"
  "tqdm==4.70.1"
)
UNMIX_PACKAGE="openunmix==1.3.0"
PYTHON="${PYTHON:-python3}"

OUT_DIR="$DEMO_DIR/model"
WORK_DIR="${DRUM_MODEL_WORK_DIR:-${RUNNER_TEMP:-/tmp}/drum-converter-model-export}"
ASSET_CACHE="${DRUM_ASSETS_CACHE:-${RUNNER_TEMP:-/tmp}/drum-converter-assets}"
ADTOF_CACHE="${ADTOF_CACHE:-$WORK_DIR/adtof-cache}"
TORCH_HOME="${TORCH_HOME:-$WORK_DIR/torch-home}"
UNMIX_VENV="${DRUM_UNMIX_VENV:-$WORK_DIR/openunmix-venv}"

FORCE=0
CHECK_ONLY=0
SKIP_ADTOF=0
SKIP_DRUMS=0

log() { printf '[export-models] %s\n' "$*" >&2; }
die() { log "error: $*"; exit 1; }

usage() {
  awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "${BASH_SOURCE[0]}"
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --out) [ "$#" -ge 2 ] || die "--out needs a directory"; OUT_DIR="$2"; shift 2 ;;
    --work-dir) [ "$#" -ge 2 ] || die "--work-dir needs a directory"; WORK_DIR="$2"; shift 2 ;;
    --force) FORCE=1; shift ;;
    --check) CHECK_ONLY=1; shift ;;
    --skip-adtof) SKIP_ADTOF=1; shift ;;
    --skip-drums) SKIP_DRUMS=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) log "unknown argument: $1"; usage; exit 2 ;;
  esac
done

if [ "$SKIP_ADTOF" -eq 1 ] && [ "$SKIP_DRUMS" -eq 1 ]; then
  die "both exports are skipped; nothing to do"
fi

case "$OUT_DIR" in
  /*) ;;
  *) OUT_DIR="$PWD/$OUT_DIR" ;;
esac

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

file_bytes() {
  wc -c < "$1" | tr -d ' '
}

verify_file() {
  local path="$1" expected_sha="$2" expected_bytes="${3:-}" label="$4"
  [ -f "$path" ] || die "$label not found at $path"
  local got_sha got_bytes
  got_sha="$(sha256 "$path")"
  got_bytes="$(file_bytes "$path")"
  if [ "$got_sha" != "$expected_sha" ]; then
    die "$label checksum mismatch: got $got_sha, expected $expected_sha ($path)"
  fi
  if [ -n "$expected_bytes" ] && [ "$got_bytes" != "$expected_bytes" ]; then
    die "$label size mismatch: got $got_bytes bytes, expected $expected_bytes ($path)"
  fi
  log "verified $label: $got_sha ($got_bytes bytes)"
}

# Models may only land in the gitignored demo model directory or outside the
# repository. Anything else could be captured by the trusted commit step.
mkdir -p "$OUT_DIR"
OUT_REAL="$(realpath -m "$OUT_DIR")"
MODEL_REAL="$(realpath -m "$DEMO_DIR/model")"
REPO_REAL="$(realpath -m "$REPO_ROOT")"
case "$OUT_REAL/" in
  "$MODEL_REAL/"*) ;;
  "$REPO_REAL/"*) die "refusing to write models inside the repository at $OUT_REAL; use $MODEL_REAL or an external directory" ;;
esac
mkdir -p "$WORK_DIR" "$ASSET_CACHE"

log "output:   $OUT_REAL"
log "work dir: $WORK_DIR"
log "assets:   $ASSET_CACHE"

fetch_asset() {
  local name="$1"
  "$PYTHON" "$ASSETS_PY" --cache-dir "$ASSET_CACHE" fetch "$name"
}

asset_path() {
  local name="$1" filename="$2"
  printf '%s/%s/%s\n' "$ASSET_CACHE" "$name" "$filename"
}

ensure_unmix_env() {
  if [ ! -x "$UNMIX_VENV/bin/python" ]; then
    log "creating Open-Unmix virtualenv at $UNMIX_VENV"
    "$PYTHON" -m venv "$UNMIX_VENV"
  fi
  local pins marker
  pins="torch=2.15.0+cpu;torchaudio=2.11.1+cpu;${UNMIX_PACKAGES[*]};$UNMIX_PACKAGE"
  marker="$UNMIX_VENV/.drum-converter-pins"
  if [ "$(cat "$marker" 2>/dev/null || true)" = "$pins" ]; then
    log "Open-Unmix environment already matches the pins"
    return
  fi
  log "installing pinned Open-Unmix dependencies (CPU only)"
  "$UNMIX_VENV/bin/python" -m pip install --quiet --upgrade pip
  "$UNMIX_VENV/bin/pip" install --index-url https://download.pytorch.org/whl/cpu \
    "$TORCH_PACKAGE" "$TORCHVISION_AUDIO_PACKAGE"
  "$UNMIX_VENV/bin/pip" install "${UNMIX_PACKAGES[@]}"
  "$UNMIX_VENV/bin/pip" install --no-deps "$UNMIX_PACKAGE"
  printf '%s\n' "$pins" > "$marker"
}

# openunmix 1.3.0 calls torch.hub.load_state_dict_from_url, which looks in
# $TORCH_HOME/hub/checkpoints/<filename>. Seed that cache from the verified
# research asset so the download is never unverified.
prepare_unmix_checkpoint() {
  fetch_asset openunmix-umxhq-drums
  local cached
  cached="$(asset_path openunmix-umxhq-drums "$UNMIX_DRUMS_FILE")"
  verify_file "$cached" "$UNMIX_DRUMS_SHA256" "$UNMIX_DRUMS_BYTES" "Open-Unmix drums checkpoint"
  mkdir -p "$TORCH_HOME/hub/checkpoints"
  local target="$TORCH_HOME/hub/checkpoints/$UNMIX_DRUMS_FILE"
  if [ -f "$target" ] && [ "$(sha256 "$target")" = "$UNMIX_DRUMS_SHA256" ]; then
    log "Open-Unmix checkpoint already in $TORCH_HOME"
  else
    ln -sf "$cached" "$target"
    log "linked Open-Unmix checkpoint into $TORCH_HOME/hub/checkpoints"
  fi
}

export_drums() {
  local final="$OUT_DIR/drums-core.onnx"
  if [ -f "$final" ] && [ "$FORCE" -eq 0 ] && [ "$CHECK_ONLY" -eq 0 ]; then
    log "$final already exists; skipping export (use --force to re-export)"
    return
  fi
  if [ "$CHECK_ONLY" -eq 1 ]; then
    [ -f "$final" ] || die "missing $final (run without --check to export)"
    log "found $final: $(sha256 "$final") ($(file_bytes "$final") bytes)"
    return
  fi
  prepare_unmix_checkpoint
  ensure_unmix_env
  local signal_dir="$WORK_DIR/signal" work="$WORK_DIR/openunmix"
  "$UNMIX_VENV/bin/python" "$MAKE_SIGNAL" --out-dir "$signal_dir"
  TORCH_HOME="$TORCH_HOME" "$UNMIX_VENV/bin/python" "$REFERENCE_PIPELINE" \
    --signal-dir "$signal_dir" --work-dir "$work" \
    --targets drums --niter 0 --export-onnx \
    --json-out "$WORK_DIR/openunmix-export.json"
  [ -f "$work/drums-core.onnx" ] || die "Open-Unmix export did not produce $work/drums-core.onnx"
  cp "$work/drums-core.onnx" "$final"
  log "wrote $final: $(sha256 "$final") ($(file_bytes "$final") bytes)"
}

prepare_adtof_checkpoint() {
  local models="$ADTOF_CACHE/ADTOF/adtof/models"
  verify_file "$models/$ADTOF_DATA_FILE" "$ADTOF_DATA_SHA256" "" "ADTOF checkpoint data"
  verify_file "$models/$ADTOF_INDEX_FILE" "$ADTOF_INDEX_SHA256" "" "ADTOF checkpoint index"
}

export_adtof() {
  local final="$OUT_DIR/adtof.onnx"
  if [ -f "$final" ] && [ "$FORCE" -eq 0 ] && [ "$CHECK_ONLY" -eq 0 ]; then
    log "$final already exists; skipping export (use --force to re-export)"
    return
  fi
  if [ "$CHECK_ONLY" -eq 1 ]; then
    [ -f "$final" ] || die "missing $final (run without --check to export)"
    log "found $final: $(sha256 "$final") ($(file_bytes "$final") bytes)"
    prepare_adtof_checkpoint
    return
  fi
  log "bootstrapping the pinned ADTOF environment (this installs TensorFlow; it is the slow step)"
  ADTOF_CACHE="$ADTOF_CACHE" PYTHON="$PYTHON" "$ADTOF_BOOTSTRAP"
  prepare_adtof_checkpoint
  local out="$WORK_DIR/adtof/adtof.onnx"
  mkdir -p "$(dirname "$out")"
  (
    cd "$REPO_ROOT/research/adtof"
    # shellcheck disable=SC1091
    . "$ADTOF_CACHE/env.sh"
    TF_USE_LEGACY_KERAS=1 "$ADTOF_CACHE/venv/bin/python" export_onnx.py "$out" 17
  )
  [ -f "$out" ] || die "ADTOF export did not produce $out"
  cp "$out" "$final"
  log "wrote $final: $(sha256 "$final") ($(file_bytes "$final") bytes)"
  log "ADTOF ONNX bytes are not deterministic; verify numerical parity with research/adtof/smoke_parity.py"
}

[ "$SKIP_DRUMS" -eq 1 ] || export_drums
[ "$SKIP_ADTOF" -eq 1 ] || export_adtof

log "done. Expected filenames: drums-core.onnx, adtof.onnx"
log "next: node tools/model-manifest.mjs --drums <drums-core.onnx> --adtof <adtof.onnx> --out model/manifest.json"
