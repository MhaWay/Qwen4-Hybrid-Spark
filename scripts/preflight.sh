#!/usr/bin/env bash
# Preflight checks for Qwen4-Hybrid-Spark. Non-destructive: verifies
# platform, Docker, NVIDIA Container Toolkit, GPU presence and cache dirs.
# Exits non-zero on any hard failure; warnings are non-blocking.
set -euo pipefail

warn() { echo "preflight: WARNING: $*" >&2; }
ok()   { echo "preflight: OK: $*"; }
fail() { echo "preflight: ERROR: $*" >&2; exit 1; }

# --- platform ---
ARCH="$(uname -m)"
case "$ARCH" in
    aarch64|arm64) ok "architecture $ARCH" ;;
    *) warn "this recipe targets ARM64 (NVIDIA DGX Spark / GB10); running on $ARCH" ;;
esac

# --- docker ---
command -v docker >/dev/null 2>&1 || fail "docker is not installed"
docker info >/dev/null 2>&1 || fail "cannot talk to the docker daemon (is it running? are you in the docker group?)"
ok "docker daemon reachable"

# --- nvidia container toolkit / gpu ---
if docker info 2>/dev/null | grep -qi 'nvidia'; then
    ok "nvidia runtime visible to docker"
else
    warn "nvidia runtime not confirmed in docker info; GPU access may fail"
fi

# --- cache dirs (created if missing; never removes anything) ---
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
FLASHINFER_CACHE="${FLASHINFER_CACHE:-$HOME/.cache/flashinfer}"
for d in "$HF_CACHE" "$FLASHINFER_CACHE"; do
    if [ -d "$d" ]; then
        ok "cache dir present: $d"
    else
        mkdir -p "$d" && ok "created cache dir: $d"
    fi
done

# --- curl (used by launch.sh readiness poll) ---
command -v curl >/dev/null 2>&1 || warn "curl not found; launch.sh readiness polling will fail"

ok "preflight complete"
