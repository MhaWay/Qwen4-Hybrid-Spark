#!/usr/bin/env bash
# Download (or verify) the pinned model checkpoints and tokenizer into the
# persistent Hugging Face cache. Idempotent: skips anything already present
# at the locked revision. XET is disabled (it caused problems in our testing).
#
# Usage: ./download.sh [--offline] [--workers N]
#   --offline   only verify; never touch the network
#   --workers   hf transfer workers (default 4)
set -euo pipefail

source config/defaults.env 2>/dev/null || true

HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_XET
OFFLINE=0
WORKERS=4

while [ $# -gt 0 ]; do
    case "$1" in
        --offline) OFFLINE=1; shift ;;
        --workers) WORKERS="$2"; shift 2 ;;
        -h|--help)
            echo "usage: download.sh [--offline] [--workers N]"
            exit 0 ;;
        *) echo "download.sh: unknown option: $1" >&2; exit 1 ;;
    esac
done

# Locked revisions from config/models.lock.json (source of truth).
MODELS=(
  "RadixArk/Qwen4-35B-A3B-NVFP4 7d83fac3c8f038eebf69d6373e332853fb5001a7"
  "Qwen/Qwen4-35B-A3B 849378c8db0d4537b7c6731738147378729d8920"
  "RadixArk/Qwen4-35B-A3B-Dflash2 cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
)

if [ "$OFFLINE" -eq 1 ]; then
    export HF_HUB_OFFLINE=1
fi

# Prefer the host huggingface-cli if present; otherwise run it in a throwaway
# container so no global Python installation is required on the host.
hf_download() {
    local repo="$1" rev="$2"
    if command -v huggingface-cli >/dev/null 2>&1; then
        huggingface-cli download "$repo" --revision "$rev"
    else
        docker run --rm \
            -v "$HF_CACHE:/root/.cache/huggingface" \
            -e HF_HUB_DISABLE_XET=1 \
            ${OFFLINE:+-e HF_HUB_OFFLINE=1} \
            python:3.12-slim \
            sh -c "pip install -q 'huggingface_hub[cli]' && huggingface-cli download '$repo' --revision '$rev'"
    fi
}

for entry in "${MODELS[@]}"; do
    repo="${entry%% *}"
    rev="${entry##* }"
    snap="$HF_CACHE/hub/models--${repo//\//--}/snapshots/$rev"
    # normalize: models--Owner--Name
    norm="models--$(echo "$repo" | tr '/' '-' | sed 's/^models--//')"
    snap="$HF_CACHE/hub/$norm/snapshots/$rev"
    if [ -d "$snap" ]; then
        echo "download.sh: already present: $repo @ ${rev:0:12}"
        continue
    fi
    if [ "$OFFLINE" -eq 1 ]; then
        echo "download.sh: ERROR: $repo @ ${rev:0:12} missing and --offline was given" >&2
        exit 1
    fi
    echo "download.sh: downloading $repo @ ${rev:0:12} ..."
    hf_download "$repo" "$rev"
done

echo "download.sh: done"
