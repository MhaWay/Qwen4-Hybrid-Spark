#!/usr/bin/env bash
# Build the Qwen4-Hybrid-Spark image locally.
#
# Usage:
#   ./build.sh                 # build as qwen4-spark:hybrid-v3 (default)
#   ./build.sh my-image:tag    # build as a custom tag
#
# Requirements: docker, network access to raw.githubusercontent.com
# (the DFlash2 taps patch is fetched from an immutable upstream commit and
# SHA-256 verified - the build fails closed on mismatch).
set -euo pipefail
cd "$(dirname "$0")"

# shellcheck source=config/defaults.env
set -a
source config/defaults.env
set +a

TAG="${1:-$BUILD_IMAGE}"

echo "build.sh: building image ${TAG}"
echo "build.sh: base image ${BASE_IMAGE}"

docker build \
    --platform linux/arm64 \
    --build-arg "BASE_IMAGE=${BASE_IMAGE}" \
    --tag "${TAG}" \
    .

echo "build.sh: done. Image: ${TAG}"
echo "build.sh: launch it with: ./launch.sh --image ${TAG}"
