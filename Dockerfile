# Qwen4-Hybrid-Spark image.
#
# Based on the exact vLLM image used for the validated Hybrid DFlash2-3
# configuration on NVIDIA DGX Spark (GB10 / SM121a):
#
#   vllm/vllm-openai:qwen4 @ sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
#
# The tag 'qwen4' is a custom build; the digest above pins the exact ARM64
# manifest used on the reference host. Do NOT float this base.
#
# This image:
#   1. applies the experimental SM121a native CAKE NVFP4 patch,
#   2. applies the DFlash2 hidden-state taps patch (fetched from an
#      immutable upstream commit, SHA-256 verified - not redistributed),
#   3. verifies integrity of every modified source,
#   4. runs GPU-free static checks,
#   5. keeps the working vLLM entrypoint, exposes port 8000,
#   6. contains NO model checkpoints, credentials or personal caches.
#
# NOTE: a successful build does NOT certify GPU behaviour. The four SM121a
# CAKE libraries are JIT-compiled on first run on the target device.

ARG BASE_IMAGE=vllm/vllm-openai:qwen4@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
FROM ${BASE_IMAGE}

ARG VLLM_VERSION=0.1.dev26393+gf247de72b
ARG FLASHINFER_VERSION=0.7.6
ARG DF2_TAPS_COMMIT=2020f8c51f7de00775e4025660fffc49d3cfcbda
ARG DF2_TAPS_SHA256=6ad709be41efe12aac876d7b92576bfdd0839d0f891bb69461d163dd0c85768b

LABEL org.opencontainers.image.title="Qwen4-Hybrid-Spark" \
      org.opencontainers.image.description="Qwen4-35B-A3B NVFP4 with native SM121a CAKE KV cache and DFlash2 speculative decoding for NVIDIA DGX Spark (GB10)" \
      org.opencontainers.image.url="https://github.com/MhaWay/Qwen4-Hybrid-Spark" \
      org.opencontainers.image.source="https://github.com/MhaWay/Qwen4-Hybrid-Spark" \
      org.opencontainers.image.version="v1.0.0" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.base.name="vllm/vllm-openai:qwen4" \
      org.opencontainers.image.base.digest="sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286" \
      dev.dsh.vllm.version="${VLLM_VERSION}" \
      dev.dsh.flashinfer.version="${FLASHINFER_VERSION}" \
      dev.dsh.df2-taps.commit="${DF2_TAPS_COMMIT}"

# Patch 1: SM121a native CAKE NVFP4 (experimental compatibility patch).
COPY patches/patch_sm121.py /tmp/patch_sm121.py
RUN python3 /tmp/patch_sm121.py \
    && rm -f /tmp/patch_sm121.py

# Patch 2: DFlash2 hidden-state taps. Fetched from the immutable upstream
# commit and verified against the expected SHA-256; the upstream repository
# carries no license, so the patch is NOT vendored in this image build
# context - the fetcher fails closed on any hash mismatch.
COPY patches/fetch_dflash2_taps.sh /tmp/fetch_dflash2_taps.sh
RUN /tmp/fetch_dflash2_taps.sh /tmp \
    && python3 /tmp/apply_dflash2_taps.py \
    && rm -f /tmp/fetch_dflash2_taps.sh /tmp/apply_dflash2_taps.py

# GPU-free static checks: python syntax + marker verification.
RUN python3 -m py_compile \
        /usr/local/lib/python3.14/dist-packages/flashinfer/experimental/cake_qsa_nvfp4/cake_jit.py \
    && grep -q "sm_121a" \
        /usr/local/lib/python3.14/dist-packages/flashinfer/experimental/cake_qsa_nvfp4/cake_jit.py \
    && grep -rq "qwen4-spark-dflash2-taps" \
        /usr/local/lib/python3.14/dist-packages/vllm/ \
    && echo "static checks passed (GPU runtime checks NOT performed by this build)"

EXPOSE 8000

# vLLM entrypoint is inherited from the base image; nothing is overridden.
# The container must be started with the model arguments (see launch.sh).
