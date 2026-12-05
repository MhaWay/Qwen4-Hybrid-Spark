#!/usr/bin/env bash
# Non-destructive tests for launch.sh argument handling.
# Uses --dry-run exclusively: no containers are created or modified.
set -uo pipefail

cd "$(dirname "$0")/.."
PASS=0
FAIL=0

check() {
    local name="$1"; shift
    local out
    if out=$("$@" 2>&1); then
        echo "ok: $name"
        PASS=$((PASS+1))
    else
        echo "FAIL: $name"
        echo "$out" | head -5 | sed 's/^/    /'
        FAIL=$((FAIL+1))
    fi
}

# fixed-string grep; needle may start with '-'
has() { grep -qF -- "$1"; }

assert_contains() {
    local name="$1" needle="$2"; shift 2
    local out
    if out=$("$@" 2>&1) && printf '%s' "$out" | has "$needle"; then
        echo "ok: $name"
        PASS=$((PASS+1))
    else
        echo "FAIL: $name (missing: $needle)"
        echo "$out" | head -5 | sed 's/^/    /'
        FAIL=$((FAIL+1))
    fi
}

assert_absent() {
    local name="$1" needle="$2"; shift 2
    local out
    if out=$("$@" 2>&1) && ! printf '%s' "$out" | has "$needle"; then
        echo "ok: $name"
        PASS=$((PASS+1))
    else
        echo "FAIL: $name (unexpectedly present: $needle)"
        FAIL=$((FAIL+1))
    fi
}

assert_exit() {
    local name="$1" code="$2"; shift 2
    local out ec=0
    out=$("$@" 2>&1) || ec=$?
    if [ "$ec" -eq "$code" ]; then
        echo "ok: $name"
        PASS=$((PASS+1))
    else
        echo "FAIL: $name (exit $ec, want $code)"
        echo "$out" | head -3 | sed 's/^/    /'
        FAIL=$((FAIL+1))
    fi
}

echo "== launch.sh dry-run tests =="

# NOTE: dry-run displays the docker command with printf %q, which escapes
# some characters for display. Assertions below match the RAW argument
# content where possible and the displayed form otherwise.

# 1. Default dry-run
check "dry-run defaults exit 0" ./launch.sh --dry-run
assert_contains "kv bytes 25GiB" "26843545600" ./launch.sh --dry-run
assert_contains "kv dtype nvfp4" "nvfp4" ./launch.sh --dry-run
assert_contains "block-size 2304" "2304" ./launch.sh --dry-run
assert_contains "indexer fp8" "fp8" ./launch.sh --dry-run
assert_contains "dflash method" '\"method\":\"dflash\"' ./launch.sh --dry-run
assert_contains "3 spec tokens" '\"num_speculative_tokens\":3' ./launch.sh --dry-run
assert_contains "probabilistic sampling" '\"draft_sample_method\":\"probabilistic\"' ./launch.sh --dry-run
assert_contains "block rejection" '\"rejection_sample_method\":\"block\"' ./launch.sh --dry-run
assert_contains "draft kv bfloat16" '\"kv_cache_dtype\":\"bfloat16\"' ./launch.sh --dry-run
assert_contains "marlin moe" "marlin" ./launch.sh --dry-run
assert_contains "engram disk offload" '\"disk_offload\":true' ./launch.sh --dry-run
assert_contains "max-model-len auto" "auto" ./launch.sh --dry-run
assert_contains "gpu-mem 0.65" "0.65" ./launch.sh --dry-run
assert_contains "prefix caching" "--enable-prefix-caching" ./launch.sh --dry-run
assert_contains "reasoning map present" "--reasoning-effort-map" ./launch.sh --dry-run
assert_contains "tool parser qwen4" "qwen4" ./launch.sh --dry-run
assert_contains "bind 127.0.0.1 default" "127.0.0.1:8000:8000" ./launch.sh --dry-run
assert_contains "restart unless-stopped" "unless-stopped" ./launch.sh --dry-run
assert_contains "hf cache mount" ":/root/.cache/huggingface" ./launch.sh --dry-run
assert_contains "flashinfer cache mount" ":/root/.cache/flashinfer" ./launch.sh --dry-run
assert_contains "xet disabled env" "HF_HUB_DISABLE_XET=1" ./launch.sh --dry-run
assert_contains "marlin atomic add env" "VLLM_MARLIN_USE_ATOMIC_ADD=1" ./launch.sh --dry-run
assert_contains "rust frontend env" "VLLM_USE_RUST_FRONTEND=1" ./launch.sh --dry-run
assert_contains "quant GDN target regex" 'linear_attn' ./launch.sh --dry-run
assert_contains "quant self_attn target regex" 'self_attn' ./launch.sh --dry-run
assert_contains "draft mlp nvfp4 target" 'nvfp4_weight_only' ./launch.sh --dry-run

# 2. Trimming guard
assert_absent "no draft_lm_head_quantization in dflash2 mode" "draft_lm_head_quantization" ./launch.sh --dry-run

# 3. Context handling
assert_contains "context alias 256k" "262144" ./launch.sh --dry-run --context 256k
assert_contains "context alias 1m" "1048576" ./launch.sh --dry-run --context 1m
assert_contains "context alias 128k" "131072" ./launch.sh --dry-run --context 128k
assert_contains "context integer" "131072" ./launch.sh --dry-run --context 131072
assert_contains "context auto" "auto" ./launch.sh --dry-run --context auto

# 4. KV cache
assert_contains "kv-cache-gib 10 converts to bytes" "10737418240" ./launch.sh --dry-run --kv-cache-gib 10
assert_absent "kv-cache-gib auto omits explicit bytes" "kv-cache-memory-bytes" ./launch.sh --dry-run --kv-cache-gib auto

# 5. Explicit flags beat profile defaults
assert_contains "explicit spec-tokens 5" '\"num_speculative_tokens\":5' ./launch.sh --dry-run --spec-tokens 5
assert_contains "explicit block-size" "1024" ./launch.sh --dry-run --block-size 1024

# 6. Profiles
assert_contains "profile mtp1 method mtp" '\"method\":\"mtp\"' ./launch.sh --dry-run --profile hybrid-mtp1
assert_absent "no-speculation omits speculative-config" "speculative-config" ./launch.sh --dry-run --profile no-speculation

# 7. Restart policies
assert_contains "restart on-failure:3" "on-failure:3" ./launch.sh --dry-run --restart on-failure:3
assert_contains "restart no" "no" ./launch.sh --dry-run --restart no
assert_exit "invalid restart policy rejected" 1 ./launch.sh --dry-run --restart sometimes

# 8. Invalid arguments
assert_exit "invalid kv dtype rejected" 1 ./launch.sh --dry-run --kv-cache-dtype int4
assert_exit "invalid indexer dtype rejected" 1 ./launch.sh --dry-run --indexer-kv-dtype bf16
assert_exit "negative spec tokens rejected" 1 ./launch.sh --dry-run --spec-tokens -1
assert_exit "spec tokens above 7 rejected" 1 ./launch.sh --dry-run --spec-tokens 8
assert_exit "invalid gpu-mem rejected" 1 ./launch.sh --dry-run --gpu-memory-utilization 1.5
assert_exit "invalid port rejected" 1 ./launch.sh --dry-run --port 99999
assert_exit "unknown option rejected" 1 ./launch.sh --dry-run --frobnicate
assert_exit "unknown profile rejected" 1 ./launch.sh --dry-run --profile nope
assert_exit "unknown context rejected" 1 ./launch.sh --dry-run --context banana

# 9. API key handling (fail-closed: unset var must error; value never printed)
assert_exit "api-key-env with unset var fails closed" 1 ./launch.sh --dry-run --api-key-env VLLM_API_KEY
out=$(API_KEY_SECRET=sup3rsecret ./launch.sh --dry-run --api-key-env API_KEY_SECRET 2>&1) && {
    if printf '%s' "$out" | has "sup3rsecret"; then
        echo "FAIL: api key value printed"; FAIL=$((FAIL+1))
    else
        echo "ok: api key value never printed"; PASS=$((PASS+1))
    fi
} || { echo "FAIL: api-key dry-run with set var should succeed"; FAIL=$((FAIL+1)); }

# 10. Bind exposure warning is non-blocking
if out=$(./launch.sh --dry-run --bind 0.0.0.0 2>&1); then
    if printf '%s' "$out" | grep -qiE 'warn|expos'; then
        echo "ok: bind 0.0.0.0 warns but succeeds"; PASS=$((PASS+1))
    else
        echo "FAIL: bind 0.0.0.0 should warn"; FAIL=$((FAIL+1))
    fi
else
    echo "FAIL: bind 0.0.0.0 dry-run should succeed"; FAIL=$((FAIL+1))
fi

# 11. help works
assert_contains "--help works" "Usage" ./launch.sh --help

# 12. dry-run must not create containers
if command -v docker >/dev/null 2>&1 && docker ps -a --format '{{.Names}}' 2>/dev/null | grep -qx 'qwen4-hybrid'; then
    echo "FAIL: dry-run created a container"; FAIL=$((FAIL+1))
else
    echo "ok: dry-run created no container"; PASS=$((PASS+1))
fi

echo
echo "== results: $PASS passed, $FAIL failed =="
[ "$FAIL" -eq 0 ] || exit 1
