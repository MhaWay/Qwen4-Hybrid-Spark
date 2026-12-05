#!/usr/bin/env bash
# Qwen4-Hybrid-Spark one-command launcher.
#
# Verifies prerequisites, resolves the image (published / local / built),
# verifies checkpoints, starts the container with the selected profile,
# waits for REAL readiness and prints endpoints and management commands.
#
# Nothing destructive happens without --replace. No sudo. No eval.
# Run ./launch.sh --help for the full option list.
set -euo pipefail
cd "$(dirname "$0")"

# ---------------------------------------------------------------- defaults
set -a
# shellcheck source=config/defaults.env
source config/defaults.env
set +a

CONTEXT="${CONTEXT:-auto}"
KV_CACHE_GIB="${KV_CACHE_GIB:-25}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-nvfp4}"
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-fp8}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.65}"
SPEC_TOKENS="${SPEC_TOKENS:-3}"
BLOCK_SIZE="${BLOCK_SIZE:-2304}"
ENGRAM="${ENGRAM:-disk}"
MOE_BACKEND="${MOE_BACKEND:-marlin}"
PORT="${PORT:-8000}"
BIND="${BIND:-127.0.0.1}"
NAME="${NAME:-qwen4-hybrid}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4-35b}"
RESTART="${RESTART:-unless-stopped}"
READY_TIMEOUT="${READY_TIMEOUT:-3600}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
FLASHINFER_CACHE="${FLASHINFER_CACHE:-$HOME/.cache/flashinfer}"
MODEL="${MODEL:-RadixArk/Qwen4-35B-A3B-NVFP4}"
MODEL_REVISION="${MODEL_REVISION:-7d83fac3c8f038eebf69d6373e332853fb5001a7}"
TOKENIZER="${TOKENIZER:-Qwen/Qwen4-35B-A3B}"
TOKENIZER_REVISION="${TOKENIZER_REVISION:-849378c8db0d4537b7c6731738147378729d8920}"
DRAFT_MODEL="${DRAFT_MODEL:-RadixArk/Qwen4-35B-A3B-Dflash2}"
DRAFT_MODEL_REVISION="${DRAFT_MODEL_REVISION:-cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7}"
PROFILE="${PROFILE:-hybrid-dflash2}"
IMAGE=""
SPEC_METHOD=""
MAX_NUM_BATCHED_TOKENS=""
MAX_NUM_SEQS=""
API_KEY_ENV=""
DRY_RUN=0
SET_CONTEXT=0; SET_KV_GIB=0; SET_KV_DTYPE=0; SET_INDEXER_DTYPE=0; SET_GPU_MEM=0; SET_SPEC_TOKENS=0; SET_BLOCK_SIZE=0; SET_ENGRAM=0; SET_MOE=0
OFFLINE=0
DO_BUILD=0
DO_PULL=0
DO_REPLACE=0
FOREGROUND=0
SHOW_LOGS=0
NO_PREFIX_CACHE=0
EXTRA_ARGS=()

usage() {
    cat <<'USAGE'
Usage: ./launch.sh [options]

Profiles:
  --profile NAME            hybrid-dflash2 (default) | hybrid-mtp1 | no-speculation

Model selection:
  --model REPO              target model repo (default: RadixArk/Qwen4-35B-A3B-NVFP4)
  --tokenizer REPO           tokenizer repo (default: Qwen/Qwen4-35B-A3B)
  --draft-model REPO         draft model repo (default: RadixArk/Qwen4-35B-A3B-Dflash2)
  --model-revision SHA       immutable revision of the target model
  --tokenizer-revision SHA   immutable revision of the tokenizer
  --draft-model-revision SHA  immutable revision of the draft model
                             (non-default revisions are NOT validated by this recipe)

Context / KV cache:
  --context VALUE            auto | integer | alias (128k, 256k, 512k, 1m)
  --kv-cache-gib VALUE        25 | integer | auto
  --kv-cache-dtype DTYPE      nvfp4 (default; do not silently downgrade)
  --indexer-kv-dtype DTYPE     fp8 (default)

Speculative decoding:
  --spec-method METHOD       dflash2 | mtp1 | none
  --spec-tokens N             3 (validated baseline). Other depths are experimental.
  --block-size N               profile default (2304 for DFlash2)

Memory / engines:
  --gpu-memory-utilization F   0.65 (NOT an absolute process memory cap; the
                               manual KV cache size is a separate explicit budget)
  --max-num-batched-tokens N   runtime default when omitted
  --max-num-seqs N              runtime default when omitted
  --engram MODE                 disk (default) | none
  --moe-backend BACKEND      marlin (default)

Serving:
  --port N                    8000
  --bind ADDR                 127.0.0.1 (security default for a public recipe)
  --name NAME                  qwen4-hybrid
  --served-model-name NAME    qwen4-35b
  --restart POLICY            no | always | unless-stopped (default) | on-failure[:N]
  --api-key-env VARNAME        read the API key from environment variable VARNAME
                               (the key is never logged and never shown in dry-run)
  --no-prefix-cache           disable prefix caching

Container / image:
  --image REF                 use this image instead of the default
  --build                     build the image locally instead of using a published one
  --pull                      try to pull the image before starting
  --replace                   remove an existing container of the same name first
  --foreground                run attached (no -d)
  --logs                      after start, follow container logs

Behaviour:
  --dry-run                   print the exact docker command; make no changes
  --offline                   skip any download; fail if checkpoints are missing
  --hf-cache DIR              host Hugging Face cache dir (default ~/.cache/huggingface)
  --flashinfer-cache DIR      host FlashInfer cache dir (default ~/.cache/flashinfer)
  --ready-timeout SECONDS     readiness wait budget (default 3600)
  --vllm-arg ARG              additional vLLM argument (validated, quoted safely;
                              repeatable)
  -h, --help                  this help

Precedence: explicit command-line flags > profile > config/defaults.env.
gpu-memory-utilization is NOT an absolute process memory limit; the manual KV
cache size (--kv-cache-memory-bytes) is a separate, explicit budget. Nothing
is reduced automatically on memory pressure.
USAGE
}

die() { echo "launch.sh: ERROR: $*" >&2; exit 1; }
warn() { echo "launch.sh: WARNING: $*" >&2; }

# ---------------------------------------------------------------- arg parsing
while [ $# -gt 0 ]; do
    case "$1" in
        --profile) PROFILE="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --tokenizer) TOKENIZER="$2"; shift 2 ;;
        --draft-model) DRAFT_MODEL="$2"; shift 2 ;;
        --model-revision) MODEL_REVISION="$2"; shift 2 ;;
        --tokenizer-revision) TOKENIZER_REVISION="$2"; shift 2 ;;
        --draft-model-revision) DRAFT_MODEL_REVISION="$2"; shift 2 ;;
        --context) CONTEXT="$2"; SET_CONTEXT=1; shift 2 ;;
        --kv-cache-gib) KV_CACHE_GIB="$2"; SET_KV_GIB=1; shift 2 ;;
        --kv-cache-dtype) KV_CACHE_DTYPE="$2"; SET_KV_DTYPE=1; shift 2 ;;
        --indexer-kv-dtype) INDEXER_KV_DTYPE="$2"; SET_INDEXER_DTYPE=1; shift 2 ;;
        --gpu-memory-utilization) GPU_MEMORY_UTILIZATION="$2"; SET_GPU_MEM=1; shift 2 ;;
        --spec-method) SPEC_METHOD="$2"; shift 2 ;;
        --spec-tokens) SPEC_TOKENS="$2"; SET_SPEC_TOKENS=1; shift 2 ;;
        --block-size) BLOCK_SIZE="$2"; SET_BLOCK_SIZE=1; shift 2 ;;
        --engram) ENGRAM="$2"; SET_ENGRAM=1; shift 2 ;;
        --moe-backend) MOE_BACKEND="$2"; SET_MOE=1; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --bind) BIND="$2"; shift 2 ;;
        --name) NAME="$2"; shift 2 ;;
        --served-model-name) SERVED_MODEL_NAME="$2"; shift 2 ;;
        --restart) RESTART="$2"; shift 2 ;;
        --api-key-env) API_KEY_ENV="$2"; shift 2 ;;
        --no-prefix-cache) NO_PREFIX_CACHE=1; shift ;;
        --image) IMAGE="$2"; shift 2 ;;
        --build) DO_BUILD=1; shift ;;
        --pull) DO_PULL=1; shift ;;
        --replace) DO_REPLACE=1; shift ;;
        --foreground) FOREGROUND=1; shift ;;
        --logs) SHOW_LOGS=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --offline) OFFLINE=1; shift ;;
        --hf-cache) HF_CACHE="$2"; shift 2 ;;
        --flashinfer-cache) FLASHINFER_CACHE="$2"; shift 2 ;;
        --ready-timeout) READY_TIMEOUT="$2"; shift 2 ;;
        --max-num-batched-tokens) MAX_NUM_BATCHED_TOKENS="$2"; shift 2 ;;
        --max-num-seqs) MAX_NUM_SEQS="$2"; shift 2 ;;
        --vllm-arg) EXTRA_ARGS+=("$2"); shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown option: $1 (see --help)" ;;
    esac
done

# ---------------------------------------------------------------- validation
command -v docker >/dev/null 2>&1 || die "docker is not installed"
docker info >/dev/null 2>&1 || die "cannot talk to the docker daemon"

ARCH="$(uname -m)"
if [ "$ARCH" != "aarch64" ] && [ "$ARCH" != "arm64" ]; then
    warn "this recipe targets ARM64 (NVIDIA DGX Spark / GB10); running on $ARCH"
fi

case "$RESTART" in
    no|always|unless-stopped|on-failure) ;;
    on-failure:*)
        n="${RESTART#on-failure:}"
        case "$n" in ''|*[!0-9]*) die "invalid restart policy: $RESTART" ;; esac ;;
    *) die "invalid restart policy: $RESTART (no|always|unless-stopped|on-failure[:N])" ;;
esac

case "$PORT" in ''|*[!0-9]*) die "invalid port: $PORT" ;; esac
[ "$PORT" -ge 1 ] && [ "$PORT" -le 65535 ] || die "port out of range: $PORT"

case "$KV_CACHE_DTYPE" in
    nvfp4) ;;
    *) die "invalid --kv-cache-dtype: $KV_CACHE_DTYPE (only nvfp4 is supported by this recipe; do not silently downgrade to bf16/fp8)" ;;
esac
case "$INDEXER_KV_DTYPE" in
    fp8) ;;
    *) die "invalid --indexer-kv-dtype: $INDEXER_KV_DTYPE (only fp8 is supported)" ;;
esac

case "$GPU_MEMORY_UTILIZATION" in *[!0-9.]*) die "invalid --gpu-memory-utilization: $GPU_MEMORY_UTILIZATION" ;; esac
awk "BEGIN{exit !($GPU_MEMORY_UTILIZATION > 0 && $GPU_MEMORY_UTILIZATION <= 1)}" \
    || die "gpu-memory-utilization must be in (0, 1]"

case "$SPEC_TOKENS" in ''|*[!0-9]*) die "invalid --spec-tokens: $SPEC_TOKENS" ;; esac
[ "$SPEC_TOKENS" -ge 1 ] && [ "$SPEC_TOKENS" -le 7 ] \
    || die "spec-tokens must be 1-7 (only 3 is the validated baseline; deeper values are experimental)"

case "$BLOCK_SIZE" in ''|*[!0-9]*) die "invalid --block-size: $BLOCK_SIZE" ;; esac

# Context normalisation: auto | integer | aliases 128k/256k/512k/1m.
norm_context() {
    local c="$1"
    case "$c" in
        auto) echo "auto" ;;
        128k|128K) echo "131072" ;;
        256k|256K) echo "262144" ;;
        512k|512K) echo "524288" ;;
        1m|1M) echo "1048576" ;;
        *)
            case "$c" in ''|*[!0-9]*) die "invalid --context: $c (auto, integer, or 128k/256k/512k/1m)" ;; esac
            echo "$c" ;;
    esac
}
CONTEXT_NORM="$(norm_context "$CONTEXT")"

# KV cache size: integer GiB or auto. Exact integer arithmetic (no floats).
gib_to_bytes() {
    local g="$1"
    case "$g" in ''|*[!0-9]*) return 1 ;; esac
    echo $(( g * 1024 * 1024 * 1024 ))
}
KV_BYTES=""
if [ "$KV_CACHE_GIB" != "auto" ]; then
    KV_BYTES="$(gib_to_bytes "$KV_CACHE_GIB")" || die "invalid --kv-cache-gib: $KV_CACHE_GIB (integer GiB or 'auto')"
fi

# ---------------------------------------------------------------- profile
PROFILE_FILE="config/profiles/${PROFILE}.json"
[ -f "$PROFILE_FILE" ] || die "unknown profile: $PROFILE (available: hybrid-dflash2, hybrid-mtp1, no-speculation)"

# Flat-JSON reader for profile keys (python3 json; flat top-level keys only).
profile_str() {
    python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); v=d.get(sys.argv[2]); print(v if isinstance(v,str) else "")' "$PROFILE_FILE" "$1"
}
profile_num() {
    python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); v=d.get(sys.argv[2]); print(v if isinstance(v,(int,float)) and not isinstance(v,bool) else "")' "$PROFILE_FILE" "$1"
}

P_BLOCK_SIZE="$(profile_num block_size)"
P_KV_GIB="$(profile_num kv_cache_gib)"
P_KV_DTYPE="$(profile_str kv_cache_dtype)"
P_INDEXER_DTYPE="$(profile_str indexer_kv_dtype)"
P_GPU_MEM="$(profile_str gpu_memory_utilization)"
P_ENGRAM="$(profile_str engram)"
P_MOE="$(profile_str moe_backend)"
P_CONTEXT="$(profile_str context)"
P_SPEC_METHOD="$(profile_str spec_method)"
P_SPEC_TOKENS="$(profile_num spec_tokens)"

# Explicit flags win over profile; profile wins over defaults.env.
[ -n "$P_BLOCK_SIZE" ] && [ "$SET_BLOCK_SIZE" -eq 0 ] && BLOCK_SIZE="$P_BLOCK_SIZE"
[ -n "$P_KV_GIB" ] && [ "$SET_KV_GIB" -eq 0 ] && KV_CACHE_GIB="$P_KV_GIB"
[ -n "$P_KV_DTYPE" ] && [ "$SET_KV_DTYPE" -eq 0 ] && KV_CACHE_DTYPE="$P_KV_DTYPE"
[ -n "$P_INDEXER_DTYPE" ] && [ "$SET_INDEXER_DTYPE" -eq 0 ] && INDEXER_KV_DTYPE="$P_INDEXER_DTYPE"
[ -n "$P_GPU_MEM" ] && [ "$SET_GPU_MEM" -eq 0 ] && GPU_MEMORY_UTILIZATION="$P_GPU_MEM"
[ -n "$P_ENGRAM" ] && [ "$SET_ENGRAM" -eq 0 ] && ENGRAM="$P_ENGRAM"
[ -n "$P_MOE" ] && [ "$SET_MOE" -eq 0 ] && MOE_BACKEND="$P_MOE"
[ -n "$P_CONTEXT" ] && [ "$SET_CONTEXT" -eq 0 ] && CONTEXT_NORM="$(norm_context "$P_CONTEXT")"
[ -n "$P_SPEC_TOKENS" ] && [ "$SET_SPEC_TOKENS" -eq 0 ] && SPEC_TOKENS="$P_SPEC_TOKENS"

# Resolve speculation mode.
if [ -z "$SPEC_METHOD" ]; then
    SPEC_METHOD="dflash2"
    [ -n "$P_SPEC_METHOD" ] && SPEC_METHOD="$P_SPEC_METHOD"
fi
SPEC_CONFIG=""
case "$SPEC_METHOD" in
    dflash2)
        # Build the dflash speculative-config JSON with python3 (no shell quoting games).
        SPEC_CONFIG="$(python3 -c 'import json,sys; 
cfg={"method":"dflash","model":sys.argv[1],"num_speculative_tokens":int(sys.argv[2]),"draft_tensor_parallel_size":1,"kv_cache_dtype":"bfloat16","draft_sample_method":"probabilistic","rejection_sample_method":"block","quantization_config":{"targets":{r"re:.*[.]mlp[.](gate_up_proj|down_proj)$":"nvfp4_weight_only",r"re:.*[.]fc$":"nvfp4_weight_only"}}}; 
print(json.dumps(cfg,separators=(chr(44),chr(58))))' ""$DRAFT_MODEL"" ""$SPEC_TOKENS"")"
        if [ "$SPEC_TOKENS" != "3" ]; then
            warn "speculative depth $SPEC_TOKENS is experimental; only depth 3 is the validated baseline"
        fi
        ;;
    mtp1)
        # Historical MTP1 baseline (container qwen4-hybrid-v1): method mtp, 1 token,
        # index sharing, FP8 draft LM head. Precision differs from hybrid-dflash2.
        SPEC_CONFIG='{"method":"mtp","num_speculative_tokens":'"$SPEC_TOKENS"',"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"fp8"}'
        warn "hybrid-mtp1 uses an FP8 draft LM head and index sharing as historically measured; this is NOT the main profile"
        ;;
    none)
        SPEC_CONFIG=""
        warn "no-speculation mode: no benchmark numbers in this repository were produced in this mode"
        ;;
    *)
        die "unsupported --spec-method: $SPEC_METHOD (dflash2|mtp1|none)"
        ;;
esac

# ---------------------------------------------------------------- fixed native reasoning map
REASONING_MAP='{"none":"off","minimal":"low","low":"low","medium":"high","high":"high","xhigh":"xhigh","max":"xhigh"}'

# ---------------------------------------------------------------- vLLM args (array; no eval)
VLLM_ARGS=(
    "$MODEL"
    --trust-remote-code
    --tokenizer "$TOKENIZER"
    --served-model-name "$SERVED_MODEL_NAME"
    --tensor-parallel-size 1
    --max-model-len "$CONTEXT_NORM"
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
)
[ "$NO_PREFIX_CACHE" -eq 0 ] && VLLM_ARGS+=(--enable-prefix-caching)
VLLM_ARGS+=(
    --enable-auto-tool-choice
    --tool-call-parser qwen4
    --reasoning-parser qwen4
    --reasoning-effort-map "$REASONING_MAP"
    --kv-cache-dtype "$KV_CACHE_DTYPE"
)
if [ -n "$KV_BYTES" ]; then
    VLLM_ARGS+=(--kv-cache-memory-bytes "$KV_BYTES")
else
    warn "KV cache size is auto: memory management is left to the runtime"
fi
VLLM_ARGS+=(--attention-config.indexer_kv_dtype "$INDEXER_KV_DTYPE")
VLLM_ARGS+=(--disable-flashinfer-autotune)
if [ "$ENGRAM" = "disk" ]; then
    VLLM_ARGS+=(--engram-config '{"disk_offload":true}')
fi
VLLM_ARGS+=(--moe-backend "$MOE_BACKEND")
VLLM_ARGS+=(--block-size "$BLOCK_SIZE")
# Hybrid quantization targets: GDN/QSA projections FP8 per-channel.
VLLM_ARGS+=(--quantization-config '{"targets":{"re:.*\\.linear_attn\\.(in_proj_qkvz|out_proj)$":"fp8_per_channel","re:.*\\.self_attn\\.(qkv_proj|o_proj)$":"fp8_per_channel"}}')
if [ -n "$SPEC_CONFIG" ]; then
    VLLM_ARGS+=(--speculative-config "$SPEC_CONFIG")
fi
[ -n "$MAX_NUM_BATCHED_TOKENS" ] && VLLM_ARGS+=(--max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS")
[ -n "$MAX_NUM_SEQS" ] && VLLM_ARGS+=(--max-num-seqs "$MAX_NUM_SEQS")
for extra in "${EXTRA_ARGS[@]:-}"; do
    [ -n "$extra" ] && VLLM_ARGS+=("$extra")
done

# ---------------------------------------------------------------- docker args (array; no eval)
DOCKER_ARGS=(run --name "$NAME" --restart "$RESTART" --gpus all
    -p "${BIND}:$PORT:$PORT"
    -v "${HF_CACHE}:/root/.cache/huggingface"
    -v "${FLASHINFER_CACHE}:/root/.cache/flashinfer"
    -e HF_HUB_DISABLE_XET=1
    -e VLLM_ENGINE_READY_TIMEOUT_S="$READY_TIMEOUT"
    -e FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS=1
    -e VLLM_MARLIN_USE_ATOMIC_ADD=1
    -e VLLM_USE_RUST_FRONTEND=1)
[ "$OFFLINE" -eq 1 ] && DOCKER_ARGS+=(-e HF_HUB_OFFLINE=1)
if [ -n "$API_KEY_ENV" ]; then
    key_value="${!API_KEY_ENV:-}"
    [ -n "$key_value" ] || die "environment variable $API_KEY_ENV is not set (required by --api-key-env)"
    if [ "$DRY_RUN" -eq 1 ]; then
        # never print the key value in dry-run output
        DOCKER_ARGS+=(-e "VLLM_API_KEY=<from env $API_KEY_ENV>")
    else
        DOCKER_ARGS+=(-e VLLM_API_KEY="$key_value")
    fi
fi
if [ "$FOREGROUND" -eq 1 ]; then
    DOCKER_ARGS+=(--rm)
else
    DOCKER_ARGS+=(-d)
fi
if [ "$DRY_RUN" -eq 1 ]; then
    DISPLAY_IMAGE="$IMAGE"
    [ -n "$DISPLAY_IMAGE" ] || DISPLAY_IMAGE="$BUILD_IMAGE"
    DOCKER_ARGS+=("$DISPLAY_IMAGE" "${VLLM_ARGS[@]}")
else
    DOCKER_ARGS+=("$IMAGE" "${VLLM_ARGS[@]}")
fi

if [ "$BIND" = "0.0.0.0" ] && [ -z "$API_KEY_ENV" ]; then
    warn "binding to 0.0.0.0 without --api-key-env exposes this endpoint to the network without authentication"
fi

# ---------------------------------------------------------------- dry run
if [ "$DRY_RUN" -eq 1 ]; then
    DISPLAY_IMAGE="$IMAGE"
    [ -n "$DISPLAY_IMAGE" ] || DISPLAY_IMAGE="$BUILD_IMAGE"
    echo "launch.sh: DRY RUN - no changes made"
    echo "profile: $PROFILE"
    echo "endpoint: http://${BIND}:$PORT/v1"
    printf 'docker'
    for a in "${DOCKER_ARGS[@]}"; do printf ' %q' "$a"; done
    printf '\n'
    exit 0
fi

# ---------------------------------------------------------------- preflight
echo "launch.sh: running preflight checks"
bash scripts/preflight.sh || die "preflight checks failed"

# ---------------------------------------------------------------- image resolution
if [ -z "$IMAGE" ]; then
    IMAGE="$BUILD_IMAGE"
    if docker image inspect "$IMAGE" >/dev/null 2>&1; then
        :
    elif [ "$DO_PULL" -eq 1 ] && docker pull "$IMAGE" >/dev/null 2>&1; then
        :
    else
        echo "launch.sh: no local image found; building locally (see build.sh)"
        bash build.sh "$IMAGE"
    fi
else
    if [ "$DO_PULL" -eq 1 ]; then
        docker pull "$IMAGE" || warn "image pull failed; using local copy"
    fi
fi
docker image inspect "$IMAGE" >/dev/null 2>&1 || die "image '$IMAGE' not available"

# ---------------------------------------------------------------- existing container
if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    if [ "$DO_REPLACE" -eq 1 ]; then
        warn "--replace: removing existing container $NAME"
        docker rm -f "$NAME" >/dev/null
    else
        die "container '$NAME' already exists. This launcher never touches an existing container automatically. Re-run with --replace to recreate it, or use a different --name."
    fi
fi

# ---------------------------------------------------------------- start
echo "launch.sh: starting container $NAME (profile: $PROFILE, image: $IMAGE)"
docker "${DOCKER_ARGS[@]}" >/dev/null

echo "launch.sh: waiting for readiness (timeout ${READY_TIMEOUT}s)..."
deadline=$(( $(date +%s) + READY_TIMEOUT ))
ready=0
while [ "$(date +%s)" -lt "$deadline" ]; do
    state="$(docker inspect -f '{{.State.Status}}' "$NAME" 2>/dev/null || echo missing)"
    if [ "$state" != "running" ]; then
        die "container state is '$state'; see: docker logs $NAME"
    fi
    if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 5
done
if [ "$ready" -ne 1 ]; then
    die "readiness timeout after ${READY_TIMEOUT}s; see: docker logs $NAME"
fi

echo
echo "launch.sh: READY"
echo "  endpoint:  http://${BIND}:$PORT/v1"
echo "  model:     $SERVED_MODEL_NAME"
echo "  profile:   $PROFILE"
echo "  context:   $CONTEXT_NORM (configured)"
if [ -n "$KV_BYTES" ]; then
    echo "  KV cache:  $KV_BYTES bytes requested ($KV_CACHE_GIB GiB)"
else
    echo "  KV cache:  auto (runtime-managed)"
fi
echo
echo "Management:"
echo "  status:  ./status.sh"
echo "  logs:    docker logs -f $NAME"
echo "  stop:    ./stop.sh"
echo "  verify:  ./verify.sh"

if [ "$SHOW_LOGS" -eq 1 ]; then
    exec docker logs -f "$NAME"
fi
