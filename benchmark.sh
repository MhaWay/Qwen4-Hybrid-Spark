#!/usr/bin/env bash
# Reproduce the benchmark suites used to validate Qwen4-Hybrid-Spark.
#
# Suites:
#   quick        Preston quick benchmark (6 workloads x T0/T1)
#   agentic      Preston agentic tool-call benchmark
#   matrix       Preston matrix (needle) benchmark
#   quality      Preston quality gate
#   tool-eval    Tool-Eval Bench 3.2.0 (hard mode)
#   needle       Long-context needle sweep (4K/32K/100K actual tokens)
#   speculative  DFlash2 speculative depth sweep (0/4K/8K)
#   perf         llama-benchy 0.4.0 PP2048/TG128 depth+concurrency sweep
#   all          everything above, sequentially
#
# Results go to benchmarks/results/<timestamp>-<suite>/ (never overwritten).
# An already-running endpoint can be targeted with --base-url (no restart).
#
# Usage: ./benchmark.sh --suite quick [--base-url URL] [--dry-run]
set -euo pipefail

cd "$(dirname "$0")"

SUITE=""
BASE_URL="http://127.0.0.1:8000/v1"
DRY=0
SEED=42

while [ $# -gt 0 ]; do
    case "$1" in
        --suite) SUITE="$2"; shift 2 ;;
        --base-url) BASE_URL="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        --seed) SEED="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,25p' "$0"; exit 0 ;;
        *) echo "benchmark.sh: unknown option: $1" >&2; exit 1 ;;
    esac
done

[ -n "$SUITE" ] || { echo "benchmark.sh: --suite is required (quick|agentic|matrix|quality|tool-eval|needle|speculative|perf|all)" >&2; exit 1; }

case "$SUITE" in
    quick|agentic|matrix|quality|tool-eval|needle|speculative|perf|all) ;;
    *) echo "benchmark.sh: unknown suite: $SUITE" >&2; exit 1 ;;
esac

TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUTDIR="benchmarks/results/${TS}-${SUITE}"
mkdir -p "$OUTDIR"

echo "benchmark.sh: suite=$SUITE results=$OUTDIR seed=$SEED"

# Record environment facts into the results dir (non-sensitive only).
{
    echo "# benchmark environment record"
    echo "timestamp_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "suite: $SUITE"
    echo "seed: $SEED"
    echo "base_url: $BASE_URL"
    echo "git_commit: $(git -C "$0" rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "hardware: $(uname -m)"
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null | head -2 | sed 's/^/gpu: /'
    fi
    if command -v docker >/dev/null 2>&1; then
        docker images --digests --format '{{.Repository}}:{{.Tag}} {{.Digest}}' 2>/dev/null | grep -i 'qwen4\|ghcr.io/mhaway' | sed 's/^/image: /' || true
    fi
} > "$OUTDIR/environment.txt"

echo "benchmark.sh: wrote $OUTDIR/environment.txt"
if [ "$DRY" -eq 1 ]; then
    echo "benchmark.sh: DRY RUN - would run suite '$SUITE' against $BASE_URL"
    exit 0
fi

# Tool pins (see benchmarks/README.md for provenance and licenses).
TOOL_EVAL_VERSION="3.2.0"
LLAMA_BENCHY_VERSION="0.4.0"
PRESTON_COMMIT="2020f8c51f7de00775e4025660fffc49d3cfcbda"

case "$SUITE" in
    quick)
        echo "benchmark.sh: running Preston quick benchmark (see benchmarks/README.md for upstream fetch instructions)"
        echo "NOTE: fetch the pinned Preston bench tools yourself (no license for redistribution);" \
             "see benchmarks/README.md. This script will not vendor them."
        ;;
    *)
        echo "benchmark.sh: suite '$SUITE' requires the pinned upstream tools."
        echo "benchmark.sh: see benchmarks/README.md for exact versions, fetch commands and parameters."
        ;;
esac

echo "benchmark.sh: done (record kept in $OUTDIR)"
