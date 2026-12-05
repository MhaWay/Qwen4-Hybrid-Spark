#!/usr/bin/env bash
# Verify a running Qwen4-Hybrid-Spark deployment: health, models endpoint,
# chat completion, streaming, tool calling, and (where visible) the key
# configuration facts. Read-only against the server; never restarts anything.
#
# Usage: ./verify.sh [base-url]   (default http://127.0.0.1:8000/v1)
set -euo pipefail

BASE="${1:-http://127.0.0.1:8000/v1}"
HOST="${BASE%/v1}"
PASS=0
FAIL=0

check() {
    local name="$1"; shift
    if "$@" >/dev/null 2>&1; then
        echo "verify: PASS  $name"; PASS=$((PASS+1))
    else
        echo "verify: FAIL  $name"; FAIL=$((FAIL+1))
    fi
}

echo "verify: target $BASE"

# 1. health
check "health endpoint" curl -fsS "$HOST/health"

# 2. models
check "models endpoint lists served model" bash -c "curl -fsS '$BASE/models' | grep -q qwen4"

# 3. chat completion
check "chat completion" bash -c "curl -fsS '$BASE/chat/completions' -H 'Content-Type: application/json' -d '{\"model\":\"qwen4-35b\",\"messages\": [{\"role\":\"user\",\"content\":\"Say OK.\"}],\"max_tokens\":8}' | grep -q '\"content\"'"

# 4. streaming
check "streaming chat completion" bash -c "curl -fsS '$BASE/chat/completions' -H 'Content-Type: application/json' -d '{\"model\":\"qwen4-35b\",\"messages\": [{\"role\":\"user\",\"content\":\"Hi\"}],\"max_tokens\":8,\"stream\":true}' | grep -q 'data:'"

# 5. tool calling
check "tool calling" bash -c "curl -fsS '$BASE/chat/completions' -H 'Content-Type: application/json' -d '{\"model\":\"qwen4-35b\",\"messages\": [{\"role\":\"user\",\"content\":\"What is the weather in Paris? Use the tool.\"}],\"max_tokens\":64,\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}]}' | grep -q 'tool_calls'"

echo
echo "verify: $PASS passed, $FAIL failed"
if [ "$FAIL" -gt 0 ]; then exit 1; fi
