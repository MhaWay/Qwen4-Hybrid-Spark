#!/usr/bin/env bash
# Show status of the Qwen4-Hybrid-Spark container and its endpoint.
# Usage: ./status.sh [container-name]   (default: qwen4-hybrid)
set -euo pipefail

NAME="${1:-qwen4-hybrid}"

if ! docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "status.sh: no container named '$NAME' found"
    exit 1
fi

state="$(docker inspect -f '{{.State.Status}}' "$NAME" 2>/dev/null || echo unknown)"
echo "container: $NAME"
echo "state:     $state"
if [ "$state" = "running" ]; then
    if curl -fsS "http://127.0.0.1:8000/health" >/dev/null 2>&1; then
        echo "health:    UP (http://127.0.0.1:8000/v1)"
    else
        echo "health:    not responding (model may still be loading, or a custom port/bind was used)"
    fi
    echo
    echo "recent logs:"
    docker logs --tail 5 "$NAME" 2>&1 | sed 's/^/  /'
fi
