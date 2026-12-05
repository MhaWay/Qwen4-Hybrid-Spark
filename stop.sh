#!/usr/bin/env bash
# Stop the Qwen4-Hybrid-Spark container. Never removes it.
# Usage: ./stop.sh [container-name]   (default: qwen4-hybrid)
set -euo pipefail

NAME="${1:-qwen4-hybrid}"

if ! docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "stop.sh: no container named '$NAME' found"
    exit 0
fi

state="$(docker inspect -f '{{.State.Status}}' "$NAME" 2>/dev/null || echo unknown)"
if [ "$state" = "running" ]; then
    echo "stop.sh: stopping $NAME"
    docker stop "$NAME"
    echo "stop.sh: stopped (container kept; restart with: docker start $NAME)"
else
    echo "stop.sh: container $NAME is '$state'; nothing to stop"
fi
