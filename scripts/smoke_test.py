#!/usr/bin/env python3
"""Smoke test against a running Qwen4-Hybrid-Spark OpenAI-compatible endpoint.

Checks: /health, /v1/models, chat completion, streaming, tool calling, and
reasoning-effort acceptance. Read-only; never restarts the server.

Usage:
    python3 smoke_test.py [--base-url URL] [--model NAME] [--api-key-env VAR]
"""
import argparse
import json
import os
import sys
import urllib.request


def http_json(url, payload=None, headers=None, timeout=600):
    data = None
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    if payload is not None:
        data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen4-35b")
    ap.add_argument("--api-key-env", default=None)
    args = ap.parse_args()

    headers = {}
    if args.api_key_env:
        key = os.environ.get(args.api_key_env)
        if not key:
            print(f"ERROR: env var {args.api_key_env} not set", file=sys.stderr)
            return 2
        headers["Authorization"] = f"Bearer {key}"

    base = args.base_url.rstrip("/")
    host = base[: -len("/v1")] if base.endswith("/v1") else base

    results = []

    # health
    try:
        urllib.request.urlopen(host + "/health", timeout=10)
        results.append(("health", True))
    except Exception as e:
        results.append(("health", False, str(e)))

    # models
    try:
        m = http_json(base + "/models", headers=headers)
        ids = [x["id"] for x in m.get("data", [])]
        results.append(("models lists " + args.model, args.model in ids))
    except Exception as e:
        results.append(("models", False, str(e)))

    # chat
    try:
        r = http_json(base + "/chat/completions", payload={
            "model": args.model,
            "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
            "max_tokens": 8,
        }, headers=headers)
        content = r["choices"][0]["message"].get("content") or ""
        results.append(("chat completion", "OK" in content.upper()))
    except Exception as e:
        results.append(("chat", False, str(e)))

    # streaming
    try:
        req = urllib.request.Request(base + "/chat/completions", data=json.dumps({
            "model": args.model,
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 8, "stream": True,
        }).encode(), headers={**headers, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            chunks = 0
            for line in r:
                if line.startswith(b"data:") and b"[DONE]" not in line:
                    chunks += 1
        results.append(("streaming", chunks > 0))
    except Exception as e:
        results.append(("streaming", False, str(e)))

    # tool calling
    try:
        r = http_json(base + "/chat/completions", payload={
            "model": args.model,
            "messages": [{"role": "user", "content": "Use the get_weather tool for Paris."}],
            "max_tokens": 64,
            "tools": [{"type": "function", "function": {
                "name": "get_weather", "description": "Get weather",
                "parameters": {"type": "object",
                               "properties": {"city": {"type": "string"}},
                               "required": ["city"]}}}],
        }, headers=headers)
        tc = r["choices"][0]["message"].get("tool_calls")
        results.append(("tool calling", bool(tc)))
    except Exception as e:
        results.append(("tool calling", False, str(e)))

    # reasoning effort acceptance (minimal/low only; full sweep is client-side)
    try:
        r = http_json(base + "/chat/completions", payload={
            "model": args.model,
            "messages": [{"role": "user", "content": "2+2?"}],
            "max_tokens": 64, "reasoning_effort": "low",
        }, headers=headers)
        results.append(("reasoning_effort=low accepted", "choices" in r))
    except Exception as e:
        results.append(("reasoning_effort", False, str(e)))

    fails = 0
    for item in results:
        name, ok = item[0], item[1]
        detail = item[2] if len(item) > 2 else ""
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else ""))
        if not ok:
            fails += 1
    print(f"\n{len(results) - fails}/{len(results)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
