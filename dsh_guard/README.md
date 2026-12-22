# Qwen4 DSH guard for GB10

Experimental side-by-side installation for the existing qwen4-nvfp4 Docker container. Only one server runs at a time. Use DSH's openai-completions provider and the original qwen4-35b ID. This is a server-wide chat profile. It does not edit DSH settings, checkpoints, ports or fan services. Python replaces the Rust frontend for middleware support, so remeasure throughput.

After stopping active work, run from this directory on the GX10.

```bash
python3 -m unittest -q test_guard
python3 install_guard.py --apply-k7
```

Use --apply instead to retain the current speculative depth. Both use the installed image and Docker configuration, with the old container kept for recovery. Requires local Docker socket, host port 8000, bind mounts, standard reasoning map and existing DFlash2 hybrid profile. Unsupported layouts fail closed. No Docker build. The candidate runs a middleware probe, a streamed chat, a low-budget request, a synthetic ping tool call without execution and three sampled checks. Success is a smoke test only. On failure it removes the candidate and restarts the previous container if originally running. If interrupted by power loss, inspect containers before restarting.

```bash
python3 install_guard.py --rollback
```

Rollback leaves the guarded container stopped. After confirming the original is healthy, remove the stopped candidate manually if reinstalling. The existing top-level launcher and stop scripts still refer to the unguarded original.

## Policy

Only POST /v1/chat/completions with a single choice. Missing effort defaults to off for DSH. Explicit sampling values win on the first attempt. Off uses temperature 0.8, top_p 0.90 and presence_penalty 1.5. Thinking uses 1.0, 0.95 and 1.2. Both default to top_k 20, min_p 0.05 and repetition_penalty 1.0. Off maps to none through the existing effort map, disables preservation of previous thinking and requests suppression of think tags. Native thinking budgets for low/high/xhigh are capped at 4096/32768/65536 and constrained to 75% of a supplied output limit. Native budget enforcement depends on the vLLM build.

The guard uses text heuristics, not semantic classification. It can miss loops or flag valid text discussing think tags. Tool arguments are never rewritten. The first stream events are held briefly for checks. A detected leak or loop can trigger one off-mode retry with reset sampling before output or tool calls. Once streaming starts, a detected loop interrupts with a generation error instead of replaying actions. Non-streaming detection sees only the finished generation. No cross-request tool deduplication. No protection for Responses API, Anthropic, or multiple choices.

Do not use model output as authorization. Check tool results in the harness. Run on a trusted network and keep existing authentication enabled.
