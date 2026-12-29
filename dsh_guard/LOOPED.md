# Spark T2 trial

Experimental. Requires the running qwen4-nvfp4-guard from gb10/dsh-guard,
the local image, a Unix Docker socket, build support, curl, Git and Python 3.
Only use on an idle server. Existing sessions are interrupted. The server
is unavailable during model startup, potentially 30 minutes per candidate.
Keep the terminal open. Use tmux for a remote session.

From dsh_guard run python3 -m unittest -q test_guard test_looped then
python3 looped.py --compare. This builds and imports the pinned plugin
before switching. The optional T3 comparison runs before the requested
T2 deployment. T3 failure is recorded and T2 is still tried. Use
--target 3 to reverse the order. Omit --compare for T1 plus target only.
--prepare-only builds and imports without switching or loading weights.
--rollback stops managed trials and starts the original guarded T1.
Do not start the repository's unguarded launcher alongside this service.
A later redeploy removes previous trial containers and uses T1 as fallback.
After power loss or SIGKILL run --rollback manually. Docker images are retained.

The launch keeps the guard's context, KV bytes, Engram and DFlash2 settings.
Extra passes may exceed the KV budget. No silent reduction of context.
The trial registers the looped conditional generation class under the native Qwen4MoeForConditionalGeneration key for QSA NVFP4 and defaults to decode-only
graphs if compilation was unspecified. Validate text serving first.
Multimodal support is unverified. Only one depth is active per process.
For single-choice chat, loop_passes or loop_effort may assert the active
depth (2/medium, 3/high). Mismatches return 400. Reasoning is independent.
There is no mixed-depth scheduler.

Reports in ~/.local/state/qwen-loop/ contain a warmup followed by three
512-token greedy code streams, client-side decode speed from first to last
content chunk, TTFT and wall time. Guard buffering and chunking affect
this estimate. speed_change_pct is relative to guarded T1. A separate
planning probe reports reasoning tokens if provided, plus character counts.
This is a latency probe, not an accuracy score. Smoke tests check streaming,
tool calls and sampled responses. Avoid other traffic during all measurements.
