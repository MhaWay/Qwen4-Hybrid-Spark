# Changelog

## v1.0.0 — initial release

- Hybrid DFlash2-3 baseline configuration (BF16 target and draft LM heads,
  NVFP4 KV cache 25 GiB, 1M context auto, Engram disk offload, GDN/QSA
  FP8 per-channel, Marlin routed experts).
- Native SM121a NVFP4 compatibility patch for FlashInfer CAKE QSA
  (`patches/patch_sm121.py`, experimental, idempotent, hash-verified).
- DFlash2 taps fetched and verified at build time from the immutable
  upstream commit (not vendored; upstream has no license file).
- One-command launcher with profiles (`hybrid-dflash2`, `hybrid-mtp1`,
  `no-speculation`), dry-run, offline mode, API-key handling and validation.
- Reproducible Dockerfile pinned to base image digest
  `sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286`.
- Public benchmarks: Preston quick/agentic/matrix/quality, Tool-Eval 3.2.0,
  speculative depth sweep, llama-benchy PP2048/TG128 sweep, long-context
  needle results — raw logs included (sanitized paths/hostnames only).
- Tokenizer export script (tiktoken → HF Fast) for llama-benchy
  compatibility.
