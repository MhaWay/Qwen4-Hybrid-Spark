# Qwen4 Hybrid Spark

Qwen4-35B-A3B optimized for NVIDIA DGX Spark / GB10, featuring native SM121a
NVFP4 KV cache support, DFlash2 speculative decoding, hybrid quantization,
disk-offloaded Engram and full 1M context configuration.

## Overview

This repository packages a working, field-verified configuration for running
`RadixArk/Qwen4-35B-A3B-NVFP4` on a single NVIDIA DGX Spark (GB10 Blackwell,
SM121a). It includes:

- A reproducible **Dockerfile** that applies the two critical patches on top of
  a pinned base image.
- A **one-command launcher** (`./launch.sh`) with profile support, dry-run
  mode and validation.
- The **SM121a native NVFP4 patch** for FlashInfer CAKE QSA (the original
  contribution of this project).
- A fetch-and-verify mechanism for the **DFlash2 speculative decoding taps**
  by Preston Logan (not vendored; see [Credits](#credits-and-licenses)).
- All **benchmark results** used to validate the configuration, with raw logs.

## Why this project exists

Most single-node recipes chase maximum tokens/s and trade away everything
else. This project optimizes for a different balance:

- single-user throughput,
- multi-user throughput,
- model quality,
- long-context stability,
- memory efficiency,
- ease of installation,
- reproducibility,
- native GB10 / SM121a compatibility.

The headline numbers (from the measured baseline, see
[benchmarks/](benchmarks/README.md)):

- Native SM121a NVFP4 KV cache.
- Full configured context: 1,048,576 tokens.
- 25 GiB default KV allocation (3,994,178 tokens capacity, DFlash2 variant).
- DFlash2 speculative decoding, 3 speculative tokens.
- BF16 target and draft LM heads. No vocabulary trimming.
- Engram disk offload.
- OpenAI-compatible API on port 8000.
- Approximately 52.35 GiB engine GPU allocation.
- Up to 122.8 tok/s in the structured benchmark cell (not a guarantee for
  every workload).
- Approximately 253 tok/s at concurrency 8.
- Tool-Eval quality 92/100.

No observed retrieval failures in the tested long-context workloads. Distinguish
three different numbers: configured context (1,048,576), KV cache capacity
(~3.99M tokens) and actually tested length (up to 228,782 tokens in the shared
long-context logs; a full ~1M needle sweep completed afterwards with 20/20
retrieval).

## Supported hardware

| Component | Requirement |
|---|---|
| Machine | ASUS GX10 / NVIDIA DGX Spark |
| GPU | NVIDIA GB10 Blackwell, compute capability 12.1 (SM121a), 48 SM |
| Memory | 128 GB unified |
| Architecture | ARM64 / aarch64 |
| NVIDIA driver | 580.196.07 (CUDA driver API 13.0) |
| OS | Any with Docker + NVIDIA Container Toolkit |

The image is ARM64-only. It will not run on x86_64 hosts.

## SM121a native CAKE NVFP4 support

FlashInfer's CAKE QSA NVFP4 backend, in the version used by this stack
(FlashInfer 0.7.6), did not register SM121a among its supported architectures.
The CUDA compiler available in the container does support `sm_121a` natively,
so this project patched FlashInfer to:

1. Map compute capability `(12, 1)` to `sm_121a` in `ARCH_BY_CAPABILITY`.
2. Extend `ARCHES`, kernel configuration tables (`DECODE_THREADS`,
   `DECODE_CTAS_PER_SM`, `DECODE_FUSED_CTAS_PER_SM`), architecture lists, the
   `long_stream` strategy selection, the `build.json` manifest and the CUDA JIT
   library registration for SM121a.

The patch clones the four library entries (decode, decode_whole_tile,
decode_coop, merge) with native gencode
`-gencode=arch=compute_121a,code=sm_121a`. It does **not** masquerade SM120a
as SM121a.

The patch (`patches/patch_sm121.py`) is idempotent, verifies source SHA256s
before modification, checks anchors, validates syntax afterwards and verifies
the generated manifest. It can be run with `--check-only`.

> **Experimental compatibility patch.** This is not an NVIDIA or FlashInfer
certification, and it is not a demonstration of numerical equivalence with
BF16 KV cache. NVFP4 KV cache reduces memory footprint and increases
performance; it may cause accuracy loss without a proper scaling factor
(see the runtime's own log message).

## DFlash2 integration

The draft model `RadixArk/Qwen4-35B-A3B-Dflash2` is served through the
zero-recompute hidden-state taps implementation by **Preston Logan**
(https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark). The taps let
the drafter consume hidden states captured directly during the target forward
pass, avoiding recomputation of the hyper-connections.

Because the upstream repository carries no license file, the patch is **not
vendored** into this repo. `patches/fetch_dflash2_taps.sh` downloads it from
the immutable commit `2020f8c51f7de00775e4025660fffc49d3cfcbda` and verifies
SHA256 `6ad709be41efe12aac876d7b92576bfdd0839d0f891bb69461d163dd0c85768b`.
If the hash does not match, the build stops.

Characteristics of the enabled configuration:

- Zero-recompute hidden-state taps.
- Speculative method `dflash`, 3 speculative tokens (validated baseline).
- Probabilistic draft sampling, block rejection sampling.
- Draft MLP and FC: NVFP4 weight-only (applied at load time via
  `quantization_config`; the original checkpoints are never modified).
- Draft KV cache: BF16. Draft LM head: BF16. Target LM head: BF16.
- Full vocabulary. No trimming.

> **Do not set `draft_lm_head_quantization: fp8` in DFlash2 mode.** In the
> upstream tap implementation this option can also affect the target LM head
> and trigger vocabulary trimming. The default configuration deliberately
> avoids it. The optional `hybrid-mtp1` profile uses FP8 for the draft LM
> head only in the historical MTP1 configuration, which is documented as a
> precision difference.

## Hybrid quantization strategy

The target checkpoint (`RadixArk/Qwen4-35B-A3B-NVFP4`) stays intact. All
selective quantizations are applied during loading:

| Component | Configuration |
|---|---|
| Routed experts | Marlin W4A16 (`--moe-backend marlin`) |
| Shared experts | BF16 |
| GDN projections (`linear_attn.in_proj_qkvz`, `linear_attn.out_proj`) | FP8 per-channel |
| QSA projections (`self_attn.qkv_proj`, `self_attn.o_proj`) | FP8 per-channel |
| Target LM head | BF16 |
| Draft LM head | BF16 |
| Draft MLP / FC | NVFP4 weight-only |
| Target KV cache | NVFP4 |
| Draft KV cache | BF16 |
| Indexer KV cache | FP8 |

## Quick start

```bash
git clone https://github.com/MhaWay/Qwen4-Hybrid-Spark.git
cd Qwen4-Hybrid-Spark
./launch.sh
```

That is the whole install. The launcher checks prerequisites, builds (or
pulls) the image, verifies checkpoint availability, starts the container and
waits for real readiness. If the checkpoints are already in
`~/.cache/huggingface` they are not re-downloaded. With `--offline` it never
touches the network for models.

Once ready:

```bash
curl http://127.0.0.1:8000/v1/models
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b","messages":[{"role":"user","content":"Hello"}]}'
```

## Prerequisites

- NVIDIA DGX Spark (GB10, SM121a, ARM64).
- Docker with NVIDIA Container Toolkit (`--gpus all` must work).
- ~50 GiB of free disk for the model cache on first run (models are large;
  25 GiB KV allocation plus ~44 GiB checkpoints).
- No global Python installation is required; the helper scripts use throwaway
  containers when host tooling is missing.

## Launcher options

`./launch.sh --help` lists everything. The main options:

| Option | Default | Notes |
|---|---|---|
| `--context` | auto | `auto`, integer tokens, or alias `128k`/`256k`/`512k`/`1m` |
| `--kv-cache-gib` | 25 | `auto` omits the explicit size and lets the runtime manage memory |
| `--kv-cache-dtype` | nvfp4 | |
| `--indexer-kv-dtype` | fp8 | |
| `--gpu-memory-utilization` | 0.65 | not an absolute process memory limit |
| `--spec-method` | dflash2 | also `mtp1`, `none` |
| `--spec-tokens` | 3 | validated baseline is 3; others experimental |
| `--block-size` | 2304 (DF2) | |
| `--engram` | disk | |
| `--moe-backend` | marlin | |
| `--port` | 8000 | |
| `--bind` | 127.0.0.1 | `0.0.0.0` prints a non-blocking exposure warning |
| `--name` | qwen4-hybrid | |
| `--served-model-name` | qwen4-35b | |
| `--restart` | unless-stopped | `no`, `always`, `unless-stopped`, `on-failure[:N]` |
| `--hf-cache` | ~/.cache/huggingface | |
| `--flashinfer-cache` | ~/.cache/flashinfer | |
| `--model` / `--tokenizer` / `--draft-model` | pinned RadixArk/Qwen repos | |
| `--ready-timeout` | 3600 | seconds |
| `--max-num-batched-tokens` | runtime default | |
| `--profile` | hybrid-dflash2 | `hybrid-dflash2`, `hybrid-mtp1`, `no-speculation` |
| `--api-key-env` | (none) | name of an env var holding the API key; the key itself is never logged or shown in dry-run |
| `--image` | (built image) | custom image reference |
| `--build` / `--pull` / `--replace` / `--foreground` / `--logs` | off | |
| `--dry-run` / `--offline` | off | dry-run has no side effects |
| `--max-num-seqs`, `--vllm-arg` | (none) | extra vLLM args, validated where possible |

Explicitly provided options always win over defaults and profiles. Unsupported
runtime options produce a clear error rather than being silently dropped.

### Restart policy

The public default is `unless-stopped` (the experimental configuration used
`restart no` on purpose). Valid policies: `no`, `always`, `unless-stopped`,
`on-failure`, `on-failure:N`.

### KV cache semantics

`--gpu-memory-utilization` is not an absolute cap on process memory, and a
manual KV cache size has different semantics: with
`--kv-cache-memory-bytes` the runtime reserves exactly that many bytes for KV
and skips memory profiling. 25 GiB = 26,843,545,600 bytes. Use
`--kv-cache-gib auto` to hand memory management back to the runtime. The
launcher never silently shrinks KV cache or context when memory is tight; if
the requested context does not fit, vLLM reports the incompatibility.

### Existing containers

If a container with the same name exists, the launcher stops and tells you.
It never removes it automatically; pass `--replace` to replace it explicitly.
Preflight and dry-run are non-destructive.

## Configuration profiles

- **`hybrid-dflash2`** (default) — the validated baseline: DF2-3, BF16 target
  and draft LM heads, NVFP4 KV, 25 GiB, 1M context auto, Engram disk, GDN/QSA
  FP8 per-channel, shared experts BF16.
- **`hybrid-mtp1`** — reproduces the previous baseline: native MTP with index
  sharing, 1 speculative token, FP8 draft LM head (historical measurement
  configuration — a precision difference vs the main profile), NVFP4 KV.
  Not activated automatically.
- **`no-speculation`** — diagnostic mode; no `speculative-config` is passed.
  No benchmark results are attributed to this mode.

Different DFlash2 depths (1–7 tokens) are only meaningful after verifying the
drafter's limits and block-size compatibility; depth 3 is the validated
baseline.

## Memory usage

Measured on the GB10 (unified memory):

| Metric | MTP1 | DF2-3 |
|---|---:|---:|
| Engine GPU allocation | 53.84 GiB | 52.35 GiB |
| Available system memory | 48 GiB | 50 GiB |
| KV allocation configured | 25 GiB | 25 GiB |
| KV capacity (tokens, init logs) | 3,816,655 | 3,994,178 |
| Configured context | 1,048,576 | 1,048,576 |

"Engine GPU allocation" and "available system memory" are views of the same
128 GB unified pool.

## Long-context behavior

- Configured context: 1,048,576 tokens (`--max-model-len auto`).
- KV capacity at the default 25 GiB: ~3.99M tokens → maximum concurrency
  ~3.81x at full context.
- Tested up to 228,782 actual prompt tokens in the shared logs (prefill
  ~4,615 t/s, decode ~86.5 t/s, TTFT ~49.6 s, needle PASS at every depth).
- A full ~1M needle sweep for DFlash2 completed afterwards: retrieval 20/20,
  effective context ~1,046,528 tokens estimated.
- Encoder cache holds 16,384 tokens of image embeddings (0.06 GiB taken from
  the KV pool). Image input is functional; video input is untested.

## Benchmark comparisons

See [benchmarks/README.md](benchmarks/README.md) for the full tables, raw
logs and caveats. Highlights:

| Workload (median tok/s) | MTP1 | DF2-3 |
|---|---:|---:|
| Coding T0 | 72.61 | 97.81 |
| Agentic median | 72.50 | 82.91 |
| Concurrency 8 | 252.55 | 253.17 |

The 122.8 tok/s figure is one cell of the speculative depth sweep (structured
workload at depth 0); it is not a guaranteed rate for every workload. DF2's
structured-output category scores only 50% in Tool-Eval — a disclosed
weakness. One run cannot attribute quality differences causally to
speculative decoding. Acceptance rates come from server-wide Prometheus
counters, so concurrent traffic invalidates a clean comparison.

## Troubleshooting

- **`./launch.sh` says the image is missing** — run `./build.sh` or pass
  `--build`. The base image must be pulled from the pinned digest in
  `config/upstream.lock.json`.
- **Download fails with XET errors** — XET is disabled by default
  (`HF_HUB_DISABLE_XET=1`); keep it that way.
- **Engine never becomes ready** — first load takes several minutes
  (checkpoint ~43.66 GiB). `./status.sh` shows logs; the readiness timeout is
  configurable with `--ready-timeout`.
- **OOM at startup** — do not lower KV cache or context blindly; check
  `nvidia-smi` for other consumers of unified memory first.
- **KV cache JIT compilation fails** — the SM121a patch extends the manifest;
  re-run `./build.sh` and check that the patch verified its source hashes.

## Known limitations

- ARM64-only image.
- The SM121a patch is experimental compatibility work, not certified.
- NVFP4 KV cache may cause accuracy loss without a proper scaling factor;
  numerical equivalence with BF16 KV is not demonstrated.
- DFlash2 structured-output Tool-Eval category: 50%.
- Preston Quality Gate for DFlash2: pending at the time of writing.
- Different speculative depths than 3 are experimental.
- Image input functional; video input untested.
- Upstream tool licenses (see below) limit what can be redistributed.

## Security notes

- The launcher binds to `127.0.0.1` by default. Exposing on `0.0.0.0`
  without `--api-key-env` prints a warning.
- API keys are passed by environment variable name only; the key value is
  never written to logs, config files or dry-run output.
- The image contains no model weights, no personal caches, no credentials.

## Reproducibility

- Base image pinned by digest:
  `vllm/vllm-openai:qwen4` →
  `sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286`
  (manifest list; the ARM64 variant is selected by platform).
- Model revisions pinned in `config/models.lock.json`:
  - `RadixArk/Qwen4-35B-A3B-NVFP4` @ `7d83fac3c8f038eebf69d6373e332853fb5001a7`
  - `Qwen/Qwen4-35B-A3B` (tokenizer) @ `849378c8db0d4537b7c6731738147378729d8920`
  - `RadixArk/Qwen4-35B-A3B-Dflash2` @ `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`
  Different revisions are allowed but are unvalidated configurations.
- Patch sources verified by SHA256 at build time; builds fail closed.
- Docker build runs static checks only; GPU verification requires real GB10
  hardware and is never claimed from a successful build alone.

## Credits and licenses

- **Qwen Team** — Qwen4-35B-A3B base model and tokenizer (Apache-2.0).
- **RadixArk** — NVFP4 target checkpoint and DFlash2 draft model.
  - `RadixArk/Qwen4-35B-A3B-NVFP4`: Apache-2.0.
  - `RadixArk/Qwen4-35B-A3B-Dflash2`: **no license declared on the model
    card**. Usage terms should be verified with RadixArk before commercial
    redistribution of the draft weights.
- **vLLM** — inference engine (Apache-2.0).
- **FlashInfer** — kernels (Apache-2.0); this repo patches it for SM121a.
- **NVIDIA** — GB10/SM121a platform, CUDA, DGX Spark.
- **Preston Logan** — DFlash2 taps implementation
  (https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark). The upstream
  repo has no license file, so the patch is fetched from the immutable commit
  at build time instead of being vendored here.
- **Tool-Eval Bench** (MIT) and **llama-benchy** (MIT) — benchmark tools, used
  unpinned-version and pinned-version respectively; see benchmarks/README.md.

This repository's original code and documentation are Apache-2.0
(see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Third-party components keep
their own licenses (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

## Community discussion

- Original discovery thread (SM121a workaround history, MTP experiments):
  https://forums.developer.nvidia.com/t/howto-qwen4-35b-a3b-on-dgx-spark-with-nvfp4-kv-cache-1m-context-and-mtp-sm121a-workaround-for-vllm/391203
- Current thread (Hybrid DFlash2-3 configuration and results):
  https://forums.developer.nvidia.com/t/qwen4-35b-a3b-hybrid-dflash2-3-on-dgx-spark-native-sm121a-nvfp4-kv-cache-1m-context-dflash2-speculative-decoding-vllm/391227

## Roadmap

Initial release (this one):
- Hybrid DFlash2-3 baseline.
- SM121a NVFP4 support.
- One-command launch.
- Reproducibility.
- Public benchmarks.
- Documentation.
- Configurable profiles.

Later releases (not included here, each requiring separate validation):
- Dynamic speculative depth.
- Batching optimization.
- Prefill optimization.
- Better concurrent throughput.
- Wider long-context validation.
- Numerical verification of NVFP4 KV.
- Compatibility with newer upstream versions.

Layer looping and further LM head quantizations are explicitly out of scope.
