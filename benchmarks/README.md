# Benchmarks

All numbers in this directory were produced on a single NVIDIA DGX Spark
(GB10, SM121a, 128 GB unified memory, driver 580.196.07) against the
configuration shipped by this repository. Raw logs are included verbatim
(minor path/hostname sanitization only: `<HOME>` and `<HOST>`).

> These are measurements of one machine at one point in time. They are not
> guarantees. Throughput varies with workload, batch size, context depth and
> concurrent traffic.

## Configurations compared

| | Hybrid MTP1 (`hybrid-mtp1` profile) | Hybrid DF2-3 (`hybrid-dflash2` profile, default) |
|---|---|---|
| Speculative method | native MTP, 1 token, index sharing | DFlash2 draft model, 3 tokens, probabilistic draft sampling, block rejection |
| Draft LM head | FP8 (as historically measured) | BF16 |
| Target LM head | BF16 | BF16 |
| Target KV cache | NVFP4, 25 GiB | NVFP4, 25 GiB |
| KV capacity (from init logs) | 3,816,655 tokens | 3,994,178 tokens |
| Configured context | 1,048,576 | 1,048,576 |
| Engine GPU allocation | 53.84 GiB | 52.35 GiB |

GB10 uses unified memory: "engine GPU allocation" and "available system
memory" are views of the same 128 GB pool, not separate budgets.

## Preston quick benchmark (`hybrid-mtp1/quick.json`, `hybrid-dflash2-3/quick.json`)

Token/s (median):

| Workload | Hybrid MTP1 | Hybrid DF2-3 |
|---|---:|---:|
| Prose T0 | 67.59 | 73.54 |
| Coding T0 | 72.61 | 97.81 |
| Vision T0 | 70.68 | 83.76 |
| Prose T1 | 64.06 | 68.25 |
| Coding T1 | 69.13 | 89.09 |
| Vision T1 | 69.27 | 75.68 |
| Agentic median | 72.50 | 82.91 |
| Concurrency 4 | 176.69 | 172.25 |
| Concurrency 8 | 252.55 | 253.17 |

Both configurations: agentic tool calls 8/8, degenerated trajectories 0.

**Anomaly, kept in the raw data:** in the DF2 agentic run the first-turn
throughput measurement is anomalous (see `hybrid-dflash2-3/agentic.json`).
It is reported here rather than silently removed or corrected.

## Long context, DFlash2 (`hybrid-dflash2-3/`)

Actual prompt tokens as returned by the API (not the nominal 4K/32K/100K
labels):

| Actual prompt tokens | Prefill t/s | Decode t/s | TTFT | Needle |
|---:|---:|---:|---:|---|
| 9,201 | 4,880.9 | 95.87 | 1.89 s | PASS |
| 73,211 | 4,907.4 | 88.26 | 14.92 s | PASS |
| 228,782 | 4,615.4 | 86.48 | 49.57 s | PASS |

No observed retrieval failures in the tested long-context workloads. Note the
distinction: configured context = 1,048,576 tokens; KV capacity ≈ 3.99M
tokens; actually tested in these logs up to 228,782 tokens. A full 1M-token
needle sweep for DFlash2 was completed afterwards (see
`tool-eval-hybrid-dflash2-3-full.log`: retrieval accuracy 100.0% (20/20),
effective context ≈ 1,046,528 tokens estimated, duration 2581.5 s).

## Tool-Eval Bench 3.2.0 (`tool-eval-*.log`, `tool-eval-runs/`)

| Metric | MTP1 | DF2-3 |
|---|---:|---:|
| Quality | 91 | 92 |
| Points | 198/218 | 200/218 |
| Passed | 93 | 96 |
| Partial | 12 | 8 |
| Failed | 4 | 5 |
| Hard Mode | 89% | 91% |
| Deployability | 83 | 85 |
| Responsiveness | 64 | 68 |
| Median turn | 2.0 s | 1.8 s |
| Duration | 886.9 s | 764.7 s |
| Safety warnings | 2 | 2 |

For DFlash2 the structured-output category scores only 50%. This is a real
weakness of the measured configuration and is not hidden here. A single run
cannot attribute quality differences causally to speculative decoding.

## DFlash2 speculative depth sweep

| Workload | Depth 0 | Depth 4K | Depth 8K |
|---|---:|---:|---:|
| Filler | 80.2 | 87.3 | 86.0 |
| Code | 90.9 | 94.2 | 94.8 |
| Structured | 122.8 | 106.2 | 100.4 |

- Mean effective throughput: 95.87 tok/s.
- Highest measured cell acceptance: 93.7%.
- Draft window: 3.
- Baseline MTP1 mean: 72.13 tok/s.

Acceptance is read from Prometheus counters that are server-wide, so a clean
comparison requires the absence of concurrent traffic.

## llama-benchy 0.4.0 — DFlash2 (`tool-eval-hybrid-dflash2-3-full.log`)

PP2048, TG128, three repetitions, seed 42, latency mode `generation`:

| Depth | Concurrency | Prefill t/s | Generation t/s | TTFT ms |
|---:|---:|---:|---:|---:|
| 0 | 1 | 4997 | 79.9 | 461 |
| 0 | 2 | 4788 | 121.6 | 841 |
| 0 | 4 | 4872 | 154.5 | 1432 |
| 4096 | 1 | 4880 | 72.5 | 1311 |
| 4096 | 2 | 4941 | 101.0 | 2231 |
| 4096 | 4 | 4860 | 94.6 | 3721 |
| 8192 | 1 | 4724 | 81.8 | 2220 |
| 8192 | 2 | 4825 | 86.2 | 3793 |
| 8192 | 4 | 4775 | 70.3 | 6280 |

## Qualitative validation

Hybrid MTP1:
- Preston Quality Gate: 35/38.
- Zero detected loops.
- Tool-Eval Needle: 20/20.
- Sweep up to ~1,046,528 estimated tokens.

Hybrid DFlash2:
- Tool-Eval: 92/100.
- Preston Matrix: 3/3 needle.
- Verified up to 228,782 tokens in the shared long-context logs; the full
  ~1M needle sweep completed later (retrieval 20/20, see above).

The Preston Quality Gate for DFlash2 was not completed in the shared logs at
the time of writing; it is reported as pending rather than guessed.

## Upstream tools (pinned; not vendored here)

- **Preston Logan's bench suite** — https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark,
  commit `2020f8c51f7de00775e4025660fffc49d3cfcbda`. The repository carries no
  license file, so its scripts are NOT redistributed in this repo; fetch them
  yourself from that immutable commit if you want to rerun the exact suites.
- **Tool-Eval Bench** 3.2.0 (MIT, SeraphimSerapis): `pip install tool-eval-bench==3.2.0`.
- **llama-benchy** 0.4.0 (MIT, eugr): https://github.com/eugr/llama-benchy.
  Note: the venv used for our measurements resolved to a dev version
  `0.4.1.dev1+ge9be34457`; numbers were produced with it.

Our test parameters: seed 42; PP2048; TG128; depths 0/4096/8192;
concurrency 1/2/4; three repetitions; latency mode generation; hard mode for
Tool-Eval; no reasoning effort imposed for the full suites; no temperature
imposed for the full suites (the speculative suite used temperature 0 per its
own parameters).

Results are written to timestamped directories and never overwrite previous
runs (see `../benchmark.sh`).
