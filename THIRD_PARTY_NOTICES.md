# Third-Party Notices

| Component | License | Included in this repo? | Notes |
|---|---|---|---|
| Qwen4-35B-A3B base model & tokenizer (Qwen Team) | Apache-2.0 | No (downloaded at runtime, pinned revisions in `config/models.lock.json`) | |
| RadixArk/Qwen4-35B-A3B-NVFP4 | Apache-2.0 (per model card) | No (runtime download) | |
| RadixArk/Qwen4-35B-A3B-Dflash2 | **None declared on the model card** | No (runtime download) | Verify terms with RadixArk before commercial redistribution of the draft weights. |
| vLLM | Apache-2.0 | No (base image, pinned digest) | |
| FlashInfer 0.7.6 | Apache-2.0 | No (inside base image); patched at build time by `patches/patch_sm121.py` | The patch itself is original work of this project. |
| NVIDIA GB10 / SM121a platform, CUDA, DGX Spark | NVIDIA software/driver terms | No | Host-side driver required. |
| Preston Logan — DFlash2 taps (`apply_dflash2_taps.py`) | **No license file in upstream repo** | **No — not vendored** | Fetched at build time from commit `2020f8c51f7de00775e4025660fffc49d3cfcbda` with SHA256 verification (`patches/fetch_dflash2_taps.sh`). |
| Tool-Eval Bench 3.2.0 | MIT | No (pip-installed by `benchmark.sh` workflows) | |
| llama-benchy | MIT | No | Our venv resolved to dev version `0.4.1.dev1+ge9be34457`. |
| Apache License 2.0 text | Apache-2.0 | Yes (`LICENSE`) | Verbatim canonical text. |

## Redistribution decision record

- This repo's original code (launcher, patches, scripts, docs) is Apache-2.0,
  compatible with the Apache-2.0 upstreams (vLLM, FlashInfer, Qwen) and the
  MIT tools (Tool-Eval Bench, llama-benchy).
- The Preston Logan DFlash2 taps patch is fetched, not copied, because the
  upstream repository carries no license. The fetch is integrity-checked and
  fails closed.
- No model weights, personal caches, credentials or personal logs are
  included in this repository or in the built Docker image.
