# AGENTS.md — guidance for automated agents working on this repo

## Hard rules (from the project's operating constraints)

1. Never modify, stop, restart or replace a container that is currently
   serving a model unless the human explicitly authorizes it.
2. Never modify the Hugging Face cache or the original checkpoints.
3. Never quantize the LM heads further; target and draft LM heads stay BF16
   in the default configuration.
4. Never introduce vocabulary trimming.
5. Never substitute the NVFP4 KV cache with BF16/FP8 as an automatic
   workaround, never artificially reduce context, never add layer looping
   (out of scope).
6. Never modify host sysctl, kernel, NVIDIA driver, swap or power settings.
7. Never publish tokens, credentials, private addresses, personal .env files
   or unnecessary personal paths.
8. Never include model weights in the repo or the Docker image.
9. Never claim something as verified unless it was actually executed and
   observed. Build success != GPU verification.
10. Never vendor the Preston Logan DFlash2 taps patch (no upstream license);
    fetch it from the immutable commit with SHA256 verification.

## Repository conventions

- Shell scripts: `set -euo pipefail`, no `eval`, no `sudo`, bash arrays for
  docker commands.
- The launcher builds vLLM argument JSON with `python3 -c json.dumps`, never
  with shell string concatenation of regexes.
- Pinned revisions live in `config/models.lock.json`; pinned upstreams in
  `config/upstream.lock.json`. Do not bump pins casually.
- Profiles in `config/profiles/` are flat JSON; the launcher reads flat keys
  only.
- Tests: run `bash -n` on every shell script, `python3 -m py_compile` on
  every python file, `./launch.sh --dry-run` for argument handling.
- The regexes in the quantization-config and speculative-config strings use
  exactly two backslashes before dots (`\\.` in source = `\.` in the JSON
  value). Match the running container's `Cmd` byte-for-byte when in doubt;
  verify read-only with `docker inspect <container> --format '{{json .Config.Cmd}}`.
