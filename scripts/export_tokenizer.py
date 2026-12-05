#!/usr/bin/env python3
"""Export the Qwen4 tiktoken tokenizer to Hugging Face Fast (tokenizer.json).

Qwen4 ships a custom tiktoken tokenizer (tiktoken.model + tokenization_qwen4.py)
and no tokenizer.json, which some benchmark tools require. This script loads the
AutoTokenizer (trust_remote_code), locates the underlying tiktoken.Encoding and
converts it with convert_tiktoken_to_fast, then validates:

  * ID correspondence on a set of probe strings (prose, code, JSON, unicode,
    whitespace) — functional checks, NOT a proof of equivalence for all inputs.
  * special tokens are present and map to the expected ids.

The custom tokenizer needs xgrammar, so this runs inside the vLLM container
(or any env that has it). Temporary deps (e.g. blobfile) can be isolated with
--deps-dir into a throwaway directory instead of touching container packages.

Usage (inside the vLLM container):
    python3 export_tokenizer.py \
        --tokenizer Qwen/Qwen4-35B-A3B \
        --revision 849378c8db0d4537b7c6731738147378729d8920 \
        --out tokenizer.json

NOTE: verify the tokenizer license before redistributing the output.
"""
import argparse
import json
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--revision",
                    default="849378c8db0d4537b7c6731738147378729d8920")
    ap.add_argument("--out", default="tokenizer.json")
    ap.add_argument("--deps-dir", default=None,
                    help="optional dir to pip-install temp deps into (isolated)")
    args = ap.parse_args()

    if args.deps_dir:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--target",
                               args.deps_dir, "blobfile"])
        sys.path.insert(0, args.deps_dir)

    from transformers import AutoTokenizer  # noqa: E402

    tok = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision,
                                       trust_remote_code=True)

    # Locate the tiktoken.Encoding object inside the fast tokenizer.
    enc = None
    for obj in (tok, getattr(tok, "_tokenizer", None),
                getattr(getattr(tok, "_tokenizer", None), "inner", None)):
        candidate = getattr(obj, "_tokenizer_object", None) or obj
        if candidate is not None and candidate.__class__.__module__.startswith("tiktoken"):
            enc = candidate
            break
        tik = getattr(obj, "encoder", None)
        if tik is not None and tik.__class__.__module__.startswith("tiktoken"):
            enc = tik
            break
    if enc is None:
        # Fallback: search attributes recursively one level.
        for name in dir(tok):
            try:
                val = getattr(tok, name)
            except Exception:
                continue
            if val is not None and val.__class__.__module__.startswith("tiktoken"):
                enc = val
                break
    if enc is None:
        print("ERROR: could not locate tiktoken.Encoding in the tokenizer", file=sys.stderr)
        return 2

    from transformers.convert_tiktoken_to_fast import convert_tiktoken_to_fast
    fast = convert_tiktoken_to_fast(enc)

    # --- validation: ID correspondence on probes -------------------------
    probes = [
        "Hello, world! This is prose.",
        "def f(x):\n    return x ** 2 + 1\",  # code\n",
        '{"key": "value", "n": 42, "arr": [1, 2, 3]}',
        "Unicode: héllo wörld 你好 🌍 — dashes—here",
        "   leading/trailing   spaces\ttabs\nnewlines\n\n",
        "Special-ish: <|endoftext|> <|im_start|> <|im_end|>",
    ]
    mismatches = 0
    for p in probes:
        ids_fast = fast.encode(p, add_special_tokens=False)
        ids_ref = tok.encode(p, add_special_tokens=False)
        if ids_fast != ids_ref:
            mismatches += 1
            print(f"WARN: mismatch on probe {p!r}: {ids_fast[:10]} vs {ids_ref[:10]}",
                  file=sys.stderr)
    if mismatches:
        print(f"ERROR: {mismatches} probe(s) mismatched; refusing to write output",
              file=sys.stderr)
        return 3

    # --- validation: special tokens --------------------------------------
    expected_specials = {"<|endoftext|>": 248077}
    for text, want_id in expected_specials.items():
        got = tok.convert_tokens_to_ids(text)
        if got != want_id:
            print(f"ERROR: special token {text} maps to {got}, expected {want_id}",
                  file=sys.stderr)
            return 4

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(fast.to_dict(), f, ensure_ascii=False)
    print(f"wrote {args.out} (vocab entries: {len(fast.get_vocab())})")
    print("NOTE: probes are functional checks, not a proof of equivalence "
          "for every possible input.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
