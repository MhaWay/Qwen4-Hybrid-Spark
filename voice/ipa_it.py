"""Isolated Italian pronunciation trial for the Spark GGML server."""
import hashlib
import html
import json
import random
import re
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import skyrim_clone as s
import zonos_ab as z

SEED = 187936276
LINE = "Non dovresti essere qui, straniero. Scegli il sentiero tra gli alberi e raggiungimi alla vecchia locanda."
PART = {"straniero", "scegli", "sentiero", "gli", "raggiungimi", "vecchia"}
MODEL = "Zyphra/ZONOS3-Mini"
FILE = "gguf/backbone-ptq-edit.gguf"
HOME = Path.home()


def backbone():
    folder = HOME / ".cache/zonos3-ipa"
    folder.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen("https://huggingface.co/api/models/" + MODEL + "?blobs=true", timeout=30) as r:
        meta = json.load(r)
    rev = meta["sha"]
    digest = next(f["lfs"]["sha256"] for f in meta["siblings"] if f["rfilename"] == FILE)
    if not re.fullmatch("[a-f0-9]{40}", rev) or not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Invalid model metadata")
    dest = folder / (digest + ".gguf")
    src = dest if dest.exists() else dest.with_suffix(".part")
    if src != dest:
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(src),
                        f"https://huggingface.co/{MODEL}/resolve/{rev}/{FILE}"], check=True)
    with src.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("GGUF SHA256 mismatch")
    if src != dest:
        src.rename(dest)
    return dest


def variants(phonemes):
    def replace(m):
        return "\ue000" + phonemes[m[0].lower()] + "\ue001"
    partial = re.sub(r"[a-zA-Z]+", lambda m: replace(m) if m[0].lower() in PART else m[0], LINE)
    full = re.sub(r"[a-zA-Z]+", replace, LINE)
    return {"Testo": LINE, "IPA mirato": partial, "IPA completo": full}


def italian(cid):
    phones = {}
    for word in sorted(set(re.findall("[a-z]+", LINE.lower()))):
        raw = s.docker("exec", cid, "espeak-ng", "-q", "-v", "it", "--ipa", word)
        ipa = re.sub(r"[ˈˌ.\s\u200d]", "", raw)
        if not ipa or not all(c.isalpha() or c in "ː͡" for c in ipa):
            raise ValueError((word, raw))
        phones[word] = ipa
    return phones


def enroll(lang, clip):
    req = urllib.request.Request(z.URL + "speakers", json.dumps(dict(
        label="IPA-" + lang, speaker_audio_base64=z.b64(clip),
        speaker_audio_name=lang + ".wav")).encode(), {"Content-Type": "application/json"})
    with z.HTTP.open(req, timeout=60) as r:
        return json.load(r)["id"]


def listen(out, clips, phones, model):
    z.HTTP.addheaders = [("X-TTS-Session-ID", "ipa-" + uuid.uuid4().hex)]
    ids = {lang: enroll(lang, clip) for lang, clip in clips.items()}
    if not all(ids.values()) or len(set(ids.values())) != len(ids):
        raise ValueError("Speaker IDs missing or duplicated")
    def synth(lang, text, cfg):
        return z.synth(text, dict(speaker_mode="embedding", speaker_embedding_id=ids[lang],
                                  speaker_cfg_scale=cfg, max_tokens=300), SEED, "it")
    try:
        synth("IT", "Prova \ue000☃\ue001", 1.0)
    except urllib.error.HTTPError as e:
        msg = e.read(500).decode(errors="replace")
        if e.code != 400 or not re.search("phon|symbol|ipa|inventory|pronunc", msg, re.I):
            raise RuntimeError(msg)
    else:
        raise RuntimeError("Il server ha accettato IPA non valido. Test interrotto.")
    synth("IT", "Prova.", 1.0)
    rows, key = [], []
    page = ['<!doctype html><meta charset=utf-8><title>Italiano · Zonos</title>',
            '<style>body{max-width:760px;margin:3em auto;background:#142331;color:white;font:18px system-ui}audio{vertical-align:middle;margin:7px}h2,summary{color:#8edfc8}</style>',
            '<h1>Pronuncia italiana e timbro</h1>', LINE,
            '<p>Confronta prima la voce con il riferimento, poi valuta accento e stabilità dopo il punto.</p>']
    for lang in ("IT", "EN", "ES"):
        page.append("<h2>" + lang + " · originale</h2>" + z.player(clips[lang]))
        jobs = [(label, text, cfg) for label, text in variants(phones).items() for cfg in (1.0, 1.5)]
        random.SystemRandom().shuffle(jobs)
        for i, (label, text, cfg) in enumerate(jobs):
            code = lang + "-" + chr(65+i)
            row = dict(code=code, variant=label, cfg=cfg, text=text)
            try:
                wav, stats = synth(lang, text, cfg)
                (out / (code + ".wav")).write_bytes(wav)
                row.update(stats, sha256=hashlib.sha256(wav).hexdigest())
                page.append("<div>" + code + z.player(wav) + "</div>")
                print(code, stats, flush=True)
            except urllib.error.HTTPError as e:
                row["error"] = e.read(500).decode(errors="replace")
                print(code, row["error"], flush=True)
            rows.append(row)
            key.append(f"{code} — {label}, CFG {cfg}" + (" (errore)" if "error" in row else ""))
            report = dict(seed=SEED, model=model, phones=phones, results=rows)
            (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
            (out / "index.html").write_text("".join(page) + "<details><summary>Rivela varianti</summary>" +
                                            "<br>".join(map(html.escape, key)) + "</details>")
    if any("error" in row for row in rows):
        raise SystemExit("Risultati parziali, controlla report.json")


def main():
    files = {}
    for lang in ("IT", "EN", "ES"):
        name = "voce-" + lang + ".wav"
        p = HOME / "zonos-cloning-test" / name
        files[lang] = p if p.exists() else HOME / "Desktop/qwen-tts-skyrimnet" / name
        if not files[lang].is_file():
            raise SystemExit(str(files[lang]))
    info = json.loads(s.docker("inspect", s.NAME))[0]
    args = info["Config"]["Cmd"].copy()
    if args[0] != "/app/zonos3-server" or args[args.index("--port")+1] != "8090":
        raise RuntimeError("Unexpected server command")
    if "--batch" in args:
        i = args.index("--batch")+1
        args[i] = str(max(2, int(args[i])))
    else:
        args.extend(["--batch", "2"])
    model = backbone()
    base = "local-zonos-base:" + info["Image"].split(":")[1][:16]
    s.docker("tag", info["Image"], base)
    s.IMAGE = "local-zonos-ipa:" + base.split(":")[1]
    user = info["Config"]["User"] or "0"
    if not re.fullmatch(r"[a-zA-Z0-9_.:-]+", user):
        raise ValueError(user)
    recipe = f"""FROM {base}
USER 0
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ffmpeg espeak-ng && rm -rf /var/lib/apt/lists/*
USER {user}
"""
    subprocess.run(["docker", "build", "-t", s.IMAGE, "-"], input=recipe, text=True, check=True)
    out = HOME / time.strftime("zonos-ipa-%Y%m%d-%H%M%S")
    out.mkdir(mode=0o700)
    clips = {k: s.prepare(p, out) for k, p in files.items()}
    cid = s.docker("run", "-d", "--name", "ipa-" + uuid.uuid4().hex[:12], "--gpus", "all",
                   "-p", "127.0.0.1::8090", "-v", str(model)+":/app/gguf/backbone-ptq.gguf:ro",
                   s.IMAGE, *args)
    try:
        port = s.docker("port", cid, "8090/tcp").split(":")[-1]
        z.URL = "http://127.0.0.1:" + port + "/v2/"
        for _ in range(90):
            try:
                with z.HTTP.open(z.URL + "capabilities", timeout=2) as r:
                    caps = json.load(r)
                break
            except OSError:
                if s.docker("inspect", "-f", "{{.State.Running}}", cid) != "true":
                    raise
                time.sleep(1)
        else:
            raise RuntimeError("Startup timeout")
        (out / "capabilities.json").write_text(json.dumps(caps, indent=2))
        if not caps.get("phoneme_tokens"):
            raise RuntimeError("Token IPA assenti con Edit. Verificare versione del runtime GGML.")
        listen(out, clips, italian(cid), model.stem)
    except Exception:
        subprocess.run(["docker", "logs", "--tail", "15", cid])
        raise
    finally:
        s.docker("rm", "-f", cid)
        if (out / "index.html").exists():
            print(r"\\192.168.50.97\Root" + str(out / "index.html").replace("/", chr(92)))
        else:
            print(out)


if __name__ == "__main__":
    main()
