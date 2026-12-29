"""One-shot EN/ES/IT voice trial. Never changes the serving container."""
import io,json,subprocess,tempfile,time,urllib.error,wave,uuid
from pathlib import Path
import zonos_ab as z

NAME="zonos3-tts"
LINE="Non dovresti essere qui, straniero. Dimmi cosa ti porta a Whiterun."
def docker(*args):
    return subprocess.check_output(["docker",*args],text=True).strip()

def prepare(src,out):
    dst=out/src.name
    try:
        with wave.open(str(src)) as f:
            if f.getnchannels()!=1 or f.getsampwidth()!=2: raise ValueError()
            with wave.open(str(dst),"wb") as w:
                w.setparams(f.getparams())
                w.writeframes(f.readframes(20*f.getframerate()))
    except (ValueError,wave.Error,EOFError):
        return convert(src,dst)
    return dst.read_bytes()

def convert(src,dst):
    pcm=subprocess.check_output(["docker","run","--rm","-i","--network=none","--entrypoint","ffmpeg",
                        IMAGE,"-v","error","-i","pipe:0","-t","20","-ac","1","-ar","24000",
                        "-f","s16le","pipe:1"],input=src.read_bytes())
    with wave.open(str(dst),"wb") as w:
        w.setparams((1,2,24000,0,"NONE","NONE"))
        w.writeframes(pcm)
    return dst.read_bytes()

def encoders():
    import hashlib
    folder=Path.home()/".cache/zonos3-reference"
    folder.mkdir(parents=True,exist_ok=True)
    flags=[]
    for name,digest in [
        ("zac-encoder","4c4335196486fd24cc56b24a40ac4548f8cc58a6400bce8e4af4e72160b18053"),
        ("ssl-teacher","59e4f150e1ccdf54e6349b06605c2274f2262139678688025b6614f1393e415a")]:
        p=folder/(name+".gguf")
        tmp=p.with_suffix(".part")
        if not p.exists():
            subprocess.run(["curl","-fL","--retry","3","-C","-","-o",str(tmp),
                "https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/main/gguf/"+p.name],check=True)
        src=p if p.exists() else tmp
        h=hashlib.sha256()
        with src.open("rb") as f:
            for chunk in iter(lambda:f.read(4194304),b""): h.update(chunk)
        if h.hexdigest()!=digest: raise RuntimeError("SHA256 mismatch: "+str(src))
        if src!=p: tmp.rename(p)
        flags+=["--"+name,"/refs/"+p.name]
    return ["-v",str(folder)+":/refs:ro"],flags

def trial(out,clips,reference=False):
    z.HTTP.addheaders=[("X-TTS-Session-ID","skyrimnet")]
    page=['<!doctype html><meta charset=utf-8><title>Clonazione</title><style>body{background:#15232b;color:white;max-width:760px;margin:4% auto;font:18px system-ui}audio{vertical-align:middle}h2{color:#70e1bc}</style><h1>Clonazione in italiano</h1>',LINE]
    rows=[]
    for lang,clip in clips.items():
        page.append("<h2>"+lang+" · originale</h2>"+z.player(clip))
        speaker={}
        body=dict(label="Veronica-"+lang,speaker_audio_base64=z.b64(clip),speaker_audio_name=lang+".wav")
        req=z.urllib.request.Request(z.URL+"speakers",json.dumps(body).encode(),{"Content-Type":"application/json","X-TTS-Session-ID":"skyrimnet"})
        try:
            with z.HTTP.open(req,timeout=60) as r:
                speaker=json.load(r)
            print("Session skyrimnet",lang,speaker.get("id"),flush=True)
        except urllib.error.HTTPError as e:
            print("Registration failed",lang,e.code,e.read(300),flush=True)
        modes=["embedding","embedding-no-comma"]
        if reference: modes.append("reference")
        for mode in modes:
            key=lang+"-"+mode
            try:
                line=LINE.replace(",","") if mode.endswith("no-comma") else LINE
                cached=bool(speaker.get("id")) and mode!="reference"
                params=dict(speaker_embedding_id=speaker["id"]) if cached else dict(speaker_audio_base64=z.b64(clip))
                params["speaker_mode"]=mode.split("-")[0]
                wav,stats=z.synth(line,params,187936276,"it")
                stats["cached_id"]=cached
                (out/(key+".wav")).write_bytes(wav)
                page.append("<p>"+mode+" "+z.player(wav)+"</p>")
            except urllib.error.HTTPError as e:
                stats={"error":e.read(400).decode(errors="replace")}
            except (ValueError,OSError) as e:
                stats={"error":str(e)}
            print(key,stats,flush=True)
            rows.append(dict(case=key,**stats))
            (out/"report.json").write_text(json.dumps(rows,indent=2))
            (out/"index.html").write_text("".join(page))
    print(out/"index.html")
    if any("error" in r for r in rows): raise SystemExit("Some modes failed; inspect report.json")

def main():
    global IMAGE
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--reference",action="store_true",help="Fetch 5.58 GB of verified encoder weights and test reference cloning")
    reference=parser.parse_args().reference
    files={}
    for lang in ("EN","ES","IT"):
        p=Path.home()/"zonos-cloning-test"/("voce-"+lang+".wav")
        files[lang]=p if p.is_file() else Path.home()/"Desktop/qwen-tts-skyrimnet"/p.name
    for p in files.values():
        if not p.is_file(): raise SystemExit(str(p)+" missing")
    info=json.loads(docker("inspect",NAME))[0]
    IMAGE=info["Image"]
    ff=subprocess.run(["docker","exec",NAME,"ffmpeg","-version"],capture_output=True)
    missing=ff.returncode!=0
    print("ffmpeg:",ff.stdout.splitlines()[0] if not missing else (ff.stderr+ff.stdout)[:200],flush=True)
    if missing:
        base="local-zonos-base:"+IMAGE.split(":")[-1][:16]
        docker("tag",IMAGE,base)
        user=info["Config"]["User"] or "0"
        if not all(c.isalnum() or c in "_-:." for c in user): raise ValueError("Unexpected image user")
        with tempfile.TemporaryDirectory() as tmp:
            imagefile=Path(tmp)/"id"
            recipe=f"""FROM {base}
USER 0
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/* && ffmpeg -version
USER {user}
"""
            subprocess.run(["docker","build","--iidfile",str(imagefile),"-t","local-zonos-ffmpeg:"+base.split(":")[1],"-"],input=recipe,text=True,check=True)
            IMAGE=imagefile.read_text().strip()
    out=Path.home()/time.strftime("skyrim-clone-%Y%m%d-%H%M%S")
    out.mkdir(mode=0o700)
    clips={k:prepare(p,out) for k,p in files.items()}
    if not missing and not reference: return trial(out,clips)
    args=info["Config"]["Cmd"]
    if args[0]!="/app/zonos3-server" or "--port" not in args or args[args.index("--port")+1]!="8090":
        raise RuntimeError("Unexpected server command")
    name="zonos-probe-"+uuid.uuid4().hex[:12]
    mounts,flags=encoders() if reference else ([],[])
    cid=docker("run","-d","--name",name,"--gpus","all","-p","127.0.0.1::8090",*mounts,IMAGE,*args,*flags)
    try:
        port=docker("port",cid,"8090/tcp").split(":")[-1]
        z.URL="http://127.0.0.1:"+port+"/v2/"
        for _ in range(60):
            try:
                with z.HTTP.open(z.URL+"capabilities",timeout=2) as r: json.load(r)
                break
            except OSError:
                if docker("inspect","-f","{{.State.Running}}",cid)!="true": break
                time.sleep(1)
        if docker("inspect","-f","{{.State.Running}}",cid)!="true":
            subprocess.run(["docker","logs","--tail","20",cid])
            raise RuntimeError("Trial server failed")
        trial(out,clips,reference)
    finally:
        docker("rm","-f",cid)

if __name__=="__main__": main()
