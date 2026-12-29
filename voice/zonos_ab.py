"""Local Zonos3 cross-language listening test. Python standard library only."""
import argparse, array, ast, base64, html, io, json, math, random, struct, subprocess, sys, time, urllib.request, urllib.error, wave
from pathlib import Path

URL="http://127.0.0.1:8090/v2/"
HTTP=urllib.request.build_opener(urllib.request.ProxyHandler({}))
PAIRS=[("Imogen_en-British_F_1","Ginevra_it_F_1"),("Rupert_en-British_M_1","Lorenzo_it_M_1")]
TEXT="Gli ho detto di scegliere la strada più sicura. Aspettami all'ingresso del castello, vicino alla vecchia quercia."
def asset(path):
    return subprocess.check_output(["docker","exec","zonos3-tts","cat","/app/gguf/voices/"+path])
def b64(data):
    return base64.b64encode(data).decode()
def vector(data):
    if data[:8]!=b"\x93NUMPY\x01\x00": raise ValueError("Expected NPY v1")
    split=10+int.from_bytes(data[8:10],"little")
    hdr=ast.literal_eval(data[10:split].decode())
    if hdr["descr"]!="<f4" or math.prod(hdr["shape"])!=192: raise ValueError(hdr)
    return data[:split],struct.unpack("<192f",data[split:])
def blend(a,b,t):
    header,x=vector(a)
    _,y=vector(b)
    nx,ny=math.hypot(*x),math.hypot(*y)
    theta=math.acos(min(1,max(-1,sum(i*j for i,j in zip(x,y))/(nx*ny))))
    if abs(math.sin(theta))<1e-7: raise ValueError("Degenerate blend")
    u,v=[math.sin(k*theta)/math.sin(theta) for k in (1-t,t)]
    z=[(i*u/nx+j*v/ny)*(nx*(1-t)+ny*t) for i,j in zip(x,y)]
    return header+struct.pack("<192f",*z)
def synth(text,params,seed,language="it"):
    data=dict(text=text,language=language,seed=seed,stream=True,format="pcm",**params)
    req=urllib.request.Request(URL+"generate",json.dumps(data).encode(),{"Content-Type":"application/json"})
    start=time.monotonic()
    with HTTP.open(req,timeout=60) as r:
        if "json" in r.headers.get("Content-Type",""): raise ValueError(r.read(300))
        rate=int(r.headers.get("X-Audio-Sample-Rate","44100"))
        if r.headers.get("X-Audio-Format","float32")!="float32" or r.headers.get("X-Audio-Channels","1")!="1":
            raise ValueError("Expected mono float32")
        first=r.read(1024)
        ttfa=time.monotonic()-start
        raw=first+r.read()
    wall=time.monotonic()-start
    if len(raw)<1024 or raw.startswith(b"RIFF"): raise ValueError("Invalid PCM")
    samples=array.array("f",raw)
    if sys.byteorder!="little": samples.byteswap()
    pcm=array.array("h",(round(max(-1,min(1,x))*32767) for x in samples))
    if sys.byteorder!="little": pcm.byteswap()
    buf=io.BytesIO()
    with wave.open(buf,"wb") as w:
        w.setparams((1,2,rate,0,"NONE","NONE"))
        w.writeframes(pcm.tobytes())
    dur=len(samples)/rate
    return buf.getvalue(),dict(first_ms=round(ttfa*1000),wall_s=round(wall,3),audio_s=round(dur,3),rtf=round(wall/dur,3))
def player(audio):
    return '<audio controls preload="none" src="data:audio/wav;base64,'+b64(audio)+'"></audio>'
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--text",default=TEXT)
    args=parser.parse_args()
    with HTTP.open(URL+"capabilities",timeout=5) as r: caps=json.load(r)
    if "it" not in caps["text_norm_languages"]: raise SystemExit("Italian unavailable")
    out=Path.home()/time.strftime("zonos-test-%Y%m%d-%H%M%S")
    out.mkdir(mode=0o700)
    print(out,flush=True)
    page=['''<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>Voci in italiano</title><style>body{margin:4vw auto;max-width:740px;background:#101920;color:#edf4fc;font:17px/1.5 system-ui;padding:16px}
h2,summary{color:#74e0bd}article{padding:12px;border-bottom:1px solid #42505b}audio{max-width:100%;vertical-align:middle}select{margin:6px;padding:5px}summary{cursor:pointer}</style>
<h1>Voci in italiano</h1><p>Ascolta il riferimento inglese. Dai due voti da 1 a 5 per ogni campione. Valuta prima la pronuncia italiana e poi la somiglianza con la voce originale. I voti restano nella pagina fino alla chiusura.</p>''',html.escape(args.text)]
    records=[]
    for src,dst in PAIRS:
        a=asset("English/"+src+".embedding.npy")
        b=asset("Italian/"+dst+".embedding.npy")
        ref=asset("English/"+src+".wav")
        speaker=src.split("_")[0]
        page.append("<h2>"+speaker+" · riferimento inglese</h2>"+player(ref))
        def emb(x): return dict(speaker_mode="embedding",speaker_embedding_base64=b64(x))
        jobs=[("Campione inglese diretto",dict(speaker_mode="reference",speaker_audio_base64=b64(ref)),args.text,"it"),
              ("Embedding inglese",emb(a),args.text,"it"),("Controllo italiano "+dst.split("_")[0],emb(b),args.text,"it"),
              ("Prefisso esplicito",emb(a),"Parla in italiano. "+args.text,"it"),
              ("Normalizzazione inglese",emb(a),args.text,"en_gb")]
        for pct in (5,10,15,25):
            jobs.append((f"Embedding con {pct}% italiano",emb(blend(a,b,pct/100)),args.text,"it"))
        random.SystemRandom().shuffle(jobs)
        key=[]
        for i,(label,params,text,lang) in enumerate(jobs):
            code=speaker+"-"+chr(65+i)
            try:
                wav,stats=synth(text,params,args.seed,lang)
            except (urllib.error.HTTPError,ValueError) as err:
                reason=err.read(250).decode(errors="replace") if isinstance(err,urllib.error.HTTPError) else str(err)
                print(code,"ERROR",reason,flush=True)
                records.append(dict(code=code,label=label,error=reason))
                continue
            print(code,stats,flush=True)
            (out/(code+".wav")).write_bytes(wav)
            records.append(dict(code=code,label=label,language=lang,seed=args.seed,text=text,**stats))
            key.append(f"{code} — {label} · {stats['first_ms']} ms · RTF {stats['rtf']}")
            page.append("<article><b>"+code+"</b> "+player(wav)+"<br>"+''.join('<label>'+k+'<select><option>–</option>'+''.join(f'<option>{v}</option>' for v in range(1,6))+'</select></label>' for k in ("Pronuncia","Somiglianza"))+"</article>")
        page.append("<details><summary>Rivela le varianti</summary>"+"<br>".join(key)+"</details>")
    (out/"report.json").write_text(json.dumps(records,indent=2,ensure_ascii=False))
    (out/"index.html").write_text("".join(page))
    print("HTML:",out/"index.html")
    if any("error" in r for r in records): raise SystemExit("Partial results; see report.json")
if __name__=="__main__": main()
