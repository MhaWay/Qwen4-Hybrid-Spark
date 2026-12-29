"""Blind Italian transfer comparison using the existing disposable Zonos trial."""
import json, math, random, struct, urllib.request, urllib.error, sys, html
import skyrim_clone as s
import zonos_ab as z

SEED=187936276
LINE="Non dovresti essere qui, straniero. Scegli il sentiero tra gli alberi e raggiungimi alla vecchia locanda."
SESSION="skyrimnet"

def enroll(lang,clip):
    headers={"X-TTS-Session-ID":SESSION,"Content-Type":"application/json"}
    req=urllib.request.Request(z.URL+"speakers",json.dumps(dict(label="Sample-"+lang,
        speaker_audio_base64=z.b64(clip),speaker_audio_name=lang+".wav")).encode(),headers)
    with z.HTTP.open(req,timeout=90) as r: sid=json.load(r)["id"]
    req=urllib.request.Request(z.URL+"speakers/"+sid+"/embedding",headers=headers)
    with z.HTTP.open(req,timeout=60) as r: vec=json.load(r)["embedding"]
    return unit(vec)

def unit(v):
    n=math.hypot(*v)
    if len(v)!=192 or not math.isfinite(n) or not n: raise ValueError("Invalid 192D voice")
    return [x/n for x in v]

def direction():
    # Balanced by speaker pair. This experimental offset also contains identity differences.
    pairs=[]
    for src,dst in z.PAIRS:
        a,b=[unit(z.vector(z.asset(folder+"/"+name+".embedding.npy"))[1])
             for folder,name in (("English",src),("Italian",dst))]
        pairs.append([y-x for x,y in zip(a,b)])
    return unit([x+y for x,y in zip(*pairs)])

def pack(v):
    h=b"{'descr': '<f4', 'fortran_order': False, 'shape': (192,), }"
    h+=b' '*((-11-len(h))%64)+b'\n'
    return b'\x93NUMPY\x01\x00'+struct.pack('<H',len(h))+h+struct.pack('<192f',*v)

def emb(a):
    return dict(speaker_mode="embedding",speaker_embedding_base64=z.b64(a))

def trial(out,clips,reference=False):
    v={k:enroll(k,c) for k,c in clips.items()}
    delta=direction()
    donor=pack(v["IT"])
    rows=[]
    page=['''<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>Test di doppiaggio</title><style>body{margin:4% auto;max-width:760px;padding:12px;background:#13212c;color:#eef6fa;font:17px system-ui}
h2,summary{color:#7fe4c6}audio{vertical-align:middle;max-width:100%}article{padding:10px;border-bottom:1px solid #48505c}
select{margin:5px;padding:4px}summary{cursor:pointer;padding:15px}</style>
<h1>Italiano e identità vocale</h1><p>Ascolta il riferimento. Vota da 1 a 5 per accento italiano naturale e fedeltà del timbro. I voti restano nella pagina fino alla chiusura.</p>''',html.escape(LINE)]
    def render(key,label,params):
        try:
            wav,stats=z.synth(LINE,params,SEED,"it")
        except (urllib.error.HTTPError,ValueError,OSError) as exc:
            err=exc.read(300).decode(errors="replace") if isinstance(exc,urllib.error.HTTPError) else str(exc)
            rows.append(dict(code=key,label=label,error=err))
            print(key,err,flush=True)
            return ""
        (out/(key+".wav")).write_bytes(wav)
        rows.append(dict(code=key,label=label,**stats))
        print(key,stats,flush=True)
        return z.player(wav)
    page+=["<h2>IT · campione originale</h2>",z.player(clips["IT"]),"<h2>IT · controllo sintetizzato</h2>",render("IT","Controllo",emb(donor))]
    for lang in ("EN","ES"):
        a=pack(v[lang])
        jobs=[("Originale",emb(a))]
        for t in (10,20,30):
            jobs.append((f"Con {t}% della voce IT",emb(z.blend(a,donor,t/100))))
        jobs.append(("10% IT e articolazione +1",dict(emb(z.blend(a,donor,.1)),controls={"mood.articulation":1.0})))
        shifted=unit([x+.12*y for x,y in zip(v[lang],delta)])
        jobs.append(("Direzione sperimentale +0,12",emb(pack(shifted))))
        if reference: jobs.append(("Reference",dict(speaker_mode="reference",speaker_audio_base64=z.b64(clips[lang]))))
        random.SystemRandom().shuffle(jobs)
        page+=["<h2>"+lang+" · originale</h2>",z.player(clips[lang])]
        for i,(label,params) in enumerate(jobs):
            code=lang+"-"+chr(65+i)
            player=render(code,label,params)
            if player:
                page.append("<article>"+code+" "+player+"<br>"+''.join('<label>'+k+'<select><option>–</option>'+''.join(f'<option>{v}</option>' for v in range(1,6))+'</select></label>' for k in ("Italiano","Timbro"))+"</article>")
        (out/"report.json").write_text(json.dumps(dict(seed=SEED,text=LINE,results=rows),indent=2))
        reveal="<details><summary>Rivela le varianti</summary>"+"<br>".join(r["code"]+" — "+r["label"] for r in rows)+"</details>"
        (out/"index.html").write_text("".join(page)+reveal)
    print(r"\\192.168.50.97\Root\home\mhaway"+chr(92)+out.name+chr(92)+"index.html")
    if any("error" in r for r in rows): raise SystemExit("Partial results; see report.json")

if __name__=="__main__":
    s.trial=trial
    s.main()
