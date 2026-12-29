"""Recover failed default-voice reference trials using the server voice IDs."""
import sys,json,html
from pathlib import Path
import zonos_ab as z
out=Path(sys.argv[1]).expanduser()
rows=json.loads((out/"report.json").read_text())
with z.HTTP.open(z.URL+"speakers",timeout=8) as r: speakers=json.load(r)["speakers"]
page=(out/"index.html").read_text()
for src,_ in z.PAIRS:
    name=src.split('_')[0]
    group=[r for r in rows if r["code"].startswith(name+"-")]
    for row in group:
        if row.get("label")!="Campione inglese diretto" or not row.get("error"): continue
        candidates=[s["id"] for s in speakers if name.lower() in json.dumps(s).lower()]
        if len(candidates)!=1:
            print(name,"Cannot identify speaker uniquely; keys:",list(speakers[0]))
            continue
        base=next(r for r in group if r["label"]=="Embedding inglese")
        wav,stats=z.synth(base["text"],dict(speaker_mode="reference",speaker_embedding_id=candidates[0]),base["seed"])
        code=row["code"]
        (out/(code+".wav")).write_bytes(wav)
        row.update(stats,seed=base["seed"],text=base["text"],language="it",method="registered voice")
        del row["error"]
        page+='<article>'+html.escape(code)+z.player(wav)+'</article>'
        print(code,stats)
(out/"recovered.json").write_text(json.dumps(rows,indent=2,ensure_ascii=False))
(out/"recovered.html").write_text(page)
print(out/"recovered.html",sum('error' not in r for r in rows),"of",len(rows))
