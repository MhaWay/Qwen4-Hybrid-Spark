"""One-shot comparison for a running guarded Spark T2. No build or downloads."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import quick_oi as q
import looped as l
import install_guard as g

OUT = Path.home()/".local/state/qwen-loop"
EFFORTS = ("low","high","xhigh")


def valid(r,d,cid,e):
    return (r.get("version")==2 and r.get("depth")==d and r.get("container")==cid[:12]
            and r.get("effort")==e and r.get("attempted")==23
            and [x["case"] for x in r["rows"]]==[x[0] for x in q.cases()+q.extra()]
            and [x["case"] for x in r.get("parallel",[])]==["trace","debug","intervals","money"]
            and all(x["status"]!="error" for x in r["rows"]+r["parallel"])
            and "parallel_seconds" in r)


def profile(d,cid,e):
    pattern=f"quick-T{d}-{e}-*.json"
    def read(paths):
        for p in sorted(paths,reverse=True):
            try:
                r=json.loads(p.read_text())
                if valid(r,d,cid,e): return p,r
            except (ValueError,TypeError,KeyError,AttributeError):
                continue
    before=set(OUT.glob(pattern))
    result=read(before) if d==2 and e in ("low","high") else None
    cached=bool(result)
    if not result:
        print(f"Testing T{d} {e}",flush=True)
        subprocess.run([sys.executable,str(Path(q.__file__).resolve()),"--effort",e,"--parallel"],
                       stdout=subprocess.DEVNULL,check=True,timeout=355)
        result=read(set(OUT.glob(pattern))-before)
    g.check(result is not None,f"Incomplete T{d} {e}, see {OUT}")
    path,r=result
    rows=r["rows"]
    secs=sum(x["seconds"] for x in rows)
    passed=q.summary(rows)["strict"]
    return dict(profile=f"T{d}-{e}",strict=passed,hard=q.summary(rows[17:])["strict"],
                seconds=round(secs,3),correct_per_min=round(60*passed/secs,2),
                thinking=r["thinking"],parallel=q.summary(r["parallel"])["strict"],
                parallel_seconds=r["parallel_seconds"],cached=cached,source=str(path),
                misses=[x["case"] for x in rows if x["status"]!="pass"])


def cycle(old,two,three,measure):
    try:
        l.stop(two)
        for depth,cid in [(1,old),(3,three)]:
            print(f"Starting T{depth}",flush=True)
            l.start(cid)
            if depth==3:
                logs=g.cmd("docker","logs",cid,stderr=subprocess.STDOUT)
                g.check("SPARK_LOOP_READY_T3" in logs,"T3 adapter not confirmed")
            g.check(q.identify()==(depth,cid[:12]),"Unexpected active container")
            measure(depth,cid)
            l.stop(cid)
    finally:
        for sig in (signal.SIGINT,signal.SIGHUP,signal.SIGTERM):
            signal.signal(sig,signal.SIG_IGN)
        print("Restoring original T2",flush=True)
        l.stop(three)
        l.stop(old)
        l.start(two)
        g.check(q.identify()==(2,two[:12]),"Check T2 recovery")
        print("T2 READY",flush=True)
        g.cmd("docker","rm",three)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/"lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    endpoint=os.getenv("DOCKER_HOST") or g.cmd("docker","context","inspect","--format","{{.Endpoints.docker.Host}}")
    g.check(endpoint.startswith("unix://") and not os.getenv("DOCKER_CONTEXT"),"Local Docker required")
    old=g.inspect(l.BASE)
    two=g.inspect(l.name(2))
    g.check(q.identify()==(2,two["Id"][:12]) and l.name(3) not in g.names(),"Start with T2 only")
    g.check(two["Config"]["Labels"].get(l.TAG)==old["Id"],"Guard mismatch")
    for item in (old,two):
        host=item["HostConfig"]
        g.check(not host["AutoRemove"] and host["RestartPolicy"]["Name"]!="always","Unsafe restart policy")
    dest=OUT/time.strftime("matrix-%Y%m%d-%H%M%S.json")
    results=[]
    print(dest,flush=True)
    def measure(d,cid):
        for e in EFFORTS:
            row=profile(d,cid,e)
            results.append(row)
            dest.write_text(json.dumps(results,indent=2))
            print(row,flush=True)
    def interrupt(*_): raise KeyboardInterrupt
    for sig in (signal.SIGTERM,signal.SIGHUP): signal.signal(sig,interrupt)
    measure(2,two["Id"])
    with tempfile.TemporaryDirectory() as tmp:
        three=l.create(old,two["Image"],3,endpoint[7:],Path(tmp))
        cycle(old["Id"],two["Id"],three,measure)
    print("Profile    OK/23 Hard/6  Seconds  OK/min  Think  Par/4  Par(s)  Misses")
    for r in sorted(results,key=lambda x:(-x["strict"],x["seconds"])):
        print("{profile:10} {strict:5} {hard:6} {seconds:8.2f} {correct_per_min:7.2f} {thinking!s:>6} {parallel:6} {parallel_seconds:7.2f}".format(**r),",".join(r["misses"]))
    print(dest)

if __name__=="__main__": main()
