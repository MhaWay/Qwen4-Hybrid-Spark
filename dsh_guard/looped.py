"""Experimental fixed-depth Spark rollout. Run on the Docker host."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import tempfile
import time
import urllib.request
from urllib.parse import quote

import install_guard as g

BASE = g.NEW
TAG = "local.qwen.loop.source"
PLUGIN = "8ae0e7464fd3bec1e6f11b1c65f3a4c4cc277800"
ADAPTER = "bdabe89eb9e7092e92821529d646ede5bf5c368d"
CKPT = "ckpt_best_alesha_v3"
HERE = Path(__file__).resolve().parent
check, cmd = g.check, g.cmd


def patch(src):
    """Reuse the pinned Spark decoder's single-stream DFlash input taps."""
    def edit(old, new):
        nonlocal src
        check(src.count(old) == 1, "Plugin source mismatch: " + old)
        src = src.replace(old, new)

    edit("            ple_toks = ple_input_ids if ple_input_ids is not None else input_ids",
         """            taps = self.aux_hidden_state_layers
            captured = []
            if not self._uses_deferred_hc:
                raise RuntimeError("Spark deferred HC required")
            ple_toks = ple_input_ids if ple_input_ids is not None else input_ids""")
    # Taps refer to physical layer indices. Skip the earlier visits of the core.
    marker = "            hidden_states = m_prev\n            if self._uses_deferred_hc:"
    check(src.count(marker) == 1, "Unexpected coda")
    pre, post = src.split(marker)
    call = "hidden_states, block_output, injection = self.layers[lid]("
    check(pre.count(call) == 2 and post.count(call) == 1, "Unexpected decoder")
    extra = "\n                        aux_hidden_states=captured if lid in taps else None,"
    src = pre.replace(call, call + extra, 1) + marker + post.replace(call, call + extra)
    call = "x, bo, inj = pass_layers[i]("
    edit(call, call + "\n                            aux_hidden_states=captured if p == T - 1 and cs + i in taps else None,")
    edit("                return sample_hidden_states\n",
         """                if not taps or len(captured) != len(taps):
                    raise RuntimeError("Missing or duplicate DFlash taps")
                return sample_hidden_states, captured
""")
    edit("            self.model.load_loop_adapters()",
         """            self.model.load_loop_adapters()
            import os
            cfg = self.model.loop_cfg
            if (not self.model._loop_adapters_loaded or not cfg.ckpt_path
                    or cfg.num_passes != int(os.environ["VLLM_LOOPED_NUM_PASSES"])
                    or (cfg.core_start, cfg.core_end) != (12, 28)):
                raise RuntimeError("Unexpected loop topology or missing adapter")
            print(f"SPARK_LOOP_READY_T{cfg.num_passes}", flush=True)""")
    compile(src, "looped", "exec")
    return src


def patch_registry(src):
    # QSA checks the HF architecture. Keep the native multimodal config
    # and select the plugin implementation only inside our trial processes.
    anchor = '        _register_qwen4_vllm_config_maps()'
    check(src.count(anchor) == 1, "Unexpected plugin registration")
    src = src.replace(anchor, anchor + """
        if os.environ.get("SPARK_LOOP_NATIVE") == "1":
            ModelRegistry.register_model(
                "Qwen4MoeForConditionalGeneration",
                "vllm_looped_qwen38.modeling_looped_qwen4_exp:LoopedQwen4MoeForConditionalGeneration",
            )
""")
    compile(src, "loop_registry", "exec")
    return src


def prepare(tmp, old):
    root = tmp / "source"
    cmd("git", "init", "-q", str(root))
    cmd("git", "-C", str(root), "fetch", "--depth=1",
        "https://github.com/jasontitus/loopedqwen.git", PLUGIN)
    cmd("git", "-C", str(root), "checkout", "--detach", PLUGIN)
    package = root / "vllm_looped_qwen38"
    module = package / "vllm_looped_qwen38/modeling_looped_qwen4_exp.py"
    module.write_text(patch(module.read_text()))
    init = module.with_name("__init__.py")
    init.write_text(patch_registry(init.read_text()))
    for suffix in (".json", ".safetensors"):
        name = CKPT + suffix
        url = f"https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/{ADAPTER}/{name}"
        cmd("curl", "--proto", "=https", "--proto-redir", "=https", "-fsSL",
            "--retry", "3", "-o", str(package / name), url)
    json.loads((package / (CKPT + ".json")).read_text())
    tag = "spark-loop-base:" + old["Image"].split(":")[-1][:16]
    cmd("docker", "tag", old["Image"], tag)
    (package / "Dockerfile.spark").write_text(f"""FROM {tag}
COPY . /opt/spark_loop/
RUN python3 -m pip install --no-deps --no-build-isolation --no-index /opt/spark_loop
RUN python3 -c "from safetensors import safe_open; f=safe_open('/opt/spark_loop/{CKPT}.safetensors',framework='pt'); assert len(f.keys())>0"
""")
    subprocess.run(["docker","build","--iidfile",str(tmp/"image"),"-f",
                    "Dockerfile.spark","."],cwd=package,check=True)
    image = (tmp / "image").read_text().strip()
    cmd("docker","run","--rm","--network=none","--gpus","all","-e","SPARK_LOOP_NATIVE=1","--entrypoint","python3",image,
        "-c","import vllm_looped_qwen38 as p; p.register(); "
        "from vllm_looped_qwen38.modeling_looped_qwen4_exp import LoopedQwen4MoeForConditionalGeneration")
    return image


def payload(old, image, depth):
    cfg = copy.deepcopy(old["Config"])
    args = cfg["Cmd"]
    check(depth in (2,3), "Expected T2/T3")
    check("qwen_guard.QwenGuard" in args, "Expected DSH guard")
    g.guarded_cmd(args, None)
    check(not any(x.split("=")[0] in ("--hf-overrides","--tokenizer-mode") for x in args),
          "Unexpected architecture/tokenizer override")
    args.extend(["--tokenizer-mode","qwen4"])
    if not any(x.startswith("--compilation-config") or x=="--enforce-eager" for x in args):
        args.extend(["--compilation-config",'{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'])
    env = dict(x.split("=",1) for x in cfg["Env"])
    if "VLLM_PLUGINS" in env:
        env["VLLM_PLUGINS"] = (env["VLLM_PLUGINS"] + ",looped_qwen38").strip(",")
    env.update(SPARK_LOOP_NATIVE="1", VLLM_LOOPED_NUM_PASSES=str(depth), VLLM_LOOPED_CONTROL_T1="0",
               VLLM_LOOPED_CKPT=f"/opt/spark_loop/{CKPT}.safetensors",
               VLLM_LOOPED_CD_OMEGA="0.0", VLLM_LOOPED_CD_REF="first")
    cfg["Env"] = [k+"="+v for k,v in env.items()]
    cfg["Labels"] = {**(cfg.get("Labels") or {}), TAG:old["Id"]}
    cfg["Image"] = image
    cfg["Hostname"] = ""
    return dict(cfg, HostConfig=old["HostConfig"])


def measure(prompt, effort, limit):
    body = dict(model=g.MODEL, stream=True, stream_options={"include_usage":True},
                messages=[dict(role="user",content=prompt)], reasoning_effort=effort,
                max_tokens=limit, temperature=0, seed=42)
    req = urllib.request.Request(g.BASE+"/v1/chat/completions",json.dumps(body).encode(),
                                dict(g.auth, **{"Content-Type":"application/json"}))
    start = time.monotonic()
    first = last = usage = finish = None
    reasoning = answer = ""
    with g.http.open(req,timeout=240) as r:
        for line in r:
            if not line.startswith(b"data:"): continue
            if line[5:].strip() == b"[DONE]": break
            event = json.loads(line[5:])
            check("error" not in event,"Stream error")
            usage = event.get("usage") or usage
            for c in event.get("choices",[]):
                delta = c.get("delta",{})
                thought = delta.get("reasoning") or delta.get("reasoning_content") or ""
                content = delta.get("content") or ""
                if thought or content:
                    last = time.monotonic()
                    first = first or last
                reasoning += thought
                answer += content
                finish = c.get("finish_reason") or finish
    check(usage and finish and first,"Incomplete stream")
    n = usage["completion_tokens"]
    details = usage.get("completion_tokens_details") or {}
    return dict(tokens=n, reasoning_tokens=details.get("reasoning_tokens"),
                reasoning_chars=len(reasoning), answer_chars=len(answer), finish=finish,
                seconds=round(time.monotonic()-start,3), ttft=round(first-start,3),
                decode_tps=round((n-1)/(last-first),2) if last>first else None)


def bench():
    prompt = "Generate a Python module with 100 distinct useful string processing functions and docstrings. Output only code."
    measure(prompt,"none",64)
    rows = [measure(prompt,"none",512) for _ in range(3)]
    check(all(r["tokens"]==512 and r["decode_tps"] and not r["reasoning_chars"]
              for r in rows),"Invalid fixed-length benchmark")
    result = dict(samples=rows, median_tps=statistics.median(r["decode_tps"] for r in rows))
    result["planning"] = measure("Schedule five jobs A=3 B=4 C=2 D=5 E=1 on two workers. C after A, D after B, E after C and D. Give a minimum makespan schedule and proof.","high",2048)
    return result


def name(d):
    return BASE+"-loop-t"+str(d)


def stop(cid):
    if g.inspect(cid)["State"]["Running"]:
        cmd("docker","stop","-t","120",cid)


def start(cid):
    if not g.inspect(cid)["State"]["Running"]:
        cmd("docker","start",cid)
    g.wait(cid)


def create(old, image, depth, socket, tmp):
    api = cmd("docker","version","--format","{{.Server.APIVersion}}")
    url = "http://localhost/v"+api+"/containers/create?name="+quote(name(depth))
    result = json.loads(cmd("curl","-sS","--noproxy","*","--unix-socket",socket,
                            "-H","Content-Type: application/json","--data-binary","@-",url,
                            input=json.dumps(payload(old,image,depth))))
    check("Id" in result,result.get("message","Failed to create container"))
    cid = result["Id"]
    try:
        folder = tmp/"qwen_guard"
        folder.mkdir(exist_ok=True)
        guard = (HERE/"qwen_guard.py").read_text()
        marker = "            original=json.loads(raw)"
        check(guard.count(marker)==1,"Guard parsing changed")
        guard = guard.replace(marker,marker+"""
            if isinstance(original,dict):
                depth = DEPTH
                field = original.pop("loop_effort",None)
                passes = original.pop("loop_passes",depth)
                if (type(passes) is not int or passes != depth or
                        (field is not None and field != {2:"medium",3:"high"}[depth])):
                    data = json.dumps({"error":{"message":f"Fixed deployment T{depth}. Change depth via redeploy."}}).encode()
                    await send({"type":"http.response.start","status":400,"headers":[(b"content-type",b"application/json")]})
                    await send({"type":"http.response.body","body":data})
                    return""".replace("DEPTH",str(depth)))
        compile(guard,"qwen_guard","exec")
        (folder/"qwen_guard.py").write_text(guard)
        folder.chmod(0o755)
        (folder/"qwen_guard.py").chmod(0o644)
        cmd("docker","cp",str(folder),cid+":/opt/")
        return cid
    except BaseException:
        cmd("docker","rm",cid)
        raise


def rollout(old, image, socket, tmp, target, compare, report):
    base = old["Id"]
    created = {}
    stats = {}
    active = base
    def save():
        report.write_text(json.dumps(stats,indent=2))
    try:
        order = [3 if target==2 else 2,target] if compare else [target]
        for d in order:
            created[d] = create(old,image,d,socket,tmp)
        print("Measuring guarded T1",flush=True)
        stats["T1"] = bench()
        print("T1 median tok/s",stats["T1"]["median_tps"],flush=True)
        save()
        for d in order:
            key = "T"+str(d)
            print("Starting",key,"allow up to 30 minutes",flush=True)
            stop(active)
            active = created[d]
            try:
                start(active)
                logs = cmd("docker","logs",active,stderr=subprocess.STDOUT)
                check("SPARK_LOOP_READY_"+key in logs,"No confirmed adapter load")
                g.smoke()
                stats[key] = bench()
                ratio = stats[key]["median_tps"]/stats["T1"]["median_tps"]
                stats[key].update(speed_change_pct=round(100*(ratio-1),2),
                                  same_tokens_time_change_pct=round(100*(1/ratio-1),2))
                print(key,stats[key],flush=True)
            except Exception as exc:
                subprocess.run(["docker","logs","--tail","30",active])
                stats[key] = {"failed":type(exc).__name__}
                save()
                if d == target: raise
                print("Optional comparison failed, continuing to target",flush=True)
            save()
        for d,cid in created.items():
            if d != target: cmd("docker","rm",cid)
        print("READY",name(target),"Report",report,flush=True)
        print(json.dumps(stats,indent=2))
    except BaseException:
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,signal.SIG_IGN)
        for cid in created.values():
            subprocess.run(["docker","rm","-f",cid])
        start(base)
        print("Restored guarded T1",flush=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target",type=int,choices=[2,3],default=2)
    parser.add_argument("--compare",action="store_true",help="also measure other depth first")
    parser.add_argument("--rollback",action="store_true")
    parser.add_argument("--prepare-only",action="store_true")
    args = parser.parse_args()
    state = Path.home()/".local/state/qwen-loop"
    state.mkdir(mode=0o700,parents=True,exist_ok=True)
    lock = (state/"lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    endpoint = os.environ.get("DOCKER_HOST") or cmd("docker","context","inspect","--format","{{.Endpoints.docker.Host}}")
    check(endpoint.startswith("unix://") and not os.getenv("DOCKER_CONTEXT"),"Local Unix Docker context required")
    old = g.inspect(BASE)
    cfg = old["Config"]
    env = dict(x.split("=",1) for x in cfg["Env"])
    key = env.get("VLLM_API_KEY")
    if "--api-key" in cfg["Cmd"]: key = cfg["Cmd"][cfg["Cmd"].index("--api-key")+1]
    if key: g.auth["Authorization"]="Bearer "+key
    existing = [g.inspect(name(d)) for d in (2,3) if name(d) in g.names()]
    for item in existing:
        check(item["Config"]["Labels"].get(TAG)==old["Id"],"Foreign container, refusing")
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    def restore():
        try:
            for item in existing: stop(item["Id"])
            start(old["Id"])
        except BaseException:
            for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
                signal.signal(sig,signal.SIG_IGN)
            for item in existing: stop(item["Id"])
            start(old["Id"])
            raise
        for item in existing: cmd("docker","rm",item["Id"])
    if args.rollback:
        restore()
        print("READY",BASE)
        return
    check(all(m["Type"]=="bind" for m in old["Mounts"]),"Unexpected volumes")
    check(g.MODEL in cfg["Cmd"] and any("RadixArk/Qwen4-35B-A3B-NVFP4" in arg for arg in cfg["Cmd"]),
          "Expected guarded RadixArk NVFP4 serving")
    host = old["HostConfig"]
    check(host["RestartPolicy"]["Name"]!="always" and not host["AutoRemove"],"Unsafe restart policy")
    check("8000/tcp" in host["PortBindings"] and host["NetworkMode"] in ("bridge","default"),"Unexpected network")
    check(old["State"]["Running"] or any(x["State"]["Running"] for x in existing),"No active guarded server")
    check(g.ready(),"Current service unavailable")
    payload(old,"test",args.target)
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        image = prepare(tmp,old)
        if args.prepare_only: return
        if existing: restore()
        check(g.inspect(BASE)["Id"]==old["Id"] and g.inspect(BASE)["State"]["Running"],"Guard changed")
        g.smoke()
        report = state/time.strftime("bench-%Y%m%d-%H%M%S.json")
        print("Report",report,flush=True)
        rollout(old,image,endpoint[7:],tmp,args.target,args.compare,report)


if __name__=="__main__":
    main()
