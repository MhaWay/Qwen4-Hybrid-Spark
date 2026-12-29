"""Add ffmpeg to the standalone Spark Zonos server. No weight downloads."""
import io
import json
import re
import subprocess
import tempfile
import time
import urllib.request
import uuid
import wave
from pathlib import Path

import skyrim_clone as s
import zonos_ab as z

docker = s.docker
NAME = s.NAME
RUN = uuid.uuid4().hex[:10]


def check(cid, port, clip):
    z.URL = f"http://127.0.0.1:{port}/v2/"
    z.HTTP.addheaders = [("X-TTS-Session-ID", "oi")]
    docker("exec", cid, "ffmpeg", "-version")
    for _ in range(90):
        try:
            with z.HTTP.open(z.URL + "capabilities", timeout=2) as r:
                caps = json.load(r)
            break
        except OSError:
            if docker("inspect", "-f", "{{.State.Running}}", cid) != "true":
                raise
            time.sleep(1)
    else:
        raise TimeoutError("Zonos startup")
    if "it" not in caps["text_norm_languages"] or not caps["speaker_embedding_cache"]:
        raise RuntimeError("Missing Italian normalization or embedding cache")
    payload = dict(label="Veronica-IT", speaker_audio_name="voce-IT.wav",
                   speaker_audio_base64=z.b64(clip))
    req = urllib.request.Request(z.URL + "speakers", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    with z.HTTP.open(req, timeout=90) as r:
        sid = json.load(r)["id"]
    params = dict(speaker_mode="embedding", speaker_embedding_id=sid, speaker_cfg_scale=1.0)
    wav, stats = z.synth("Ciao, sono Veronica. Come posso aiutarti oggi?", params, 42, "it")
    with wave.open(io.BytesIO(wav)) as f:
        pcm = f.readframes(f.getnframes())
        if f.getframerate() != 44100 or stats["audio_s"] < 1 or not any(pcm):
            raise RuntimeError("Invalid Italian test audio")
    print(cid[:12], stats, flush=True)
    return sid, wav


def create(info, image, socket, api):
    cfg = info["Config"].copy()
    cfg.update(Image=image, HostConfig=info["HostConfig"])
    result = subprocess.check_output(["curl", "--unix-socket", socket, "-sS",
        "-H", "Content-Type: application/json", "--data-binary", "@-",
        f"http://localhost/v{api}/containers/create?name={NAME}"], input=json.dumps(cfg).encode())
    data = json.loads(result)
    if not data.get("Id"):
        raise RuntimeError(data.get("message", "Docker create failed"))
    return data["Id"]


def main():
    info = json.loads(docker("inspect", NAME))[0]
    old = info["Id"]
    host = info["HostConfig"]
    cmd = info["Config"]["Cmd"]
    if not info["State"]["Running"] or not cmd or cmd[0] != "/app/zonos3-server":
        raise RuntimeError("Unexpected Zonos service")
    if host["AutoRemove"] or host["NetworkMode"] not in ("bridge", "default") or any(
            m["Type"] == "volume" for m in info["Mounts"]):
        raise RuntimeError("Custom network, volumes or auto-remove require manual review")
    if any(k.startswith("com.docker.compose.") for k in info["Config"].get("Labels") or {}):
        raise RuntimeError("Compose-managed service: update the compose definition instead")
    if docker("port", old, "8090/tcp").splitlines()[0].split(":")[-1] != "8090":
        raise RuntimeError("Unexpected port")
    socket = "/var/run/docker.sock"
    api = docker("version", "-f", "{{.Server.APIVersion}}")
    if subprocess.check_output(["curl","-fsS","--unix-socket",socket,
            "http://localhost/containers/"+old+"/json"]) == b"":
        raise RuntimeError("Wrong Docker socket")
    src = HOME / "zonos-cloning-test/voce-IT.wav"
    if not src.is_file():
        src = HOME / "Desktop/qwen-tts-skyrimnet/voce-IT.wav"
    if not src.is_file():
        raise FileNotFoundError(src)
    if subprocess.run(["docker","exec",old,"ffmpeg","-version"],capture_output=True).returncode == 0:
        print("FFmpeg già presente. Nessun cambio.")
        return
    base = "local-zonos-base:" + info["Image"].split(":")[1][:16]
    docker("tag", info["Image"], base)
    user = info["Config"]["User"] or "0"
    if not re.fullmatch(r"[a-zA-Z0-9_.:-]+", user):
        raise ValueError(user)
    image = "local-zonos-oi:" + RUN
    recipe = f"""FROM {base}
USER 0
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/* && ffmpeg -version
USER {user}
"""
    subprocess.run(["docker","build","-t",image,"-"],input=recipe,text=True,check=True)
    s.IMAGE = image
    with tempfile.TemporaryDirectory() as tmp:
        clip = s.prepare(src, Path(tmp))
    probe = docker("run","-d","--gpus","all","-p","127.0.0.1::8090",image,*cmd)
    try:
        check(probe, docker("port",probe,"8090/tcp").split(":")[-1], clip)
    finally:
        docker("rm","-f",probe)
    out = HOME / (".local/state/oi-zonos/" + RUN)
    out.mkdir(mode=0o700,parents=True)
    backup = NAME + "-before-" + RUN
    print("Backup:", backup, flush=True)
    if docker("inspect","-f","{{.Id}}",NAME) != old:
        raise RuntimeError("Container changed")
    policy = host["RestartPolicy"]["Name"] or "no"
    if policy == "on-failure" and host["RestartPolicy"]["MaximumRetryCount"]:
        policy += ":" + str(host["RestartPolicy"]["MaximumRetryCount"])
    new = None
    try:
        docker("update","--restart=no",old)
        docker("stop","-t","30",old)
        docker("rename",old,backup)
        new = create(info,image,socket,api)
        docker("start",new)
        sid, wav = check(new,8090,clip)
        (out/"veronica.wav").write_bytes(wav)
        (out/"session.json").write_text(json.dumps(dict(session="oi",speaker_embedding_id=sid)))
    except BaseException:
        if new:
            docker("rm","-f",new)
        if docker("inspect","-f","{{.Name}}",old) != "/"+NAME:
            docker("rename",old,NAME)
        docker("update","--restart="+policy,old)
        docker("start",old)
        print("Ripristinato il container precedente")
        raise
    print("READY",NAME,"8090 session=oi",sid,out)


HOME = Path.home()
if __name__ == "__main__":
    main()
