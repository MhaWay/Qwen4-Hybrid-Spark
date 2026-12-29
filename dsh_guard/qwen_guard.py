"""Opt-in DSH profile for the RadixArk vLLM chat endpoint."""
import asyncio
import time
from collections import Counter
import json
import re
import logging
from contextlib import suppress

LOG = logging.getLogger("uvicorn.error")
LEVELS = {"off":"none","none":"none","minimal":"low","low":"low",
          "medium":"high","high":"high","xhigh":"xhigh","max":"xhigh"}
BUDGET = {"low":4096,"high":32768,"xhigh":65536}
META = re.compile(
    r"\b(?:i (?:need to|should|must|have to|will)|let me|time to|i'm|i am|"
    r"stop|enough|devo|ora|basta|sto|bisogna)\b[^.!?\n]{0,50}?"
    r"(?:overthink|stop thinking|finish|finaliz|answer now|respond now|"
    r"give the final|thinking too|final answer|rispond|finir|conclud|"
    r"pensando troppo|smettere di pensare)",re.I)
TAG = re.compile(r"</?think\s*>",re.I)
LEAD = re.compile(r"^\s*(?:analysis:|we need to (?:answer|respond)|the user (?:just |is asking|wants me)|l.utente (?:ha chiesto|vuole che))",re.I)

def configure(body, retry=False):
    data = dict(body)
    kw = dict(data.get("chat_template_kwargs") or {})
    thinking = data.pop("thinking", None)
    if isinstance(thinking,dict):
        thinking = thinking.get("type")
    enabled = kw.pop("enable_thinking",data.pop("enable_thinking",thinking))
    nested = data.get("reasoning")
    effort = nested.get("effort") if isinstance(nested,dict) else None
    if effort:
        data.pop("reasoning")
    template = kw.pop("reasoning_effort",None)
    raw = data.get("reasoning_effort") or effort or template
    if not raw and enabled in (False,"disabled","off"):
        raw = "off"
    if not raw:
        raw = "high" if enabled in (True,"enabled","on") else "off"
    level = LEVELS.get(raw)
    if not level:
        raise ValueError("unsupported reasoning effort")
    if retry:
        level = "none"
        data.pop("seed",None)
        data.pop("request_id",None)
    off = level == "none"
    data["reasoning_effort"] = level
    # Keep template defaults consistent with the server map (none -> off), including retries.
    kw["enable_thinking"] = not off
    if off:
        kw["preserve_thinking"] = False
        data.pop("thinking_token_budget",None)
        data["bad_words"] = list(dict.fromkeys((data.get("bad_words") or [])+["<think>","</think>"]))
    else:
        cap = BUDGET[level]
        limit = data.get("max_completion_tokens") or data.get("max_tokens")
        if isinstance(limit,int) and limit>1:
            cap=min(cap,max(1,limit*3//4))
        requested=data.get("thinking_token_budget")
        data["thinking_token_budget"]=min(cap,requested) if isinstance(requested,int) else cap
    if kw:
        data["chat_template_kwargs"]=kw
    else:
        data.pop("chat_template_kwargs",None)
    defaults=dict(temperature=0.8 if off else 1.0,top_p=0.90 if off else 0.95,
                  top_k=20,repetition_penalty=1.0,min_p=0.05,presence_penalty=1.5 if off else 1.2)
    for k,v in defaults.items():
        if retry or data.get(k) is None:
            data[k]=v
    return data

def looping(text):
    # Four exact cycles, including cycles spanning multiple paragraphs.
    if re.search(r"(.{30,180}?)\1{3}", text[-900:], re.S):
        return True
    # Long cycles: use a repeated anchor, then verify every character.
    for i in range(0, len(text)-3*181, 32):
        anchor=text[i:i+24]
        j=text.find(anchor,i+181,i+1048)
        while j>=0 and i+3*(j-i)<=len(text):
            period=j-i
            block=text[i:j]
            if text[j:i+3*period]==block*2:
                for start in range(max(0,i-31),i+1):
                    if text[start:start+4*period]==text[start:start+period]*4:
                        return True
            j=text.find(anchor,j+1,i+1048)
    # Count completed paragraphs only. Ignore short labels and lists.
    parts=[p.strip().casefold() for p in re.split(r"\n\s*\n",text)[:-1]][-10:]
    counts=Counter(p for p in parts if len(p)>=45)
    repeated=sum(len(p)*n for p,n in counts.items() if n>=2)
    return (len(parts)>=7 and max(counts.values(),default=0)>=3
            and repeated>=400 and repeated>=0.85*sum(map(len,parts)))


class Watch:
    def __init__(self, off):
        self.off=off
        self.content=self.reason=""
        self.tool=False
        self.checked=0
        self.reason_chars=0
        self.lead=True
        self.history=""
        self.scanned=0

    def feed(self,obj):
        for choice in obj.get("choices",[]):
            part=choice.get("delta") or choice.get("message") or {}
            if part.get("tool_calls") or part.get("function_call"):
                self.tool=True
            content=part.get("content") or ""
            reason=part.get("reasoning") or part.get("reasoning_content") or ""
            if not isinstance(content,str) or not isinstance(reason,str):
                continue
            self.reason_chars+=len(reason)
            if self.off and (reason or TAG.search(self.content[-12:]+content)):
                return "reasoning leak"
            if self.off and self.lead and LEAD.search(self.content+content):
                return "analysis prefix"
            self.content=(self.content+content)[-1200:]
            if len(self.content)>96:
                self.lead=False
            self.reason=(self.reason+reason)[-1200:]
            self.history=(self.history+reason)[-4352:]
            self.checked+=len(content)+len(reason)
            if self.checked>=64 or choice.get("finish_reason") or "message" in choice:
                self.checked=0
                for buf in (reason if len(reason)>1200 else self.reason,content if len(content)>1200 else self.content):
                    if len(META.findall(buf))>=5:
                        return "repeated self-instructions"
                if self.scanned!=self.reason_chars:
                    self.scanned=self.reason_chars
                    if looping(self.history):
                        return "repeated reasoning"
        return None

class QwenGuard:
    def __init__(self,app):
        self.app=app

    async def __call__(self,scope,receive,send):
        if (scope["type"]!="http" or scope["method"]!="POST"
                or scope["path"]!="/v1/chat/completions"):
            return await self.app(scope,receive,send)
        raw=bytearray()
        while True:
            msg=await receive()
            if msg["type"]=="http.disconnect":
                return
            raw.extend(msg.get("body",b""))
            if not msg.get("more_body"): break
        try:
            original=json.loads(raw)
        except (ValueError,TypeError):
            original=None
        async def attempt(body,watch):
            child=dict(scope)
            child["state"]=dict(scope.get("state",{}))
            child["headers"]=[(k,v) for k,v in scope["headers"] if k.lower() not in
                              (b"content-length",b"transfer-encoding",b"accept-encoding")]
            child["headers"].append((b"content-length",str(len(body)).encode()))
            first=True
            async def replay():
                nonlocal first
                if first:
                    first=False
                    return {"type":"http.request","body":body,"more_body":False}
                return await receive()
            if watch is None:
                await self.app(child,replay,send)
                return None
            queue=asyncio.Queue(4)
            async def produce():
                try:
                    await self.app(child,replay,queue.put)
                except Exception as exc:
                    await queue.put(exc)
                await queue.put(None)
            task=asyncio.create_task(produce())
            pending=[]
            pending_bytes=0
            started=time.monotonic()
            sent=False
            inspect=False
            stream=False
            buf=b""
            try:
                while True:
                    event=await queue.get()
                    if isinstance(event,Exception): raise event
                    if event is None:
                        for e in pending: await send(e)
                        return None
                    failure=None
                    if event["type"]=="http.response.start":
                        headers=dict(event["headers"])
                        mime=headers.get(b"content-type",b"")
                        stream=b"text/event-stream" in mime
                        inspect=event["status"]==200 and (stream or b"application/json" in mime)
                        event=dict(event,headers=list(event["headers"])+[(b"x-qwen-guard",b"1")])
                    elif inspect and event["type"]=="http.response.body":
                        buf+=event.get("body",b"")
                        frames=[]
                        if stream:
                            *lines,buf=buf.split(b"\n")
                            frames=[l[5:].strip() for l in lines if l.startswith(b"data:")]
                        elif not event.get("more_body"):
                            frames=[buf]
                        for frame in frames:
                            if frame and frame!=b"[DONE]":
                                failure=watch.feed(json.loads(frame))
                                if failure: break
                    if failure:
                        return failure,sent,watch.tool
                    pending.append(event)
                    pending_bytes+=len(event.get("body",b""))
                    if (not inspect or sent or watch.tool or len(watch.content)>=64
                            or (watch.off and len(pending)>64)
                            or (not watch.off and bool(watch.content))
                            or pending_bytes>=2**21 or len(pending)>=8192
                            or time.monotonic()-started>=45
                            or (event["type"]=="http.response.body" and not event.get("more_body"))):
                        for e in pending: await send(e)
                        pending.clear()
                        sent=True
            finally:
                task.cancel()
                with suppress(asyncio.CancelledError): await task

        if not isinstance(original,dict) or original.get("n",1)!=1:
            return await attempt(bytes(raw),None)
        for retry in (False,True):
            try:
                data=configure(original,retry)
            except (TypeError,ValueError):
                return await attempt(bytes(raw),None)
            watch=Watch(data["reasoning_effort"]=="none")
            source=next((k for k in ("reasoning_effort","reasoning","chat_template_kwargs","thinking","enable_thinking") if k in original),"default")
            LOG.info("Qwen guard: source=%s effective=%s budget=%s retry=%s",source,data["reasoning_effort"],data.get("thinking_token_budget",0),retry)
            status=await attempt(json.dumps(data).encode(),watch)
            LOG.info("Qwen guard: effective=%s reasoning_chars=%d retry=%s",data["reasoning_effort"],watch.reason_chars,retry)
            if not status: return
            why,sent,tool=status
            LOG.warning("Qwen guard: %s retry=%s sent=%s tool=%s",why,retry,sent,tool)
            if not (sent or tool or retry):
                continue
            error=json.dumps({"error":{"message":"Qwen guard: "+why,"type":"generation_error","code":502}}).encode()
            if sent:
                error=b"data: "+error+b"\n\ndata: [DONE]\n\n"
            else:
                await send({"type":"http.response.start","status":502,"headers":[(b"content-type",b"application/json")]})
            await send({"type":"http.response.body","body":error})
            return

