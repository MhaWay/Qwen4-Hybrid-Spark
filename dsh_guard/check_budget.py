"""Read-only live check for a bounded T3 answer, no tools."""
import json
import urllib.request
import install_guard as g

def main():
    cfg=g.inspect("qwen4-nvfp4-guard-loop-t3")["Config"]
    args=cfg["Cmd"]
    key=dict(x.split("=",1) for x in cfg["Env"]).get("VLLM_API_KEY")
    if "--api-key" in args:
        key=args[args.index("--api-key")+1]
    headers={"Content-Type":"application/json"}
    if key:
        headers["Authorization"]="Bearer "+key
    for budget in (8,32):
        data=dict(model=g.MODEL, reasoning_effort="low", thinking_token_budget=budget,
                  max_tokens=256,temperature=0,stream=False,
                  messages=[dict(role="user",content="Calculate 137*29+17. Return only the integer.")])
        req=urllib.request.Request(g.BASE+"/v1/chat/completions",json.dumps(data).encode(),headers)
        with g.http.open(req,timeout=120) as r:
            obj=json.load(r)
        choice=obj["choices"][0]
        msg=choice["message"]
        n=(obj.get("usage",{}).get("completion_tokens_details") or {}).get("reasoning_tokens")
        answer=(msg.get("content") or "").strip()
        print("budget",budget,"reasoning_tokens",n,"finish",choice["finish_reason"],"correct",answer=="3990")
        g.check(choice["finish_reason"]=="stop" and answer and "<think>" not in answer and "</think>" not in answer,"No clean final answer")
        if n is None or n<budget:
            print("Budget exhaustion unconfirmed")
        else:
            g.check(n<=budget+4,"Unexpected budget overrun")

if __name__=="__main__":
    main()
