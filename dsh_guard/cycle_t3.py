"""Opt-in T3 rollout. Preflight the actual patched Triton kernel before stopping T3."""
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
import looped as l
import check_budget

DEST = "/usr/local/lib/python3.14/dist-packages/vllm/v1/worker/gpu/sample/thinking_budget.py"
OLD = """    if num_reasoning_tokens < budget:
        return
"""
NEW = """    if num_reasoning_tokens < budget:
        # Only a single-token close can be forced without extra per-request state.
        if END_LEN != 1:
            return
        if NATURAL_END_LEN != 1:
            return
        if local_pos != 0:
            return
        if num_reasoning_tokens < 64:
            return
        if tl.load(reasoning_end_token_ids_ptr) != tl.load(natural_reasoning_end_token_ids_ptr):
            return
        # The suffix is entirely committed. Probe periods 8..256 in parallel.
        tail = all_token_ids_ptr + req_state_idx * all_token_ids_stride + total_len - 1
        periods = tl.arange(0, 256) + 1
        valid = (periods >= 8) & (4 * periods <= num_reasoning_tokens)
        for offset in tl.static_range(0, 4):
            expected_id = tl.load(tail - offset)
            valid = valid & (tl.load(tail - periods - offset, mask=valid, other=-1) == expected_id)
        candidate = tl.min(tl.where(valid, periods, 257), axis=0)
        if candidate > 256:
            return
        # Verify all four copies, never force on an anchor match alone.
        pos = tl.arange(0, 256)
        active = pos < candidate
        anchor = tl.load(tail - pos, mask=active, other=-1)
        mismatch = tl.full((256,), 0, tl.int32)
        for copy_idx in tl.static_range(1, 4):
            prior = tl.load(tail - pos - candidate * copy_idx, mask=active, other=-1)
            mismatch = mismatch | (prior != anchor).to(tl.int32)
        if tl.max(mismatch, axis=0) != 0:
            return
"""
TEST = """
if __name__ == "__main__":
    def ids(values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)
    for period in (8, 41, 128, 256):
        block = list(range(10, 10+period))
        repeated = block * max(4,64//period)
        changed = repeated.copy()
        changed[-period-7] = 900
        for seq, start, end, budget, expected in [
            (repeated,0,-1,4096,True), (changed,0,-1,4096,False),
            (repeated,-1,-1,4096,False), (repeated,0,1,4096,False),
            (changed,0,-1,16,True), (repeated,len(repeated)-4,-1,4096,False)]:
            tokens=ids([[1]+seq])
            scores=torch.zeros((8,1024),device="cuda")
            _thinking_budget_kernel[(8,)](scores,1024,ids([0]*8),ids([budget]),
                tokens,tokens.stride(0),ids([tokens.shape[1]]),ids([33]*8),
                ids(list(range(8))),ids([start]),ids([end]),ids([1]),ids([2]),ids([2]),
                START_LEN=1,NATURAL_END_LEN=1,END_LEN=1)
            wanted=[expected]+[budget==16]*7
            if (scores[:,2]>1e8).tolist()!=wanted:
                raise RuntimeError("Unexpected cycle mask "+str((period,start,end,budget)))
    print("GPU cycle preflight PASS")
"""

def patch(source):
    l.check(source.count(OLD)==1 and source.count("def _thinking_budget_kernel(")==1
            and "force_token_id = tl.load(reasoning_end_token_ids_ptr + end_prefix_len)" in source,
            "Unrecognized thinking budget kernel")
    code=source.replace(OLD, NEW)
    compile(code+TEST,DEST,"exec")
    return code

def main():
    l.check(len(sys.argv)==1,"Run cycle_t3.py without arguments")
    cid=l.g.inspect(l.name(3))["Id"]
    source=subprocess.check_output(["docker","exec",cid,"cat",DEST],text=True)
    if source.count(NEW)==1:
        source=source.replace(NEW,OLD)
    code=patch(source)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"thinking_budget.py"
        path.write_text(code+TEST)
        path.chmod(0o644)
        test="/tmp/qwen_cycle_"+uuid.uuid4().hex+".py"
        l.cmd("docker","cp",str(path),cid+":"+test)
        try:
            subprocess.run(["docker","exec",cid,"python3",test],check=True,timeout=240)
        finally:
            l.cmd("docker","exec",cid,"rm","-f",test)
        path.write_text(code)
        create=l.create
        def patched_create(*args):
            target=create(*args)
            try:
                original=Path(tmp)/"original.py"
                l.cmd("docker","cp",target+":"+DEST,str(original))
                l.check(original.read_text()==source,"Target vLLM differs from preflight")
                l.cmd("docker","cp",str(path),target+":"+DEST)
                return target
            except BaseException:
                l.cmd("docker","rm",target)
                raise
        l.create=patched_create
        sys.argv.extend(["--target","3"])
        l.main()
        check_budget.main()

if __name__=="__main__":
    main()
