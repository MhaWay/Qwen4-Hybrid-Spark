import asyncio
import json
import unittest
from qwen_guard import configure, Watch, QwenGuard
from install_guard import guarded_cmd

class Settings(unittest.TestCase):
    def test_efforts(self):
        for level,expected,budget in [('off','none',None),('none','none',None),('minimal','low',4096),('low','low',4096),('medium','high',32768),('high','high',32768),('xhigh','xhigh',65536),('max','xhigh',65536)]:
            r=configure(dict(reasoning_effort=level))
            self.assertEqual((r['reasoning_effort'],r.get('thinking_token_budget')),(expected,budget))
    def test_template_flag_matches_mapped_effort(self):
        for body,retry,expected in [
            ({},False,False),
            (dict(reasoning_effort='off'),False,False),
            (dict(reasoning_effort='none',chat_template_kwargs=dict(enable_thinking=True)),False,False),
            (dict(reasoning_effort='high',enable_thinking=False),False,True),
            (dict(reasoning_effort='low'),False,True),
            (dict(reasoning_effort='high'),False,True),
            (dict(reasoning_effort='xhigh'),False,True),
            (dict(reasoning_effort='high',chat_template_kwargs=dict(enable_thinking=True)),True,False),
        ]:
            with self.subTest(body=body,retry=retry):
                out=configure(body,retry)
                self.assertIs(out['chat_template_kwargs']['enable_thinking'],expected)
                self.assertEqual(out['reasoning_effort']=='none',not expected)
                self.assertNotIn('enable_thinking',out)
                if not expected:
                    self.assertNotIn('thinking_token_budget',out)

    def test_xhigh_limits(self):
        for limit,expected in [(65536,49152),(131072,65536)]:
            r=configure(dict(reasoning_effort='xhigh',max_completion_tokens=limit))
            self.assertEqual(r['thinking_token_budget'],expected)
        self.assertEqual(configure(dict(reasoning_effort='high',thinking_token_budget=2048))['thinking_token_budget'],2048)

    def test_nested_high(self):
        for req in [dict(reasoning=dict(effort='high')),dict(reasoning_effort='high')]:
            out=configure(dict(req,chat_template_kwargs=dict(enable_thinking=False)))
            self.assertEqual(out['reasoning_effort'],'high')
            self.assertTrue(out['chat_template_kwargs']['enable_thinking'])
            self.assertEqual(out['thinking_token_budget'],32768)
            self.assertNotIn('reasoning',out)

    def test_stream_counts(self):
        w=Watch(False)
        for key in ('reasoning','reasoning_content'):
            w.feed(dict(choices=[dict(delta={key:'abc'})]))
        self.assertEqual(w.reason_chars,6)

    def test_dsh(self):
        self.assertEqual(configure({})['reasoning_effort'],'none')
        self.assertEqual(configure({'thinking':{'type':'disabled'}})['reasoning_effort'],'none')
        self.assertEqual(configure({'chat_template_kwargs':{'enable_thinking':False}})['reasoning_effort'],'none')
        self.assertEqual(configure({'chat_template_kwargs':{'reasoning_effort':'xhigh'}})['reasoning_effort'],'xhigh')
    def test_defaults(self):
        self.assertEqual(configure({})['presence_penalty'],1.5)
        r=configure({'temperature':0,'presence_penalty':0,'reasoning_effort':'low','max_tokens':128})
        self.assertEqual((r['temperature'],r['presence_penalty'],r['thinking_token_budget']),(0,0,96))
    def test_split_tag(self):
        w=Watch(True)
        for part in ('abc</','thi','nk>'):
            r=w.feed({'choices':[{'delta':{'content':part}}]})
        self.assertTrue(r)
    def test_loops(self):
        for phrase in ('I should finish. Stop overthinking. I need to answer now. I should finalize. Let me finish.','Sto pensando troppo. Ora devo rispondere. Devo finire. Ora devo rispondere. Devo finire.'):
            watch=Watch(False)
            self.assertIsNone(watch.feed({'choices':[{'message':{'reasoning':phrase}}]}))
            self.assertTrue(watch.loop_seen)
    def test_depth(self):
        s=dict(method='dflash',model='RadixArk/Qwen4-35B-A3B-Dflash2',kv_cache_dtype='bfloat16',num_speculative_tokens=3)
        args=['--speculative-config',json.dumps(s),'--kv-cache-dtype','nvfp4','--block-size','2304','--reasoning-effort-map','{"none":"off"}']
        self.assertEqual(guarded_cmd(args,None)[:-2],args)
        s['num_speculative_tokens']=7
        self.assertEqual(json.loads(guarded_cmd(args,7)[1]),s)
    def test_tool_args(self):
        self.assertIsNone(Watch(True).feed({'choices':[{'delta':{'tool_calls':[{'arguments':'</think>'}]}}]}))

class Streams(unittest.IsolatedAsyncioTestCase):
    async def simulate(self,outputs,stream=True,effort="none"):
        calls=[]
        result=[]
        async def receive(): return dict(type='http.request',body=json.dumps(dict(model="qwen4-35b",reasoning_effort=effort)).encode())
        async def send(e):result.append(e)
        async def app(scope,receive,send):
            seq=outputs[len(calls)]
            calls.append(json.loads((await receive())['body']))
            await send(dict(type='http.response.start',status=200,headers=[(b'content-type',b'text/event-stream' if stream else b'application/json')]))
            for msg in seq:
                data=json.dumps({'choices':[{'delta' if stream else 'message':msg}]}).encode()
                if stream:
                    for part in (b'data: '+data[:4],data[4:]+b'\n\n'):
                        await send(dict(type='http.response.body',body=part,more_body=True))
                else: await send(dict(type='http.response.body',body=data))
            if stream: await send(dict(type='http.response.body',body=b'data: [DONE]\n\n'))
        await QwenGuard(app)(dict(type='http',method='POST',path='/v1/chat/completions',headers=[]),receive,send)
        self.assertEqual(sum(e['type']=='http.response.start' for e in result),1)
        return calls,result[0]['status'],b''.join(e.get('body',b'') for e in result)
    async def test_cycles(self):
        import random,string
        rng=random.Random(42)
        for size in (181,418,1024):
            block="".join(rng.choices(string.ascii_letters,k=size))
            seq="intro"+block*4
            parts=[{"reasoning":seq[i:i+7]} for i in range(0,len(seq),7)]
            parts.append({"reasoning":"!"*64})
            with self.assertLogs("uvicorn.error",level="WARNING") as logs:
                calls,status,out=await self.simulate([parts+[{"content":"OK"}]],effort="low")
            self.assertEqual(len(calls),1)
            self.assertEqual(status,200)
            self.assertIn(b"OK",out)
            self.assertNotIn(b"generation_error",out)
            self.assertEqual(sum("continue_to_budget" in line for line in logs.output),1)

    async def test_cycle_to_tool(self):
        calls,status,out=await self.simulate([[{"reasoning":"abcde"*100},{"tool_calls":[{"id":"call_one"}]}]],effort="low")
        self.assertEqual((len(calls),status,out.count(b"call_one")),(1,200,1))

    async def test_paragraphs(self):
        lines=["I should consider the next step before choosing option "+k for k in "ABC"]
        w=Watch(False)
        text="".join(lines[i]+"\n\n" for i in [0,1,2,1,0,2,1,0])
        self.assertIsNone(w.feed({"choices":[{"message":{"reasoning":text}}]}))
        self.assertTrue(w.loop_seen)
        w=Watch(False)
        for i in range(100):
            self.assertIsNone(w.feed({"choices":[{"delta":{"reasoning":lines[0]+str(i)+"\n\n"}}]}))

        self.assertFalse(w.loop_seen)

    async def test_reasoning_delivery(self):
        seq=[{"reasoning":"normal thought " + str(i)} for i in range(120)]
        calls,status,out=await self.simulate([seq+[{"content":"OK"}]],effort="low")
        self.assertEqual(out.count(b"normal thought"),120)
        self.assertEqual(len(calls),1)

    async def test_retry(self):
        for stream in (True,False):
            calls,status,out=await self.simulate([[{'content':'</think>'}],[{'content':'OK'}]],stream)
            self.assertEqual((len(calls),status),(2,200))
            self.assertNotIn(b'think>',out)
    async def test_stop(self):
        calls,status,out=await self.simulate([[{'content':'<think>'}]]*2)
        self.assertEqual((len(calls),status),(2,502))
    async def test_after_delivery(self):
        calls,status,out=await self.simulate([[{'content':'a'*80},{'content':'</think>'}]])
        self.assertEqual(len(calls),1)
        self.assertIn(b'generation_error',out)
    async def test_tool_once(self):
        calls,status,out=await self.simulate([[{'tool_calls':[{'id':'123'}]},{'content':'</think>'}]])
        self.assertEqual(len(calls),1)
        self.assertEqual(out.count(b'123'),1)

class Migration(unittest.TestCase):
    def test_simulated_rollout(self):
        import install_guard as g
        from unittest.mock import patch
        import copy
        oldspec=json.dumps(dict(method='dflash',model='RadixArk/Qwen4-35B-A3B-Dflash2',kv_cache_dtype='bfloat16',num_speculative_tokens=3))
        args=['serve','RadixArk/Qwen4-35B-A3B-NVFP4','--served-model-name',g.MODEL,
              '--speculative-config',oldspec,'--kv-cache-dtype','nvfp4','--block-size','2304','--reasoning-effort-map','{"none":"off"}']
        orig=dict(Id='old',Image='image',Config=dict(Cmd=args,Entrypoint=['vllm'],User='',WorkingDir='/',Env=['VLLM_USE_RUST_FRONTEND=1']),
                  HostConfig=dict(AutoRemove=False,NetworkMode='bridge',PortBindings={'8000/tcp':[{'HostPort':'8000'}]},Binds=[],ShmSize=4,DeviceRequests=[],RestartPolicy=dict(Name='unless-stopped')),Mounts=[],State={'Running':True})
        for failure in (False,True):
            actions=[]
            candidate={}
            def command(*a,**kw):
                actions.append(a)
                if a[0]=='curl':
                    cfg=json.loads(kw['input'])
                    candidate.update(HostConfig=cfg.pop('HostConfig'),Config=cfg)
                    return '{"Id":"new"}'
                return 'unix:///var/run/docker.sock'
            def status(name):
                return copy.deepcopy(orig if name==g.OLD else candidate)
            with patch.object(g,'cmd',command),patch.object(g,'inspect',status),patch.object(g,'ready',return_value=True),patch.object(g,'wait'),patch.object(g.subprocess,'run'),patch.object(g.sys,'argv',['install','--apply-k7']),patch.object(g,'smoke',side_effect=RuntimeError('smoke') if failure else None):
                if failure:
                    with self.assertRaisesRegex(RuntimeError,'smoke'): g.main()
                else: g.main()
                self.assertEqual(('docker','start','old') in actions,failure)
                self.assertNotIn(('docker','rm','-f','old'),actions)
                self.assertEqual(candidate['HostConfig'],orig['HostConfig'])

