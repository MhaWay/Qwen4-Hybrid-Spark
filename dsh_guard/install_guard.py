"""Install a separate guarded Qwen container. No image builds or weight changes."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request
import urllib.error
from urllib.parse import quote

OLD='qwen4-nvfp4'
NEW=OLD+'-guard'
BASE='http://127.0.0.1:8000'
MODEL='qwen4-35b'
http=urllib.request.build_opener(urllib.request.ProxyHandler({}))
auth={}

def check(ok,why):
    if not ok: raise RuntimeError(why)

def cmd(*args,**kw):
    return subprocess.check_output(args,text=True,**kw).strip()

def inspect(name):
    return json.loads(cmd('docker','container','inspect',name))[0]

def names():
    return cmd('docker','ps','-a','--format','{{.Names}}').splitlines()

def ready():
    try:
        req=urllib.request.Request(BASE+'/v1/models',headers=auth)
        with http.open(req,timeout=4) as r:
            return any(m['id']==MODEL for m in json.load(r)['data'])
    except (OSError,ValueError,KeyError): return False

def wait(name):
    end=time.monotonic()+1800
    while time.monotonic()<end:
        check(inspect(name)['State']['Running'],name+' exited')
        if ready(): return
        time.sleep(5)
    raise RuntimeError('Model readiness timeout')

def smoke():
    for effort in ('off','low','none'):
        data=dict(model=MODEL,reasoning_effort=effort,stream=effort=='off',
                  messages=[dict(role='user',content='Reply with the single word OK.')],
                  max_tokens=256)
        if effort=='off': data['temperature']=0
        if effort=='none':
            data.update(messages=[dict(role='user',content='Call ping with value OK.')],
                tools=[dict(type='function',function=dict(name='ping',description='Test only',
                      parameters={'type':'object','properties':{'value':{'type':'string'}},'required':['value']}))],
                tool_choice={'type':'function','function':{'name':'ping'}})
        req=urllib.request.Request(BASE+'/v1/chat/completions',json.dumps(data).encode(),
                                   dict(auth,**{'Content-Type':'application/json'}))
        try:
            with http.open(req,timeout=150) as r:
                check(r.headers.get('x-qwen-guard')=='1','Missing guard header')
                if data['stream']:
                    frames=[json.loads(line[5:]) for line in r if line.startswith(b'data:') and line[5:].strip()!=b'[DONE]']
                    check(not any('error' in f for f in frames),'stream error')
                    msgs=[c['delta'] for f in frames for c in f['choices']]
                else: msgs=[json.load(r)['choices'][0]['message']]
        except urllib.error.HTTPError as e:
            print(e.read(600).decode(errors='replace'),flush=True)
            raise
        if effort=='none':
            call=msgs[0]['tool_calls'][0]['function']
            check(call['name']=='ping' and json.loads(call['arguments'])['value']=='OK','Tool call failed')
        else:
            answer=''.join(m.get('content') or '' for m in msgs)
            check('OK' in answer.upper() and 'think>' not in answer.lower(),'Invalid answer')
        print('PASS',effort,flush=True)
    for i in range(3):
        data=dict(model=MODEL,temperature=0.8,max_tokens=128,
                  messages=[dict(role='user',content='Return only the digits of the integer '+str(7341+i)+'.')])
        req=urllib.request.Request(BASE+'/v1/chat/completions',json.dumps(data).encode(),
                                   dict(auth,**{'Content-Type':'application/json'}))
        with http.open(req,timeout=90) as r:
            answer=json.load(r)['choices'][0]['message']['content']
            check(answer.strip()==str(7341+i),'Sampled response mismatch')
    print('PASS 3 sampled requests',flush=True)

def guarded_cmd(args,depth):
    result=list(args)
    def option(flag):
        check(flag in args and args.index(flag)+1<len(args),'Missing '+flag)
        return args[args.index(flag)+1]
    spec=json.loads(option('--speculative-config'))
    check(spec.get('method')=='dflash' and 'dflash2' in spec.get('model','').lower(),'DFlash2 required')
    check(spec.get('kv_cache_dtype') in ('bfloat16','bf16') and option('--block-size')=='2304','Check draft KV and block size')
    check(option('--kv-cache-dtype')=='nvfp4','Unexpected KV type')
    check(json.loads(option('--reasoning-effort-map')).get('none')=='off','Unexpected reasoning map')
    if depth:
        spec['num_speculative_tokens']=depth
        result[args.index('--speculative-config')+1]=json.dumps(spec)
    print('DFlash2 depth',spec['num_speculative_tokens'],'draft KV',spec['kv_cache_dtype'],flush=True)
    return result+['--middleware','qwen_guard.QwenGuard']

def main():
    old=inspect(OLD)
    cfg=old['Config']
    host=old['HostConfig']
    args=cfg['Cmd']
    env=dict(e.split('=',1) for e in cfg['Env'] if '=' in e)
    key=env.get('VLLM_API_KEY')
    if '--api-key' in args: key=args[args.index('--api-key')+1]
    if key: auth['Authorization']='Bearer '+key
    if sys.argv[1:]==['--rollback']:
        if NEW in names():
            other=inspect(NEW)
            check(other['Config']['Labels'].get('local.qwen.guard')==old['Id'],'Wrong backup')
            cmd('docker','stop','-t','90',NEW)
        if not inspect(OLD)['State']['Running']: cmd('docker','start',OLD)
        wait(OLD)
        print('Original Qwen READY. Guard kept stopped.')
        return
    check(sys.argv[1:] in (['--apply'],['--apply-k7']),'Use --apply, --apply-k7 or --rollback')
    check(NEW not in names(),'Guard already exists. Inspect it before changing anything.')
    check(not host['AutoRemove'] and host['NetworkMode'] in ('bridge','default'),'Unsupported container mode')
    check(all(m['Type']=='bind' for m in old['Mounts']),'Unexpected volumes')
    check(MODEL in args and any('RadixArk/Qwen4-35B-A3B-NVFP4' in a for a in args)
          and '--reasoning-effort-map' in args and '--middleware' not in args,'Unexpected Qwen recipe')
    check('8000/tcp' in host['PortBindings'],'Unexpected port')
    check(host['RestartPolicy']['Name']!='always','Original uses always restart. Avoid two GPU servers on reboot.')
    active=old['State']['Running']
    if active: check(ready(),'Original not ready')
    else:
        check(not cmd('docker','ps','--filter','publish=8000','-q'),'Port occupied. No changes.')
    endpoint=os.environ.get('DOCKER_HOST') or cmd('docker','context','inspect','--format','{{.Endpoints.docker.Host}}')
    check(endpoint.startswith('unix://'),'Local Docker socket required')
    api=cmd('docker','version','--format','{{.Server.APIVersion}}')
    cfg['Image']=old['Image']
    cfg['Labels']={**(cfg.get('Labels') or {}),'local.qwen.guard':old['Id']}
    if cfg.get('Hostname')==old['Id'][:12]: cfg['Hostname']=''
    env['VLLM_USE_RUST_FRONTEND']='0'
    env['PYTHONPATH']='/opt/qwen_guard'+(':'+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    cfg['Env']=[k+'='+v for k,v in env.items()]
    cfg['Cmd']=guarded_cmd(args,7 if sys.argv[1]=='--apply-k7' else None)
    here=Path(__file__).resolve().parent
    check((here/'qwen_guard.py').is_file(),'Missing middleware')
    payload=dict(cfg,HostConfig=host)
    response=json.loads(cmd('curl','-sS','--noproxy','*','--unix-socket',endpoint[7:],
        '-H','Content-Type: application/json','--data-binary','@-',
        'http://localhost/v'+api+'/containers/create?name='+quote(NEW),input=json.dumps(payload)))
    check('Id' in response,response.get('message','Docker create failed'))
    new=response['Id']
    switched=False
    def interrupt(*args): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    signal.signal(signal.SIGHUP,interrupt)
    try:
        candidate=inspect(new)
        for k in ('Cmd','Entrypoint','User','WorkingDir'):
            check(candidate['Config'][k]==cfg[k],'Mismatch '+k)
        for k in ('Binds','DeviceRequests','ShmSize','PortBindings','RestartPolicy'):
            check(candidate['HostConfig'][k]==host[k],'Mismatch '+k)
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'qwen_guard'
            path.mkdir(mode=0o755)
            f=path/'qwen_guard.py'
            f.write_bytes((here/'qwen_guard.py').read_bytes())
            f.chmod(0o644)
            cmd('docker','cp',str(path),new+':/opt/')
        print('Starting guarded Qwen. Allow up to 30 minutes.',flush=True)
        switched=True
        if active: cmd('docker','stop','-t','120',old['Id'])
        cmd('docker','start',new)
        wait(new)
        smoke()
        print('READY',NEW,MODEL,flush=True)
    except BaseException:
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP): signal.signal(sig,signal.SIG_IGN)
        print('Rollback',flush=True)
        subprocess.run(['docker','logs','--tail','25',new])
        cmd('docker','rm','-f',new)
        if switched and active:
            cmd('docker','start',old['Id'])
            wait(OLD)
            print('Original Qwen READY',flush=True)
        raise
if __name__=='__main__': main()
