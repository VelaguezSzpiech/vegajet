# CPU stand-in only; run under heavy.sh from spg/src. No private prompts in logs.
import os,sys,time,json,secrets,tempfile,socket,subprocess as sp,threading,urllib.request
from pathlib import Path
b=Path(os.environ['DEV_BULK'])/'builds/hy41/s1227b'; o=b/'spg'; d=b/'spd'; m=d/'merge3'
sys.path.insert(0,'tests/hy41_sprint')
import session_client as client
# The stand-in has no model content, hence use its own executable as its model
# in the fingerprint. No test mechanism in the production server.
fake='''import sys,runpy
sys.path.insert(0,'tools/hy41_live')
import hy41_sessions as h
original=h.fingerprint
def fingerprint(cmd, env, stock, no_drafts):
    assert stock and cmd[0].endswith('/replay_all')
    cmd=cmd.copy()
    for key in ('--model','--table','--table-copy','--draft','--draft-q8'):
        cmd[cmd.index(key)+1]=cmd[0]
    return original(cmd,env,stock,no_drafts)
h.fingerprint=fingerprint
runpy.run_path('tools/hy41_live/hy41_serve.py',run_name='__main__')'''
env=dict(os.environ,TMPDIR=str(o/'tmp'),VJ_HY41_RAM_MAP='1',VJ_HY41_EARLY_CHECK='1',VJ_HY41_RMP='1',VJ_HY41_FAR_ONE='1',VJ_HY41_FAR_QUERY='1',VJ_HY41_DIRECT='4',LAUNCH_LOG=str(o/'tmp/deep'),SLIDE_K='66',CWSR='20930560',MODINDEX=str(m/'index_all.txt'),VJ_VA_SLIDE='1',VJ_ALLOW_GPU='1')
sessions=Path('../../sprint-1227b/sessions'); index=int(sys.argv[1]) if len(sys.argv)>1 else 12; turns=client.turns(next(sessions.glob('*-A.jsonl')),index+2); small=client.turns(next(sessions.glob('*-B.jsonl')))[1]
large=index==160
cut=197248 if large else 64896
sa,sb=secrets.token_hex(32),secrets.token_hex(32)
with tempfile.TemporaryDirectory(dir=o/'tmp') as tmp:
    path=Path(tmp); key=path/'test.key'; key.write_bytes(secrets.token_bytes(32)); key.chmod(0o600)
    store=path/'cache'; store.mkdir(0o700)
    for phase in (1,2):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0)); port=str(sock.getsockname()[1])
        cmd=[sys.executable,'-B','-c',fake,'--engine',o/'replay_all','--mod',d/'live-candidate','--more=--prompt-way 31 --prompt-rows 128','--stock','--session-mib','2048','--session-slots','4','--ctx','1048576' if large else '131072','--port',port,'--checkpoint-mib','4500','--checkpoint-dir',store,'--checkpoint-key',key]
        server=sp.Popen(cmd,env=env,stdout=sp.PIPE,stderr=sp.STDOUT,text=True)
        ready=threading.Event()
        def read():
            for line in server.stdout:
                print(line,end='',flush=True)
                if 'ready on http' in line: ready.set()
            ready.set()
        thread=threading.Thread(target=read,daemon=True);thread.start()
        def ask(tag,m,user,expected,mode='multi'):
            body=dict(messages=m,tools=client.TOOLS,prefix_cache=mode,max_tokens=8,return_token_ids=True)
            if mode=='multi':body['cache_session']=user
            req=urllib.request.Request('http://127.0.0.1:'+port+'/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=240) as r: res=json.load(r)
            t=res['timings'];print('DEEP',phase,tag,res['usage']['prompt_tokens'],json.dumps(t),flush=True)
            assert (t['prefix_source'],t['reused_tokens'])==expected
            return res['token_ids']
        try:
            if not ready.wait(160) or server.poll() is not None: raise RuntimeError('stand-in not ready')
            if phase==1:
                gold=ask('A%d-save'%index,turns[index],sa,('miss',0))
                b0=ask('B1-save',small,sb,('miss',0))
                assert ask('A%d-RAM'%index,turns[index],sa,('session-ram',cut))==gold
                print('DISK files',sorted(x.stat().st_size for x in store.iterdir()),flush=True)
                smallfile=min(store.iterdir(),key=lambda x:x.stat().st_size)
                with smallfile.open('r+b') as f:
                    f.seek(300001);v=f.read(1); f.seek(300001); f.write(bytes([v[0]^8]))
            else:
                assert ask('B1-corrupt',small,sb,('miss',0))==b0
                assert ask('A%d-restart'%index,turns[index],sa,('session-disk',cut))==gold
                if large:
                    print('PASS 197K restart and corruption',flush=True)
                else:
                    a13=ask('A13-append',turns[13],sa,('session-ram',cut))
                    assert ask('A13-fresh',turns[13],sa,('miss',0),'off')==a13
                    print('PASS 64K restart, corruption, append vs fresh',flush=True)
        finally:
            server.terminate();server.wait(timeout=20);thread.join(timeout=3)
