"""Use the installed guarded server to reproduce G inputs with no G patch."""
from pathlib import Path
import json,sys,subprocess,os,signal,time,urllib.request,copy,hashlib
here=Path(__file__).resolve().parent
proj=here.parent
r=here/'results'
os.chdir(proj/'spg/src')
sys.path.insert(0,'tests/hy41_sprint')
import session_client as sc
import prefix_client
import depth
port=18142
base=f'http://127.0.0.1:{port}'
def ask(label,m,mode,session):
    p=dict(messages=m,tools=sc.TOOLS,max_tokens=8,return_token_ids=True,prefix_cache=mode)
    if mode=='ram':p['cache_session']=session
    req=urllib.request.Request(base+'/v1/chat/completions',json.dumps(p).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=200) as f:d=json.load(f)
    print(json.dumps(dict(label=label,mode=mode,sha=hashlib.sha256(str(d['token_ids']).encode()).hexdigest(),n=d['usage']['prompt_tokens'],**d['timings'])),flush=True)
def run():
    subprocess.run([sys.executable,'-B',str(here/'limit.py'),str(port),'262144'],check=True)
    a,b=[sc.turns(next((proj/'sprint-1227b/sessions').glob('*-'+l+'.jsonl'))) for l in 'AB']
    edit=copy.deepcopy(a[2])
    edit[-1]['content']='edited: '+edit[-1]['content']
    cases=[('A0',a[0]),('B0',b[0]),('A1',a[1]),('B1',b[1]),('A2',a[2]),('Arewind',a[0]),('Aedit',edit)]
    for mode in ('off','off','ram'):
        for label,m in cases:ask(label,m,mode,label[0])
    try:prefix_client.run(port,proj/'ref/work/golden')
    except ValueError as exc:print('prefix test failed',exc,flush=True)
    depth.trial(port,262144)
    subprocess.run([sys.executable,'-B','/srv/dev/opt/vegajet-hy41/current/cert.py',str(port),'chat'],check=True)
if __name__=='__main__':
    with open(r/'262144-stock.server','x') as log:
        command=[str(proj/'card.sh'),'live','3600','30','--','/srv/dev/opt/vegajet-hy41/current/serve.sh',str(port),'262144','--stock','--prefix-ram']
        p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            for _ in range(430):
                if p.poll()!=None:raise RuntimeError('server exit '+str(p.returncode))
                if 'ready on http' in (r/'262144-stock.server').read_text(errors='replace'):break
                time.sleep(1)
            else:raise TimeoutError()
            run()
        finally:
            if p.poll()==None:os.killpg(p.pid,signal.SIGINT)
            print('launcher exit',p.wait(timeout=90),file=sys.stderr)
