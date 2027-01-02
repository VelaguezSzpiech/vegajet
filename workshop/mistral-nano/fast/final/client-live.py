"""One loopback-only run with the actual installed client. No generated text in receipts."""
import json,re,sys,os,subprocess,hashlib,time
from pathlib import Path
w=Path(__file__).resolve().parent
profile=sys.argv[1]
h=Path('$HOME')
bin=h/'.local/bin/nano-delegate'
env={**os.environ,'PATH':str(bin.parent)+':'+os.environ['PATH'],'VJ_ALLOW_GPU':'0'}
def run(args,data=None,rc=0,home=h):
    p=subprocess.run([str(bin),*args],cwd=w/'tmp',env={**env,'HOME':str(home)},input=data,text=True,capture_output=True,timeout=140)
    if p.returncode!=rc:raise RuntimeError(('unexpected exit',args,p.returncode,p.stderr[:250]))
    if rc!=0:return p.stderr
    return json.loads(p.stdout)
def task(i):
    return {'lane':i+1,'prompt':f'What is {17+i} plus 2? Give digits only.'}
m=run(['--status'])
print('MEASURED',m,flush=True)
assert m['profile']==profile
selector=['--profile',profile] if profile.startswith(('fast','swarm-')) else ['--turbo'] if profile=='turbo' else []
if selector:
    assert run(['--status',*selector])==m
if profile.startswith('fast'):
    assert m['lanes']==4 and m['context_limits']==dict(zip('1234',[1048576,1048576,524288,262144]))
    cases=[(1,h),(2,h),(4,h),(2,h/'.agui/agui1/home'),(2,h/'.agui/agui2/home')]
    cap=json.dumps({'tasks':[task(i) for i in range(5)]})
    e=run([*selector,'--batch'],cap,rc=2)
    assert '4' in e or 'four' in e,e
    print('PASS 5 refused',e.strip()[-145:])
else:
    assert m['lanes']==10 and m['context_length']==250880
    cases=[(10,h)]
for n,home in cases:
    t=time.monotonic()
    answer=run([*selector,'--batch'],json.dumps({'tasks':[task(i) for i in range(n)]}),home=home)
    assert answer['profile']==profile
    rows=answer['replies']
    assert [r['lane']for r in rows]==list(range(1,n+1))
    ok=[re.findall(r'\d+',r.get('text',''))==[str(i+19)] and r.get('finish_reason')=='stop' for i,r in enumerate(rows)]
    print('MEASURED',home,n,'replies',len(rows),'expected answers',sum(ok),'tokens',[r.get('usage',{}).get('completion_tokens') for r in rows],'wall',round(time.monotonic()-t,3),flush=True)
    assert all(ok),ok
print('PASS installed client',profile,hashlib.sha256(bin.read_bytes()).hexdigest())
