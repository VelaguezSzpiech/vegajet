"""Loopback installed-service evidence. Log token counts and hashes only."""
from requests import b,w,doc,project,recall,codes,messages,essay,follow
import os,json,sys,subprocess,re,shutil,http.client,hashlib,time,statistics as st,concurrent.futures as cf,threading,datetime
from pathlib import Path
assert w==Path(__file__).resolve().parent
profile,name=sys.argv[1:3]
assert profile in ('fast','fast-turbo','fast-turbo-max')
base=w/'proof'/profile
base.mkdir(parents=True,exist_ok=True)
path=base/name
path.mkdir(mode=0o700,exist_ok=False)
log=w/'logs'/(os.getenv('FAST_SERVER_LOG',profile)+'.log')
def out(op,**kw):
    event=dict(when=time.time(),op=op,**kw)
    with (path/'log.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
    print(op,json.dumps(kw)[:370],flush=True)
def loopback(endpoint,body=None):
    con=http.client.HTTPConnection('127.0.0.1',8137,timeout=1700)
    try:
        con.request('GET' if body is None else 'POST','/v1/'+endpoint,body,{'Content-Type':'application/json'})
        r=con.getresponse()
        v=json.loads(r.read())
        if r.status!=200:raise RuntimeError((r.status,v.get('error',{}).get('message','')[:230]))
        return v
    finally:con.close()
model=loopback('models')['data'][0]
assert model['profile']==profile and model['context_limits']==dict(zip('1234',[1048576,1048576,524288,262144]))
out('models',**model)
def metrics(offset):
    with log.open('rb') as src:
        src.seek(offset);data=src.read().decode('utf-8','replace')
    return [json.loads(x.split('NANO_METRICS ',1)[1]) for x in data.splitlines() if 'NANO_METRICS ' in x]
def vr():
    value,stamp=map(int,Path('$HOME/local-ai/run/vrmem1').read_text().split())
    assert -2<=time.time()-stamp<5 and 0<value<126,(value,stamp)
    return value
def cool():
    start=time.monotonic()
    while vr()>118:
        if time.monotonic()-start>120:raise RuntimeError('insufficient cooling')
        time.sleep(.25)
    return time.monotonic()-start
def summary(kind,n,c,beg,offset,extra):
    took=time.monotonic()-beg
    m=metrics(offset)
    assert len(m)==c,(len(m),c)
    (path/(kind+'.json')).write_text(json.dumps(dict(prefix=n,clients=c,seconds=took,metrics=m,extra=extra),indent=2))
    brief={k:[r[k] for r in m]for k in ('lane','prompt','cached','generated','visible','prefill_ms','decode_ms')}
    out(kind,**brief,seconds=round(took,3),raw=vr())
    assert len({r['id'] for r in m})==c
    return m
def body(text,cap,**options):
    return json.dumps(dict(model=model['id'],nano_profile=profile,messages=messages(text),reasoning_effort='low',max_completion_tokens=cap,**options),ensure_ascii=False).encode()
def batch(kind,items,n,checks=None,wait=True):
    c=len(items)
    def ask(i):
        gate.wait(30)
        t=time.monotonic()
        v=loopback('chat/completions',items[i])
        msg=v['choices'][0]['message']
        reply=msg['content']
        found=re.findall(r'(?<!\d)\d{6}(?!\d)',reply)
        return dict(i=i,id=v['id'],elapsed=time.monotonic()-t,usage=v['usage'],timings=v['timings'],sha256=hashlib.sha256(reply.encode()).hexdigest(),ok=(all(x in reply for x in checks[i]) if checks else bool(reply.strip())),found=found if checks else [])
    gate=threading.Barrier(c)
    if wait:cool()
    offset=log.stat().st_size
    beg=time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=c) as pool:
        extra=list(pool.map(ask,range(c)))
    m=summary(kind,n,c,beg,offset,extra)
    if checks:
        out('recall',expected=checks,found=[a['found'] for a in extra],all_correct=all(a['ok'] for a in extra))
    return m,extra
def facts(n,c):
    checks=[codes(n,i) for i in range(c)]
    m,extra=batch(f'facts-{n}-{c}',[body(doc(n)+recall(n,i),192) for i in range(c)],n,checks)
    assert all(x['ok'] for x in extra)
    assert all(r['cached']>=n for r in m)
def growth():
    n=524288; text=(w/'growth.txt').read_text()+recall(n,0)
    m,extra=batch('growth',[body(text,128)],n,[codes(n,0)])
    assert m[0]['prompt']==524160 and all(x['ok'] for x in extra)
def pi(n,c,turn):
    env={**os.environ,'PATH':'$HOME/.local/bin:'+os.environ['PATH'],'NANO_WORKERS':str(c),'EXPECT_PROFILE':profile}
    d=path/f'barrier{n}-{c}-{turn}';d.mkdir()
    cohort=f'pi-{n}-{c}-{turn}'
    env['START_GATE']=str(d)
    prompts=[(doc(n)+essay(i) if turn==1 else follow(i)) for i in range(c)]
    def launch(i):
        session=path/f'session{n}-{c}-{i}.jsonl'
        assert (turn==2)==session.exists()
        t=time.monotonic()
        p=subprocess.run(['$HOME/.local/bin/pi-nano','--profile',profile,'-e',str(w/'sync.js'),'--session',str(session)],cwd=project,input=prompts[i].encode(),capture_output=True,env=env,timeout=1710)
        if p.stderr:(path/f'{cohort}-{i}.stderr').write_bytes(p.stderr)
        return dict(i=i,rc=p.returncode,sec=time.monotonic()-t,size=len(p.stdout),hash=hashlib.sha256(p.stdout).hexdigest(),history=session.is_file())
    cool()
    offset=log.stat().st_size
    beg=time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=c) as pool:
        extra=list(pool.map(launch,range(c)))
    out('pi-exits',codes=[v['rc']for v in extra],bytes=[v['size']for v in extra],history=[v['history'] for v in extra])
    m=summary(cohort,n,c,beg,offset,extra)
    assert all(a['history']and a['rc'] in (0,1)for a in extra)
    assert all(r['generated']==256 and r['finish']=='length' and r['cached']>=n for r in m)
    assert len(list(d.iterdir()))==c
    for f in d.iterdir():
        record=json.loads(f.read_text())
        assert record['roles']==(['system','user']if turn==1 else ['system','user','assistant','user'])
    if c>1:
        assert len({r['lane']for r in m})==c and max(r['sent_ns'] for r in m)<min(r['done_ns'] for r in m)
def read_group(n,c):
    for turn in (1,2): pi(n,c,turn)
def test(op):
    if op=='growth':growth();return
    if op in ('facts1','facts2','facts4'):
        c=int(op[-1]);facts(249984 if c==4 else 1047552,c);return
    if op in ('pi1','pi2','pi4'):
        c=int(op[-1]);read_group(249984 if c==4 else 1047552,c);return
    raise RuntimeError(op)
if __name__=='__main__':
    for op in sys.argv[3:]:test(op)
    out('PASS',operations=sys.argv[3:])
