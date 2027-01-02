# serve_card.py small|real BUILD LANES: the engine as a server. Late, short, bad and repeated requests; answers must equal a run without the cache.
import json,subprocess,sys,time,os,signal
which,build,lanes=sys.argv[1:4]
W='/srv/dev-bulk/builds/m5n/promptcache/work/'
import glob
g=['--gguf','/srv/ai/work/m5n-scratch/synth6b.gguf','--layers','6'] if which=='small' else ['--gguf',glob.glob('/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf')[0]]
p=subprocess.Popen([W+build+'/vj_m5n_engine',*g,'--devices','0,1,2','--shortlist','262144','--serve','--spec','mtp','--eos','2']+(['--lanes',lanes] if lanes!='1' else []),
                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=open(W+f'serve_{which}_{lanes}.err','w'),text=True,bufsize=1)
bad=0; tot={'drafted':0,'accepted':0}
def need(ok,what):
    global bad
    if not ok: bad+=1; print('FAIL',what)
def line(): 
    l=p.stdout.readline()
    if not l: print('FAIL the engine ended'); sys.exit(1)
    return l
def answer(known=True):
    while True:
        l=line()
        if l.startswith(('VJ_M5N_RESULT','VJ_M5N_ERROR')):
            d=json.loads(l.split(' ',1)[1]); q=sent.get(str(d['id']))
            if q:
                need('error' not in d,f"error for {d['id']}")
                need(q.get('cache',1) or not d.get('cached_tokens'),'a request without the cache used it')
                out.write(json.dumps({'id':d['id'],'ids':q['ids'],'max_new':q['max_new'],'eos':2,'got':d.get('ids')})+'\n'); out.flush()
                tot['drafted']+=d.get('drafted',0); tot['accepted']+=d.get('accepted',0)
            need((q is not None)==known,'the id of an answer'); need(str(d['id']) not in seen or not known,'one answer per request'); seen.add(str(d['id']))
            return d
seen=set(); sent={}; out=open(W+f'got_serve_{which}_{lanes}.jsonl','w')  # every answer, for ref.py
def send(**q):
    sent[str(q['id'])]=q; p.stdin.write(json.dumps(q)+'\n'); p.stdin.flush()
def ask(**q):
    t=time.time(); send(**q); d=answer(); need(d['id']==q['id'],'answer of another request'); d['wall']=(time.time()-t)*1e3; return d
while not line().startswith('VJ_M5N_READY'): pass
rows=[json.loads(l) for l in open(W+'chk.jsonl')]; T={r['id'][4:]:r['ids'] for r in rows}
for i in range(3): need(len(ask(id=i,ids=T['short'],max_new=1)['ids'])==1,'one token, one at a time')
for b in ('hello','{"id":"x"}','{"id":01,"ids":[1],"max_new":1}','{"id":"y","ids":[999999999],"max_new":1}','{"id":"z","ids":[1],"max_new":99999}','x'*9000000):
    p.stdin.write(b+'\n'); p.stdin.flush(); need('error' in answer(False),'a bad line gets an error')
# a chat of five turns; each turn holds the answer before it. Once with the cache, once without.
def chat(cache):
    ids=list(T['cold2581'][:2300]); out=[]
    for turn in range(5):
        d=ask(id=f't{turn}c{cache}',ids=ids,max_new=150,cache=cache); out.append(d); ids=ids+d['ids']+T['long'][100*turn:100*turn+60]
        time.sleep(1.0)  # the engine stores the answer while nobody asks
    return out
a,b=chat(1),chat(0)
for x,y in zip(a,b):
    need(x['ids']==y['ids'],'ids with and without the cache')
    n=len(x['ids']); print(f"turn: {x['prompt_tokens']} tokens, cached {x['cached_tokens']}, read in {x['prefill_ms']:.1f} ms (cold {y['prefill_ms']:.0f}), {n} written at {(n-1)/max(x['decode_ms'],1e-9)*1e3:.0f} tok/s")
need(all(x['cached_tokens']>1500 for x in a[1:]) and not any(y['cached_tokens'] for y in b),'cache hits')
# many at once, answers out of order
names=[n for n in T if len(T[n])<3000]
for r in range(2):
    for n in names: send(id=f'{n}/{r}',ids=T[n],max_new=30+len(n),cache=1-r)
got={}
for _ in range(2*len(names)): d=answer(); got[d['id']]=d
need(len(got)==2*len(names),'every request answered once')
for n in names: need(got.get(n+'/0',{}).get('ids')==got.get(n+'/1',{}).get('ids'),'ids of '+n)
need(seen-{'None','x','y','z'}==set(sent),'every request answered'); n=len(sent)
send(id='last',ids=T['cold2581'],max_new=2000); time.sleep(1.2); t=time.time(); p.send_signal(signal.SIGTERM); rc=p.wait(60)
print(f'stopped by SIGTERM in {time.time()-t:.1f} s, rc {rc}'); need(rc==143,'exit code'); print('drafts',tot); need(which=='small' or tot['drafted']>0,'drafts were checked'); need(which=='small' or tot['accepted']>100,'drafts were accepted')
need(', 0 errors' in open(W+f'serve_{which}_{lanes}.err').read(),'ordered release')
out.close(); need(sum(1 for _ in open(out.name))==n,'every answer is in the file for ref.py')
print('serve card test:', 'FAIL' if bad else 'PASS'); sys.exit(bad>0)
