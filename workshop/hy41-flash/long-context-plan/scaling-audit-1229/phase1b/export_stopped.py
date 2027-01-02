"""CPU only. Export the two December 29 captures, including the owner-stopped wave."""
import csv,json,re,statistics as st
from collections import defaultdict, Counter
from pathlib import Path
root=Path('/srv/dev-bulk/builds/hy41')
v=root/'phase1-1229/v3'
out=v/'telemetry'
out.mkdir(exist_ok=True)
tables=defaultdict(list)
def emit(name,**row):tables[name].append(row)
def fields(line):return dict(re.findall(r'(\w+)=([^ ]+)',line))
for run,job,path in [
 ('striped-Q8','3f04d2f33d9849f498bff2a5a6eefdc6',root/'cert-1229-1229/phase1target'),
 ('replicated-Q5','74295dbb6d5b4230936750b6975b5139',v/'capture')]:
    log=(path/'server.log').read_text()
    steps={}; traces=defaultdict(list); inputs={}; host={}; groups=defaultdict(Counter)
    for l in log.splitlines():
        if l.startswith('HY41V2 BEGIN '):
            q=fields(l); inputs[q['case'][4:]]=q['input']; depth=q['prompt'] if run.endswith('5') else '2177–3497'
        elif l.startswith(('HY41V2 READER ','HY41V2 ROW ')):
            q=fields(l); rid=q.pop('case')[4:]; traces[rid].append((l.split()[1],q))
            emit('native',run=run,request=rid,kind=l.split()[1],**q)
        elif l.startswith('HY41SLOT READ '):emit('prefill',run=run,**fields(l))
        elif l.startswith('HY41SLOT STEP '):
            q=fields(l); steps[q.pop('epoch')]=q
        elif l.startswith('PH1 '):
            q=fields(l); e=q['epoch']; host[e]=depth
            assert q['n']==steps[e]['count']
            emit('host',run=run,depth=depth,**q,**steps[e])
        elif l.startswith('PH1GPU '):
            e,r,t,k=re.fullmatch(r'PH1GPU epoch=(\d+) rank=(\d+) ticks=(\d+) label=(.*)',l).groups()
            emit('device',run=run,depth=host[e],epoch=e,rank=r,label=k,ticks=t,us=int(t)/25)
            category=next((group for prefix,group in [('far gather','gather'),('publication','publication'),('index scan','scan'),('index','index_other'),('attend','attention'),('expert','experts'),('site','exchange'),(('ffn','dense','out','q_a','q_b','values','head'),'dense')] if k.startswith(prefix)),'other')
            groups[e,r][category]+=int(t)
    assert steps.keys()==host.keys()
    for (e,r),c in groups.items():
        emit('groups_ms',run=run,depth=host[e],epoch=e,rank=r,span=sum(c.values())/25000,**{k:c[k]/25000 for k in 'gather publication attention scan index_other dense experts exchange other'.split()})
    for d in sorted(set(host.values())):
        samples=[row for row in tables['host'] if row['run']==run and row['depth']==d and row['n']=='4' and row['rebound']==row['sampled']=='0']
        ms=[float(row['total_us'])/1000 for row in samples]; m=st.mean(ms)
        emit('steady',run=run,depth=d,n=len(ms),mean_ms=m,median_ms=st.median(ms),min_ms=min(ms),max_ms=max(ms),per_chat=1000/m,aggregate=4000/m,**{k:st.mean(float(row[k]) for row in samples) for k in samples[0] if k.endswith('_us')})
    frames=[json.loads(l[14:]) for l in (root/f'prod/hardware.{job}.log').read_text().splitlines() if l.startswith('HY41 hardware ')]
    for f in frames:
        assert len(f['cards'])==3
        for c in f['cards']:
            errors=c.pop('errors')
            emit('hardware',run=run,time=f['epoch'],ns=f['monotonic_ns'],**c,**{k:sum(b.get(k,0) for b in errors.values()) for k in ['ue','de','ce']})
    pulses=[]
    for l in (root/f'prod/stderr.{job}.log').read_text().splitlines():
        if l.startswith('HY41PULSE '):
            p=list(map(int,l.split()[1:])); pulses.append(p)
            emit('pulses',run=run,**dict(zip('sequence sample_ns written_ns HBM_C junction_C VrMem1_raw paused'.split(),p)))
    print(run,len(frames),'frames',len(pulses),'pulses', [max(p[i] for p in pulses) for i in [3,4,5]],'paused seconds',sum((b[1]-a[1])*a[-1] for a,b in zip(pulses,pulses[1:]))/1e9,'pause starts',sum(a[-1]<b[-1] for a,b in zip(pulses,pulses[1:])))
    if run.endswith('5'):
        for d in range(2):
            for i in range(4):
                codes,ids=json.loads((v/f'inputs/{d}-{i}.json').read_text())
                pair=[]
                for mode in ('joint','serial'):
                    file=path/f'{d}-{i}-{mode}.json'
                    if not file.exists():continue
                    a=json.loads(file.read_text()); t=a['timings']; rid=t['native_request']; rows=traces[rid]
                    assert rows[0][0]=='READER' and all(k=='ROW' for k,q in rows[1:])
                    toks=[int(q['id']) for k,q in rows[1:]]
                    assert toks[-1] in (120000,120025) and toks[:-1]==a['token_ids']
                    assert a['usage']['prompt_tokens']==len(ids) and t['reused_tokens']==0
                    text=a['choices'][0]['text']
                    pair.append((inputs[rid],rows,text))
                    emit('responses',depth=len(ids),prompt=i,mode=mode,commits=len(toks),exact_lines=text.strip().splitlines()==codes,**t)
                assert len(pair)==1 or pair[0]==pair[1]
                emit('parity',depth=len(ids),prompt=i,serial='exact' if len(pair)==2 else 'interrupted',matched_commits=len(pair[0][1])-1 if len(pair)==2 else 0)
for name,rows in tables.items():
    with (out/(name+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader(); writer.writerows(rows)
    print(name,len(rows))
