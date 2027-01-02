"""Run from the v3 capture root with the number of completed depths."""
import json, re, statistics as st, sys
from pathlib import Path
import read1b

job='74295dbb6d5b4230936750b6975b5139'
prod=Path('/srv/dev-bulk/builds/hy41/prod')
out=Path('capture')
log=(out/'server.log').read_text()
assert job in log and 'slots=4 replicated=1 draft_loaded=0 speculation=0 serving=1' in log
assert 'STRIPED_TAKEN' not in log and 'label=publication' not in log
taken=list(map(int,re.findall(r'ROOM card \d: (\d+) bytes taken of the arena',log)))
assert taken==[32054579456,31987793408,31966019072]
print('Free MiB', [30772-v/2**20 for v in taken])
frames=[json.loads(l[14:]) for l in (prod/f'hardware.{job}.log').read_text().splitlines() if l.startswith('HY41 hardware ')]
assert frames and all(len(set(c['uid'] for c in f['cards']))==3 for f in frames)
cards=[c for f in frames for c in f['cards']]
assert all(c['watts']==175 and c['mclk']==1140 and not any(b['ue'] or b.get('de') for b in c['errors'].values()) for c in cards)
print('frames',len(frames),'HBM/junction peaks',*[max(c[k] for c in cards)/1000 for k in ('mem_mC','junction_mC')])
depths=[3072,65536,247040]
count=int(sys.argv[1])
assert 1<=count<=3
for d,n in enumerate(depths[:count]):
    start=log.index(f' prompt={n} context=')
    end=log.find(f' prompt={depths[d+1]} context=') if d<2 else -1
    x=log[log.rindex('HY41V2 BEGIN',0,start):None if end<0 else end]
    cases=dict(re.findall(r'HY41V2 BEGIN case=(\S+) input=(\w+) prompt='+str(n)+r' context=247552 budget=512 kv=5 drafts=0 reused=0 source=miss cache=off reset=1 detail=1',x))
    assert len(cases)==8 and len(set(cases.values()))==4
    seen=set()
    print('depth',n)
    for i in range(4):
        codes,ids=json.loads(Path(f'inputs/{d}-{i}.json').read_text())
        assert len(ids)==n
        pair=[]
        for kind in ('joint','serial'):
            a=json.loads((out/f'{d}-{i}-{kind}.json').read_text())
            case='ask-'+a['timings']['native_request']
            assert case in cases and case not in seen
            seen.add(case)
            rows=re.findall(r'HY41V2 (READER|ROW) case='+case+r' at=(\d+) id=(\d+) r0=(\S+) r1=(\S+) r2=(\S+)',x)
            assert rows[0][0]=='READER' and all(r[0]=='ROW' for r in rows[1:])
            assert [int(r[1]) for r in rows[1:]]==list(range(n,n+len(rows)-1))
            tokens=[int(r[2]) for r in rows[1:]]
            assert (tokens[:-1] if tokens[-1] in (120025,120000) else tokens)==a['token_ids']
            assert f'HY41V2 END case={case} count={len(tokens)} ' in x
            pair.append((cases[case],rows,a['choices'][0]['text']))
            if kind=='joint':
                answer=pair[-1][-1]
                pos=[answer.find(c) for c in codes]
                print(i,'commits',len(tokens),'hits',sum(p>=0 for p in pos),'ordered',min(pos)>=0 and pos==sorted(pos),'exact lines',answer.strip().splitlines()==codes,'first ms',a['timings']['first_token_ms'])
        assert pair[0]==pair[1]
    print('paired rank words, reader, tokens and text PASS')
    read1b.read(x)
    rows=[dict((k,float(v)) for k,v in (f.split('=') for f in line.split()[1:])) for line in x.splitlines() if line.startswith('PH1 ')]
    assert all(r['fences']==r['fence_us']==0 for r in rows)
    steady=[r for r in rows if r['n']==4 and not r['rebound'] and not r['sampled']]
    mean=st.mean(r['total_us'] for r in steady)/1000
    print('steady',len(steady),mean,1000/mean,4000/mean,{k:round(st.mean(r[k] for r in steady)/1000,4) for k in steady[0] if k.endswith('_us')})
