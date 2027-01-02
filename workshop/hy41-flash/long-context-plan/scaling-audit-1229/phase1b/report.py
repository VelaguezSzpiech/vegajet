import re,json,sys,statistics as st
from collections import defaultdict
from pathlib import Path
import read1b
O=Path('capture')
log=(O/'server.log').read_text()
assert 'slots=4 replicated=1 draft_loaded=0 speculation=0 serving=1' in log
assert not any(k in log for k in ['STRIPED_TAKEN','label=publication'])
assert [int(n) for n in re.findall(r'ROOM card \d: (\d+) bytes taken of the arena',log)]==[32054579456,31987793408,31966019072]
frames=[json.loads(line[14:]) for line in log.splitlines() if line.startswith('HY41 hardware ')]
assert frames
cards=[c for f in frames for c in f['cards']]
assert all(c['watts']==175 and c['mclk']==1140 and not any(b['ue'] or b.get('de') for b in c['errors'].values()) for c in cards)
print('frames',len(frames),'HBM/junction peaks',max(c['mem_mC'] for c in cards),max(c['junction_mC'] for c in cards))
for d,n in enumerate([3072,65536,247040]):
 print('depth',n)
 begin=log.index(f' prompt={n} context=')
 end=log.index(f' prompt={[65536,247040][d]} context=') if d<2 else len(log)
 x=log[log.rindex('HY41V2 BEGIN',0,begin):end]
 ids=re.findall(r'HY41V2 BEGIN case=(\S+) input=(\w+) prompt='+str(n)+r' context=247552 budget=512 kv=5 drafts=0 reused=0 source=miss cache=off reset=1 detail=1',x)
 assert len(ids)==8 and len(set(k for _,k in ids))==4
 rows=defaultdict(list)
 for case,word in re.findall(r'HY41V2 (?:READER|ROW) case=(\S+) (at=\d+ id=\d+ r0=\S+ r1=\S+ r2=\S+)',x):rows[case].append(word)
 for i,(case,k) in enumerate(ids[4:]):
  peer,=[a for a,b in ids[:4] if b==k]
  assert rows[case]==rows[peer] and rows[peer]
  r=json.loads((O/f'{d}-{i}-joint.json').read_text())
  native=[int(w.split()[1][3:]) for w in rows[peer][1:]]
  assert (native[:-1] if native[-1] in (120025,120000) else native)==r['token_ids']
  codes,_=json.loads(Path(f'inputs/{d}-{i}.json').read_text())
  hits=[r['choices'][0]['text'].find(c) for c in codes]
  print(i,len(rows[case])-1,'matches + reader','recall',sum(h>=0 for h in hits),min(hits)>=0 and hits==sorted(hits))
 read1b.read(x)
 steady=[dict((k,float(v)) for k,v in (f.split('=') for f in line.split()[1:])) for line in x.splitlines() if line.startswith('PH1 ') and ' n=4 rebound=0 sampled=0 ' in line]
 assert all(q['fences']==0 and q['fence_us']==0 for q in steady)
 mean=st.mean(q['total_us']/1000 for q in steady)
 print('steady',len(steady),mean,1000/mean,4000/mean,{k:round(st.mean(q[k] for q in steady)/1000,4) for k in steady[0] if k.endswith('_us')})
