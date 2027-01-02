import statistics as st,json,re
from pathlib import Path
lines=Path('pi.log').read_text().splitlines()
def hashes(f):
 return {(r['size'],r['turn'],r['i']):r['sha'] for l in Path(f).read_text().splitlines() if l.startswith('{"turn":') for r in [json.loads(l)]}
old=hashes('../banked/pi.log')
now=hashes('pi.log')
print('same Pi outputs',sum(now[key]==old.get(key) for key in now),len(now))
case=None
for l in lines:
 if l.startswith('BEGIN'):
    _,n,t=l.split();case=int(n),int(t);v=[]
 if l.startswith('NANO_METRICS '):
    r=json.loads(l.split(' ',1)[1])
    if r['prompt']>100000:v.append(r)
 if l.startswith('END '):
    n,t=case
    assert len(v)==n
    print(case,'total median, visible median, read med,max, end to end aggregate and visible/chat',*[round(x,3)for x in (st.median((r['generated']-1)*1000/r['decode_ms'] for r in v),st.median(r['visible']*1000/r['decode_ms'] for r in v),st.median(r['prefill_ms'] for r in v),max(r['prefill_ms'] for r in v),sum(r['generated'] for r in v)/float(l.split()[4]),sum(r['visible'] for r in v)/float(l.split()[4])/n)],'cached min',min(r['cached']for r in v))
print('peak engine junction',max([float(x) for l in lines for x in re.findall(r'peak_j=([.0-9]+)',l)]or[0]))
