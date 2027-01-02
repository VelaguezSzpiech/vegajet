# down_types.py: one-row launches of the routed kernels in the mega12 trace, per card and format (one step), ticks of 40 ns
import collections,statistics as st,sys
rows=[l.rstrip('\n').split('\t') for l in open('traces/mega12-trace-p1200.tsv')]
hdr=[r for r in rows if r[0] in('M','H') or r[0].startswith('#')][:2]
c=collections.defaultdict(list); n=collections.Counter()
for r in rows:
    if r[0]!='P': continue
    k=next((x for x in r[3:6] if x.startswith('vj_ds41_iq1m_') and ('_gu_' in x or '_down_' in x)),None)
    if not k or 'dense' in k: continue
    us=(int(r[11])-int(r[10]))*.04
    card=next(x for x in (r[2],r[1]))
    c[(k,card,r[6] if k==r[4] else r[5])].append(us)
for k,v in sorted(c.items(),key=lambda x:-sum(x[1])): print(*k,len(v),round(st.median(v),2),sep='\t')
