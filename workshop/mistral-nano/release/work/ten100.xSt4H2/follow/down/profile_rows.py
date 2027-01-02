"""Read only PART V rows on stdin. Durations are critical-stage labels, not per-kernel counters."""
import collections, statistics, sys
samples=collections.defaultdict(list)
for line in sys.stdin:
    if not line.startswith(('PART V 20 ', 'PART V 30 ')) or 'rank0=' not in line: continue
    _,_,m,ms,*ops=line.split()
    row=[collections.Counter() for _ in range(3)]
    for op in ops:
        k,v=op.split('=')
        if k.startswith('rank'):
            rank=int(k[-1]); continue
        if any(s in k for s in ('compact_down','compact_up','ar_mix_fast','up_lat','push/','pull/')):
            row[rank][k]+=float(v)/1000
    for rank in range(3):
        row[rank]['wall']=float(ms)
        samples[int(m),rank].append(row[rank])
for (m,rank),rows in sorted(samples.items()):
    print('M',m,'rank',rank,'samples',len(rows))
    for k in sorted(set().union(*(row.keys() for row in rows))):
        print('  %-35s %.4f ms'%(k,statistics.mean(row[k] for row in rows)))
    if not any('up_lat' in k for row in rows for k in row):print('  no separately attributed up_lat')
