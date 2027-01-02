#!/usr/bin/env python3
"""Analyze one isolated request's VJ_DS41_DSPARK_TRACE log, optionally against a raw JSON array of generated IDs."""
import collections, json, re, sys
if not 2 <= len(sys.argv) <= 3:
    raise SystemExit('usage: analyze_windows.py trace.log [raw-generated-ids.json]')
stats = collections.defaultdict(collections.Counter)
seq = []
prev = None
for line in open(sys.argv[1]):
    if '[dspark-window] ' not in line: continue
    row = dict(re.findall(r'(\w+)=([^\s]*)', line.split('[dspark-window] ')[-1]))
    pos, anchor, k, n, acc, bonus, miss = [int(row[x]) for x in ('pos','anchor','K','neural','acc','bonus','shortlist_miss')]
    ids = list(map(int,row['ids'].rstrip(',').split(',')))
    if prev is not None and (pos, anchor) != prev:
        raise SystemExit(f'gap/new request at {pos}: expected {prev}, got {(pos, anchor)}; split logs first')
    if len(ids)!=k or not 0<=acc<=k or not 0<=n<=k or (acc<k and bonus==ids[acc]):
        raise SystemExit(f'invalid greedy window at {pos}')
    prev = pos+1+acc, bonus
    seq.extend([anchor]+ids[:acc])
    for key in ('all',row['source']):
        s=stats[key]; s['windows']+=1; s['accepted']+=acc; s['misses']+=miss
        s['neural_rejects']+=int(acc<n); s['verified_drafts']+=k
        for i in range(k):
            s['reach'+str(i+1)]+=int(acc>=i); s['accept'+str(i+1)]+=int(acc>i)
if not stats: raise SystemExit('no windows found')
for src,s in stats.items():
    print(src, dict(s), 'E=',round(1+s['accepted']/s['windows'],3))
print('covered_ids',json.dumps(seq), 'last_bonus_not_necessarily_emitted',prev[1])
if len(sys.argv)==3:
    raw=json.load(open(sys.argv[2]))
    for i,(a,b) in enumerate(zip(raw,seq)):
        if a!=b: raise SystemExit(f'first divergence at generated[{i}]: raw={a} spec={b}')
    print('matched covered prefix:',min(len(raw),len(seq)), 'raw length:',len(raw))
