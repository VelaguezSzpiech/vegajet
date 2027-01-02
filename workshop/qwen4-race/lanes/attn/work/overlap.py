#!/usr/bin/env python3
"""Summarize last independent selection sample. Traffic math is not timing."""
import itertools,re,sys
from pathlib import Path
text=Path(sys.argv[1]).read_text()
pairs={(int(b),int(a)):int(h)/int(t) for b,a,h,t in re.findall(r'INDEX_PAIR (\d+):(\d+) hits=(\d+) total=(\d+)',text)}
pref={int(b):(int(p),int(r),int(u),int(t)) for b,p,r,u,t in re.findall(r'INDEX_PREFIX layer=(\d+) pinned_tokens=(\d+) reads=(\d+) unique=(\d+) total=(\d+)',text)}
assert len(pairs)==45 and len(pref)==10, (len(pairs),len(pref))
assert all(0<u<=r<=t and p>0 for p,r,u,t in pref.values())
assert len({(p,t) for p,r,u,t in pref.values()})==1
print('MEASURED last plain selection: layer, pinned reads, unique, duplicate/total, best earlier layer and hit rate')
for b,(p,r,u,t) in sorted(pref.items()):
    score,a=max(((pairs[b,a],a) for a in range(b)),default=(0,'-'))
    print(f'{b}: {r}/{t}, unique {u}, duplicates {(r-u)/t:.1%}, earlier {a} {score:.1%}')
reads=sum(r for p,r,u,t in pref.values()); unique=sum(u for p,r,u,t in pref.values()); total=sum(t for p,r,u,t in pref.values())
print(f'MEASURED {p} pinned tokens, {reads}/{total} pinned, {unique} unique within layers, {reads-unique} duplicate ({(reads-unique)/total:.2%} of all selected blocks)')
for copies in (1,3):
    n=(reads-unique)*4*(260*copies+144)
    print(f'DERIVED {copies} K reads/token + one V: duplicate bytes {n:,} per KV rank, {n/842000:.1f} us at 842GB/s (not time saved)')
for count in range(1,10):
    def fit(borrowers):
        rows=[max((pairs[b,a],b,a) for a in range(b) if a not in borrowers) for b in borrowers]
        return sum(x[0] for x in rows)/count, min(x[0] for x in rows), rows
    mean,low,chosen=max(fit(subset) for subset in itertools.combinations(range(1,10),count))
    print(f'DERIVED no chains, max mean hits {mean:.2%} (min {low:.2%}) VJ_Q4_INDEX_SHARE='+','.join(f'{b}:{a}' for _,b,a in chosen))
