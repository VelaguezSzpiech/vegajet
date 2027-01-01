#!/usr/bin/env python3
"""stage.py TL ISA GROUP [all]   one wave of one group of a simulated launch: start and end in us of card loads that waited, poll loads, stores and barriers."""
import re,sys
txt={}
for l in open(sys.argv[2]):
    m=re.match(r'\s+(\S.*?)\s*// ([0-9A-F]+):',l)
    if m: txt[int(m[2],16)]=re.sub(' +',' ',m[1])
rows=[l.split() for l in open(sys.argv[1])]; rows=[(int(a[1],16),int(a[2]),int(a[3])) for a in rows if a[0]==sys.argv[3]]
base=min(txt); off=min(r[0] for r in rows)
key=lambda a: a if a in txt else a+base
last=None
for a,s,e in rows:
    t=txt.get(key(a),'?')
    kind='poll' if 'glc' in t and 'load' in t else 'send/st' if t.startswith('global_store') else 'barrier' if t.startswith('s_barrier') else 'wait' if e-s>100 else None
    if kind and (kind!=last or kind in('barrier','wait') or len(sys.argv)>4): print(f'{s/1725:6.2f} -> {e/1725:6.2f} {kind:8} {t[:60]}')
    last=kind or last
print('end',round(max(r[2] for r in rows)/1725,2))
