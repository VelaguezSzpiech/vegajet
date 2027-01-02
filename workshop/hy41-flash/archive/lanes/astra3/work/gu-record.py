#!/usr/bin/env python3
from pathlib import Path
import sys,datetime
scores=Path('CLIMB.tsv'); done={l.split('\t')[1] for l in scores.read_text().splitlines()}
best={}
for line in scores.read_text().splitlines()[1:]:
    _,name,_,us,bits,kept=line.split('\t')
    if name.startswith('g') and kept=='yes': best[name[1:3]]=float(us)
for log in sys.argv[1:]:
    for line in Path(log).read_text().splitlines():
        if not line.startswith('g') or line.startswith('gbase') or len(line.split())!=2: continue
        v,t=line.split(); num=int(v[3:]); t=float(t)
        checked=Path(v+'.log'); assert checked.read_text().count(' equal\n')==3
        if v in done: continue
        old=best.get(v[1:3],12294.)
        keep='yes' if t<old else 'no';best[v[1:3]]=min(old,t)
        change=('tile-first' if num<8 else 'chunk-first')+f' gate/up tile rotation {num%8}' if num<16 else f'gate/up metadata reuse mask {num-16}'
        if num>=32: change=f"boost {'byte' if num%2 else 'halfword'} stride {((4 if num%2 else 2),5,8,12)[(num>>1)&3]} {'reuse' if num&8 else 'original'}"
        stamp=datetime.datetime.fromtimestamp(checked.stat().st_mtime).strftime('%H:%M')
        with scores.open('a') as f: print(stamp,v,change,f'{t:.3f}','equal',keep,file=f,sep='\t')
        done.add(v)
