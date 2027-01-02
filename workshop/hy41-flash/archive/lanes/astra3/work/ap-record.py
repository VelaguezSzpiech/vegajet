from pathlib import Path
import datetime,sys
p=Path('CLIMB.tsv'); done=set(); best={'a':12275.,'b':12275.}
for row in p.read_text().splitlines()[1:]:
    _,v,_,t,bits,keep=row.split('\t'); done.add(v)
    if v[0] in best and v[1:].isdigit() and keep=='yes': best[v[0]]=min(best[v[0]],float(t))
for src in sys.argv[1:]:
    for row in Path(src).read_text().splitlines():
        if row[:1] not in best or len(row.split())!=2:continue
        v,t=row.split(); n=int(v[1:]); t=float(t); op=v[0]
        if v in done: continue
        log=Path(v+'.log'); assert log.read_text().count(' equal\n')==3
        stamp=datetime.datetime.fromtimestamp(log.stat().st_mtime).strftime('%H:%M')
        mode='tree' if n&1 else 'shuffle'; tail='early' if n&4 else 'late'
        change=f"{'query' if op=='a' else 'value'} {mode} {tail} reduction {n}"
        with p.open('a') as f: print(stamp,v,change,f'{t:.3f}','equal','yes' if t<best[op] else 'no',file=f,sep='\t')
        done.add(v);best[op]=min(best[op],t)
