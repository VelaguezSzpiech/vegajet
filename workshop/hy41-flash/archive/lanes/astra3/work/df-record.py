from pathlib import Path
import datetime,sys
p=Path('CLIMB.tsv'); done=set(); best=12275.
for row in p.read_text().splitlines()[1:]:
    _,v,_,t,bits,keep=row.split('\t'); done.add(v)
    if v.startswith('q') and keep=='yes': best=min(best,float(t))
for log in sys.argv[1:]:
    for row in Path(log).read_text().splitlines():
        if not row.startswith('q') or len(row.split())!=2:continue
        v,t=row.split(); n=int(v[1:]); t=float(t)
        if v in done: continue
        log=Path(v+'.log'); assert log.read_text().count(' equal\n')==9
        stamp=datetime.datetime.fromtimestamp(log.stat().st_mtime).strftime('%H:%M')
        mode='no-tail' if n&128 else 'two-record' if n&64 else 'staggered' if n&32 else 'weights-first' if n&8 else 'fixed-six' if n&4 else 'regular'
        change=f'draft {mode} scale piece {1+n%4}'
        with p.open('a') as f: print(stamp,v,change,f'{t:.3f}','equal','yes' if t<best else 'no',file=f,sep='\t')
        done.add(v); best=min(best,t)
