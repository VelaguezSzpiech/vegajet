from pathlib import Path
import datetime,sys
p=Path('CLIMB.tsv'); done=set(); best={}
for line in p.read_text().splitlines()[1:]:
    stamp,v,change,t,bits,keep=line.split('\t'); done.add(v)
    if v.startswith('o') and keep=='yes':
        key=v[1]+('single' if int(v[2:])>=70 else '')
        best[key]=float(t)
for path in sys.argv[1:]:
    for line in Path(path).read_text().splitlines():
        if not line.startswith('o') or len(line.split())!=2:continue
        v,t=line.split(); k=v[1]; n=int(v[2:]); t=float(t)
        if v in done: continue
        log=Path(v+'.log'); assert log.read_text().count(' equal\n')==(3 if n>=70 else 6)
        if n>=70:k+='single'
        keep='yes' if t<best.get(k,12275. if n>=70 else 12294.) else 'no'
        if keep=='yes':best[k]=t
        stamp=datetime.datetime.fromtimestamp(log.stat().st_mtime).strftime('%H:%M')
        change=(f'omit scheduling boundaries mask {n-3}' if 4<=n<=10 else f'scale refill after piece {n-10}' if 11<=n<=14 else f'group weight refill pattern {n}' if 15<=n<=18 else f'whole record ahead point {n-30}' if n>=30 else f'window projection schedule number {n}')
        if 40<=n<=56: change=f'scale piece {2 if n<50 else 1} mask {1+n%10}'
        if 60<=n<=69: change=f'interleaved LDS reduction pattern {n}'
        if 70<=n<=77:change=f'tile dependent wave shift {n-69}'
        if 78<=n<=85:change=f'whole tile permutation stride {(5,7,11,13,17,19,23,25)[n-78]}'
        if 90<=n<=105:change=f'single segment scale {(n-90)%4+1} '+('weight-first' if (n-90)&4 else 'activation-first')
        with p.open('a') as f: print(stamp,v,change,f'{t:.3f}','equal',keep,file=f,sep='\t')
        done.add(v)
