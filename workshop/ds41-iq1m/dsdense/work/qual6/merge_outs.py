# Build combined out dir from multiple survey outputs, choosing the longest capture per domain.
import sys, shutil
from pathlib import Path
srcdirs=[Path(x) for x in sys.argv[1:-1]]; dst=Path(sys.argv[-1]); dst.mkdir(parents=True,exist_ok=True)
names=['time','text','code','maths','prose','thinking','german','tool-calls']
best={}; sources={}
for sd in srcdirs:
    seg={x[0]:x for x in (l.split() for l in (sd/'segments').read_text().splitlines())}
    # partial survey (heat stop) may lack trailing segments
    # load all trace rows by (pos,layer)
    rows={}
    for line in (sd/'all.trace').open():
        a=list(map(int,line.split())); rows[(a[0],a[1])]=a[2:]
    # time/text can take from any
    for n in names:
        if n not in seg: continue
        first,count=int(seg[n][1]),int(seg[n][2])
        if n in ('time','text'): key=(n,1); data=None
        if n not in best or count>best[n]:
            if n in ('time','text'):
                best[n]=count; sources[n]=sd; continue
            toks=[]
            for p in range(count):
                tok=[rows[(first+p,l)] for l in range(40)]
                toks.append(tok)
            best[n]=count; sources[n]=sd; best[n+'_tok']=toks
# write combined segments contiguous starting from 0
pos=0; lines=[]; trace=open(dst/'all.trace','w')
# time/text traces are not needed by analyze.py except it validates; put 0 counts? analyze expects all.trace rows for domains only but trace currently missing time/text; we'll write domains only and analyzer reads by segments.
for n in names:
    cnt=1 if n in ('time','text') else best[n]
    # use 8 for time/text? analyzer ignores; but segments assert names; preserve 8
    if n in ('time','text'): cnt=8
    lines.append(f'{n} {pos} {cnt}'); pos+=cnt
    if n not in ('time','text'):
        for p,tok in enumerate(best[n+'_tok']):
            for l,ids in enumerate(tok):
                trace.write(f'{pos-cnt+p} {l} '+' '.join(map(str,ids))+'\n')
trace.close(); (dst/'segments').write_text('\n'.join(lines)+'\n')
for n in names: print(n,best.get(n),sources.get(n))
