"""Offline only. Price stored short draft anchors at M3 long verification costs.
Not measured long agent acceptance. No copy bypass on these anchors.
"""
from pathlib import Path
import re, numpy as np
R=Path(__file__).resolve().parents[2]
log=(R/'spd/work/cards/cert-bab54646-deep.log').read_text()
profiles=[]
for block in log.split('MEASURED SPEC entry ')[1:]:
    n,r,us=map(float,re.search(r'(\d+) tokens in (\d+) rounds, ([.\d]+) us',block).groups())
    widths=np.array(list(map(int,block.split(' rows: ')[1].split(';')[0].split())))
    acc=np.array(list(map(int,block.split(' accepted: ')[1].splitlines()[0].split())))
    assert widths.sum()==acc.sum()==r and acc@np.arange(1,5)==n
    costs=np.zeros(4)
    for w,c in re.findall(r'MEASURED VERIFY entry 0 case \S+ rows (\d): .*?median (\d+),',block): costs[int(w)-1]=int(c)
    assert (costs[widths>0]>0).all()
    extra=(us*n-widths@costs)/r
    profiles.append((n,r,costs,extra,us))
assert len(profiles)==9

def anchors(text):
    z=np.load(R/f'ffn/work/verify/accept-draft_{text}.npz')
    runs=np.split(np.arange(len(z['anchors'])),np.flatnonzero(np.diff(z['anchors'])!=1)+1)
    for run in runs:
        i=0
        while i<len(run):
            at=run[i]; limit=min(3,len(run)-i-1)
            prod=np.cumprod(z['conf'][at,:limit],dtype=np.float32)
            m=int(np.cumprod(prod>=np.float32(.8)).sum())
            n=1+int(np.cumprod(z['tokens'][at,:m]==z['truth'][at,:m]).sum())
            yield m,n
            i+=n
for i,name in enumerate(('64K','200K','980K')):
    first,follow,raw=profiles[i*3:i*3+3]
    for typ,(n,r,cost,extra,us) in zip(('first','follow','raw'),(first,follow,raw)):
        print(name,typ,'verify us',cost,'residual us',round(extra),'actual tokens/round',round(n/r,3),'break-even vs raw',round(n*us/r/raw[-1],3))
    for t in ('code','tool'):
        seq=list(anchors(t)); widths=np.bincount([k for k,_ in seq],minlength=4)
        n=sum(a for _,a in seq)
        proxy=follow[2]@widths+len(seq)*follow[3]
        print(name,t,'rounds',widths,'tokens',n,'proxy tok/s',round(1e6*n/proxy,1),'break-even extra us/round',round((raw[-1]*n-widths@follow[2])/len(seq)))
