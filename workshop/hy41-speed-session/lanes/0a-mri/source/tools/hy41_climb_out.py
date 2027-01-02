# SPDX-License-Identifier: AGPL-3.0-only
"""Score window out in verifier: real packed Q8 weights from astra2's saved inputs."""
from pathlib import Path
import sys,os,struct,json,hashlib
import numpy as np
import hy41_down_sim
import card,isa
R=Path(os.environ['HY_BUILDS']); D=R/'astra3'; E=R/'split9/engg/mod'
v=sys.argv[1]; base=v=='obase'; dest=D/v; dest.mkdir(exist_ok=True)
ref=D/'obase/results.json'; db={'version':card.version(),'times':{},'bits':{}} if base else json.loads(ref.read_text())
assert db['version']==card.version()
print(card.version(),v,file=sys.stderr,flush=True)
# Weight addresses and extents per rank from the loader's single-row list.
weights={}; regions={}
for line in (R/'draft2/trips/dump.txt').read_text().splitlines():
    p=line.split(); c=int(p[1]); l=int(p[2])
    if p[0]=='MEM': regions.setdefault(c,[]).append((l,l+int(p[3])))
    elif p[4]=='out': weights[c,l]=struct.unpack('<4Q4I',bytes.fromhex(p[8]))

def totals():
    return [[sum(n*db['times'][f'{c}-{k}-{l}'] for l,n in ((0,12),(2,30))) for k in (2,3,4)] for c in range(3)]

def mean(t): return max(sum(n*u for n,u in zip((16,14,31),row))/75 for row in t)
if not base: before=mean(totals())
for k in (2,3,4):
    if not base and k!=int(v[1]): continue
    module=(E if base else dest)/f'rows_k{k}.hsaco'; code=isa.Code(str(module))
    alloc=[]; cases={}
    for line in (R/f'split9/krow/e{k}.txt').read_text().splitlines():
        p=line.split(); l=int(p[2])
        if p[0]=='MEM': alloc.append((l,l+int(p[3])));continue
        if p[4]!='out': continue
        name=p[3]; a=list(struct.unpack('<9Q14I',bytes.fromhex(p[8]))); b=int(p[7]); waves=b//64
        assert a[17]==1 and a[9:13]==[48]*4 and a[13]==3072 and a[21]==5632
        assert int(p[5])==48 and int(p[6])==1 and a[18]==a[19]*waves+a[20] and a[20]<waves
        assert a[0]==weights[0,l][0] and a[18]*64==weights[0,l][5]
        for ptr,z in [(a[0],48*a[18]*4352),(a[4],k*3072*4),(a[8],k*5632*4)]:
            assert any(lo<=ptr and ptr+z<=hi for lo,hi in alloc),(l,ptr,z)
        for c in range(3):
            ptr=weights[c,l][0]; size=weights[c,l][5]*3072*34//32
            assert any(lo<=ptr and ptr+size<=hi for lo,hi in regions[c])
        cases[l]=name,a,b
    assert len(cases)==42 and sum(b==1024 for _,_,b in cases.values())==30
    for l in ((2,) if not base and int(v[2:])>=70 else (0,2)):
        name,a0,b=cases[l]
        for c in range(3):
            key=f'{c}-{k}-{l}'; a=a0.copy(); w,x0,y0,_,_,cols,_,_=weights[c,l]
            # Rank zero scratch is exactly as listed. Project other scratch with
            # the rank-specific single-row arena displacement; weights are exact.
            a[0]=w; a[4]+=y0-weights[0,l][2]; a[8]+=x0-weights[0,l][1]
            a[18]=cols//64; a[19],a[20]=divmod(a[18],b//64)
            with np.load(R/f'astra2/base/{c}-{l}-3.npz') as z:
                def get(ptr,n):
                    start=max(int(i) for i in z.files if int(i)<=ptr); t=z[str(start)][ptr-start:ptr-start+n]; assert t.size==n; return t
                packed=get(w,48*a[18]*4352); vector=get(x0,cols*4).view('f4')
            x=np.zeros((k,5632),'f4'); assert np.isfinite(vector).all() and vector.any()
            for i in range(k): x[i,:cols]=np.roll(vector,13*i)
            y=np.full(k*3072,0xffffffff if base else 0xffc00001,'u4')
            mem=[(w,packed),(a[4],y.view('u1')),(a[8],x.view('u1').ravel())]
            r=card.launch(code,name,struct.pack('<9Q14I',*a),(48*b,1,1),(b,1,1),mem,dry=False,threads=2,par={'dram':520.})
            assert not card.soft.last[0] and np.isfinite(y.view('f4')).all() and y.any()
            h=hashlib.sha256(y).hexdigest(); assert base or h==db['bits'][key], 'differ'
            db['times'][key]=r['us']; db['bits'][key]=h
            print(key,name,round(r['us'],3),'equal',file=sys.stderr,flush=True)
t=totals(); print('out per card K2/3/4',t,file=sys.stderr)
if base:
    before=mean(t)
    # eng9 trace3 and trace4 both use this exact rows_k4 object. Fit the fixed
    # residual on trace3 English, validate on trace4 code; never scale deltas.
    raw=max(row[2] for row in t); residual=1038.82-raw
    assert abs(raw/1038.82-1)<.05 and abs((raw+residual)/1056.31-1)<.05
    print('K4 raw',raw,'trace3 residual',residual,'trace4 raw error',raw/1056.31-1,'corrected error',(raw+residual)/1056.31-1,file=sys.stderr)
(dest/'results.json').write_text(json.dumps(db)); print(f'{12275+mean(t)-before:.3f}')
