# SPDX-License-Identifier: AGPL-3.0-only
"""Simulate a single changed gate/up format on listed addresses; all other launches unchanged."""
from pathlib import Path
import struct,sys,os,subprocess,json
import numpy as np
import hy41_down_sim as sim
import card,isa
root=Path(os.environ['HY_BUILDS']); D=root/'astra3'; arm=sys.argv[1]
fmt=int(sys.argv[2]); layer,count={23:(36,12),21:(24,11),22:(10,9),18:(17,3),16:(3,5)}[fmt]
name=f'vj_hy41_gu_s64_rows_{fmt}_o'
order=os.environ.get('ROW_ORDER','0123')
assert sorted(order)==list('0123')
suffix='' if order=='0123' else '-'+order
ref=D/(f'gbase{fmt}'+suffix); dest=D/(arm+suffix); dest.mkdir(exist_ok=True)
mod=(root/'split9/engg/mod' if dest==ref else D/arm)/(name+'.hsaco')
print(card.version(),arm,name,file=sys.stderr,flush=True)
with (root/f'ffn/rows/gu{layer}.bin').open('rb') as f:
    magic,l,bb,n=struct.unpack('<4sIII',f.read(16)); assert magic==b'ROWS' and l==layer
    names=[struct.unpack('<16sQ',f.read(24)) for i in range(n)]
    data={s.rstrip(b'\0'):f.read(z) for s,z in names}
ids=np.frombuffer(data[b'ids'],'u4').reshape(4,16)
ex=np.frombuffer(data[b'experts'],'u4'); assert set(ids.ravel())==set(ex)
raw=data.pop(b'raw'); assert len(raw)==len(ex)*512*12*bb
packed=np.frombuffer(subprocess.check_output([D/'gpack',str(fmt),str(bb)],input=raw),'u1').reshape(len(ex),-1); del raw
rng=np.random.default_rng(layer)
u=rng.normal(0,.35,(4,1536)).astype('f4'); wt=rng.uniform(.01,.3,(4,16)).astype('f4')
perm=list(map(int,order))
ids,u,wt=ids[perm],u[perm],wt[perm]
code=isa.Code(str(mod)); results=[]
for k in (2,3,4):
    regions=[]; listings={}
    for line in (root/f'split9/krow/e{k}.txt').read_text().splitlines():
        a=line.split()
        if a[0]=='MEM':
            x,z=map(int,a[2:]); regions.append((x,x+z))
        elif a[3]==name:
            args=bytes.fromhex(a[8]); *ptr,stride,step,clamp,rows,gx,abi=struct.unpack('<9Q2If3I',args)
            assert (rows,gx,step,abi)==(k,768*k,1536,0x47555234) and not ptr[6] and stride==packed.shape[1]
            assert a[5:8]==[str(gx),'1','128']
            for x,z in zip(ptr,[512*stride,520,k*6144,k*64,1572864,8192,0,k*32768,k*64]):
                assert not z or (x and any(lo<=x and x+z<=hi for lo,hi in regions)),(x,z)
            listings[int(a[2])]=(args,ptr)
    assert len(listings)==count
    args,ptr=listings[layer]; lst,counts=sim.dr_list(ids,k)
    z=lambda n:np.zeros(n,'u1')
    sync=z(8192); x=z(k*32768); b=z(k*64)
    # Distinct output poisons expose dropped stores even if the answer is zero.
    b.fill(0xa5 if dest==ref else 0x5a)
    x.fill(0xff if dest==ref else 0xfe)
    mem=[(p,a) for p,a in zip(ptr,[None,lst.view('u1'),u[:k].view('u1').ravel(),wt[:k].view('u1').ravel(),z(1572864),sync,None,x,b]) if a is not None]
    mem.extend((ptr[0]+int(e)*stride,v) for e,v in zip(ex,packed))
    r=card.launch(code,name,args,(gx*128,1,1),(128,1,1),mem,dry=False,threads=2,par={'dram':520.})
    assert not card.soft.last[0] and not sync[:2304].any() and not sync[4352:].any()
    assert x.any() and np.isfinite(x.view('f2')).all()
    bits=x.tobytes()+b.tobytes(); file=f'{k}.bin'; (dest/file).write_bytes(bits)
    assert bits==(ref/file).read_bytes(),'differ'
    print(k,counts,r['us'],r['l2_b'],r['dram_b'],'equal',file=sys.stderr,flush=True); results.append(r['us'])
(dest/'gu.json').write_text(json.dumps(results)); base=json.loads((ref/'gu.json').read_text())
print('%.3f'%(12294+count*sum(n*(a-b) for n,a,b in zip((16,14,31),results,base))/75))
