# Build a draft evaluation snapshot from complete, consistent golden records only.
import sys, struct, math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'src/tools'))
import hy41_golden
root=Path('/srv/dev-bulk/builds/hy41')
case=sys.argv[1]
assert case in ('draft_en','draft_code')
src=root/'ref/golden/exact'/case
out=root/'draft'/case
out.mkdir(exist_ok=True)
with src.with_suffix('.hyg').open('rb') as f:
    assert f.read(4)==b'HYG1'
    end=4
    while True:
        h=f.read(8)
        if len(h)<8:break
        assert h[:4]==b'REC1'
        name=f.read(struct.unpack_from('<I',h,4)[0]);hdr=f.read(16)
        if len(hdr)<16:break
        layer,p,t,nd=struct.unpack('<iiII',hdr);assert nd<8
        d=f.read(8*nd)
        if len(d)<nd*8:break
        size=math.prod(struct.unpack('<'+'Q'*nd,d))*(2 if t==2 else 4)
        if len(f.read(size))<size:break
        end=f.tell()
    assert end<64*1024*1024
    f.seek(0)
    (out/'prefix.hyg').write_bytes(f.read(end))
r=hy41_golden.read(out/'prefix.hyg')
ids={}
with src.with_suffix('.experts.tsv').open() as f:
    next(f)
    for line in f:
        if not line.endswith('\n'): break
        layer,p,t,*e=map(int,line.split())
        assert len(e)==16 and ids.setdefault(p,t)==t
layers=[25,29,33,37,41]
n=0
while n in ids and ('result_norm',-1,n) in r and ('argmax',-1,n) in r and all((k,l,n) in r for k in ('kv_cmpr','k_pe') for l in layers):n+=1
assert n>7
arr=lambda k,l,p:r[k,l,p].ravel()
tok=np.array([ids[i] for i in range(n)],np.int32)
am=np.array([arr('argmax',-1,i)[0] for i in range(n)],np.int32)
prompt=arr('tokens',-1,-1)
assert n>len(prompt)+7 and np.array_equal(tok[:len(prompt)],prompt) and np.array_equal(tok[len(prompt):],am[len(prompt)-1:n-1])
for name,v in [('tokens',tok),('argmax',am),('head',np.stack([arr('result_norm',-1,i) for i in range(n)])),('kv_rows',np.stack([np.stack([np.concatenate([arr('kv_cmpr',l,i),arr('k_pe',l,i)]) for i in range(n)]) for l in layers]))]:np.save(out/(name+'.npy'),v)
print(case,'complete rows',n,'prompt',len(prompt),'first anchor',len(prompt))
