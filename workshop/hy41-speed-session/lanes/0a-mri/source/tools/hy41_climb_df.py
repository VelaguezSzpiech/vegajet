# SPDX-License-Identifier: AGPL-3.0-only
"""Draft 3x3072 verifier-independent work: same 15 launches on every round."""
from pathlib import Path
import hashlib,json,os,struct,sys
import numpy as np
import hy41_down_sim
import card,isa
R=Path(os.environ['HY_BUILDS']); D=R/'astra3'; v=sys.argv[1]; base=v=='qbase'
name='vj_hy41_draft_q8w8_3v3072'; dest=D/v; dest.mkdir(exist_ok=True)
code=isa.Code(str(R/'split9/engg/mod/vj_hy41_draft_q8.hsaco' if base else dest/(name+'.hsaco')))
layer=int(os.getenv('DF_LAYER','0')); assert 0<=layer<5
ref=D/'qbase'; file=f'df{layer}.json'; db={} if base else json.loads((ref/file).read_text()); before=0 if base else max(db['ranks'])
if not base: assert db['version']==card.version()
print(card.version(),v,file=sys.stderr,flush=True)
model=Path(os.environ['HY_DRAFT_Q8'])
if base:
    with model.open('rb') as f:
        size=struct.unpack('<Q',f.read(8))[0]; assert size<4<<20
        tensors=json.loads(f.read(size))

def pack(desc):
    n,r,c,rows=desc.split(':'); r,c,rows=map(int,(r,c,rows)); t=tensors['model.dfly_layers.'+n]
    nr,nb=t['shape']; assert t['dtype']=='U8' and nr>=r+rows and nb>=c//32*34+3264
    a=np.memmap(model,dtype='u1',mode='r',offset=8+size+t['data_offsets'][0],shape=(nr,nb))
    q=a[r:r+rows,c//32*34:c//32*34+3264].reshape(rows//64,64,48,2,34).transpose(0,2,1,3,4)
    w=np.empty((rows//64,48,4352),'u1'); w[:,:,:256]=q[:,:,:,:,:2].reshape(rows//64,48,256)
    w[:,:,256:]=q[:,:,:,:,2:].reshape(rows//64,48,64,4,16).transpose(0,1,3,2,4).reshape(rows//64,48,4096)
    return w.ravel()

ranks=[0.]*3
for line in (D/'df.txt').read_text().splitlines():
    a=line.split(); c,i,g=map(int,a[:3]); key=f'{c}-{i}'
    if i//3!=layer:continue
    args=bytes.fromhex(a[3]); values=struct.unpack('<9Q14I',args); assert len(a)==4+values[17]
    rng=np.random.default_rng(c*100+i); x=rng.normal(0,.15,(3,3072)).astype('f4')
    mem=[(values[8],x.view('u1').ravel())]; outputs=[]
    for j,part in enumerate(a[4:]):
        path=ref/f'{key}-{j}.bin'; rows=values[13+j]
        if base: pack(part).tofile(path)
        w=np.memmap(path,dtype='u1',mode='c'); assert len(w)==rows*3264
        y=np.full(rows*3,0xffffffff if base else 0xffc00001,'u4'); outputs.append(y)
        mem.extend([(values[j],w),(values[j+4],y.view('u1'))])
    r=card.launch(code,name,args,(512*g,1,1),(512,1,1),mem,par={'dram':520.},threads=2,dry=False)
    assert not card.soft.last[0] and all(np.isfinite(y.view('f4')).all() and y.any() for y in outputs)
    digest=hashlib.sha256(b''.join(y.tobytes() for y in outputs)).hexdigest()
    assert base or db[key][0]==digest,'differ'
    db[key]=[digest,r['us']]; ranks[c]+=5*r['us'];print(key,g,round(r['us'],3),'equal',file=sys.stderr,flush=True)
assert min(ranks)>0
db.update(version=card.version(),ranks=ranks); (dest/file).write_text(json.dumps(db));print('ranks',ranks,file=sys.stderr)
print(f'{12275+(0 if base else max(ranks)-before):.3f}')
