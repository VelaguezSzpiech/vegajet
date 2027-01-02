# SPDX-License-Identifier: AGPL-3.0-only
"""CPU replay of draft attention BF16 projections, real weights and launch lists."""
from pathlib import Path
import hashlib,struct,sys,os,json
import numpy as np
import hy41_down_sim
import card,isa
R=Path(os.environ['HY_BUILDS']); D=R/'astra3'; v=sys.argv[1]; base=v=='abase'
layer=int(os.getenv('DF_LAYER','0')); assert 0<=layer<5
out=D/v; out.mkdir(exist_ok=True); ref=D/'abase'; fn=f'layer{layer}.json'
print(card.version(),v,file=sys.stderr)
if base:
    model=Path(os.environ['HY_DRAFT_BF16']); db={'version':card.version()}
    with model.open('rb') as f:
        size=struct.unpack('<Q',f.read(8))[0]; assert size<4<<20
        t=json.loads(f.read(size))[f'model.dfly_layers.{layer}.self_attn.kv_b_proj.weight']
    assert t['dtype']=='BF16' and t['shape']==[32*448,512]
    raw=np.memmap(model,dtype='<u2',offset=8+size+t['data_offsets'][0],mode='r',shape=(32,448,512))
else:
    db=json.loads((ref/fn).read_text()); assert db['version']==card.version()
def total():return 5*max(sum(db[f'{c}-{op}'][0] for op in ('q','value')) for c in range(3))
if not base: before=total()
for line in (D/'ap.txt').read_text().splitlines():
    c,i,h0,ka=line.split(); c=int(c); h0=int(h0)
    if int(i)!=layer: continue
    args=bytes.fromhex(ka); *p,anchor,m,h,npool=struct.unpack('<10Q4I',args); assert m==3 and h0+h<=32
    rng=np.random.default_rng(42+layer*7+c)
    vector=lambda n:rng.normal(0,.2,n).astype('f4')
    q,rope,gate,lat=vector(3*h*256),vector(192),vector(3*h*256),vector(3*h*576)
    for op in ('q','value'):
        if not base and op!=('q' if v[0]=='a' else 'value'):continue
        key=f'{c}-{op}'; name=f'vj_hy41_draft_{op}_r3'; Q=op=='q'; cols=192 if Q else 512
        path=ref/f'{layer}-{key}.bin'
        if base:
            part=raw[h0:h0+h]; w=part[:,:192].transpose(0,2,1) if Q else part[:,192:]
            w.reshape(-1,64,cols//8,8).transpose(0,2,1,3).tofile(path)
        w=np.memmap(path,dtype='u1',mode='c'); assert len(w)==h*(512 if Q else 256)*cols*2
        y=np.full(3*h*(576 if Q else 256),0xffffffff if base else 0xffc00001,'u4')
        start=p[8]+h*m*npool*16
        mem=([(p[2],q),(p[3],w),(p[6],rope),(start,y)] if Q else [(p[4],w),(p[7],gate),(start,lat),(p[9],y)])
        code=isa.Code(str(R/'split9/engg/mod/vj_hy41_draft_split.hsaco' if base else out/(name+'.hsaco')))
        r=card.launch(code,name,args,(h*(32 if Q else 16)*256,1,1),(256,1,1),[(a,x.view('u1')) for a,x in mem],dry=False,threads=1,par={'dram':520.})
        assert not card.soft.last[0] and np.isfinite(y.view('f4')).all() and y.any()
        digest=hashlib.sha256(y).hexdigest(); assert base or digest==db[key][1],'differ'
        db[key]=[r['us'],digest]; print(key,round(r['us'],3),'equal',file=sys.stderr,flush=True)
(out/fn).write_text(json.dumps(db));print('pair',total(),file=sys.stderr);print(f'{12275+(0 if base else total()-before):.3f}')
