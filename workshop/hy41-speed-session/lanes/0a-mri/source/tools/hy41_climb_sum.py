# SPDX-License-Identifier: AGPL-3.0-only
"""Draft attention weighted sum, real FP16 history; deterministic softmax inputs."""
import os,sys,struct,json,hashlib
from pathlib import Path
import numpy as np
import hy41_down_sim,card,isa
R=Path(os.environ['HY_BUILDS']);D=R/'astra3';v=sys.argv[1];base=v=='zbase';n=int(os.getenv('POOLS','32'));assert 1<=n<=83
fn=f'sum{n}.json';db={'version':card.version(),'cases':{}} if base else json.loads((D/'zbase'/fn).read_text());assert db['version']==card.version();print(card.version(),v,file=sys.stderr)
name='vj_hy41_draft_sum4_r3';code=isa.Code(str((R/'split9/engg/mod/vj_hy41_draft_split.hsaco' if base else D/v/(name+'.hsaco'))))
kv=np.load(R/'ref/golden/exact/draft_code/kv_rows.npy',mmap_mode='r');assert kv.shape==(5,332,576)
fmt='<10Q4I';times=[0.]*3;old=[0.]*3
for line in (D/'ap.txt').read_text().splitlines():
 c,l,_,raw=line.split();c,l=int(c),int(l);a=list(struct.unpack(fmt,bytes.fromhex(raw)));h=a[12];assert a[11]==3 and h in (10,11)
 # Test all five layers on confirmation. Scores and cache are independent inputs.
 if not os.getenv('ALL_LAYERS') and l:continue
 pos=4*n-3-(n%2);a[10]=pos;a[13]=n;key=f'{c}-{l}'
 pools=np.arange(n,dtype='u4');cache=kv[l,:4*n].astype('f2').reshape(n,4,576).transpose(0,2,1).copy();assert np.isfinite(cache).all()
 cache[-1,:,3]=np.nan if n%2 else cache[-1,:,3]
 sc=np.random.default_rng(42+l+c).standard_normal((h,3,n*4),dtype='f4');sc=np.exp(sc)
 for m in range(3):sc[:,m,pos+m+1:]=0
 sc/=sc.sum(axis=-1,keepdims=True)
 out=np.zeros((h,3,576),'f4');out[:,:,:512]=np.nan
 buf=np.concatenate((sc.ravel(),out.ravel()));assert a[8]+buf.nbytes<=(a[8]>>32<<32)+(4<<20)
 mem=[(a[0],cache.view('u1').ravel()),(a[1],pools.view('u1')),(a[8],buf.view('u1'))]
 r=card.launch(code,name,struct.pack(fmt,*a),(h*32*256,1,1),(256,1,1),mem,dry=False,threads=2,par={'dram':520.})
 assert not card.soft.last[0] and np.isfinite(buf).all() and buf[sc.size:].any() and np.array_equal(buf[:sc.size],sc.ravel())
 digest=hashlib.sha256(buf).hexdigest();assert base or db['cases'][key][1]==digest,'differ'
 times[c]+=r['us'];old[c]+=r['us'] if base else db['cases'][key][0];db['cases'][key]=[r['us'],digest];print(key,n,round(r['us'],3),'equal',file=sys.stderr,flush=True)
fac=1 if os.getenv('ALL_LAYERS') else 5
print('weighted',max(old)*fac,max(times)*fac,file=sys.stderr);(D/v/fn).write_text(json.dumps(db));print(f'{12275+(max(times)-max(old))*fac:.3f}')
