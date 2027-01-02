#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Check every other Q8s launch in candidate rows_kN on real packed weights."""
from pathlib import Path
import hashlib,os,struct,sys
import numpy as np
import hy41_down_sim
import card,isa,gguf_slice
R=Path(os.environ['HY_BUILDS']); D=R/'astra3'; E=R/'split9/engg/mod'
model=Path(os.environ['HY_PART1']); assert (model.parent/'VERIFIED-PART1').is_file()
hdr=gguf_slice.parse_gguf_header(str(model)); tensors={t.name:t for t in hdr.tensors}

def packed(name,rows,cols):
    t=tensors[name]; assert t.ggml_type==8 and t.dims[0]>=cols and t.dims[1]>=rows
    with model.open('rb') as f:
        f.seek(hdr.data_offset+t.offset)
        q=np.fromfile(f,'u1',rows*t.dims[0]//32*34).reshape(rows,-1,34)[:,:cols//32]
    q=q.reshape(rows//64,64,cols//64,2,34).transpose(0,2,1,3,4)
    w=np.empty((rows//64,cols//64,4352),'u1')
    w[:,:,:256]=q[:,:,:,:,:2].reshape(rows//64,cols//64,256)
    w[:,:,256:]=q[:,:,:,:,2:].reshape(rows//64,cols//64,64,4,16).transpose(0,1,3,2,4).reshape(rows//64,cols//64,4096)
    return w.ravel()

for v in sys.argv[1:]:
    k=int(v[1]); fn=f'rows_k{k}.hsaco'; modules=[isa.Code(str(d/fn)) for d in (E,D/v)]
    alloc=[]; dense=iter(('ffn_gate','ffn_up','ffn_down')); n=0
    for line in (R/f'split9/krow/e{k}.txt').read_text().splitlines():
        p=line.split(); l=int(p[2])
        if p[0]=='MEM': alloc.append((l,l+int(p[3])));continue
        if 'rows_q8s' not in p[3] or p[4]=='out': continue
        assert p[4] in ('dense','engram')
        stem=next(dense) if p[4]=='dense' else 'engram_kv'
        name=f'blk.{l}.{stem}.weight'; args=bytes.fromhex(p[8]); a=struct.unpack('<9Q14I',args)
        b=int(p[7]); rows=int(p[5])*64; cols=a[18]*64
        assert a[17]==1 and a[9]*64==a[13]==rows and a[21]>=cols and a[19]*(b//64)+a[20]==a[18]
        w=packed(name,rows,cols); x=np.random.default_rng(42+n).normal(0,.15,(k,a[21])).astype('f4').view('u1').ravel()
        for ptr,z in [(a[0],w.size),(a[4],k*rows*4),(a[8],x.size)]: assert any(lo<=ptr and ptr+z<=hi for lo,hi in alloc)
        digests=[]; times=[]
        for m,poison in zip(modules,(0xff,0xfe)):
            y=np.full(k*rows*4,poison,'u1'); mem=[(a[0],w),(a[4],y),(a[8],x)]
            r=card.launch(m,p[3],args,(int(p[5])*b,1,1),(b,1,1),mem,dry=False,threads=2,par={'dram':520.})
            assert not card.soft.last[0] and np.isfinite(y.view('f4')).all() and y.any()
            digests.append(hashlib.sha256(y).digest()); times.append(round(r['us'],3))
        assert digests[0]==digests[1],(name,'differ')
        print(card.version(),v,name,times,'equal',flush=True); n+=1
    assert n==7
