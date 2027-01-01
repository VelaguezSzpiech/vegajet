# SPDX-License-Identifier: AGPL-3.0-only
"""Run the native LastKV operator against publisher goldens and/or trained adapter rows."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
from . import native, reference as ref
from .prepare import checked,header,ACTIVE,REV

GOLDEN="80726a7dc3715b062339d59f451ed2b57f4ce626f8a25d0f42975244c2f30e72"


def case3(fn,backend,path):
    checked(path,GOLDEN); t=ref.tensors(path)
    w={k:t[k] for k in ("mk_nope_hi","mk_rope_a_hi","mk_rope_b_hi","mv_hi")}
    ko,vo,kd,vd=[t[k][0].transpose(1,0,2) for k in ("k_own","v_own","k_don","v_don")]
    ok=np.empty_like(ko[:20]);ov=np.empty_like(ok)
    err=0.; oracle_err=0.; negative=0.
    for i in range(len(ko)):
        slot=i if i<4 else 4+(i-4)%16
        ok[slot]=ko[i];ov[slot]=vo[i]
        q=t["q"][0,:,i];gate=t["gate"][0,:,i]; ids=np.arange(i+1)
        got=native.run(fn,backend,i,ids,q,gate,ok,ov,kd,vd,w,16,4,16)
        expected=t["o_gated"][0,:,i]
        oracle=ref.step(i,ids,q,gate,ko[:i+1],vo[:i+1],kd[:i+1],vd[:i+1],w,16,4)
        if not (np.isfinite(got).all() and np.isfinite(oracle).all()): raise AssertionError("nonfinite golden result")
        err=max(err,float(np.max(np.abs(got-expected))))
        oracle_err=max(oracle_err,float(np.max(np.abs(oracle-expected))))
        if i==len(ko)-1:
            corrupt=native.run(fn,backend,i,ids,q,gate,ok,ov,kd[:,::-1],vd[:,::-1],w,16,4,16)
            negative=float(np.max(np.abs(corrupt-expected)))
    if not(err<2e-5 and oracle_err<2e-5 and negative>1e-3):
        raise AssertionError((err,oracle_err,negative))
    return dict(publisher_queries=len(ko),max_abs=err,numpy_max_abs=oracle_err,swapped_heads_error=negative)


def packed_reference(rows,key):
    # Decode the exact signed little-endian VegaJet K8/V4 layout. Deliberately
    # nontrivial half scales and sign nibbles exercise both cache heads.
    if key:
        s=rows[...,256:258].copy().view("<f2").astype(np.float32)
        return rows[...,:256].view(np.int8)*s
    s=rows[...,128:].copy().view("<f2").astype(np.float32).repeat(32,axis=-1)
    b=rows[...,:128]; v=np.stack((b&15,b>>4),axis=-1).reshape(*b.shape[:-1],256).astype(np.int16)
    return np.where(v<8,v,v-16)*s


def trained(fn,backend,path):
    with path.open("rb") as f: h,_=header(f)
    meta=json.loads(h["__metadata__"]["vj.lastkv"])
    if meta["checkpoint_revision"]!=REV or meta["chunk"]!=2048 or meta["sink"]!=1024:
        raise ValueError("not a supported Preview sidecar")
    t=ref.tensors(path); layers=meta["consumers"]
    gen=np.random.default_rng(5150); q=gen.normal(0,.35,(16,256)).astype("f4")
    gate=gen.normal(size=q.shape).astype("f4"); pos=5120; sink=1024; chunk=2048; ring=chunk*2+8
    ids=np.array([0,1,2,3,1024,1025,1026,1027,3072,3073,3074,3075,5120])
    slots=np.where(ids<sink,ids,sink+(ids-sink)%ring)
    far=ref.route(pos,ids,chunk,sink); compact=[]
    def cache(own,key):
        n=sink+ring if own else pos+1; at=slots[~far] if own else ids[far]
        raw=np.zeros((n,2,260 if key else 144),np.uint8)
        block=gen.integers(0,256,(len(at),2,raw.shape[-1]),dtype=np.uint8)
        ns=1 if key else 8; off=256 if key else 128
        scales=gen.choice(np.array([.0078125,-.015625,.03125],dtype="<f2"),(len(at),2,ns))
        block[...,off:off+2*ns]=scales.view(np.uint8)
        raw[at]=block
        rows=np.full((len(ids),2,256),np.nan,np.float32)
        rows[~far if own else far]=packed_reference(block,key)
        compact.append(rows); return raw
    ok,ov,dk,dv=[cache(own,key) for own,key in ((1,1),(1,0),(0,1),(0,0))]
    err=0.; dyn_delta=0.
    for l in layers:
        w={k:t[f"layer.{l}.{k}"] for k in ACTIVE}
        expected=ref.step(pos,ids,q,gate,*compact,w,chunk,sink)
        linear=ref.step(pos,ids,q,gate,*compact,{k:v for k,v in w.items() if not k.startswith("dyn")},chunk,sink)
        dyn_delta=max(dyn_delta,float(np.max(np.abs(expected-linear))))
        parts=[native.run(fn,backend,pos,ids,q,gate,ok[:,a:a+1],ov[:,a:a+1],dk,dv,w,chunk,sink,ring,
                          packed=True,first=8*a,count=8,own_first=a,own_heads=1) for a in range(2)]
        if not all(np.isfinite(x).all() for x in [expected,linear,*parts]): raise AssertionError("nonfinite packed result")
        if backend=="emu":
            x=expected.reshape(-1,32); exact_scale=np.max(np.abs(x),axis=-1,keepdims=True)/127
            c=x/np.where(exact_scale!=0,exact_scale,1)
            expected=(np.sign(c)*np.floor(np.abs(c)+.5)*exact_scale.astype("f2").astype("f4")).reshape(expected.shape)
        err=max(err,float(np.max(np.abs(np.concatenate(parts)-expected))))
    if not(err<5e-4 and dyn_delta>1e-5): raise AssertionError((err,dyn_delta))
    return dict(trained_layers=len(layers),packed=True,split_local_heads=True,max_abs=err,dynamic_negative_delta=dyn_delta)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--case3",type=Path);p.add_argument("--sidecar",type=Path)
    p.add_argument("--backend",choices=("cpu","emu","hip"),default="cpu");a=p.parse_args()
    if not (a.case3 or a.sidecar):p.error("pass --case3 and/or --sidecar")
    if a.backend=="emu" and a.case3: p.error("the engine SIMT backend requires real packed 256-D --sidecar (publisher toy geometry: use cpu/hip)")
    with tempfile.TemporaryDirectory() as b:
        fn=native.load(b,a.backend); result={"backend":a.backend,"full_model_logits_verified":False}
        if a.case3:result["golden"]=case3(fn,a.backend,a.case3)
        if a.sidecar:result["adapter"]=trained(fn,a.backend,a.sidecar)
        print(json.dumps(result,indent=2))
