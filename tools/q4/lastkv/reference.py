# SPDX-License-Identifier: AGPL-3.0-only
"""Single-consumer CPU oracle. Debug only; not a host-KV fallback."""
import json
from pathlib import Path
import numpy as np
from .prepare import header


def tensors(path):
    path=Path(path)
    with path.open("rb") as f:
        h,base=header(f)
    result={}
    for name,e in h.items():
        if name=="__metadata__":
            continue
        lo,hi=e["data_offsets"]; shape=tuple(e["shape"])
        if e["dtype"]!="F32" or lo<0 or int(np.prod(shape))*4!=hi-lo or base+hi>path.stat().st_size:
            raise ValueError(f"{name}: invalid float32 tensor")
        result[name]=np.memmap(path,dtype="<f4",mode="r",offset=base+lo,shape=shape)
    return result


def normalized(x):
    return x/np.sqrt((x*x).mean(-1, keepdims=True)+1e-6)


def rms(x):
    return np.sqrt((x*x).mean(-1,keepdims=True)+1e-6)


def sigmoid(x):
    return np.exp(-np.logaddexp(0.,-x))


def project_q(q,w):
    """q [Q,D] post-RoPE, grouped evenly over two KV heads; returns [Q,2,D]."""
    h,d=q.shape; group=np.arange(h)//(h//2)
    a,b=w["mk_rope_a_hi"],w["mk_rope_b_hi"]; half=a.shape[-1]
    g=2*half; n=d-g
    x,y=q[:,:half],q[:,half:g]
    a=a[:,group,:].transpose(1,0,2); b=b[:,group,:].transpose(1,0,2)
    no=w["mk_nope_hi"].reshape(2*n,2,n)[:,group,:].transpose(1,0,2)
    z=np.einsum("hij,hj->hi",no,q[:,g:])
    if "dynq_w1" in w:
        u=normalized(q[:,g:]); k=np.einsum("hi,hij->hj",u,w["dynq_w1"])
        v=np.einsum("hi,hij->hj",u,w["dynq_w3"])
        adj=np.einsum("hi,hij->hj",k*sigmoid(k)*v,w["dynq_w2"])
        z=z+np.tanh(adj)*rms(z)
    return np.concatenate((a*x[:,None]+b*y[:,None],a*y[:,None]-b*x[:,None],z.reshape(h,2,n)),axis=-1)


def combine(own,don,q,gate,w):
    h,d=q.shape; group=np.arange(h)//(h//2); n=2*w["mk_rope_a_hi"].shape[-1]
    v=don.reshape(h,2*d)
    p=w["mv_hi"].reshape(2*d,2,d)[:,group,:].transpose(1,0,2)
    lin=np.einsum("hi,hij->hj",v,p)
    if "dyno_w1" in w:
        a=np.einsum("hi,hij->hj",normalized(v),w["dyno_w1"])
        b=np.einsum("hi,hij->hj",normalized(q[:,n:]),w["dyno_wq"])
        adj=np.einsum("hi,hij->hj",a*sigmoid(a)*b,w["dyno_w2"])
        lin=lin+np.tanh(adj)*rms(lin)
    return (own+lin)*sigmoid(gate)


def route(qpos, keys, chunk, sink):
    k=np.asarray(keys)
    if (chunk<=0 or sink<0 or k.ndim!=1 or k.dtype.kind not in "iu" or not len(k)
            or np.any(k<0) or np.any(k>qpos) or np.any(k[1:]<=k[:-1])):
        raise ValueError("expected strictly increasing causal selected positions")
    return (k>=sink)&(qpos-k>=chunk)


def step(qpos,selected,q,gate,own_k,own_v,don_k,don_v,w,chunk,sink):
    """Cache inputs [N,2,D] already gathered by this layer's own sparse selection.
    Caller must not fetch overwritten consumer rows for far positions. Only access
    the relevant partition; NaN poison in the other partition is allowed.
    """
    far=route(qpos,selected,chunk,sink)
    h,d=q.shape; group=np.arange(h)//(h//2)
    qd=project_q(q,w)
    scores=np.empty((h,len(far)),np.float64)
    scores[:,~far]=np.einsum("hd,nhd->hn",q,own_k[~far][:,group,:])
    scores[:,far]=np.einsum("had,nad->hn",qd,don_k[far])
    scores/=np.sqrt(d); scores-=scores.max(axis=1,keepdims=True)
    p=np.exp(scores); p/=p.sum(axis=1,keepdims=True)
    own=np.einsum("hn,nhd->hd",p[:,~far],own_v[~far][:,group,:])
    don=np.einsum("hn,nad->had",p[:,far],don_v[far])
    return combine(own,don,q,gate,w)
