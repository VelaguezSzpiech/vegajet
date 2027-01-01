# SPDX-License-Identifier: AGPL-3.0-only
"""Standalone consumer operator harness. GPU mode is for an explicitly reserved test rig."""
import ctypes as C
import ctypes.util
from pathlib import Path
import subprocess
import numpy as np
from .reference import route

INTS="heads dim rotary rank first_head count_heads position selected_count chunk sink ring packed own_heads own_first".split()
PTRS="ids q gate ok ov dk dv nope ra rb mv qw1 qw3 qw2 ow1 owq ow2 scores out".split()

class Args(C.Structure):
    _fields_=[(s,C.c_int32) for s in INTS]+[(s,C.c_void_p) for s in PTRS]


def load(build,backend):
    out=Path(build)/"consumer.so"
    src=Path(__file__).with_name("consumer.cpp")
    cmd=["c++","-std=c++17","-O2","-ffp-contract=off","-fPIC","-shared"] if backend=="cpu" else [
        "hipcc","--offload-arch=gfx906","-x","hip","-std=c++17","-O2","-ffp-contract=off","-fPIC","-shared"]
    if backend=="emu":
        src=src.with_name("emu.cpp")
        cmd=["c++","-std=c++20","-O2","-ffp-contract=off","-fPIC","-shared","-I"+str(src.parents[3])]
    subprocess.run([*cmd,str(src),"-o",str(out)],check=True)
    lib=C.CDLL(str(out))
    f=getattr(lib,"vj_lastkv_consumer_"+({"cpu":"cpu","emu":"emu","hip":"gpu"}[backend]))
    f.argtypes=[C.POINTER(Args)]; f.restype=C.c_int
    return f


def run(fn,backend,pos,keys,q,gate,ok,ov,dk,dv,w,chunk,sink,ring,*,packed=False,first=0,count=None,own_first=0,own_heads=2):
    # This boundary checks host shapes before constructing either device or CPU pointers.
    h,d=q.shape
    count=h-first if count is None else count
    rot=w["mk_rope_a_hi"].shape[-1]*2; n=d-rot
    r=w["dynq_w1"].shape[-1] if "dynq_w1" in w else 0
    route(pos,keys,chunk,sink)
    if not (0<=pos<2**31 and 2<=h and not h%2 and 0<=first<first+count<=h and
            0<rot<d<=256 and 0<=r<=128 and ring>=chunk and
            1<=own_heads<=2 and 0<=own_first<own_first+own_heads<=2 and
            own_first<=first//(h//2) and (first+count-1)//(h//2)<own_first+own_heads and
            (not packed or d==256)):
        raise ValueError("invalid native consumer geometry")
    dims={"q":(count,d),"gate":(count,d),"nope":(2*n,2*n),"ra":(2,2,rot//2),"rb":(2,2,rot//2),"mv":(2*d,2*d)}
    arrays={"q":q[first:first+count],"gate":gate[first:first+count],"nope":w["mk_nope_hi"],
            "ra":w["mk_rope_a_hi"],"rb":w["mk_rope_b_hi"],"mv":w["mv_hi"]}
    for key,src,shape in (("qw1","dynq_w1",(h,n,r)),("qw3","dynq_w3",(h,n,r)),("qw2","dynq_w2",(h,r,2*n)),
                          ("ow1","dyno_w1",(h,2*d,r)),("owq","dyno_wq",(h,n,r)),("ow2","dyno_w2",(h,r,d))):
        if r:
            dims[key]=shape; arrays[key]=w[src]
    for key,v in arrays.items():
        if v.shape!=dims[key]: raise ValueError("shape mismatch: "+key)
    arrays={k:np.ascontiguousarray(v,dtype=np.float32) for k,v in arrays.items()}
    for key,v in (("ok",ok),("ov",ov),("dk",dk),("dv",dv)):
        own=key.startswith("o"); end=(260 if key.endswith("k") else 144) if packed else d
        if v.shape[1:]!=(own_heads if own else 2,end) or v.shape[0]<(sink+ring if own else pos+1):
            raise ValueError("invalid resident cache shape: "+key)
        if packed and v.dtype!=np.uint8: raise ValueError("packed storage must be bytes")
        arrays[key]=np.ascontiguousarray(v,dtype=np.uint8 if packed else np.float32)
    arrays.update(ids=np.ascontiguousarray(keys,dtype=np.int32),scores=np.empty((count,len(keys)),np.float32),
                  out=np.empty((count,d),np.float32))
    addresses={k:v.ctypes.data for k,v in arrays.items()}
    hip=None; buffers=[]
    def check(rc):
        if rc: raise RuntimeError(f"HIP error {rc}")
    try:
        if backend=="hip":
            hip=C.CDLL(ctypes.util.find_library("amdhip64") or "libamdhip64.so")
            for name,v in arrays.items():
                p=C.c_void_p()
                check(hip.hipMalloc(C.byref(p),C.c_size_t(v.nbytes)));buffers.append(p)
                if name not in ("scores","out"):
                    check(hip.hipMemcpy(p,C.c_void_p(v.ctypes.data),C.c_size_t(v.nbytes),1))
                addresses[name]=p.value
        args=Args(h,d,rot,r,first,count,pos,len(keys),chunk,sink,ring,int(packed),own_heads,own_first,
                  *[addresses.get(k) for k in PTRS])
        rc=fn(C.byref(args))
        if rc: raise RuntimeError(f"consumer rejected/failed ({rc})")
        if hip:
            v=arrays["out"];check(hip.hipMemcpy(C.c_void_p(v.ctypes.data),C.c_void_p(addresses["out"]),C.c_size_t(v.nbytes),2))
        return arrays["out"]
    finally:
        if hip:
            for p in buffers: hip.hipFree(p)
