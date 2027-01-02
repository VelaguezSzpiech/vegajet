#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-source wave64 Q8 GEMV replay on actual base/folded projection bytes.
Requires x86 fma/f16c, clang++, the pinned GGUF target ranges and both compiled overlays.
Activations are deterministic probes, not prompts captured on MI50. No throughput claim."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools/m5n'))
from m5n_gguf import GGUF
from m5n_oracle import q8_gemv

U32, U64 = C.c_uint32, C.c_uint64
class KA(C.Structure):
    _fields_ = [('x', U64), ('ids', U64)] + [(n,U64*4) for n in ('wq','wd','y')] + [(n,U32*4) for n in ('rows','y_stride','wg_end')] + [(n,U32) for n in ('cols','x_stride','m','x_group','nseg','rg','accumulate')] + [('scale',C.c_float)]


def build(cxx, tmp):
    # The same CPU substitution as tests/m5n_fast_emu/run.sh, scoped to this kernel.
    source=ROOT/'ops/kernels/vj_gemv_q8_body.hiph'
    old='extern __shared__ __attribute__((aligned(16))) uint8_t lds[];'
    body=source.read_text(); assert body.count(old)==1, 'source changed; re-audit the LDS shim'
    bodyfile=tmp/'ops/kernels/vj_gemv_q8_body.hiph'; bodyfile.parent.mkdir(parents=True)
    bodyfile.write_text(body.replace(old,'static __attribute__((aligned(16))) uint8_t lds[65536];'))
    so=tmp/'gemv.so'; harness=ROOT/'tests/m5n_fast_emu'
    subprocess.run([cxx,'-std=c++17','-O2','-mfma','-mf16c','-ffp-contract=on','-w','-fPIC','-shared','-fvisibility-inlines-hidden','-Wl,-Bsymbolic',
        '-I'+str(harness),'-I'+str(tmp),'-I'+str(ROOT),'-I'+str(ROOT/'tools/m5n'),'-I'+str(ROOT/'ops/kernels'),'-I'+str(ROOT/'ops/kernels/m5n'),
        '-DT_gemv','-DKERNEL_FILE="ops/kernels/vj_gemv_q8_fused.hip"',str(harness/'kernel.cpp'),'-o',str(so)],check=True)
    return so


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--base',required=True,type=Path)
    p.add_argument('--hsaco', type=Path, help='also replay this compiled gfx906 vj_gemv_q8_fused in IronGate')
    p.add_argument('--overlays',required=True,nargs=2,type=Path); p.add_argument('--cxx',default='clang++'); a=p.parse_args()
    gg=[GGUF(x) for x in [a.base,*a.overlays]]; sites=sorted(gg[1].tensors)
    if len(sites)!=29 or set(sites)!=set(gg[2].tensors) or {v.meta.get('nano.scale') for v in gg[1:]}!={'0.85','1.0'}:
        p.error('supply the two verified 29-projection R5d scale overlays')
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td); so=C.CDLL(str(build(a.cxx,tmp))); fn=so.run_vj_gemv_q8_fused
        fn.argtypes=[C.POINTER(KA),U32,U32,U32]; fn.restype=None
        if C.sizeof(KA)!=192: raise RuntimeError('wrong Q8 GEMV ABI')
        code = None; per_arm = [[],[],[]]
        if a.hsaco:
            os.environ.setdefault('SIM_NOPAUSE','1')
            sys.path.insert(0,str(ROOT/'tools/irongate')); import card, isa
            code = isa.Code(str(a.hsaco))
        rng=np.random.default_rng(20261227); cases=0; peak=0.
        for name in sites:
            (rows,k),kind,_=gg[0].tensors[name]; n=4; start=rows//2
            x=np.ascontiguousarray(rng.standard_normal(k,dtype=np.float32)/np.float32(np.sqrt(k)))
            xq=q8_gemv(x); assert kind==8 and n+start<=rows and k%32==0 and k*9//8<=65536
            for arm,g in enumerate(gg):
                shape,fmt,off=g.tensors[name]; assert shape==(rows,k) and fmt==8
                blocks=np.fromfile(g.path,dtype=np.uint8,count=n*k//32*34,offset=off+start*k//32*34).reshape(-1,34)
                q=np.ascontiguousarray(blocks[:,2:].view(np.int8)); d=np.ascontiguousarray(blocks[:,:2]).view(np.float16)
                y=np.full(n,np.nan,np.float32); ka=KA(); ka.x=x.ctypes.data; ka.wq[0]=q.ctypes.data; ka.wd[0]=d.ctypes.data; ka.y[0]=y.ctypes.data
                ka.rows[0]=ka.y_stride[0]=n; ka.wg_end[0]=ka.m=ka.nseg=ka.rg=1; ka.cols=ka.x_stride=k; ka.scale=1.
                fn(C.byref(ka),1,1,256)
                want=(q.astype(np.float32)*d.astype(np.float32)).reshape(n,k)@xq
                np.testing.assert_allclose(y,want,atol=2e-6,rtol=3e-5,err_msg=name)
                if code is not None:
                    ka.x,ka.wq[0],ka.wd[0],ka.y[0]=[0x100000000000+i*0x1000000 for i in range(4)]
                    sim_y=np.full(n,np.nan,np.float32)
                    seg=[(addr,np.ascontiguousarray(data).ravel().view(np.uint8)) for addr,data in
                        ((ka.x,x),(ka.wq[0],q),(ka.wd[0],d),(ka.y[0],sim_y))]
                    result=card.launch(code,'vj_gemv_q8_fused',bytes(ka),(256,1,1),(256,1,1),seg,
                                       lds_extra=k+k//32*4,dry=False,threads=1)
                    np.testing.assert_allclose(sim_y,want,atol=2e-6,rtol=3e-5,err_msg='compiled '+name)
                    per_arm[arm].append(result['us'])
                peak=max(peak,float(np.max(np.abs(y-want)))); cases+=1
        print(json.dumps({'scope':'CPU source-level gfx906 wave64 Q8 GEMV; synthetic activations and real sampled rows',
            'projection_sites':len(sites),'arms':len(gg),'cases':cases,'rows_per_case':n,'max_abs_error':peak,
            'irongate_version':card.version() if code is not None else None,
            'compiled_cases':sum(map(len,per_arm)),
            'max_paired_forecast_delta_us':float(np.ptp(np.asarray(per_arm),axis=0).max()) if code is not None else None}))


if __name__=='__main__': main()
