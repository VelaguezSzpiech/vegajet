# order.py   weighted latents: the built kernel in the simulator against run_vals_emu of the flow test (the function cut out of the test's source), bit by bit
import os,sys,struct,re,ctypes,subprocess,hashlib; sys.path[:0]=['/srv/dev/projects/irongate/sim']; import numpy as np,card,isa
W='/srv/dev-bulk/builds/hy41/split9/'; O=W+'p128/dense/'; M=sys.argv[1]; NEW=isa.Code(M); print('module',hashlib.sha256(open(M,'rb').read()).hexdigest(),flush=True)
s=open(W+'pw/tests/test_hy41_prefill_flow.cpp').read(); a=s.index('static int g_lat_plant'); fn=s[a:s.index('static_assert(sizeof(pf::LatentV2KA)',a)]
open(O+'order.cpp','w').write('''#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <immintrin.h>
namespace pf { struct Launch { uint32_t gx, gy; uint8_t ka[512]; }; }
struct VjHy41ValsArgs { uint64_t cache, e, f, lat, scratch, count; uint32_t pos, nh, W, sparse, chunk, chunks; };
template <class T> T unpack(const pf::Launch& l) { T t; std::memcpy(&t, l.ka, sizeof t); return t; }
__attribute__((target("f16c"))) static float vj_h2f(uint32_t v) { return _cvtsh_ss((uint16_t)v); }
'''+fn+'''extern "C" void go(uint32_t gx, uint32_t gy, const void* ka, int plant) { pf::Launch l{gx, gy, {}}; std::memcpy(l.ka, ka, 72); g_lat_plant = plant; run_vals_emu(l); }''')
subprocess.run(['/opt/rocm-6.4.1/lib/llvm/bin/clang++','-std=c++20','-O2','-mf16c','-mavx2','-w','-shared','-fPIC',O+'order.cpp','-o',O+'order.so'],check=True); go=ctypes.CDLL(O+'order.so').go; bad=0
for sp,pos,nh,N,chunk in ((0,5120,22,64,128),(0,0,22,64,128),(0,448,22,64,128),(0,512,22,64,128),(1,1984,11,64,128),(1,64,11,64,128),(0,5120,22,128,128),(1,1920,11,128,128)):
    G=N//32; WW=(pos+N+63)//64 if sp else 9; seen=pos+N if sp else min(pos+N,544); K=-(-seen//chunk); r=np.random.default_rng(pos+N); rows=pos+N if sp else 1024
    cache=r.normal(0,1,rows*576).astype('f2'); e=r.random((G,nh,WW*64,32)).astype('f4'); f=(r.random((G,nh,WW,32))*.01).astype('f4'); P=np.arange(WW*64)
    for g in range(G):
        p0=pos+g*32; first=0 if sp or p0<512 else p0-512; p=first+P
        for t in range(32): e[g,:,~((p<=p0+t)&(bool(sp)|(p+512>p0+t))),t]=0
    out=[]
    for who in ('sim','order','plant'):
        lat=np.full(G*nh*512*32,np.nan,'f4'); cnt=np.zeros(G*nh*8,'u4'); A=[cache,e,f,lat,np.zeros(G*nh*512*32*K,'f4'),cnt]; at=[]; mem=[]; q=0x100000000
        for x in A: at.append(q); mem.append((q,x.reshape(-1).view('u1'))); q=(q+x.nbytes+0x3fffff)&~0x1fffff
        if who=='sim': x=card.launch(NEW,'vj_hy41_pre_vals_'+('sparse' if sp else 'wparts'),struct.pack('<6Q6I',*at,pos,nh,WW,sp,chunk,K),(nh*512,G*K,1),(64,1,1),mem,dry=False,threads=1,par=dict(dram=520.)); us=x['us']
        else: go(nh*8,G*K,struct.pack('<6Q6I',*(y.ctypes.data for y in A),pos,nh,WW,sp,chunk,K),0 if who=='order' else 4)
        out.append(lat); assert not cnt.any(),'counter left'
    d=int((out[0].view('u4')!=out[1].view('u4')).sum()); z=int((out[0].view('u4')!=out[2].view('u4')).sum()); bad+=d>0 or not z
    print(f"{'sparse' if sp else 'window'} pos {pos} rows {N} heads {nh} pieces {K} of {chunk}: {us:.1f} us SIMULATED, {d} of {lat.size} results differ, with a planted error {z}",flush=True)
print('PASS order' if not bad else 'WRONG order')
