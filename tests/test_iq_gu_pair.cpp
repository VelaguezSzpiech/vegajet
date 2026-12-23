// SPDX-License-Identifier: AGPL-3.0-only
// CPU Wave64 launch vs the single-block traversal (ggml basis: test_iq_wave_x).
// g++ -std=c++17 -I. -Itests/iq_dense_host -Wno-attributes tests/test_iq_gu_pair.cpp
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#define VJ_DENSE_HOST_CHECK
#define __shared__ static
#define __syncthreads() do { if (tid==255) for (unsigned i=0;i<255;++i) init(lut,i); } while (0)
#include "ops/kernels/vj_ds41_iq1m_m1_f32.hip"

// Independent old compact-table path, preserving the original sum order.
static float compact(Bytes p,unsigned t,const X8& x,float acc) {
    const unsigned h=read_bytes<uint16_t>(p+34+2*(t/4));
    const unsigned idx=p[2+t]+256*((h>>(3*(t&3)))&7);
    const float dl=float(read_bytes<_Float16>(p))*float(1+2*((h>>12)&7));
    const unsigned grid=iqt::iq1s_grid_u16[idx];
    float dot=0,sx=0;
    for (unsigned j=0;j<8;++j) {
        const int trit=int((grid>>(2*j))&3)-1;
        dot=fmaf(float(trit),x.x[j],dot);
        sx+=x.x[j];
    }
    return fmaf(dl,fmaf(h&32768 ? -0.125f : 0.125f,sx,dot),acc);
}
int main() {
    // DS bpermute wraps within the wave. Check every replica, including
    // high bits leaking from the next nibble, against the byte grid.
    for (unsigned h=0;h<16;++h) for (unsigned i=0;i<2048;++i) {
        const unsigned sm=scale_entry(h);
        const float sc=float(__builtin_bit_cast(Pair,sm).y);
        const unsigned g=iqt::iq1s_grid_u16[i]^sm;
        for (unsigned j=0;j<4;++j) {
            const unsigned addr=(g<<2)>>(4*j);
            for (unsigned wave=0;wave<4;++wave) {
                const unsigned lane=64*wave+((addr>>2)&63);
                const auto p=__builtin_bit_cast(Pair,dictionary(lane));
                const unsigned bytes=iqt::iq1s_grid[i]>>(16*j);
                const float d=(h&8) ? -0.125f : 0.125f;
                const float odd=1+2*(h&7);
                assert(sc*float(p.x)==odd*(int8_t(bytes)+d));
                assert(sc*float(p.y)==odd*(int8_t(bytes>>8)+d));
            }
        }
    }
    std::mt19937 rng(1214);
    alignas(16) float x[5120];
    double err=0,norm=0;
    for (bool exact:{true,false}) for (unsigned n:{1u,3u,20u})
    for (unsigned rows:{8u,24u,512u,768u,1024u}) {
        for (auto& f:x) f=exact ? (int(rng()%2049)-1024)/1024.f : (int(rng()%2000001)-1000000)/1000000.f;
        std::vector<uint8_t> weights(2*rows*n*kBlkBytes);
        for (auto& c:weights) c=rng();
        for (unsigned j=1;j<weights.size();j+=kBlkBytes) weights[j]=0x30;
        IqSlotDesc desc[2]{};
        auto& sd=desc[1];
        sd.inter=rows;
        sd.gate_ptr=uintptr_t(weights.data());
        sd.up_ptr=sd.gate_ptr+rows*n*kBlkBytes;
        float out[2049];
        for (auto& y:out) y=123.f;
        for (unsigned b=0;b<2*n;++b) for (unsigned t=0;t<32;++t) {
            const auto p=weights.data()+b*kBlkBytes;
            const auto f=iq1_fields(weights.data(),t,b*kBlkBytes);
            assert(__builtin_bit_cast(uint16_t,f.d)==read_bytes<uint16_t>(p));
            assert(f.h==read_bytes<uint16_t>(p+34+2*(t/4)));
            assert(f.lo==p[2+t]);
        }
        IqGuM1F32Args a{uintptr_t(desc),uintptr_t(x),uintptr_t(out),256*n,2,1024,exact ? 2.f : 0.f,kAbiMagic,0};
        for (unsigned g=0;g<128;++g) {
            blockIdx={g,1};
            for (int i=255;i>=0;--i) {
                stage=0;
                threadIdx.x=i;
                GU(a);
            }
        }
        for (unsigned r=0;r<rows;++r) {
            float dots[2]{};
            for (unsigned k=0;k<2;++k) {
                float lane[32]{};
                for (unsigned t=0;t<32;++t) for (unsigned b=0;b<n;++b) {
                    const auto p=weights.data()+((k*rows+r)*n+b)*kBlkBytes;
                    lane[t]=compact(p,t,load_x(x+256*b+8*t),lane[t]);
                }
                for (unsigned d=16;d;d/=2) for (unsigned t=0;t<d;++t) lane[t]+=lane[t+d];
                dots[k]=lane[0];
            }
            const float ref=swiglu(dots[0],dots[1],a.clamp);
            if (exact) assert(!std::memcmp(&ref,out+1024+r,sizeof(ref)));
            else {
                const double delta=double(ref)-out[1024+r];
                err+=delta*delta;
                norm+=double(ref)*ref;
            }
        }
        for (unsigned i=0;i<2049;++i) if (i<1024 || i>=1024+rows) assert(out[i]==123.f);
    }
    const double rel=std::sqrt(err/norm);
    assert(rel<1e-6);
    std::printf("MEASURED PASS IQ1_S GU vs serial, dyadic exact, random FP32 rel %.3g\n",rel);
}
