// SPDX-License-Identifier: AGPL-3.0-only
// Replay the actual body on Wave64 coroutines. Check W11 rms+rope and
// independently normalized h/e, including the slot-0 correction seed.
#include "vjt_emu.hpp"
#include <algorithm>
#include <random>
#include <math.h>
#define VJ_B6_EMU
#define __shared__ static
#define __device__
#define __forceinline__ inline
#define __global__
#define __launch_bounds__(...)
#define __float2int_rn(v) int(nearbyintf(v))
#undef __shfl_xor
#define __shfl_xor(v,i) ::vjt_emu::shfl_xor(v,i,64)
inline float rsqrtf(float x) { return 1.f/sqrtf(x); }
#include "ops/kernels/vj_dfly2_norm.hip"
using Vec=std::vector<float>;
namespace {
Vec rms(const float* x,const Vec& w,unsigned n) {
    double ss=0;
    for (unsigned i=0;i<n;i++) ss+=double(x[i])*x[i];
    Vec y(n);
    for (unsigned i=0;i<n;i++) y[i]=float(x[i]*w[i]/sqrt(ss/n+1e-20));
    return y;
}
}
int main() {
    std::mt19937 rng(43);
    Vec x(6*5120),e(5120),w(5120),w2(5120),freq(32),phase(6*64),s(10240/32),y(6*5120);
    std::vector<int8_t> q(10240);
    for (auto v:{&x,&e,&w,&w2,&freq}) for (auto& f:*v) f=float(int(rng()%2049)-1024)/512;
    auto launch=[&](Norm a) {
        assert(a.ready());
        vjt_launch({a.groups(),1,1},256,[&]{vj_dfly2_norm(a);});
    };
    auto check=[&](const Vec& want,unsigned off) {
        for (unsigned i=0;i<want.size();i+=32) {
            float peak=0;
            for (unsigned j=0;j<32;j++) peak=std::max(peak,std::abs(want[i+j]));
            float scale=s[(off+i)/32];
            assert(std::abs(127*scale-peak)<3e-6f);
            for (unsigned j=0;j<32;j++) assert(std::abs(want[i+j]-q[off+i+j]*scale)<=.501f*scale+3e-6f);
        }
    };
    Norm a{uintptr_t(x.data()),uintptr_t(w.data()),uintptr_t(e.data()),uintptr_t(w2.data()),
           uintptr_t(q.data()),uintptr_t(s.data()),uintptr_t(y.data()),uintptr_t(freq.data()),uintptr_t(phase.data()),
           Norm::qkv,6,1792,1048570,0,0};
    for (unsigned trial=0;trial<7;trial++) {
        if (trial) { a.rows=1; a.stride=1856; a.slot=trial-1; }
        std::fill(phase.begin(),phase.end(),-42.f);
        launch(a);
        for (unsigned m=0;m<a.rows;m++) {
            auto in=x.data()+a.stride*m;
            check(rms(in,w,1280),m*1280);
            auto want=rms(in+1280,w2,512);
            unsigned slot=a.slot+m;
            for (unsigned j=0;j<32;j++) {
                float angle=(a.pos+slot)*freq[j],si=sinf(angle),co=cosf(angle);
                assert(phase[64*slot+2*j]==co && phase[64*slot+2*j+1]==si);
                unsigned i=448+j*2;
                float left=want[i],right=want[i+1];
                want[i]=left*co-right*si; want[i+1]=left*si+right*co;
            }
            for (unsigned j=0;j<512;j++) assert(std::abs(y[512*slot+j]-want[j])<4e-6f);
        }
        for (unsigned i=0;i<6;i++) if (i<a.slot || i>=a.slot+a.rows) assert(phase[64*i]==-42.f);
    }
    a.mode=Norm::pair; a.stride=5120;
    launch(a); check(rms(x.data(),w,5120),0); check(rms(e.data(),w2,5120),5120);
    a.mode=Norm::final_rms; a.rows=6;
    std::fill_n(x.data(),5120,0);
    launch(a);
    for (unsigned m=0;m<6;m++) {
        auto want=rms(x.data()+m*5120,w,5120);
        for (unsigned j=0;j<5120;j++) assert(std::abs(want[j]-y[m*5120+j])<4e-6f);
    }
}
