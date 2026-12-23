// SPDX-License-Identifier: AGPL-3.0-only
#include "vjt_emu.hpp"
#include <math.h>
#include <algorithm>
#include <numeric>
#include <random>
#include "core/safetensors_reader.hpp"
#define VJ_B6_EMU
#define __expf expf
#define __shared__ static
#define __device__
#define __forceinline__ inline
#define __global__
#define __launch_bounds__(...)
#define __float2int_rn(v) int(nearbyintf(v))
#undef __shfl_xor
#define __shfl_xor(v,i) ::vjt_emu::shfl_xor(v,i,64)
#include "ops/kernels/vj_dfly2_route.hip"
using Vec=std::vector<float>;
#define VA(v) uintptr_t(v.data())
int main(int argc,char** argv) {
    Vec x(6*D),z(6*128),bias(128),wt(18),col(6*D),hc(24*D);
    std::vector<uint16_t> gate(128*D);
    std::vector<unsigned> ids(18);
    std::mt19937 rng(1701);
    for (auto& f:x) f=float(int(rng()%2049)-1024)/512;
    for (auto& w:gate) w=__float_as_uint(float(int(rng()%129)-64)/4096)>>16;
    if (argc==2) {
        vegajet::SafetensorsSet st;
        assert(st.open(argv[1]));
        auto t=st.tensor("model.layers.2.ffn.gate.weight");
        assert(t && t->dtype=="BF16" && t->n_bytes==2*gate.size() && st.read(*t,gate.data()));
    }
    vjt_launch({128,1,1},256,[&]{vj_dfly2_gate({VA(x),VA(gate),VA(z)});});
    for (unsigned m=0;m<6;m++) for (unsigned e=0;e<128;e++) {
        double sum=0;
        for (unsigned i=0;i<D;i++) sum+=double(x[m*D+i])*__uint_as_float(unsigned(gate[e*D+i])<<16);
        assert(fabs(sum-z[m*128+e])<2e-5);
    }
    for (auto& b:bias) b=float(int(rng()%1000)-500)*.001f;
    for (bool ties:{false,true}) {
        if (ties) { std::fill(z.begin(),z.end(),0); std::fill(bias.begin(),bias.end(),0); }
        vjt_launch({6,1,1},256,[&]{vj_dfly2_top({VA(z),VA(bias),VA(ids),VA(wt)});});
        for (unsigned m=0;m<6;m++) {
            auto value=[&](unsigned j){return sqrt(log1p(exp(double(z[m*128+j]))));};
            unsigned order[128]; std::iota(order,order+128,0u);
            std::stable_sort(order,order+128,[&](unsigned i,unsigned j){return value(i)+bias[i]>value(j)+bias[j];});
            double sum=value(order[0])+value(order[1])+value(order[2]);
            for (unsigned j=0;j<3;j++) {
                assert(ids[m*3+j]==order[j]);
                assert(fabs(wt[m*3+j]-1.5*value(order[j])/sum)<1e-6);
            }
        }
    }
    vjt_launch({6,20,1},256,[&]{vj_dfly2_seed({VA(x),VA(x)+4*D,VA(x)+8*D,VA(x)+12*D,VA(hc),VA(col)});});
    for (unsigned i=0;i<6*D;i++) {
        float want=i<D?fmaf(x[2*D+i],x[3*D+i],x[i]):x[D+i%D];
        assert(col[i]==want);
        for (unsigned k=0;k<4;k++) assert(hc[(i/D*4+k)*D+i%D]==want);
    }
    std::vector<int8_t> q(1792);
    Vec s(56);
    vjt_launch({7,1,1},256,[&]{vj_dfly2_silu({VA(x),VA(x)+4*D,VA(q),VA(s)});});
    for (unsigned i=0;i<1792;i++) assert(fabs(x[i]*x[D+i]/(1+exp(-double(x[i])))-q[i]*s[i/32])<.501*s[i/32]+1e-6);
}
