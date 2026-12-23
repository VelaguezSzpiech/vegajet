// SPDX-License-Identifier: AGPL-3.0-only
#include "vjt_emu.hpp"
#include <math.h>
#include <random>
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
inline float rsqrtf(float x) { return 1.f/sqrtf(x); }
#include "ops/kernels/vj_dfly2_hc.hip"
using Vec=std::vector<float>;
extern "C" void replay(Pre* a,Post* b) {
    vjt_launch({78,1,1},256,[&]{vj_dfly2_hc_pre(*a);});
    vjt_launch({6,20,1},256,[&]{vj_dfly2_hc_post(*b);});
}
int main() {
    Vec x(6*4*D),col(6*D),fn(24*4*D),w(D),z(6*24),s(6*D/32),y(6*D),scale{.6f,.2f,.4f},base(24),p(6*D);
    std::vector<int8_t> q(6*D);
    std::mt19937 rand(83);
    for (auto v:{&x,&col,&fn,&w,&base,&p}) for (auto& f:*v) f=(int(rand()%2001)-1000)*.001f;
    for (auto& f:fn) f*=.01f;
    auto old=x,input=col;
#define VA(v) uintptr_t(v.data())
    Pre a{VA(x),VA(col),VA(fn),VA(w),VA(z),VA(q),VA(s),VA(y)};
    Post b{VA(x),VA(col),VA(z),VA(scale),VA(base),VA(p)};
    replay(&a,&b);
    for (unsigned m=0;m<6;m++) {
        double ss=0,cc=0;
        for (unsigned i=0;i<4*D;i++) ss+=pow(double(old[m*4*D+i]),2);
        for (unsigned i=0;i<D;i++) cc+=pow(double(input[m*D+i]),2);
        double v[24],mix[4][4];
        for (unsigned j=0;j<24;j++) {
            double dot=0;
            for (unsigned i=0;i<4*D;i++) dot+=double(old[m*4*D+i])*fn[j*4*D+i];
            dot/=sqrt(ss/(4*D)+1e-20);
            assert(fabs(dot-z[24*m+j])<3e-6);
            v[j]=dot*scale[std::min(j/4,2u)]+base[j];
        }
        for (unsigned j=0;j<4;j++) {
            double den=0;
            for (unsigned k=0;k<4;k++) den+=(mix[j][k]=exp(v[8+j*4+k]));
            for (auto& f:mix[j]) f=f/den+1e-6;
        }
        for (unsigned i=0;i<39;i++) for (unsigned j=0;j<4;j++) {
            double den=1e-6;
            auto at=[&](unsigned k)->double&{return i%2?mix[j][k]:mix[k][j];};
            for (unsigned k=0;k<4;k++) den+=at(k);
            for (unsigned k=0;k<4;k++) at(k)/=den;
        }
        for (unsigned i=0;i<D;i++) {
            unsigned row=m*D+i;
            double norm=input[row]*w[i]/sqrt(cc/D+1e-20),sum=0;
            assert(fabs(y[row]-norm)<1e-6 && fabs(q[row]*s[row/32]-norm)<.501*s[row/32]+1e-6);
            for (unsigned k=0;k<4;k++) {
                double r=2*p[row]/(1+exp(-v[4+k]));
                for (unsigned j=0;j<4;j++) r+=mix[j][k]*old[(4*m+j)*D+i];
                assert(fabs(r-x[(m*4+k)*D+i])<2e-6);
                sum+=r*(1/(1+exp(-v[k]))+1e-6);
            }
            assert(fabs(sum-col[row])<4e-6);
        }
    }
}
