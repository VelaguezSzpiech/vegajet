// SPDX-License-Identifier: AGPL-3.0-only
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#define __device__
#define __forceinline__ inline
static float csa_exp_le0(float x) { return x < -87.f ? 0.f : expf(x); }
#include "ops/kernels/vj_ds41_iq1m_fold.hpp"
int main() {
    std::mt19937 rng(44);
    for (int k=0;k<4096;k++) {
        float m=-1e30f,l=0,a=0,b=0,ref[]={m,l,a,b};
        for (int i=0;i<160;i++) {
            bool hole=!(rng()%7) || k==0;
            float s=hole ? -INFINITY : float(int(rng()%801)-400)*.25f;
            float x=hole ? 0.f : float(int(rng()%257)-128)*.125f;
            float y=hole ? 0.f : float(int(rng()%257)-128)*.125f;
            if (!hole && s>ref[0]) {
                float w=csa_exp_le0(ref[0]-s);
                ref[0]=s; ref[1]=fmaf(ref[1],w,1.f);
                ref[2]=fmaf(ref[2],w,x); ref[3]=fmaf(ref[3],w,y);
            } else if (!hole) {
                float w=csa_exp_le0(s-ref[0]);
                ref[1]+=w; ref[2]=fmaf(w,x,ref[2]); ref[3]=fmaf(w,y,ref[3]);
            }
            iq_csa_fold(s,x,y,m,l,a,b);
            float got[]={m,l,a,b};
            assert(!memcmp(got,ref,sizeof got));
        }
    }
    puts("PASS CSA 655360 prefix states");
}
