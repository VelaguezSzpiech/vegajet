// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_iq1m_query.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <random>
using namespace vegajet::ds41_iq1m;
int main() {
    float x[IndexPair::input],y[IndexPair::output],tmp[IndexPair::input];
    for (unsigned i=0;i<IndexPair::input;++i) x[i]=float(i);
    auto t=uint32_t(vegajet::GgmlType::BF16);
    Tp3DenseOp op[]={{0,t,1,4096,1280,1,1,x,y,true},{0,t,2,32,5120,1,1,x+1280,y+4096,true}};
    assert(IndexPair::valid(op));
    IndexPair::pack(tmp,op); assert(!std::memcmp(tmp,x,sizeof(x)));
    IndexPair::unpack(tmp,op); assert(!std::memcmp(y,x,sizeof(y)));
    op[1].index_pair=false; assert(!IndexPair::valid(op));
    op[1].index_pair=true; op[0].cols++; assert(!IndexPair::valid(op));
#ifdef __SSE2__
    std::mt19937 g(42); std::normal_distribution<float> d;
    float f[32],q[4096],copy[4096],ref[4096],out[4096];
    for (auto& a:f) a=d(g);
    double us=0;
    for (unsigned trial=0;trial<1000;++trial) {
        unsigned pos=trial<990?1024+trial:1048575-(999-trial);
        for (auto& a:q) a=d(g);
        std::memcpy(copy,q,sizeof(q));
        for (unsigned h=0;h<4096;h+=128) {
            for (unsigned i=0;i<32;++i) {
                float angle=float(pos)*f[i],s=std::sin(angle),c=std::cos(angle);
                float* a=q+h+64+2*i;
                float u=a[0],v=a[1]; a[0]=u*c-v*s; a[1]=u*s+v*c;
            }
            vj_csa::fp4_e8m0_row(q+h,ref+h,128);
        }
        auto start=std::chrono::steady_clock::now();
        transform_query(copy,out,pos,f);
        us+=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        assert(!std::memcmp(copy,q,sizeof(q)) && !std::memcmp(out,ref,sizeof(ref)));
    }
    for (int e=-126;e<=125;++e) for (float sign:{1.f,-1.f}) {
        int i=0;
        for (float a:{0.f,.25f,.75f,1.25f,1.75f,2.5f,3.5f,5.f,6.f}) {
            float b=std::ldexp(sign*a,e);
            for (float z:{std::nextafter(b,-INFINITY),b,std::nextafter(b,INFINITY)}) q[i++]=z;
        }
        while (i<32) q[i++]=-0.f;
        vj_csa::fp4_e8m0_row(q,ref,32); query_block(q,out);
        assert(!std::memcmp(out,ref,32*4));
    }
    std::printf("MEASURED 1000 queries exact %.3f us/query, 504 boundary blocks exact\n",us/1000);
#endif
}
