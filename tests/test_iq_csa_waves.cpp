// SPDX-License-Identifier: AGPL-3.0-only
// CPU mirror of the Wave64 register recurrence and even/odd LDS transpose.
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa_common.hpp"
#include "ops/kernels/vj_ds41_iq1m_e2m1.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {
struct State { float m=-1e30f,l=0.f,v[512]{}; };
float weight(float d) { return d < -87.f ? 0.f : expf(d); }
}
int main() {
    // Every payload byte in each of the four positions, including -0.
    for (unsigned s=0;s<256;++s) for (unsigned i=0;i<256;++i) {
        const unsigned word=i*0x01010101u ^ 0x7f293a04u;
        const float bs=vj_csa::e4m3_dec(s);
        float kv[8];
        iq_e2::decode(word,bs,kv);
        for (unsigned j=0;j<8;++j) {
            float ref=vj_csa::e2m1_dec((word>>(4*j))&15)*bs;
            assert(vj_csa::f2u(kv[j])==vj_csa::f2u(ref) ||
                   (std::isnan(kv[j]) && std::isnan(ref)));
        }
    }
    // All lengths and partial windows: staging must preserve the wave's
    // exact sequence, including the first index after leaving the ring.
    for (unsigned count:{4u,8u}) for (unsigned lo=0;lo<128;lo++)
    for (unsigned n=0;n<=512;n++) for (unsigned i=0;i<count;i++)
    for (unsigned w=0;w<4;w++) {
        unsigned start=lo+((i-lo)&(count-1))+count*w;
        unsigned paired=start;
        for (;paired<128;paired+=4*count) {
            paired+=4*count;
            if (paired>=128) break;
        }
        while(start<128) start+=4*count;
        assert(paired==start);
        unsigned next=paired;
        for (unsigned t=start;t<128+n;t+=16*count) for(unsigned k=0;k<4;k++) {
            unsigned j=(t-128)/count+4*k;
            assert(j<256);
            if(count*j+i<n) { assert(128+count*j+i==next); next+=4*count; }
        }
        assert(next>=128+n);
    }
    std::mt19937 rng(349);
    std::vector<uint8_t> window(128*528), cmp(1025*288);
    float x[512],q[512];
    auto fill=[&](float* a){ for(int i=0;i<512;i++) a[i]=(int(rng()%2049)-1024)/512.f; };
    for(int i=0;i<128;i++){fill(x);vj_csa::window_encode_row(x,window.data()+528*i,512);}
    for(int i=0;i<1025;i++){fill(x);vj_csa::fp4_e4m3_pack_row(x,cmp.data()+288*i,512);}
    uint32_t exp_table[256];
    for (unsigned s=0;s<256;s++) exp_table[s]=vj_csa::f2u(vj_csa::e8m0_dec(s)*256.f);
    for (unsigned slot=0;slot<128;slot++) {
        const auto row=window.data()+528*slot;
        for (unsigned d=0;d<512;d++) {
            float y=(vj_csa::e4m3_dec(row[d])/256.f)*vj_csa::u2f(exp_table[row[512+d/32]]);
            assert(vj_csa::f2u(y)==vj_csa::f2u(vj_csa::decode_window_elem(row,d,512)));
        }
    }
    double worst=0;
    for (unsigned count:{4u,8u})
    for (unsigned pos:{0,1,7,15,113,126,127,128,511,639,1048575})
    for (unsigned n:{0,1,15,16,129,511,512}) for (int holes:{0,1,2}) {
        fill(q);
        int sel[512];
        for(unsigned j=0;j<n;j++) sel[j]=holes==2 ? -1 : holes && j%5==1 ? 1025 : int(rng()%1025);
        const unsigned lo=pos<127 ? 127-pos : 0;
        auto decode=[&](unsigned t) {
            for(int d=0;d<512;d++) x[d]=t<128 ?
                vj_csa::decode_window_elem(window.data()+528*((pos+1+t)%128),d,512) :
                vj_csa::decode_cmp_elem(cmp.data()+288*sel[t-128],d,512);
        };
        const float sink=holes==2 ? 10.f : -1.f;
        double ref[512]{},den=std::exp(double(sink));
        for(unsigned t=lo;t<128+n;t++) {
            if(t>=128 && unsigned(sel[t-128])>=1025) continue;
            decode(t);
            double dot=0;
            for(int d=0;d<512;d++) dot+=double(x[d])*q[d];
            double w=std::exp(dot/std::sqrt(512.)); den+=w;
            for(int d=0;d<512;d++) ref[d]+=w*x[d];
        }
        State p[8];
        unsigned seen[640]{};
        for(unsigned i=0;i<count;i++) {
            State chain[4];
            unsigned staged[256];
            for(unsigned tid=0;tid<256;tid++) {
                staged[tid]=count*tid+i<n ? unsigned(sel[count*tid+i]) : 1025u;
                assert((((tid<<2)|(tid/64))&255)==4*(tid%64)+tid/64);
            }
            for(unsigned w=0;w<4;w++) {
                auto& a=chain[w];
                for(unsigned base=lo+((i-lo)&(count-1))+count*w;base<128+n;base+=count*(base<128?4:16))
                for(unsigned k=0;k<(base<128?1u:4u);k++) {
                    const unsigned t=base+4*count*k;
                    if(t>=128+n) {
                        assert(staged[(base-128)/count+4*k]==1025u);
                        continue;
                    }
                    assert(!seen[t]++);
                    if(t>=128) {
                        const unsigned pick=staged[(base-128)/count+4*k];
                        assert(pick==unsigned(sel[t-128]));
                        if(pick>=1025) continue;
                    }
                    decode(t);
                    float dot[64]{};
                    for(int d=0;d<512;d++) dot[d/8]=fmaf(x[d],q[d],dot[d/8]);
                    for(int s:{16,8,4,2,1,32}) for(int d=0;d<64;d++) if(!(s&d)) {
                        int peer=d^s;
                        if(s==4) peer=((d&~7)+(7-d%8))^3; // half mirror, quad reverse
                        if(s==8) peer=(d&~15)+(d+8)%16;
                        assert(peer==d+s);
                        dot[d]+=dot[peer];
                    }
                    float score=dot[0]*(1.f/sqrtf(512.f));
                    if(score>a.m) {
                        float al=weight(a.m-score); a.m=score;a.l=fmaf(a.l,al,1.f);
                        for(int d=0;d<512;d++) a.v[d]=fmaf(a.v[d],al,x[d]);
                    } else {
                        float al=weight(score-a.m);a.l+=al;
                        for(int d=0;d<512;d++) a.v[d]=fmaf(x[d],al,a.v[d]);
                    }
                }
                p[i].m=fmaxf(p[i].m,a.m);
            }
            float alpha[4],tile[4][256];
            for(int w=0;w<4;w++) {
                alpha[w]=weight(chain[w].m-p[i].m);
                p[i].l=fmaf(alpha[w],chain[w].l,p[i].l);
            }
            for(int h=0;h<2;h++) {
                for(int w=0;w<4;w++) for(int lane=0;lane<64;lane++) for(int j=0;j<4;j++)
                    tile[w][64*j+lane]=chain[w].v[8*lane+2*j+h];
                for(int tid=0;tid<256;tid++) {
                    float v=0;
                    for(int w=0;w<4;w++) v=fmaf(alpha[w],tile[w][tid],v);
                    p[i].v[2*(4*(tid%64)+tid/64)+h]=v;
                }
            }
        }
        for(unsigned t=lo;t<128+n;t++) assert(seen[t]==1);
        float m=sink,l=0,al[8];
        for(unsigned i=0;i<count;i++) m=fmaxf(m,p[i].m);
        for(unsigned i=0;i<count;i++){al[i]=weight(p[i].m-m);l=fmaf(p[i].l,al[i],l);}
        l+=weight(sink-m);
        double err=0,norm=0;
        for(int tid=0;tid<128;tid++) for(int pair=0;pair<2;pair++) for(int j=0;j<2;j++) {
            int d=(2*tid+pair)*2+j;
            float v=0;
            for(unsigned i=0;i<count;i+=4) {
                float a=fmaf(p[i+1].v[d],al[i+1],p[i].v[d]*al[i]);
                float b=fmaf(p[i+3].v[d],al[i+3],p[i+2].v[d]*al[i+2]);
                v+=a+b;
            }
            double y=ref[d]/den,e=v/l-y;err+=e*e;norm+=y*y;
        }
        const double rel=std::sqrt(err/norm);
        assert(rel<1e-6);worst=std::max(worst,rel);
    }
    std::printf("PASS 462 CSA cases worst relL2 %.4g\n",worst);
}
