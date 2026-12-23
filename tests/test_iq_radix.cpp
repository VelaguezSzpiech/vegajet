// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa.hip"
#include "ops/kernels/vj_ds41_iq1m_radix.hpp"
#include "core/ds41_iq1m_index.hpp"
#include <cassert>
#include <cstring>
#include <algorithm>
#include <random>
#include <vector>
#include <cstdio>
using namespace vegajet::iqradix;

// Grid/stripe emulation versus the independent selector. Poison slack
// and reverse dispatch order within each pass to expose stale reads.
static void emulate(Args a,unsigned p,bool direct=false) {
    auto key=[&](unsigned i){
        if (!p) return vj_csa::float_key(a.score[i]);
        if (i==(a.n-1)/8) return 0xff800000u;
        float m=-INFINITY;
        for (unsigned j=0;j<8;j++) m=std::max(m,a.score[i*8+j]);
        return vj_csa::float_key(m);
    };
    auto& w=a.work[p];
    const unsigned len=a.stripe(p),ng=a.groups(p),size=a.size(p);
    assert(ng<=256 && len<=4096 && ng*len>=size && (ng-1)*len<size);
    for (int pass=3;pass>=0;pass--) {
        a.shift=pass*8;
        unsigned mask=~(0xffffffffu>>(24-a.shift));
        unsigned prefix=pass==3?0:w.threshold[pass+1];
        for (unsigned g=ng;g--;) {
            std::fill_n(w.hist[g],256,0u);
            for (unsigned i=g*len;i<std::min((g+1)*len,size);i++) {
                unsigned k=key(i);
                if ((k&mask)==prefix) w.hist[g][(k>>a.shift)&255]++;
            }
        }
        unsigned need=pass==3?a.target(p):w.need[pass+1],found=0;
        unsigned count[256]{},sum[256]{};
        for (unsigned t=0;t<256;t++) {
            for (unsigned g=0;g<ng;g++) count[t]+=w.hist[g][255-t];
            sum[t]=count[t]+(t%64?sum[t-1]:0);
        }
        for (unsigned t=0;t<256;t++) {
            unsigned upto=sum[t];
            for (unsigned i=0;i<t/64;i++) upto+=sum[64*i+63];
            if (upto>=need && upto-count[t]<need) {
                w.threshold[pass]=prefix|((255-t)<<a.shift);
                w.need[pass]=need-(upto-count[t]);
                found++;
            }
        }
        assert(found==1);
    }
    for (unsigned g=0;g<ng;g++) {
        unsigned pair=0;
        for (unsigned i=g*len;i<std::min((g+1)*len,size);i++) {
            unsigned k=key(i);
            pair+=((k>w.threshold[0])<<16)|(k==w.threshold[0]);
        }
        w.greater[g]=pair>>16;
        w.equal[g]=pair&65535;
    }
    for (unsigned g=ng;g--;) {
        unsigned gt=0,eq=0;
        for (unsigned i=0;i<g;i++) {gt+=w.greater[i];eq+=w.equal[i];}
        for (unsigned j=0;j<len;j+=256) {
            uint64_t high[4]{},same[4]{};
            for (unsigned t=0;t<256;t++) {
                unsigned id=g*len+j+t;
                if (id>=size) continue;
                unsigned k=key(id);
                if (k>w.threshold[0]) high[t/64]|=1ull<<(t%64);
                if (k==w.threshold[0]) same[t/64]|=1ull<<(t%64);
            }
            for (unsigned wave=0;wave<4;wave++) {
                for (unsigned lane=0;lane<64;lane++) {
                    unsigned id=g*len+j+wave*64+lane;
                    if (id>=size) continue;
                    unsigned k=key(id);
                    uint64_t lower=(1ull<<lane)-1;
                    unsigned higher=gt+__builtin_popcountll(high[wave]&lower);
                    unsigned equal=eq+__builtin_popcountll(same[wave]&lower);
                    bool take=k>w.threshold[0] || (k==w.threshold[0] && equal<w.need[0]);
                    if (p) {
                        a.shift=direct?Args::emit_list:0;
                        a.block(id,k,take,higher+std::min(equal,w.need[0]));
                    } else if (take) {
                        unsigned slot=higher+std::min(equal,w.need[0]);
                        assert(slot<512 && a.ids[slot]==-1);
                        a.ids[slot]=id;
                    }
                }
                gt+=__builtin_popcountll(high[wave]); eq+=__builtin_popcountll(same[wave]);
            }
        }
    }
}

static void score_check(std::mt19937& gen) {
    float q[4096],tile[4096],x[128],weight[32];
    auto fill=[&]{for (auto& f:x) f=std::ldexp(float(int(gen()%8193)-4096),int(gen()%32)-24);};
    for (unsigned h=0;h<32;h++) {
        fill(); vj_csa::fp4_e8m0_row(x,q+128*h,128);
        weight[h]=(int(gen()%8193)-4096)/1237.0f;
    }
    // Capture both consecutive LDS images, including query loads made
    // by the padded final key segments. Each value has one writer.
    bool seen[4096]{};
    for (unsigned stripe=0;stripe<2;stripe++) for (unsigned t=0;t<256;t++)
        for (unsigned j=0;j<2;j++) for (unsigned d=0;d<4;d++) {
            unsigned i=1024*j+4*t;
            unsigned dest=2048*stripe+(i&~31u)+4*((i+d)&7)+(i%32)/8;
            assert(!seen[dest]); seen[dest]=true;
            tile[dest]=q[2048*stripe+i+d];
        }
    uint32_t coefficients[256];
    for (unsigned t=0;t<256;t++) coefficients[t]=vj_csa::f2u(weight[t&31]);
    for (unsigned r=0;r<1031;r++) {
        uint32_t key[17]; fill(); vj_csa::ikey_mx4_pack_row(x,reinterpret_cast<uint8_t*>(key),128);
        float sum=0,ref=0,cache[8][16];
        for (unsigned lane=0;lane<8;lane++) for (unsigned j=0;j<16;j++) {
            float scale=vj_csa::e8m0_dec(uint8_t(key[16]>>(8*(j/4))));
            cache[lane][j]=vj_csa::e2m1_dec_lut((key[j]>>(4*lane))&15)*scale;
            assert(cache[lane][j]==vj_csa::decode_ikey_mx4_elem(reinterpret_cast<uint8_t*>(key),8*j+lane,128));
        }
        for (unsigned h=0;h<32;h++) {
            float dots[8]{},old[8];
            for (unsigned l=0;l<8;l++) {
                for (unsigned j=0;j<16;j++) dots[l]=std::fma(tile[128*h+32*(j/4)+4*l+j%4],cache[l][j],dots[l]);
                old[l]=vj_csa::ikey_mx4_dot_lane8(q+128*h,key,l,128);
                assert(old[l]==dots[l]); // dyadic products exact before addition
            }
            // Model all eight simultaneous DPP destinations. The final
            // peer is xor7, not xor4, after both quad permutations.
            for (unsigned mask:{1u,2u,7u}) {
                float prev[8];
                std::copy_n(dots,8,prev);
                for (unsigned l=0;l<8;l++) dots[l]=prev[l^mask]+prev[l];
            }
            float d=((old[0]+old[1])+(old[2]+old[3]))+((old[4]+old[5])+(old[6]+old[7]));
            for (float v:dots) assert(!std::memcmp(&v,&d,sizeof d));
            const unsigned wave=(r%32)/8;
            const float scalar=vj_csa::u2f(coefficients[64*wave+h]);
            assert(vj_csa::f2u(scalar)==vj_csa::f2u(weight[h]));
            ref+=std::max(0.f,d)*weight[h];
            sum+=std::fma(std::max(0.f,dots[0]),scalar,0.f);
        }
        assert(!std::memcmp(&sum,&ref,sizeof sum));
    }
}
static void compact_check() {
    using vegajet::ds41_iq1m::IndexState;
    IndexState s{};
    s.compact=true;
    std::vector<Workspace> work(1);
    for (unsigned n:{32768u,1048576u,1048575u,1048574u,1048573u,
                     1048572u,1048571u,1048570u,1048569u}) {
        s.mask_n=n;
        for (unsigned j=0;j<2048;j++) s.blocks[j]=j*((n-1)/8)/2047;
        s.blocks[2048]=2048;
        assert(s.list_valid(n));
        std::vector<float> packed(s.packed_rows(n)),full(n,1e9f);
        std::vector<uint8_t> mask(n);
        for (unsigned mode=0;mode<3;mode++) {
            for (unsigned j=0;j<packed.size();j++) {
                unsigned src=8*s.blocks[j/8]+j%8;
                mask[src]=1;
                packed[j]=full[src]=mode==0 ? 1.f : mode==1 ? float(int(j%13)-6) :
                    (j%3 ? float(int(j%997)-500) : -INFINITY);
            }
            // Top 512 includes a row in the final, possibly partial block.
            if (mode) packed.back()=full.back()=1000.f;
            const auto before=mask;
            int32_t ids[512],target[512];
            std::fill_n(ids,512,-1);
            Args a{packed.data(),ids,mask.data(),work.data(),unsigned(packed.size()),0};
            assert(a.groups(0)==64);
            emulate(a,0);
            assert(mask==before && s.remap(ids,n));
            vj_ds41_cpu_idx_select(full.data(),target,mask.data(),n,2,8,2048);
            assert(mask==before && std::equal(ids,ids+512,target));
        }
    }
    std::puts("PASS 27 compact row selections against masked source ids");
}
int main() {
    compact_check();
    std::mt19937 gen(781);
    score_check(gen);
    std::vector<Workspace> work(2);
    std::memset(work.data(),0xa5,2*sizeof(Workspace));
    for (unsigned n:{16385u,16386u,16387u,16388u,16389u,16390u,16391u,16392u,17001u,32767u,
                     32768u,32769u,65535u,65536u,65537u,131071u,524288u,1048575u,1048576u}) {
        std::vector<float> score(n);
        std::vector<uint8_t> mask(n),ref(n);
        for (unsigned type=0;type<4;type++) {
            for (auto& x:score) {
                unsigned u=gen();
                x=type==0?float(int(u%97)-48):type==1?(u&1?0.f:-0.f):type==2?float(int(u%1000003)):
                    (u%107==0?float(int(u%7)-3):-INFINITY);
            }
            int32_t ids[512],target[512];
            std::fill_n(ids,512,-1); std::fill(mask.begin(),mask.end(),99);
            Args a{score.data(),ids,mask.data(),work.data(),n,0};
            emulate(a,1); emulate(a,0);
            vj_ds41_cpu_idx_select(score.data(),target,ref.data(),n,1,8,2048);
            assert(mask==ref && std::equal(ids,ids+512,target));
            uint32_t list[2050];
            std::fill_n(list,2050,~0u);
            a.mask=reinterpret_cast<uint8_t*>(list);
            emulate(a,1,true);
            unsigned count=0;
            for (unsigned j=0;j<n;j+=8) if (ref[j]) {
                assert(count<2048);
                if (list[2048]) assert(list[count]==j/8);
                count++;
            }
            assert(list[2048]==(count==2048?2048u:0u) && list[2049]==~0u);
        }
    }
    std::puts("PASS exact wave dots, 76 radix masks and picks through 1048576");
}
