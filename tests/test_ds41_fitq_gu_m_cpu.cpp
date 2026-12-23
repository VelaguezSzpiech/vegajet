// SPDX-License-Identifier: AGPL-3.0-only
// Full M12 routed GU and down-input frames, without HIP. Compare an
// independent per-slot scalar window walk to the two WG layouts.
#include "ops/kernels/vj_ds41_fitq_dot4_hdr.hip"
#include "ops/kernels/vj_ds41_fitq_act_bridge.hip"
#include "ops/kernels/vj_ds41_fitq_verify.hpp"
#include "core/vjpack_manifest.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

namespace {
using namespace fitq_hdr;
using namespace fitq_verify;
constexpr U rows=768, tiles=320, pairs=slots*max_m, experts=12;
constexpr float unit=vegajet::vjpack::manifest::kFitqT3Unit;
struct Quad { U x,y,z,w; };
struct Frame { Header h; int8_t q[rows]; };
static_assert(sizeof(Frame)==776);
using Vec=std::array<float,rows>;
using Signs=std::array<U,rows/32>;
Quad x[max_m][tiles];
Header hdr[max_m];
U ids[pairs];
struct Bank {
    U w[experts][rows/16][tiles][24];
    _Float16 scales[experts][rows];
    Vec ref[pairs], got[pairs];
} banks[2];

void reference(Bank& b) {
    for (U p=0;p<pairs;++p) if (ids[p]<experts) {
        U id=ids[p], t=p/slots;
        for (U r=0;r<rows;++r) {
            U bit=(r%16)*48, first=window_start<12>(bit/32);
            int acc=0;
            for (U i=0;i<tiles;++i) {
                auto w=b.w[id][r/16][i];
                Quad v, q=x[t][i];
                std::memcpy(&v,w+first,sizeof v);
                acc=block(window_decode<12>(v,w[23],bit),q.x,q.y,q.z,q.w,acc);
            }
            b.ref[p][r]=epilogue(acc,hdr[t],unit,float(b.scales[id][r]));
        }
    }
}

void grouped(const Group& g,U band) {
    int sum[2][max_m][16]={};
    if (g.count==1) {
        U t=frame_offset(g.owner[0],false)/5136;
        for (U wave=0;wave<8;++wave) for (U i=0;i<5;++i) {
            U tile=wave*8+i*64;
            for (U side=0;side<2;++side) {
                U words[256]={};
                for (U l=0;l<48;++l)
                    std::memcpy(words+m1_store_word(l),banks[side].w[g.id][band][tile+l/6]+4*(l%6),16);
                for (U l=0;l<64;++l) {
                    auto a=sum[side][0]+2*(l>>3);
                    m1_pair(words,l,x[t][tile+(l&7)],a[0],a[1]);
                }
            }
        }
    } else {
        U rings[2][2][392]={};
        Quad frames[16][16]={};
        for (U i=0;i<tiles;i+=16) {
            U bank=g.count<=8 ? (i/16)&1 : 0;
            for (U t=0;t<g.count;++t)
                std::memcpy(frames[bank*8+t],x[frame_offset(g.owner[t],false)/5136]+i,256);
            for (U side=0;side<2;++side) {
                auto words=rings[bank][side];
                for (U v=0;v<96;++v) {
                    auto w=banks[side].w[g.id][band][i+v/6]+4*(v%6);
                    U j=2*(v+v/48);
                    words[j]=w[0]; words[j+1]=w[1]; words[j+196]=w[2]; words[j+197]=w[3];
                }
                for (U r=0;r<16;++r) for (U l=0;l<16;++l) {
                    U j=(r*3)>>1;
                    Row d=decode<12,true>(words[ring_index(l,j ? j-1 : 23)],words[ring_index(l,j)],
                                          words[ring_index(l,j+1)],(r&1)*16);
                    for (U t=0;t<g.count;++t) {
                        Quad q=frames[bank*8+t][l];
                        sum[side][t][r]+=block(d,q.x,q.y,q.z,q.w);
                    }
                }
            }
        }
    }
    for (U side=0;side<2;++side) for (U t=0;t<g.count;++t) for (U r=0;r<16;++r) {
        U owner=g.owner[t], row=band*16+r;
        auto& b=banks[side];
        float y=epilogue(sum[side][t][r],hdr[owner>>8],unit,float(b.scales[g.id][row]));
        for (U mask=owner&63;mask;mask&=mask-1) b.got[(owner>>8)*6+__builtin_ctz(mask)][row]=y;
    }
}

void transform(Vec& v,bool wave) {
    for (U base=0;base<rows;base+=128) {
        auto a=v.data()+base;
        if (wave) {
            for (U d=1;d<64;d*=2) {
                float old[128]; std::memcpy(old,a,sizeof old);
                for (U i=0;i<128;++i) a[i]=fitq_act::butterfly(old[i],old[i^d],i&d);
            }
            for (U i=0;i<64;++i) fitq_act::finish(a[i],a[i+64]);
        } else {
            for (U d=1;d<128;d*=2) for (U i=0;i<128;++i) if (!(i&d)) {
                float l=a[i], h=a[i+d]; a[i]=l+h; a[i+d]=l-h;
            }
            for (U i=0;i<128;++i) a[i]*=0.08838834764831844f;
        }
    }
}
Frame bridge(Vec g,Vec u,const Signs& go,const Signs& di,bool wave) {
    transform(g,wave); transform(u,wave);
    Vec act;
    for (U i=0;i<rows;++i) {
        if (wave) {
            float l=sign(g[i],uint64_t(go.data()),i), h=sign(u[i],uint64_t(go.data()),i);
            act[i]=fitq_act::apply_sign(swiglu(l,h),di[i/32],i);
        } else {
            bool neg=(go[i/32]>>(i%32))&1;
            float l=std::min(neg ? -g[i] : g[i],10.f), h=std::clamp(neg ? -u[i] : u[i],-10.f,10.f);
            float y=(l/(1.f+std::exp(-l)))*h;
            act[i]=(di[i/32]>>(i%32))&1 ? -y : y;
        }
    }
    transform(act,wave);
    float peak=0;
    for (float v:act) peak=std::max(peak,std::abs(v));
    Frame f{};
    f.h.act_scale=peak/127.f;
    float inv=wave ? fitq_act::prepare_inv(f.h.act_scale,act.data(),rows) : peak ? 1.f/f.h.act_scale : 0.f;
    for (U i=0;i<rows;++i) {
        f.q[i]=int8_t(wave ? fitq_act::quant(act[i],inv) : int(std::nearbyint(std::clamp(act[i]*inv,-127.f,127.f))));
        f.h.sum_q+=f.q[i];
    }
    return f;
}
}

int main() {
    std::mt19937 rng(406);
    Signs go,di;
    for (auto& s:go) s=rng();
    for (auto& s:di) s=rng();
    for (U t=0;t<max_m;++t) {
        hdr[t].act_scale=float(t+1)/500.f;
        for (auto& q:x[t]) {
            int8_t z[16];
            for (auto& a:z) { a=int8_t(int(rng()%255)-127); hdr[t].sum_q+=a; }
            std::memcpy(&q,z,16);
        }
    }
    // Cover both sides of the 8-owner boundary, odd tails, duplicate
    // slots in one token, a single owner and negative nucleus-tail IDs.
    std::fill_n(ids,pairs,~0u);
    U p=0,id=0;
    for (U n:{12,11,9,8,7,5,4,3,2,1}) {
        for (U j=0;j<n;++j,++p) ids[(p%max_m)*slots+p/max_m]=id;
        ++id;
    }
    ids[5*slots+5]=ids[5*slots];
    // Force live second jobs: odd fanout after another owner, single after a duplicate.
    ids[41]=ids[47]=ids[53]=10;
    ids[59]=11;
    for (auto& b:banks) {
        for (auto& e:b.w) for (auto& band:e) for (auto& tile:band) for (auto& word:tile) word=rng();
        for (auto& e:b.scales) for (auto& v:e) v=_Float16(float(1+rng()%80)/1024.f);
        reference(b);
    }
    for (U grid : {pairs,gu_g37}) {
        for (auto& b:banks) std::memset(b.got,0xff,sizeof b.got);
        for (U y=0;y<grid;++y) for (U i=y;i<pairs;i=grid==pairs ? pairs : gu_next_job(i)) {
            Group g{}; classify(ids,i,max_m,experts,&g);
            if (g.id>=experts) for (auto& b:banks) b.got[i].fill(0.f);
            if (g.count) for (U band=0;band<48;++band) grouped(g,band);
        }
        for (auto& b:banks) if (std::memcmp(b.ref,b.got,sizeof b.ref)) return 1;
    }
    for (U i=0;i<pairs;++i) {
        auto ref=bridge(banks[0].ref[i],banks[1].ref[i],go,di,false);
        auto got=bridge(banks[0].got[i],banks[1].got[i],go,di,true);
        if (std::memcmp(&ref,&got,sizeof ref)) return 2;
        if (!i) {
            auto bad=di; bad[0]^=0xffffffffu;
            auto corrupt=bridge(banks[0].got[i],banks[1].got[i],go,bad,true);
            if (!std::memcmp(&ref,&corrupt,sizeof ref)) return 3;
        }
    }
    if (swiglu(-12.f,12.f)!=(-12.f/(1.f+std::exp(12.f)))*10.f || swiglu(12.f,-12.f)!=swiglu(10.f,-10.f)) return 4;
    std::puts("PASS: M12 grids 72/37, 110592 FP32 GU values and 72 complete Q8 frames bit-exact; asymmetric clamps and sign corruption checked");
}
