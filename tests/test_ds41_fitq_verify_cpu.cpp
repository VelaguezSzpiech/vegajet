// SPDX-License-Identifier: AGPL-3.0-only
// Compare one complete 16-row output band, both real K extents. No HIP runtime.
#include "ops/kernels/vj_ds41_fitq_dot4_hdr.hip"
#include "ops/kernels/vj_ds41_fitq_verify.hpp"
#include "ops/kernels/vj_ds41_fitq_act_bridge.hip"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vjpack_manifest.hpp"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace fitq_hdr;
using namespace fitq_verify;
struct Quad { U x,y,z,w; };
struct Band { float y[16]; };
constexpr U experts=72;
constexpr float unit=vegajet::vjpack::manifest::kFitqT3Unit;

template<class T> T args(const vegajet::vmling::Dispatch& d) {
    T a{};
    if (sizeof a==d.args.size()) std::memcpy(&a,d.args.data(),sizeof a);
    return a;
}

bool layout(U m) {
    using namespace vegajet::vmds41;
    constexpr uint64_t base=0x100000000ull;
    FitqRoute r{2*base,3*base,4*base,5*base,base+12*kFitqScratch,base,experts,m};
    vegajet::vmling::Dispatch d[7];
    for (U j=0;j<7;++j) {
        bool ok=pack_fitq_route(j,r,&d[j],nullptr);
        if (!m || m>12) return !ok;
        if (!ok || d[j].grid_y!=(j ? m*6 : m) || !d[j].wg_x || d[j].grid_x%d[j].wg_x) return false;
    }
    auto in=args<fitq_act::Args>(d[0]), mid=args<fitq_act::Args>(d[4]);
    auto gate=args<RoutedArgs>(d[1]), up=args<RoutedArgs>(d[2]), down=args<RoutedArgs>(d[5]);
    auto gu=args<InverseArgs>(d[3]), inv=args<InverseArgs>(d[6]);
    vegajet::vmling::Dispatch gd, bd;
    if (pack_fitq_route(kFitqBatchGuStage,r,&gd,nullptr)!=(m>1) ||
        pack_fitq_route(kFitqBatchBridgeStage,r,&bd,nullptr)!=(m>1)) return false;
    if (m>1) {
        const bool paired=m==12 && fitq_gu_m12_g37_on();
        auto a=args<GuArgs>(gd);
        auto b=args<GuBridge>(bd);
        if (std::memcmp(&a.gate,&gate,sizeof gate) || a.up_codes!=up.gemv.codes || a.up_out!=up.gemv.out ||
            b.gate!=gu.y || b.up!=gu.up || b.signs_out!=gu.signs_out || gu.signs_up!=b.signs_out ||
            b.signs_in!=mid.signs_in || b.frames!=mid.out || gd.grid_y!=(paired ? 37 : 6*m) || bd.grid_y!=6*m ||
            gd.grid_x!=48*512 || gd.wg_x!=512 || bd.grid_x!=384 || bd.wg_x!=384 ||
            gd.symbol!=(paired ? kFitqBatchGuG37 : kFitqBatchGu) || bd.symbol!=kFitqBatchBridge ||
            gd.object!=gd.symbol+".hsaco" || bd.object!="vj_ds41_fitq_t3_gu_m.hsaco") return false;
    }
    U wide=m*6*5120*4, narrow=m*6*768*4;
    return in.x==r.x && in.out==gate.gemv.act_buf && in.out==up.gemv.act_buf &&
           gate.ids==r.ids && up.ids==r.ids && down.ids==r.ids &&
           inv.out==base && inv.y==base+wide && inv.y==down.gemv.out &&
           gu.y==inv.y+wide && gu.y==gate.gemv.out && gu.up==gu.y+narrow && gu.up==up.gemv.out &&
           gu.out==gu.up+narrow && mid.x==gu.out && in.out==mid.x+narrow+8 &&
           mid.out==in.out+m*5136 && mid.out==down.gemv.act_buf &&
           mid.out+m*6*784-8==base+m*kFitqScratch && base+m*kFitqScratch<=r.ids &&
           d[1].grid_x==(m==1 ? 64 : 16)*768u && d[5].grid_x==(m==1 ? 64 : 16)*5120u;
}

bool check(U m,U k,U unique,bool corrupt) {
    std::mt19937 rng(31*m+unique+k);
    const bool down=k==768;
    const U pairs=slots*m, tiles=k/16, stride=down ? 784 : 5136;
    std::vector<U> ids(pairs), weights(unique*tiles*24);
    for (U& w:weights) w=rng();
    for (U p=0;p<pairs;++p) ids[p]=(p+2*(p/6))%unique;
    if (unique==pairs) for (U p=0;p<pairs;++p) ids[p]=p;
    else if (unique!=6) { ids[2]=ids[0]; ids.back()=~0u; }
    std::vector<Quad> q((down ? pairs : m)*tiles);
    std::vector<Header> headers(down ? pairs : m);
    for (U i=0;i<headers.size();++i) {
        U f=down && i==2 && ids[2]==ids[0] ? 0 : i;
        int sum=0;
        for (U j=0;j<tiles;++j) {
            auto& a=q[i*tiles+j];
            if (i!=f) a=q[f*tiles+j];
            else a={U(rng()),U(rng()),U(rng()),U(rng())};
            for (auto v:{a.x,a.y,a.z,a.w}) for (U b=0;b<32;b+=8) sum+=int8_t(v>>b);
        }
        headers[i]={float(f+1)/12345.f,sum};
    }
    std::vector<Band> ref(pairs), got(pairs);
    // Scalar M=1 window decoder and 64 K lanes, no grouping.
    for (U p=0;p<pairs;++p) if (ids[p]<experts) for (U r=0;r<16;++r) {
        U f=down ? p : p/slots, start=r*48;
        int lanes[64]={};
        for (U j=0;j<tiles;++j) {
            auto ring=weights.data()+(ids[p]*tiles+j)*24;
            Quad v;
            std::memcpy(&v,ring+window_start<12>(start>>5),sizeof v);
            auto x=q[f*tiles+j];
            lanes[j%64]+=block(window_decode<12>(v,ring[23],start),x.x,x.y,x.z,x.w);
        }
        int sum=0;
        for (int v:lanes) sum+=v;
        ref[p].y[r]=epilogue(sum,headers[f],unit,float(r+1));
    }
    if (corrupt) weights[0]^=1;
    U reads=0;
    for (U p=0;p<pairs;++p) {
        Group g{};
        classify(ids.data(),p,m,experts,&g);
        if (!g.count) continue;
        // Single-owner waves own eight tiles each; multi-owner stripes
        // use two 48-vector writes and broadcast Q8 over sixteen rows.
        const bool single=g.count==1;
        const U width=single ? 32 : 16;
        int sums[12][16][32]={};
        struct Bank { U words[32*24]; Quad frames[12][32]; } banks[2];
        for (U j=0;j<tiles;j+=width) {
            auto& bank=banks[(j/width)&1];
            for (U tid=0;tid<256;++tid) {
                U wave=tid>>6, lane=tid&63;
                if (lane>=48 || wave>=width/8) continue;
                U v=wave*48+lane, tile=j+v/6;
                auto dst=bank.words+v*4;
                if (tile<tiles) {
                    std::memcpy(dst,weights.data()+(g.id*tiles+j)*24+v*4,16);
                    if (v%6==0) ++reads;
                } else std::memset(dst,0,16); // down's padded waves
            }
            for (U i=0;i<g.count;++i) for (U l=0;l<width;++l) {
                U f=frame_offset(g.owner[i],down)/stride;
                bank.frames[i][l]=j+l<tiles ? q.at(f*tiles+j+l) : Quad{};
            }
            for (U l=0;l<width;++l) for (U r=0;r<16;++r) {
                auto ring=bank.words+l*24;
                U b=(r/2)*3;
                Row w=!single ? ring_decode_t3(ring,r) : (r&1)
                    ? odd_row(ring[b],ring[b+1],ring[b+2])
                    : even_row(ring[b ? b-1 : 23],ring[b],ring[b+1]);
                for (U i=0;i<g.count;++i) {
                    auto x=bank.frames[i][l];
                    sums[i][r][l]+=block(w,x.x,x.y,x.z,x.w);
                }
            }
        }
        for (U i=0;i<g.count;++i) for (U r=0;r<16;++r) {
            U owner=g.owner[i], f=frame_offset(owner,down)/stride;
            int sum=0;
            for (int v:sums[i][r]) sum+=v;
            for (U mask=owner&63;mask;mask&=mask-1)
                got.at((owner>>8)*6+__builtin_ctz(mask)).y[r]=epilogue(sum,headers[f],unit,float(r+1));
        }
    }
    bool active[experts]={};
    for (U id:ids) if (id<experts) active[id]=true;
    U expect=0;
    for (bool b:active) if (b) expect+=tiles;
    if (reads!=expect) return false;
    return std::memcmp(ref.data(),got.data(),pairs*sizeof(Band))==0;
}
}
int main() {
    for (U m=0;m<=13;++m) if (!layout(m)) return 3;
    for (U m=2;m<=12;++m) for (U k:{5120u,768u}) {
        for (U unique:{6u,11u,6*m}) if (!check(m,k,unique,false)) {
            std::fprintf(stderr,"m=%u k=%u experts=%u mismatch\n",m,k,unique);
            return 1;
        }
        if (check(m,k,6,true)) return 2;
    }
    std::puts("PASS: 66 grouped bands bit-exact; 22 corrupted rings detected");
}
