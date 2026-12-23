// SPDX-License-Identifier: AGPL-3.0-only
#include "tests/test_common.hpp"
#include "ops/kernels/vj_ds41_fitq_down_h128_m.hip"
#include "core/vjpack_manifest.hpp"
#include <algorithm>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace fitq_down_m;
constexpr U experts=72;
constexpr float unit=vegajet::vjpack::manifest::kFitqT3Unit, norm=0.08838834764831844f;
struct Quad { U x,y,z,w; };
struct Frame { Header h; Quad q[48]; U pad[2]; };
static_assert(sizeof(Frame)==784);
struct Image { U w[8][48][24]; float scale[128]; };
struct Block { float y[128]; };

void banks() {
    for (U start=0;start<48;start+=8) {
        U mask=0;
        for (U i=start;i<start+8;++i) {
            U a=publish_index(i);
            VJ_CHECK(a==fitq_down_m::index(i/6,i%6*4) && !(a&3));
            mask|=15u<<(a&31);
        }
        VJ_CHECK(mask==~0u);
    }
    for (U h:{0u,32u}) for (U k:{23u,0u,1u,2u}) {
        U before=0, after=0;
        for (U l=h;l<h+32;++l) {
            U w=(3*(l>>3)+k)%24;
            before|=1u<<(((l&7)*24+w)&31);
            after|=1u<<(fitq_down_m::index(l&7,w)&31);
        }
        VJ_CHECK(__builtin_popcount(before)==16 && after==~0u);
    }
}

// Reference: one row and one physical slot at a time, then in-place H128.
Block reference(const Image* image,const Frame& f,const U* signs) {
    Block out{};
    if (image) for (U r=0;r<128;++r) {
        int sum=0;
        for (U i=0;i<48;++i) {
            const auto& q=f.q[i];
            sum+=block(ring_decode_t3(image->w[r/16][i],r%16),q.x,q.y,q.z,q.w);
        }
        out.y[r]=epilogue(sum,f.h,unit,image->scale[r]);
    }
    for (U m=1;m<128;m*=2) for (U j=0;j<128;++j) if (!(j&m)) {
        float a=out.y[j], b=out.y[j+m];
        out.y[j]=a+b; out.y[j+m]=a-b;
    }
    for (U j=0;j<128;++j) out.y[j]=sign(out.y[j]*norm,uint64_t(signs),j);
    return out;
}

void chunk(const Image& image,const Frame* frames,const U* owner,U n,const U* signs,Block* dst) {
    Block rotated[owners];
    for (U wave=0;wave<8;++wave) {
        Sums acc[owners][64]={};
        for (U i=0;i<6;++i) {
            U words[192];
            for (U l=0;l<48;++l)
                std::memcpy(words+publish_index(l),image.w[wave][i*8+l/6]+l%6*4,16);
            for (U l=0;l<64;++l) {
                Pair d=unpack(words,l);
                for (U t=0;t<n;++t) {
                    const auto& f=frames[frame_offset(owner[t],true)/784];
                    accumulate(acc[t][l],d,f.q[i*8+(l&7)]);
                }
            }
        }
        for (U t=0;t<n;++t) for (U p=0;p<8;++p) {
            Sums sum{};
            for (U b=0;b<8;++b) {
                sum.even+=acc[t][8*p+b].even; sum.odd+=acc[t][8*p+b].odd;
            }
            U j=wave*16+p*2;
            Header h=frames[frame_offset(owner[t],true)/784].h;
            rotated[t].y[j]=epilogue(sum.even,h,unit,image.scale[j]);
            rotated[t].y[j+1]=epilogue(sum.odd,h,unit,image.scale[j+1]);
        }
    }
    for (U t=0;t<n;++t) {
        Block b=rotated[t];
        for (U m=1;m<=32;m*=2) {
            Block prev=b;
            for (U j=0;j<128;++j) b.y[j]=prev.y[j^m]+((j&m) ? -prev.y[j] : prev.y[j]);
        }
        for (U l=0;l<64;++l) {
            float a=b.y[l], r=b.y[l+64];
            U bit=1u<<(l&31);
            b.y[l]=((signs[l/32]&bit) ? -norm : norm)*(a+r);
            b.y[l+64]=((signs[l/32+2]&bit) ? -norm : norm)*(a-r);
        }
        for (U mask=owner[t]&63;mask;mask&=mask-1)
            dst[(owner[t]>>8)*6+__builtin_ctz(mask)]=b;
    }
}

U check(U m,U pattern) {
    std::mt19937 rng(193*m+pattern);
    std::vector<Image> weights(experts);
    for (auto& im:weights) {
        for (auto& wave:im.w) for (auto& tile:wave) for (auto& w:tile) w=rng();
        for (auto& s:im.scale) s=float(rng()%1025)/512;
    }
    U signs[4]; for (auto& w:signs) w=rng();
    U count=slots*m;
    std::vector<U> ids(count);
    std::vector<Frame> frames(count);
    std::vector<Block> ref(count), out(count);
    std::memset(out.data(),0xff,count*sizeof(Block));
    for (U p=0;p<count;++p) {
        U id=pattern==0 ? p : pattern==1 ? p%6 : (p+2*(p/6))%11;
        if (pattern==2 && p%6==2) id=ids[p-2];
        if (pattern==2 && p%6==5) id=(p/6)%2 ? experts : ~0u;
        ids[p]=id;
        auto& f=frames[p];
        f.h={float(p+1)/12345,0};
        for (auto& x:f.q) {
            x={U(rng()),U(rng()),U(rng()),U(rng())};
            for (U v:{x.x,x.y,x.z,x.w}) for (U j=0;j<32;j+=8) f.h.sum_q+=int8_t(v>>j);
        }
        if (pattern==2 && p%6==2) f=frames[p-2];
        ref[p]=reference(id<experts ? &weights[id] : nullptr,f,signs);
    }
    auto run=[&] {
        for (U p=0;p<count;++p) {
            Group g{};
            classify(ids.data(),p,m,experts,&g);
            if (g.id>=experts) for (U j=0;j<128;++j)
                out[p].y[j]=(signs[j>>5]>>(j&31))&1 ? -0.f : 0.f;
            for (U first=0;first<g.count;first+=owners)
                chunk(weights[g.id],frames.data(),g.owner+first,std::min(owners,g.count-first),signs,out.data());
        }
        return std::memcmp(ref.data(),out.data(),count*sizeof(Block))==0;
    };
    VJ_CHECK(run());
    weights[ids[0]].w[7][47][23]^=~0u;
    VJ_CHECK(!run());
    return count*128;
}
}
int main() {
    banks();
    U checked=0;
    for (U m=2;m<=12;++m) for (U p=0;p<3;++p) checked+=check(m,p);
    std::printf("PASS: ring 16 -> 32 banks; %u bit-exact signed H128 outputs, 33 corruptions caught\n",checked);
}
