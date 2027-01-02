// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only. Real Q5 pack, gather, reader selection, exact refinement and
// verifier merge with synthetic numeric fixtures. No weights or devices.
#include "ops/kernels/vj_hy41_index.hip"
#include "ops/kernels/vj_hy41_far.hip"
#define w2 w2_pre
#define half_of half_pre
#include "ops/kernels/vj_hy41_pre_far.hip"
#undef w2
#undef half_of
#undef DI
#undef UN
#include "tools/hy41_determinism.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <set>
#include <vector>

using namespace vegajet::hy41;
using namespace vegajet::hy41::attn;
using Ids=std::vector<uint32_t>;
static_assert(kTopPools==512 && kPool==4 && kMaxContext==1048576 && kMirrored==190464);
static_assert(kKvRow==576 && kKvRank==512 && far::record(far::kFar5)==1608);
static_assert(std::endian::native==std::endian::little);
constexpr uint32_t fmt=far::kFar5, record_bytes=1608, mirror=47616, stride=far::part_most(kMaxContext);

template <class C> uint64_t ptr(const C& v) { return uint64_t(v.data()); }
// These kernels have no intergroup barriers. Keep all fibers of one real
// workgroup, then recycle the emulator stacks for the next group.
template<class F,class KA> void run(F f,const KA& arg,uint32_t groups=1u) {
    aemu::Kernel k=[f] { KA a; memcpy(&a,aemu::g.args,sizeof a); f(a); };
    for (uint32_t g=0;g<groups;g++) aemu::group(k,g,256,&arg,sizeof arg);
}
static uint32_t mixed(uint32_t x) {
    x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; return x^(x>>16);
}
static float score(uint32_t p,uint32_t seed) {
    // Include a bounded tied plateau at the global cutoff, distinct maxima
    // around the stripe seam and the highest pool, and negative-free scores.
    return float((mixed(p+seed)%257u)+1u+(p>=mirror-2 && p<mirror+4 ? 300u : 0u));
}
static uint32_t card_for(uint32_t p,uint32_t limit) {
    return p>=mirror ? (p-mirror)%3u : (3u*(p+1u)-1u)/std::min(limit,mirror);
}
static uint32_t slot(uint32_t p) { return p<mirror?p:mirror+(p-mirror)/3; }
struct Pair { Ids reader,verify; };

static Pair choices(uint32_t n) {
    const uint32_t pos=n-1, own=pos/4, covered=(pos|63u)/4, seed=mixed(n);
    const auto better=[&](uint32_t a,uint32_t b) {
        const float x=score(a,seed),y=score(b,seed);
        return x==y?a<b:x>y;
    };
    Ids all(own);
    std::iota(all.begin(),all.end(),0);
    std::partial_sort(all.begin(),all.begin()+511,all.end(),better);
    const std::set<uint32_t> winners(all.begin(),all.begin()+511);
    Ids want_reader,want_verify;
    alignas(64) std::array<float,kDim> sum{};
    alignas(64) std::array<std::array<std::array<uint32_t,4>,511>,3> cells{};
    constexpr uint32_t tag=77;
    for(uint32_t c=0;c<3;c++) {
        const auto p=scan_part(covered,c);
        assert(p.n<=stride);
        std::vector<float> scores(stride,-INFINITY);
        Ids cand;
        for(uint32_t i=0;i<p.n;i++) {
            const uint32_t t=i<p.n0?p.t0+i:p.t1+i-p.n0;
            const uint32_t id=pool_at(t,c);
            assert(id<covered && card_for(id,covered)==c && t==slot(id));
            if(id<own) { scores[i]=score(id,seed); cand.push_back(id); }
        }
        const uint32_t take=std::min<uint32_t>(cand.size(),511);
        std::partial_sort(cand.begin(),cand.begin()+take,cand.end(),better);
        cand.resize(take);
        const float cut=score(cand.back(),seed);
        std::sort(cand.begin(),cand.end(),[&](uint32_t a,uint32_t b){
            const bool x=score(a,seed)==cut,y=score(b,seed)==cut;
            return x==y?a<b:x<y;
        });
        alignas(64) std::array<float,kDim> out;
        out.fill(-4);
        run(vj_hy41_pre_far_pick,far::PrePickKA{ptr(scores),ptr(out),pos,stride,c,p.t0,p.n0,p.t1,p.n,0});
        for(uint32_t i=0;i<1536;i++) {
            if(i/512==c && i%512<cand.size()) {
                const uint32_t id=cand[i%512];
                assert(out[2*i]==score(id,seed) && out[2*i+1]==float(id+1u));
                if(winners.contains(id))want_reader.push_back(id);
            } else assert(out[2*i]==0 && out[2*i+1]==0);
        }
        // Real FP32 refinement with a one-component query and one active head.
        alignas(64) std::array<float,kIdxDim*kIdxHeads> iq{};
        alignas(64) std::array<float,kIdxHeads> iw{};
        iq[0]=iw[0]=1.f;
        const size_t bytes=size_t(kCacheTiles)*kIdxDim*sizeof(float);
        auto* keys=static_cast<float*>(mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        assert(keys!=MAP_FAILED);
        for(auto id:cand) keys[slot(id)*kIdxDim]=score(id,seed);
        run(vj_hy41_pre_far_exact,far::PreExactKA{ptr(iq),ptr(iw),uint64_t(keys),ptr(out),pos,c},2);
        for(uint32_t i=0;i<cand.size();i++) {
            const uint32_t j=2*(c*512+i);
            assert(out[j]==score(cand[i],seed)*0.022097086912079608f && out[j+1]==float(cand[i]+1));
        }
        assert(munmap(keys,bytes)==0);
        for(uint32_t i=0;i<kDim;i++) sum[i]+=out[i];
        // The verifier sends its own local list in increasing tile order.
        cand.clear();
        for(uint32_t id=0;id<own;id++) if(card_for(id,own)==c)cand.push_back(id);
        const uint32_t count=std::min<uint32_t>(cand.size(),511);
        std::partial_sort(cand.begin(),cand.begin()+count,cand.end(),better);
        cand.resize(count);
        std::sort(cand.begin(),cand.end());
        for(uint32_t i=0;i<511;i++) {
            const uint32_t id=i<cand.size()?cand[i]:kNoPool;
            const uint32_t s=i<cand.size()?(std::bit_cast<uint32_t>(score(id,seed))^0x80000000u):0u;
            cells[c][i]={s,id,0u,cell_check(s,id,0u,tag)};
            if(winners.contains(id))want_verify.push_back(id);
        }
    }
    assert(want_reader.size()==511 && want_verify.size()==511);
    want_reader.push_back(own); want_verify.push_back(own);
    Pair actual;
    for(uint32_t c=0;c<3;c++) {
        Ids rd(516,0xdeadbeef),vr=rd;
        run(vj_hy41_pre_far_merge,far::PreMergeKA{ptr(sum),ptr(rd),pos,0});
        uint32_t status=0;
        IndexMergeKA ka{};
        ka.list=ptr(cells[c]);
        for(uint32_t j=0;j<3;j++) if(j!=c) ka.rx[j>c?j-1:j]=ptr(cells[j]);
        ka.sel=ptr(vr); ka.status=uint64_t(&status); ka.own=own; ka.card=c; ka.tag=tag;
        run(vj_hy41_far_merge,ka);
        assert(!status && vr[512]==512 && vr[513]==1);
        assert(rd[512]==0xdeadbeef && vr[514]==0xdeadbeef);
        rd.resize(512); vr.resize(512);
        assert(rd==want_reader && vr==want_verify);
        actual={rd,vr};
    }
    return actual;
}

// The test codec represents exact integral quanta scaled by powers of two.
// Every 64-element group has at least one full-scale element. This exposes
// low-nibble, high-bit, rotary and half-scale packing separately from scoring.
static uint16_t half_bits(float f) { return std::bit_cast<uint16_t>(_Float16(f)); }
static int q(uint32_t pos, uint32_t d) {
    const int top=d<512?15:127;
    const auto value=mixed(pos*577+d);
    if(!(d%64)) return value%2?top:-top;
    return int(value%uint32_t(2*top+1))-top;
}
static float scale(uint32_t pos,uint32_t d) {
    return float(1u<<((pos+d/64)%5u))/32.f;
}
using Tile=std::array<uint16_t,4*576>;
using Image=std::array<uint8_t,1608>;
static uint16_t sample(uint32_t pos,uint32_t d,uint32_t n) {
    if(pos>=n) return d<512?0x8000:0; // latent zero bytes unpack as -16 * +0
    return half_bits(q(pos,d)*scale(pos,d));
}
static Image encoded(uint32_t pool,uint32_t n) {
    Image bytes{};
    for(uint32_t r=0;r<4 && 4*pool+r<n;r++) {
        const uint32_t pos=4*pool+r;
        for(uint32_t d=0;d<576;d++) {
            if(d<512) {
                const uint32_t value=uint32_t(q(pos,d)+16);
                bytes[2*d+r/2]|=uint8_t((value&15)<<(4*(r%2)));
                bytes[1024+d/2]|=uint8_t((value>>4)<<(r+4*(d%2)));
            } else bytes[1280+4*(d-512)+r]=uint8_t(q(pos,d));
            if(d%64==0) {
                const auto bits=half_bits(scale(pos,d));
                memcpy(bytes.data()+1536+2*(4*(d/64)+r),&bits,2);
            }
        }
    }
    return bytes;
}
static uint64_t compare_gather(const Ids& selected,uint32_t n,const std::vector<uint16_t>& home,
                               const uint8_t* packed) {
    std::vector<uint16_t> region(515*4*576,0x55aa);
    run(vj_hy41_far_gather,far::GatherKA{ptr(home),uint64_t(packed),ptr(selected),ptr(region),
                                         fmt,far::pools(kMaxContext)},64);
    for(uint32_t i=0;i<512;i++)for(uint32_t d=0;d<576;d++)for(uint32_t r=0;r<4;r++) {
        const auto actual=region[(i*576+d)*4+r];
        const auto expected=sample(4*selected[i]+r,d,n);
        if(actual!=expected) {
            fprintf(stderr,"n=%u i=%u pool=%u d=%u r=%u actual=%04x expected=%04x\n",
                    n,i,selected[i],d,r,actual,expected);
            std::abort();
        }
    }
    assert(std::all_of(region.begin()+512*4*576,region.end(),[](auto u){return u==0x55aa;}));
    return diagnostic::fingerprint(region.data(),512*4*576*2);
}

static Image state(uint32_t n,const Pair& sel,uint64_t& a,uint64_t& b) {
    const uint32_t own=(n-1)/4, rows=n-own*4;
    const size_t bytes=far::packed_bytes(kMaxContext,fmt)+64;
    auto* packed=static_cast<uint8_t*>(mmap(nullptr,bytes,PROT_READ|PROT_WRITE,
                                  MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
    assert(packed!=MAP_FAILED);
    std::vector<uint16_t> home(512*4*576,0xbad);
    // Materialize only selected records. Every selected history pool is
    // complete and both phases select the same set for these input scores.
    for(const auto pool:sel.reader) {
        if(pool<512) {
            for(uint32_t d=0;d<576;d++)for(uint32_t r=0;r<4;r++)
                home[(pool*576+d)*4+r]=sample(pool*4+r,d,n);
        } else if(pool<own) {
            const auto code=encoded(pool,n);
            memcpy(packed+size_t(pool-512)*1608,code.data(),1608);
        }
    }
    auto* dest=packed+size_t(own-512)*1608;
    const auto want=encoded(own,n);
    alignas(64) Tile stage{};
    for(uint32_t d=0;d<576;d++)for(uint32_t r=0;r<4;r++)
        stage[d*4+r]=sample(own*4+r,d,kMaxContext);
    const auto pack=[&](uint32_t offset,uint32_t count) {
        run(vj_hy41_far_pack,far::PackKA{ptr(stage),uint64_t(packed),own*4+offset,count,fmt,offset});
    };
    memset(dest,0,1608);
    pack(0,rows);
    assert(!memcmp(dest,want.data(),1608));
    memset(dest,0x5d,1608);
    pack(0,rows);
    const bool diverges=memcmp(dest,want.data(),1608)!=0;
    assert(diverges==(rows<4));
    const auto pad=diagnostic::padded_span(n,fmt);
    if(pad.bytes) {
        assert(pad.bytes<=16*1608 && pad.offset+pad.bytes<=bytes-64);
        memset(packed+pad.offset,0xa5,pad.bytes);
        memset(packed+pad.offset+pad.bytes,0x55,64);
        memset(packed+pad.offset,0,pad.bytes);
    } else memset(dest+1608,0x55,64);
    for(uint32_t r=0;r<rows;r++)pack(r,1);
    assert(!memcmp(dest,want.data(),1608));
    auto* end=pad.bytes?packed+pad.offset+pad.bytes:dest+1608;
    assert(end>=dest+1608 && std::all_of(dest+1608,end,[](auto b){return b==0;}));
    assert(std::all_of(end,end+64,[](auto b){return b==0x55;}));
    a=compare_gather(sel.reader,n,home,packed);
    b=compare_gather(sel.verify,n,home,packed);
    assert((sel.reader==sel.verify)==(a==b));
    assert(munmap(packed,bytes)==0);
    return want;
}

struct Buffers {
    uint64_t raw[kLayers]{},keys[kLayers]{},screen[kLayers]{};
    uint64_t sparse[kLayers]{},window[kLayers]{},packed[kLayers]{};
};
static void trace(uint32_t n,const Pair& sel,const Image& img) {
    // Capture instrumented addresses with disjoint, synthetic VA ranges.
    // Tile and index payloads are CPU fixtures. No sampled model logits.
    const std::string label="cpu-q5-"+std::to_string(n);
    const std::vector<uint32_t> ids(n,44u);
    diagnostic::Trace log(label.c_str(),ids,true);
    assert(log.active && log.details);
    log.begin(ids,kMaxContext,1,5,false,0,"miss","off");
    constexpr uint64_t page=uint64_t(1)<<32;
    Buffers b{};
    for(uint32_t l=0;l<42;l++) {
        const uint64_t start=(l+1)*8*page;
        b.window[l]=start; b.packed[l]=start+page; b.raw[l]=start+2*page;
        b.keys[l]=start+3*page; b.screen[l]=start+4*page;
    }
    const uint32_t p=n-1,done=n/4-1;
    const uint32_t latest=done<mirror?done:mirror+(done-mirror)/3;
    const uint32_t words[]={42,40322,80577};
    const float values[]={1.f,1.f,0.f};
    for(uint32_t phase=0;phase<2;phase++) {
        const char* name=phase?"verify":"reader";
        const auto& picks=phase?sel.verify:sel.reader;
        assert(log.row(bool(phase),n,42,values,words));
        for(uint32_t c=0;c<3;c++) {
            const bool owner=done<mirror || (done-mirror)%3==c;
            std::array<uint32_t,6> counts{};
            const auto read=[&](uint32_t rank,void* dest,uint64_t va,uint64_t size) {
                assert(rank==c);
                if(va==1) {
                    assert(size==512*4); counts[5]++;
                    memcpy(dest,picks.data(),size);
                    return true;
                }
                const uint32_t l=uint32_t(va/page/8-1),kind=uint32_t(va/page%8);
                const uint64_t offset=va%page;
                assert(l<42 && kind<5 && (kind==0)!=is_sparse(l));
                counts[kind]++;
                if(kind==0) assert(size==1152 && offset==(p%1024)*1152);
                if(kind==1) assert(size==1608 && offset==(p/4-512)*1608ull);
                if(kind==2) assert(size==512 && offset==(p%64)*512);
                if(kind==3) assert(owner && size==512 && offset==latest*512);
                if(kind==4) assert(owner && size==144 && offset==latest*144);
                if(kind==1) memcpy(dest,img.data(),size);
                else memset(dest,int((n+31*l+7*kind)&255u),size);
                return true;
            };
            assert(log.tile(name,p,c,b,b.packed,fmt,read));
            assert(log.selection(name,p,c,1,read));
            assert((counts==std::array<uint32_t,6>{30,12,12,owner?12u:0u,owner?12u:0u,1}));
        }
    }
    assert(log.end(1,"length",0,0));
}

int main() {
    setenv("HY41_TRACE_COMMITTED","2",1);
    setenv("HY41_RESET_FAR_PADDING","1",1);
    puts("CPU FIXTURE ONLY. Synthetic scores, token IDs and tile payloads. Q5 kernel emulation.");
    const Ids sizes{2049,2050,2051,2052,2111,2112,2113,2175,2176,2177,2633,3497,8191,8192,8193,
                    190463,190464,190465,190466,190467,190468,190469,190471,190472,190473,
                    190475,190476,190477,262143,262144,262145,655359,655360,655361,
                    980143,980144,980145,1048447,1048448,1048449,1048572,1048573,1048574,1048575};
    for(uint32_t n:sizes) {
        const auto picks=choices(n);
        uint64_t a=0,b=0;
        const auto img=state(n,picks,a,b);
        trace(n,picks,img);
        printf("CPU-Q5 n=%u differences=%d reader=%016lx verify=%016lx image=%016lx\n",n,
               picks.reader!=picks.verify,a,b,diagnostic::fingerprint(img.data(),img.size()));
        fflush(stdout);
    }
    printf("PASS CPU Q5 codec, refinement, selection and gather for %zu prompts\n",sizes.size());
}
