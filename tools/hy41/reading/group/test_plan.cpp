// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only. Exercise the original HIP 128-row planner, the production launch
// builder and the replacement selector independently. Synthetic routing only.
#include <array>
#include <cassert>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
#include "core/hy41_prefill.hpp"
#include "core/kfd_device.hpp"
#include "install.hpp"
#include "module.hip"
#define __hip_atomic_fetch_or(p,v,o,s) (*(p)|=(v))
#include "ops/kernels/vj_hy41_prefill_rows128.hip"

namespace {
using namespace vegajet::hy41;
namespace pre=vegajet::hy41::prefill;
namespace pair=vegajet::hy41::r02;
using Kernel=vegajet::kfd::LoadedKernel;
static_assert(sizeof(pre::ExpertKA)==80 && sizeof(VjHy41ExpertArgs)==sizeof(pre::ExpertKA));

// Test only the loader contract, without linking the KFD runtime.
struct Registry {
    Kernel old[2]{}, fresh[2]{};
    bool loaded=false, refused=false;
    uint32_t card=0;
    Registry() {
        for (int i=0;i<2;++i) {
            const auto& e=pair::kEntries[i];
            old[i].name=e.kernel;
            old[i].kd_gpu_va=0x1000+i*64;
            old[i].code_gpu_va=0x10000+i*32768;
            old[i].code_bytes=e.stock_bytes;
            old[i].kernarg_size=80;
            old[i].from_msgpack_note=true;
            fresh[i]=old[i];
            fresh[i].code_bytes=e.code_bytes;
            fresh[i].kd_gpu_va+=0x100000;
            fresh[i].code_gpu_va+=0x100000;
            fresh[i].vgpr_count=e.vgpr;
            fresh[i].sgpr_count=e.sgpr;
        }
    }
    const Kernel* get_kernel(uint32_t rank,const std::string& name) const {
        assert(card==rank);
        for (int i=0;i<2;++i)
            if (pair::kEntries[i].kernel==name) return loaded?&fresh[i]:&old[i];
        return nullptr;
    }
    bool load_hsaco(uint32_t rank,const std::string& path,std::string* err) {
        assert(rank==card && !loaded && path=="pmod/vj_hy41_prefill_r02.hsaco");
        if (refused) { *err="manifest refused"; return false; }
        loaded=true;
        return true;
    }
};

unsigned registry() {
    unsigned rejected=0;
    for (uint32_t c=0;c<3;++c) {
        Registry good; good.card=c;
        std::string why;
        assert(pair::install(good,c,"pmod",31,128,why) && good.loaded && why.empty());
        auto bad=[&](auto mutate,uint32_t way=31,uint32_t rows=128) {
            Registry test; test.card=c; mutate(test);
            why.clear();
            assert(!pair::install(test,c,"pmod",way,rows,why) && !why.empty());
            ++rejected;
        };
        bad([](auto& r){r.refused=true;});
        bad([](auto&){},32); bad([](auto&){},31,64);
        for (int i=0;i<2;++i) {
            bad([&](auto& r){r.old[i].code_bytes++;});
            bad([&](auto& r){r.fresh[i]=r.old[i];});
            bad([&](auto& r){r.fresh[i].kd_gpu_va=r.old[i].kd_gpu_va;});
            bad([&](auto& r){r.fresh[i].code_gpu_va=r.fresh[1-i].code_gpu_va;});
            bad([&](auto& r){r.fresh[i].code_bytes++;});
            bad([&](auto& r){r.fresh[i].name+=".other";});
            bad([&](auto& r){r.fresh[i].from_msgpack_note=false;});
            for (auto member:{&Kernel::wavefront_size,&Kernel::max_flat_workgroup_size,&Kernel::kernarg_size,
                    &Kernel::group_segment_fixed_size,&Kernel::private_segment_fixed_size,&Kernel::vgpr_count,
                    &Kernel::sgpr_count,&Kernel::vgpr_spill_count,&Kernel::sgpr_spill_count})
                bad([&](auto& r){++(r.fresh[i].*member);});
        }
    }
    return rejected;
}

struct Counts { unsigned pairs=0,two=0,three=0,four=0; };
template<bool Keep>
Counts trial(std::mt19937& rng,unsigned population,unsigned form) {
    constexpr unsigned E=kPreE,M=128,J=16;
    static_assert(E==512);
    alignas(16) uint32_t bits[E][4]{}, ids[M*J], map[M*J], count[5]{};
    uint32_t order[E],total[E][2]{},seen[E][2]{};
    std::iota(order,order+E,0u);
    std::vector<uint32_t> expert[4],token[4];
    VjHy41MoeArgs a{};
    a.N=M; a.ids=uint64_t(ids); a.bitmap=uint64_t(bits); a.map=uint64_t(map); a.count=uint64_t(count);
    for (unsigned c=0;c<4;++c) {
        a.cap[c]=Keep?pre::keep_cap(c,M):pre::class4_cap(c,M);
        expert[c].assign(a.cap[c],0xababababu);
        token[c].assign(a.cap[c]*pre::class4_tokens(c),0xababababu);
        a.expert[c]=uint64_t(expert[c].data()); a.token[c]=uint64_t(token[c].data());
    }
    for (unsigned m=0;m<M;++m) {
        if (!form) std::shuffle(order,order+population,rng);
        for (unsigned j=0;j<J;++j) {
            const unsigned e=!form ? order[j] : (m%(form==2 && m>=96?16:32))*J+j;
            ids[m*J+j]=e;
            bits[e][m/32]|=1u<<(m%32);
            ++total[e][m/64];
        }
    }
    VjR128Plan p; uint32_t n[E],pc[E][4];
    for (unsigned e=0;e<E;++e) vj_r128_read<Keep>(a,e,p,n[e],pc[e]);
    for (unsigned j=0;j<3;++j) for (unsigned e=0;e<E;++e)
        vj_r128_step(e,p,j&1,1u<<(3*j));
    for (unsigned e=0;e<E;++e) {
        vj_r128_lists<Keep>(a,e,p,p.own[1][e][0],p.own[1][e][1],n[e],pc[e]);
        for (auto word:bits[e]) assert(!word);
    }
    for (unsigned i=0;i<M*J;++i) vj_r128_choice<Keep>(a,p,i);
    Counts stats{};
    for (unsigned i=0;i<M*J;++i) {
        const unsigned m=i/J, e=ids[i], h=m/64, at=seen[e][h]++;
        const unsigned c=map[i]>>28, task=(map[i]>>4)&0xffffffu, slot=map[i]&15u;
        assert(c<4 && count[c]<=a.cap[c] && task<count[c] && slot<pre::class4_tokens(c));
        assert(expert[c][task]==e);
        auto& value=token[c][task*pre::class4_tokens(c)+slot];
        assert(value==m); value=kPreNone;
        const unsigned tail=total[e][h]%8;
        if constexpr (Keep) assert((c>=2)==(tail<=2 && at>=total[e][h]-tail));
    }
    for (unsigned c=0;c<4;++c)
        for (unsigned j=0;j<count[c]*pre::class4_tokens(c);++j) assert(token[c][j]==kPreNone);
    stats.two=count[2];
    for (unsigned e=0;e<E;++e) {
        unsigned b=0;
        for (auto t:total[e]) if (t%8<=2) b+=t%8;
        stats.three+=b==3; stats.four+=b==4;
    }
    std::vector<unsigned> writes(stats.two);
    for (unsigned t=0;t<stats.two;++t) {
        const unsigned width=vj_r02_width(expert[2].data(),t,stats.two);
        assert(t+width<=stats.two && width<=2);
        for (unsigned j=0;j<width;++j) {
            assert(expert[2][t]==expert[2][t+j]);
            ++writes[t+j];
        }
        stats.pairs+=width==2;
    }
    for (auto w:writes) assert(w==1);
    assert(stats.pairs==(Keep ? stats.four:0u));
    return stats;
}

void dispatch() {
    pre::wide_experts=true; pre::int8_inputs=false; pre::tiles16=false; pre::even_streams=false;
    pre::FfnBuffers b{}; pre::Builder builder;
    unsigned hits[2]{},untouched=0;
    for (unsigned layer=1;layer<kLayers;++layer) {
        for (unsigned c=0;c<4;++c) for (unsigned dir=0;dir<2;++dir) {
            const unsigned fmt=dir?down_fmt(layer):gate_fmt(layer);
            pre::ExpertKA a{0x1000,dir?0u:0x2000,0x3000,0x4000,0x5000,0,0x6000,0x7000,4096,4096,
                pre::keep_cap(c,128),dir?360u:240u};
            builder.expert(dir,fmt,c,a,b,0,c==0,dir?"expert down":"expert up");
            const auto& q=builder.list.back();
            assert(q.bytes==sizeof(a) && q.block==256 && q.gx==a.pad && q.gy==1 &&
                   std::memcmp(&a,q.ka,sizeof(a))==0);
            const bool paired=q.kernel==pair::kEntries[dir].kernel;
            assert(paired==(fmt==kIQ4_XS && c==2));
            if (paired) ++hits[dir]; else ++untouched;
            if (!dir && up_fmt(layer)!=fmt) {
                a.up=0; builder.expert(false,up_fmt(layer),c,a,b,1,false,"expert up");
                assert(builder.list.back().kernel!=pair::kEntries[0].kernel);
                ++untouched;
            }
        }
    }
    assert(hits[0]==12 && hits[1]==23 && untouched==297);
    std::printf("PASS builder up=%u down=%u other=%u ABI=%zu registry_faults=%u\n",
                hits[0],hits[1],untouched,sizeof(pre::ExpertKA),registry());
}
}

int main() {
    dispatch();
    std::mt19937 rng(173);
    for (unsigned pop:{16,17,63,128,256,511,512}) {
        Counts totals{};
        for (unsigned k=0;k<32;++k) {
            (void)trial<false>(rng,pop,0);
            const auto stats=trial<true>(rng,pop,0);
            totals.two+=stats.two; totals.pairs+=stats.pairs; totals.three+=stats.three;
        }
        std::printf("synthetic keep population=%u plans=32 T2=%u adjacent_pairs=%u B3=%u\n",
                    pop,totals.two,totals.pairs,totals.three);
    }
    auto full=trial<true>(rng,512,1),mixed=trial<false>(rng,512,1),odd=trial<true>(rng,512,2);
    assert(full.pairs==512 && full.two==1024 && !mixed.pairs && !mixed.two);
    assert(!odd.pairs && odd.two==512 && odd.three==256);
    std::puts("PASS planner synthetic=451 B4_pairs=512 B3_unchanged=256");
}
