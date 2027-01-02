// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only execution of the actual HY41 draft gate, including its HIP
// confidence reduction, native skipped markers and per-rank pick exchange.
// The tests isolate the stop workgroup. Weights and peer cells are synthetic.
#ifndef HY41_EMU
#error "Run on the CPU emulator"
#endif
#ifdef NDEBUG
#error "Assertions are part of the proof"
#endif
#include "tools/width/policy.hpp"
#include <cassert>
#include <bit>
#include <array>
#include <cmath>
#include <limits>
#include "ops/kernels/vj_hy41_draft_skip.hip"
#undef __expf

namespace {
using namespace vegajet::hy41;
using namespace vegajet::hy41::width_trial;
using draft::Best;
using slot_cells::make_cell;
using slot_cells::U4;
template<typename T> uint64_t address(T* p) { return reinterpret_cast<uint64_t>(p); }
uint32_t bits(float v) { return std::bit_cast<uint32_t>(v); }
constexpr uint32_t canary=0x5badc0de;
constexpr uint32_t token[3][3]={{0,40344,80599},{12,40700,120831},{42,80575,81920}};
constexpr float score[3][3]={{2,2,2},{-1,4,8},{0,8,7}};
constexpr uint32_t winner[3]={0,120831,80575};
constexpr Policy fixed{Mode::fixed2,Route::dfly}, gate{Mode::fixed2gate,Route::dfly};
constexpr Policy adaptive{Mode::adaptive4,Route::dfly};

struct alignas(64) Result {
    uint32_t before=canary;
    uint32_t ids[3]={canary,canary,canary};
    uint32_t after=canary;
    float c[3]={-7.f,-13.f,-17.f};
    uint32_t status=0;
    uint32_t stop;
    uint32_t fence=canary;
    void intact() const { assert(before==canary && after==canary && fence==canary); }
};

// Run the real receive and send branches. Peer inbox cells are an input,
// so there is no KFD device and no timing or GPU contention claim.
void pick(Result& out,uint32_t card,uint32_t m,bool active,bool corrupt=false) {
    constexpr uint32_t tag=17u;
    U4 tx[3]{},rx[3]{};
    const Best best[2]={{score[m][card]-1,token[m][card]},{score[m][card],token[m][card]}};
    DraftGatedKA<DraftPickKA> step{};
    step.stop=address(&out.stop);
    step.slot=m;
    auto& a=step.a;
    a.parts=address(best); a.picked=address(out.ids);
    a.status=address(&out.status); a.count=2; a.slot=m; a.tag=tag; a.card=card;
    for (uint32_t p=0;p<3;++p) if (p!=card) {
        rx[p]=make_cell(bits(score[m][p]),token[m][p],0,tag);
        if(corrupt) rx[p][3]^=1;
        a.tx[p]=address(&tx[p]); a.rx[p]=address(&rx[p]);
    }
    emu::launch(1,1,1,64,[&]{vj_hy41_draft_pick_cell_s(step);});
    out.intact();
    for(uint32_t p=0;p<3;++p) {
        const U4 expected=active && p!=card ?
            make_cell(bits(score[m][card]),token[m][card],0,tag) : U4{};
        assert(std::memcmp(&expected,&tx[p],sizeof(U4))==0);
    }
    assert(out.status==uint32_t(active && corrupt));
    assert(out.ids[m]==(active ? (corrupt ? 0u : winner[m]) : kDraftSkipped));
}

using Values=std::array<float,3>;
struct Verdict { uint32_t token,confidence,width,ran; bool operator==(const Verdict&) const = default; };

Verdict run(Policy policy,const Values& logits,uint32_t stale,uint32_t card,bool wide,uint32_t age=0) {
    const float limit=policy.limit(age,.8f);
    // Exact, nonzero products in distinct lanes from both h and low. The
    // contributions to the FP32 block reduction are +1 and -0.5.
    float w[kDim+kLcRank]{},h[kDim]{},low[kLcRank]{};
    w[0]=2.f; h[0]=.5f; w[kDim+11]=-.25f; low[11]=2.f;
    Result out{};
    out.stop=stale;
    uint32_t expected_stop=3;
    float product=1.f;
    for(uint32_t m=0;m<3;++m) {
        const bool active=m<expected_stop;
        const float bias=logits[m]-.5f;
        DraftStopKA s{};
        s.slot=m; s.limit=limit;
        s.picked=address(out.ids); s.stop=address(&out.stop);
        // Keep real nonzero head geometry, selecting just the appended
        // confidence group with the emulator's existing group filter.
        s.a.b.rows=vocab_range(card).count;
        const auto groups=(s.a.b.rows+kHsRowsPerGroup-1u)/kHsRowsPerGroup;
        s.a.c={address(w),address(&bias),address(h),address(low),address(&out.c[m])};
        emu::g_only=groups;
        emu::launch(groups+1,1,1,256,[&]{
            if(wide) vj_hy41_draft_bound_wide(s);
            else vj_hy41_draft_bound_stop(s);
        });
        emu::g_only=-1;
        if(active) {
            const float ref=1.f/(1.f+::expf(-logits[m]));
            assert(bits(out.c[m])==bits(ref));
            product*=ref;
            if(product<limit) expected_stop=m+1;
        }
        assert(out.stop==expected_stop);
        out.intact();
        for(uint32_t j=expected_stop;j<3;++j) {
            assert(bits(out.c[j])==0 && out.ids[j]==kDraftSkipped);
        }
        pick(out,card,m,active,!active);
    }
    assert(draft_slots_ok(out.ids,out.c,3,limit));
    const auto chosen=policy.decide(out.ids,out.c,3,limit,policy.cap());
    assert(chosen.computed==expected_stop);
    if(policy.mode==Mode::adaptive4) {
        float value=1.f;
        uint32_t rows=1;
        for(float c:out.c) {
            value*=c;
            if(value<limit) break;
            ++rows;
        }
        assert(chosen.k==rows);
    } else assert(chosen.k==2);
    return {out.ids[0],bits(out.c[0]),chosen.k,chosen.computed};
}

void idle_kernels() {
    // Invalid pointers in skipped work would fail immediately on a load.
    // The sum wrapper additionally gets a real destination protected by
    // a status bit. Mis-execution would clear all three guard values.
    for(uint32_t m:{1u,2u}) {
        uint32_t stop=m,status=1;
        float values[3]={1.f,2.f,3.f};
        DraftGatedKA<DraftSumKA> sum{{},address(&stop),m,0};
        sum.a.status=address(&status); sum.a.n=3; sum.a.values=address(values);
        emu::launch(1,1,1,256,[&]{vj_hy41_draft_ar_cell_s(sum);});
        assert(status==1 && values[0]==1 && values[1]==2 && values[2]==3);
        DraftGatedKA<HsPickKA> pick{{},address(&stop),m,0};
        pick.a.rows=64;
        emu::launch(1,1,1,256,[&]{vj_hy41_draft_hs_pick_s(pick);});
        DraftGatedKA<RowsQ8sKA> q{{},address(&stop),m,0};
        emu::launch(1,1,1,1024,[&]{vj_hy41_draft_q8w16_s(q);});
        assert(stop==m);
    }
}

}  // namespace

int main() {
    constexpr Values trials[]={{-100.f,0.f,100.f},{0.f,-100.f,100.f},
                               {16.f,17.f,0.f},{17.f,0.f,-8.f},
                               {17.f,17.f,0.f},{100.f,100.f,100.f},
                               {2.f,2.f,2.f},{5.f,5.f,-1.f}};
    uint32_t cases=0,stops[4]{},pairs=0,bad=0;
    for(const auto& row:trials) {
        Verdict reference{};
        for(bool wide:{false,true}) for(uint32_t stale:{0u,1u,2u,0xffffffffu})
            for(uint32_t rank=0;rank<3;++rank) {
                auto a=run(fixed,row,stale,rank,wide);
                auto b=run(gate,row,stale,rank,wide);
                auto c=run(adaptive,row,stale,rank,wide);
                auto d=run(adaptive,row,stale,rank,wide,500);
                assert(a.ran==3 && b.ran<=a.ran && a.token==b.token &&
                       a.confidence==b.confidence && a.width==b.width && a.width==2);
                assert(d.ran==3 && d.width==4 && c.width<=4);
                if(!wide && !stale && !rank) reference=b;
                assert(reference==b);
                ++stops[b.ran]; ++pairs; cases+=4;
            }
    }
    assert(stops[1] && stops[2] && stops[3]);
    for(uint32_t r=0;r<3;++r) {
        Result out{};
        out.stop=3;
        pick(out,r,0,true,true);
        ++bad;
    }
    idle_kernels();
    std::printf("PASS CPU only, HIP stop and pick bodies, cases=%u paired_fixed2=%u "
                "gated_hist=%u,%u,%u invalid_peer=%u idle_wrappers=4\n",
                cases,pairs,stops[1],stops[2],stops[3],bad);
}
