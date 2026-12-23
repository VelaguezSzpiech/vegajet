// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ram_depth.hpp"
#include <chrono>

namespace vegajet::ram {
// One fixed resident image, one workload. DSpark (44/stage) is a separately
// admitted fallback, never charged as if it shared DFly2's expert placement.
enum class Head { raw,dfly_fp4,dfly_q2,dspark44 };
struct Verified {
    uint32_t ids[6]{}; // emitted next tokens, excluding input anchor
    unsigned emitted=0,proposed=0;
    double wall_us=0,wait_us=0;
    VerifyTraffic<> traffic;
};
class Greedy {
    Head head;
    unsigned max_depth;
    Depth<> cost;
  public:
    explicit Greedy(Head resident,unsigned supported=5):head(resident),
        max_depth(resident==Head::raw?0:std::min(supported,resident==Head::dspark44?3u:5u)) {}
    Depth<>::Choice choose(unsigned cap=5) const { return cost.choose(std::min(cap,max_depth)); }

    // Engine must implement transactional verification. begin reserves KV and
    // snapshots any mutable window/compressor rows. verify writes all rows,
    // reduces the complete target vocabulary on every one and calls routed
    // with the provided traffic. finish keeps the first keep inputs, restores
    // everything else (including partial compression, history and draft seed),
    // and drains all ranks. Any failure aborts serving this sequence. Never
    // use draft rows as a substitute for the target. For greedy requests only.
    template<class Engine>
    bool step(Engine& engine,Tier& tier,unsigned pos,uint32_t anchor,unsigned budget,
              uint32_t vocab,uint32_t eos,Verified& out,int calibration=-1) {
        constexpr unsigned capacity=1048576;
        if (!budget || pos>=capacity || anchor>=vocab || !vocab || calibration< -1 ||
            calibration>int(max_depth)) return false;
        unsigned cap=std::min({max_depth,capacity-pos-1,budget-1});
        // B6 always rotates six slots, even for one prediction. It needs
        // the prior target row and must not go beyond the trained context.
        if ((head==Head::dfly_fp4 || head==Head::dfly_q2) && (!pos || capacity-pos<6)) cap=0;
        if (calibration>int(cap)) return false;
        unsigned d=calibration<0 ? unsigned(choose(cap).depth) : unsigned(calibration);
        uint32_t input[6],next[6];
        std::fill_n(input,6,UINT32_MAX); std::fill_n(next,6,UINT32_MAX);
        input[0]=anchor;
        Verified result;
        using namespace std::chrono;
        auto start=steady_clock::now();
        auto before=tier.stats().wait_ns;
        if (d && !engine.draft(head,pos,anchor,d,input+1)) return false;
        for (unsigned j=1;j<=d;j++) if (input[j]>=vocab) return false;
        if (!engine.begin(pos,d+1)) return false;
        bool ok=engine.verify(input,d+1,next,result.traffic) && result.traffic.rows==d+1 && result.traffic.layers==40;
        if (ok) for (unsigned j=0;j<=d;j++) if (next[j]>=vocab) ok=false;
        if (ok) for (unsigned j=0;j<=d;j++) {
            result.ids[result.emitted++]=next[j];
            if (next[j]==eos || j==d || next[j]!=input[j+1]) break;
        }
        if (!engine.finish(result.emitted) || !ok) return false;
        result.proposed=d;
        result.wait_us=double(tier.stats().wait_ns-before)*.001;
        result.wall_us=duration<double,std::micro>(steady_clock::now()-start).count();
        // EOS truncation is censoring, not a rejection. Do not feed it into
        // the acceptance model. Invalid timings also cannot change output.
        if (result.ids[result.emitted-1]!=eos)
            cost.record(result.traffic,result.emitted-1,result.wall_us,result.wait_us);
        out=result;
        return true;
    }
};
} // namespace vegajet::ram
