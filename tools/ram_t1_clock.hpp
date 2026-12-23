// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/offload/ram_tier.hpp"
#include <array>
#include <chrono>
#include <ostream>

namespace vegajet::ds41_iq1m {
// Non-overlapping host wall intervals. A layer ends on return from its last
// rank's FFN read. Thus the previous residual/reduction is in the next prefix;
// the final residual is in the head. Prefix includes embedding on layer zero.
// tier_wait is a SUBSET of submit (including lease waits), not additive.
struct T1Clock {
    using Clock=std::chrono::steady_clock;
    using Time=Clock::time_point;
    static int64_t ns(Time a,Time b) {return std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();}
    struct Row {
        int64_t prefix=0,dense=0,tp=0,router=0,submit=0,drain=0;
        uint64_t bytes=0,wait=0;
        int64_t total() const {return prefix+router+submit+drain;}
    };
    std::array<Row,40> rows{};
    unsigned layer=0,rank=0;
    Time start{},boundary{},last{};
    ram::Stats prev{};
    bool routed=false;
    void begin(ram::Stats s) {
        *this=T1Clock{};
        prev=s;
        start=boundary=Clock::now();
    }
    bool dense(Time a,Time b,bool parallel,bool gate) {
        if (layer==40) return !gate;
        if (routed || b<a || a<boundary) return false;
        auto& row=rows[layer];
        if (gate) {
            row.prefix=ns(boundary,a);
            row.router=ns(a,b);
            last=b;
            routed=true;
        } else (parallel?row.tp:row.dense)+=ns(a,b);
        return true;
    }
    bool read(unsigned r,Time a,Time b,ram::Stats s) {
        if (!routed || r!=rank || b<a || a<last) return false;
        auto& row=rows[layer];
        if (!rank) row.submit=ns(last,a);
        if (++rank==3) {
            row.drain=ns(last,b)-row.submit;
            row.bytes=s.bytes-prev.bytes;
            row.wait=s.wait_ns-prev.wait_ns;
            prev=s; rank=0; routed=false; layer++; boundary=b;
        }
        return true;
    }
    bool save(std::ostream& out,unsigned step,Time end) const {
        if (layer!=40 || end<boundary) return false;
        if (!step) out<<"step layer wall_ns prefix_ns dense_ns tp_ns router_ns submit_ns drain_ns bytes tier_wait_ns\n";
        for (unsigned l=0;l<40;l++) {
            const auto& v=rows[l];
            out<<step<<' '<<l<<' '<<v.total()<<' '<<v.prefix<<' '<<v.dense<<' '<<v.tp<<' '
               <<v.router<<' '<<v.submit<<' '<<v.drain<<' '<<v.bytes<<' '<<v.wait<<'\n';
        }
        out<<step<<" head "<<ns(boundary,end)<<" 0 0 0 0 0 0 0 0\n";
        return out.good();
    }
};
} // namespace vegajet::ds41_iq1m
