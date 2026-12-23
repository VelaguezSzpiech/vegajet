// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/vj_prefill_moe_fitq_t3.hpp"
#include "ops/kernels/vj_ds41_fitq_verify.hpp"
#include "ops/kernels/vj_ds41_fitq_act_bridge.hip"
#include "ops/kernels/vj_ds41_fitq_dot4_hdr.hip"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "core/vjpack_manifest.hpp"

namespace fitq_prefill {
struct Inputs {
    uint64_t gate, up, down, x, ids, wt;
    U m, experts, id_stride, wt_stride;
};
// emit(symbol, WG size, workgroups X, workgroups Y, explicit kernarg).
// Every phase is a separate ordered AGENT dispatch. No host routing readback.
template<class Emit> bool routed(const Inputs& a, const Layout& s, Emit emit) {
    namespace mf=vegajet::vjpack::manifest;
    if (!a.gate || !a.up || !a.down || !a.x || !a.ids || !a.wt || !s.result || (s.result&15) ||
        !a.m || a.m>max_rows || a.experts<6 || a.experts>max_experts ||
        a.id_stride<24 || a.wt_stride<24 || a.id_stride>4096 || a.wt_stride>4096 ||
        ((a.id_stride|a.wt_stride)&3)) return false;
    const uint64_t gi=a.down+a.experts*mf::fitq_t3_bytes(5120,768);
    const U pairs=6*a.m;
    return emit(symbols[0],128,a.experts,1,GroupArgs{a.ids,a.wt,s.compact,s.groups,a.m,a.experts,a.id_stride,a.wt_stride}) &&
        emit(symbols[3],512,1,a.m,fitq_act::Args{a.x,gi,s.frame,5120,0}) &&
        emit(symbols[1],256,48,a.experts,Project{a.gate,s.frame,s.gate,s.groups,5120,a.experts,mf::kFitqT3Unit,0}) &&
        emit(symbols[1],256,48,a.experts,Project{a.up,s.frame,s.up,s.groups,5120,a.experts,mf::kFitqT3Unit,0}) &&
        emit(symbols[2],384,1,pairs,fitq_verify::GuBridge{s.gate,s.up,gi+640,gi+736,s.frames}) &&
        emit(symbols[1],256,320,a.experts,Project{a.down,s.frames,s.dy,s.groups,768,a.experts,mf::kFitqT3Unit,0}) &&
        emit(symbols[4],64,40,pairs,fitq_hdr::InverseArgs{s.dy,gi+832,0,0,s.result,5120,fitq_hdr::abi_v1});
}

// The shared bank stays W4. Preserve verify's ordered FMAs, slot masking,
// FP32 combine and status checks. Only this small dense tail is tiled at 12.
template<class Emit> bool shared(const Inputs& a, const Layout& s, uint64_t gate, uint64_t up,
                                 uint64_t down, uint64_t out, uint64_t status, Emit emit) {
    if (!gate || !up || !down || !out || !status) return false;
    for (U first=0;first<a.m;first+=12) {
        U m=a.m-first>12 ? 12 : a.m-first;
        vjds41spec::K7DownArgs d{};
        d.eaq=s.dy+fitq_verify::w4_gu;
        d.eas=d.eaq+m*7*768;
        d.easum=d.eas+m*7*24*4;
        if (d.easum+m*7*24*4>s.gate) return false;
        d.down_img=s.result+first*6*5120*4;
        d.sh_down_img=down;
        d.idx=s.compact+first*24;
        d.w=d.idx+a.m*24;
        d.experts=a.experts; d.pad=m; d.status=status;
        d.ar.out=out+first*5120*4;
        fitq_verify::W4Gu g{gate,up,a.x+first*5120*4,s.dy,d.eaq,d.eas,d.easum,m,10.f};
        if (!emit(symbols[5],256,20,m,g) || !emit(symbols[6],1024,24,m>8 ? 3 : 2,g) ||
            !emit(symbols[7],128,320,1,d)) return false;
    }
    return true;
}
}
