// SPDX-License-Identifier: AGPL-3.0-only
// core/vm_layer_program: the per-token launch plan of the universal VM.
//   1. The opcode set the host believes each VM kernel runs is read back out of ops/kernels/vj_universal_vm.hip, so
//      the plan can never claim an op the kernel does not dispatch.
//   2. A dense GQA model and a standard MoE with VJ_Q4_DOT8 experts plan completely in 2 * L + 1 launches (the embedding row is a host write), within
//      2.5 * L, with a GridBarrier between every pair of dependent phases and none at either end.
//   3. GDN + QSA + gated HC + PLE plans completely; MLA + SWA + iHC plans except the two capabilities with no
//      reference graph on disk (kpool pooling, Engram injection), which are reported by name and layer.
#include "core/vm_dataflow.hpp"
#include "core/vm_layer_program.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>

#include <set>
#include <sstream>
#include <string>

#ifndef VEGAJET_SOURCE_DIR
#define VEGAJET_SOURCE_DIR "."
#endif

namespace {

using namespace vegajet;
namespace bp = vegajet::blueprint;

int failures = 0;
void check(bool ok, const char* what, const std::string& detail = std::string()) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s%s%s\n", what, detail.empty() ? "" : " -- ", detail.c_str());
    }
}

const std::map<std::string, vm::Opcode>& opcode_names() {
    static const std::map<std::string, vm::Opcode> m = {
        {"ArResRmsQ8", vm::ArResRmsQ8},       {"GemvQ4A8", vm::GemvQ4A8},           {"GemvQ8Dp4a", vm::GemvQ8Dp4a},
        {"QkNormRopeKv", vm::QkNormRopeKv},   {"FlashDecodeGqa", vm::FlashDecodeGqa}, {"GridBarrier", vm::GridBarrier},
        {"GemvQ4Dot8", vm::GemvQ4Dot8},       {"MoeRouterTopK", vm::MoeRouterTopK}, {"ActMulQ8", vm::ActMulQ8},
        {"MoeExpertCombine", vm::MoeExpertCombine}, {"RmsF32", vm::RmsF32},       {"PagedKvStore", vm::PagedKvStore},
        {"GatedDelta", vm::GatedDelta},       {"LatentAttention", vm::LatentAttention}, {"ResidualAddF32", vm::ResidualAddF32},
        {"QuantizeF32", vm::QuantizeF32},     {"GemvF32", vm::GemvF32},             {"ActMulF32", vm::ActMulF32},
        {"MoeGateUpF32", vm::MoeGateUpF32},   {"MoeDownF32", vm::MoeDownF32},       {"ConvertF32ToF16", vm::ConvertF32ToF16},
        {"GemvQ3Dot8", vm::GemvQ3Dot8},       {"GemvQ2Dot8", vm::GemvQ2Dot8},       {"HcNorm", vm::HcNorm},
        {"HcActScale", vm::HcActScale},       {"HcReduce", vm::HcReduce},           {"HcPost", vm::HcPost},
        {"GdnConv", vm::GdnConv},             {"GdnDelta", vm::GdnDelta},           {"GatedNorm", vm::GatedNorm},
        {"MlaAbsorb", vm::MlaAbsorb},         {"IndexerScore", vm::IndexerScore},   {"IndexerTopK", vm::IndexerTopK},
        {"KPool", vm::KPool},                 {"PleGate", vm::PleGate},             {"PleConv", vm::PleConv},
        {"GemvIqPacked", vm::GemvIqPacked},   {"ArTile", vm::ArTile},               {"KPoolGate", vm::KPoolGate},
        {"EngramRows", vm::EngramRows},       {"EngramGate", vm::EngramGate},       {"EngramDelta", vm::EngramDelta},
        {"ReduceArgmax", vm::ReduceArgmax}};
    return m;
}

std::set<vm::Opcode> opcodes_in(const std::string& text) {
    std::set<vm::Opcode> out;
    constexpr char prefix[] = "op.opcode==";
    constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    size_t pos = 0;
    while ((pos = text.find(prefix, pos)) != std::string::npos) {
        pos += sizeof(prefix) - 1;
        const size_t end = text.find_first_not_of(alphabet, pos);
        const auto f = opcode_names().find(text.substr(pos, end - pos));
        if (f != opcode_names().end()) out.insert(f->second);
        if (end == std::string::npos) break;
        pos = end;
    }
    return out;
}
std::string between(const std::string& s, const std::string& a, const std::string& b) {
    const size_t i = s.find(a);
    if (i == std::string::npos) return std::string();
    const size_t j = s.find(b, i + a.size());
    return s.substr(i, j == std::string::npos ? std::string::npos : j - i);
}

// Opcodes compared against `op.opcode` inside one kernel's body in the .hip source, plus, for a kernel built on
// VJ_VM_LOOP_BEGIN, the ops of that macro and of the shared hc_op group it calls.
std::set<vm::Opcode> source_opcodes(const std::string& src, const std::string& kernel) {
    const std::string body = between(src, "void " + kernel + "(", "extern \"C\"");
    std::set<vm::Opcode> out = opcodes_in(body);
    if (body.find("VJ_VM_LOOP_BEGIN") != std::string::npos) {
        for (auto op : opcodes_in(between(src, "#define VJ_VM_LOOP_BEGIN", "#define VJ_VM_LOOP_END"))) out.insert(op);
        for (auto op : opcodes_in(between(src, "bool hc_op(", "\n}\n"))) out.insert(op);
        for (auto op : opcodes_in(between(src, "bool hc_ar_op(", "\n}\n"))) out.insert(op);
        for (const char* m : {"VJ_VM_GQA_OPS", "VJ_VM_MLA_OPS"})
            if (body.find(m) != std::string::npos)
            {
                const std::string a = between(src, std::string("#define ") + m, "\nextern");
                const size_t next = a.find("\n#define", 1);
                for (auto op : opcodes_in(next == std::string::npos ? a : a.substr(0, next))) out.insert(op);
            }
    }
    return out;
}

void kernels_match_source() {
    std::ifstream in(std::string(VEGAJET_SOURCE_DIR) + "/ops/kernels/vj_universal_vm.hip");
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string src = ss.str();
    check(!src.empty(), "the VM kernel source is readable");
    for (auto k : {vmplan::Kernel::Attn, vmplan::Kernel::Ffn, vmplan::Kernel::Aux, vmplan::Kernel::Gdn, vmplan::Kernel::Mla,
                   vmplan::Kernel::Qsa, vmplan::Kernel::Index, vmplan::Kernel::FfnIq, vmplan::Kernel::Engram}) {
        const auto& host = vmplan::kernel_opcodes(k);
        const std::set<vm::Opcode> want(host.begin(), host.end());
        const auto got = source_opcodes(src, vmplan::kernel_name(k));
        std::string diff;
        for (auto op : want) if (!got.count(op)) diff += " host-only:" + std::to_string(op);
        for (auto op : got) if (!want.count(op)) diff += " source-only:" + std::to_string(op);
        check(got == want, "the host opcode set matches the kernel source", std::string(vmplan::kernel_name(k)) + diff);
    }
    check((src.find("kSpinTimeoutTicks") != std::string::npos || src.find("kSpinCap") != std::string::npos) &&
              src.find("__builtin_amdgcn_s_memrealtime") != std::string::npos &&
              src.find("__builtin_amdgcn_s_sleep(1)") != std::string::npos,
          "the in-kernel grid barrier is bounded by s_memrealtime and sleeps between polls");
}

bp::Description base(uint32_t layers) {
    bp::Description d;
    d.dims.n_layers = layers;
    d.dims.d_model = 2048;
    d.dims.n_q_heads = 16;
    d.dims.n_kv_heads = 4;
    d.dims.head_dim = 128;
    return d;
}

void well_formed(const vmplan::TokenPlan& p, const char* tag) {
    for (const auto& l : p.launches) {
        check(!l.ops.empty() && l.ops.front() != vm::GridBarrier && l.ops.back() != vm::GridBarrier,
              "no launch starts or ends on a barrier", tag);
        for (size_t i = 1; i < l.ops.size(); ++i)
            check(!(l.ops[i] == vm::GridBarrier && l.ops[i - 1] == vm::GridBarrier), "no empty phase", tag);
    }
}

void dense_and_moe_are_complete() {
    {
        auto d = base(32);
        d.mixer.assign(32, bp::Mixer::Gqa);
        d.ffn.assign(32, bp::Ffn::Dense);
        const auto p = vmplan::build_token_plan(d, quant::NativeFormat::VJ_Q4_DOT8);
        check(p.complete(), "dense GQA plans completely", p.summary());
        check(p.dispatches() == 2 * 32 + 1 && p.within_budget(), "dense GQA: 2 L + 1 launches", p.summary());
        check(p.launches[0].kernel == vmplan::Kernel::Attn && p.launches[1].kernel == vmplan::Kernel::Ffn,
              "each layer is one attention launch then one FFN launch");
        check(p.launches[0].barriers() == 6 && p.launches[1].barriers() == 3,
              "attention: 7 phases / 6 barriers (no attn_gate); dense FFN: 4 phases / 3 barriers",
              std::to_string(p.launches[0].barriers()) + " / " + std::to_string(p.launches[1].barriers()));
        well_formed(p, "dense");
        std::printf("dense 32L: %s\n", p.summary().c_str());
    }
    {
        auto d = base(48);
        d.mixer.assign(48, bp::Mixer::Gqa);
        d.ffn.assign(48, bp::Ffn::Moe);
        const auto p = vmplan::build_token_plan(d, quant::NativeFormat::VJ_Q4_DOT8);
        // 2 L + 1: lossless FP32 router fused directly into the FFN super-kernel (within 2.5 L budget).
        check(p.complete() && p.dispatches() == 2 * 48 + 1 && p.within_budget(),
              "qwen3moe-style 48L plans in 2 L + 1 launches (fused F32 router)", p.summary());
        well_formed(p, "moe");
        std::printf("moe 48L (Q4_DOT8 experts): %s\n", p.summary().c_str());
        for (auto fmt : {quant::NativeFormat::VJ_IQ_PACKED, quant::NativeFormat::VJ_Q3_DOT8, quant::NativeFormat::VJ_Q2_DOT8}) {
            const auto other = vmplan::build_token_plan(d, fmt);
            check(other.complete(), "every expert format has a GEMV in the FFN block", other.summary());
        }
    }
}

void hybrid_families_plan() {
    // GDN + QSA with gated 4-stream hyper-connections and the PLE table form (the qwen4exp structure)
    auto d = base(8);
    for (uint32_t L = 0; L < 8; ++L) {
        d.mixer.push_back((L + 1) % 4 ? bp::Mixer::Gdn : bp::Mixer::Gqa);
        d.ffn.push_back(bp::Ffn::Moe);
        d.sparse_indexer.push_back((L + 1) % 4 == 0);
        d.sliding.push_back(false);
    }
    d.dims.hc_streams = 4;
    d.dims.hc_rank = 64;
    d.dims.idx_top_k = 64;  // dense attention is exact up to the indexer's top_k
    d.table_layers = {1};
    // core/vm_lower_qwen4exp: per layer the mixer launch (+ FFN-site HC pre), the Aux FP32 router, the expert launch
    // (no shared expert here, so no shared-gate router); dense attention (the QSA indexer is not lowered)
    {
        const auto p = vmplan::build_token_plan(d, quant::NativeFormat::VJ_Q4_DOT8);
        check(!p.complete() && p.missing.size() == 1 && p.missing[0].layers == std::vector<uint32_t>({1}),
              "without ple_key / ple_conv1d tensors the table layer is the one named gap", p.summary());
        check(p.launches[0].kernel == vmplan::Kernel::Gdn && p.launches[1].kernel == vmplan::Kernel::Ffn &&
                  p.launches[6].kernel == vmplan::Kernel::Attn,
              "GDN layers use the GDN block, gated GQA the attention block, the router fused into Ffn");
        well_formed(p, "hybrid");
        const auto iq = vmplan::build_token_plan(d, quant::NativeFormat::VJ_IQ_PACKED);
        size_t moe_iq = 0;
        for (const auto& l : iq.launches) moe_iq += l.kernel == vmplan::Kernel::MoeIq;
        check(std::none_of(iq.missing.begin(), iq.missing.end(),
                           [](const vmplan::Missing& m) { return m.capability.find("GemvIqPacked") != std::string::npos; }) &&
                  moe_iq == 3ull * 8,
              "IQ-packed routed experts lower to three MoeIq launches per MoE layer (gate, up, down)", iq.summary());
    }
    d.tensors.push_back({"blk.1.ple_key.weight", {}, true});
    d.tensors.push_back({"blk.1.ple_conv1d.weight", {}, true});
    {
        const auto p = vmplan::build_token_plan(d, quant::NativeFormat::VJ_Q4_DOT8);
        check(p.complete() && p.dispatches() == 2 * 8 + 1 && p.within_budget(),
              "with the PLE form the hybrid plans completely within 2L+1 budget", p.summary());
        check(p.replicate_mixer && p.host_writes == std::vector<std::string>({"$hc", "$pe"}) && p.max_ctx == 64,
              "gated-HC plans replicate the mixer, host-write $hc and $pe, and bound the dense-attention context",
              std::to_string(p.max_ctx));
        std::printf("hybrid 8L (gated HC, dense GQA, PLE): %s\n", p.summary().c_str());
        const auto tp = vmplan::build_token_plan(d, quant::NativeFormat::VJ_Q4_DOT8, 3);
        uint32_t ars = 0;
        for (const auto& l : tp.launches) ars += static_cast<uint32_t>(std::count(l.ops.begin(), l.ops.end(), vm::ArTile));
        check(tp.complete() && tp.dispatches() == p.dispatches() && ars == 8,
              "TP=3: the replicated mixer needs no AllReduce; one per FFN, inside the same launches");
    }
    // MLA + sliding window + kpool indexer + iHC + Engram (the hy_v4_flash structure, hy-v4-flash.cpp).
    auto m = base(4);
    m.dims.q_lora = 32;
    m.dims.hc_streams = 4;
    m.dims.idx_kpool = 4;
    m.dims.idx_kpool_tail = 1;
    m.dims.idx_top_k = 64;  // the blueprint requires attention.indexer.top_k with an indexer
    for (uint32_t L = 0; L < 4; ++L) {
        m.mixer.push_back(bp::Mixer::Mla);
        m.ffn.push_back(L == 0 ? bp::Ffn::Dense : bp::Ffn::LatentMoe);
        m.sparse_indexer.push_back(L % 2 == 0);
        m.sliding.push_back(L % 2 == 1);
    }
    m.table_layers = {1};
    const auto p = vmplan::build_token_plan(m, quant::NativeFormat::VJ_Q3_DOT8);
    // the annotated iHC MLA lowering (core/vm_lower_hy4.hpp): no indexer launch; the kpool bound instead
    {
        const bool no_index = std::none_of(p.launches.begin(), p.launches.end(),
                                           [](const vmplan::Launch& l) { return l.kernel == vmplan::Kernel::Index; });
        const uint32_t pools = m.dims.idx_kpool && m.dims.idx_top_k ? m.dims.idx_top_k / m.dims.idx_kpool - m.dims.idx_kpool_tail : 0;
        const uint32_t bound = pools ? (pools + 1) * m.dims.idx_kpool - 1 : 0;
        check(no_index && p.launches[0].kernel == vmplan::Kernel::Mla && p.max_ctx == bound,
              "the iHC MLA lowering runs no indexer launch and bounds the context where every pool is kept",
              p.summary() + " max_ctx " + std::to_string(p.max_ctx) + " want " + std::to_string(bound));
        bool absorb = false, latent = false, clamp_role = false;
        for (const auto& l : p.launches)
            for (size_t i = 0; i < l.ops.size(); ++i) {
                absorb = absorb || l.ops[i] == vm::MlaAbsorb;
                latent = latent || l.ops[i] == vm::LatentAttention;
                clamp_role = clamp_role || ((l.ops[i] == vm::ActMulF32 || l.ops[i] == vm::ActMulQ8) &&
                                            l.roles[i] == "expert_swiglu_limit");
            }
        check(absorb && latent && clamp_role, "absorbed MLA (MlaAbsorb + LatentAttention) and the clamped expert SwiGLU are planned");
    }
    {
        auto dsa = m;
        dsa.dims.idx_kpool = 0;
        dsa.dims.idx_top_k = 64;
        dsa.table_layers.clear();
        const auto q = vmplan::build_token_plan(dsa, quant::NativeFormat::VJ_Q3_DOT8);
        check(q.complete() && q.max_ctx == 64, "a per-token top-k indexed iHC MLA model bounds the context to top_k",
              q.summary() + " max_ctx " + std::to_string(q.max_ctx));
        well_formed(q, "mla dsa");
    }
    check(p.missing.size() == 1 && p.missing[0].capability.find("engram.token_map") != std::string::npos &&
              p.missing[0].layers == std::vector<uint32_t>({1}),
          "without the hash metadata the Engram layer is the only named gap", p.summary());
    {
        auto e = m;
        e.engram.token_map = {0, 1, 2};
        e.engram.mult = {3, 5, 7};
        const auto q = vmplan::build_token_plan(e, quant::NativeFormat::VJ_Q3_DOT8);
        // one Engram launch ahead of layer 1's mixer, one more than without it
        check(q.complete() && q.dispatches() == p.dispatches() + 1, "with the hash metadata the hy_v4_flash plan is complete", q.summary());
        size_t at = 0;
        for (size_t i = 0; i < q.launches.size(); ++i)
            if (q.launches[i].kernel == vmplan::Kernel::Engram) at = i;
        check(at > 0 && q.launches[at].layer == 1 && q.launches[at + 1].kernel == vmplan::Kernel::Mla &&
                  q.launches[at + 1].layer == 1,
              "the Engram launch writes the streams right before layer 1's mixer");
        well_formed(q, "mla+engram");
        std::printf("mla 4L (iHC, SWA, kpool, Engram): %s\n", q.summary().c_str());
    }
    well_formed(p, "mla");
}

}  // namespace

// The three dataflow invariants must fire on the plans that violate them (a checker that only passes proves nothing).
void dataflow_invariants_fire() {
    namespace vf = vegajet::vmflow;
    const auto one = [](std::vector<std::pair<vm::Opcode, std::string>> ops) {
        vmplan::TokenPlan p;
        p.n_layers = 1;
        vmplan::Launch l;
        l.layer = 0;
        for (const auto& [op, io] : ops) {
            l.ops.push_back(op);
            l.roles.emplace_back();
            l.io.push_back(io);
        }
        p.launches.push_back(l);
        return p;
    };
    const auto B = std::make_pair(vm::GridBarrier, std::string());
    {  // 1: read before write
        const auto f = vf::analyze(one({{vm::QuantizeF32, "oq,os<o"}}));
        check(!f.ok() && f.errors[0].find("reads L0.o before anything writes it") != std::string::npos,
              "dataflow: a read before any write is refused", f.errors.empty() ? "" : f.errors[0]);
    }
    {  // 2: the old shared-expert plan: one ActMulQ8 for both, so the shared gate/up results are dropped
        const auto f = vf::analyze(one({{vm::ArResRmsQ8, "fn,fs,$res<$x,$res"}, B,
                                        {vm::GemvQ8Dp4a, "eg<fn,fs"}, {vm::GemvQ8Dp4a, "eu<fn,fs"},
                                        {vm::GemvQ8Dp4a, "sg<fn,fs"}, {vm::GemvQ8Dp4a, "su<fn,fs"}, B,
                                        {vm::ActMulQ8, "eq,es<eg,eu"}, B, {vm::GemvQ8Dp4a, "ed<eq,es"}, B,
                                        {vm::MoeExpertCombine, "$x<ed"}}));
        bool sg = false, su = false;
        for (const auto& e : f.errors) {
            sg = sg || e.find("L0.sg is written") != std::string::npos;
            su = su || e.find("L0.su is written") != std::string::npos;
        }
        check(sg && su, "dataflow: shared-expert outputs nobody reads are refused (dropped output)");
    }
    {  // 2b: overwritten before read
        const auto f = vf::analyze(one({{vm::ArResRmsQ8, "n,s,$res<$x,$res"}, B, {vm::GemvQ8Dp4a, "a<n,s"}, B,
                                        {vm::GemvQ8Dp4a, "a<n,s"}, B, {vm::QuantizeF32, "q,qs<a"}, B,
                                        {vm::GemvQ8Dp4a, "$x<q,qs"}}));
        check(!f.ok() && f.errors[0].find("overwrites L0.a") != std::string::npos, "dataflow: an overwrite before any read is refused",
              f.errors.empty() ? "" : f.errors[0]);
    }
    {  // same-phase hazard: two ops of one phase, one writes what the other reads
        const auto f = vf::analyze(one({{vm::ArResRmsQ8, "n,s,$res<$x,$res"}, B, {vm::GemvQ8Dp4a, "a<n,s"},
                                        {vm::QuantizeF32, "q,qs<a"}, B, {vm::GemvQ8Dp4a, "$x<q,qs"}}));
        check(!f.ok(), "dataflow: a value written and read in the same phase is refused", f.errors.empty() ? "" : f.errors[0]);
    }
    {  // 3: the layout check catches live values sharing bytes; the allocator never produces it
        auto f = vf::analyze(one({{vm::ArResRmsQ8, "n,s,$res<$x,$res"}, B, {vm::GemvQ8Dp4a, "a<n,s"},
                                  {vm::GemvQ8Dp4a, "b<n,s"}, B, {vm::ActMulQ8, "q,qs<a,b"}, B, {vm::GemvQ8Dp4a, "$x<q,qs"}}));
        std::string why;
        const bool ok = f.ok() && vf::allocate(f, [](const std::string&, int32_t) { return uint64_t(1000); }, 256, &why) &&
                        vf::check_layout(f, &why);
        check(ok, "dataflow: the interval allocator's layout passes the overlap check", why);
        f.values["L0.b"].offset = f.values["L0.a"].offset;  // force a and b (live together) onto the same bytes
        check(!vf::check_layout(f, &why) && why.find("share bytes") != std::string::npos,
              "dataflow: two live values on the same bytes are refused", why);
        // ...but never ACROSS a launch boundary in the other direction: one launch is one dispatch, so its own
        // values keep their bytes even when their phases do not overlap (a fusion may drop the barriers that
        // separate them). This plan is a single launch, so nothing inside it may be reused at all.
        check(f.values["L0.a"].offset != f.values["L0.q"].offset,
              "dataflow: one launch does not reuse its own bytes",
              std::to_string(f.values["L0.a"].offset) + "/" + std::to_string(f.values["L0.q"].offset));
    }
    {  // 3b: phase-disjoint values of ONE launch keep their own bytes, while the same reuse one launch later still
        //    happens (that reuse is what keeps the arena small). This is the Qwen4 MoE defect in miniature: eq dies
        //    in the down-GEMV phase and the combine writes fo two phases later, the allocator overlapped the two, and
        //    the fused kernel ran both phases in one dispatch -- so fo[4096:8192) sat on eq[0:4096) while other
        //    workgroups were still reading it.
        auto p = one({{vm::ArResRmsQ8, "n,s,$res<$x,$res"}, B, {vm::GemvQ8Dp4a, "a<n,s"}, B,
                      {vm::ActMulQ8, "q,qs<a"}, B, {vm::GemvQ8Dp4a, "c<q,qs"}, B, {vm::GemvQ8Dp4a, "$x<c,qs"}});
        const auto alloc = [](vf::Flow& fl) {
            std::string why;
            return fl.ok() && vf::allocate(fl, [](const std::string&, int32_t) { return uint64_t(1000); }, 256, &why) &&
                   vf::check_layout(fl, &why);
        };
        vf::Flow same = vf::analyze(p);
        check(alloc(same), "dataflow: a one-launch plan allocates and lays out cleanly");
        check(same.values["L0.a"].offset != same.values["L0.c"].offset,
              "dataflow: phase-disjoint values of one launch never share bytes",
              std::to_string(same.values["L0.a"].offset) + "/" + std::to_string(same.values["L0.c"].offset));
        vmplan::Launch later;  // the identical shape one launch later: d is written after c died
        later.layer = 0;
        later.ops = {vm::GemvQ8Dp4a, vm::GridBarrier, vm::GemvQ8Dp4a};
        later.roles = {"", "", ""};
        later.io = {"d<$x,qs", "", "$x<d,qs"};
        auto p2 = p;
        p2.launches.push_back(later);
        vf::Flow two = vf::analyze(p2);
        check(alloc(two), "dataflow: a two-launch plan allocates and lays out cleanly");
        check(two.arena_bytes < uint64_t(1000) * two.values.size(),
              "dataflow: values of different launches still share bytes",
              std::to_string(two.arena_bytes) + " of " + std::to_string(1000 * two.values.size()));
    }
}

int main() {
    kernels_match_source();
    dataflow_invariants_fire();
    dense_and_moe_are_complete();
    hybrid_families_plan();
    if (failures) {
        std::printf("test_vm_layer_program: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_vm_layer_program: all checks passed\n");
    return 0;
}
