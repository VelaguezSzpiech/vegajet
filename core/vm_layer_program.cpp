// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_layer_program.hpp"

#include <algorithm>
#include <map>

namespace vegajet::vmplan {

using vm::Opcode;

const char* kernel_name(Kernel k) {
    switch (k) {
        case Kernel::Attn: return "vj_vm_attn_block";
        case Kernel::Ffn: return "vj_vm_ffn_block";
        case Kernel::Aux: return "vj_vm_aux_block";
    }
    return "?";
}

const std::vector<Opcode>& kernel_opcodes(Kernel k) {
    static const std::vector<Opcode> attn = {vm::ArResRmsQ8,     vm::GemvQ8Dp4a,   vm::GemvQ4A8,
                                             vm::QkNormRopeKv,   vm::FlashDecodeGqa, vm::PagedKvStore,
                                             vm::GatedDelta,     vm::LatentAttention, vm::GridBarrier};
    static const std::vector<Opcode> ffn = {vm::ArResRmsQ8, vm::GemvQ4A8,       vm::GemvQ4Dot8,      vm::GemvQ8Dp4a,
                                            vm::MoeRouterTopK, vm::ActMulQ8,     vm::MoeExpertCombine, vm::GridBarrier};
    static const std::vector<Opcode> aux = {vm::RmsF32,      vm::ResidualAddF32, vm::ActMulF32,   vm::ConvertF32ToF16,
                                            vm::QuantizeF32, vm::GemvF32,        vm::PagedKvStore, vm::MoeGateUpF32,
                                            vm::MoeDownF32,  vm::LatentAttention, vm::GatedDelta, vm::MoeExpertCombine,
                                            vm::GridBarrier};
    switch (k) {
        case Kernel::Attn: return attn;
        case Kernel::Ffn: return ffn;
        case Kernel::Aux: return aux;
    }
    return aux;
}

bool kernel_runs(Kernel k, Opcode op) {
    const auto& v = kernel_opcodes(k);
    return std::find(v.begin(), v.end(), op) != v.end();
}

uint32_t Launch::barriers() const {
    return static_cast<uint32_t>(std::count(ops.begin(), ops.end(), vm::GridBarrier));
}

std::string TokenPlan::summary() const {
    std::string s = std::to_string(dispatches()) + " launches for " + std::to_string(n_layers) + " layers (" +
                    (within_budget() ? "within" : "over") + " the 2.5 x n_layers budget)";
    if (missing.empty()) return s + "; every op has an opcode";
    s += "; missing opcodes:";
    for (const auto& m : missing)
        s += " [" + m.capability + (m.layers.empty() ? "" : " on " + std::to_string(m.layers.size()) + " layer(s)") + "]";
    return s;
}

namespace {

// Phases of one launch: ops within a phase are independent; a GridBarrier separates phases.
struct Builder {
    Launch l;
    explicit Builder(Kernel k, int32_t layer) { l.kernel = k; l.layer = layer; }
    void phase(std::initializer_list<Opcode> ops) {
        if (!l.ops.empty()) l.ops.push_back(vm::GridBarrier);
        l.ops.insert(l.ops.end(), ops.begin(), ops.end());
    }
};

const char* opcode_label(Opcode op) {
    switch (op) {
        case vm::GemvQ3Dot8: return "GemvQ3Dot8";
        case vm::GemvQ2Dot8: return "GemvQ2Dot8";
        case vm::GemvQ4Dot8: return "GemvQ4Dot8";
        case vm::GemvQ4A8: return "GemvQ4A8";
        case vm::GemvQ8Dp4a: return "GemvQ8Dp4a";
        default: return "opcode";
    }
}

// Expert GEMV opcode for a settled format; Opcode(0) when the VM has none.
Opcode expert_gemv(quant::NativeFormat f) {
    switch (f) {
        case quant::NativeFormat::VJ_Q4_DOT8: return vm::GemvQ4Dot8;
        case quant::NativeFormat::VJ_Q4_A8: return vm::GemvQ4A8;
        case quant::NativeFormat::VJ_Q8_DP4A: return vm::GemvQ8Dp4a;
        case quant::NativeFormat::VJ_Q3_DOT8: return vm::GemvQ3Dot8;
        case quant::NativeFormat::VJ_Q2_DOT8: return vm::GemvQ2Dot8;
        case quant::NativeFormat::VJ_IQ_PACKED: return Opcode(0);
    }
    return Opcode(0);
}

}  // namespace

TokenPlan build_token_plan(const blueprint::Description& d, quant::NativeFormat expert_fmt) {
    TokenPlan p;
    p.n_layers = d.dims.n_layers;
    std::map<std::string, std::vector<uint32_t>> gaps;
    std::vector<std::string> gap_order;
    const auto need = [&](const std::string& cap, int32_t layer) {
        if (!gaps.count(cap)) gap_order.push_back(cap);
        auto& v = gaps[cap];
        if (layer >= 0 && (v.empty() || v.back() != static_cast<uint32_t>(layer))) v.push_back(static_cast<uint32_t>(layer));
    };
    const auto check_ops = [&](const Launch& l) {
        for (Opcode op : l.ops)
            if (!kernel_runs(l.kernel, op))
                need(std::string(kernel_name(l.kernel)) + " has no " + opcode_label(op) + " (VM opcode " +
                         std::to_string(op) + ")", l.layer);
    };

    // Embedding: one aux launch (row gather + FP32 convert); token embedding gather itself is a host-side copy of
    // one row, so the device op is the residual initialisation.
    {
        Builder b(Kernel::Aux, -1);
        b.phase({vm::ConvertF32ToF16});
        p.launches.push_back(b.l);
    }
    if (d.dims.hc_streams > 1) need("hyper-connection stream mix (" + std::to_string(d.dims.hc_streams) + " streams)", -1);
    const Opcode eg = expert_gemv(expert_fmt);
    for (uint32_t L = 0; L < d.dims.n_layers; ++L) {
        const int32_t li = static_cast<int32_t>(L);
        // ---- Block A: token mixer
        Builder a(Kernel::Attn, li);
        switch (d.mixer[L]) {
            case blueprint::Mixer::Gqa:
            case blueprint::Mixer::Swa:
                a.phase({vm::ArResRmsQ8});                                   // producer-fused Q8_1 activation
                a.phase({vm::GemvQ8Dp4a, vm::GemvQ8Dp4a, vm::GemvQ8Dp4a});    // Q, K, V
                a.phase({vm::QkNormRopeKv});
                a.phase({vm::PagedKvStore});
                a.phase({vm::FlashDecodeGqa});
                a.phase({vm::GemvQ8Dp4a});                                   // output projection
                break;
            case blueprint::Mixer::Gdn:
                a.phase({vm::ArResRmsQ8});
                a.phase({vm::GemvQ8Dp4a, vm::GemvQ8Dp4a});                   // qkv, gate
                a.phase({vm::GatedDelta});
                a.phase({vm::GemvQ8Dp4a});                                   // ssm_out
                need("GDN short convolution (ssm_conv1d)", li);
                break;
            case blueprint::Mixer::Mla:
                a.phase({vm::ArResRmsQ8});
                a.phase({vm::GemvQ8Dp4a, vm::GemvQ8Dp4a});                   // q_a, kv_a_mqa
                a.phase({vm::GemvQ8Dp4a});                                   // q_b (after the q-LoRA norm)
                a.phase({vm::LatentAttention});
                a.phase({vm::GemvQ8Dp4a});                                   // output projection
                if (d.dims.q_lora) need("MLA q-LoRA / kv-LoRA RMS norm inside the attention block", li);
                break;
        }
        if (!d.sliding.empty() && d.sliding[L]) need("sliding-window mask in FlashDecode / LatentAttention", li);
        if (!d.sparse_indexer.empty() && d.sparse_indexer[L]) need("sparse top-k key indexer (QSA / DSA)", li);
        check_ops(a.l);
        p.launches.push_back(a.l);

        // ---- Block B: FFN
        Builder f(Kernel::Ffn, li);
        if (d.ffn[L] == blueprint::Ffn::Dense) {
            f.phase({vm::ArResRmsQ8});
            f.phase({vm::GemvQ8Dp4a, vm::GemvQ8Dp4a});                       // gate, up
            f.phase({vm::ActMulQ8});
            f.phase({vm::GemvQ8Dp4a});                                       // down
        } else {
            f.phase({vm::ArResRmsQ8});
            if (d.ffn[L] == blueprint::Ffn::LatentMoe) f.phase({vm::GemvQ8Dp4a});  // ffn_routed_down d -> latent
            f.phase({vm::GemvQ8Dp4a});                                       // router logits (+ shared gate/up)
            f.phase({vm::MoeRouterTopK});
            if (eg == Opcode(0)) {
                need(std::string("routed-expert GEMV for ") + quant::native_format_name(expert_fmt), li);
                f.phase({vm::ActMulQ8});
            } else {
                f.phase({eg, eg});                                           // expert gate, up
                f.phase({vm::ActMulQ8});
                f.phase({eg});                                               // expert down
            }
            f.phase({vm::MoeExpertCombine});
            if (d.ffn[L] == blueprint::Ffn::LatentMoe) f.phase({vm::GemvQ8Dp4a});  // ffn_routed_up latent -> d
        }
        if (std::find(d.table_layers.begin(), d.table_layers.end(), L) != d.table_layers.end())
            need("n-gram table (PLE / Engram) injection", li);
        check_ops(f.l);
        p.launches.push_back(f.l);
    }
    // Final norm + LM head in one attention-block launch (ArResRmsQ8 then the Q8 vocab GEMV).
    {
        Builder h(Kernel::Attn, -1);
        h.phase({vm::ArResRmsQ8});
        h.phase({vm::GemvQ8Dp4a});
        check_ops(h.l);
        p.launches.push_back(h.l);
    }
    for (const auto& c : gap_order) p.missing.push_back({c, gaps[c]});
    return p;
}

}  // namespace vegajet::vmplan
