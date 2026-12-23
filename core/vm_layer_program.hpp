// SPDX-License-Identifier: AGPL-3.0-only
// Per-token launch plan for the universal VM (ops/kernels/vj_universal_vm.hip): two persistent super-kernel
// launches per layer (Block A = the mixer family's kernel: vj_vm_attn_block for GQA / QSA, vj_vm_gdn_block for gated
// delta net, vj_vm_mla_block for latent attention; Block B = vj_vm_ffn_block) plus
// one launch at each end of the stack (embedding, final norm + LM head). Dependent phases inside a launch are
// separated by in-kernel GridBarrier ops (bounded s_sleep spin, see vj_vm_desc.hpp), so the dispatch count per
// token is 2 * n_layers + 2, i.e. at most 2.5 * n_layers from four layers up.
//
// The plan is built from capabilities only (mixer kind, sliding window, sparse indexer, hyper-connections, FFN
// kind, expert format, n-gram table layers); no model name is read. A capability that no shipped opcode of the
// target kernel implements is not papered over: it is listed in TokenPlan::missing with the layers that need it,
// and complete() is false. The opcode sets per kernel are pinned against the .hip source by
// tests/test_vm_layer_program.
#pragma once

#include "core/quant_repacker.hpp"
#include "models/model_blueprints.hpp"
#include "ops/kernels/vj_vm_desc.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace vegajet::vmplan {

// MoeIq: one expert-indexed GemvIqPacked per launch (ops/kernels/vj_vm_moe_iq.hip); kernel_name() is the family stem
// and the engine appends the bound tensor's GGML type (vj_vm_moe_iq_18 for IQ3_XXS).
// Kda / LingRouter / LingKq (bailingmoe3, ops/kernels/vj_vm_kda.hip, vj_vm_group_router.hip, vj_ling_kq_moe.hip):
// standalone custom-ABI kernels. Their launches carry ordinary annotated ops (roles, io, flags), but the engine never
// runs them as VM bytecode: it binds the ops like any other launch, then packs the bound operands into the kernel's
// by-value kernarg struct (ops/kernels/vj_ling_abi.hpp) as one BatchDispatch (is_standalone()). LingKq's
// kernel_name() is the family stem; the engine appends the bound tensors' GGML types (vj_ling_kq_gu_1214).
// LingKdaPre / LingKdaPost / LingFfnPre / LingFfnPost (ops/kernels/vj_ling_straight.hip, ABI vj_ling_straight_abi.hpp):
// the straight-line rewrite of the bailingmoe3 dense-projection phases and of the MoE FFN tail
// (core/vm_ling_dispatch.hpp). Also standalone.
enum class Kernel : uint8_t { Attn = 0, Ffn = 1, Aux = 2, Gdn = 3, Mla = 4, Qsa = 5, Index = 6, FfnIq = 7, Engram = 8, MoeIq = 9, MlaLat = 10,
                              Kda = 11, LingRouter = 12, LingKq = 13, LingKdaPre = 14, LingKdaPost = 15, LingFfnPre = 16,
                              LingFfnPost = 17, LingKdaRecurPost = 18, LingKdaFull = 19, LingMlaProj = 20,
                              LingMlaPost = 21, LingMlaLatent = 22, LingMlaOut = 23,
                              // DS41 standalone kernels (ops/kernels/vj_ds41_hc.hip, vj_router_sqrtsoftplus_topp.hip,
                              // vj_mla_olora_sliding_delta.hip, vj_ds41_cand.hip); Launch::tag names the dispatch.
                              Ds41Aux = 24, Ds41Router = 25, Ds41OLora = 26, Ds41KvRing = 27, Ds41Cand = 28,
                              // Opus MLA_VK_SEAM_SPEC s3/s4: vj_ds41_csa.hsaco core ops, vj_ds41_csa_attn.hsaco, vj_ds41_engram.hsaco
                              Ds41Csa = 29, Ds41CsaAttn = 30, Ds41Engram = 31,
                              // Opus Spec 1 unified k=7 MoE (vj_ds41_k7_moe.hsaco, VJ_DS41_K7_MOE=1): quant / gu / down, Launch::tag picks one
                              Ds41K7 = 32,
                              // tiny standalone RmsF32 (+ optional Sub4 / Q8_1 quant, vj_ds41_rms_quant.hsaco, VJ_DS41_RMS_QUANT=1)
                              Ds41Rms = 33,
                              // fast standalone straight DS41 LM head (vj_ds41_head.hsaco, VJ_DS41_FAST_HEAD=1)
                              Ds41Head = 34 };
// True for the custom-ABI kernels above (one BatchDispatch per launch, no VM program, no in-kernel GridBarrier).
inline bool is_standalone(Kernel k) {
    return k == Kernel::Kda || k == Kernel::LingRouter || k == Kernel::LingKq || k == Kernel::LingKdaPre ||
           k == Kernel::LingKdaPost || k == Kernel::LingFfnPre || k == Kernel::LingFfnPost ||
           k == Kernel::LingKdaRecurPost || k == Kernel::LingKdaFull || k == Kernel::LingMlaProj ||
           k == Kernel::LingMlaPost || k == Kernel::LingMlaLatent || k == Kernel::LingMlaOut ||
           k == Kernel::Ds41Aux || k == Kernel::Ds41Router || k == Kernel::Ds41OLora ||
           k == Kernel::Ds41KvRing || k == Kernel::Ds41Cand || k == Kernel::Ds41Csa || k == Kernel::Ds41CsaAttn ||
           k == Kernel::Ds41Engram || k == Kernel::Ds41K7 || k == Kernel::Ds41Rms || k == Kernel::Ds41Head;
}
// Metadata only: absent or Unknown never implies either storage layout.
enum class ActivationLayout : uint8_t { Unknown, Shared, SelectedSlot };
const char* kernel_name(Kernel k);

// Opcodes each VM kernel dispatches (mirrors the switch in vj_universal_vm.hip).
const std::vector<vm::Opcode>& kernel_opcodes(Kernel k);
bool kernel_runs(Kernel k, vm::Opcode op, bool fused_attn_chain = false, bool fused_dual_qkv_rms = false,
                 const char* tag = nullptr);
// False for a math-changing flag that kernel k's opcodes do not honour. The bailingmoe3 flags are honoured by:
// GroupLimitedRouter -> LingRouter (vj_ling_group_router_top8_kernel) or LingFfnPre (its fused copy); GateRowBroadcast -> Mla (vj_vm_mla_block's
// GatedNorm); SiluClampPost -> Ffn / FfnIq (ActMulQ8) and LingKq (the fused gate+up of vj_ling_kq_gu_*). Every older
// flag keeps its existing per-kernel contract and reads true.
bool flag_implemented(Kernel k, vm::Flag f);
const char* flag_label(vm::Flag f);
inline bool is_gemv_op(uint32_t op) {
    return op == vm::GemvQ4A8 || op == vm::GemvQ8Dp4a || op == vm::GemvQ4Dot8 || op == vm::GemvQ3Dot8 ||
           op == vm::GemvQ2Dot8 || op == vm::GemvIqPacked || op == vm::GemvF32;
}

struct Launch {
    Kernel kernel = Kernel::Attn;
    int32_t layer = -1;              // -1: embedding / head
    std::vector<vm::Opcode> ops;     // in program order, GridBarrier between dependent phases
    // Parallel to ops: the canonical tensor each GEMV reads ("" for every other op). Layer-relative
    // ("attn_q.weight" = blk.<layer>.attn_q.weight) unless it starts with '/' (global); '|' separates accepted
    // alternatives, a trailing '?' marks an optional tensor (absent: the op is bound to nothing and does no work).
    // The engine binds by these names only, never by GGUF tensor order.
    std::vector<std::string> roles;
    // Parallel to ops: the values the op writes and reads, "w1,w2<r1,r2" (core/vm_dataflow.hpp). "$name" is
    // token-global, "!name" a sink, anything else layer-local. Empty = not annotated yet (reported, never guessed).
    std::vector<std::string> io;
    // Parallel to ops when emitted by a lowerer; missing entries are Unknown.
    std::vector<ActivationLayout> activation_layout;
    // Parallel to ops when emitted by a lowerer (missing entries = 0): the vm::Flag bits that change the op's math and
    // that the role alone does not imply (e.g. GroupLimitedRouter on a MoeRouterTopK). A lowerer checks each against
    // flag_implemented() and names the ones no kernel honours in TokenPlan::missing.
    std::vector<uint32_t> flags;
    // Standalone DS41 launches only: which dispatch of the kernel family this launch is (core/vm_ds41_dispatch.hpp
    // kTag*). Ops stay nominal (the opcode the launch replaces) so dataflow and role binding work unchanged.
    std::string tag;
    // Standalone DS41 launches only: the model constants the dispatch needs (hc_iters, hc_eps, window, o_groups, ...), taken
    // from the checkpoint by the lowerer so the engine never reads model names. Keys: core/vm_lower_ds41.cpp push().
    std::map<std::string, double> attrs;
    uint32_t barriers() const;
};

struct Missing {
    std::string capability;          // what has no opcode, e.g. "hyper-connection mix"
    std::vector<uint32_t> layers;    // layers that need it (empty: global)
};

struct TokenPlan {
    std::vector<Launch> launches;
    std::vector<Missing> missing;
    uint32_t n_layers = 0;
    // Token-global values the host writes before the first launch of every token (core/vm_dataflow analyze()).
    std::vector<std::string> host_writes = {"$x", "$res"};
    // Layer-relative tensor names every TP rank holds whole (no row split, no AllReduce of their outputs), e.g. the
    // replicated qwen4exp token mixer (core/vm_lower_qwen4exp.hpp). Empty: the default role-driven split.
    std::vector<std::string> replicated_roles;
    // Mixer per-head state (GDN heads, GQA heads) is held whole on every rank (replicated mixer).
    bool replicate_mixer = false;
    // VJ_DS41_WOA_TP3: attn_o_a rows / attn_o_b K columns are 32-aligned R strips per rank (core/ds41_woa_tp3.hpp); the other mixer
    // tensors stay replicated. woa_groups / woa_R are the global grouped-projection geometry the engine cuts.
    bool woa_tp3 = false;
    uint32_t woa_groups = 0, woa_R = 0;
    // VJ_DS41_SHARD_ATTN_TP3=1: attention heads are partitioned ceil/floor across the TP ranks (core/ds41_shard_attn_tp3.hpp);
    // attn_q_b rows, q RoPE, csa_attn head loop and the touched wo_a group blocks / wo_b K blocks are rank-local.
    bool shard_attn_tp3 = false;
    uint32_t shard_attn_heads = 0, shard_attn_head_dim = 0, shard_attn_groups = 0, shard_attn_R = 0;
    std::vector<uint32_t> shard_attn_layers;
    bool is_shard_attn_layer(int32_t layer) const {
        return shard_attn_tp3 && layer >= 0 &&
               std::find(shard_attn_layers.begin(), shard_attn_layers.end(), static_cast<uint32_t>(layer)) != shard_attn_layers.end();
    }
    // Layers whose mixer is held whole on every rank even though replicate_mixer is false (every mixer tensor of the
    // layer replicated, full head count, no AllReduce after its output projection; its FFN keeps the default split): the bailingmoe3 MLA layers, whose 32
    // heads stay whole while the KDA layers are head-sharded (core/vm_lower_bailingmoe3.hpp). Empty: none.
    std::vector<uint32_t> replicated_layers;
    bool layer_replicated(int32_t layer) const {
        return replicate_mixer || (layer >= 0 && std::find(replicated_layers.begin(), replicated_layers.end(),
                                                           static_cast<uint32_t>(layer)) != replicated_layers.end());
    }
    // Longest context the plan is exact for (0: unbounded); the engine refuses a larger ctx.
    uint32_t max_ctx = 0;
    // VJ_DS41_FAST_PREFILL=1: launches carry the fast-prefill eligibility attrs (fast_prefill_q8 /
    // fast_prefill_mla / fast_prefill_moe_q3) consumed by the DS41 prefill dispatch. Default false: the
    // M = 1 decode plan and all existing paths are byte-for-byte unchanged.
    bool fast_prefill = false;
    bool trunk_ultra = false;  // DS41 narrow 128-thread trunk variants
    uint32_t dispatches() const { return static_cast<uint32_t>(launches.size()); }
    bool complete() const { return missing.empty(); }
    // dispatches <= 2.5 * n_layers (the super-kernel budget). Sparse MLA layers add one indexer launch each.
    bool within_budget() const { return n_layers && dispatches() * 2u <= 5u * n_layers; }
    std::string summary() const;
};
// A plan that dispatches the DeepSeek-V4.1 standalone kernels (mHC split / pre / post, router, grouped wo_a, KV ring, candidate
// select). Decided from the lowered plan, never from a model name: it is what keeps the iHC-MLA binder (core/vm_lower_hy4.hpp,
// which demands hc_<site>_base / _scale tensors for every HcReduce / HcPost) away from a plan whose mHC launches are standalone
// (w29 4(extra)).
inline bool is_ds41_plan(const TokenPlan& p) {
    for (const auto& l : p.launches)
        if (l.kernel == Kernel::Ds41Aux || l.kernel == Kernel::Ds41Router || l.kernel == Kernel::Ds41OLora ||
            l.kernel == Kernel::Ds41KvRing || l.kernel == Kernel::Ds41Cand || l.kernel == Kernel::Ds41Csa ||
            l.kernel == Kernel::Ds41CsaAttn || l.kernel == Kernel::Ds41Engram || l.kernel == Kernel::Ds41K7 ||
            l.kernel == Kernel::Ds41Rms || l.kernel == Kernel::Ds41Head)
            return true;
    return false;
}

// Builds the per-token decode plan (M = 1). `expert_fmt` is the routed-expert format the support gate settled.
// tp_ranks > 1 adds the tile-pipelined AllReduce (ArTile) after the mixer's output projection and after the FFN.
TokenPlan build_token_plan(const blueprint::Description& d, quant::NativeFormat expert_fmt, uint32_t tp_ranks = 1);

}  // namespace vegajet::vmplan
