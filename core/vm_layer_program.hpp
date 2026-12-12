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

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::vmplan {

// MoeIq: one expert-indexed GemvIqPacked per launch (ops/kernels/vj_vm_moe_iq.hip); kernel_name() is the family stem
// and the engine appends the bound tensor's GGML type (vj_vm_moe_iq_18 for IQ3_XXS).
enum class Kernel : uint8_t { Attn = 0, Ffn = 1, Aux = 2, Gdn = 3, Mla = 4, Qsa = 5, Index = 6, FfnIq = 7, Engram = 8, MoeIq = 9 };
// Metadata only: absent or Unknown never implies either storage layout.
enum class ActivationLayout : uint8_t { Unknown, Shared, SelectedSlot };
const char* kernel_name(Kernel k);

// Opcodes each VM kernel dispatches (mirrors the switch in vj_universal_vm.hip).
const std::vector<vm::Opcode>& kernel_opcodes(Kernel k);
bool kernel_runs(Kernel k, vm::Opcode op);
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
    // Longest context the plan is exact for (0: unbounded); the engine refuses a larger ctx.
    uint32_t max_ctx = 0;
    uint32_t dispatches() const { return static_cast<uint32_t>(launches.size()); }
    bool complete() const { return missing.empty(); }
    // dispatches <= 2.5 * n_layers (the super-kernel budget). Sparse MLA layers add one indexer launch each.
    bool within_budget() const { return n_layers && dispatches() * 2u <= 5u * n_layers; }
    std::string summary() const;
};

// Builds the per-token decode plan (M = 1). `expert_fmt` is the routed-expert format the support gate settled.
// tp_ranks > 1 adds the tile-pipelined AllReduce (ArTile) after the mixer's output projection and after the FFN.
TokenPlan build_token_plan(const blueprint::Description& d, quant::NativeFormat expert_fmt, uint32_t tp_ranks = 1);

}  // namespace vegajet::vmplan
