// SPDX-License-Identifier: AGPL-3.0-only
// M4 host proposal v24k (v24h salvage), v24q recomposition on d50aa3d (G2f): which LatentAttention value operands may stay as their Q8_0 disk rows.
// Header-only and pure (no engine state) so the CPU tests exercise the exact code the engine calls.
// Selection inputs are opcode, the plan's consumers resolved to the record the binders actually bind, disk quant
// type, tensor geometry vs the plan's dims and ownership only: never a model or family name.
#pragma once

#include "core/vm_layer_program.hpp"
#include "ops/kernels/vj_vm_desc.hpp"

#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace vegajet::vmlatent {

// Extreme-2C (VEGAJET_GENESIS_KV_W4=1): LatentAttention op.aux0 of a W4 value record. The record is the
// VJ_Q4_DOT8 image (quant::repack_to_vj_q4_dot8) of this rank's [heads * output_dim][rank] Q8_0 rows: the nibble
// plane (rank / 2 B per row) then the FP16 scale plane (rank / 16 B per row), 18 B per 32 weights. Only
// vj_hy4_mla_straight decodes it; vj_universal_vm refuses it through status bit 0, and the engine refuses to
// publish a W4 record on any launch that does not run the straight MLA kernel.
constexpr uint32_t kLatentValueW4 = 4u;
inline uint64_t w4_image_bytes(uint64_t rows, uint64_t cols) { return rows * (cols / 32) * 18; }

// Every alternative of a role, without the trailing '?' and any "@a:b" row range; '/' prefixes are kept.
// Role grammar: core/vm_layer_program.hpp Launch::roles.
inline std::vector<std::string> role_alternatives(const std::string& role) {
    std::vector<std::string> out;
    size_t a = 0;
    while (a <= role.size()) {
        size_t e = role.find('|', a);
        if (e == std::string::npos) e = role.size();
        std::string n = role.substr(a, e - a);
        if (!n.empty() && n.back() == '?') n.pop_back();
        const size_t at = n.find('@');
        if (at != std::string::npos) n.resize(at);
        if (!n.empty()) out.push_back(n);
        a = e + 1;
    }
    return out;
}

// Canonical tensor names one role alternative can bind to, as the engine's binders resolve it: "/x" -> x, otherwise
// "blk.<layer>.x". The generic GEMV binder prefixes even layer -1 while the by-name helpers read a bare x there, so a
// layer < 0 mention yields both spellings (an over-approximation keeps the "other" set conservative).
inline std::vector<std::string> resolve(int32_t layer, const std::string& alt) {
    if (alt.empty()) return {};
    if (alt[0] == '/') return {alt.substr(1)};
    std::vector<std::string> r{"blk." + std::to_string(layer) + "." + alt};
    if (layer < 0) r.push_back(alt);
    return r;
}

// The record the engine binds as a LatentAttention value operand at `layer` ("" for layer < 0: nothing is bound).
// v24k: the parent binding contract is kept. The binder always reads the layer-local value record
// blk.<layer>.attn_v_b.weight (the parent's wva(L, "attn_v_b.weight")) whatever the role says, so the role never
// redirects the binding to another record. `exact` is set only when the role is one mandatory, unsliced alternative
// that resolves to that same record ("attn_v_b.weight" or the same-layer absolute "/blk.<layer>.attn_v_b.weight");
// only then may the record stay as Q8_0 rows. Any other role (empty, optional, alternatives, row range, another
// layer's record, another or a missing tensor) is unsupported: parent semantics, the implicit record as FP32.
// The selector (scan) and the binder share this function, so both always name the same record.
inline std::string value_operand(int32_t layer, const std::string& role, bool* exact) {
    if (exact) *exact = false;
    if (layer < 0) return {};
    const std::string v = "blk." + std::to_string(layer) + ".attn_v_b.weight";
    const auto alts = role_alternatives(role);
    if (exact) *exact = alts.size() == 1 && role == alts[0] && resolve(layer, alts[0]).front() == v;
    return v;
}

struct Use {
    std::set<std::string> value;  // canonical records bound by a LatentAttention through an exact value role
    std::set<std::string> other;  // canonical records any other binding (or a non-exact value binding) may read
    std::set<std::string> bound;  // every record a LatentAttention binds as its value (exact or implicit): its image
                                  // must be a value encoding (FP32 rows or Q8_0 rows), never a native GEMV image
    bool latent = false;          // the plan executes at least one LatentAttention (with or without a role)
};

// One pass over the plan, keyed by the binder's resolved record identity (never by spelling): an absolute alias
// "/blk.N.x" and the layer-relative "x" at layer N are the same record. Implicit operands count: a LatentAttention
// without an exact role still binds its implicit value record (as FP32), which is an "other" use of that record.
// A LatentAttention role is never read by the binder beyond value_operand, so its alternatives are not consumers.
inline Use scan(const std::vector<vmplan::Launch>& launches) {
    Use u;
    for (const auto& l : launches)
        for (size_t i = 0; i < l.ops.size(); ++i) {
            const std::string role = i < l.roles.size() ? l.roles[i] : std::string();
            if (l.ops[i] == vm::LatentAttention) {
                u.latent = true;
                bool exact = false;
                const std::string v = value_operand(l.layer, role, &exact);
                if (!v.empty()) (exact ? u.value : u.other).insert(v);
                if (!v.empty()) u.bound.insert(v);
                continue;
            }
            for (const auto& alt : role_alternatives(role))
                for (const auto& n : resolve(l.layer, alt)) u.other.insert(n);
        }
    return u;
}

// LatentDesc.rank (= kv_lora) the kernel can stage: both value encodings share float s_lat[kLatentMaxRank]. The
// engine factory refuses a plan that executes a LatentAttention with a wider latent before it opens a backend;
// VmEngine::create, setup_replica and the descriptor bind repeat the check, whichever storage the operand has.
inline bool rank_fits(uint64_t rank) { return rank <= vm::kLatentMaxRank; }

// v24k unified, encoding-independent V-B binding validation. Every LatentAttention descriptor passes this before it
// is published: the resolved record must exist, have a device address, be a value image (FP32 rows or Q8_0 rows),
// have exactly the layer's [heads * output_dim][rank] shape, a row stride implied by its encoding, and backing (the
// allocation and, when uploaded, the device image) that covers the launch's actual read span, all overflow-checked.
// Inputs are the record's own fields (core/vm_engine.hpp WeightRec), copied so the check stays pure and testable.
struct ValueRecord {
    bool found = false;           // the binder resolved a record of this name on this rank
    std::string name;
    uint64_t va = 0, bytes = 0;   // allocation
    uint64_t image_bytes = 0;     // uploaded device image (0: not uploaded)
    uint64_t rows = 0, cols = 0;  // this rank's rows, and the tensor's ne[0] (full_cols)
    bool q8_rows = false, latent_value = false;
    bool w4_rows = false;  // Extreme-2C: the compact rows were re-encoded as W4 (always with q8_rows)
    bool f16_rows = false; // Ling W4 MLA: attn_v_b stored as compact FP16 rows (rank * 2 B per row)
};
struct ValueLaunch {
    uint64_t layer_heads = 0;  // the layer's query heads (bd.q_heads[L] or n_q_heads): the tensor's head count
    uint64_t heads = 0;        // LatentDesc.heads this rank executes (rows [0, heads * output_dim) are read)
    uint64_t rank = 0;         // LatentDesc.rank (kv_lora)
    uint64_t output_dim = 0;   // LatentDesc.output_dim (v_head_dim)
    bool exact = false;        // value_operand's exact flag
};
struct ValueBinding {
    uint32_t aux0 = vm::kLatentValueF32;
    uint64_t row_bytes = 0, span = 0;  // the launch's row stride and read extent from va
};
// Returns "" and fills *out when the binding is safe to publish; otherwise the refusal reason.
inline std::string check_value(const ValueRecord& r, const ValueLaunch& l, ValueBinding* out) {
    const std::string who = r.name + ": LatentAttention value ";
    if (!r.found) return who + "record is not in the artifact (required operand)";
    if (!r.va) return who + "record has no device address on this rank (required operand)";
    if (!r.latent_value && !r.q8_rows && !r.f16_rows)
        return who + "record is not a value image (FP32 / Q8_0 / F16 rows)";
    if (r.w4_rows && !r.q8_rows) return who + "W4 rows without the compact-rows encoding";
    if (r.f16_rows && (r.q8_rows || r.w4_rows)) return who + "F16 rows combined with another compact encoding";
    if ((r.q8_rows || r.f16_rows) && !l.exact) return who + "compact rows bound through a non-exact LatentAttention role";
    // Each rank owns its contiguous whole-head slice [0, heads * output_dim) from va (either full layer or TP-sharded).
    if ((r.q8_rows || r.f16_rows) && !r.image_bytes) return who + "compact rows are not uploaded on this rank";
    if (!l.rank || !rank_fits(l.rank) || ((r.q8_rows || r.f16_rows) && l.rank % 32u))
        return who + "rank " + std::to_string(l.rank) + " is not a supported latent width for this encoding";
    if (!l.heads || !l.output_dim || l.heads > l.layer_heads)
        return who + "launch geometry heads " + std::to_string(l.heads) + "/" + std::to_string(l.layer_heads) +
               " x output_dim " + std::to_string(l.output_dim) + " is empty or exceeds the layer";
    if (r.cols != l.rank)
        return who + "columns " + std::to_string(r.cols) + " do not match the latent rank " + std::to_string(l.rank);
    // all factors below are bounded: rank <= kLatentMaxRank, and heads/output_dim come from 32-bit descriptor fields
    const uint64_t row_bytes = r.w4_rows ? l.rank / 32u * 18u
                              : r.q8_rows ? l.rank / 32u * 34u
                              : r.f16_rows ? l.rank * 2u
                                           : l.rank * 4u;
    if (l.layer_heads > UINT32_MAX || l.heads > UINT32_MAX || l.output_dim > UINT32_MAX)
        return who + "launch geometry exceeds the descriptor fields";
    const uint64_t want_rows = l.heads * l.output_dim, need_rows = l.heads * l.output_dim;
    if (r.rows != want_rows)
        return who + "rows " + std::to_string(r.rows) + " do not match the local head geometry " +
               std::to_string(l.heads) + " heads x " + std::to_string(l.output_dim) + " = " +
               std::to_string(want_rows);
    if (r.rows > UINT64_MAX / row_bytes || need_rows > UINT64_MAX / row_bytes)
        return who + "extent overflows";
    const uint64_t own = r.rows * row_bytes, span = need_rows * row_bytes;
    if (r.bytes < own || (r.image_bytes && r.image_bytes != own))
        return who + "backing (allocation " + std::to_string(r.bytes) + " B, image " + std::to_string(r.image_bytes) +
               " B) does not hold " + std::to_string(r.rows) + " rows of " + std::to_string(row_bytes) + " B (" +
               (r.w4_rows ? "W4 rows" : r.q8_rows ? "Q8_0 rows" : r.f16_rows ? "F16 rows" : "FP32 rows") + ")";
    if (span > r.bytes || (r.image_bytes && span > r.image_bytes) || r.va > UINT64_MAX - span)
        return who + "launch span " + std::to_string(span) + " B exceeds its backing";
    if (out)
        *out = ValueBinding{r.w4_rows ? kLatentValueW4
                                  : r.q8_rows ? vm::kLatentValueQ8_0
                                  : r.f16_rows ? vm::kLatentValueF16
                                               : vm::kLatentValueF32,
                            row_bytes, span};
    return {};
}

// V = K (DS41: no attn_v_b, K = V = one shared latent row). The launch binds no value record; the kernel copies the
// weighted latent. Safe only when the head output is exactly the latent row.
inline std::string check_identity(const ValueLaunch& l) {
    const std::string who = "LatentAttention V = K binding: ";
    if (!l.rank || !rank_fits(l.rank) || (l.rank & 63u)) return who + "rank " + std::to_string(l.rank) + " is not a supported latent width";
    if (l.output_dim != l.rank) return who + "output_dim " + std::to_string(l.output_dim) + " != rank " + std::to_string(l.rank);
    if (!l.heads || l.heads > l.layer_heads) return who + "heads " + std::to_string(l.heads) + " exceeds the layer";
    return {};
}

struct Operand {
    std::string name;  // canonical tensor name (the binder's by_name key)
    uint32_t disk_type = 0;
    uint64_t cols = 0, rows = 0;  // ne[0], and the product of the remaining dims (heads * output_dim)
    bool rank0_only = false;      // embedded MTP layer: out of M4's scope, stays FP32
    // v24q ownership gate (fail-closed defaults): the weights are streamed to the device at setup (not a dry plan),
    // and every rank holds the whole record and runs every head of its layer (TP1, or a replicated mixer).
    bool uploaded = false, full_layer = false;
};

// The plan's dims: LatentDesc.rank (= kv_lora) and output_dim (= v_head_dim). Q8_0 rows only when every consumer the
// plan names for this exact record is an exact LatentAttention value binding. Any by-name read the plan does not
// name is refused at bind time (VmEngine::setup_replica), never served from the compact allocation.
// v24q: also only for uploaded weights and full layer ownership; every divisor is checked non-zero first.
inline bool keep_q8_rows(const Use& u, const Operand& t, uint32_t kv_lora, uint32_t v_head_dim) {
    return t.uploaded && t.full_layer && u.value.count(t.name) && !u.other.count(t.name) && !t.rank0_only &&
           t.cols != 0 && t.cols == kv_lora && v_head_dim != 0 && t.rows != 0 && t.rows % v_head_dim == 0 &&
           t.rows <= UINT64_MAX / 4 / t.cols && vm::latent_value_encoding(t.disk_type, t.cols) == vm::kLatentValueQ8_0;
}
// Full layer ownership for LatentAttention: share() hands every rank the whole head count only at TP1 or under a
// replicated mixer; any other split would need a per-rank head origin, which this path never invents.
inline bool full_layer_ownership(uint32_t /*tp*/, bool /*replicate_mixer*/) { return true; }

inline bool plan_rank_fits(const Use& u, uint64_t kv_lora) { return !u.latent || rank_fits(kv_lora); }
inline std::string rank_refusal(uint64_t kv_lora) {
    return "LatentAttention: kv_lora " + std::to_string(kv_lora) + " exceeds the kernel's " +
           std::to_string(vm::kLatentMaxRank) + "-float latent staging";
}

inline uint64_t image_bytes(const Operand& t, bool q8) { return q8 ? t.rows * (t.cols / 32) * 34 : t.rows * t.cols * 4; }

}  // namespace vegajet::vmlatent
