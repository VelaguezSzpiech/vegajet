// SPDX-License-Identifier: AGPL-3.0-only
// Capability-driven fusion planner for the universal IR.
//
// Input is a schema-2 universal::Graph: typed ops (OpKind) plus roles. The planner reads no
// model name and no architecture string at all; it groups adjacent ops whose capabilities
// compose into one super-kernel candidate and reports, per candidate, an explicit decision
// trace (match -> legality -> decision) carrying the numbers that decided it.
//
// Hard envelope of one super-kernel on the target part:
//   VGPR <= 64, .text < 24576 B, grid <= 240 workgroups.
// The per-op cost table is modeled from the kernel family each op lowers to (the descriptor
// opcodes in ops/kernels/vj_vm_desc.hpp). It is a planning input, not a measurement.
//
// An unfused candidate is a fallback: it is labelled "unfused (fallback)" and carries the
// first violated constraint. Nothing here may describe an unfused fallback as tuned or
// optimised, and a candidate whose group has no shipped opcode is labelled "new kernel"
// rather than being presented as an available path.
//
// Pure data + std algorithms, CPU only, host-side descriptor ABI only: no device headers.
#pragma once

#include "ir/graph.hpp"
#include "ops/kernels/vj_vm_desc.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::fusion {

// One schema-2 op kind, spelled once so the cost table and the rules stay readable.
using universal::OpKind;

// What an op does to the data it touches. Fusion is decided on these bits plus resource
// cost; no branch here is keyed on a model or an architecture name.
enum Cap : uint32_t {
    kAlias = 1u << 0,          // zero-cost view/alias: no phase of its own
    kRowVectors = 1u << 1,     // elementwise over [rows, cols]
    kRowReduce = 1u << 2,      // reduces along the row (RMSNorm, top-k, mixture)
    kStreamsWeights = 1u << 3, // reads a weight matrix and drives the launch grid
    kQuantizes = 1u << 4,      // produces a packed activation
    kConsumesQuant = 1u << 5,  // reads a packed activation
    kRoutes = 1u << 6,         // emits expert ids / probabilities
    kExpertGather = 1u << 7,   // gathers routed expert weights
    kMixer = 1u << 8,          // token mixer (attention or recurrence)
    kBarrier = 1u << 9         // host-visible barrier: never fused across
};
uint32_t capabilities(OpKind);
bool is_alias(OpKind);
bool is_barrier(OpKind);

// Hard envelope of one super-kernel.
struct Budget {
    uint32_t max_vgpr = 64;
    uint32_t max_text_bytes = 24576;
    uint32_t max_workgroups = 240;
};
inline constexpr Budget kDefaultBudget{};

// Modeled cost of one op emitted as its own kernel: register peak and instruction bytes.
struct Cost {
    uint32_t vgpr = 0;
    uint32_t text = 0;
};

// Grows with the schema-2 op enum: an appended kind extends the table instead of
// silently indexing past it.
constexpr size_t kOpKindCount = static_cast<size_t>(universal::OpKind::Bias) + 1;

struct CostTable {
    Cost table[kOpKindCount]{};
    Cost get(OpKind) const;
    void set(OpKind, Cost);
};
CostTable default_cost_table();

// A fusion shape: an adjacent op sequence, the super-kernel it forms, and the descriptors
// that realize it. An empty opcode list means no shipped opcode covers the group yet, so the
// candidate is a new-kernel request, never a claim that the path exists.
struct Rule {
    const char* name;
    std::vector<OpKind> kinds;
    std::vector<vegajet::vm::Opcode> opcodes;
};
const std::vector<Rule>& fusion_rules();

enum class Stage { Match, Legality, Decision };
struct TraceStep {
    Stage stage;
    std::string detail;
};
enum class Outcome { Fused, Unfused };

struct Candidate {
    size_t begin = 0, end = 0; // node range [begin, end)
    std::string group;         // rule name, or "op" for a node no rule starts at
    Outcome outcome = Outcome::Unfused;
    std::string reason;        // first violated constraint; empty iff fused
    std::vector<vegajet::vm::Opcode> opcodes;
    bool needs_new_kernel = false;
    uint32_t vgpr = 0, text = 0, workgroups = 0;
    std::vector<TraceStep> trace;
    size_t nodes() const { return end - begin; }
    // "fused" | "fused (new kernel)" | "unfused (fallback)"
    const char* label() const;
    std::string describe() const;
};

struct FusionPlan {
    Budget budget = kDefaultBudget;
    uint32_t tokens = 1;
    size_t total_nodes = 0;
    size_t fused_nodes = 0;
    std::vector<Candidate> candidates;
    size_t fused_count() const;
    size_t unfused_count() const;
    bool covers_all() const; // candidates partition [0, total_nodes)
    std::string describe() const;
};

// tokens is the step's token count: the modeled launch grid of a weight-streaming phase
// grows with it, which is the only budget that moves with the step shape.
FusionPlan plan_fusion(const universal::Graph&, uint32_t tokens = 1,
                       const Budget& = kDefaultBudget, const CostTable& = default_cost_table());

const char* op_name(OpKind);
const char* opcode_name(vegajet::vm::Opcode);

} // namespace vegajet::fusion
