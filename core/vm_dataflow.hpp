// SPDX-License-Identifier: AGPL-3.0-only
// Token-program dataflow: every op of a lowered TokenPlan names the values it reads and writes (Launch::io,
// "w1,w2<r1,r2"); this module checks the three invariants and lays the values out with an interval allocator.
//   1. no value is read before it is written (host-written values count as written before the first launch),
//   2. no value is written without being read before its next write (dropped outputs; '!' sinks exempt, and the
//      last write of a token-global '$' value is exempt: it persists to the next token's reset),
//   3. values whose live ranges overlap never share bytes, and two values of one launch never share bytes at all
//      (checked pairwise on the final layout): a launch is one dispatch, so phase separation inside it is only as
//      real as the kernel keeps it, and a fusion may drop the GridBarriers that separate the plan's phases.
// Ops of one phase (between GridBarriers) run concurrently, so a value written in a phase may not be touched by any
// other op of that phase. Names: "$x" token-global; "!logits" a sink; anything else is layer-local and becomes
// "L<layer>.<name>" ("H.<name>" outside the layers), so one layer never sees another layer's value.
#pragma once

#include "core/vm_layer_program.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace vegajet::vmflow {

struct Value {
    std::string name;       // qualified ("L3.nq", "$x", "!logits")
    std::string base;       // unqualified ("nq", "x", "logits")
    int32_t layer = -1;     // owning layer (-1: token-global or outside the layers)
    size_t launch = SIZE_MAX; // owning launch index (SIZE_MAX for token-global '$' or sink '!')
    uint32_t def = 0;       // first phase that writes it
    uint32_t last = 0;      // last phase that reads (or writes) it
    uint64_t bytes = 0;     // set by allocate()
    uint64_t offset = 0;    // byte offset in the value arena, set by allocate()
};

struct OpFlow {
    size_t launch = 0, index = 0;  // position in the TokenPlan
    uint32_t phase = 0;            // global phase number (concurrency domain)
    vm::Opcode op{};
    std::vector<std::string> reads, writes;  // qualified names
};

struct Flow {
    std::vector<OpFlow> ops;                  // annotated ops, program order (GridBarriers excluded)
    std::map<std::string, Value> values;
    std::vector<std::string> unannotated;     // "<kernel> layer L op <opcode>" for ops without an io entry
    std::vector<std::string> errors;          // invariant 1 / 2 / phase-hazard violations
    uint64_t arena_bytes = 0;                 // set by allocate()
    bool ok() const { return errors.empty(); }
    // the value an op operand names, by base name ("" when the op does not touch it)
    const Value* find(const OpFlow& op, const std::string& base) const;
};

// Parse the plan's io annotations and check invariants 1 and 2 plus same-phase hazards. host_writes: token-global
// values the host writes before the first launch of every token (the embedding row into "$x", zeros into "$res").
Flow analyze(const vmplan::TokenPlan& plan, const std::vector<std::string>& host_writes = {"$x", "$res"});

// Interval allocation: values sorted by first write, each placed at the lowest aligned offset that overlaps neither a
// value whose live range intersects its own nor any other value of its own launch. bytes(base, layer) sizes a value
// for this rank; 0 refuses.
bool allocate(Flow& f, const std::function<uint64_t(const std::string& base, int32_t layer)>& bytes, uint64_t align,
              std::string* why);

// Invariant 3 on the final layout: every pair of values with intersecting live ranges has disjoint bytes.
bool check_layout(const Flow& f, std::string* why);

}  // namespace vegajet::vmflow
