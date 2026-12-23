// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "ops/kernels/vj_coprune.hpp"
#include <cstdint>
#include <array>
#include <vector>

namespace vegajet::kfd { struct KapatchChain; }
namespace vegajet::vmengine {
struct Ds41VerifyMri;

// State shared by speculative verify's guarded pass and dispatch expansion.
struct Ds41VerifyPass {
    Ds41VerifyMri* mri = nullptr;
    kfd::KapatchChain* chain = nullptr; // single-use verify seed for this pass only
    struct Logits { uint64_t va = 0; uint32_t rows = 0, row0 = 0; };
    vjcoprune::Config cp;
    bool adaptive = false;
    bool pruned = false;
    bool allow_fitq_prune = false; // unguarded greedy linear verification only
    uint32_t moe_live_rows = 0; // greedy linear verify only; 0 = no dead tail
    bool full_template_hit = false;  // replayed the complete table; no per-run template builds
    bool prepare_only = false;       // setup scratch replica: compile and preflight, no inputs or submission
    // AcceptMoE per-position survival weights w_m = prod_{j<m} p_j (token 0 = 1.0), uploaded per verify pass.
    std::array<float, 6> commit{};
    std::vector<Logits> logits;  // populated only for guarded passes with a materialized head
    std::array<float, 6> maxima{};
    // W88 tree verify: non-zero = the M rows are a token tree (vj_ds41_verify_tree.hpp `anc`). prefill_chunk then
    // runs the tree twins and leaves every branch row's state in scratch; `tree_refused` = it declined before any
    // dispatch (the caller runs linear verify instead).
    uint64_t tree_anc = 0;
    bool tree_refused = false;
};
} // namespace vegajet::vmengine
