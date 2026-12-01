// SPDX-License-Identifier: AGPL-3.0-only
// SlimSpec draft head on the CPU interpreter: the sidecar operands become a 5-node
// universal IR graph, so the same head can be replayed (`vj_ir_replay`) and compared
// with a device implementation without a second definition of the math.
//
//   hidden (rows x d) --Linear(w1 f x d)--> gate --SiLU--> act
//                     --Linear(w2 r x f)--> z --Linear(u V x r)--> logits
//                     --Softmax--> probs
//
// One pass answers `rows` draft positions at once; rows <= spec.positions. The drafter
// only consumes logits/probs rows the target will actually verify.
#pragma once

#include "core/draft_sidecar.hpp"
#include "ir/cpu.hpp"
#include "ir/graph.hpp"

#include <string>
#include <vector>

namespace vegajet::draft {

struct SlimHeadGraph {
    universal::Graph graph;
    universal::ValueId hidden = 0, w1 = 0, w2 = 0, u = 0, logits = 0, probs = 0;
    uint32_t rows = 0;
};

// Deterministic SSA layout; the caller binds `hidden` plus the three weight rows.
SlimHeadGraph build_slim_head_graph(const SlimHeadSpec&, uint32_t rows);

class SlimHead {
  public:
    SlimHead() = default;
    explicit SlimHead(Sidecar s);
    static SlimHead load(const std::string& path);

    bool ready() const { return ready_; }
    const SlimHeadSpec& spec() const { return side_.spec; }
    uint32_t rank() const { return side_.spec.rank; }
    uint32_t positions() const { return side_.spec.positions; }
    const Sidecar& sidecar() const { return side_; }

    // One interpreter pass over `rows` hidden states. Throws std::invalid_argument on
    // a shape/binding mismatch (the interpreter's own contract) and rethrows nothing
    // else; logits is rows x V and probs is its row-wise softmax.
    void run(const float* hidden, uint32_t rows, std::vector<float>& logits, std::vector<float>& probs) const;

    // Reference math without the interpreter (same accumulation order as ir/cpu.cpp),
    // used by the reconstruction test to keep the graph honest.
    void ref_logits(const float* hidden, uint32_t rows, std::vector<float>& logits) const;

  private:
    Sidecar side_;
    bool ready_ = false;
};

} // namespace vegajet::draft
