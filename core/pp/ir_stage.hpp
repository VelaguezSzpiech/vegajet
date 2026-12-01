// SPDX-License-Identifier: AGPL-3.0-only
// Pipeline-parallel execution of a schema-2 IR graph (VJ-311 C311-5/C311-6).
//
// The frozen engine cannot be edited, so a stage is the IR graph itself: split_ir_graph cuts the
// whole model into one graph per stage, each stage runs it on the CPU interpreter (ir/cpu.cpp) in
// its own thread, and the stages talk over a pp::Link -- in-memory loopback or 127.0.0.1 sockets --
// shipping the boundary hidden states as Hidden frames.
//
// Frame payload layout, identical on every hop so a stage can forward it without understanding it:
//   [boundary values in `input_values` order][every whole-graph input, in `inputs` order]
// The boundary bytes are the previous stage's `output_values`; the metadata tail carries the
// per-request inputs (tokens, positions, state effects) that later stages still need for RoPE.
// The last stage publishes its `outputs` only. Tensors are raw F32/U32 bytes: the CPU interpreter
// reads the same bytes a single-graph reference run computes, so the hop is bit-exact.
#pragma once

#include "core/pp/pipeline.hpp"
#include "core/pp/stage_graph.hpp"
#include "ir/cpu.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vegajet::pp {

struct IrStageConfig {
    std::vector<uint32_t> stage_layers; // contiguous layer blocks, must sum to the graph's layers
    universal::CpuBindings weights;     // whole-graph weight tensors, keyed by whole-graph ValueId
    transport::pp::LinkModel link{};
    bool tcp = false; // true: 127.0.0.1 sockets; false: in-memory loopback links
    std::string host = "127.0.0.1";
    uint32_t slots = 4;                // micro-batches in flight (the link ring depth)
    double stall_timeout_ms = 30000.0; // whole-run deadline
};

class IrStagePipeline {
  public:
    IrStagePipeline(universal::Graph graph, IrStageConfig cfg);
    ~IrStagePipeline();
    IrStagePipeline(const IrStagePipeline&) = delete;
    IrStagePipeline& operator=(const IrStagePipeline&) = delete;

    // Splits the graph, then builds the links and one thread per stage (TCP handshakes here).
    status::Error start();
    void stop();

    // One micro-batch per binding set; every entry must carry the graph's inputs (tokens, positions,
    // state effects). Results come back in request order, keyed by whole-graph output ValueId.
    status::Error run(const std::vector<universal::CpuBindings>& batches, std::vector<universal::CpuBindings>& results);

    const IrStagePlan& stages() const { return plan_; }
    uint32_t stage_count() const { return plan_.stage_count(); }
    // Bit-exact reference for the last stage's outputs over `batch`, on one thread. State starts at
    // the same zero initial state the stages were built with, so this is the first-batch reference.
    universal::CpuBindings reference(const universal::CpuBindings& batch);

    PipelineStats stats() const;
    // "[pp] hop_us p50=.. p99=.. max=.. frames=.." -- the one line the rig callers grep for.
    std::string hop_line() const;

  private:
    void build_stage(std::vector<StageBytes>& fns, uint32_t stage);

    universal::Graph graph_;
    IrStageConfig cfg_;
    IrStagePlan plan_;
    status::Error split_error_;
    std::vector<universal::CpuState> states_;
    std::map<universal::ValueId, std::pair<size_t, universal::DType>> metadata_; // whole id -> offset/dtype
    size_t metadata_bytes_ = 0;
    std::unique_ptr<Pipeline> pipeline_;
};

} // namespace vegajet::pp
