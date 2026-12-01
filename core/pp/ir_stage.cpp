// SPDX-License-Identifier: AGPL-3.0-only
#include "core/pp/ir_stage.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace vegajet::pp {

namespace {

using namespace universal;
using status::ErrorCode;

size_t bytes_of(const ValueDesc& v) {
    return static_cast<size_t>(byte_count(v));
}

CpuTensor decode(const ValueDesc& v, const uint8_t* bytes) {
    CpuTensor t;
    t.dtype = v.dtype;
    t.shape = v.shape;
    const auto n = static_cast<size_t>(element_count(v.shape));
    if (v.dtype == DType::F32) {
        t.f32.resize(n);
        std::memcpy(t.f32.data(), bytes, n * sizeof(float));
    } else {
        t.u32.resize(n);
        std::memcpy(t.u32.data(), bytes, n * sizeof(uint32_t));
    }
    return t;
}

void append(std::vector<uint8_t>& out, const CpuTensor& t) {
    const bool f32 = t.dtype == DType::F32;
    const void* data = f32 ? static_cast<const void*>(t.f32.data()) : static_cast<const void*>(t.u32.data());
    const size_t bytes = (f32 ? t.f32.size() : t.u32.size()) * 4;
    const auto* p = static_cast<const uint8_t*>(data);
    out.insert(out.end(), p, p + bytes);
}

CpuState zero_state(const Graph& g) {
    CpuState state;
    for (const auto& s : g.states) {
        CpuTensor t;
        t.dtype = s.dtype;
        t.shape = s.shape;
        if (s.dtype == DType::F32)
            t.f32.assign(static_cast<size_t>(element_count(s.shape)), 0.0f);
        else
            t.u32.assign(static_cast<size_t>(element_count(s.shape)), 0u);
        state.emplace(s.id, std::move(t));
    }
    return state;
}

} // namespace

IrStagePipeline::IrStagePipeline(Graph graph, IrStageConfig cfg) : graph_(std::move(graph)), cfg_(std::move(cfg)) {
    plan_ = split_ir_graph(graph_, cfg_.stage_layers);
    if (!plan_) {
        split_error_ = plan_.error ? plan_.error : status::Error{ErrorCode::NoPlan, "stage split failed"};
        return;
    }
    states_.resize(plan_.stage_count());
    for (uint32_t s = 0; s < plan_.stage_count(); ++s)
        states_[s] = zero_state(plan_.stages[s].graph);
    // Request-header offsets: every whole-graph input, in `inputs` order.
    size_t offset = 0;
    for (ValueId id : graph_.inputs) {
        const ValueDesc& v = graph_.values.at(id);
        metadata_.emplace(id, std::make_pair(offset, v.dtype));
        offset += bytes_of(v);
    }
    metadata_bytes_ = offset;
}

IrStagePipeline::~IrStagePipeline() {
    stop();
}

status::Error IrStagePipeline::start() {
    if (split_error_) return split_error_;
    if (pipeline_) return {ErrorCode::InvalidInput, "pipeline already started"};
    StagePlan plan;
    plan.ok = true;
    plan.throughput.assign(plan_.stage_count(), 1.0);
    uint64_t pos = 0;
    for (const auto& stage : plan_.stages) {
        plan.layers.push_back(shard::Range{pos, pos + stage.layers});
        pos += stage.layers;
    }
    PipelineConfig cfg;
    cfg.plan = std::move(plan);
    cfg.ring_depth = cfg_.slots;
    cfg.link = cfg_.link;
    cfg.tcp = cfg_.tcp;
    cfg.host = cfg_.host;
    cfg.stall_timeout_ms = cfg_.stall_timeout_ms;

    std::vector<StageBytes> fns;
    fns.reserve(plan_.stage_count());
    for (uint32_t s = 0; s < plan_.stage_count(); ++s)
        build_stage(fns, s);
    pipeline_ = std::make_unique<Pipeline>(cfg, std::move(fns));
    return pipeline_->start();
}

void IrStagePipeline::stop() {
    if (pipeline_) pipeline_->stop();
}

void IrStagePipeline::build_stage(std::vector<StageBytes>& fns, uint32_t stage) {
    const IrStageGraph& sg = plan_.stages[stage];
    const bool last = stage + 1 == plan_.stage_count();
    size_t boundary_bytes = 0;
    for (ValueId id : sg.input_values)
        boundary_bytes += bytes_of(sg.graph.values.at(id));
    fns.push_back([this, &sg, stage, last, boundary_bytes](uint32_t, const std::vector<uint8_t>& in,
                                                           std::vector<uint8_t>& out) {
        const size_t expected = boundary_bytes + metadata_bytes_;
        if (in.size() != expected)
            throw std::invalid_argument("stage " + std::to_string(stage) + " payload is " + std::to_string(in.size()) +
                                        " bytes, expected " + std::to_string(expected));
        CpuBindings bindings;
        for (const auto& [sid, wid] : sg.weight_values) {
            const auto it = cfg_.weights.find(wid);
            if (it == cfg_.weights.end())
                throw std::invalid_argument("stage " + std::to_string(stage) + " has no weight binding for value " +
                                            std::to_string(wid));
            bindings.emplace(sid, it->second);
        }
        size_t offset = 0;
        for (ValueId id : sg.input_values) {
            const ValueDesc& v = sg.graph.values.at(id);
            bindings.emplace(id, decode(v, in.data() + offset));
            offset += bytes_of(v);
        }
        for (const auto& [sid, wid] : sg.graph_inputs) {
            const auto meta = metadata_.find(wid);
            if (meta == metadata_.end())
                throw std::invalid_argument("graph input " + std::to_string(wid) + " is not in the request header");
            if (!bindings.emplace(sid, decode(sg.graph.values.at(sid), in.data() + boundary_bytes + meta->second.first))
                     .second)
                throw std::invalid_argument("stage " + std::to_string(stage) + " binds one value twice");
        }
        const CpuBindings values = interpret(sg.graph, bindings, states_[stage]);
        out.clear();
        for (ValueId id : sg.graph.outputs)
            append(out, values.at(id));
        if (!last) out.insert(out.end(), in.begin() + static_cast<std::ptrdiff_t>(boundary_bytes), in.end());
    });
}

status::Error IrStagePipeline::run(const std::vector<CpuBindings>& batches, std::vector<CpuBindings>& results) {
    if (split_error_) return split_error_;
    if (!pipeline_) return {ErrorCode::InvalidInput, "pipeline is not started"};
    std::vector<std::vector<uint8_t>> payloads;
    payloads.reserve(batches.size());
    for (const auto& batch : batches) {
        std::vector<uint8_t> payload(metadata_bytes_, 0);
        for (ValueId id : graph_.inputs) {
            const ValueDesc& v = graph_.values.at(id);
            const auto it = batch.find(id);
            if (it == batch.end())
                return {ErrorCode::InvalidInput, "micro-batch is missing graph input '" + v.debug_name + "'"};
            try {
                validate_tensor(v, it->second);
            } catch (const std::invalid_argument& e) {
                return {ErrorCode::InvalidInput, e.what()};
            }
            const size_t offset = metadata_.at(id).first;
            const void* data = v.dtype == DType::F32 ? static_cast<const void*>(it->second.f32.data())
                                                     : static_cast<const void*>(it->second.u32.data());
            std::memcpy(payload.data() + offset, data, bytes_of(v));
        }
        payloads.push_back(std::move(payload));
    }
    std::vector<std::vector<uint8_t>> out;
    if (status::Error err = pipeline_->run_bytes(payloads, out)) return err;
    const IrStageGraph& last = plan_.stages.back();
    results.clear();
    results.reserve(out.size());
    for (auto& payload : out) {
        CpuBindings batch;
        size_t offset = 0;
        for (size_t i = 0; i < last.graph.outputs.size(); ++i) {
            const ValueDesc& v = last.graph.values.at(last.graph.outputs[i]);
            batch.emplace(last.output_sources[i], decode(v, payload.data() + offset));
            offset += bytes_of(v);
        }
        if (offset != payload.size())
            return {ErrorCode::ExecutionFailed, "last stage produced " + std::to_string(payload.size()) +
                                                    " bytes, expected " + std::to_string(offset)};
        results.push_back(std::move(batch));
    }
    return {};
}

CpuBindings IrStagePipeline::reference(const CpuBindings& batch) {
    CpuBindings bindings = cfg_.weights;
    for (ValueId id : graph_.inputs) {
        const auto it = batch.find(id);
        if (it != batch.end()) bindings.emplace(id, it->second);
    }
    CpuState state = zero_state(graph_);
    const CpuBindings values = interpret(graph_, bindings, state);
    CpuBindings out;
    for (ValueId id : graph_.outputs)
        out.emplace(id, values.at(id));
    return out;
}

PipelineStats IrStagePipeline::stats() const {
    return pipeline_ ? pipeline_->stats() : PipelineStats{};
}

std::string IrStagePipeline::hop_line() const {
    const PipelineStats s = stats();
    char buf[192];
    std::snprintf(buf, sizeof buf, "[pp] hop_us p50=%.1f p99=%.1f max=%.1f frames=%llu micro_batches=%llu",
                  s.hop_us_p50, s.hop_us_p99, s.hop_us_max, static_cast<unsigned long long>(s.frames),
                  static_cast<unsigned long long>(s.micro_batches));
    return buf;
}

} // namespace vegajet::pp
