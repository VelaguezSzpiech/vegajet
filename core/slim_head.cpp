// SPDX-License-Identifier: AGPL-3.0-only
#include "core/slim_head.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vegajet::draft {

SlimHeadGraph build_slim_head_graph(const SlimHeadSpec& s, uint32_t rows) {
    if (!s.valid() || rows == 0 || rows > s.positions) throw std::invalid_argument("slim head: bad graph rows");
    universal::GraphBuilder b;
    const auto x = b.value("hidden", universal::DType::F32, {rows, s.hidden}, universal::Storage::Input);
    const auto w1 = b.weight("slim_w1", {s.ffn, s.hidden});
    const auto w2 = b.weight("slim_w2", {s.rank, s.ffn});
    const auto u = b.weight("slim_u", {s.vocab, s.rank});
    const auto gate = b.value("slim_gate", universal::DType::F32, {rows, s.ffn});
    const auto act = b.value("slim_act", universal::DType::F32, {rows, s.ffn});
    const auto z = b.value("slim_z", universal::DType::F32, {rows, s.rank});
    const auto logits = b.value("slim_logits", universal::DType::F32, {rows, s.vocab});
    const auto probs = b.value("slim_probs", universal::DType::F32, {rows, s.vocab});
    b.node(universal::OpKind::Linear, {x, w1}, {gate}, universal::NoAttrs{}, "slim.gate");
    b.node(universal::OpKind::SiLU, {gate}, {act}, universal::NoAttrs{}, "slim.act");
    b.node(universal::OpKind::Linear, {act, w2}, {z}, universal::NoAttrs{}, "slim.rank");
    b.node(universal::OpKind::Linear, {z, u}, {logits}, universal::NoAttrs{}, "slim.logits");
    b.node(universal::OpKind::Softmax, {logits}, {probs}, universal::NoAttrs{}, "slim.probs");
    SlimHeadGraph out;
    out.graph = b.finish({logits, probs});
    out.hidden = x;
    out.w1 = w1;
    out.w2 = w2;
    out.u = u;
    out.logits = logits;
    out.probs = probs;
    out.rows = rows;
    return out;
}

SlimHead::SlimHead(Sidecar s) : side_(std::move(s)), ready_(side_.valid()) {
    if (!ready_) throw std::invalid_argument("slim head: inconsistent sidecar");
}

SlimHead SlimHead::load(const std::string& path) {
    return SlimHead(read_sidecar(path));
}

void SlimHead::run(const float* hidden, uint32_t rows, std::vector<float>& logits, std::vector<float>& probs) const {
    if (!ready_) throw std::invalid_argument("slim head: not loaded");
    const SlimHeadGraph hg = build_slim_head_graph(side_.spec, rows);
    universal::CpuBindings bindings;
    bindings.emplace(hg.hidden, universal::CpuTensor::floats(
                                    {rows, side_.spec.hidden},
                                    std::vector<float>(hidden, hidden + uint64_t{rows} * side_.spec.hidden)));
    bindings.emplace(hg.w1, universal::CpuTensor::floats({side_.spec.ffn, side_.spec.hidden}, side_.w1));
    bindings.emplace(hg.w2, universal::CpuTensor::floats({side_.spec.rank, side_.spec.ffn}, side_.w2));
    bindings.emplace(hg.u, universal::CpuTensor::floats({side_.spec.vocab, side_.spec.rank}, side_.u));
    universal::CpuState state;
    const universal::CpuBindings out = universal::interpret(hg.graph, bindings, state);
    logits = out.at(hg.logits).f32;
    probs = out.at(hg.probs).f32;
}

void SlimHead::ref_logits(const float* hidden, uint32_t rows, std::vector<float>& logits) const {
    if (!ready_) throw std::invalid_argument("slim head: not loaded");
    const SlimHeadSpec& s = side_.spec;
    std::vector<float> act(uint64_t{rows} * s.ffn);
    for (uint32_t t = 0; t < rows; ++t) {
        for (uint32_t r = 0; r < s.ffn; ++r) {
            float sum = 0;
            for (uint32_t c = 0; c < s.hidden; ++c)
                sum += hidden[uint64_t{t} * s.hidden + c] * side_.w1[uint64_t{r} * s.hidden + c];
            act[uint64_t{t} * s.ffn + r] =
                sum >= 0 ? sum / (1 + std::exp(-sum)) : sum * std::exp(sum) / (1 + std::exp(sum));
        }
    }
    std::vector<float> z(uint64_t{rows} * s.rank);
    for (uint32_t t = 0; t < rows; ++t)
        for (uint32_t r = 0; r < s.rank; ++r) {
            float sum = 0;
            for (uint32_t c = 0; c < s.ffn; ++c)
                sum += act[uint64_t{t} * s.ffn + c] * side_.w2[uint64_t{r} * s.ffn + c];
            z[uint64_t{t} * s.rank + r] = sum;
        }
    logits.assign(uint64_t{rows} * s.vocab, 0.f);
    for (uint32_t t = 0; t < rows; ++t)
        for (uint32_t r = 0; r < s.vocab; ++r) {
            float sum = 0;
            for (uint32_t c = 0; c < s.rank; ++c)
                sum += z[uint64_t{t} * s.rank + c] * side_.u[uint64_t{r} * s.rank + c];
            logits[uint64_t{t} * s.vocab + r] = sum;
        }
}

} // namespace vegajet::draft
