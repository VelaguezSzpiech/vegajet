// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/cpu.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace universal {
CpuTensor CpuTensor::floats(Dims shape, std::vector<float> data) {
    return {DType::F32, std::move(shape), std::move(data), {}};
}
CpuTensor CpuTensor::integers(Dims shape, std::vector<uint32_t> data) {
    return {DType::U32, std::move(shape), {}, std::move(data)};
}
void validate_tensor(const ValueDesc& v, const CpuTensor& t) {
    byte_count(v);
    bool ok = v.dtype == t.dtype && v.shape == t.shape;
    auto count = element_count(v.shape);
    if (v.dtype == DType::F32) {
        ok = ok && t.f32.size() == count && t.u32.empty();
        for (auto f : t.f32) ok = ok && std::isfinite(f);
    } else ok = ok && t.u32.size() == count && t.f32.empty();
    if (!ok) throw std::invalid_argument("invalid tensor binding: " + v.debug_name);
}
namespace {
CpuTensor allocate(const ValueDesc& v) {
    CpuTensor t; t.dtype = v.dtype; t.shape = v.shape;
    if (v.dtype == DType::F32) t.f32.resize(element_count(v.shape));
    else t.u32.resize(element_count(v.shape));
    return t;
}
float silu(float x) { return x >= 0 ? x / (1 + std::exp(-x)) : x * std::exp(x) / (1 + std::exp(x)); }
void softmax(const float* x, float* y, size_t width) {
    const float max = *std::max_element(x, x + width); float sum = 0;
    for (size_t j = 0; j < width; ++j) { y[j] = std::exp(x[j] - max); sum += y[j]; }
    for (size_t j = 0; j < width; ++j) y[j] /= sum;
}
} // namespace
CpuBindings interpret(const Graph& g, const CpuBindings& bindings, CpuState& state) {
    validate_graph(g);
    CpuBindings values;
    size_t expected = g.inputs.size() + g.weights.size();
    if (bindings.size() != expected) throw std::invalid_argument("missing or extra bindings");
    for (const auto& v : g.values) if (v.storage != Storage::Temporary) {
        auto it = bindings.find(v.id);
        if (it == bindings.end()) throw std::invalid_argument("missing binding: " + v.debug_name);
        validate_tensor(v, it->second); values.emplace(v.id, it->second);
    }
    if (state.size() != g.states.size()) throw std::invalid_argument("missing or extra state");
    CpuState next = state;
    for (const auto& s : g.states) {
        auto it = next.find(s.id);
        if (it == next.end()) throw std::invalid_argument("missing state: " + s.debug_name);
        validate_tensor({0, s.dtype, s.shape, Storage::Input, s.debug_name}, it->second);
    }
    for (const auto& n : g.nodes) {
        for (auto id : n.outputs) values.emplace(id, allocate(g.values[id]));
        auto input = [&](size_t i) -> const CpuTensor& { return values.at(n.inputs[i]); };
        auto& dst = values.at(n.outputs[0]); auto& y = dst.f32;
        const auto& x = input(0).f32; const auto& shape = input(0).shape;
        switch (n.kind) {
        case OpKind::Linear: {
            size_t m = shape[0], k = shape[1], rows = input(1).shape[0]; const auto& w = input(1).f32;
            for (size_t t = 0; t < m; ++t) for (size_t r = 0; r < rows; ++r) {
                float sum = 0; for (size_t c = 0; c < k; ++c) sum += x[t*k+c] * w[r*k+c];
                y[t*rows+r] = sum;
            } break;
        }
        case OpKind::RMSNorm: {
            size_t d = shape[1]; const auto& w = input(1).f32; float eps = std::get<NormAttrs>(n.attrs).epsilon;
            for (size_t t = 0; t < shape[0]; ++t) {
                float sum = 0; for (size_t j = 0; j < d; ++j) sum += x[t*d+j] * x[t*d+j];
                if (!std::isfinite(sum)) throw std::invalid_argument("RMSNorm accumulator overflow at node " + std::to_string(n.id));
                float inv = 1 / std::sqrt(sum / static_cast<float>(d) + eps);
                for (size_t j = 0; j < d; ++j) y[t*d+j] = (x[t*d+j] * inv) * w[j];
            } break;
        }
        case OpKind::RoPE: {
            const auto& a = std::get<RopeAttrs>(n.attrs); y = x;
            for (size_t t = 0; t < shape[0]; ++t) for (size_t h = 0; h < shape[1]; ++h) {
                size_t start = (t*shape[1]+h)*shape[2];
                for (size_t j = 0; j < a.rotary_dim / 2; ++j) {
                    size_t lo = a.split_half ? j : 2*j, hi = a.split_half ? j+a.rotary_dim/2 : 2*j+1;
                    float angle = static_cast<float>(input(1).u32[t]) / std::pow(a.base, static_cast<float>(2*j)/a.rotary_dim);
                    float c = std::cos(angle), s = std::sin(angle);
                    y[start+lo] = x[start+lo]*c - x[start+hi]*s;
                    y[start+hi] = x[start+lo]*s + x[start+hi]*c;
                }
            } break;
        }
        case OpKind::Softmax: {
            size_t d = shape.back();
            for (size_t i = 0; i < x.size(); i += d) softmax(x.data()+i, y.data()+i, d);
            break;
        }
        case OpKind::SiLU:
            for (size_t i = 0; i < x.size(); ++i) y[i] = silu(x[i]);
            break;
        case OpKind::ActMul:
            for (size_t i = 0; i < x.size(); ++i) y[i] = silu(x[i]) * input(1).f32[i];
            break;
        case OpKind::ResidualAdd:
            for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] + input(1).f32[i];
            break;
        case OpKind::MoERouter: {
            const auto& a = std::get<RouterAttrs>(n.attrs); size_t e = shape[1];
            auto& prob = values.at(n.outputs[1]).f32; std::vector<float> p(e); std::vector<uint32_t> ids(e);
            for (size_t t = 0; t < shape[0]; ++t) {
                softmax(x.data()+t*e, p.data(), e); std::iota(ids.begin(), ids.end(), 0);
                // Rank logits, not rounded probabilities; equal logits use lower semantic expert ID.
                std::stable_sort(ids.begin(), ids.end(), [&](uint32_t l, uint32_t r) { return x[t*e+l] > x[t*e+r]; });
                float sum = 0; for (size_t j = 0; j < a.top_k; ++j) sum += p[ids[j]];
                for (size_t j = 0; j < a.top_k; ++j) {
                    dst.u32[t*a.top_k+j] = ids[j]; prob[t*a.top_k+j] = p[ids[j]] / (a.renormalize ? sum : 1);
                }
            } break;
        }
        case OpKind::ExpertLinear: {
            const auto& ids = input(1).u32; const auto& w = input(2); size_t k = w.shape[2], rows = w.shape[1], slots = input(1).shape[1];
            for (size_t t = 0; t < shape[0]; ++t) for (size_t j = 0; j < slots; ++j) {
                auto expert = ids[t*slots+j]; if (expert >= w.shape[0]) throw std::invalid_argument("expert ID out of range at node " + std::to_string(n.id));
                size_t start = (shape.size() == 2 ? t : t*slots+j)*k;
                for (size_t r = 0; r < rows; ++r) {
                    float sum = 0; for (size_t c = 0; c < k; ++c) sum += x[start+c]*w.f32[(expert*rows+r)*k+c];
                    y[(t*slots+j)*rows+r] = sum;
                }
            } break;
        }
        case OpKind::ExpertCombine: {
            size_t slots = shape[1], d = shape[2]; const auto& p = input(1).f32;
            for (size_t t = 0; t < shape[0]; ++t) for (size_t j = 0; j < slots; ++j) {
                if (p[t*slots+j] < 0 || p[t*slots+j] > 1) throw std::invalid_argument("invalid route probability");
                for (size_t c = 0; c < d; ++c) y[t*d+c] += x[(t*slots+j)*d+c] * p[t*slots+j];
            } break;
        }
        case OpKind::AttentionGQA: {
            const auto& a = std::get<AttentionAttrs>(n.attrs); const auto& k = input(1); const auto& v = input(2);
            size_t tokens = k.shape[0], kh = k.shape[1], heads = shape[1], d = shape[2];
            std::vector<float> scores(tokens), probs(tokens);
            for (size_t t = 0; t < shape[0]; ++t) for (size_t h = 0; h < heads; ++h) {
                size_t count = a.causal ? t + a.position_offset + 1 : tokens, head = h / (heads/kh);
                for (size_t s = 0; s < count; ++s) {
                    float sum = 0; for (size_t c = 0; c < d; ++c) sum += x[(t*heads+h)*d+c] * k.f32[(s*kh+head)*d+c];
                    scores[s] = sum * a.scale;
                }
                softmax(scores.data(), probs.data(), count);
                for (size_t c = 0; c < d; ++c) for (size_t s = 0; s < count; ++s) y[(t*heads+h)*d+c] += probs[s] * v.f32[(s*kh+head)*d+c];
            } break;
        }
        case OpKind::StateRead:
            dst = next.at(std::get<StateAttrs>(n.attrs).state); break;
        case OpKind::StateWrite:
            next.at(std::get<StateAttrs>(n.attrs).state) = input(0);
            // Effect payloads are opaque sequencing tokens, not arithmetic counters.
            dst.u32[0] = 0; break;
        default: throw std::invalid_argument("unsupported CPU operation");
        }
        for (auto id : n.outputs) validate_tensor(g.values[id], values.at(id));
    }
    state = std::move(next); return values;
}
} // namespace universal
