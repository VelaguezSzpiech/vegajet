// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/cpu.hpp"
#include "ir/autocut.hpp"
#include "ir/promoter.hpp"
#include <cstring>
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
    return detail::interpret_cold(g, bindings, state, {}, nullptr);
}
CpuBindings detail::interpret_cold(const Graph& g, const CpuBindings& bindings, CpuState& state,
                                   const std::vector<ColdFfn>& cold, vegajet::cut::OffloadBackend* backend, AutoCutRuntime* runtime) {
    validate_graph(g);
    if (runtime && !runtime->active()) runtime = nullptr;
    const uint64_t step = runtime ? runtime->begin_step() : 0;
    std::map<uint32_t, vegajet::promo::TransferStage::Batch> batches;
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
        case OpKind::Embed: {
            const auto& w = input(1); size_t d = w.shape[1];
            for (size_t t = 0; t < input(0).u32.size(); ++t) {
                auto id = input(0).u32[t];
                if (id >= w.shape[0]) throw std::invalid_argument("embedding token out of range");
                std::copy_n(w.f32.data() + id*d, d, y.data() + t*d);
            } break;
        }
        case OpKind::View:
            if (dst.dtype == DType::F32) y = x; else dst.u32 = input(0).u32;
            break;
        case OpKind::Bias: {
            const auto& bias = input(1); size_t d = shape.back();
            for (size_t row = 0; row < x.size()/d; ++row) {
                size_t id = n.inputs.size() == 3 ? input(2).u32[row] : 0;
                if (n.inputs.size() == 3 && id >= bias.shape[0]) throw std::invalid_argument("expert bias ID out of range");
                bool already_biased = false;
                for (const auto& f : cold)
                    if (n.id == f.down_bias_node) {
                        // Full-FFN backend output includes down bias before routing.
                        // Resident/promoted rows still execute the ordinary Bias op.
                        already_biased = runtime
                                             ? !batches.at(f.layer).data(row)
                                             : std::find(f.cold_ids.begin(), f.cold_ids.end(), id) != f.cold_ids.end();
                        break;
                    }
                for (size_t c = 0; c < d; ++c)
                    y[row * d + c] = already_biased ? x[row * d + c] : x[row * d + c] + bias.f32[id * d + c];
            } break;
        }
        case OpKind::RMSNorm: {
            size_t d = shape.back(); const auto& w = input(1).f32; float eps = std::get<NormAttrs>(n.attrs).epsilon;
            for (size_t t = 0; t < x.size()/d; ++t) {
                float sum = 0; for (size_t j = 0; j < d; ++j) sum += x[t*d+j] * x[t*d+j];
                if (!std::isfinite(sum)) throw std::invalid_argument("RMSNorm accumulator overflow at node " + std::to_string(n.id));
                float inv = 1 / std::sqrt(sum / static_cast<float>(d) + eps);
                for (size_t j = 0; j < d; ++j) y[t*d+j] = (x[t*d+j] * inv) * w[j];
            } break;
        }
        case OpKind::RoPE: {
            const auto& a = std::get<RopeAttrs>(n.attrs); y = x;
            const auto& s = a.scaling;
            constexpr double pi = 3.14159265358979323846;
            float amplitude = 1;
            auto mscale = [&](float m) { return s.factor <= 1 ? 1.f : 1 + .1f*m*std::log(s.factor); };
            if (s.type == RopeScalingType::Yarn)
                amplitude = s.attention_factor > 0 ? s.attention_factor :
                    (s.mscale && s.mscale_all_dim ? mscale(s.mscale)/mscale(s.mscale_all_dim) : mscale(1));
            if (s.type == RopeScalingType::LongRope)
                amplitude = s.attention_factor > 0 ? s.attention_factor :
                    std::sqrt(1 + std::log(s.factor)/std::log(float(s.original_context_length)));
            // LongRoPE switches the entire invocation, not individual rows, at max(position)+1.
            uint32_t max_position = *std::max_element(input(1).u32.begin(),input(1).u32.end());
            std::vector<float> inv(a.rotary_dim/2);
            for (size_t j = 0; j < inv.size(); ++j) {
                float freq = 1/std::pow(a.base,float(2*j)/a.rotary_dim);
                switch (s.type) {
                case RopeScalingType::None: break;
                case RopeScalingType::Linear: freq /= s.factor; break;
                case RopeScalingType::Yarn: {
                    auto correction = [&](float rotations) {
                        return a.rotary_dim*std::log(s.original_context_length/(rotations*2*pi))/(2*std::log(a.base));
                    };
                    double low = correction(s.beta_fast), high = correction(s.beta_slow);
                    if (s.truncate) { low = std::floor(low); high = std::ceil(high); }
                    low = std::max(low,0.); high = std::min(high,double(a.rotary_dim-1));
                    if (low == high) high += .001;
                    float ramp = static_cast<float>(std::clamp((j-low)/(high-low),0.,1.));
                    freq = freq/s.factor*ramp + freq*(1-ramp); break;
                }
                case RopeScalingType::Llama3: {
                    double wavelength = 2*pi/freq;
                    if (wavelength > s.original_context_length/s.low_freq_factor) freq /= s.factor;
                    else if (wavelength >= s.original_context_length/s.high_freq_factor) {
                        float smooth = static_cast<float>((s.original_context_length/wavelength-s.low_freq_factor)/
                                                         (s.high_freq_factor-s.low_freq_factor));
                        freq = (1-smooth)*freq/s.factor + smooth*freq;
                    }
                    break;
                }
                case RopeScalingType::LongRope:
                    freq /= (uint64_t(max_position)+1 > s.original_context_length ? s.long_factor : s.short_factor)[j];
                    break;
                }
                inv[j] = freq;
            }
            for (size_t t = 0; t < shape[0]; ++t) for (size_t h = 0; h < shape[1]; ++h) {
                size_t start = (t*shape[1]+h)*shape[2];
                for (size_t j = 0; j < a.rotary_dim / 2; ++j) {
                    size_t lo = a.split_half ? j : 2*j, hi = a.split_half ? j+a.rotary_dim/2 : 2*j+1;
                    float angle = static_cast<float>(input(1).u32[t]) * inv[j];
                    float c = std::cos(angle)*amplitude, s = std::sin(angle)*amplitude;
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
        case OpKind::ActMul: {
            const auto* a = std::get_if<ActivationAttrs>(&n.attrs);
            for (size_t i = 0; i < x.size(); ++i) {
                if (a && a->kind == Activation::GptOss) {
                    float gate = std::min(x[i], a->limit);
                    float up = std::clamp(input(1).f32[i], -a->limit, a->limit);
                    // Stable gate * sigmoid(alpha * gate), with asymmetric gate clamp.
                    float sigmoid = gate >= 0 ? 1/(1+std::exp(-a->alpha*gate)) : std::exp(a->alpha*gate)/(1+std::exp(a->alpha*gate));
                    y[i] = gate * sigmoid * (up + 1);
                } else y[i] = silu(x[i]) * input(1).f32[i];
            } break;
        }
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
            }
            if (runtime) for (const auto& f : cold) if (f.ids == n.outputs[0])
                batches.emplace(f.layer,runtime->route(f,dst.u32,step));
            break;
        }
        case OpKind::ExpertLinear: {
            const auto& ids = input(1).u32; const auto& w = input(2); size_t k = w.shape[2], rows = w.shape[1], slots = input(1).shape[1];
            for (size_t t = 0; t < shape[0]; ++t) for (size_t j = 0; j < slots; ++j) {
                auto expert = ids[t*slots+j]; if (expert >= w.shape[0]) throw std::invalid_argument("expert ID out of range at node " + std::to_string(n.id));
                const ColdFfn* offload = nullptr;
                const std::vector<uint8_t>* resident = nullptr;
                size_t resident_offset = 0;
                for (const auto& f : cold) if (n.id == f.gate || n.id == f.up || n.id == f.down) {
                    if (runtime) {
                        resident = batches.at(f.layer).data(t*slots+j);
                        if (!resident) offload = &f;
                        else {
                            const auto& gate = values.at(f.gate_weight);
                            const auto& up = values.at(f.up_weight);
                            if (n.id != f.gate) resident_offset += gate.shape[1]*gate.shape[2]*sizeof(float);
                            if (n.id == f.down) resident_offset += up.shape[1]*up.shape[2]*sizeof(float);
                        }
                    } else if (std::find(f.cold_ids.begin(),f.cold_ids.end(),expert) != f.cold_ids.end()) offload = &f;
                    break;
                }
                if (offload) {
                    if (n.id == offload->down) {
                        if (!backend) throw std::invalid_argument("cold execution requires OffloadBackend");
                        detail::offload_ffn(*backend,*offload,expert,values,
                            values.at(offload->hidden).f32.data()+t*rows,y.data()+(t*slots+j)*rows);
                    }
                    continue; // Cold gate/up are executed by the full-FFN backend, never locally.
                }
                size_t start = (shape.size() == 2 ? t : t*slots+j)*k;
                for (size_t r = 0; r < rows; ++r) {
                    float sum = 0;
                    for (size_t c = 0; c < k; ++c) {
                        float weight;
                        if (resident) {
                            // Byte payloads need not be float-aligned; preserve the
                            // CPU reference's multiply/add order without aliasing UB.
                            const size_t offset = resident_offset+(r*k+c)*sizeof(float);
                            if (offset+sizeof(float)>resident->size()) throw std::logic_error("promoter payload bounds");
                            std::memcpy(&weight,resident->data()+offset,sizeof(float));
                        } else weight = w.f32[(expert*rows+r)*k+c];
                        sum += x[start+c]*weight;
                    }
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
            std::vector<float> scores(tokens + 1), probs(tokens + 1);
            for (size_t t = 0; t < shape[0]; ++t) for (size_t h = 0; h < heads; ++h) {
                size_t count = a.causal ? t + a.position_offset + 1 : tokens, head = h / (heads/kh);
                size_t start = a.window && count > a.window ? count - a.window : 0;
                size_t visible = count - start;
                for (size_t s = start; s < count; ++s) {
                    float sum = 0; for (size_t c = 0; c < d; ++c) sum += x[(t*heads+h)*d+c] * k.f32[(s*kh+head)*d+c];
                    scores[s-start] = sum * a.scale;
                }
                if (a.sinks) scores[visible] = input(3).f32[h];
                softmax(scores.data(), probs.data(), visible + (a.sinks ? 1 : 0));
                for (size_t c = 0; c < d; ++c) for (size_t s = start; s < count; ++s) y[(t*heads+h)*d+c] += probs[s-start] * v.f32[(s*kh+head)*d+c];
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
    batches.clear(); // Terminal CPU batches release before any refill reservation.
    if (runtime) runtime->finish(step);
    state = std::move(next); return values;
}
} // namespace universal
