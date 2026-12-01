// SPDX-License-Identifier: AGPL-3.0-only
#include "backends/vulkan/vk_executor.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace vj::vk {
namespace {
using namespace universal;
void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
uint32_t narrow(uint64_t n) {
    require(n && n <= UINT32_MAX, "Vulkan dimension overflow");
    return uint32_t(n);
}
Q4Matrix matrix(uint32_t rows, uint32_t cols, uint32_t format) {
    require(rows && cols && cols % 32 == 0, "Q4 geometry");
    require(uint64_t(rows) * (cols / 32) <= SIZE_MAX / 20, "Q4 extent overflow");
    return {rows, cols, format, std::vector<uint8_t>(size_t(rows) * (cols / 32) * 20)};
}
void put16(std::vector<uint8_t>& b, size_t i, uint16_t x) {
    b[i] = uint8_t(x);
    b[i + 1] = uint8_t(x >> 8);
}
} // namespace
Q4Matrix upload_q4_0(const std::vector<uint8_t>& src, uint32_t rows, uint32_t cols) {
    auto out = matrix(rows, cols, 0);
    size_t blocks = size_t(rows) * (cols / 32);
    require(src.size() == blocks * 18, "Q4_0 payload");
    for (size_t b = 0; b < blocks; ++b) {
        std::copy_n(src.data() + b * 18, 2, out.blocks.data() + b * 20);
        std::copy_n(src.data() + b * 18 + 2, 16, out.blocks.data() + b * 20 + 4);
    }
    return out;
}
Q4Matrix upload_q4_dot8(const vegajet::quant::PackedVjQ4Dot8& src) {
    auto out = matrix(src.rows, src.cols, 1);
    size_t blocks = size_t(src.rows) * (src.cols / 32);
    require(!src.fwht64 && src.qs.size() == blocks * 4 && src.ds.size() == blocks, "DOT8 layout/FWHT unsupported");
    for (size_t b = 0; b < blocks; ++b) {
        put16(out.blocks, b * 20, src.ds[b]);
        for (size_t j = 0; j < 16; ++j)
            out.blocks[b * 20 + 4 + j] = uint8_t(src.qs[b * 4 + j / 4] >> (8 * (j % 4)));
    }
    return out;
}
Q4Matrix upload_q4_a8(const vegajet::quant::PackedVjQ4A8& src) {
    auto out = matrix(src.rows, src.cols, 2);
    require(src.qs_row_stride_bytes >= src.cols / 2 && src.dm_row_stride_u32 >= src.cols / 32 &&
                src.qs.size() == uint64_t(src.rows) * src.qs_row_stride_bytes &&
                src.dm.size() == uint64_t(src.rows) * src.dm_row_stride_u32,
            "Q4_A8 layout");
    for (size_t r = 0; r < src.rows; ++r)
        for (size_t b = 0; b < src.cols / 32; ++b) {
            size_t off = (r * (src.cols / 32) + b) * 20;
            uint32_t dm = src.dm[r * src.dm_row_stride_u32 + b];
            put16(out.blocks, off, uint16_t(dm));
            put16(out.blocks, off + 2, uint16_t(dm >> 16));
            std::copy_n(src.qs.data() + r * src.qs_row_stride_bytes + b * 16, 16, out.blocks.data() + off + 4);
        }
    return out;
}
uint32_t KvCache::size() const {
    require(heads && width && capacity && uint64_t(heads) * width <= UINT32_MAX, "cache geometry");
    require(keys.size() == values.size() && keys.size() % (uint64_t(heads) * width) == 0, "cache payload");
    auto n = keys.size() / (uint64_t(heads) * width);
    require(n <= capacity, "cache capacity");
    return uint32_t(n);
}
void KvCache::append(Backend& backend, const std::vector<float>& k, const std::vector<float>& v) {
    auto n = size();
    require(n < capacity && k.size() == uint64_t(heads) * width && k.size() == v.size(),
            "cache append dimensions/full");
    std::vector<float> next_k, next_v;
    if (!backend.kv_append(keys, k, next_k) || !backend.kv_append(values, v, next_v))
        throw std::runtime_error(backend.error());
    keys = std::move(next_k);
    values = std::move(next_v);
}
universal::CpuBindings execute(Backend& backend, const universal::Graph& g, const universal::CpuBindings& bindings,
                               universal::CpuState& state, const PackedWeights& packed) {
    using namespace universal;
    validate_graph(g);
    require(bindings.size() == g.inputs.size() + g.weights.size(), "missing/extra Vulkan bindings");
    CpuBindings values;
    for (const auto& d : g.values) {
        narrow(element_count(d.shape));
        if (d.storage != Storage::Temporary) {
            auto it = bindings.find(d.id);
            require(it != bindings.end(), "missing Vulkan binding");
            validate_tensor(d, it->second);
            values.emplace(d.id, it->second);
        }
    }
    require(state.size() == g.states.size(), "missing/extra Vulkan state");
    auto next = state;
    for (const auto& s : g.states) {
        require(next.count(s.id), "missing Vulkan state");
        validate_tensor({0, s.dtype, s.shape, Storage::Input, s.debug_name}, next.at(s.id));
    }
    for (const auto& [id, w] : packed) {
        require(id < g.values.size() && g.values[id].storage == Storage::Weight &&
                    g.values[id].shape == Dims{w.rows, w.cols},
                "packed weight shape/binding");
        require(w.format <= 2 && w.cols % 32 == 0 && w.blocks.size() == uint64_t(w.rows) * (w.cols / 32) * 20,
                "packed weight layout");
        bool used = false;
        for (const auto& n : g.nodes)
            for (size_t i = 0; i < n.inputs.size(); ++i)
                if (n.inputs[i] == id) {
                    require(n.kind == OpKind::Linear && i == 1, "packed weights require Linear");
                    used = true;
                }
        require(used, "unused packed weights");
    }
    auto check = [&](bool ok) {
        if (!ok) throw std::runtime_error(backend.error());
    };
    for (const auto& n : g.nodes) {
        const auto& desc = g.values[n.outputs[0]];
        CpuTensor out;
        out.dtype = desc.dtype;
        out.shape = desc.shape;
        if (out.dtype == DType::F32)
            out.f32.resize(element_count(out.shape));
        else
            out.u32.resize(element_count(out.shape));
        auto input = [&](size_t i) -> const CpuTensor& { return values.at(n.inputs[i]); };
        const auto& a = input(0);
        auto& y = out.f32;
        switch (n.kind) {
        case OpKind::Linear: {
            auto cols = narrow(a.shape[1]), rows = narrow(input(1).shape[0]);
            auto it = packed.find(n.inputs[1]);
            for (size_t t = 0; t < a.shape[0]; ++t) {
                if (it == packed.end())
                    check(backend.gemv_f32(input(1).f32.data(), a.f32.data() + t * cols, y.data() + t * rows, rows,
                                           cols));
                else
                    check(backend.gemv_q4(it->second.blocks, a.f32.data() + t * cols, y.data() + t * rows, rows, cols,
                                          it->second.format));
            }
            break;
        }
        case OpKind::Embed:
            check(backend.embed(a.u32, input(1).f32, y, narrow(input(1).shape[0]), narrow(input(1).shape[1])));
            break;
        case OpKind::View:
            y = a.f32;
            out.u32 = a.u32;
            break;
        case OpKind::Bias:
            require(n.inputs.size() == 2, "expert bias unsupported");
            check(backend.elementwise(a.f32, input(1).f32, y));
            break;
        case OpKind::ResidualAdd:
            check(backend.elementwise(a.f32, input(1).f32, y));
            break;
        case OpKind::RMSNorm: {
            auto width = narrow(a.shape.back());
            check(backend.rmsnorm_f32(a.f32.data(), input(1).f32.data(), y.data(), narrow(a.f32.size() / width), width,
                                      std::get<NormAttrs>(n.attrs).epsilon));
            break;
        }
        case OpKind::RoPE: {
            const auto& r = std::get<RopeAttrs>(n.attrs);
            require(r.scaling.type == RopeScalingType::None || r.scaling.type == RopeScalingType::Linear,
                    "unsupported Vulkan RoPE scaling");
            std::vector<float> angles(a.shape[0] * (r.rotary_dim / 2));
            for (size_t t = 0; t < a.shape[0]; ++t)
                for (uint32_t j = 0; j < r.rotary_dim / 2; ++j) {
                    float inv = 1 / std::pow(r.base, float(2 * j) / r.rotary_dim);
                    if (r.scaling.type == RopeScalingType::Linear) inv /= r.scaling.factor;
                    angles[t * (r.rotary_dim / 2) + j] = float(input(1).u32[t]) * inv;
                }
            check(backend.rope(a.f32, angles, y, narrow(a.shape[0]), narrow(a.shape[1]), narrow(a.shape[2]),
                               r.rotary_dim, r.split_half));
            break;
        }
        case OpKind::AttentionGQA: {
            const auto& p = std::get<AttentionAttrs>(n.attrs);
            const auto& k = input(1);
            check(backend.attention(a.f32, k.f32, input(2).f32, y, narrow(a.shape[0]), narrow(a.shape[1]),
                                    narrow(k.shape[1]), narrow(a.shape[2]), narrow(k.shape[0]), p.position_offset,
                                    p.scale, p.causal, p.window, p.sinks ? input(3).f32 : std::vector<float>{}));
            break;
        }
        case OpKind::ActMul: {
            const auto* p = std::get_if<ActivationAttrs>(&n.attrs);
            require(!p || p->kind == Activation::SwiGLU, "unsupported Vulkan activation");
            check(backend.swiglu(a.f32.data(), input(1).f32.data(), y.data(), narrow(y.size())));
            break;
        }
        case OpKind::SiLU: {
            std::vector<float> ones(y.size(), 1);
            check(backend.swiglu(a.f32.data(), ones.data(), y.data(), narrow(y.size())));
            break;
        }
        case OpKind::Softmax: {
            auto width = narrow(a.shape.back());
            check(backend.softmax_f32(a.f32.data(), y.data(), narrow(y.size() / width), width));
            break;
        }
        case OpKind::StateRead: {
            auto id = std::get<StateAttrs>(n.attrs).state;
            y = next.at(id).f32;
            break;
        }
        case OpKind::StateWrite:
            next.at(std::get<StateAttrs>(n.attrs).state) = a;
            out.u32 = {0};
            break;
        default:
            throw std::invalid_argument("unsupported Vulkan IR op at node " + std::to_string(n.id));
        }
        validate_tensor(desc, out);
        values.emplace(desc.id, std::move(out));
    }
    state = std::move(next);
    return values;
}
} // namespace vj::vk
