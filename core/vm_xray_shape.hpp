// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "ops/kernels/vj_vm_desc.hpp"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace vegajet::vmengine::xray {

struct Shape {
    uint32_t opcode = 0;
    std::string fields;  // comma-separated JSON members; keys are compile-time literals
    std::optional<uint64_t> bytes;  // unique streamed payload estimate, not hardware traffic
    std::array<uint64_t, 4> inputs{}, outputs{}; // never serialized

    void number(const char* key, uint64_t value) { add(key, std::to_string(value)); }
    void flag(const char* key, bool value) { add(key, value ? "true" : "false"); }
    void format(const char* value) { add("format", "\"" + std::string(value) + "\""); }
private:
    void add(const char* key, const std::string& value) {
        if (!fields.empty()) fields += ',';
        fields += "\""; fields += key; fields += "\":"; fields += value;
    }
};

template <class T>
std::optional<T> descriptor(uint64_t va, uint64_t base, const std::vector<uint8_t>& side) {
    if (!va || va < base || va - base > side.size() || sizeof(T) > side.size() - (va - base)) return {};
    T out;
    std::memcpy(&out, side.data() + (va - base), sizeof(T));
    return out;
}

inline Shape bound_shape(const vm::VjVmOpDesc& op, uint64_t side_va, const std::vector<uint8_t>& side) {
    Shape s;
    s.opcode = op.opcode;
    s.number("rows", op.rows);
    s.number("cols", op.cols);
    s.number("flags", op.flags);
    switch (op.opcode) {
        case vm::GemvQ8Dp4a: case vm::GemvQ4A8: case vm::GemvQ4Dot8:
        case vm::GemvQ3Dot8: case vm::GemvQ2Dot8: {
            const bool sub4 = op.opcode == vm::GemvQ3Dot8 || op.opcode == vm::GemvQ2Dot8;
            const bool q8 = op.opcode == vm::GemvQ8Dp4a;
            s.format(q8 ? "q8" : op.opcode == vm::GemvQ3Dot8 ? "q3" : op.opcode == vm::GemvQ2Dot8 ? "q2" : "q4");
            if (!(op.flags & vm::ExpertIndexed)) {
                if (op.rows && op.cols && op.ptr0 && op.ptr1) {
                    const uint64_t row = sub4 ? uint64_t(op.cols / 32u) * (op.opcode == vm::GemvQ3Dot8 ? 12 : 8) +
                                                    uint64_t(op.cols / 64u) * 4 :
                        ((uint64_t(op.cols) + 31) / 32) * (q8 ? 34 : 18);
                    s.bytes = uint64_t(op.rows) * row;
                }
                s.inputs = {op.ptr0, op.ptr1, op.ptr2, op.flags & vm::FuseHcActScaleInput ? 0u : op.ptr3};
            } else if (auto e = descriptor<vm::VjExpertGemvDesc>(op.ptr3, side_va, side)) {
                s.number("k", e->k); s.number("experts", e->experts);
                s.flag("split_x", op.flags & vm::ExpertSplitAct);
                s.inputs = {op.ptr2, e->ids, e->x_scales};
                // The selected slabs may be pruned or padded; no exact byte estimate from strides alone.
            }
            s.outputs = {op.ptr4};
            break;
        }
        case vm::GemvIqPacked: {
            const auto g = descriptor<vm::IqGemvDesc>(op.ptr0, side_va, side);
            if (!g) break;
            // The side descriptor, not the generic envelope, owns the dispatched rows and columns.
            s.fields.clear();
            s.number("rows", g->rows); s.number("cols", g->cols);
            s.number("flags", op.flags); s.number("type", g->type);
            s.inputs = {g->x}; s.outputs = {g->y};
            if (op.flags & vm::ExpertIndexed) {
                if (auto e = descriptor<vm::VjExpertIqGemvDesc>(op.ptr1, side_va, side)) {
                    s.number("k", e->k); s.number("experts", e->experts); s.flag("split_x", e->x_stride != 0);
                    s.number("x_stride", e->x_stride);
                    s.inputs[1] = e->ids;
                }
            }
            break;
        }
        case vm::LatentAttention: {
            const auto a = descriptor<vm::LatentDesc>(op.ptr0, side_va, side);
            const auto m = descriptor<vm::AttnMaskDesc>(op.ptr1, side_va, side);
            if (!a || (op.ptr1 && !m)) break;
            s.number("heads", a->heads); s.number("tokens", a->tokens); s.number("rank", a->rank);
            s.number("rot", a->rot_dim); s.number("out_dim", a->output_dim);
            s.number("window", m ? m->window : 0); s.number("ratio", m && m->ratio ? m->ratio : 1);
            s.flag("sinks", m && m->sinks); s.flag("sel", m && m->sel);
            const bool fp16 = op.flags & vm::F16LatentCache;
            s.format(fp16 ? "f16" : "f32");
            // Value up-projection plus unique query/output/cache bytes. For sparse attention, actual
            // selected cache traffic is unknown; the known projection and query/output remain a lower bound.
            const uint64_t proj_row = op.aux0 == vm::kLatentValueQ8_0 ? uint64_t(a->rank) / 32u * 34u : 4ull * a->rank;
            s.number("value_q8", op.aux0 == vm::kLatentValueQ8_0 ? 1 : 0);
            s.bytes = uint64_t(a->heads) * (4ull * (uint64_t(a->rank) + a->rot_dim + a->output_dim) +
                                             uint64_t(a->output_dim) * proj_row);
            if (!m || !m->sel) {
                const uint32_t live = m && m->window && m->window < a->tokens ? m->window : a->tokens;
                *s.bytes += (fp16 ? 2ull : 4ull) * live * (uint64_t(a->rank) + a->rot_dim);
            }
            s.inputs = {a->query, a->rot_query, a->latent, a->rot_key}; s.outputs = {a->out};
            break;
        }
        case vm::RmsF32: case vm::HcNorm:
            s.flag("canonical_q8_1", op.flags & vm::CanonicalQ8_1);
            s.flag("weighted", op.ptr1 != 0);
            s.inputs = {op.ptr0, op.ptr1}; s.outputs = {op.ptr2, op.ptr3, op.ptr4};
            break;
        case vm::QuantizeF32:
            s.flag("canonical_q8_1", op.flags & vm::CanonicalQ8_1);
            s.flag("dequant", op.ptr3 != 0);
            s.inputs = {op.ptr0}; s.outputs = {op.ptr1, op.ptr2, op.ptr3};
            break;
        case vm::PostNormHcPost: case vm::ResidualPostNormHcPost:
            if (const auto in = descriptor<vm::PostNormInputs>(op.ptr1, side_va, side)) {
                s.inputs = {in->x, in->add, op.ptr0, op.ptr2};
                s.outputs = {op.ptr0};
                s.bytes = 4ull * op.cols;
            }
            [[fallthrough]];
        case vm::HcPost:
            s.flag("independent", op.flags & vm::HcIndependent);
            break;
        case vm::GemvF32:
            s.format(op.flags & vm::F16Weights ? "f16" : "f32");
            if (op.rows && op.cols && op.ptr0)
                s.bytes = uint64_t(op.rows) * op.cols * (op.flags & vm::F16Weights ? 2u : 4u);
            s.inputs = {op.ptr0, op.ptr1, op.ptr3}; s.outputs = {op.ptr2};
            break;
        default: break;
    }
    return s;
}

// The current VM counter accumulates only workgroup 0's elapsed ticks in each bucket.
// A bucket delta belongs to a descriptor only when exactly one reachable slot contributed.
inline std::vector<std::optional<double>> bucket_times(const vm::VjVmOpDesc* ops, size_t n, uint32_t focus,
        const uint32_t* before, const uint32_t* after, double ticks_per_us) {
    std::vector<std::optional<double>> times(n);
    if (ticks_per_us <= 0) return times;
    std::array<unsigned, 10> count{};
    std::array<size_t, 10> slot{};
    for (size_t i = 0; i < n; ++i) {
        const auto& op = ops[i];
        const auto b = op.opcode == vm::GridBarrier ? 0u : vm::prof_bucket_focus(op.opcode, focus);
        ++count[b]; slot[b] = i;
    }
    for (size_t b = 0; b < count.size(); ++b)
        if (count[b] == 1 && after[b] > before[b]) times[slot[b]] = (after[b] - before[b]) / ticks_per_us;
    return times;
}

inline size_t executed_ops(const vm::VjVmOpDesc* ops, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const auto& op = ops[i];
        if (op.opcode == vm::GridBarrier ? op.ptr0 == 0 : (op.flags & vm::BarrierAfter) != 0)
            return i + 1;
    }
    return n;
}

inline bool dependency(const Shape& producer, const Shape& consumer) {
    for (uint64_t out : producer.outputs)
        if (out) for (uint64_t in : consumer.inputs) if (in == out) return true;
    return false;
}

struct Record {
    std::string kernel;
    size_t rank = 0, launch = 0, slot = 0;
    Shape shape;
    std::optional<double> time_us, dispatch_us;
    std::optional<size_t> previous; // immediately preceding data producer, separated by a grid barrier

    void write(std::FILE* fp, uint64_t step) const {
        std::fprintf(fp, "{\"type\":\"m1_shape\",\"step\":%llu,\"rank\":%zu,\"launch\":%zu,\"slot\":%zu,"
                         "\"kernel\":\"%s\",\"opcode\":%u,\"shape\":{%s},\"bytes\":",
                     static_cast<unsigned long long>(step), rank, launch, slot, kernel.c_str(),
                     shape.opcode, shape.fields.c_str());
        if (shape.bytes) std::fprintf(fp, "%llu", static_cast<unsigned long long>(*shape.bytes));
        else std::fputs("null", fp);
        if (time_us) std::fprintf(fp, ",\"time_us\":%.4f,\"timing\":\"device_bucket\"", *time_us);
        else std::fputs(",\"time_us\":null,\"timing\":null", fp);
        if (dispatch_us) std::fprintf(fp, ",\"dispatch_us\":%.4f", *dispatch_us);
        if (previous) std::fprintf(fp, ",\"producers\":[[%zu,%zu]]", launch, *previous);
        std::fputs("}\n", fp);
    }
};

} // namespace vegajet::vmengine::xray
