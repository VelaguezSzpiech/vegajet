// SPDX-License-Identifier: AGPL-3.0-only
#include "backends/vulkan/vk_executor.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

using namespace universal;
using namespace vj::vk;
namespace {
void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
void close(const std::vector<float>& a, const std::vector<float>& b) {
    require(a.size() == b.size(), "parity size");
    for (size_t i = 0; i < a.size(); ++i)
        if (!std::isfinite(b[i]) || std::abs(a[i] - b[i]) > 3e-5f + 3e-4f * std::abs(a[i])) {
            std::fprintf(stderr, "mismatch %zu: CPU %.9g Vulkan %.9g\n", i, a[i], b[i]);
            throw std::runtime_error("dense parity");
        }
}
void compare(const CpuBindings& cpu, const CpuBindings& vk) {
    require(cpu.size() == vk.size(), "trace count");
    for (const auto& [id, t] : cpu) {
        const auto& u = vk.at(id);
        require(t.shape == u.shape && t.dtype == u.dtype && t.u32 == u.u32, "trace metadata/u32");
        try {
            close(t.f32, u.f32);
        } catch (...) {
            std::fprintf(stderr, "value %u\n", id);
            throw;
        }
    }
}
template <class F> void rejects(F f) {
    bool caught = false;
    try {
        f();
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    require(caught, "expected invalid_argument");
}
std::vector<float> data(size_t n, float scale = .08f) {
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i)
        out[i] = scale * float(int((i * 17 + 3) % 23) - 11);
    return out;
}
struct Fixture {
    GraphBuilder b;
    CpuBindings bindings;
    ValueId input(const char* name, DType type, Dims shape) {
        return b.value(name, type, std::move(shape), Storage::Input);
    }
    ValueId weight(const char* name, Dims shape, bool norm = false) {
        auto id = b.weight(name, shape);
        auto x = data(element_count(shape));
        if (norm)
            for (auto& f : x)
                f = 1 + f * .1f;
        bindings[id] = CpuTensor::floats(shape, std::move(x));
        return id;
    }
    ValueId op(const char* name, OpKind kind, std::vector<ValueId> ins, Dims shape, OpAttrs attrs = NoAttrs{}) {
        auto out = b.value(name, DType::F32, std::move(shape));
        b.node(kind, std::move(ins), {out}, attrs, name);
        return out;
    }
};
constexpr uint32_t D = 32, H = 4, KH = 2, HD = 8, F = 64, VOCAB = 37;
struct Prefix {
    ValueId x, q, k, v;
};
Prefix prefix(Fixture& f, uint32_t t, uint32_t position = 0) {
    auto ids = f.input("tokens", DType::U32, {t}), pos = f.input("positions", DType::U32, {t});
    std::vector<uint32_t> tokens(t), positions(t);
    for (uint32_t i = 0; i < t; ++i) {
        positions[i] = position + i;
        tokens[i] = (position + i) * 7 % VOCAB;
    }
    f.bindings[ids] = CpuTensor::integers({t}, tokens);
    f.bindings[pos] = CpuTensor::integers({t}, positions);
    auto x = f.op("embedding", OpKind::Embed, {ids, f.weight("embedding.w", {VOCAB, D})}, {t, D});
    auto n = f.op("attn_norm", OpKind::RMSNorm, {x, f.weight("attn_norm.w", {D}, true)}, {t, D}, NormAttrs{1e-5f});
    auto project = [&](const char* name, const char* wn, uint32_t heads) {
        return f.op(name, OpKind::Linear, {n, f.weight(wn, {heads * HD, D})}, {t, heads * HD});
    };
    auto q = project("q", "q.w", H), k = project("k", "k.w", KH), v = project("v", "v.w", KH);
    q = f.op("q.heads", OpKind::View, {q}, {t, H, HD});
    k = f.op("k.heads", OpKind::View, {k}, {t, KH, HD});
    v = f.op("v.heads", OpKind::View, {v}, {t, KH, HD});
    q = f.op("q.rope", OpKind::RoPE, {q, pos}, {t, H, HD}, RopeAttrs{HD, 10000, true, {}});
    k = f.op("k.rope", OpKind::RoPE, {k, pos}, {t, KH, HD}, RopeAttrs{HD, 10000, true, {}});
    return {x, q, k, v};
}
ValueId tail(Fixture& f, Prefix p, uint32_t t, uint32_t offset = 0) {
    auto a = f.op("attention", OpKind::AttentionGQA, {p.q, p.k, p.v}, {t, H, HD},
                  AttentionAttrs{1 / std::sqrt(float(HD)), true, offset, 0, false});
    a = f.op("context", OpKind::View, {a}, {t, D});
    a = f.op("attn_out", OpKind::Linear, {a, f.weight("attn_out.w", {D, D})}, {t, D});
    auto x = f.op("attn_residual", OpKind::ResidualAdd, {p.x, a}, {t, D});
    auto n = f.op("ffn_norm", OpKind::RMSNorm, {x, f.weight("ffn_norm.w", {D}, true)}, {t, D}, NormAttrs{1e-5f});
    auto gate = f.op("gate", OpKind::Linear, {n, f.weight("gate.w", {F, D})}, {t, F});
    auto up = f.op("up", OpKind::Linear, {n, f.weight("up.w", {F, D})}, {t, F});
    auto act = f.op("act", OpKind::ActMul, {gate, up}, {t, F}, ActivationAttrs{});
    auto down = f.op("down", OpKind::Linear, {act, f.weight("down.w", {D, F})}, {t, D});
    x = f.op("ffn_residual", OpKind::ResidualAdd, {x, down}, {t, D});
    x = f.op("out_norm", OpKind::RMSNorm, {x, f.weight("out_norm.w", {D}, true)}, {t, D}, NormAttrs{});
    auto logits = f.op("logits", OpKind::Linear, {x, f.weight("head.w", {VOCAB, D})}, {t, VOCAB});
    return f.op("probabilities", OpKind::Softmax, {logits}, {t, VOCAB});
}
CpuBindings parity(Backend& backend, const Graph& g, const CpuBindings& bindings, const PackedWeights& packed = {}) {
    CpuState a, b;
    auto cpu = interpret(g, bindings, a), vk = execute(backend, g, bindings, b, packed);
    compare(cpu, vk);
    return vk;
}
void dense(Backend& backend) {
    Fixture full;
    auto p = prefix(full, 5);
    auto output = tail(full, p, 5);
    auto graph = full.b.finish({output});
    auto all = parity(backend, graph, full.bindings);
    KvCache cache{KH, HD, 5, {}, {}};
    std::vector<float> cpu_k, cpu_v;
    for (uint32_t step = 0; step < 5; ++step) {
        Fixture proj;
        auto pr = prefix(proj, 1, step);
        auto pg = proj.b.finish({pr.x, pr.q, pr.k, pr.v});
        CpuState cs, vs;
        auto cpu = interpret(pg, proj.bindings, cs), vk = execute(backend, pg, proj.bindings, vs);
        compare(cpu, vk);
        cache.append(backend, vk.at(pr.k).f32, vk.at(pr.v).f32);
        cpu_k.insert(cpu_k.end(), cpu.at(pr.k).f32.begin(), cpu.at(pr.k).f32.end());
        cpu_v.insert(cpu_v.end(), cpu.at(pr.v).f32.begin(), cpu.at(pr.v).f32.end());
        close(cpu_k, cache.keys);
        close(cpu_v, cache.values);
        require(cache.size() == step + 1, "cache append size");
        Fixture decode;
        auto x = decode.input("x", DType::F32, {1, D}), q = decode.input("q", DType::F32, {1, H, HD});
        auto k = decode.input("keys", DType::F32, {step + 1, KH, HD}),
             v = decode.input("values", DType::F32, {step + 1, KH, HD});
        auto out = tail(decode, {x, q, k, v}, 1, step);
        auto dg = decode.b.finish({out});
        decode.bindings[x] = vk.at(pr.x);
        decode.bindings[q] = vk.at(pr.q);
        decode.bindings[k] = CpuTensor::floats({step + 1, KH, HD}, cache.keys);
        decode.bindings[v] = CpuTensor::floats({step + 1, KH, HD}, cache.values);
        auto actual = execute(backend, dg, decode.bindings, vs);
        auto oracle_bindings = decode.bindings;
        oracle_bindings[x] = cpu.at(pr.x);
        oracle_bindings[q] = cpu.at(pr.q);
        oracle_bindings[k].f32 = cpu_k;
        oracle_bindings[v].f32 = cpu_v;
        auto expected = interpret(dg, oracle_bindings, cs);
        compare(expected, actual);
        std::vector<float> prefill(all.at(output).f32.begin() + step * VOCAB,
                                   all.at(output).f32.begin() + (step + 1) * VOCAB);
        close(prefill, actual.at(out).f32);
    }
    auto old = cache.keys;
    rejects([&] { cache.append(backend, std::vector<float>(KH * HD), std::vector<float>(KH * HD)); });
    require(cache.keys == old, "cache full rollback");
    std::puts("ok: full dense IR prefill + 5 cached decode steps, every SSA tensor matches ir/cpu.cpp");
}
void rope_attention(Backend& backend) {
    for (bool split : {false, true})
        for (bool linear : {false, true}) {
            Fixture f;
            auto x = f.input("x", DType::F32, {3, 2, 10}), pos = f.input("pos", DType::U32, {3});
            f.bindings[x] = CpuTensor::floats({3, 2, 10}, data(60));
            f.bindings[pos] = CpuTensor::integers({3}, {0, 17, 4095});
            RopeAttrs r{6, 10000, split, {}};
            if (linear) {
                r.scaling.type = RopeScalingType::Linear;
                r.scaling.factor = 4;
            }
            auto out = f.op("rope", OpKind::RoPE, {x, pos}, {3, 2, 10}, r);
            auto graph = f.b.finish({out});
            parity(backend, graph, f.bindings);
            auto unsupported = r;
            unsupported.scaling.type = RopeScalingType::Yarn;
            unsupported.scaling.original_context_length = 2048;
            graph.nodes.back().attrs = unsupported;
            CpuState state;
            rejects([&] { execute(backend, graph, f.bindings, state); });
        }
    for (bool causal : {false, true})
        for (bool sinks : {false, true})
            for (uint32_t window : {0u, 2u}) {
                if (!causal && window) continue;
                Fixture f;
                auto q = f.input("q", DType::F32, {2, 4, 6}), k = f.input("k", DType::F32, {7, 2, 6}),
                     v = f.input("v", DType::F32, {7, 2, 6});
                f.bindings[q] = CpuTensor::floats({2, 4, 6}, data(48, 2));
                f.bindings[k] = CpuTensor::floats({7, 2, 6}, data(84, 3));
                f.bindings[v] = CpuTensor::floats({7, 2, 6}, data(84));
                std::vector<ValueId> ins{q, k, v};
                if (sinks) ins.push_back(f.weight("sinks", {4}));
                auto out = f.op("attention", OpKind::AttentionGQA, ins, {2, 4, 6},
                                AttentionAttrs{.4f, causal, 4, window, sinks});
                parity(backend, f.b.finish({out}), f.bindings);
            }
    std::vector<float> y;
    require(backend.elementwise({1, -2, 3}, {4, 5, 6}, y, true), "multiply dispatch");
    close({4, -10, 18}, y);
    require(!backend.embed({5}, {1, 2, 3, 4}, y, 2, 2), "embedding bounds");
    require(!backend.elementwise({1, 2, 3}, {1, 2}, y), "elementwise bounds");
    std::puts("ok: partial/split/linear RoPE, GQA causal/window/sinks/offset, add/mul bounds");
}
void quantized(Backend& backend) {
    for (uint32_t format = 0; format < 3; ++format) {
        Fixture f;
        auto p = prefix(f, 2);
        auto out = tail(f, p, 2);
        auto g = f.b.finish({out});
        PackedWeights packed;
        for (const auto& w : g.weights)
            if (w.tensor_name == "q.w" || w.tensor_name == "down.w") {
                uint32_t rows = uint32_t(g.values[w.value].shape[0]), cols = uint32_t(g.values[w.value].shape[1]);
                size_t blocks = size_t(rows) * cols / 32;
                std::vector<uint8_t> disk(blocks * 18);
                vegajet::quant::PackedVjQ4Dot8 dot;
                dot.rows = rows;
                dot.cols = cols;
                dot.qs.resize(blocks * 4);
                dot.ds.resize(blocks);
                vegajet::quant::PackedVjQ4A8 a8;
                a8.rows = rows;
                a8.cols = cols;
                a8.qs_row_stride_bytes = cols / 2 + 17;
                a8.dm_row_stride_u32 = cols / 32 + 3;
                a8.qs.resize(size_t(rows) * a8.qs_row_stride_bytes, 0xcd);
                a8.dm.resize(size_t(rows) * a8.dm_row_stride_u32, 0xffffffff);
                auto& dense = f.bindings.at(w.value).f32;
                for (size_t b = 0; b < blocks; ++b) {
                    // Alternating exact +/- half scales and an asymmetric negative offset.
                    uint16_t half = b % 2 ? 0xb000 : 0x3000;
                    float scale = b % 2 ? -.125f : .125f;
                    disk[b * 18] = uint8_t(half);
                    disk[b * 18 + 1] = uint8_t(half >> 8);
                    dot.ds[b] = half;
                    size_t row = b / (cols / 32), block = b % (cols / 32);
                    a8.dm[row * a8.dm_row_stride_u32 + block] = uint32_t(half) | (0xb800u << 16);
                    for (size_t j = 0; j < 32; ++j) {
                        uint32_t code = uint32_t((b * 3 + j * 5) % 16);
                        // Each packed format is generated independently from scalar codes.
                        if (j < 16)
                            disk[b * 18 + 2 + j] = uint8_t(code);
                        else
                            disk[b * 18 + 2 + j - 16] |= uint8_t(code << 4);
                        dot.qs[b * 4 + j / 8] |= code << (4 * (j % 8));
                        auto& byte = a8.qs[row * a8.qs_row_stride_bytes + block * 16 + j % 16];
                        if (j < 16)
                            byte = uint8_t(code);
                        else
                            byte |= uint8_t(code << 4);
                        int signed_code = code >= 8 ? int(code) - 16 : int(code);
                        dense[b * 32 + j] = format == 0   ? scale * float(int(code) - 8)
                                            : format == 1 ? scale * float(signed_code)
                                                          : scale * float(code) - .5f;
                    }
                }
                packed.emplace(w.value, format == 0   ? upload_q4_0(disk, rows, cols)
                                        : format == 1 ? upload_q4_dot8(dot)
                                                      : upload_q4_a8(a8));
                if (format == 1) {
                    dot.fwht64 = true;
                    rejects([&] { upload_q4_dot8(dot); });
                }
                if (format == 2) {
                    a8.qs.pop_back();
                    rejects([&] { upload_q4_a8(a8); });
                }
            }
        parity(backend, g, f.bindings, packed);
    }
    rejects([&] { upload_q4_0({}, 1, 32); });
    std::puts("ok: Q4_0, planner Q4_DOT8 and padded Q4_A8 full dense IR parity (32/64-wide rows)");
}
void state_and_errors(Backend& backend) {
    Fixture f;
    auto sid = f.b.state("state", {2});
    auto eff = f.b.graph.states[sid].initial_effect;
    f.bindings[eff] = {DType::Effect, {1}, {}, {0}};
    auto x = f.input("x", DType::F32, {2});
    f.bindings[x] = CpuTensor::floats({2}, {2, 3});
    auto read = f.op("read", OpKind::StateRead, {eff}, {2}, StateAttrs{sid});
    auto sum = f.op("sum", OpKind::ResidualAdd, {read, x}, {2});
    auto written = f.b.value("effect", DType::Effect, {1});
    f.b.node(OpKind::StateWrite, {sum, eff}, {written}, StateAttrs{sid});
    auto idx = f.input("idx", DType::U32, {1});
    f.bindings[idx] = CpuTensor::integers({1}, {0});
    auto embedded = f.op("embed", OpKind::Embed, {idx, f.weight("table", {2, 2})}, {1, 2});
    auto g = f.b.finish({embedded, written});
    CpuState cpu{{sid, CpuTensor::floats({2}, {1, 1})}}, vk = cpu;
    compare(interpret(g, f.bindings, cpu), execute(backend, g, f.bindings, vk));
    close(cpu.at(sid).f32, vk.at(sid).f32);
    auto old = vk;
    f.bindings[idx].u32 = {9};
    bool failed = false;
    try {
        execute(backend, g, f.bindings, vk);
    } catch (const std::runtime_error&) {
        failed = true;
    }
    require(failed && vk.at(sid).f32 == old.at(sid).f32, "state transaction rollback");
    auto bad = f.bindings;
    bad.erase(idx);
    rejects([&] { execute(backend, g, bad, vk); });
    std::puts("ok: validated bindings and transactional IR state rollback");
}
} // namespace
int main() {
    Backend backend;
    if (!backend.init()) {
        std::fprintf(stderr, "%s: %s\n", backend.skippable() ? "SKIP" : "FAIL", backend.error().c_str());
        return backend.skippable() ? 77 : 1;
    }
    std::printf("device: %s\n", backend.caps().device_name.c_str());
    try {
        dense(backend);
        rope_attention(backend);
        quantized(backend);
        state_and_errors(backend);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_vk_dense: %s\n", e.what());
        return 1;
    }
    std::puts("ok: Vulkan dense decoder suite passed");
    return 0;
}
