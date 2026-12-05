// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_interp_hy4.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
namespace vm = vegajet::vm;
namespace vmi = vegajet::vminterp;

vm::VjVmOpDesc make_op(uint32_t opcode, uint64_t desc = 0, uint64_t extra = 0, uint32_t flags = 0) {
    vm::VjVmOpDesc op{};
    op.opcode = opcode;
    op.flags = flags;
    op.ptr0 = desc;
    op.ptr1 = extra;
    return op;
}

struct Fixture {
    vmi::Memory mem;
    uint64_t next = 0x10000;

    template <class T = float> uint64_t alloc(size_t count) {
        const uint64_t va = next;
        next += 0x10000;
        mem.add_region(va, count * sizeof(T));
        return va;
    }
    template <class T> uint64_t put(const T& desc) {
        const uint64_t va = alloc<T>(1);
        std::memcpy(mem.ptr<T>(va), &desc, sizeof(T));
        return va;
    }
    uint64_t input(size_t count, unsigned seed) {
        const uint64_t va = alloc(count);
        auto* p = mem.ptr<float>(va, count);
        for (size_t i = 0; i < count; ++i)
            p[i] = static_cast<float>(static_cast<int>((i * (2 * seed + 1) + seed) % 29) - 14) / 16.0f;
        return va;
    }
    std::vector<double> read(uint64_t va, size_t count) {
        const auto* p = mem.ptr<float>(va, count);
        return {p, p + count};
    }
    void run(const vm::VjVmOpDesc& op) {
        bool handled = false;
        std::string why;
        if (!vmi::run_op_hy4(mem, op, &why, &handled) || !handled)
            throw std::runtime_error("opcode not executed: " + why);
    }
    void reject(const vm::VjVmOpDesc& op) {
        bool handled = false;
        std::string why;
        if (vmi::run_op_hy4(mem, op, &why, &handled) || !handled || why.empty())
            throw std::runtime_error("expected refusal with reason");
    }
};

void close(double got, double want) {
    if (!(std::abs(got - want) <= 2e-6 * std::max(1.0, std::abs(want)))) {
        std::fprintf(stderr, "got %.10g, expected %.10g\n", got, want);
        throw std::runtime_error("numeric mismatch");
    }
}

double dot(const double* x, const double* y, unsigned n) {
    return std::inner_product(x, x + n, y, 0.0);
}

double rms(const double* x, unsigned n, double eps) {
    return std::sqrt(dot(x, x, n) / n + eps);
}

// Exact binary16 values paired with their encodings, independent of the production converter.
std::vector<double> half_input(Fixture& f, uint64_t& va, size_t n, unsigned seed) {
    constexpr std::array<uint16_t, 9> bits{0x3800, 0xbc00, 0x3000, 0xb400, 0x3e00, 0, 0x3550, 0x3a00, 1};
    const std::array<double, 9> values{.5, -1, .125, -.25, 1.5, 0, 0.33203125, .75, std::ldexp(1.0, -24)};
    va = f.alloc<uint16_t>(n);
    auto* p = f.mem.ptr<uint16_t>(va, n);
    std::vector<double> ref(n);
    for (size_t i = 0; i < n; ++i) {
        const size_t j = (i * (seed + 1) + i / 5 + seed) % bits.size();
        p[i] = bits[j];
        ref[i] = values[j];
    }
    return ref;
}

void mla_absorb() {
    Fixture f;
    constexpr unsigned H = 2, rank = 8, nope = 3, stride = 5;
    vm::VjVmOpDesc op{};
    op.opcode = vm::MlaAbsorb;
    op.rows = H;
    op.cols = rank;
    op.aux0 = nope | (stride << 16);
    op.ptr0 = f.input(H * stride, 1);
    op.ptr2 = f.alloc(H * rank);
    const auto q = f.read(op.ptr0, H * stride);
    for (bool half : {false, true}) {
        op.flags = half ? uint32_t(vm::F16Weights) : 0u;
        std::vector<double> w;
        if (half) w = half_input(f, op.ptr1, H * rank * nope, 4);
        else w = f.read(op.ptr1 = f.input(H * rank * nope, 3), H * rank * nope);
        f.run(op);
        const auto out = f.read(op.ptr2, H * rank);
        for (unsigned h = 0; h < H; ++h)
            for (unsigned r = 0; r < rank; ++r)
                close(out[h * rank + r], dot(q.data() + h * stride, w.data() + (h * rank + r) * nope, nope));
    }
}

void latent_attention() {
    Fixture f;
    constexpr unsigned H = 2, T = 5, R = 8, K = 3, O = 4;
    vm::LatentDesc a{};
    a.heads = H; a.tokens = T; a.rank = R; a.rot_dim = K; a.output_dim = O; a.scale = .6f;
    a.query = f.input(H * R, 1);
    a.rot_query = f.input(H * K, 2);
    a.value_proj = f.input(H * O * R, 4);
    a.out = f.alloc(H * O);
    const auto q = f.read(a.query, H * R), qr = f.read(a.rot_query, H * K), proj = f.read(a.value_proj, H * O * R);
    const vm::AttnMaskDesc mask{f.input(H, 5), f.put<uint32_t>(0b101u), 4, 2};
    const auto sinks = f.read(mask.sinks, H);
    const uint64_t mask_va = f.put(mask);
    const uint64_t empty_va = f.put(vm::AttnMaskDesc{0, f.put<uint32_t>(0), 0, 0});
    for (bool half : {false, true}) {
        std::vector<double> lat, rot;
        if (half) {
            lat = half_input(f, a.latent, T * R, 2);
            rot = half_input(f, a.rot_key, T * K, 1);
        } else {
            lat = f.read(a.latent = f.input(T * R, 3), T * R);
            rot = f.read(a.rot_key = f.input(T * K, 6), T * K);
        }
        for (bool masked : {false, true}) {
            const auto op = make_op(vm::LatentAttention, f.put(a), masked ? mask_va : 0,
                                     half ? uint32_t(vm::F16LatentCache) : 0u);
            f.run(op);
            const auto out = f.read(a.out, H * O);
            for (unsigned h = 0; h < H; ++h) {
                // Batch softmax in double, mixing latent vectors BEFORE value projection.
                double den = masked ? std::exp(sinks[h]) : 0;
                std::array<double, R> mean{};
                for (unsigned t = 0; t < T; ++t) {
                    if (masked && t != 1 && t != 4) continue;
                    const double score = dot(q.data() + h * R, lat.data() + t * R, R) +
                                         dot(qr.data() + h * K, rot.data() + t * K, K);
                    const double w = std::exp(a.scale * score);
                    den += w;
                    for (unsigned r = 0; r < R; ++r) mean[r] += w * lat[t * R + r];
                }
                for (double& v : mean) v /= den;
                for (unsigned j = 0; j < O; ++j)
                    close(out[h * O + j], dot(proj.data() + (h * O + j) * R, mean.data(), R));
            }
        }
        const auto empty = make_op(vm::LatentAttention, f.put(a), empty_va,
                                     half ? uint32_t(vm::F16LatentCache) : 0u);
        f.run(empty);
        for (double y : f.read(a.out, H * O))
            if (!std::isnan(y)) throw std::runtime_error("empty softmax without sink must match device 0/0");
    }
}

void indexer_score() {
    Fixture f;
    constexpr unsigned H = 2, D = 4, B = 5;
    vm::IndexerDesc x{};
    x.heads = H; x.dim = D; x.blocks = B; x.scale = .27f;
    x.q = f.input(H * D, 1);
    x.keys = f.input(B * D, 2);
    x.scores = f.alloc(B);
    const auto q = f.read(x.q, H * D), k = f.read(x.keys, B * D);
    for (bool weighted : {false, true}) {
        x.weights = weighted ? f.input(H, 5) : 0;
        if (weighted) f.mem.ptr<float>(x.weights, H)[0] = 0; // A zero element is not a null weight pointer.
        const auto w = weighted ? f.read(x.weights, H) : std::vector<double>(H, 1);
        f.run(make_op(vm::IndexerScore, f.put(x)));
        const auto out = f.read(x.scores, B);
        for (unsigned b = 0; b < B; ++b) {
            double sum = 0;
            for (unsigned h = 0; h < H; ++h) sum += w[h] * std::max(0.0, dot(q.data() + h * D, k.data() + b * D, D));
            close(out[b], x.scale * sum);
        }
    }
}

void indexer_topk() {
    Fixture f;
    constexpr unsigned B = 35, W = 2;
    vm::IndexerDesc x{};
    x.blocks = B;
    x.scores = f.alloc(B);
    x.sel = f.alloc<uint32_t>(W);
    auto* s = f.mem.ptr<float>(x.scores, B);
    for (unsigned b = 0; b < B; ++b) s[b] = static_cast<float>(b % 4) - 3.0f;
    s[B - 1] = -9;
    for (unsigned tail : {0u, 1u}) {
        for (unsigned keep : {0u, 3u, 9u, B + 1}) {
            x.tail = tail;
            x.keep = keep;
            auto* sel = f.mem.ptr<uint32_t>(x.sel, W);
            std::fill_n(sel, W, ~uint32_t{0});
            f.run(make_op(vm::IndexerTopK, f.put(x)));
            std::vector<unsigned> idx(B - tail);
            std::iota(idx.begin(), idx.end(), 0u);
            const auto scores = f.read(x.scores, B);
            std::stable_sort(idx.begin(), idx.end(), [&](unsigned a, unsigned b) { return scores[a] > scores[b]; });
            std::array<uint32_t, W> want{};
            const auto mark = [&](unsigned b) { want[b / 32] |= 1u << (b % 32); };
            for (unsigned i = 0; i < std::min(keep, B - tail); ++i) mark(idx[i]);
            if (tail) mark(B - 1);
            if (!std::equal(want.begin(), want.end(), sel)) throw std::runtime_error("incorrect selection bitmap");
        }
    }
}

void pooling(bool gated) {
    Fixture f;
    constexpr unsigned D = 4, ratio = 3, block = 1, B = 3;
    vm::IndexerDesc x{};
    x.dim = D; x.ratio = ratio; x.block = block; x.blocks = B;
    const unsigned row = gated ? 2 * D : D;
    x.raw_keys = f.input(B * ratio * row, 2);
    x.keys = f.input(B * D, 3);
    const auto raw = f.read(x.raw_keys, B * ratio * row), before = f.read(x.keys, B * D);
    const uint64_t ape_va = gated ? f.input(ratio * D, 6) : 0;
    const auto ape = gated ? f.read(ape_va, ratio * D) : std::vector<double>{};
    // Pooling must ignore the norm/RoPE fields: QkNormRopeKv is a separate op.
    x.norm_w = 0xdead;
    x.inv_freq = 0xbeef;
    x.rot_dim = 2;
    f.run(make_op(gated ? vm::KPoolGate : vm::KPool, f.put(x), ape_va));
    const auto out = f.read(x.keys, B * D);
    for (unsigned r = 0; r < B; ++r) {
        for (unsigned c = 0; c < D; ++c) {
            if (r != block) { close(out[r * D + c], before[r * D + c]); continue; }
            double num = 0, den = 0;
            for (unsigned t = 0; t < ratio; ++t) {
                const unsigned base = (block * ratio + t) * row;
                const double w = gated ? std::exp(raw[base + D + c] + ape[t * D + c]) : 1;
                num += w * raw[base + c];
                den += w;
            }
            close(out[r * D + c], num / den);
        }
    }
}

void engram_rows() {
    Fixture f;
    constexpr unsigned C = 3, N = 5;
    vm::EngramDesc e{};
    e.n_cols = C; e.head_dim = N; e.eps = 1e-5f;
    e.rows = f.input(C * N, 2);
    e.lookup_norm = f.input(C * N, 3);
    e.valid = f.alloc(C);
    e.normed = f.alloc(C * N);
    auto* valid = f.mem.ptr<float>(e.valid, C);
    valid[0] = 1; valid[1] = 0; valid[2] = .5f;
    f.run(make_op(vm::EngramRows, f.put(e)));
    const auto rows = f.read(e.rows, C * N), norm = f.read(e.lookup_norm, C * N), out = f.read(e.normed, C * N);
    for (unsigned c = 0; c < C; ++c) {
        const double scale = valid[c] / rms(rows.data() + c * N, N, e.eps);
        for (unsigned i = c * N; i < (c + 1) * N; ++i) close(out[i], scale * rows[i] * norm[i]);
    }
}

void engram_gate() {
    Fixture f;
    constexpr unsigned H = 3, D = 5, C = 2;
    vm::EngramDesc e{};
    e.hc = H; e.d = D; e.n_cols = C; e.eps = 1e-5f;
    e.x = f.input(H * D, 2);
    e.kv = f.input(H * D, 3);
    e.kv_b = f.input(H * D, 4);
    e.gate_w = f.input(H * D, 6);
    e.valid = f.alloc(C);
    e.gate = f.alloc(H + 1);
    auto* valid = f.mem.ptr<float>(e.valid, C);
    auto* weight = f.mem.ptr<float>(e.gate_w, H * D);
    std::fill_n(weight, D, 0.0f); // Zero dot still takes the positive sqrt floor.
    const auto x = f.read(e.x, H * D), bias = f.read(e.kv_b, H * D), w = f.read(e.gate_w, H * D);
    auto k = f.read(e.kv, H * D);
    for (unsigned i = 0; i < H * D; ++i) k[i] += bias[i];
    const uint64_t desc = f.put(e);
    for (const float v : {1.0f, .5f}) {
        valid[0] = v; valid[1] = -.5f;
        f.run(make_op(vm::EngramGate, desc));
        const auto gate = f.read(e.gate, H + 1);
        for (unsigned h = 0; h < H; ++h) {
            double sum = 0;
            for (unsigned i = h * D; i < (h + 1) * D; ++i) sum += w[i] * x[i] * k[i];
            const double z = sum / (std::sqrt(double(D)) * rms(x.data() + h * D, D, e.eps) * rms(k.data() + h * D, D, e.eps));
            const double signed_root = (z < 0 ? -1 : 1) * std::sqrt(std::max(std::abs(z), 1e-6));
            close(gate[h], 1 / (1 + std::exp(-signed_root)));
        }
        close(gate[H], v > .5f ? 1 : 0);
    }
}

void engram_delta() {
    Fixture f;
    constexpr unsigned H = 2, D = 5, N = (H + 1) * D;
    vm::EngramDesc e{};
    e.hc = H; e.d = D; e.eps = 1e-5f;
    e.x = f.input(H * D, 4);
    e.kv = f.input(N, 3);
    e.kv_b = f.input(N, 2);
    e.hc_scale = f.input(H * D, 6);
    e.pre_gamma = f.input(D, 5);
    e.gate = f.input(H + 1, 4);
    const auto kv = f.read(e.kv, N), bias = f.read(e.kv_b, N), hc = f.read(e.hc_scale, H * D);
    const auto gamma = f.read(e.pre_gamma, D);
    std::array<double, D> value{};
    for (unsigned i = 0; i < D; ++i) value[i] = kv[H * D + i] + bias[H * D + i];
    const double scale = rms(value.data(), D, e.eps);
    const uint64_t desc = f.put(e);
    for (float any : {0.0f, 1.0f}) {
        f.mem.ptr<float>(e.gate, H + 1)[H] = any;
        const auto x = f.read(e.x, H * D), gate = f.read(e.gate, H + 1);
        f.run(make_op(vm::EngramDelta, desc));
        const auto out = f.read(e.x, H * D);
        for (unsigned j = 0; j < H * D; ++j)
            close(out[j], x[j] + any * (gate[j / D] + hc[j]) * gamma[j % D] * value[j % D] / scale);
    }
}

void dispatch_and_validation() {
    Fixture f;
    bool handled = true;
    std::string why;
    if (!vmi::run_op_hy4(f.mem, make_op(vm::GemvQ8Dp4a), &why, &handled) || handled)
        throw std::runtime_error("foreign opcode was not passed through");
    vm::LatentDesc a{};
    a.tokens = 5; a.rank = 8; a.rot_dim = 4; a.output_dim = 3;
    f.reject(make_op(vm::LatentAttention, f.put(a))); // zero heads
    f.mem.add_region(0, sizeof(vm::LatentDesc));
    a.heads = 2;
    *f.mem.ptr<vm::LatentDesc>(0) = a;
    f.reject(make_op(vm::LatentAttention)); // Null descriptor even if VA 0 is mapped.
    a.heads = a.output_dim = a.rank = std::numeric_limits<uint32_t>::max();
    f.reject(make_op(vm::LatentAttention, f.put(a)));
    auto op = make_op(vm::MlaAbsorb, f.alloc(9), f.alloc(48));
    op.rows = 2; op.cols = 8; op.ptr2 = f.alloc(16); op.aux0 = 3u | (5u << 16);
    f.reject(op); // Strided input's named extent is ten floats, but the region is nine.
    op.ptr0 = f.alloc(10);
    op.ptr2 = f.alloc(15);
    f.reject(op);
}
} // namespace

int main() {
    struct Test { const char* name; void (*run)(); };
    const Test tests[] = {
        {"MlaAbsorb", mla_absorb}, {"LatentAttention", latent_attention}, {"IndexerScore", indexer_score},
        {"IndexerTopK", indexer_topk}, {"KPool", [] { pooling(false); }}, {"KPoolGate", [] { pooling(true); }},
        {"EngramRows", engram_rows}, {"EngramGate", engram_gate}, {"EngramDelta", engram_delta},
        {"dispatch and invalid descriptors", dispatch_and_validation},
    };
    int failures = 0;
    for (const auto& test : tests) {
        try {
            test.run();
            std::printf("ok %s\n", test.name);
        } catch (const std::exception& e) {
            std::printf("FAIL %s: %s\n", test.name, e.what());
            ++failures;
        }
    }
    return failures != 0;
}
