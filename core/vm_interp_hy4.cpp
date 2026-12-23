// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_interp_hy4.hpp"

#include <algorithm>
#include <cstring>
#include <cmath>
#include <limits>

#include "ops/kernels/vj_vm_engram.hpp"
#include "ops/kernels/vj_vm_math.hpp"

namespace vegajet::vminterp {
namespace {
namespace m = vegajet::vmmath;

uint64_t product(uint64_t a, uint64_t b) {
    if (b && a > std::numeric_limits<uint64_t>::max() / b)
        throw std::invalid_argument("operand extent overflow");
    return a * b;
}

template <class T = float>
T* operand(Memory& mem, uint64_t va, uint64_t count = 1) {
    if (!va) throw std::invalid_argument("null required operand");
    const uint64_t bytes = product(count, sizeof(T));
    if (bytes > std::numeric_limits<size_t>::max() || bytes > std::numeric_limits<uint64_t>::max() - va)
        throw std::invalid_argument("operand byte range overflow");
    auto* p = mem.ptr<T>(va, count);
    if (va % alignof(T) || reinterpret_cast<uintptr_t>(p) % alignof(T))
        throw std::invalid_argument("unaligned operand");
    return p;
}

void mla_absorb(Memory& mem, const vm::VjVmOpDesc& op) {
    const uint32_t nope = op.aux0 & 0xffffu, stride = op.aux0 >> 16;
    if (!op.rows || !op.cols || !nope || stride < nope)
        throw std::invalid_argument("invalid heads, rank, nope or query stride");
    const uint64_t n = product(op.rows, op.cols), weights = product(n, nope);
    const bool half = (op.flags & vm::F16Weights) != 0;
    const auto* q = operand(mem, op.ptr0, product(op.rows, stride));
    const auto* w32 = half ? nullptr : operand(mem, op.ptr1, weights);
    const auto* w16 = half ? operand<uint16_t>(mem, op.ptr1, weights) : nullptr;
    auto* out = operand(mem, op.ptr2, n);
    for (uint32_t h = 0; h < op.rows; ++h)
        for (uint32_t r = 0; r < op.cols; ++r)
            out[uint64_t(h) * op.cols + r] = m::mla_absorb(q, w32, w16, h, r, nope, op.cols, stride);
}

// Instantiate the same math for both cache formats. Reading individual halves avoids reading past an odd-sized
// logical cache, which on device is fetched using packed 32-bit loads.
float cache_value(float v) { return v; }
float cache_value(uint16_t v) { return m::half_to_float(v); }

template <class Cache>
void latent_attention(Memory& mem, const vm::VjVmOpDesc& op) {
    const auto a = *operand<vm::LatentDesc>(mem, op.ptr0);
    if (!a.heads || !a.tokens || !a.rank || !a.output_dim)
        throw std::invalid_argument("invalid heads, tokens, rank or output width");
    const uint64_t n = product(a.heads, a.output_dim), proj_count = product(n, a.rank);
    const auto* q = operand(mem, a.query, product(a.heads, a.rank));
    const auto* qr = a.rot_dim ? operand(mem, a.rot_query, product(a.heads, a.rot_dim)) : nullptr;
    const auto* lat = operand<Cache>(mem, a.latent, product(a.tokens, a.rank));
    const auto* rot = a.rot_dim ? operand<Cache>(mem, a.rot_key, product(a.tokens, a.rot_dim)) : nullptr;
    if (op.aux0 != vm::kLatentValueF32 && (op.aux0 != vm::kLatentValueQ8_0 || a.rank % 32u))
        throw std::invalid_argument("unsupported value_proj encoding");
    std::vector<float> decoded;  // Q8_0 rows decoded exactly as the kernel does at use: float(q) * d
    const float* proj = nullptr;
    if (op.aux0 == vm::kLatentValueQ8_0) {
        const uint64_t blocks = proj_count / 32u;
        const auto* raw = operand<uint8_t>(mem, a.value_proj, product(blocks, 34u));
        decoded.resize(proj_count);
        for (uint64_t b = 0; b < blocks; ++b) {
            uint16_t d;
            std::memcpy(&d, raw + b * 34u, 2);
            const float scale = m::half_to_float(d);
            for (uint32_t i = 0; i < 32u; ++i)
                decoded[b * 32u + i] = static_cast<float>(static_cast<int8_t>(raw[b * 34u + 2u + i])) * scale;
        }
        proj = decoded.data();
    } else {
        proj = operand(mem, a.value_proj, proj_count);
    }
    auto* out = operand(mem, a.out, n);
    const auto mask = op.ptr1 ? *operand<vm::AttnMaskDesc>(mem, op.ptr1) : vm::AttnMaskDesc{};
    const auto* sinks = mask.sinks ? operand(mem, mask.sinks, a.heads) : nullptr;
    const uint32_t ratio = mask.ratio ? mask.ratio : 1u;
    const uint64_t last_block = (a.tokens - 1u) / ratio;
    const auto* sel = mask.sel ? operand<uint32_t>(mem, mask.sel, last_block / 32u + 1u) : nullptr;
    const uint32_t first = m::window_start(a.tokens, mask.window);

    for (uint64_t j = 0; j < n; ++j) {
        const uint64_t h = j / a.output_dim;
        float mx = sinks ? sinks[h] : -std::numeric_limits<float>::infinity();
        float den = sinks ? 1.0f : 0.0f, num = 0.0f;
        for (uint64_t t = first; t < a.tokens; ++t) {
            const uint64_t b = t / ratio;
            if (sel && ((sel[b / 32u] >> (b % 32u)) & 1u) == 0u) continue;
            float score = 0.0f, val = 0.0f;
            for (uint32_t k = 0; k < a.rank; ++k) {
                const float v = cache_value(lat[t * a.rank + k]);
                score = std::fma(q[h * a.rank + k], v, score);
                val = std::fma(proj[j * a.rank + k], v, val);
            }
            for (uint32_t k = 0; k < a.rot_dim; ++k)
                score = std::fma(qr[h * a.rot_dim + k], cache_value(rot[t * a.rot_dim + k]), score);
            score *= a.scale;
            const float next = std::fmax(mx, score);
            const float keep = std::isinf(mx) ? 0.0f : std::exp(mx - next);
            const float w = std::exp(score - next);
            den = den * keep + w;
            num = std::fma(w, val, num * keep);
            mx = next;
        }
        out[j] = num / den;
    }
}

void indexer_score(Memory& mem, const vm::IndexerDesc& x) {
    if (!x.heads || !x.dim || !x.blocks) throw std::invalid_argument("invalid heads, width or block count");
    const auto* q = operand(mem, x.q, product(x.heads, x.dim));
    const auto* keys = operand(mem, x.keys, product(x.blocks, x.dim));
    const auto* weights = x.weights ? operand(mem, x.weights, x.heads) : nullptr;
    auto* scores = operand(mem, x.scores, x.blocks);
    for (uint64_t b = 0; b < x.blocks; ++b)
        scores[b] = m::indexer_score(q, keys + b * x.dim, weights, x.heads, x.dim, x.scale);
}

void indexer_topk(Memory& mem, const vm::IndexerDesc& x) {
    if (!x.blocks) throw std::invalid_argument("zero block count");
    const uint32_t complete = x.tail ? x.blocks - 1u : x.blocks;
    const uint64_t words = (uint64_t(x.blocks) + 31u) / 32u;
    auto* sel = operand<uint32_t>(mem, x.sel, words);
    // When all complete blocks fit, the device never reads the scores.
    const auto* scores = x.keep < complete ? operand(mem, x.scores, complete) : nullptr;
    std::fill_n(sel, words, 0u);
    uint64_t threshold = 0;
    if (scores) {
        uint64_t hi = std::numeric_limits<uint64_t>::max();
        while (threshold < hi) {
            const uint64_t mid = threshold + (hi - threshold) / 2u + 1u;
            uint32_t count = 0;
            for (uint32_t b = 0; b < complete; ++b) count += m::topk_key(scores[b], b) >= mid;
            if (count >= x.keep) threshold = mid;
            else hi = mid - 1u;
        }
    }
    for (uint32_t b = 0; b < complete; ++b)
        if (!scores || m::topk_key(scores[b], b) >= threshold) sel[b / 32u] |= 1u << (b % 32u);
    if (x.tail) sel[complete / 32u] |= 1u << (complete % 32u);
}

void kpool(Memory& mem, const vm::VjVmOpDesc& op, const vm::IndexerDesc& x) {
    if (!x.dim || !x.ratio) throw std::invalid_argument("invalid width or pool ratio");
    const bool gated = op.opcode == vm::KPoolGate;
    const uint64_t blocks = uint64_t(x.block) + 1u;
    const uint64_t raw_width = uint64_t(x.dim) * (gated ? 2u : 1u);
    const uint64_t raw_count = product(product(blocks, x.ratio), raw_width);
    const uint64_t first = uint64_t(x.block) * x.ratio;
    const auto* raw = operand(mem, x.raw_keys, raw_count);
    const auto* ape = gated ? operand(mem, op.ptr1, product(x.ratio, x.dim)) : nullptr;
    auto* out = operand(mem, x.keys, product(blocks, x.dim)) + uint64_t(x.block) * x.dim;
    // RMS norm and partial RoPE are separate QkNormRopeKv ops, not part of either pool opcode.
    for (uint32_t c = 0; c < x.dim; ++c) {
        if (gated) {
            out[c] = m::kpool_gate_channel(raw, ape, x.dim, x.ratio, first, c);
        } else {
            float sum = 0.0f;
            for (uint32_t r = 0; r < x.ratio; ++r) sum += raw[(first + r) * x.dim + c];
            out[c] = sum / static_cast<float>(x.ratio);
        }
    }
}

void engram_rows(Memory& mem, const vm::EngramDesc& e) {
    if (!e.n_cols || !e.head_dim) throw std::invalid_argument("invalid lookup row count or width");
    const uint64_t n = product(e.n_cols, e.head_dim);
    const auto* rows = operand(mem, e.rows, n);
    const auto* norm = operand(mem, e.lookup_norm, n);
    const auto* valid = operand(mem, e.valid, e.n_cols);
    auto* out = operand(mem, e.normed, n);
    for (uint32_t col = 0; col < e.n_cols; ++col) {
        const uint64_t b = uint64_t(col) * e.head_dim;
        float ss = 0.0f;
        for (uint32_t i = 0; i < e.head_dim; ++i) ss = std::fma(rows[b + i], rows[b + i], ss);
        const float inv = m::rms_inv(ss, e.head_dim, e.eps);
        for (uint32_t i = 0; i < e.head_dim; ++i) out[b + i] = rows[b + i] * inv * norm[b + i] * valid[col];
    }
}

void engram_gate(Memory& mem, const vm::EngramDesc& e) {
    if (!e.hc || !e.d || !e.n_cols) throw std::invalid_argument("invalid streams, width or lookup row count");
    const uint64_t n = product(e.hc, e.d);
    const auto* x = operand(mem, e.x, n);
    const auto* kv = operand(mem, e.kv, n);
    const auto* bias = operand(mem, e.kv_b, n);
    const auto* w = operand(mem, e.gate_w, n);
    const auto* valid = operand(mem, e.valid, e.n_cols);
    auto* gate = operand(mem, e.gate, uint64_t(e.hc) + 1u);
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(e.d));
    for (uint32_t c = 0; c < e.hc; ++c) {
        const uint64_t b = uint64_t(c) * e.d;
        float xx = 0.0f, kk = 0.0f;
        for (uint32_t i = 0; i < e.d; ++i) {
            const float key = kv[b + i] + bias[b + i];
            xx = std::fma(x[b + i], x[b + i], xx);
            kk = std::fma(key, key, kk);
        }
        const float rx = m::rms_inv(xx, e.d, e.eps), rk = m::rms_inv(kk, e.d, e.eps);
        float dot = 0.0f;
        for (uint32_t i = 0; i < e.d; ++i)
            dot += (x[b + i] * rx) * ((kv[b + i] + bias[b + i]) * rk) * w[b + i];
        gate[c] = m::engram_gate(dot * inv_sqrt_d);
    }
    float sum = 0.0f;
    for (uint32_t i = 0; i < e.n_cols; ++i) sum += valid[i];
    gate[e.hc] = sum > 0.0f ? 1.0f : 0.0f;
}

void engram_delta(Memory& mem, const vm::EngramDesc& e) {
    if (!e.hc || !e.d) throw std::invalid_argument("invalid streams or width");
    const uint64_t n = product(e.hc, e.d), kv_count = product(uint64_t(e.hc) + 1u, e.d);
    const auto* kv = operand(mem, e.kv, kv_count) + n;
    const auto* bias = operand(mem, e.kv_b, kv_count) + n;
    const auto* gamma = operand(mem, e.pre_gamma, e.d);
    const auto* scale = operand(mem, e.hc_scale, n);
    const auto* gate = operand(mem, e.gate, uint64_t(e.hc) + 1u);
    auto* x = operand(mem, e.x, n);
    float vv = 0.0f;
    for (uint32_t i = 0; i < e.d; ++i) {
        const float value = kv[i] + bias[i];
        vv = std::fma(value, value, vv);
    }
    const float rv = m::rms_inv(vv, e.d, e.eps), any = gate[e.hc];
    for (uint64_t j = 0; j < n; ++j) {
        const uint64_t c = j / e.d, i = j % e.d;
        x[j] += (((kv[i] + bias[i]) * rv) * gamma[i] * (gate[c] + scale[j])) * any;
    }
}
} // namespace

bool run_op_hy4(Memory& mem, const vm::VjVmOpDesc& op, std::string* why, bool* handled) {
    const bool own = op.opcode == vm::MlaAbsorb || op.opcode == vm::LatentAttention ||
        op.opcode == vm::IndexerScore || op.opcode == vm::IndexerTopK || op.opcode == vm::KPool ||
        op.opcode == vm::KPoolGate || op.opcode == vm::EngramRows || op.opcode == vm::EngramGate ||
        op.opcode == vm::EngramDelta;
    if (handled) *handled = own;
    if (!own) return true;

    try {
        switch (op.opcode) {
            case vm::MlaAbsorb: mla_absorb(mem, op); break;
            case vm::LatentAttention:
                if (op.flags & vm::F16LatentCache) latent_attention<uint16_t>(mem, op);
                else latent_attention<float>(mem, op);
                break;
            case vm::IndexerScore: indexer_score(mem, *operand<vm::IndexerDesc>(mem, op.ptr0)); break;
            case vm::IndexerTopK: indexer_topk(mem, *operand<vm::IndexerDesc>(mem, op.ptr0)); break;
            case vm::KPool:
            case vm::KPoolGate: kpool(mem, op, *operand<vm::IndexerDesc>(mem, op.ptr0)); break;
            case vm::EngramRows: engram_rows(mem, *operand<vm::EngramDesc>(mem, op.ptr0)); break;
            case vm::EngramGate: engram_gate(mem, *operand<vm::EngramDesc>(mem, op.ptr0)); break;
            case vm::EngramDelta: engram_delta(mem, *operand<vm::EngramDesc>(mem, op.ptr0)); break;
        }
    } catch (const std::logic_error& e) { // Our descriptor checks and Memory::ptr's bounds checks.
        if (why) *why = std::string(opcode_name(op.opcode)) + ": " + e.what();
        return false;
    }
    return true;
}
} // namespace vegajet::vminterp
