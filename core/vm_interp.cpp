// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_interp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

#include "ops/kernels/vj_vm_kvstore.hpp"
#include "ops/kernels/vj_vm_math.hpp"
#include "ops/kernels/vj_vm_router.hpp"

namespace vegajet::vminterp {
namespace {

namespace vmm = vegajet::vmmath;

// The flash kernel's accumulator bound: one 64-lane group per 64 columns of head_dim.
constexpr uint32_t kFlashAccs = 4;

std::string hexva(uint64_t va) {
    char buf[24];
    std::snprintf(buf, sizeof buf, "0x%llx", static_cast<unsigned long long>(va));
    return std::string(buf);
}

bool fail(std::string* why, const std::string& msg) {
    if (why) *why = msg;
    return false;
}

float h16(uint16_t h) { return vmm::half_to_float(h); }

// 4-bit two's complement: how v_dot8_i32_i4 and the Q4 nibble unpack both read a code.
int32_t s4(int32_t v) { return (v ^ 8) - 8; }

// f32 -> f16 round to nearest even, the kernel's __float2half_rn.
uint16_t f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof x);
    const uint16_t sign = static_cast<uint16_t>(x >> 16) & 0x8000u;
    const uint32_t e = (x >> 23) & 0xFFu, mant = x & 0x7FFFFFu;
    if (e == 0xFFu) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));  // inf, quiet nan
    const int32_t exp = static_cast<int32_t>(e) - 112;  // (e - 127) + 15
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);  // overflow
    if (exp <= 0) {                                               // fp16 subnormal, unit 2^-24
        if (exp < -10) return sign;                               // underflow to zero
        const uint32_t m = mant | 0x800000u, shift = static_cast<uint32_t>(14 - exp);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return static_cast<uint16_t>(sign | h);
    }
    uint32_t h = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h += 1u;  // a carry into the exponent is the rounding we want
    return static_cast<uint16_t>(sign | h);
}

// activation_f32 of the kernel: tanh-approximate GELU under GeGluActivation, SiLU otherwise.
float activation(float g, uint32_t flags) {
    if (flags & vm::GeGluActivation)
        return 0.5f * g * (1.0f + std::tanh(0.7978845608f * (g + 0.044715f * g * g * g)));
    return vmm::silu(g);
}

}  // namespace

// ---------------------------------------------------------------- Memory

uint8_t* Memory::add_region(uint64_t va, size_t bytes) {
    if (!bytes) throw std::invalid_argument("vminterp: add_region at " + hexva(va) + " with zero bytes");
    auto it = std::lower_bound(regions_.begin(), regions_.end(), va,
                               [](const Region& r, uint64_t v) { return r.va < v; });
    if (it != regions_.end() && it->va == va)
        throw std::invalid_argument("vminterp: region already mapped at " + hexva(va));
    if (it != regions_.end() && va + bytes > it->va)
        throw std::invalid_argument("vminterp: region " + hexva(va) + " (+" + std::to_string(bytes) +
                                    " B) overlaps " + hexva(it->va));
    if (it != regions_.begin()) {
        const Region& prev = *(it - 1);
        if (prev.va + prev.bytes.size() > va)
            throw std::invalid_argument("vminterp: region " + hexva(va) + " (+" + std::to_string(bytes) +
                                        " B) overlaps " + hexva(prev.va));
    }
    Region reg;
    reg.va = va;
    reg.bytes.assign(bytes, 0);
    return regions_.insert(it, std::move(reg))->bytes.data();
}

const uint8_t* Memory::raw(uint64_t va, uint64_t bytes) const {
    auto it = std::upper_bound(regions_.begin(), regions_.end(), va,
                               [](uint64_t v, const Region& r) { return v < r.va; });
    if (it == regions_.begin())
        throw std::out_of_range("vminterp: VA " + hexva(va) + " (+" + std::to_string(bytes) + " B) is not mapped");
    const Region& r = *(it - 1);
    const uint64_t off = va - r.va;
    if (off > r.bytes.size() || bytes > r.bytes.size() - off)  // off past the end must not wrap the subtraction
        throw std::out_of_range("vminterp: VA " + hexva(va) + " (+" + std::to_string(bytes) +
                                " B) runs past region " + hexva(r.va) + " (+" + std::to_string(r.bytes.size()) +
                                " B)");
    return r.bytes.data() + off;
}

uint8_t* Memory::raw(uint64_t va, uint64_t bytes) {
    return const_cast<uint8_t*>(static_cast<const Memory*>(this)->raw(va, bytes));
}

bool Memory::contains(uint64_t va, uint64_t bytes) const {
    auto it = std::upper_bound(regions_.begin(), regions_.end(), va,
                               [](uint64_t v, const Region& r) { return v < r.va; });
    if (it == regions_.begin()) return false;
    const Region& r = *(it - 1);
    const uint64_t off = va - r.va;
    return off <= r.bytes.size() && bytes <= r.bytes.size() - off;
}

// ---------------------------------------------------------------- labels

const char* opcode_name(uint32_t opcode) {
    switch (opcode) {
        case vm::ArResRmsQ8: return "ArResRmsQ8";
        case vm::GemvQ4A8: return "GemvQ4A8";
        case vm::GemvQ8Dp4a: return "GemvQ8Dp4a";
        case vm::QkNormRopeKv: return "QkNormRopeKv";
        case vm::FlashDecodeGqa: return "FlashDecodeGqa";
        case vm::GridBarrier: return "GridBarrier";
        case vm::GemvQ4Dot8: return "GemvQ4Dot8";
        case vm::MoeRouterTopK: return "MoeRouterTopK";
        case vm::ActMulQ8: return "ActMulQ8";
        case vm::MoeExpertCombine: return "MoeExpertCombine";
        case vm::RmsF32: return "RmsF32";
        case vm::PagedKvStore: return "PagedKvStore";
        case vm::GatedDelta: return "GatedDelta";
        case vm::LatentAttention: return "LatentAttention";
        case vm::ResidualAddF32: return "ResidualAddF32";
        case vm::QuantizeF32: return "QuantizeF32";
        case vm::GemvF32: return "GemvF32";
        case vm::ActMulF32: return "ActMulF32";
        case vm::MoeGateUpF32: return "MoeGateUpF32";
        case vm::MoeDownF32: return "MoeDownF32";
        case vm::ConvertF32ToF16: return "ConvertF32ToF16";
        case vm::GemvQ3Dot8: return "GemvQ3Dot8";
        case vm::GemvQ2Dot8: return "GemvQ2Dot8";
        case vm::HcNorm: return "HcNorm";
        case vm::HcActScale: return "HcActScale";
        case vm::HcReduce: return "HcReduce";
        case vm::HcPost: return "HcPost";
        case vm::GdnConv: return "GdnConv";
        case vm::GdnDelta: return "GdnDelta";
        case vm::GatedNorm: return "GatedNorm";
        case vm::MlaAbsorb: return "MlaAbsorb";
        case vm::IndexerScore: return "IndexerScore";
        case vm::IndexerTopK: return "IndexerTopK";
        case vm::KPool: return "KPool";
        case vm::PleGate: return "PleGate";
        case vm::PleConv: return "PleConv";
        case vm::GemvIqPacked: return "GemvIqPacked";
        case vm::ArTile: return "ArTile";
        case vm::KPoolGate: return "KPoolGate";
        case vm::EngramRows: return "EngramRows";
        case vm::EngramGate: return "EngramGate";
        case vm::EngramDelta: return "EngramDelta";
        default: return "?";
    }
}

namespace {

// ---------------------------------------------------------------- GEMVs

// GemvQ8Dp4a (gemv_q8): ptr0 int8 W[rows,cols], ptr1 fp16 row scales [rows,ns], ptr2 int8 x[cols], ptr3 fp32
// activation scales [ns], ptr4 fp32 y[rows]; ns = ceil(cols/32). y[r] = sum_b dot8(W[r,b],x,b)*fp16(wd)*xd.
bool gemv_q8(Memory& mem, const vm::VjVmOpDesc& op) {
    if (!op.rows || !op.cols) return true;
    const uint32_t ns = (op.cols + 31u) >> 5;
    const int8_t* w = mem.ptr<int8_t>(op.ptr0, uint64_t(op.rows) * op.cols);
    const uint16_t* wd = mem.ptr<uint16_t>(op.ptr1, uint64_t(op.rows) * ns);
    const int8_t* x = mem.ptr<int8_t>(op.ptr2, op.cols);
    const float* xd = mem.ptr<float>(op.ptr3, ns);
    float* y = mem.ptr<float>(op.ptr4, op.rows);
    for (uint32_t r = 0; r < op.rows; ++r) {
        float acc = 0.0f;
        const int8_t* wr = w + uint64_t(r) * op.cols;
        for (uint32_t b = 0; b < ns; ++b) {
            const uint32_t base = b * 32u, n = std::min(32u, op.cols - base);
            int32_t dot = 0;
            for (uint32_t j = 0; j < n; ++j) dot += int32_t(wr[base + j]) * int32_t(x[base + j]);
            acc = std::fma(static_cast<float>(dot), h16(wd[uint64_t(r) * ns + b]) * xd[b], acc);
        }
        y[r] = acc;
    }
    return true;
}

// GemvQ4A8 / GemvQ4Dot8 (gemv_q4): ptr0 is low-nibble-first signed Q4, ptr1 fp16 row scales [rows,ns], ptr2 is Q8
// activations (A8) or the same Q4 packing (DOT8), ptr3 fp32 activation scales [ns], ptr4 fp32 y[rows].
bool gemv_q4(Memory& mem, const vm::VjVmOpDesc& op, bool act4) {
    if (!op.rows || !op.cols) return true;
    const uint32_t ns = (op.cols + 31u) >> 5, wrow = (op.cols + 7u) >> 3;  // wrow: 32-bit words per row
    const uint32_t* w = mem.ptr<uint32_t>(op.ptr0, uint64_t(op.rows) * wrow);
    const uint16_t* wd = mem.ptr<uint16_t>(op.ptr1, uint64_t(op.rows) * ns);
    const uint32_t* xq = act4 ? mem.ptr<uint32_t>(op.ptr2, uint64_t(ns) * 4u) : nullptr;
    const int8_t* xa = act4 ? nullptr : mem.ptr<int8_t>(op.ptr2, op.cols);
    const float* xd = mem.ptr<float>(op.ptr3, ns);
    float* y = mem.ptr<float>(op.ptr4, op.rows);
    for (uint32_t r = 0; r < op.rows; ++r) {
        float acc = 0.0f;
        const uint32_t* wr = w + uint64_t(r) * wrow;
        for (uint32_t b = 0; b < ns; ++b) {
            const uint32_t base = b * 32u, n = std::min(32u, op.cols - base);
            int32_t dot = 0;
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t code = (wr[uint64_t(b) * 4u + (j >> 3)] >> (4u * (j & 7u))) & 0xFu;
                const int32_t a = act4 ? s4(int32_t((xq[uint64_t(b) * 4u + (j >> 3)] >> (4u * (j & 7u))) & 0xFu))
                                       : int32_t(xa[base + j]);
                dot += s4(int32_t(code)) * a;
            }
            acc = std::fma(static_cast<float>(dot), h16(wd[uint64_t(r) * ns + b]) * xd[b], acc);
        }
        y[r] = acc;
    }
    return true;
}

// GemvQ3Dot8 / GemvQ2Dot8 (gemv_sub4): ptr0 is the sub-4-bit code plane (Bits words per 32 weights, four 2-bit low
// fields per byte, word 2 carrying bit 2 of every code), ptr1 one metadata word per 64 weights
// (fp16(scale) | fp16(zero) << 16), ptr2 the Q4DOT8 activation plane (4 words per 32), ptr3 float2{scale,sum} per
// 32, ptr4 fp32 y[rows]. Codes are unsigned, so the zero point lands in the FP32 epilogue exactly as the kernel
// writes it: acc += scale_w * (x_scale * dot - zero * x_sum).
bool gemv_sub4(Memory& mem, const vm::VjVmOpDesc& op, uint32_t bits, std::string* why) {
    if (!op.rows || !op.cols) return true;
    if (op.cols % 64u)
        return fail(why, "cols must be a multiple of 64 (one metadata word per 64 weights)");
    const uint32_t nb = op.cols / 32u, nm = op.cols / 64u;
    const uint32_t* qs = mem.ptr<uint32_t>(op.ptr0, uint64_t(op.rows) * nb * bits);
    const uint32_t* dm = mem.ptr<uint32_t>(op.ptr1, uint64_t(op.rows) * nm);
    const uint32_t* xq = mem.ptr<uint32_t>(op.ptr2, uint64_t(nb) * 4u);
    const float* xs = mem.ptr<float>(op.ptr3, uint64_t(nb) * 2u);
    float* y = mem.ptr<float>(op.ptr4, op.rows);
    for (uint32_t r = 0; r < op.rows; ++r) {
        float acc = 0.0f;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint32_t* blk = qs + (uint64_t(r) * nb + b) * bits;
            int32_t dot = 0;
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint32_t nib = (j & 15u) >> 1;                       // nibble holding column j and j^1
                uint32_t code = (blk[j >> 4] >> (4u * nib)) & 0xFu;
                code = (j & 1u) ? ((code >> 2) & 0x3u) : (code & 0x3u);     // low field: even column, high: odd
                if (bits == 3u) code |= ((blk[2] >> (4u * nib + 2u * (j >> 4) + (j & 1u))) & 1u) << 2;
                const int32_t a = s4(int32_t((xq[uint64_t(b) * 4u + (j >> 3)] >> (4u * (j & 7u))) & 0xFu));
                dot += int32_t(code) * a;
            }
            const uint32_t mw = dm[uint64_t(r) * nm + (b >> 1)];
            const float d = h16(static_cast<uint16_t>(mw & 0xFFFFu)), z = h16(static_cast<uint16_t>(mw >> 16));
            // x0 = ptr3[b] is the binder's float2{activation scale, activation sum}; the kernel applies the zero point
            // to that stored sum, so the interpreter must not recompute it from the plane.
            acc += d * (xs[2u * b] * static_cast<float>(dot) - z * xs[2u * b + 1u]);
        }
        y[r] = acc;
    }
    return true;
}

// MoeRouterTopK (router_topk): ptr0 logits [rows,cols], ptr1 u32 ids [rows,aux0], ptr2 fp32 weights [rows,aux0],
// rows = tokens, cols = experts. SigmoidRouter switches to the biased sigmoid selection of vj_vm_router.hpp.
bool moe_router(Memory& mem, const vm::VjVmOpDesc& op) {
    if (!op.rows || !op.cols) return true;
    const uint32_t experts = op.cols;
    uint32_t k = op.aux0 > experts ? experts : op.aux0;
    if (!k) return true;
    const float* logits = mem.ptr<float>(op.ptr0, uint64_t(op.rows) * experts);
    uint32_t* ids = mem.ptr<uint32_t>(op.ptr1, uint64_t(op.rows) * k);
    float* weights = mem.ptr<float>(op.ptr2, uint64_t(op.rows) * k);
    if (op.flags & vm::SigmoidRouter) {
        const float* bias = op.ptr3 ? mem.ptr<float>(op.ptr3, experts) : nullptr;
        const bool norm = (op.flags & vm::RouterNorm) != 0u;
        for (uint32_t t = 0; t < op.rows; ++t)
            vmm::router_sigmoid_topk(logits + uint64_t(t) * experts, bias, experts, k, norm, op.eps,
                                     ids + uint64_t(t) * k, weights + uint64_t(t) * k);
        return true;
    }
    for (uint32_t t = 0; t < op.rows; ++t) {
        const float* L = logits + uint64_t(t) * experts;
        uint32_t* id = ids + uint64_t(t) * k;
        float* w = weights + uint64_t(t) * k;
        float mx = -std::numeric_limits<float>::infinity();
        for (uint32_t e = 0; e < experts; ++e) mx = std::max(mx, L[e]);
        for (uint32_t j = 0; j < k; ++j) {  // greedy argmax over the unused experts, ties to the lower id
            uint32_t best = 0;
            float bv = -std::numeric_limits<float>::infinity();
            for (uint32_t e = 0; e < experts; ++e) {
                bool used = false;
                for (uint32_t q = 0; q < j; ++q) used = used || id[q] == e;
                if (used) continue;
                if (L[e] > bv || (L[e] == bv && e < best)) {
                    bv = L[e];
                    best = e;
                }
            }
            id[j] = best;
        }
        float denom = 0.0f;
        for (uint32_t j = 0; j < k; ++j) denom += std::exp(L[id[j]] - mx);
        for (uint32_t j = 0; j < k; ++j) w[j] = std::exp(L[id[j]] - mx) / denom;
    }
    return true;
}

// PagedKvStore (kv_store): ptr0 is a KvStoreDesc. k/v are FP16 (or FP32 under F32KvInput) rows of one token, the
// caches are FP16 and two-plane when v_dim is non-zero (kv_slots owns the row geometry).
bool paged_kv_store(Memory& mem, const vm::VjVmOpDesc& op, std::string* why) {
    const vm::KvStoreDesc& s = *mem.ptr<vm::KvStoreDesc>(op.ptr0);
    if (!s.page_tokens || s.position / s.page_tokens >= s.pages)
        return fail(why, "position " + std::to_string(s.position) + " is outside the mapped pages");
    const uint32_t logical = s.position / s.page_tokens;
    const uint32_t* table = mem.ptr<uint32_t>(s.page_table, s.pages);
    vmm::KvSlots sl;
    if (!vmm::kv_slots(s, table[logical], &sl))
        return fail(why, "physical page " + std::to_string(table[logical]) + " is outside the " +
                             std::to_string(s.pages) + " mapped pages");
    uint16_t* kc = mem.ptr<uint16_t>(s.k_cache, sl.k_base + sl.k_width);
    uint16_t* vc = mem.ptr<uint16_t>(s.v_cache, sl.v_base + sl.v_width);
    if (op.flags & vm::F32KvInput) {
        const float* k = mem.ptr<float>(s.k, sl.k_width);
        const float* v = mem.ptr<float>(s.v, sl.v_width);
        for (uint64_t i = 0; i < sl.k_width; ++i) kc[sl.k_base + i] = f2h(k[i]);
        for (uint64_t i = 0; i < sl.v_width; ++i) vc[sl.v_base + i] = f2h(v[i]);
    } else {
        const uint16_t* k = mem.ptr<uint16_t>(s.k, sl.k_width);
        const uint16_t* v = mem.ptr<uint16_t>(s.v, sl.v_width);
        std::memcpy(kc + sl.k_base, k, sl.k_width * sizeof(uint16_t));
        std::memcpy(vc + sl.v_base, v, sl.v_width * sizeof(uint16_t));
    }
    return true;
}

// QuantizeF32 (quantize_f32): ptr0 fp32 in, ptr1 int8 out, ptr2 fp32 scales [rows,ceil(cols/32)], ptr3 optional
// dequantized fp32. Symmetric per block; the last block never reaches into the next row.
bool quantize_f32(Memory& mem, const vm::VjVmOpDesc& op) {
    if (!op.rows || !op.cols) return true;
    const uint64_t nb = (uint64_t(op.cols) + 31u) / 32u;
    const float* x = mem.ptr<float>(op.ptr0, uint64_t(op.rows) * op.cols);
    int8_t* q = mem.ptr<int8_t>(op.ptr1, uint64_t(op.rows) * op.cols);
    float* scales = mem.ptr<float>(op.ptr2, uint64_t(op.rows) * nb);
    float* deq = op.ptr3 ? mem.ptr<float>(op.ptr3, uint64_t(op.rows) * op.cols) : nullptr;
    for (uint32_t r = 0; r < op.rows; ++r) {
        const uint64_t row = uint64_t(r) * op.cols;
        for (uint64_t b = 0; b < nb; ++b) {
            const uint64_t base = b * 32u, n = std::min<uint64_t>(32u, op.cols - base);
            float mx = 0.0f;
            for (uint64_t j = 0; j < n; ++j) mx = std::max(mx, std::fabs(x[row + base + j]));
            const float scale = mx / 127.0f, inverse = mx > 0.0f ? 127.0f / mx : 0.0f;
            for (uint64_t j = 0; j < n; ++j) {
                const float v = x[row + base + j];
                const float scaled = std::isfinite(inverse) ? v * inverse : (v / mx) * 127.0f;
                const int32_t qi = static_cast<int32_t>(
                    std::max(-127.0f, std::min(127.0f, static_cast<float>(std::nearbyint(scaled)))));
                q[row + base + j] = static_cast<int8_t>(qi);
                if (deq) deq[row + base + j] = static_cast<float>(qi) * scale;
            }
            scales[uint64_t(r) * nb + b] = scale;
        }
    }
    return true;
}

// ResidualAddF32 / ActMulF32 / ConvertF32ToF16 (element_f32): ptr0/ptr1 in, ptr2 out [rows,cols].
bool element_f32(Memory& mem, const vm::VjVmOpDesc& op) {
    const uint64_t n = uint64_t(op.rows) * op.cols;
    if (!n) return true;
    const float* a = mem.ptr<float>(op.ptr0, n);
    if (op.opcode == vm::ConvertF32ToF16) {
        uint16_t* o = mem.ptr<uint16_t>(op.ptr1, n);
        for (uint64_t i = 0; i < n; ++i) o[i] = f2h(a[i]);
        return true;
    }
    const float* b = mem.ptr<float>(op.ptr1, n);
    float* o = mem.ptr<float>(op.ptr2, n);
    for (uint64_t i = 0; i < n; ++i)
        o[i] = op.opcode == vm::ResidualAddF32 ? a[i] + b[i] : activation(a[i], op.flags) * b[i];
    return true;
}

// GemvF32 (gemv_f32): ptr0 W[rows,cols], ptr1 x[cols], ptr2 y[rows], optional ptr3 bias.
bool gemv_f32(Memory& mem, const vm::VjVmOpDesc& op) {
    if (!op.rows || !op.cols) return true;
    const float* w = mem.ptr<float>(op.ptr0, uint64_t(op.rows) * op.cols);
    const float* x = mem.ptr<float>(op.ptr1, op.cols);
    const float* bias = op.ptr3 ? mem.ptr<float>(op.ptr3, op.rows) : nullptr;
    float* y = mem.ptr<float>(op.ptr2, op.rows);
    for (uint32_t r = 0; r < op.rows; ++r) {
        float sum = bias ? bias[r] : 0.0f;
        const float* wr = w + uint64_t(r) * op.cols;
        for (uint32_t c = 0; c < op.cols; ++c) sum = std::fma(wr[c], x[c], sum);
        y[r] = sum;
    }
    return true;
}

// MoeExpertCombine (moe_combine): ptr0 expert outputs [rows,aux0,cols], ptr2 weights [rows,aux0], ptr3 out
// [rows,cols]; ptr1 is already-gathered ids and unused.
bool moe_combine(Memory& mem, const vm::VjVmOpDesc& op) {
    if (!op.rows || !op.cols) return true;
    const uint32_t hidden = op.cols, k = op.aux0;
    if (!k) return true;
    const float* x = mem.ptr<float>(op.ptr0, uint64_t(op.rows) * k * hidden);
    const float* w = mem.ptr<float>(op.ptr2, uint64_t(op.rows) * k);
    float* y = mem.ptr<float>(op.ptr3, uint64_t(op.rows) * hidden);
    for (uint32_t t = 0; t < op.rows; ++t) {
        for (uint32_t d = 0; d < hidden; ++d) {
            float a = 0.0f;
            for (uint32_t j = 0; j < k; ++j)
                a = std::fma(w[uint64_t(t) * k + j], x[(uint64_t(t) * k + j) * hidden + d], a);
            y[uint64_t(t) * hidden + d] = a;
        }
    }
    return true;
}


// ---------------------------------------------------------------- norms, RoPE, attention

// RmsF32 (rms_f32): ptr0 input [rows,cols], ptr1 FP32 weights [cols], ptr2 output [rows,cols]; eps.
bool rms_f32(Memory& mem, const vm::VjVmOpDesc& op) {
    if (!op.rows || !op.cols) return true;
    const float* in = mem.ptr<float>(op.ptr0, uint64_t(op.rows) * op.cols);
    const float* w = mem.ptr<float>(op.ptr1, op.cols);
    float* out = mem.ptr<float>(op.ptr2, uint64_t(op.rows) * op.cols);
    for (uint32_t r = 0; r < op.rows; ++r) {
        const uint64_t row = uint64_t(r) * op.cols;
        float ss = 0.0f;
        for (uint32_t c = 0; c < op.cols; ++c) ss = std::fma(in[row + c], in[row + c], ss);
        const float inv = vmm::rms_inv(ss, op.cols, op.eps);
        for (uint32_t c = 0; c < op.cols; ++c) out[row + c] = in[row + c] * inv * w[c];
    }
    return true;
}

// ArResRmsQ8 (residual_rms_q8): one FP32 hidden vector (the kernel owns a single token, so rows is unused).
// ptr0 x, ptr1 residual in/out, ptr2 norm weights, ptr3 int8 Q8 out, ptr4 FP32 scale per 32; eps.
bool ar_res_rms_q8(Memory& mem, const vm::VjVmOpDesc& op) {
    const uint32_t D = op.cols;
    if (!D) return true;
    const float* x = mem.ptr<float>(op.ptr0, D);
    float* residual = mem.ptr<float>(op.ptr1, D);
    const float* g = mem.ptr<float>(op.ptr2, D);
    int8_t* q = mem.ptr<int8_t>(op.ptr3, D);
    const uint32_t nb = (D + 31u) >> 5;
    float* scales = mem.ptr<float>(op.ptr4, nb);
    float ss = 0.0f;
    for (uint32_t i = 0; i < D; ++i) {  // residual add lands in the residual vector before the norm reads it
        const float v = x[i] + residual[i];
        residual[i] = v;
        ss = std::fma(v, v, ss);
    }
    const float inv = vmm::rms_inv(ss, D, op.eps);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t base = b * 32u, n = std::min(32u, D - base);
        float mx = 0.0f;  // lanes past the last column contribute 0, exactly like the padded warp
        for (uint32_t j = 0; j < n; ++j) mx = std::max(mx, std::fabs(residual[base + j] * inv * g[base + j]));
        const float d = mx * (1.0f / 127.0f), id = mx > 0.0f ? 127.0f / mx : 0.0f;
        for (uint32_t j = 0; j < n; ++j) {
            const float v = residual[base + j] * inv * g[base + j];
            q[base + j] = static_cast<int8_t>(std::max(-127.0f, std::min(127.0f, static_cast<float>(std::nearbyint(v * id)))));
        }
        scales[b] = d;
    }
    return true;
}

// ActMulQ8 (act_mul_q8): one FP32 vector (rows unused, like the gate/up epilogue it feeds). ptr0 gate, ptr1 up,
// ptr2 int8 Q8 out, ptr3 FP32 scale per 32. GeGluActivation switches silu for tanh-approximate gelu.
bool act_mul_q8(Memory& mem, const vm::VjVmOpDesc& op) {
    const uint32_t C = op.cols;
    if (!C) return true;
    const float* gate = mem.ptr<float>(op.ptr0, C);
    const float* up = mem.ptr<float>(op.ptr1, C);
    int8_t* q = mem.ptr<int8_t>(op.ptr2, C);
    const uint32_t nb = (C + 31u) >> 5;
    float* ds = mem.ptr<float>(op.ptr3, nb);
    float v[32];
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t base = b * 32u, n = std::min(32u, C - base);
        for (uint32_t j = 0; j < n; ++j) v[j] = activation(gate[base + j], op.flags) * up[base + j];
        float mx = 0.0f;
        for (uint32_t j = 0; j < n; ++j) mx = std::max(mx, std::fabs(v[j]));
        const float d = mx * (1.0f / 127.0f), id = mx > 0.0f ? 127.0f / mx : 0.0f;
        for (uint32_t j = 0; j < n; ++j)
            q[base + j] = static_cast<int8_t>(std::max(-127.0f, std::min(127.0f, static_cast<float>(std::nearbyint(v[j] * id)))));
        ds[b] = d;
    }
    return true;
}

// QkNormRopeKv (qk_norm_rope): ptr0 FP32 vectors [rows=heads, cols=head_dim], in place when ptr2 == 0; ptr1 FP32
// norm weights [head_dim]; ptr2 optional FP32 output; ptr3 optional FP32 inverse-frequency table [rot/2]; ptr4
// rotary dims (0 = the whole head); aux0 = position; eps = RMS epsilon; SkipRms = RoPE only. Split-half RoPE:
// element p rotates against p + rot/2, dims >= rot are only normalised.
bool qk_norm_rope(Memory& mem, const vm::VjVmOpDesc& op, std::string* why) {
    const uint32_t hd = op.cols, rot = op.ptr4 ? static_cast<uint32_t>(op.ptr4) : hd, half = rot >> 1;
    if (rot < 2u || (rot & 1u) != 0u || rot > hd)
        return fail(why, "rotary dims " + std::to_string(rot) + " must be even, at least 2 and at most head dim " +
                             std::to_string(hd));
    if (!op.rows || !hd) return true;
    const bool skip = (op.flags & vm::SkipRms) != 0;
    if (!skip && !op.ptr1) return fail(why, "norm weights (ptr1) are required unless SkipRms is set");
    const uint64_t n = uint64_t(op.rows) * hd;
    const float* v = mem.ptr<float>(op.ptr0, n);
    const float* g = skip ? nullptr : mem.ptr<float>(op.ptr1, hd);
    float* out = mem.ptr<float>(op.ptr2 ? op.ptr2 : op.ptr0, n);
    const float* invf = op.ptr3 ? mem.ptr<float>(op.ptr3, half) : nullptr;
    const float theta = static_cast<float>(op.aux0);
    for (uint32_t h = 0; h < op.rows; ++h) {
        const float* vh = v + uint64_t(h) * hd;
        float ss = 0.0f;  // the norm covers the whole head, including the dims RoPE leaves alone
        for (uint32_t i = 0; i < hd; ++i) ss = std::fma(vh[i], vh[i], ss);
        const float inv = skip ? 1.0f : vmm::rms_inv(ss, hd, op.eps);
        float* oh = out + uint64_t(h) * hd;
        for (uint32_t p = 0; p < half; ++p) {
            const float a = vh[p] * inv * (skip ? 1.0f : g[p]);
            const float b = vh[p + half] * inv * (skip ? 1.0f : g[p + half]);
            float s, c;
            if (invf) {  // the binder's table is authoritative: angle = position * inv[p], precise like the kernel
                const double ang = double(theta) * double(invf[p]);
                s = static_cast<float>(std::sin(ang));
                c = static_cast<float>(std::cos(ang));
            } else {  // base-10000 path with whole-head rotary
                const float ang = theta * std::pow(10000.0f, -2.0f * static_cast<float>(p) / static_cast<float>(rot));
                s = std::sin(ang);
                c = std::cos(ang);
            }
            oh[p] = a * c - b * s;
            oh[p + half] = a * s + b * c;
        }
        for (uint32_t p = rot; p < hd; ++p) oh[p] = vh[p] * inv * (skip ? 1.0f : g[p]);
    }
    return true;
}

// GatedNorm (gated_norm): ptr0 x [rows,cols], ptr1 w [cols], ptr2 z [rows,cols], ptr3 out [rows,cols]. The
// per-element arithmetic is vmm::gated_norm_elem / vmm::rms_inv, so the host path is the same expression the
// kernel evaluates. GateOnly skips the norm entirely (out = x * sigmoid(z)).
bool gated_norm(Memory& mem, const vm::VjVmOpDesc& op) {
    const uint32_t C = op.cols;
    if (!op.rows || !C) return true;
    const uint64_t n = uint64_t(op.rows) * C;
    const float* x = mem.ptr<float>(op.ptr0, n);
    const float* z = mem.ptr<float>(op.ptr2, n);
    float* out = mem.ptr<float>(op.ptr3, n);
    if (op.flags & vm::GateOnly) {
        for (uint64_t i = 0; i < n; ++i) out[i] = x[i] * vmm::sigmoid(z[i]);
        return true;
    }
    const float* w = mem.ptr<float>(op.ptr1, C);
    const bool silu_gate = (op.flags & vm::SiluGate) != 0u;
    for (uint32_t r = 0; r < op.rows; ++r) {
        const uint64_t base = uint64_t(r) * C;
        float ss = 0.0f;
        for (uint32_t c = 0; c < C; ++c) ss = std::fma(x[base + c], x[base + c], ss);
        const float inv = vmm::rms_inv(ss, C, op.eps);
        for (uint32_t c = 0; c < C; ++c)
            out[base + c] = vmm::gated_norm_elem(x[base + c], inv, w[c], z[base + c], silu_gate);
    }
    return true;
}

// FlashDecodeGqa (flash_gqa): ptr0 -> VjVmFlashDesc, ptr1 optional -> AttnMaskDesc. Paged FP16 K/V
// [physical_page,page_tokens,kv_heads,head_dim], GQA group = q_heads/kv_heads, one query token, streaming softmax
// whose running max starts at the head's sink logit with weight 1. The sparse indexer bitmap (mk->sel) has no
// host path and is refused rather than approximated.
bool flash_decode_gqa(Memory& mem, const vm::VjVmOpDesc& op, std::string* why) {
    const vm::VjVmFlashDesc& f = *mem.ptr<vm::VjVmFlashDesc>(op.ptr0);
    const vm::AttnMaskDesc* mk = op.ptr1 ? mem.ptr<vm::AttnMaskDesc>(op.ptr1) : nullptr;
    const uint32_t ng = (f.head_dim + 63u) / 64u;
    const bool geom = f.q_heads != 0u && f.kv_heads != 0u && f.head_dim != 0u && f.kv_heads <= f.q_heads &&
                      f.q_heads % f.kv_heads == 0u && ng != 0u && ng <= kFlashAccs &&
                      (f.gqa_group == 0u || f.gqa_group == f.q_heads / f.kv_heads);
    if (!geom)
        return fail(why, "flash geometry q_heads=" + std::to_string(f.q_heads) + " kv_heads=" +
                             std::to_string(f.kv_heads) + " head_dim=" + std::to_string(f.head_dim) + " gqa_group=" +
                             std::to_string(f.gqa_group) + " is not a dense GQA shape (kv_heads <= q_heads, q_heads "
                             "divisible by kv_heads, head_dim <= " + std::to_string(kFlashAccs * 64u) + ")");
    if (mk && mk->sel) return fail(why, "sparse indexer selection (AttnMaskDesc.sel) has no host implementation");
    const uint32_t hd = f.head_dim, group = f.gqa_group ? f.gqa_group : f.q_heads / f.kv_heads;
    const uint64_t page_words = uint64_t(f.page_tokens) * f.kv_heads * hd;
    const float* q = mem.ptr<float>(f.q, uint64_t(f.q_heads) * hd);
    const uint32_t* table = mem.ptr<uint32_t>(f.page_table, f.page_count);
    float* out = mem.ptr<float>(f.out, uint64_t(f.q_heads) * hd);
    const uint16_t* kc = nullptr;
    const uint16_t* vc = nullptr;
    if (f.context_tokens) {
        if (!f.k_cache || !f.v_cache) return fail(why, "context_tokens is non-zero but the K/V cache is not mapped");
        kc = mem.ptr<uint16_t>(f.k_cache, uint64_t(f.page_count) * page_words);
        vc = mem.ptr<uint16_t>(f.v_cache, uint64_t(f.page_count) * page_words);
    }
    const float* sinks = (mk && mk->sinks) ? mem.ptr<float>(mk->sinks, f.q_heads) : nullptr;
    float* lse = f.lse ? mem.ptr<float>(f.lse, f.q_heads) : nullptr;
    const uint32_t start = vmm::window_start(f.context_tokens, mk ? mk->window : 0u);
    float acc[kFlashAccs * 64u];  // one 64-lane accumulator per group, the kernel's kFlashAccs layout
    for (uint32_t h = 0; h < f.q_heads; ++h) {
        for (uint32_t i = 0; i < hd; ++i) acc[i] = 0.0f;
        const uint32_t kh = h / group;
        float m = sinks ? sinks[h] : -std::numeric_limits<float>::infinity();
        float l = sinks ? 1.0f : 0.0f;
        for (uint32_t t = start; t < f.context_tokens; ++t) {
            const uint32_t p = t / f.page_tokens, pt = t % f.page_tokens;
            if (p >= f.page_count) break;
            const uint32_t phys = table[p];
            if (phys >= f.page_count)
                return fail(why, "page table entry " + std::to_string(p) + " names physical page " +
                                     std::to_string(phys) + " outside " + std::to_string(f.page_count) + " pages");
            const uint64_t base = uint64_t(phys) * page_words + uint64_t(pt) * f.kv_heads * hd + uint64_t(kh) * hd;
            float d = 0.0f;
            for (uint32_t i = 0; i < hd; ++i) d = std::fma(q[uint64_t(h) * hd + i], h16(kc[base + i]), d);
            d *= f.scale;
            const float mn = std::max(m, d);
            const float alpha = std::isinf(m) ? 0.0f : std::exp(m - mn), beta = std::exp(d - mn);
            l = l * alpha + beta;
            m = mn;
            for (uint32_t i = 0; i < hd; ++i) acc[i] = std::fma(beta, h16(vc[base + i]), acc[i] * alpha);
        }
        for (uint32_t i = 0; i < hd; ++i) out[uint64_t(h) * hd + i] = l > 0.0f ? acc[i] / l : 0.0f;
        if (lse) lse[h] = l > 0.0f ? m + std::log(l) : -std::numeric_limits<float>::infinity();
    }
    return true;
}

}  // namespace

namespace {

// Every opcode run_op dispatches, in Opcode order. unsupported() reads this table, and run_op's default case
// re-checks it, so an opcode without a dispatch case cannot be reported as supported.
constexpr uint32_t kImplementedOpcodes[] = {
    vm::ArResRmsQ8,     vm::GemvQ4A8,      vm::GemvQ8Dp4a,     vm::QkNormRopeKv,  vm::FlashDecodeGqa,
    vm::GridBarrier,    vm::GemvQ4Dot8,    vm::MoeRouterTopK,  vm::ActMulQ8,      vm::MoeExpertCombine,
    vm::RmsF32,         vm::PagedKvStore,  vm::ResidualAddF32, vm::QuantizeF32,   vm::GemvF32,
    vm::ActMulF32,      vm::ConvertF32ToF16, vm::GemvQ3Dot8,   vm::GemvQ2Dot8,    vm::GatedNorm,
};

bool has_implementation(uint32_t opcode) {
    for (uint32_t id : kImplementedOpcodes)
        if (id == opcode) return true;
    return false;
}

}  // namespace

bool run_op(Memory& mem, const vm::VjVmOpDesc& op, std::string* why) {
    switch (op.opcode) {
        case vm::GemvQ8Dp4a: return gemv_q8(mem, op);
        case vm::GemvQ4A8: return gemv_q4(mem, op, false);
        case vm::GemvQ4Dot8: return gemv_q4(mem, op, true);
        case vm::GemvQ3Dot8: return gemv_sub4(mem, op, 3u, why);
        case vm::GemvQ2Dot8: return gemv_sub4(mem, op, 2u, why);
        case vm::MoeRouterTopK: return moe_router(mem, op);
        case vm::PagedKvStore: return paged_kv_store(mem, op, why);
        case vm::QuantizeF32: return quantize_f32(mem, op);
        case vm::ResidualAddF32:
        case vm::ActMulF32:
        case vm::ConvertF32ToF16: return element_f32(mem, op);
        case vm::GemvF32: return gemv_f32(mem, op);
        case vm::MoeExpertCombine: return moe_combine(mem, op);
        case vm::ArResRmsQ8: return ar_res_rms_q8(mem, op);
        case vm::ActMulQ8: return act_mul_q8(mem, op);
        case vm::RmsF32: return rms_f32(mem, op);
        case vm::GatedNorm: return gated_norm(mem, op);
        case vm::QkNormRopeKv: return qk_norm_rope(mem, op, why);
        case vm::FlashDecodeGqa: return flash_decode_gqa(mem, op, why);
        case vm::GridBarrier: return true;  // sequential execution already orders every later op
        default:
            if (has_implementation(op.opcode))
                return fail(why, std::string("opcode ") + std::to_string(op.opcode) + " (" + opcode_name(op.opcode) +
                                     ") is listed as implemented but has no dispatch case");
            return fail(why, std::string("no host implementation for opcode ") + std::to_string(op.opcode) + " (" +
                                 opcode_name(op.opcode) + ")");
    }
}

bool run_program(Memory& mem, const std::vector<vm::VjVmOpDesc>& program, std::string* why) {
    for (size_t i = 0; i < program.size(); ++i) {
        std::string step;
        if (run_op(mem, program[i], &step)) continue;
        if (why)
            *why = "op " + std::to_string(i) + " (opcode " + std::to_string(program[i].opcode) + ", " +
                   opcode_name(program[i].opcode) + "): " + step;
        return false;
    }
    return true;
}

std::vector<std::string> unsupported(const std::vector<vm::VjVmOpDesc>& program) {
    std::vector<std::string> out;
    for (const vm::VjVmOpDesc& op : program) {
        if (has_implementation(op.opcode)) continue;
        const std::string name = opcode_name(op.opcode);
        const std::string label = name == "?" ? "? (opcode " + std::to_string(op.opcode) + ")" : name;
        if (std::find(out.begin(), out.end(), label) == out.end()) out.push_back(label);
    }
    return out;
}

}  // namespace vegajet::vminterp
