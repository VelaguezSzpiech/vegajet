// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_interp.hpp"
#include "core/vm_interp_hy4.hpp"
#include "core/vm_interp_qwen4exp.hpp"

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

// Routed-expert GEMV (Flag::ExpertIndexed, mirroring the FFN kernels). A routed-expert tensor is the per-expert
// concatenation of the planes, so expert j (selection order, ids as MoeRouterTopK writes them) reads the slab at
// base + ids[j] * stride and writes y[j * rows + r]. Flag::ExpertSplitAct also moves the activation and its scales
// per expert -- the down projection, where each expert consumes its own vector -- while gate/up share one.
// Strides and the id range are mandatory here: a zero stride or an id past the tensor is a descriptor bug, and the
// interpreter refuses it by name instead of reading a neighbouring expert.
struct ExpertSel {
    bool on = false, split = false;
    const vm::VjExpertGemvDesc* d = nullptr;
    uint32_t k = 1;
};

bool expert_sel(Memory& mem, const vm::VjVmOpDesc& op, ExpertSel* e, std::string* why) {
    e->on = (op.flags & vm::ExpertIndexed) != 0;
    if (!e->on) return true;
    e->d = mem.ptr<vm::VjExpertGemvDesc>(op.ptr3, 1);
    if (!e->d->k) return fail(why, "expert-indexed GEMV needs a non-zero k");
    if (!e->d->w_stride || !e->d->s_stride)
        return fail(why, "expert-indexed GEMV needs both per-expert strides (w_stride, s_stride)");
    e->split = (op.flags & vm::ExpertSplitAct) != 0;
    e->k = e->d->k;
    return true;
}

// Per-expert bases of one slab, shared by the three formats. act_bytes / scale_bytes are the activation and scale
// bytes of one expert vector, which differ per format (Q8: cols / 4 * ns; Q4DOT8 and sub-4: cols / 2 and 8 * nb).
struct Slab {
    uint64_t w = 0, s = 0, x = 0, xs = 0, y = 0;
};

bool slab_bases(Memory& mem, const vm::VjVmOpDesc& op, const ExpertSel& e, uint32_t j, uint64_t act_bytes,
                uint64_t scale_bytes, Slab* sl, std::string* why) {
    sl->w = op.ptr0;
    sl->s = op.ptr1;
    sl->x = op.ptr2;
    sl->xs = op.ptr3;
    sl->y = op.ptr4 + uint64_t(j) * op.rows * sizeof(float);
    if (!e.on) return true;
    const uint32_t* ids = mem.ptr<uint32_t>(e.d->ids, e.k);
    const uint32_t id = ids[j];
    if (id >= e.d->experts)
        return fail(why, "expert id " + std::to_string(id) + " at selection " + std::to_string(j) +
                             " is out of range (experts " + std::to_string(e.d->experts) + ")");
    sl->w += uint64_t(id) * e.d->w_stride;
    sl->s += uint64_t(id) * e.d->s_stride;
    // The activation-scale plane always comes from the descriptor (ptr3 is the descriptor here); a split activation
    // also moves it per expert, since each of the k vectors was quantised against its own scales.
    sl->xs = e.d->x_scales + (e.split ? uint64_t(j) * scale_bytes : 0u);
    if (e.split) sl->x += uint64_t(j) * act_bytes;
    return true;
}

// GemvQ8Dp4a (gemv_q8): ptr0 int8 W[rows,cols], ptr1 fp16 row scales [rows,ns], ptr2 int8 x[cols], ptr3 fp32
// activation scales [ns], ptr4 fp32 y[rows]; ns = ceil(cols/32). y[r] = sum_b dot8(W[r,b],x,b)*fp16(wd)*xd.
bool gemv_q8(Memory& mem, const vm::VjVmOpDesc& op, std::string* why) {
    if (!op.rows || !op.cols) return true;
    const uint32_t ns = (op.cols + 31u) >> 5;
    ExpertSel e;
    if (!expert_sel(mem, op, &e, why)) return false;
    for (uint32_t j = 0; j < e.k; ++j) {
        Slab sl;
        if (!slab_bases(mem, op, e, j, op.cols, uint64_t(ns) * sizeof(float), &sl, why)) return false;
        const int8_t* w = mem.ptr<int8_t>(sl.w, uint64_t(op.rows) * op.cols);
        const uint16_t* wd = mem.ptr<uint16_t>(sl.s, uint64_t(op.rows) * ns);
        const int8_t* x = mem.ptr<int8_t>(sl.x, op.cols);
        const float* xd = mem.ptr<float>(sl.xs, ns);
        float* y = mem.ptr<float>(sl.y, op.rows);
        for (uint32_t r = 0; r < op.rows; ++r) {
            float acc = 0.0f;
            const int8_t* wr = w + uint64_t(r) * op.cols;
            for (uint32_t b = 0; b < ns; ++b) {
                const uint32_t base = b * 32u, n = std::min(32u, op.cols - base);
                int32_t dot = 0;
                for (uint32_t i = 0; i < n; ++i) dot += int32_t(wr[base + i]) * int32_t(x[base + i]);
                acc = std::fma(static_cast<float>(dot), h16(wd[uint64_t(r) * ns + b]) * xd[b], acc);
            }
            y[r] = acc;
        }
    }
    return true;
}

// GemvQ4A8 / GemvQ4Dot8 (gemv_q4): ptr0 is low-nibble-first signed Q4, ptr1 fp16 row scales [rows,ns], ptr2 is Q8
// activations (A8) or the same Q4 packing (DOT8), ptr3 fp32 activation scales [ns], ptr4 fp32 y[rows].
bool gemv_q4(Memory& mem, const vm::VjVmOpDesc& op, bool act4, std::string* why) {
    if (!op.rows || !op.cols) return true;
    const uint32_t ns = (op.cols + 31u) >> 5, wrow = (op.cols + 7u) >> 3;  // wrow: 32-bit words per row
    // One activation slice is cols int8 bytes (A8) or 16 B per 32 columns (DOT8: 4 packed words), with ns FP32 scales.
    const uint64_t act_bytes = act4 ? uint64_t(ns) * 16u : op.cols;
    // Flag::Sub4Activation: the producer wrote float2{scale, scale * sum} per block (stride 2); the dot kernel reads the scale.
    const uint32_t xm = (act4 && (op.flags & vm::Sub4Activation)) ? 2u : 1u;
    ExpertSel e;
    if (!expert_sel(mem, op, &e, why)) return false;
    for (uint32_t j = 0; j < e.k; ++j) {
        Slab sl;
        if (!slab_bases(mem, op, e, j, act_bytes, uint64_t(ns) * xm * sizeof(float), &sl, why)) return false;
        const uint32_t* w = mem.ptr<uint32_t>(sl.w, uint64_t(op.rows) * wrow);
        const uint16_t* wd = mem.ptr<uint16_t>(sl.s, uint64_t(op.rows) * ns);
        const uint32_t* xq = act4 ? mem.ptr<uint32_t>(sl.x, uint64_t(ns) * 4u) : nullptr;
        const int8_t* xa = act4 ? nullptr : mem.ptr<int8_t>(sl.x, op.cols);
        const float* xd = mem.ptr<float>(sl.xs, uint64_t(ns) * xm);
        float* y = mem.ptr<float>(sl.y, op.rows);
        for (uint32_t r = 0; r < op.rows; ++r) {
            float acc = 0.0f;
            const uint32_t* wr = w + uint64_t(r) * wrow;
            for (uint32_t b = 0; b < ns; ++b) {
                const uint32_t base = b * 32u, n = std::min(32u, op.cols - base);
                int32_t dot = 0;
                for (uint32_t c = 0; c < n; ++c) {
                    const uint32_t code = (wr[uint64_t(b) * 4u + (c >> 3)] >> (4u * (c & 7u))) & 0xFu;
                    const int32_t a = act4 ? s4(int32_t((xq[uint64_t(b) * 4u + (c >> 3)] >> (4u * (c & 7u))) & 0xFu))
                                           : int32_t(xa[base + c]);
                    dot += s4(int32_t(code)) * a;
                }
                acc = std::fma(static_cast<float>(dot), h16(wd[uint64_t(r) * ns + b]) * xd[uint64_t(b) * xm], acc);
            }
            y[r] = acc;
        }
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
    // One activation slice: 4 packed int4 words per 32 columns and the float2{scale, scale * sum} pair per 32.
    const uint64_t act_bytes = uint64_t(nb) * 16u, scale_bytes = uint64_t(nb) * 2u * sizeof(float);
    ExpertSel e;
    if (!expert_sel(mem, op, &e, why)) return false;
    for (uint32_t j = 0; j < e.k; ++j) {
        Slab sl;
        if (!slab_bases(mem, op, e, j, act_bytes, scale_bytes, &sl, why)) return false;
        const uint32_t* qs = mem.ptr<uint32_t>(sl.w, uint64_t(op.rows) * nb * bits);
        const uint32_t* dm = mem.ptr<uint32_t>(sl.s, uint64_t(op.rows) * nm);
        const uint32_t* xq = mem.ptr<uint32_t>(sl.x, uint64_t(nb) * 4u);
        const float* xs = mem.ptr<float>(sl.xs, uint64_t(nb) * 2u);
        float* y = mem.ptr<float>(sl.y, op.rows);
        for (uint32_t r = 0; r < op.rows; ++r) {
            float acc = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint32_t* blk = qs + (uint64_t(r) * nb + b) * bits;
                int32_t dot = 0;
                for (uint32_t c = 0; c < 32u; ++c) {
                    const uint32_t nib = (c & 15u) >> 1;                     // nibble holding column c and c^1
                    uint32_t code = (blk[c >> 4] >> (4u * nib)) & 0xFu;
                    code = (c & 1u) ? ((code >> 2) & 0x3u) : (code & 0x3u);  // low field: even column, high: odd
                    if (bits == 3u) code |= ((blk[2] >> (4u * nib + 2u * (c >> 4) + (c & 1u))) & 1u) << 2;
                    const int32_t a = s4(int32_t((xq[uint64_t(b) * 4u + (c >> 3)] >> (4u * (c & 7u))) & 0xFu));
                    dot += int32_t(code) * a;
                }
                const uint32_t mw = dm[uint64_t(r) * nm + (b >> 1)];
                const float d = h16(static_cast<uint16_t>(mw & 0xFFFFu)), z = h16(static_cast<uint16_t>(mw >> 16));
                // xs[2b] is the binder's float2{activation scale, activation sum}; the kernel applies the zero point
                // to that stored sum, so the interpreter must not recompute it from the plane.
                acc += d * (xs[2u * b] * static_cast<float>(dot) - z * xs[2u * b + 1u]);
            }
            y[r] = acc;
        }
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
    if (op.flags & vm::F32Cache) {  // FP32 planes, FP32 rows: a plain copy
        float* kf = mem.ptr<float>(s.k_cache, sl.k_base + sl.k_width);
        float* vf = mem.ptr<float>(s.v_cache, sl.v_base + sl.v_width);
        std::memcpy(kf + sl.k_base, mem.ptr<float>(s.k, sl.k_width), sl.k_width * 4);
        std::memcpy(vf + sl.v_base, mem.ptr<float>(s.v, sl.v_width), sl.v_width * 4);
        return true;
    }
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

// One quantised block of one vector, written in the layout a GEMV reads back (see ops/kernels/vj_vm_desc.hpp):
//   default: signed int8 codes at q[base + c] and the FP32 scale at sc[base / 32];
//   Flag::Sub4Activation: signed int4 codes two per byte at q[base / 2 + c / 2], low nibble first, and the
//     float2{scale, scale * sum(codes)} pair at sc[2 * (base / 32)] -- what GemvQ3Dot8 / GemvQ2Dot8 consume.
// The int4 codes come from the same symmetric per-block quantisation at 7 levels, so switching the flag changes the
// representation, not the block statistics. The packed plane must be zeroed by the caller (codes are OR-ed in).
void store_block(bool sub4, uint32_t base, uint32_t n, const float* v, int8_t* q, float* sc) {
    float mx = 0.0f;
    for (uint32_t j = 0; j < n; ++j) mx = std::max(mx, std::fabs(v[j]));
    if (sub4) {
        const float scale = mx * (1.0f / 7.0f), inverse = mx > 0.0f ? 7.0f / mx : 0.0f;
        int32_t sum = 0;
        for (uint32_t j = 0; j < n; ++j) {
            const int32_t code =
                std::max(-8, std::min(7, static_cast<int32_t>(std::nearbyint(v[j] * inverse))));
            sum += code;
            const uint32_t byte = base / 2u + j / 2u;
            q[byte] = static_cast<int8_t>(static_cast<uint8_t>(q[byte]) |
                                          static_cast<uint8_t>((code & 0xF) << (4u * (j & 1u))));
        }
        sc[2u * (base / 32u)] = scale;
        sc[2u * (base / 32u) + 1u] = scale * static_cast<float>(sum);
        return;
    }
    const float scale = mx * (1.0f / 127.0f), inverse = mx > 0.0f ? 127.0f / mx : 0.0f;
    // Only the real columns are written: the plane is cols bytes per row, not a whole number of 32-column blocks,
    // and the GEMV treats the missing tail as zero (the device producer leaves those lanes at 0 too).
    for (uint32_t j = 0; j < n; ++j)
        q[base + j] = static_cast<int8_t>(
            std::max(-127.0f, std::min(127.0f, static_cast<float>(std::nearbyint(v[j] * inverse)))));
    sc[base / 32u] = scale;
}

// QuantizeF32 (quantize_f32): ptr0 fp32 in, ptr1 int8 out, ptr2 fp32 scales [rows,ceil(cols/32)], ptr3 optional
// dequantized fp32. Symmetric per block; the last block never reaches into the next row. Sub4Activation replaces
// both the code plane (cols / 2 bytes per row) and the scale plane (2 * nb floats per row) as store_block writes them.
bool quantize_f32(Memory& mem, const vm::VjVmOpDesc& op) {
    if (!op.rows || !op.cols) return true;
    const bool sub4 = (op.flags & vm::Sub4Activation) != 0;
    const uint64_t nb = (uint64_t(op.cols) + 31u) / 32u;
    const float* x = mem.ptr<float>(op.ptr0, uint64_t(op.rows) * op.cols);
    int8_t* q = mem.ptr<int8_t>(op.ptr1, uint64_t(op.rows) * (sub4 ? nb * 16u : op.cols));
    float* scales = mem.ptr<float>(op.ptr2, uint64_t(op.rows) * nb * (sub4 ? 2u : 1u));
    float* deq = op.ptr3 ? mem.ptr<float>(op.ptr3, uint64_t(op.rows) * op.cols) : nullptr;
    float v[32];
    for (uint32_t r = 0; r < op.rows; ++r) {
        const uint64_t row = uint64_t(r) * op.cols;
        int8_t* qrow = q + (sub4 ? uint64_t(r) * nb * 16u : row);
        float* srow = scales + uint64_t(r) * nb * (sub4 ? 2u : 1u);
        if (sub4) std::fill_n(qrow, nb * 16u, int8_t{0});  // codes are OR-ed into a zeroed plane
        for (uint64_t b = 0; b < nb; ++b) {
            const uint64_t base = b * 32u, n = std::min<uint64_t>(32u, op.cols - base);
            for (uint64_t j = 0; j < n; ++j) v[j] = x[row + base + j];
            for (uint64_t j = n; j < 32u; ++j) v[j] = 0.0f;  // padded lanes contribute nothing, as on the device
            store_block(sub4, static_cast<uint32_t>(base), static_cast<uint32_t>(n), v, qrow, srow);
            if (!deq) continue;
            // The dequantised plane is the codes just stored against the block scale just stored.
            const float d = srow[static_cast<uint32_t>(base / 32u) * (sub4 ? 2u : 1u)];
            for (uint64_t j = 0; j < n; ++j) {
                const uint32_t byte = static_cast<uint32_t>(base / 2u + j / 2u);
                const int32_t code = sub4 ? s4(int32_t((qrow[byte] >> (4u * (j & 1u))) & 0xFu))
                                          : int32_t(qrow[base + j]);
                deq[row + base + j] = static_cast<float>(code) * d;
            }
        }
    }
    return true;
}

// act(a) * b, with SwigluClamp: silu(min(a, eps)) * clamp(b, -eps, eps) (ggml_swiglu_clamp).
// SiluClampPost (bailingmoe3, llama.cpp): min(act(a), eps) * clamp(b, -eps, eps) (vmmath::silu_clamp_post).
float swiglu_term(float a, float b, const vm::VjVmOpDesc& op) {
    if (op.flags & vm::SwigluClamp) {
        const float l = op.eps;
        a = std::min(a, l);
        b = std::max(-l, std::min(b, l));
    }
    if (op.flags & vm::SiluClampPost) {
        const float l = op.eps;
        return std::min(activation(a, op.flags), l) * std::max(-l, std::min(b, l));
    }
    return activation(a, op.flags) * b;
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
        o[i] = op.opcode == vm::ResidualAddF32 ? a[i] + b[i] : swiglu_term(a[i], b[i], op);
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

// GemvIqPacked (ops/kernels/vj_vm_desc.hpp IqGemvDesc at ptr0): y[r] = sum_k w[r][k] x[k], w decoded from the
// VJ_IQ_PACKED planes with vmmath::iq_weight (the decoder the kernels use, exactly ggml's dequantize_row_*). With
// Flag::ExpertIndexed, ptr1 is a VjExpertIqGemvDesc: expert j of k reads slab ids[j] of every plane and x at
// x + j * x_stride, writing y[j * rows] (ops/kernels/vj_vm_moe_iq.hip). Accumulation is serial per row; the device
// sums in 64 lane strides, so the two agree to FP32 re-association.
bool gemv_iq_packed(Memory& mem, const vm::VjVmOpDesc& op, std::string* why) {
    const auto& g = *mem.ptr<vm::IqGemvDesc>(op.ptr0);
    if (g.rows == 0 || g.cols == 0) return true;
    vmm::IqDims D{};
    if (!vmm::iq_dims(g.type, D) || g.cols % D.block_elems) {
        if (why) *why = "GemvIqPacked: ggml type " + std::to_string(g.type) + " with " + std::to_string(g.cols) + " columns";
        return false;
    }
    const bool ex = (op.flags & vm::ExpertIndexed) != 0;
    const vm::VjExpertIqGemvDesc* e = ex ? mem.ptr<vm::VjExpertIqGemvDesc>(op.ptr1) : nullptr;
    const uint32_t k = ex ? e->k : 1u, nb = g.cols / D.block_elems;
    if (ex && (k == 0 || !e->scale_stride || !e->index_stride || (D.plane_bytes[vmm::kSign] && !e->sign_stride))) {
        if (why) *why = "GemvIqPacked: expert descriptor without k or a plane stride";
        return false;
    }
    const uint32_t* ids = ex ? mem.ptr<uint32_t>(e->ids, k) : nullptr;
    const uint64_t blocks = uint64_t(g.rows) * nb;
    float* y = mem.ptr<float>(g.y, uint64_t(k) * g.rows);
    for (uint32_t j = 0; j < k; ++j) {
        const uint64_t id = ex ? ids[j] : 0;
        if (ex && id >= e->experts) {
            if (why) *why = "GemvIqPacked: expert id " + std::to_string(id) + " of " + std::to_string(e->experts);
            return false;
        }
        const auto plane = [&](uint64_t base, uint64_t stride, uint32_t p) -> const uint8_t* {
            const uint64_t n = blocks * D.plane_bytes[p];
            return n ? mem.ptr<uint8_t>(base + id * stride, n) : nullptr;
        };
        const vmm::IqBlocks B{{plane(g.scale_plane, ex ? e->scale_stride : 0, vmm::kScale),
                               plane(g.sign_plane, ex ? e->sign_stride : 0, vmm::kSign),
                               plane(g.index_plane, ex ? e->index_stride : 0, vmm::kIndex)},
                              g.type, D};
        const float* x = mem.ptr<float>(g.x + (ex ? uint64_t(j) * e->x_stride : 0), g.cols);
        for (uint32_t r = 0; r < g.rows; ++r) {
            float acc = 0.0f;
            for (uint32_t c = 0; c < g.cols; ++c)
                acc = std::fma(vmm::iq_weight(B, g.type, uint64_t(r) * nb + c / D.block_elems, c % D.block_elems), x[c], acc);
            y[uint64_t(j) * g.rows + r] = acc;
        }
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
    const float* sh = op.ptr1 ? mem.ptr<float>(op.ptr1, uint64_t(op.rows) * hidden) : nullptr;  // shared expert
    for (uint32_t t = 0; t < op.rows; ++t) {
        for (uint32_t d = 0; d < hidden; ++d) {
            float a = sh ? sh[uint64_t(t) * hidden + d] : 0.0f;
            for (uint32_t j = 0; j < k; ++j)
                a = std::fma(w[uint64_t(t) * k + j], x[(uint64_t(t) * k + j) * hidden + d], a);
            y[uint64_t(t) * hidden + d] = a;
        }
    }
    return true;
}


// ---------------------------------------------------------------- norms, RoPE, attention

// RmsF32 (rms_f32): ptr0 input [rows,cols], ptr1 FP32 weights [cols], ptr2 output [rows,cols]; eps.
// Optional fused Q8 output: ptr3 int8 [rows,cols], ptr4 FP32 scales [rows, ceil(cols/32)].
bool rms_f32(Memory& mem, const vm::VjVmOpDesc& op) {
    if (!op.rows || !op.cols) return true;
    const float* in = mem.ptr<float>(op.ptr0, uint64_t(op.rows) * op.cols);
    const float* w = op.ptr1 ? mem.ptr<float>(op.ptr1, op.cols) : nullptr;
    float* out = op.ptr2 ? mem.ptr<float>(op.ptr2, uint64_t(op.rows) * op.cols) : nullptr;
    const uint32_t nb = (op.cols + 31u) >> 5;
    const bool fq = (op.flags & vm::CanonicalQ8_1) != 0u;
    int8_t* q = (fq && op.ptr3) ? mem.ptr<int8_t>(op.ptr3, uint64_t(op.rows) * op.cols) : nullptr;
    float* sc = (fq && op.ptr4) ? mem.ptr<float>(op.ptr4, uint64_t(op.rows) * nb) : nullptr;
    float vb[32];
    for (uint32_t r = 0; r < op.rows; ++r) {
        const uint64_t row = uint64_t(r) * op.cols;
        float ss = 0.0f;
        for (uint32_t c = 0; c < op.cols; ++c) ss = std::fma(in[row + c], in[row + c], ss);
        const float inv = vmm::rms_inv(ss, op.cols, op.eps);
        const bool collapse = (w == nullptr && out == nullptr && q != nullptr && sc != nullptr);
        for (uint32_t b = 0; b < nb; ++b) {
            const uint32_t base = b * 32u, n = std::min(32u, op.cols - base);
            for (uint32_t j = 0; j < n; ++j) {
                const float v = collapse ? in[row + base + j] : (in[row + base + j] * inv * (w ? w[base + j] : 1.0f));
                if (out) out[row + base + j] = v;
                vb[j] = v;
            }
            for (uint32_t j = n; j < 32u; ++j) vb[j] = 0.0f;
            if (q && sc) {
                store_block(false, base, n, vb, q + row, sc + uint64_t(r) * nb);
                if (collapse) sc[uint64_t(r) * nb + b] *= inv;
            }
        }
    }
    return true;
}

// ArResRmsQ8 (residual_rms_q8): one FP32 hidden vector (the kernel owns a single token, so rows is unused).
// ptr0 x, ptr1 residual in/out, ptr2 norm weights, ptr3 int8 Q8 out, ptr4 FP32 scale per 32; eps.
bool ar_res_rms_q8(Memory& mem, const vm::VjVmOpDesc& op) {
    const uint32_t D = op.cols;
    if (!D) return true;
    const bool sub4 = (op.flags & vm::Sub4Activation) != 0;
    const float* x = mem.ptr<float>(op.ptr0, D);
    float* residual = mem.ptr<float>(op.ptr1, D);
    const float* g = op.ptr2 ? mem.ptr<float>(op.ptr2, D) : nullptr;
    const uint32_t nb = (D + 31u) >> 5;
    int8_t* q = mem.ptr<int8_t>(op.ptr3, sub4 ? nb * 16u : D);
    float* scales = mem.ptr<float>(op.ptr4, nb * (sub4 ? 2u : 1u));
    if (sub4) std::fill_n(q, nb * 16u, int8_t{0});
    float ss = 0.0f;
    for (uint32_t i = 0; i < D; ++i) {  // residual add lands in the residual vector before the norm reads it
        const float v = x[i] + residual[i];
        residual[i] = v;
        ss = std::fma(v, v, ss);
    }
    const float inv = vmm::rms_inv(ss, D, op.eps);
    float v[32];
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t base = b * 32u, n = std::min(32u, D - base);
        for (uint32_t j = 0; j < n; ++j) v[j] = g ? (residual[base + j] * inv * g[base + j]) : residual[base + j];
        // Lanes past the last column contribute 0, exactly like the padded warp; store_block scales over all 32, so
        // the padded lanes must be neutral rather than stale.
        for (uint32_t j = n; j < 32u; ++j) v[j] = 0.0f;
        store_block(sub4, base, n, v, q, scales);
        if (!g) {
            if (sub4) {
                scales[2u * b] *= inv;
                scales[2u * b + 1u] *= inv;
            } else {
                scales[b] *= inv;
            }
        }
    }
    return true;
}

// ActMulQ8 (act_mul_q8): one FP32 vector (rows unused, like the gate/up epilogue it feeds). ptr0 gate, ptr1 up,
// ptr2 int8 Q8 out, ptr3 FP32 scale per 32. GeGluActivation switches silu for tanh-approximate gelu.
bool act_mul_q8(Memory& mem, const vm::VjVmOpDesc& op) {
    const uint32_t C = op.cols;
    if (!C) return true;
    const bool sub4 = (op.flags & vm::Sub4Activation) != 0;
    const float* gate = mem.ptr<float>(op.ptr0, C);
    const float* up = mem.ptr<float>(op.ptr1, C);
    const uint32_t nb = (C + 31u) >> 5;
    int8_t* q = mem.ptr<int8_t>(op.ptr2, sub4 ? nb * 16u : C);
    float* ds = mem.ptr<float>(op.ptr3, nb * (sub4 ? 2u : 1u));
    if (sub4) std::fill_n(q, nb * 16u, int8_t{0});
    float v[32];
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t base = b * 32u, n = std::min(32u, C - base);
        for (uint32_t j = 0; j < n; ++j) v[j] = activation(gate[base + j], op.flags) * up[base + j];
        for (uint32_t j = n; j < 32u; ++j) v[j] = 0.0f;
        store_block(sub4, base, n, v, q, ds);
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

// GatedNorm (gated_norm): ptr0 x [rows,cols], ptr1 w [cols], ptr2 z [rows,cols], ptr3 out [rows,cols].
// Optional fused Q8 output when ptr4 != 0: ptr3 = int8 q, ptr4 = FP32 scales.
bool gated_norm(Memory& mem, const vm::VjVmOpDesc& op) {
    const uint32_t C = op.cols;
    if (!op.rows || !C) return true;
    const uint64_t n = uint64_t(op.rows) * C;
    const float* x = mem.ptr<float>(op.ptr0, n);
    // GateRowBroadcast (bailingmoe3 MLA, GateOnly): one gate per row (= head), so z holds rows values.
    const bool row_gate = (op.flags & vm::GateOnly) && (op.flags & vm::GateRowBroadcast);
    const float* z = mem.ptr<float>(op.ptr2, row_gate ? uint64_t(op.rows) : n);
    const auto zat = [&](uint64_t i) { return row_gate ? z[i / C] : z[i]; };
    const bool fq = (op.flags & vm::CanonicalQ8_1) != 0u && op.ptr4 != 0u;
    float* out = fq ? nullptr : mem.ptr<float>(op.ptr3, n);
    if (op.flags & vm::GateOnly) {
        if (!fq) {
            for (uint64_t i = 0; i < n; ++i) out[i] = x[i] * vmm::sigmoid(zat(i));
            return true;
        }
        const uint32_t tot = static_cast<uint32_t>(n), nb = (tot + 31u) >> 5;
        int8_t* q = mem.ptr<int8_t>(op.ptr3, tot);
        float* sc = mem.ptr<float>(op.ptr4, nb);
        float vb[32];
        for (uint32_t b = 0; b < nb; ++b) {
            const uint32_t base = b * 32u, cnt = std::min(32u, tot - base);
            for (uint32_t j = 0; j < cnt; ++j) vb[j] = x[base + j] * vmm::sigmoid(zat(base + j));
            for (uint32_t j = cnt; j < 32u; ++j) vb[j] = 0.0f;
            store_block(false, base, cnt, vb, q, sc);
        }
        return true;
    }
    const float* w = op.ptr1 ? mem.ptr<float>(op.ptr1, C) : nullptr;
    const bool silu_gate = (op.flags & vm::SiluGate) != 0u;
    const uint32_t nb = (C + 31u) >> 5;
    int8_t* q = fq ? mem.ptr<int8_t>(op.ptr3, n) : nullptr;
    float* sc = fq ? mem.ptr<float>(op.ptr4, uint64_t(op.rows) * nb) : nullptr;
    float vb[32];
    for (uint32_t r = 0; r < op.rows; ++r) {
        const uint64_t base = uint64_t(r) * C;
        float ss = 0.0f;
        for (uint32_t c = 0; c < C; ++c) ss = std::fma(x[base + c], x[base + c], ss);
        const float inv = vmm::rms_inv(ss, C, op.eps);
        if (!fq) {
            for (uint32_t c = 0; c < C; ++c)
                out[base + c] = vmm::gated_norm_elem(x[base + c], inv, w ? w[c] : 1.0f, z[base + c], silu_gate);
        } else {
            for (uint32_t b = 0; b < nb; ++b) {
                const uint32_t b0 = b * 32u, cnt = std::min(32u, C - b0);
                for (uint32_t j = 0; j < cnt; ++j) {
                    const float zv = z[base + b0 + j];
                    const float gv = silu_gate ? (zv * vmm::sigmoid(zv)) : vmm::sigmoid(zv);
                    vb[j] = w ? (x[base + b0 + j] * inv * w[b0 + j] * gv) : (x[base + b0 + j] * gv);
                }
                for (uint32_t j = cnt; j < 32u; ++j) vb[j] = 0.0f;
                store_block(false, b0, cnt, vb, q + base, sc + uint64_t(r) * nb);
                if (!w) sc[uint64_t(r) * nb + b] *= inv;
            }
        }
    }
    return true;
}

bool reduce_argmax_cpu(Memory& mem, const vm::VjVmOpDesc& op, float* score = nullptr) {
    const auto& d = *mem.ptr<vm::ArgmaxDesc>(op.ptr0);
    const float* lg = mem.ptr<float>(d.logits, d.rows);
    float bv = -std::numeric_limits<float>::infinity();
    uint32_t bi = 0;
    for (uint32_t i = 0; i < d.rows; ++i) {
        if (lg[i] > bv || (lg[i] == bv && (d.row_offset + i) < bi)) {
            bv = lg[i];
            bi = d.row_offset + i;
        }
    }
    *mem.ptr<int32_t>(d.out_next) = static_cast<int32_t>(bi);
    if (score) std::memcpy(score, &bv, sizeof bv);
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
    // the kernel's rule (vj_universal_vm.hip flash_decode): a TP rank holds query heads [q0, q0 + q_heads) and the
    // KV heads covering them; reserved = q0 - kv0 * group, so kh = (h + reserved) / group
    const uint32_t gq0 = f.gqa_group ? f.gqa_group : (f.kv_heads ? f.q_heads / f.kv_heads : 0u);
    const bool geom = f.q_heads != 0u && f.kv_heads != 0u && f.head_dim != 0u && gq0 != 0u && ng != 0u &&
                      ng <= kFlashAccs && (f.reserved + f.q_heads - 1u) / gq0 < f.kv_heads &&
                      (f.gqa_group != 0u || f.q_heads % f.kv_heads == 0u);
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
        const uint32_t kh = (h + f.reserved) / group;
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
    vm::ActMulF32,      vm::ConvertF32ToF16, vm::GemvQ3Dot8,   vm::GemvQ2Dot8,    vm::GatedNorm,     vm::GemvIqPacked,
    // qwen4exp family (core/vm_interp_qwen4exp.cpp): hyper-connections, gated delta net, PLE
    vm::HcNorm,         vm::HcActScale,    vm::HcReduce,       vm::HcPost,        vm::GdnConv,
    vm::GdnDelta,       vm::GatedDelta,    vm::PleGate,        vm::PleConv,
    // hy_v4_flash (core/vm_interp_hy4.cpp): MLA absorb + latent attention, sparse indexer, kpool, Engram
    vm::MlaAbsorb,      vm::LatentAttention, vm::IndexerScore, vm::IndexerTopK,   vm::KPool,
    vm::KPoolGate,      vm::EngramRows,    vm::EngramGate,     vm::EngramDelta,
    vm::ReduceArgmax,
};

bool has_implementation(uint32_t opcode) {
    for (uint32_t id : kImplementedOpcodes)
        if (id == opcode) return true;
    return false;
}

}  // namespace

bool run_token_argmax(Memory& mem, const vm::VjVmOpDesc& op, uint64_t expected_next, std::string* why) {
    if (op.opcode != vm::ReduceArgmax) return fail(why, "expected ReduceArgmax");
    const auto& d = *mem.ptr<vm::ArgmaxDesc>(op.ptr0);
    // Only the single-token head owns the score word at +52. Verify/batch outputs have another layout.
    if (!expected_next || d.out_next != expected_next || d.n != 1 || !d.rows || !mem.contains(expected_next, 56))
        return fail(why, "ReduceArgmax requires a complete bound token output");
    return reduce_argmax_cpu(mem, op, mem.ptr<float>(expected_next + 52));
}

bool run_op(Memory& mem, const vm::VjVmOpDesc& op, std::string* why) {
    switch (op.opcode) {
        case vm::GemvQ8Dp4a: return gemv_q8(mem, op, why);
        case vm::GemvQ4A8: return gemv_q4(mem, op, false, why);
        case vm::GemvQ4Dot8: return gemv_q4(mem, op, true, why);
        case vm::GemvQ3Dot8: return gemv_sub4(mem, op, 3u, why);
        case vm::GemvQ2Dot8: return gemv_sub4(mem, op, 2u, why);
        case vm::MoeRouterTopK: return moe_router(mem, op);
        case vm::PagedKvStore: return paged_kv_store(mem, op, why);
        case vm::QuantizeF32: return quantize_f32(mem, op);
        case vm::ResidualAddF32:
        case vm::ActMulF32:
        case vm::ConvertF32ToF16: return element_f32(mem, op);
        case vm::GemvF32: return gemv_f32(mem, op);
        case vm::GemvIqPacked: return gemv_iq_packed(mem, op, why);
        case vm::MoeExpertCombine: return moe_combine(mem, op);
        case vm::ArResRmsQ8: return ar_res_rms_q8(mem, op);
        case vm::ActMulQ8: return act_mul_q8(mem, op);
        case vm::RmsF32: return rms_f32(mem, op);
        case vm::GatedNorm: return gated_norm(mem, op);
        case vm::QkNormRopeKv: return qk_norm_rope(mem, op, why);
        case vm::FlashDecodeGqa: return flash_decode_gqa(mem, op, why);
        case vm::GridBarrier: return true;  // sequential execution already orders every later op
        // HcPost takes the raw inject projection (ptr2): hc_post_weight_gated applies the 1/hc itself, so the plan
        // must not pre-scale it (that would scale twice).
        case vm::HcNorm:
        case vm::HcActScale:
        case vm::HcReduce:
        case vm::HcPost:
        case vm::GdnConv:
        case vm::GdnDelta:
        case vm::GatedDelta:
        case vm::PleGate:
        case vm::PleConv: return run_op_qwen4exp(mem, op, why, nullptr);
        case vm::MlaAbsorb:
        case vm::LatentAttention:
        case vm::IndexerScore:
        case vm::IndexerTopK:
        case vm::KPool:
        case vm::KPoolGate:
        case vm::EngramRows:
        case vm::EngramGate:
        case vm::EngramDelta: return run_op_hy4(mem, op, why, nullptr);
        case vm::ReduceArgmax: return reduce_argmax_cpu(mem, op);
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
