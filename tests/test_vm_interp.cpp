// SPDX-License-Identifier: AGPL-3.0-only
// core/vm_interp (CPU interpreter for the universal VM op stream) against naive references written here.
//
// Each supported opcode gets random small operands in a Memory map, one run_op, and a comparison with a
// straightforward reference: operands are dequantised element by element and the dot products are accumulated in
// double, so the interpreter's block-wise float path is checked against the arithmetic the descriptor documents
// rather than against itself. Float GEMVs compare at 1e-5 relative to the magnitude of the block contributions
// (a cancelled row sum cannot pass a huge relative error); ids, kv bytes, int8 codes and fp16 conversions are exact.
#include "core/vm_interp.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "ops/kernels/vj_vm_kvstore.hpp"
#include "ops/kernels/vj_vm_math.hpp"

namespace {

namespace vm = vegajet::vm;
namespace vmm = vegajet::vmmath;
namespace vmi = vegajet::vminterp;

int failures = 0, checks = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

// |got - want| <= 1e-5 * max(1, budget). budget is the L1 magnitude the float path summed (sum of |block term| for
// a GEMV, |want| for a pointwise op).
void check_close(float got, float want, double budget, const std::string& what) {
    ++checks;
    const double tol = 1e-5 * std::max(1.0, budget);
    if (!(std::fabs(double(got) - double(want)) <= tol)) {
        ++failures;
        std::printf("FAIL %s: got %.9g want %.9g (tol %.3g)\n", what.c_str(), double(got), double(want), tol);
    }
}

// Independent f32 -> f16: frexp/ldexp with std::nearbyint, no bit twiddling (the interpreter shifts the exponent).
uint16_t ref_f2h(float f) {
    const uint16_t sign = std::signbit(f) ? 0x8000u : 0u;
    const double a = std::fabs(static_cast<double>(f));
    if (a == 0.0) return sign;
    if (!std::isfinite(a)) return static_cast<uint16_t>(sign | 0x7C00u);
    int e2 = 0;
    const double m = std::frexp(a, &e2);  // a = m * 2^e2, m in [0.5, 1)
    int exp16 = e2 - 1 + 15;
    if (exp16 <= 0) {  // subnormal: the encoding word is the rounded value in units of 2^-24
        const double h = std::nearbyint(std::ldexp(m, e2 + 24));
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(h));
    }
    double h = std::nearbyint(std::ldexp(m, 11));  // [1024, 2048)
    if (h == 2048.0) {
        h = 1024.0;
        ++exp16;
    }
    if (exp16 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp16) << 10) | (static_cast<uint32_t>(h) - 1024u));
}

// Independent f16 -> double: the exact value of the pattern, so a reference never leans on the interpreter's decoder.
double ref_h2f(uint16_t h) {
    const int sign = (h & 0x8000u) ? -1 : 1;
    const int e = (h >> 10) & 0x1F, m = h & 0x3FF;
    if (e == 0) return sign * std::ldexp(double(m), -24);
    if (e == 31) return m ? NAN : sign * INFINITY;
    return sign * std::ldexp(double(m | 0x400), e - 25);
}

// activation_f32 of the kernel: tanh-approximate gelu under GeGluActivation, silu otherwise.
double ref_activation(double g, uint32_t flags) {
    if (flags & vm::GeGluActivation) return 0.5 * g * (1.0 + std::tanh(0.7978845608 * (g + 0.044715 * g * g * g)));
    return g / (1.0 + std::exp(-g));
}

int32_t s4(int32_t v) { return (v ^ 8) - 8; }

// Device VA arena: every operand gets its own 64 KiB slot so an overrun is a mapping error, not a silent alias.
struct Arena {
    vmi::Memory mem;
    uint64_t next = 0x10000000ull;
    template <class T>
    uint64_t put(const std::vector<T>& v, size_t count = 0) {
        const size_t n = count ? count : v.size();
        const uint64_t va = next;
        uint8_t* p = mem.add_region(va, n * sizeof(T));
        if (!v.empty()) std::memcpy(p, v.data(), std::min(n, v.size()) * sizeof(T));
        next += 0x10000ull;
        return va;
    }
    template <class T>
    uint64_t put_one(const T& v) {
        const uint64_t va = next;
        std::memcpy(mem.add_region(va, sizeof(T)), &v, sizeof(T));
        next += 0x10000ull;
        return va;
    }
    uint64_t take(size_t bytes) {
        const uint64_t va = next;
        mem.add_region(va, bytes);
        next += 0x10000ull;
        return va;
    }
};

// ---------------------------------------------------------------- Memory

void memory() {
    vmi::Memory mem;
    mem.add_region(0x4000, 64);
    check(mem.region_count() == 1, "Memory maps one region");
    check(mem.contains(0x4000, 64) && !mem.contains(0x4000, 65), "contains() honours the region end");
    bool named = false;
    try {
        mem.ptr<float>(0x8000, 1);
    } catch (const std::out_of_range& e) {
        named = std::string(e.what()).find("0x8000") != std::string::npos;
    }
    check(named, "an unmapped VA throws std::out_of_range naming the VA");
    named = false;
    try {
        mem.ptr<float>(0x4020, 9);  // 32 + 36 > 64
    } catch (const std::out_of_range& e) {
        named = std::string(e.what()).find("0x4020") != std::string::npos;
    }
    check(named, "a read past the region end throws and names the VA");
    bool refused = false;
    try {
        mem.add_region(0x4030, 16);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "an overlapping region is refused");
}

// ---------------------------------------------------------------- program sequencing

void program_and_unsupported() {
    Arena a;
    std::vector<float> g = {1.0f, -2.0f, 0.5f, 3.0f}, u = {0.5f, 0.25f, 2.0f, -1.0f};
    const uint64_t vg = a.put(g), vu = a.put(u), vo = a.take(g.size() * sizeof(float));
    const uint64_t vq = a.take(g.size() * sizeof(int8_t)), vs = a.take(sizeof(float));

    vm::VjVmOpDesc act{};
    act.opcode = vm::ActMulF32; act.rows = 1; act.cols = 4; act.ptr0 = vg; act.ptr1 = vu; act.ptr2 = vo;
    vm::VjVmOpDesc quant{};
    quant.opcode = vm::QuantizeF32; quant.rows = 1; quant.cols = 4; quant.ptr0 = vo; quant.ptr1 = vq; quant.ptr2 = vs;

    std::string why;
    check(vmi::run_program(a.mem, {act, quant}, &why), "two-op program runs" + (why.empty() ? "" : ": " + why));
    const float* out = a.mem.ptr<float>(vo, 4);
    for (uint32_t i = 0; i < 4; ++i) {
        const double want = double(vmm::silu(g[i])) * double(u[i]);
        check_close(out[i], float(want), std::fabs(want), "program step 0 writes ActMulF32 element " + std::to_string(i));
    }
    const int8_t* q = a.mem.ptr<int8_t>(vq, 4);
    check(q[3] <= -126, "program step 1 quantizes the step-0 output (largest magnitude saturates)");

    vm::VjVmOpDesc bad{};
    bad.opcode = vm::MoeGateUpF32;
    why.clear();
    const bool ok = vmi::run_program(a.mem, {bad}, &why);
    check(!ok, "an unsupported opcode fails the program");
    check(why.find("MoeGateUpF32") != std::string::npos && why.find("op 0") != std::string::npos,
          "the failure names the step and the opcode: " + why);
    why.clear();
    check(!vmi::run_op(a.mem, bad, &why) && why.find(std::to_string(vm::MoeGateUpF32)) != std::string::npos,
          "run_op names the unsupported opcode id: " + why);
}

// ---------------------------------------------------------------- GemvQ8Dp4a

void gemv_q8_dp4a() {
    const uint32_t rows = 5, cols = 96, ns = (cols + 31) / 32;
    std::mt19937 rng(11);
    std::uniform_int_distribution<int> i8(-127, 127);
    std::vector<int8_t> W(size_t(rows) * cols), X(cols);
    for (auto& v : W) v = int8_t(i8(rng));
    for (auto& v : X) v = int8_t(i8(rng));
    std::vector<uint16_t> wd(size_t(rows) * ns);
    std::vector<float> xd(ns);
    for (size_t i = 0; i < wd.size(); ++i) wd[i] = ref_f2h(0.004f * float(1 + i % 7));
    for (uint32_t b = 0; b < ns; ++b) xd[b] = 0.01f * float(1 + b);

    Arena a;
    const uint64_t vw = a.put(W), vwd = a.put(wd), vx = a.put(X), vxd = a.put(xd);
    const uint64_t vy = a.take(size_t(rows) * sizeof(float));
    vm::VjVmOpDesc op{};
    op.opcode = vm::GemvQ8Dp4a; op.rows = rows; op.cols = cols;
    op.ptr0 = vw; op.ptr1 = vwd; op.ptr2 = vx; op.ptr3 = vxd; op.ptr4 = vy;
    std::string why;
    check(vmi::run_op(a.mem, op, &why), "GemvQ8Dp4a runs" + (why.empty() ? "" : ": " + why));
    const float* y = a.mem.ptr<float>(vy, rows);
    for (uint32_t r = 0; r < rows; ++r) {
        double ref = 0.0, l1 = 0.0;
        for (uint32_t b = 0; b < ns; ++b) {
            double dot = 0.0;
            for (uint32_t j = 0; j < 32; ++j) {
                const uint32_t c = b * 32 + j;
                dot += double(W[size_t(r) * cols + c]) * double(X[c]);
            }
            const double term = dot * double(vmm::half_to_float(wd[size_t(r) * ns + b])) * double(xd[b]);
            ref += term;
            l1 += std::fabs(term);
        }
        check_close(y[r], float(ref), l1, "GemvQ8Dp4a row " + std::to_string(r));
    }
}

// ---------------------------------------------------------------- GemvQ4A8 / GemvQ4Dot8

void gemv_q4(bool act4) {
    const std::string tag = act4 ? "GemvQ4Dot8" : "GemvQ4A8";
    const uint32_t rows = 3, cols = 64, ns = (cols + 31) / 32, wrow = cols / 8;
    std::mt19937 rng(act4 ? 21u : 22u);
    std::uniform_int_distribution<int> i4(-8, 7), i8(-127, 127);
    std::vector<int> codes(size_t(rows) * cols);
    for (auto& v : codes) v = i4(rng);
    std::vector<uint32_t> packed(size_t(rows) * wrow, 0);
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < cols; ++c)
            packed[size_t(r) * wrow + c / 8] |= (uint32_t(codes[size_t(r) * cols + c]) & 0xFu) << (4 * (c % 8));

    std::vector<int8_t> xa;
    std::vector<uint32_t> xq(size_t(ns) * 4, 0);
    std::vector<int> acts(static_cast<size_t>(cols));
    if (act4) {
        for (auto& v : acts) v = i4(rng);
        for (uint32_t c = 0; c < cols; ++c)
            xq[size_t(c) / 32 * 4 + (c % 32) / 8] |= (uint32_t(acts[c]) & 0xFu) << (4 * (c % 8));
    } else {
        xa.resize(cols);
        for (auto& v : xa) v = int8_t(i8(rng));
    }
    std::vector<uint16_t> wd(size_t(rows) * ns);
    std::vector<float> xd(ns);
    for (size_t i = 0; i < wd.size(); ++i) wd[i] = ref_f2h(0.006f * float(1 + i % 5));
    for (uint32_t b = 0; b < ns; ++b) xd[b] = 0.05f * float(1 + b);

    Arena a;
    const uint64_t vw = a.put(packed), vwd = a.put(wd), vxd = a.put(xd);
    const uint64_t vx = act4 ? a.put(xq) : a.put(xa);
    const uint64_t vy = a.take(size_t(rows) * sizeof(float));
    vm::VjVmOpDesc op{};
    op.opcode = act4 ? vm::GemvQ4Dot8 : vm::GemvQ4A8;
    op.rows = rows; op.cols = cols;
    op.ptr0 = vw; op.ptr1 = vwd; op.ptr2 = vx; op.ptr3 = vxd; op.ptr4 = vy;
    std::string why;
    check(vmi::run_op(a.mem, op, &why), tag + " runs" + (why.empty() ? "" : ": " + why));
    const float* y = a.mem.ptr<float>(vy, rows);
    for (uint32_t r = 0; r < rows; ++r) {
        double ref = 0.0, l1 = 0.0;
        for (uint32_t b = 0; b < ns; ++b) {
            double dot = 0.0;
            for (uint32_t j = 0; j < 32; ++j) {
                const uint32_t c = b * 32 + j;
                const uint32_t nib = (packed[size_t(r) * wrow + c / 8] >> (4 * (c % 8))) & 0xFu;
                const double a_deq = act4 ? double(acts[c]) : double(xa[c]);  // already signed
                dot += double(s4(int32_t(nib))) * a_deq;
            }
            const double term = dot * double(vmm::half_to_float(wd[size_t(r) * ns + b])) * double(xd[b]);
            ref += term;
            l1 += std::fabs(term);
        }
        check_close(y[r], float(ref), l1, tag + " row " + std::to_string(r));
    }
}

// ---------------------------------------------------------------- GemvQ3Dot8 / GemvQ2Dot8

// The documented masks, written per column instead of per nibble: low 2 bits of the code at 4*nib + 2*(k%2), the
// third bit at 4*nib + 2*(k/16) + k%2 of the block's word 2.
uint32_t ref_sub4_code(const std::vector<uint32_t>& q, uint32_t cols, uint32_t bits, uint32_t r, uint32_t c) {
    const uint32_t nb = cols / 32, b = c / 32, k = c % 32, nib = (k % 16) / 2;
    const uint64_t base = uint64_t(r) * nb * bits + uint64_t(b) * bits;
    uint32_t code = (q[base + k / 16] >> (4 * nib + 2 * (k % 2))) & 0x3u;
    if (bits == 3) code |= ((q[base + 2] >> (4 * nib + 2 * (k / 16) + (k % 2))) & 1u) << 2;
    return code;
}

std::vector<uint32_t> pack_sub4(const std::vector<uint32_t>& codes, uint32_t rows, uint32_t cols, uint32_t bits) {
    const uint32_t nb = cols / 32;
    std::vector<uint32_t> q(size_t(rows) * nb * bits, 0);
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < cols; ++c) {
            const uint32_t b = c / 32, k = c % 32, nib = (k % 16) / 2;
            uint32_t* blk = q.data() + (size_t(r) * nb + b) * bits;
            const uint32_t code = codes[size_t(r) * cols + c];
            blk[k / 16] |= (code & 0x3u) << (4 * nib + 2 * (k % 2));
            if (bits == 3) blk[2] |= ((code >> 2) & 1u) << (4 * nib + 2 * (k / 16) + (k % 2));
        }
    return q;
}

void gemv_sub4(uint32_t bits) {
    const std::string tag = bits == 3 ? "GemvQ3Dot8" : "GemvQ2Dot8";
    const uint32_t rows = 3, cols = 128, nb = cols / 32, nm = cols / 64, top = (1u << bits) - 1u;
    std::mt19937 rng(31u + bits);
    std::uniform_int_distribution<uint32_t> dc(0, top);
    std::uniform_int_distribution<int> i4(-8, 7);
    std::vector<uint32_t> codes(size_t(rows) * cols);
    for (auto& v : codes) v = dc(rng);
    const std::vector<uint32_t> plane = pack_sub4(codes, rows, cols, bits);

    std::vector<int> acts(static_cast<size_t>(cols));
    for (auto& v : acts) v = i4(rng);
    std::vector<uint32_t> xq(size_t(nb) * 4, 0);
    std::vector<int> block_sum(nb, 0);
    for (uint32_t c = 0; c < cols; ++c) {
        xq[size_t(c) / 32 * 4 + (c % 32) / 8] |= (uint32_t(acts[c]) & 0xFu) << (4 * (c % 8));
        block_sum[c / 32] += acts[c];
    }
    // One metadata word per 64 weights; ptr3 is float2{scale, scale * raw block sum}, the convention that makes the
    // kernel's epilogue (scale_w * (x_scale * dot - zero * x_sum)) the affine dequantised dot.
    std::vector<uint32_t> dm(size_t(rows) * nm);
    std::vector<float> xs(size_t(nb) * 2);
    for (uint32_t b = 0; b < nb; ++b) {
        xs[2 * b] = 0.02f * float(1 + b);
        xs[2 * b + 1] = xs[2 * b] * float(block_sum[b]);
    }
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t g = 0; g < nm; ++g)
            dm[size_t(r) * nm + g] = uint32_t(ref_f2h(0.5f + 0.25f * float(g))) |
                                     (uint32_t(ref_f2h(0.5f + 1.0f * float(g))) << 16);

    Arena a;
    const uint64_t vq = a.put(plane), vdm = a.put(dm), vx = a.put(xq), vxs = a.put(xs);
    const uint64_t vy = a.take(size_t(rows) * sizeof(float));
    vm::VjVmOpDesc op{};
    op.opcode = bits == 3 ? vm::GemvQ3Dot8 : vm::GemvQ2Dot8;
    op.rows = rows; op.cols = cols;
    op.ptr0 = vq; op.ptr1 = vdm; op.ptr2 = vx; op.ptr3 = vxs; op.ptr4 = vy;
    std::string why;
    check(vmi::run_op(a.mem, op, &why), tag + " runs" + (why.empty() ? "" : ": " + why));
    const float* y = a.mem.ptr<float>(vy, rows);
    for (uint32_t r = 0; r < rows; ++r) {
        double ref = 0.0, l1 = 0.0;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint32_t mw = dm[size_t(r) * nm + b / 2];
            const double d = double(vmm::half_to_float(uint16_t(mw & 0xFFFFu)));
            const double z = double(vmm::half_to_float(uint16_t(mw >> 16)));
            double dot = 0.0;
            for (uint32_t j = 0; j < 32; ++j) {
                const double code = double(ref_sub4_code(plane, cols, bits, r, b * 32 + j));
                dot += (code - z) * double(acts[b * 32 + j]);
            }
            const double term = d * double(xs[2 * b]) * dot;
            ref += term;
            l1 += std::fabs(term);
        }
        check_close(y[r], float(ref), l1, tag + " row " + std::to_string(r));
    }

    vm::VjVmOpDesc odd = op;  // cols not a multiple of 64 cannot address the per-64 metadata word
    odd.cols = 96;
    odd.ptr0 = a.put(plane);
    why.clear();
    check(!vmi::run_op(a.mem, odd, &why) && why.find("multiple of 64") != std::string::npos,
          tag + " refuses cols % 64 != 0: " + why);
}

// ---------------------------------------------------------------- MoeRouterTopK

void moe_router() {
    const uint32_t rows = 3, experts = 8, k = 3;
    std::mt19937 rng(41);
    std::uniform_real_distribution<float> uf(-4.0f, 4.0f);
    std::vector<float> logits(size_t(rows) * experts), bias(experts), scale(experts);
    for (auto& v : logits) v = uf(rng);
    for (auto& v : bias) v = 0.25f * uf(rng);

    // softmax path
    {
        Arena a;
        const uint64_t vl = a.put(logits), vid = a.take(size_t(rows) * k * sizeof(uint32_t)),
                       vw = a.take(size_t(rows) * k * sizeof(float));
        vm::VjVmOpDesc op{};
        op.opcode = vm::MoeRouterTopK; op.rows = rows; op.cols = experts; op.aux0 = k;
        op.ptr0 = vl; op.ptr1 = vid; op.ptr2 = vw;
        std::string why;
        check(vmi::run_op(a.mem, op, &why), "MoeRouterTopK (softmax) runs" + (why.empty() ? "" : ": " + why));
        const uint32_t* ids = a.mem.ptr<uint32_t>(vid, size_t(rows) * k);
        const float* w = a.mem.ptr<float>(vw, size_t(rows) * k);
        for (uint32_t t = 0; t < rows; ++t) {
            const float* L = logits.data() + size_t(t) * experts;
            std::vector<uint32_t> order(experts);
            for (uint32_t e = 0; e < experts; ++e) order[e] = e;
            std::sort(order.begin(), order.end(), [L](uint32_t x, uint32_t y) {
                return L[x] != L[y] ? L[x] > L[y] : x < y;
            });
            double mx = double(L[order[0]]), denom = 0.0;
            for (uint32_t j = 0; j < k; ++j) denom += std::exp(double(L[order[j]]) - mx);
            for (uint32_t j = 0; j < k; ++j) {
                check(ids[t * k + j] == order[j],
                      "MoeRouterTopK softmax id " + std::to_string(j) + " of token " + std::to_string(t));
                const double want = std::exp(double(L[order[j]]) - mx) / denom;
                check_close(w[t * k + j], float(want), want, "MoeRouterTopK softmax weight of token " + std::to_string(t));
            }
        }
    }

    // sigmoid path: bias, per-token normalisation, expert_weights_scale in eps
    {
        Arena a;
        const uint64_t vl = a.put(logits), vb = a.put(bias), vid = a.take(size_t(rows) * k * sizeof(uint32_t)),
                       vw = a.take(size_t(rows) * k * sizeof(float));
        vm::VjVmOpDesc op{};
        op.opcode = vm::MoeRouterTopK; op.rows = rows; op.cols = experts; op.aux0 = k;
        op.flags = vm::SigmoidRouter | vm::RouterNorm;
        op.eps = 1.5f;
        op.ptr0 = vl; op.ptr1 = vid; op.ptr2 = vw; op.ptr3 = vb;
        std::string why;
        check(vmi::run_op(a.mem, op, &why), "MoeRouterTopK (sigmoid) runs" + (why.empty() ? "" : ": " + why));
        const uint32_t* ids = a.mem.ptr<uint32_t>(vid, size_t(rows) * k);
        const float* w = a.mem.ptr<float>(vw, size_t(rows) * k);
        for (uint32_t t = 0; t < rows; ++t) {
            const float* L = logits.data() + size_t(t) * experts;
            std::vector<double> p(experts), sel(experts);
            for (uint32_t e = 0; e < experts; ++e) {
                p[e] = 1.0 / (1.0 + std::exp(-double(L[e])));
                sel[e] = p[e] + double(bias[e]);
            }
            std::vector<uint32_t> order(experts);
            for (uint32_t e = 0; e < experts; ++e) order[e] = e;
            std::sort(order.begin(), order.end(), [&sel](uint32_t x, uint32_t y) {
                return sel[x] != sel[y] ? sel[x] > sel[y] : x < y;
            });
            double sum = 0.0;
            for (uint32_t j = 0; j < k; ++j) sum += p[order[j]];
            const double d = std::max(sum, 6.103515625e-5);
            for (uint32_t j = 0; j < k; ++j) {
                check(ids[t * k + j] == order[j],
                      "MoeRouterTopK sigmoid id " + std::to_string(j) + " of token " + std::to_string(t));
                const double want = p[order[j]] / d * 1.5;
                check_close(w[t * k + j], float(want), want, "MoeRouterTopK sigmoid weight of token " + std::to_string(t));
            }
        }
    }
}

// ---------------------------------------------------------------- PagedKvStore

void paged_kv_store() {
    struct Case {
        uint32_t heads, dim, v_dim;
        bool f32;
        const char* tag;
    };
    const Case cases[3] = {{4, 8, 0, false, "GQA fp16"}, {1, 16, 8, false, "two-plane fp16"}, {4, 8, 0, true, "GQA f32 input"}};
    const uint32_t pages = 3, page_tokens = 4, position = 6;
    std::mt19937 rng(51);
    std::uniform_real_distribution<float> uf(-4.0f, 4.0f);
    std::uniform_int_distribution<uint32_t> u32(0, 0x7BFFu);  // finite, non-negative fp16 bit patterns
    for (const Case& cs : cases) {
        const uint64_t k_width = uint64_t(cs.heads) * cs.dim, v_width = uint64_t(cs.heads) * (cs.v_dim ? cs.v_dim : cs.dim);
        const size_t kc_size = size_t(pages) * page_tokens * k_width, vc_size = size_t(pages) * page_tokens * v_width;
        std::vector<uint16_t> kh(k_width), vh(v_width);
        std::vector<float> kf(k_width), vf(v_width);
        for (auto& v : kh) v = uint16_t(u32(rng));
        for (auto& v : vh) v = uint16_t(u32(rng));
        for (auto& v : kf) v = uf(rng);
        for (auto& v : vf) v = uf(rng);
        std::vector<uint16_t> kc(kc_size, 0x1234u), vc(vc_size, 0x5678u);  // sentinels: untouched cells must survive
        std::vector<uint32_t> table = {2, 0, 1};

        Arena a;
        vm::KvStoreDesc s{};
        s.k = cs.f32 ? a.put(kf) : a.put(kh);
        s.v = cs.f32 ? a.put(vf) : a.put(vh);
        s.k_cache = a.put(kc);
        s.v_cache = a.put(vc);
        s.page_table = a.put(table);
        s.position = position;
        s.page_tokens = page_tokens;
        s.pages = pages;
        s.heads = cs.heads;
        s.dim = cs.dim;
        s.v_dim = cs.v_dim;
        const uint64_t vs = a.put_one(s);
        vm::VjVmOpDesc op{};
        op.opcode = vm::PagedKvStore;
        op.flags = cs.f32 ? uint32_t(vm::F32KvInput) : 0u;
        op.ptr0 = vs;
        std::string why;
        check(vmi::run_op(a.mem, op, &why), std::string("PagedKvStore ") + cs.tag + " runs" + (why.empty() ? "" : ": " + why));

        // Same geometry, computed here: logical page from the position, physical page from the table, row inside
        // the page, then the k plane at its own width and the v plane at its own (two-plane) width.
        const uint32_t physical = table[position / page_tokens];
        const uint64_t row = uint64_t(physical) * page_tokens + position % page_tokens;
        const uint64_t k_base = row * k_width, v_base = row * v_width;
        std::vector<uint16_t> kref = kc, vref = vc;
        for (uint64_t i = 0; i < k_width; ++i) kref[k_base + i] = cs.f32 ? ref_f2h(kf[i]) : kh[i];
        for (uint64_t i = 0; i < v_width; ++i) vref[v_base + i] = cs.f32 ? ref_f2h(vf[i]) : vh[i];
        const uint16_t* got_k = a.mem.ptr<uint16_t>(s.k_cache, kc_size);
        const uint16_t* got_v = a.mem.ptr<uint16_t>(s.v_cache, vc_size);
        check(std::memcmp(got_k, kref.data(), kc_size * sizeof(uint16_t)) == 0,
              std::string("PagedKvStore ") + cs.tag + " writes exactly the k plane row (k_base " + std::to_string(k_base) + ")");
        check(std::memcmp(got_v, vref.data(), vc_size * sizeof(uint16_t)) == 0,
              std::string("PagedKvStore ") + cs.tag + " writes exactly the v plane row (v_base " + std::to_string(v_base) + ")");
    }

    // A position past the mapped pages is a launch failure, not a silent skip.
    {
        Arena a;
        vm::KvStoreDesc s{};
        std::vector<uint16_t> k(4, 0), v(4, 0), kc(8, 0), vc(8, 0);
        std::vector<uint32_t> table = {0};
        s.k = a.put(k); s.v = a.put(v); s.k_cache = a.put(kc); s.v_cache = a.put(vc); s.page_table = a.put(table);
        s.position = 40; s.page_tokens = page_tokens; s.pages = 1; s.heads = 1; s.dim = 4;
        const uint64_t vs = a.put_one(s);
        vm::VjVmOpDesc op{};
        op.opcode = vm::PagedKvStore; op.ptr0 = vs;
        std::string why;
        check(!vmi::run_op(a.mem, op, &why) && why.find("outside the mapped pages") != std::string::npos,
              "PagedKvStore refuses a position past the pages: " + why);
    }
}

// ---------------------------------------------------------------- QuantizeF32

void quantize_f32() {
    const uint32_t rows = 3, cols = 70, nb = (cols + 31) / 32;  // last block holds 6 values
    std::mt19937 rng(61);
    std::uniform_real_distribution<float> uf(-3.0f, 3.0f);
    std::vector<float> x(size_t(rows) * cols);
    for (auto& v : x) v = uf(rng);
    for (uint32_t c = 0; c < cols; ++c) x[2 * size_t(cols) + c] = 0.0f;  // a zero row exercises inverse == 0

    Arena a;
    const uint64_t vx = a.put(x), vq = a.take(x.size() * sizeof(int8_t)),
                   vs = a.take(size_t(rows) * nb * sizeof(float)), vd = a.take(x.size() * sizeof(float));
    vm::VjVmOpDesc op{};
    op.opcode = vm::QuantizeF32; op.rows = rows; op.cols = cols;
    op.ptr0 = vx; op.ptr1 = vq; op.ptr2 = vs; op.ptr3 = vd;
    std::string why;
    check(vmi::run_op(a.mem, op, &why), "QuantizeF32 runs" + (why.empty() ? "" : ": " + why));
    const int8_t* q = a.mem.ptr<int8_t>(vq, x.size());
    const float* sc = a.mem.ptr<float>(vs, size_t(rows) * nb);
    const float* dq = a.mem.ptr<float>(vd, x.size());
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t b = 0; b < nb; ++b) {
            const uint32_t base = b * 32, n = std::min(32u, cols - base);
            double mx = 0.0;
            for (uint32_t j = 0; j < n; ++j) mx = std::max(mx, std::fabs(double(x[size_t(r) * cols + base + j])));
            const double scale = mx / 127.0, inv = mx > 0.0 ? 127.0 / mx : 0.0;
            check_close(sc[size_t(r) * nb + b], float(scale), 0.0,
                        "QuantizeF32 scale of row " + std::to_string(r) + " block " + std::to_string(b));
            for (uint32_t j = 0; j < n; ++j) {
                const double v = double(x[size_t(r) * cols + base + j]);
                const long qi = std::lround(std::nearbyint(v * inv));
                const int32_t want = int32_t(std::max(-127L, std::min(127L, qi)));
                const size_t i = size_t(r) * cols + base + j;
                check(q[i] == int8_t(want), "QuantizeF32 code of element " + std::to_string(i));
                check_close(dq[i], float(double(want) * scale), std::fabs(double(want) * scale),
                            "QuantizeF32 dequantized element " + std::to_string(i));
            }
        }
}

// ---------------------------------------------------------------- element-wise f32

void elementwise() {
    const uint32_t rows = 2, cols = 37;
    const size_t n = size_t(rows) * cols;
    std::mt19937 rng(71);
    std::uniform_real_distribution<float> uf(-3.0f, 3.0f);
    std::vector<float> A(n), B(n);
    for (auto& v : A) v = uf(rng);
    for (auto& v : B) v = uf(rng);

    for (uint32_t flags : {0u, uint32_t(vm::GeGluActivation)}) {
        Arena a;
        const uint64_t va = a.put(A), vb = a.put(B), vo = a.take(n * sizeof(float));
        vm::VjVmOpDesc op{};
        op.opcode = vm::ActMulF32; op.rows = rows; op.cols = cols; op.flags = flags;
        op.ptr0 = va; op.ptr1 = vb; op.ptr2 = vo;
        std::string why;
        const std::string tag = flags ? "ActMulF32 (GELU)" : "ActMulF32 (SiLU)";
        check(vmi::run_op(a.mem, op, &why), tag + " runs" + (why.empty() ? "" : ": " + why));
        const float* o = a.mem.ptr<float>(vo, n);
        for (size_t i = 0; i < n; ++i) {
            const double g = double(A[i]);
            const double act = flags ? 0.5 * g * (1.0 + std::tanh(0.7978845608 * (g + 0.044715 * g * g * g)))
                                     : g / (1.0 + std::exp(-g));
            check_close(o[i], float(act * double(B[i])), std::fabs(act * double(B[i])),
                        tag + " element " + std::to_string(i));
        }
    }

    {
        Arena a;
        const uint64_t va = a.put(A), vb = a.put(B), vo = a.take(n * sizeof(float));
        vm::VjVmOpDesc op{};
        op.opcode = vm::ResidualAddF32; op.rows = rows; op.cols = cols;
        op.ptr0 = va; op.ptr1 = vb; op.ptr2 = vo;
        std::string why;
        check(vmi::run_op(a.mem, op, &why), "ResidualAddF32 runs" + (why.empty() ? "" : ": " + why));
        const float* o = a.mem.ptr<float>(vo, n);
        for (size_t i = 0; i < n; ++i)
            check_close(o[i], A[i] + B[i], std::fabs(double(A[i]) + double(B[i])),
                        "ResidualAddF32 element " + std::to_string(i));
    }

    {
        std::vector<float> big(n);
        std::uniform_real_distribution<float> ubig(-70000.0f, 70000.0f);
        for (auto& v : big) v = ubig(rng);
        for (size_t i = 0; i < n; ++i) big[i] = i % 3 == 0 ? A[i] * 0.001f : (i % 3 == 1 ? big[i] : A[i]);
        Arena a;
        const uint64_t va = a.put(big), vo = a.take(n * sizeof(uint16_t));
        vm::VjVmOpDesc op{};
        op.opcode = vm::ConvertF32ToF16; op.rows = rows; op.cols = cols;
        op.ptr0 = va; op.ptr1 = vo;
        std::string why;
        check(vmi::run_op(a.mem, op, &why), "ConvertF32ToF16 runs" + (why.empty() ? "" : ": " + why));
        const uint16_t* h = a.mem.ptr<uint16_t>(vo, n);
        for (size_t i = 0; i < n; ++i)
            check(h[i] == ref_f2h(big[i]),
                  "ConvertF32ToF16 element " + std::to_string(i) + " is round-nearest-even");
    }
}

// ---------------------------------------------------------------- GemvF32 / MoeExpertCombine

void gemv_f32() {
    const uint32_t rows = 3, cols = 17;
    std::mt19937 rng(81);
    std::uniform_real_distribution<float> uf(-2.0f, 2.0f);
    std::vector<float> W(size_t(rows) * cols), X(cols), bias(rows);
    for (auto& v : W) v = uf(rng);
    for (auto& v : X) v = uf(rng);
    for (auto& v : bias) v = uf(rng);
    for (int with_bias = 0; with_bias < 2; ++with_bias) {
        Arena a;
        const uint64_t vw = a.put(W), vx = a.put(X), vy = a.take(rows * sizeof(float));
        vm::VjVmOpDesc op{};
        op.opcode = vm::GemvF32; op.rows = rows; op.cols = cols;
        op.ptr0 = vw; op.ptr1 = vx; op.ptr2 = vy;
        if (with_bias) op.ptr3 = a.put(bias);
        std::string why;
        check(vmi::run_op(a.mem, op, &why), "GemvF32 runs" + (why.empty() ? "" : ": " + why));
        const float* y = a.mem.ptr<float>(vy, rows);
        for (uint32_t r = 0; r < rows; ++r) {
            double ref = with_bias ? double(bias[r]) : 0.0, l1 = std::fabs(ref);
            for (uint32_t c = 0; c < cols; ++c) {
                const double t = double(W[size_t(r) * cols + c]) * double(X[c]);
                ref += t;
                l1 += std::fabs(t);
            }
            check_close(y[r], float(ref), l1, std::string("GemvF32 row ") + std::to_string(r) +
                                                (with_bias ? " with bias" : " without bias"));
        }
    }
}

void moe_expert_combine() {
    const uint32_t rows = 2, k = 3, hidden = 5;
    std::mt19937 rng(91);
    std::uniform_real_distribution<float> uf(-1.5f, 1.5f);
    std::vector<float> X(size_t(rows) * k * hidden), W(size_t(rows) * k);
    for (auto& v : X) v = uf(rng);
    for (auto& v : W) v = uf(rng);
    Arena a;
    const uint64_t vx = a.put(X), vw = a.put(W), vy = a.take(size_t(rows) * hidden * sizeof(float));
    vm::VjVmOpDesc op{};
    op.opcode = vm::MoeExpertCombine; op.rows = rows; op.cols = hidden; op.aux0 = k;
    op.ptr0 = vx; op.ptr2 = vw; op.ptr3 = vy;
    std::string why;
    check(vmi::run_op(a.mem, op, &why), "MoeExpertCombine runs" + (why.empty() ? "" : ": " + why));
    const float* y = a.mem.ptr<float>(vy, size_t(rows) * hidden);
    for (uint32_t t = 0; t < rows; ++t)
        for (uint32_t d = 0; d < hidden; ++d) {
            double ref = 0.0, l1 = 0.0;
            for (uint32_t j = 0; j < k; ++j) {
                const double t2 = double(W[size_t(t) * k + j]) * double(X[(size_t(t) * k + j) * hidden + d]);
                ref += t2;
                l1 += std::fabs(t2);
            }
            check_close(y[size_t(t) * hidden + d], float(ref), l1,
                        "MoeExpertCombine token " + std::to_string(t) + " column " + std::to_string(d));
        }
}


// ---------------------------------------------------------------- RmsF32

void rms_f32() {
    const uint32_t rows = 3, cols = 40;
    const float eps = 1e-6f;
    std::mt19937 rng(111);
    std::uniform_real_distribution<float> uf(-3.0f, 3.0f);
    std::vector<float> X(size_t(rows) * cols), W(cols);
    for (auto& v : X) v = uf(rng);
    for (auto& v : W) v = uf(rng);
    for (uint32_t c = 0; c < cols; ++c) X[size_t(cols) + c] = 0.0f;  // row 1 is all zeros: inv is 1/sqrt(eps)

    Arena a;
    const uint64_t vx = a.put(X), vw = a.put(W), vo = a.take(X.size() * sizeof(float));
    vm::VjVmOpDesc op{};
    op.opcode = vm::RmsF32; op.rows = rows; op.cols = cols; op.eps = eps;
    op.ptr0 = vx; op.ptr1 = vw; op.ptr2 = vo;
    std::string why;
    check(vmi::run_op(a.mem, op, &why), "RmsF32 runs" + (why.empty() ? "" : ": " + why));
    const float* o = a.mem.ptr<float>(vo, X.size());
    for (uint32_t r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (uint32_t c = 0; c < cols; ++c) ss += double(X[size_t(r) * cols + c]) * double(X[size_t(r) * cols + c]);
        const double inv = 1.0 / std::sqrt(ss / cols + double(eps));
        for (uint32_t c = 0; c < cols; ++c) {
            const double want = double(X[size_t(r) * cols + c]) * inv * double(W[c]);
            check_close(o[size_t(r) * cols + c], float(want), std::fabs(want),
                        "RmsF32 row " + std::to_string(r) + " column " + std::to_string(c));
        }
    }
}

// ---------------------------------------------------------------- ArResRmsQ8

void ar_res_rms_q8() {
    const uint32_t D = 70;  // three blocks, the last one six columns wide
    const uint32_t nb = (D + 31u) / 32u;
    const float eps = 1e-5f;
    std::mt19937 rng(121);
    std::uniform_real_distribution<float> uf(-2.5f, 2.5f);
    std::vector<float> X(D), R(D), G(D);
    for (auto& v : X) v = uf(rng);
    for (auto& v : R) v = uf(rng);
    for (auto& v : G) v = uf(rng);

    Arena a;
    const uint64_t vx = a.put(X), vr = a.put(R), vg = a.put(G), vq = a.take(D * sizeof(int8_t)),
                   vs = a.take(nb * sizeof(float));
    vm::VjVmOpDesc op{};
    op.opcode = vm::ArResRmsQ8; op.rows = 1; op.cols = D; op.eps = eps;
    op.ptr0 = vx; op.ptr1 = vr; op.ptr2 = vg; op.ptr3 = vq; op.ptr4 = vs;
    std::string why;
    check(vmi::run_op(a.mem, op, &why), "ArResRmsQ8 runs" + (why.empty() ? "" : ": " + why));

    // Residual add, then one RMS over the whole vector, then an independent symmetric Q8 block per 32 columns.
    std::vector<double> sum(D);
    double ss = 0.0;
    for (uint32_t i = 0; i < D; ++i) {
        sum[i] = double(X[i]) + double(R[i]);
        ss += sum[i] * sum[i];
    }
    const double inv = 1.0 / std::sqrt(ss / D + double(eps));
    const float* res = a.mem.ptr<float>(vr, D);
    for (uint32_t i = 0; i < D; ++i)
        check_close(res[i], float(sum[i]), std::fabs(sum[i]), "ArResRmsQ8 residual element " + std::to_string(i));
    const float* x_after = a.mem.ptr<float>(vx, D);
    check(x_after[0] == X[0] && x_after[D - 1] == X[D - 1], "ArResRmsQ8 leaves the x operand untouched");
    const int8_t* q = a.mem.ptr<int8_t>(vq, D);
    const float* sc = a.mem.ptr<float>(vs, nb);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t base = b * 32u, n = std::min(32u, D - base);
        std::vector<double> v(n);
        double mx = 0.0;
        for (uint32_t j = 0; j < n; ++j) {
            v[j] = sum[base + j] * inv * double(G[base + j]);
            mx = std::max(mx, std::fabs(v[j]));
        }
        const double d = mx * (1.0 / 127.0), id = mx > 0.0 ? 127.0 / mx : 0.0;
        check_close(sc[b], float(d), 0.0, "ArResRmsQ8 scale of block " + std::to_string(b));
        for (uint32_t j = 0; j < n; ++j) {
            const double rounded = std::nearbyint(v[j] * id);
            const int32_t want = int32_t(std::max(-127.0, std::min(127.0, rounded)));
            check(q[base + j] == int8_t(want),
                  "ArResRmsQ8 code of block " + std::to_string(b) + " lane " + std::to_string(j));
        }
    }
}

// ---------------------------------------------------------------- ActMulQ8

void act_mul_q8() {
    const uint32_t C = 70;
    const uint32_t nb = (C + 31u) / 32u;
    std::mt19937 rng(131);
    std::uniform_real_distribution<float> uf(-3.0f, 3.0f);
    std::vector<float> gate(C), up(C);
    for (auto& v : gate) v = uf(rng);
    for (auto& v : up) v = uf(rng);

    for (uint32_t flags : {0u, uint32_t(vm::GeGluActivation)}) {
        Arena a;
        const uint64_t vg = a.put(gate), vu = a.put(up), vq = a.take(C * sizeof(int8_t)),
                       vs = a.take(nb * sizeof(float));
        vm::VjVmOpDesc op{};
        op.opcode = vm::ActMulQ8; op.rows = 1; op.cols = C; op.flags = flags;
        op.ptr0 = vg; op.ptr1 = vu; op.ptr2 = vq; op.ptr3 = vs;
        std::string why;
        const std::string tag = flags ? "ActMulQ8 (GELU)" : "ActMulQ8 (SiLU)";
        check(vmi::run_op(a.mem, op, &why), tag + " runs" + (why.empty() ? "" : ": " + why));
        const int8_t* q = a.mem.ptr<int8_t>(vq, C);
        const float* sc = a.mem.ptr<float>(vs, nb);
        for (uint32_t b = 0; b < nb; ++b) {
            const uint32_t base = b * 32u, n = std::min(32u, C - base);
            std::vector<double> v(n);
            double mx = 0.0;
            for (uint32_t j = 0; j < n; ++j) {
                v[j] = ref_activation(double(gate[base + j]), flags) * double(up[base + j]);
                mx = std::max(mx, std::fabs(v[j]));
            }
            const double d = mx / 127.0, id = mx > 0.0 ? 127.0 / mx : 0.0;
            check_close(sc[b], float(d), 0.0, tag + " scale of block " + std::to_string(b));
            for (uint32_t j = 0; j < n; ++j) {
                const int32_t want = int32_t(std::max(-127.0, std::min(127.0, std::nearbyint(v[j] * id))));
                check(q[base + j] == int8_t(want), tag + " code of block " + std::to_string(b) + " lane " + std::to_string(j));
            }
        }
    }
}

// ---------------------------------------------------------------- QkNormRopeKv

// Reference for one head: RMS over the whole head, split-half rotation of the first rot dims, normalise the rest.
void rope_ref(const std::vector<float>& v, uint32_t h, uint32_t hd, uint32_t rot, const std::vector<float>* g,
              const std::vector<float>* invf, float theta, bool skip, float eps, std::vector<double>* out) {
    const float* vh = v.data() + size_t(h) * hd;
    double ss = 0.0;
    for (uint32_t i = 0; i < hd; ++i) ss += double(vh[i]) * double(vh[i]);
    const double inv = skip ? 1.0 : 1.0 / std::sqrt(ss / hd + double(eps));
    const auto scale = [&](uint32_t p) { return skip ? inv : inv * double((*g)[p]); };
    out->assign(hd, 0.0);
    for (uint32_t p = 0; p < rot / 2; ++p) {
        const double a = double(vh[p]) * scale(p), b = double(vh[p + rot / 2]) * scale(p + rot / 2);
        const double ang = invf ? double(theta) * double((*invf)[p])
                                : double(theta) * std::pow(10000.0, -2.0 * double(p) / double(rot));
        const double s = std::sin(ang), c = std::cos(ang);
        (*out)[p] = a * c - b * s;
        (*out)[p + rot / 2] = a * s + b * c;
    }
    for (uint32_t p = rot; p < hd; ++p) (*out)[p] = double(vh[p]) * scale(p);
}

void qk_norm_rope() {
    const uint32_t heads = 3, hd = 16;
    const float eps = 1e-6f, theta = 7.0f;
    std::mt19937 rng(141);
    std::uniform_real_distribution<float> uf(-2.0f, 2.0f);
    std::vector<float> V(size_t(heads) * hd), G(hd);
    for (auto& v : V) v = uf(rng);
    for (auto& v : G) v = uf(rng);
    std::vector<float> invf(4);
    for (uint32_t j = 0; j < 4; ++j) invf[j] = float(1.0 / std::pow(500000.0, 2.0 * j / 8.0));

    struct Case {
        uint32_t rot;
        bool table, skip, in_place;
        const char* tag;
    };
    const Case cases[4] = {{hd, false, false, true, "full rotary in place"},
                           {8, true, false, false, "partial rotary with an inverse-frequency table"},
                           {hd, false, true, true, "SkipRms (RoPE only)"},
                           {8, false, false, true, "partial rotary on the base-10000 path"}};
    for (const Case& cs : cases) {
        Arena a;
        const uint64_t vv = a.put(V), vg = a.put(G);
        const uint64_t vo = cs.in_place ? 0 : a.take(V.size() * sizeof(float));
        const uint64_t vt = cs.table ? a.put(invf) : 0;
        vm::VjVmOpDesc op{};
        op.opcode = vm::QkNormRopeKv; op.rows = heads; op.cols = hd; op.eps = eps;
        op.flags = cs.skip ? uint32_t(vm::SkipRms) : 0u;
        op.aux0 = uint32_t(theta);
        op.ptr0 = vv; op.ptr1 = cs.skip ? 0 : vg; op.ptr2 = vo; op.ptr3 = vt; op.ptr4 = cs.rot;
        std::string why;
        check(vmi::run_op(a.mem, op, &why), std::string("QkNormRopeKv ") + cs.tag + " runs" + (why.empty() ? "" : ": " + why));
        const float* got = a.mem.ptr<float>(cs.in_place ? vv : vo, V.size());
        for (uint32_t h = 0; h < heads; ++h) {
            std::vector<double> want;
            rope_ref(V, h, hd, cs.rot, &G, cs.table ? &invf : nullptr, theta, cs.skip, eps, &want);
            for (uint32_t p = 0; p < hd; ++p)
                check_close(got[size_t(h) * hd + p], float(want[p]), std::fabs(want[p]),
                            std::string("QkNormRopeKv ") + cs.tag + " head " + std::to_string(h) + " element " +
                                std::to_string(p));
        }
        if (cs.in_place)  // in-place means ptr0 itself carries the result
            check(a.mem.ptr<float>(vv, V.size()) == got, "QkNormRopeKv " + std::string(cs.tag) + " writes through ptr0");
    }

    // The split-half rotation is a complex multiply: (a + i b)(c + i s).
    {
        std::vector<double> want;
        rope_ref(V, 0, hd, hd, &G, nullptr, theta, false, eps, &want);
        double ss = 0.0;
        for (uint32_t i = 0; i < hd; ++i) ss += double(V[i]) * double(V[i]);
        const double inv = 1.0 / std::sqrt(ss / hd + double(eps));
        const std::complex<double> z = std::complex<double>(double(V[0]) * inv * double(G[0]),
                                                           double(V[hd / 2]) * inv * double(G[hd / 2])) *
                                       std::polar(1.0, double(theta) * std::pow(10000.0, 0.0));
        check_close(float(want[0]), float(z.real()), std::fabs(z.real()), "QkNormRopeKv pair 0 real part is a*c - b*s");
        check_close(float(want[hd / 2]), float(z.imag()), std::fabs(z.imag()),
                    "QkNormRopeKv pair 0 imaginary part is a*s + b*c");
    }

    {  // an odd rotary width cannot be split in half, so the op is refused rather than half-applied
        Arena a;
        const uint64_t vv = a.put(V), vg = a.put(G);
        vm::VjVmOpDesc op{};
        op.opcode = vm::QkNormRopeKv; op.rows = heads; op.cols = hd; op.eps = eps;
        op.ptr0 = vv; op.ptr1 = vg; op.ptr4 = 7;
        std::string why;
        const bool ok = vmi::run_op(a.mem, op, &why);
        check(!ok && why.find("rotary") != std::string::npos, "QkNormRopeKv refuses an odd rotary width: " + why);
    }
}

// ---------------------------------------------------------------- GatedNorm

void gated_norm() {
    const uint32_t rows = 2, cols = 40;
    const float eps = 1e-6f;
    std::mt19937 rng(151);
    std::uniform_real_distribution<float> uf(-2.5f, 2.5f);
    std::vector<float> X(size_t(rows) * cols), W(cols), Z(size_t(rows) * cols);
    for (auto& v : X) v = uf(rng);
    for (auto& v : W) v = uf(rng);
    for (auto& v : Z) v = uf(rng);

    struct Case {
        uint32_t flags;
        const char* tag;
    };
    const Case cases[3] = {{0u, "sigmoid gate"},
                           {uint32_t(vm::SiluGate), "silu gate"},
                           {uint32_t(vm::GateOnly), "GateOnly"}};
    for (const Case& cs : cases) {
        Arena a;
        const uint64_t vx = a.put(X), vw = a.put(W), vz = a.put(Z), vo = a.take(X.size() * sizeof(float));
        vm::VjVmOpDesc op{};
        op.opcode = vm::GatedNorm; op.rows = rows; op.cols = cols; op.flags = cs.flags; op.eps = eps;
        op.ptr0 = vx; op.ptr1 = vw; op.ptr2 = vz; op.ptr3 = vo;
        std::string why;
        check(vmi::run_op(a.mem, op, &why), std::string("GatedNorm ") + cs.tag + " runs" + (why.empty() ? "" : ": " + why));
        const float* o = a.mem.ptr<float>(vo, X.size());
        for (uint32_t r = 0; r < rows; ++r) {
            double ss = 0.0;
            for (uint32_t c = 0; c < cols; ++c) ss += double(X[size_t(r) * cols + c]) * double(X[size_t(r) * cols + c]);
            const double inv = 1.0 / std::sqrt(ss / cols + double(eps));
            for (uint32_t c = 0; c < cols; ++c) {
                const size_t i = size_t(r) * cols + c;
                const double z = double(Z[i]);
                const double act = cs.flags & vm::SiluGate ? z / (1.0 + std::exp(-z)) : 1.0 / (1.0 + std::exp(-z));
                const double want = cs.flags & vm::GateOnly ? double(X[i]) * act
                                                           : double(X[i]) * inv * double(W[c]) * act;
                check_close(o[i], float(want), std::fabs(want),
                            std::string("GatedNorm ") + cs.tag + " element " + std::to_string(i));
            }
        }
    }
}

// ---------------------------------------------------------------- FlashDecodeGqa

void flash_decode_gqa() {
    struct Case {
        uint32_t page_tokens, context, q_heads, kv_heads, head_dim;
        bool sinks, window;
        const char* tag;
    };
    const Case cases[4] = {{4, 10, 4, 2, 8, false, false, "dense GQA"},
                           {4, 10, 4, 2, 8, true, false, "attention sinks"},
                           {4, 10, 4, 2, 8, false, true, "sliding window"},
                           {2, 10, 2, 1, 72, false, false, "two accumulator groups"}};
    const uint32_t pages = 5;  // enough pages for the 2-token-page case to cover every token
    const uint32_t table[5] = {3, 1, 0, 4, 2};  // shuffled, so a run that ignores the table cannot pass
    const uint32_t window = 4;
    std::mt19937 rng(161);
    std::uniform_real_distribution<float> uf(-2.0f, 2.0f);

    for (const Case& cs : cases) {
        const uint32_t hd = cs.head_dim, group = cs.q_heads / cs.kv_heads;
        const uint64_t row_words = uint64_t(cs.kv_heads) * hd;
        const size_t cache_words = size_t(pages) * cs.page_tokens * row_words;
        std::vector<uint16_t> kc(cache_words), vc(cache_words);
        for (auto& v : kc) v = ref_f2h(uf(rng));
        for (auto& v : vc) v = ref_f2h(uf(rng));
        std::vector<float> Q(size_t(cs.q_heads) * hd);
        for (auto& v : Q) v = uf(rng);
        std::vector<float> sinks(cs.q_heads);
        for (auto& v : sinks) v = uf(rng) * 2.0f;

        Arena a;
        vm::VjVmFlashDesc f{};
        f.q = a.put(Q);
        f.k_cache = a.put(kc);
        f.v_cache = a.put(vc);
        f.lse = a.take(size_t(cs.q_heads) * sizeof(float));
        f.out = a.take(size_t(cs.q_heads) * hd * sizeof(float));
        f.q_heads = cs.q_heads;
        f.kv_heads = cs.kv_heads;
        f.head_dim = hd;
        f.page_tokens = cs.page_tokens;
        f.context_tokens = cs.context;
        f.page_count = pages;
        f.gqa_group = 0;  // derived as q_heads/kv_heads
        f.page_table = a.put(std::vector<uint32_t>(table, table + pages));
        f.scale = float(1.0 / std::sqrt(double(hd)));

        vm::AttnMaskDesc mk{};
        uint64_t mask_va = 0;
        if (cs.sinks || cs.window) {
            mk.sinks = cs.sinks ? a.put(sinks) : 0;
            mk.sel = 0;
            mk.window = cs.window ? window : 0u;
            mk.ratio = 0;
            mask_va = a.put_one(mk);
        }
        const uint64_t vf = a.put_one(f);
        vm::VjVmOpDesc op{};
        op.opcode = vm::FlashDecodeGqa;
        op.ptr0 = vf;
        op.ptr1 = mask_va;
        std::string why;
        check(vmi::run_op(a.mem, op, &why), std::string("FlashDecodeGqa ") + cs.tag + " runs" + (why.empty() ? "" : ": " + why));

        const float* out = a.mem.ptr<float>(f.out, size_t(cs.q_heads) * hd);
        const float* lse = a.mem.ptr<float>(f.lse, cs.q_heads);
        const uint32_t start = window && cs.window ? (cs.context <= window ? 0u : cs.context - window) : 0u;
        for (uint32_t h = 0; h < cs.q_heads; ++h) {
            const uint32_t kh = h / group;
            std::vector<double> d;
            std::vector<uint64_t> base;
            for (uint32_t t = start; t < cs.context; ++t) {
                const uint32_t p = t / cs.page_tokens, pt = t % cs.page_tokens;
                if (p >= pages) break;  // the kernel stops at the last mapped page
                const uint64_t b = (uint64_t(table[p]) * cs.page_tokens + pt) * row_words + uint64_t(kh) * hd;
                double dot = 0.0;
                for (uint32_t i = 0; i < hd; ++i) dot += double(Q[size_t(h) * hd + i]) * ref_h2f(kc[b + i]);
                d.push_back(dot * double(f.scale));
                base.push_back(b);
            }
            double M = cs.sinks ? double(sinks[h]) : -INFINITY;
            for (double x : d) M = std::max(M, x);
            double denom = cs.sinks ? std::exp(double(sinks[h]) - M) : 0.0;
            for (double x : d) denom += std::exp(x - M);
            for (uint32_t i = 0; i < hd; ++i) {
                double num = 0.0;
                for (size_t t = 0; t < d.size(); ++t) num += std::exp(d[t] - M) * ref_h2f(vc[base[t] + i]);
                const double want = denom > 0.0 ? num / denom : 0.0;
                check_close(out[size_t(h) * hd + i], float(want), std::fabs(want),
                            std::string("FlashDecodeGqa ") + cs.tag + " head " + std::to_string(h) + " element " +
                                std::to_string(i));
            }
            if (denom > 0.0)
                check_close(lse[h], float(M + std::log(denom)), std::fabs(M + std::log(denom)),
                            std::string("FlashDecodeGqa ") + cs.tag + " head " + std::to_string(h) + " lse");
            else
                check(std::isinf(lse[h]) && lse[h] < 0.0f,
                      std::string("FlashDecodeGqa ") + cs.tag + " empty context gives lse = -inf");
        }
    }

    // An empty context with sinks keeps the denominator at 1, so the result is zero rather than a divide by zero.
    {
        Arena a;
        const uint32_t hd = 8;
        std::vector<float> Q(8, 0.5f), sink = {2.0f};
        vm::VjVmFlashDesc f{};
        f.q = a.put(Q);
        f.out = a.take(8 * sizeof(float));
        f.lse = a.take(sizeof(float));
        f.q_heads = 1; f.kv_heads = 1; f.head_dim = hd; f.page_tokens = 4;
        f.context_tokens = 0; f.page_count = 1; f.gqa_group = 0;
        f.page_table = a.put(std::vector<uint32_t>(1, 0));
        f.scale = 0.5f;
        vm::AttnMaskDesc mk{};
        mk.sinks = a.put(sink);
        const uint64_t vf = a.put_one(f), vm2 = a.put_one(mk);
        vm::VjVmOpDesc op{};
        op.opcode = vm::FlashDecodeGqa; op.ptr0 = vf; op.ptr1 = vm2;
        std::string why;
        check(vmi::run_op(a.mem, op, &why), "FlashDecodeGqa runs with an empty context" + (why.empty() ? "" : ": " + why));
        const float* out = a.mem.ptr<float>(f.out, 8);
        check(out[0] == 0.0f && out[7] == 0.0f, "FlashDecodeGqa empty context writes zeros");
        check_close(a.mem.ptr<float>(f.lse, 1)[0], 2.0f, 2.0, "FlashDecodeGqa empty context keeps lse = sink logit");
    }

    // Refusals: shapes the kernel's geometry check rejects, and the sparse indexer bitmap it does support.
    {
        const auto refused = [](uint32_t q_heads, uint32_t kv_heads, uint32_t group, uint64_t sel, const char* want) {
            Arena a;
            std::vector<float> Q(size_t(q_heads) * 8, 0.25f);
            vm::VjVmFlashDesc f{};
            f.q = a.put(Q);
            f.out = a.take(Q.size() * sizeof(float));
            f.q_heads = q_heads; f.kv_heads = kv_heads; f.head_dim = 8; f.page_tokens = 4;
            f.context_tokens = 0; f.page_count = 1; f.gqa_group = group;
            f.page_table = a.put(std::vector<uint32_t>(1, 0));
            f.scale = 0.5f;
            vm::VjVmOpDesc op{};
            op.opcode = vm::FlashDecodeGqa; op.ptr0 = a.put_one(f);
            if (sel) {
                vm::AttnMaskDesc mk{};
                mk.sel = a.put(std::vector<uint32_t>(1, sel));
                op.ptr1 = a.put_one(mk);
            }
            std::string why;
            const bool ok = vmi::run_op(a.mem, op, &why);
            check(!ok && why.find(want) != std::string::npos, std::string("FlashDecodeGqa refuses ") + want + ": " + why);
        };
        refused(4, 1, 3, 0, "gqa_group");  // head 3 would need KV head 1 of 1 (the kernel's rule; 4/2/3 is a legal TP slice)
        refused(4, 8, 0, 0, "geometry");
        refused(4, 2, 0, 0xFFFFFFFFu, "sel");
    }
}

// ---------------------------------------------------------------- GridBarrier and unsupported()

void barriers_and_unsupported() {
    Arena a;
    std::vector<float> g = {1.0f, -2.0f, 0.5f}, u = {0.5f, 0.25f, 2.0f};
    const uint64_t vg = a.put(g), vu = a.put(u), vo = a.take(g.size() * sizeof(float));
    const uint64_t scratch = a.take(64);

    vm::VjVmOpDesc bar{};  // aux0 carries the barrier's sense value on the device; the host ignores both forms
    bar.opcode = vm::GridBarrier;
    bar.aux0 = 1;
    vm::VjVmOpDesc act{};
    act.opcode = vm::ActMulF32; act.rows = 1; act.cols = 3;
    act.ptr0 = vg; act.ptr1 = vu; act.ptr2 = vo;
    vm::VjVmOpDesc bar2{};
    bar2.opcode = vm::GridBarrier; bar2.ptr0 = scratch; bar2.aux0 = 2;

    std::string why;
    check(vmi::run_program(a.mem, {bar, act, bar2}, &why),
          "a program with GridBarrier steps runs straight through" + (why.empty() ? "" : ": " + why));
    const float* out = a.mem.ptr<float>(vo, 3);
    for (uint32_t i = 0; i < 3; ++i) {
        const double want = double(vmm::silu(g[i])) * double(u[i]);
        check_close(out[i], float(want), std::fabs(want), "GridBarrier left the following op intact at " + std::to_string(i));
    }
    check(vmi::unsupported({bar, act, bar2}).empty(), "unsupported() is empty for a replayable program");
    check(vmi::unsupported({}).empty(), "unsupported() is empty for an empty program");

    vm::VjVmOpDesc absorb{};
    absorb.opcode = vm::MoeGateUpF32;
    vm::VjVmOpDesc latent{};
    latent.opcode = vm::ArTile;
    const std::vector<std::string> missing = vmi::unsupported({act, absorb, latent, absorb});
    check(missing.size() == 2 && missing[0] == "MoeGateUpF32" && missing[1] == "ArTile",
          "unsupported() lists each missing opcode once, in program order");

    vm::VjVmOpDesc unknown{};
    unknown.opcode = 99;
    const std::vector<std::string> odd = vmi::unsupported({unknown});
    check(odd.size() == 1 && odd[0].find("99") != std::string::npos, "unsupported() labels an unknown opcode id");
}


// Producer side of the sub-4-bit contract: ActMulQ8 with Flag::Sub4Activation must write codes a GemvQ3Dot8 /
// GemvQ2Dot8 consumes directly -- signed int4 two per byte (low nibble first) plus the float2
// {scale, scale * sum(codes)} pair per 32 columns -- so no repack op is needed before the GEMV.
void producer_sub4_activation() {
    const uint32_t C = 96, nb = (C + 31) / 32;
    std::mt19937 rng(61);
    std::uniform_real_distribution<float> uf(-3.0f, 3.0f);
    std::vector<float> gate(C), up(C);
    for (auto& v : gate) v = uf(rng);
    for (auto& v : up) v = uf(rng);

    Arena a;
    const uint64_t vg = a.put(gate), vu = a.put(up);
    const uint64_t vq = a.take(size_t(C) / 2);
    const uint64_t vs = a.take(size_t(nb) * 2 * sizeof(float));
    vm::VjVmOpDesc op{};
    op.opcode = vm::ActMulQ8; op.flags = vm::Sub4Activation; op.cols = C;
    op.ptr0 = vg; op.ptr1 = vu; op.ptr2 = vq; op.ptr3 = vs;
    std::string why;
    check(vmi::run_op(a.mem, op, &why), "ActMulQ8 with Sub4Activation runs" + (why.empty() ? "" : ": " + why));

    const int8_t* q = a.mem.ptr<int8_t>(vq, size_t(C) / 2);
    const float* sc = a.mem.ptr<float>(vs, size_t(nb) * 2);
    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t base = b * 32u, n = std::min(32u, C - base);
        double want[32];
        double mx = 0.0;
        for (uint32_t j = 0; j < n; ++j) {
            want[j] = ref_activation(double(gate[base + j]), op.flags) * double(up[base + j]);
            mx = std::max(mx, std::fabs(want[j]));
        }
        const double inv = mx > 0.0 ? 7.0 / mx : 0.0;
        int sum = 0;
        for (uint32_t j = 0; j < n; ++j) {
            const int code = int(std::max(-8.0, std::min(7.0, std::nearbyint(want[j] * inv))));
            sum += code;
            const int got = s4(int32_t((q[base / 2u + j / 2u] >> (4u * (j & 1u))) & 0xFu));
            check(got == code, "Sub4Activation code b" + std::to_string(b) + " c" + std::to_string(j) +
                                   " = " + std::to_string(code) + " (got " + std::to_string(got) + ")");
        }
        check(std::fabs(sc[2 * b] - float(mx / 7.0)) <= 1e-6f * std::max(1.0f, float(mx)),
              "Sub4Activation scale b" + std::to_string(b) + " is max/7");
        check_close(sc[2 * b + 1], sc[2 * b] * float(sum), std::fabs(double(sc[2 * b] * float(sum))),
                    "Sub4Activation pair b" + std::to_string(b) + " second lane = scale * code sum");
    }
}

// ---------------------------------------------------------------- routed experts (Flag::ExpertIndexed)

// A routed-expert tensor is uploaded plane by plane: plane p of expert e starts at base + e * stride. The
// interpreter expert mode must reproduce, for each selection j, exactly the plain GEMV over slab ids[j]:
// gate/up write y[j * rows + r] against one shared activation, down reads slice j and its own scales.
void gemv_experts_q8() {
    const uint32_t rows = 3, cols = 64, ns = (cols + 31) / 32, E = 5, k = 3;
    const uint32_t ids_host[k] = {3, 0, 4};
    std::mt19937 rng(41);
    std::uniform_int_distribution<int> i8(-127, 127);
    std::vector<int8_t> W(size_t(E) * rows * cols);
    for (auto& v : W) v = int8_t(i8(rng));
    std::vector<uint16_t> Wd(size_t(E) * rows * ns);
    for (size_t i = 0; i < Wd.size(); ++i) Wd[i] = ref_f2h(0.003f * float(1 + i % 9));
    std::vector<int8_t> X(cols);
    for (auto& v : X) v = int8_t(i8(rng));
    std::vector<float> Xd(ns);
    for (uint32_t b = 0; b < ns; ++b) Xd[b] = 0.02f * float(1 + b);

    const uint64_t w_stride = uint64_t(rows) * cols, s_stride = uint64_t(rows) * ns * sizeof(uint16_t);
    Arena a;
    const uint64_t vw = a.put(W), vwd = a.put(Wd), vx = a.put(X), vxd = a.put(Xd);
    const uint64_t vids = a.put(std::vector<uint32_t>(ids_host, ids_host + k));
    vm::VjExpertGemvDesc d{};
    d.ids = vids; d.x_scales = vxd; d.w_stride = w_stride; d.s_stride = s_stride; d.k = k; d.experts = E;
    const uint64_t vd = a.put_one(d);
    const uint64_t vy = a.take(size_t(k) * rows * sizeof(float));

    vm::VjVmOpDesc op{};
    op.opcode = vm::GemvQ8Dp4a; op.flags = vm::ExpertIndexed; op.rows = rows; op.cols = cols;
    op.ptr0 = vw; op.ptr1 = vwd; op.ptr2 = vx; op.ptr3 = vd; op.ptr4 = vy;
    std::string why;
    check(vmi::run_op(a.mem, op, &why), "ExpertIndexed GemvQ8Dp4a runs" + (why.empty() ? "" : ": " + why));

    // The same plane, once per expert, through the plain GEMV: identical arithmetic, so identical values.
    const float* y = a.mem.ptr<float>(vy, size_t(k) * rows);
    for (uint32_t j = 0; j < k; ++j) {
        const uint64_t vy1 = a.take(size_t(rows) * sizeof(float));
        vm::VjVmOpDesc one = op;
        one.flags = 0;
        one.ptr0 = vw + uint64_t(ids_host[j]) * w_stride;
        one.ptr1 = vwd + uint64_t(ids_host[j]) * s_stride;
        one.ptr3 = vxd;
        one.ptr4 = vy1;
        why.clear();
        check(vmi::run_op(a.mem, one, &why), "plain GemvQ8Dp4a on slab " + std::to_string(ids_host[j]) + " runs");
        const float* ref = a.mem.ptr<float>(vy1, rows);
        for (uint32_t rr = 0; rr < rows; ++rr)
            check_close(y[j * rows + rr], ref[rr], 0.0,
                        "expert y[" + std::to_string(j) + "*rows+" + std::to_string(rr) +
                            "] equals the plain GEMV on slab " + std::to_string(ids_host[j]));
    }

    // Down projection: each expert has its own activation slice and its own per-32 scales.
    std::vector<int8_t> Xs(size_t(k) * cols);
    for (auto& v : Xs) v = int8_t(i8(rng));
    std::vector<float> Xds(size_t(k) * ns);
    for (size_t i = 0; i < Xds.size(); ++i) Xds[i] = 0.01f * float(1 + i % 5);
    const uint64_t vxs = a.put(Xs), vxds = a.put(Xds);
    vm::VjExpertGemvDesc sdesc = d;
    sdesc.x_scales = vxds;
    const uint64_t vsd = a.put_one(sdesc);
    const uint64_t vys = a.take(size_t(k) * rows * sizeof(float));
    op.flags = vm::ExpertIndexed | vm::ExpertSplitAct;
    op.ptr2 = vxs; op.ptr3 = vsd; op.ptr4 = vys;
    why.clear();
    check(vmi::run_op(a.mem, op, &why), "ExpertIndexed|ExpertSplitAct GemvQ8Dp4a runs" +
                                            (why.empty() ? "" : ": " + why));
    const float* ys = a.mem.ptr<float>(vys, size_t(k) * rows);
    for (uint32_t j = 0; j < k; ++j) {
        const uint64_t vy1 = a.take(size_t(rows) * sizeof(float));
        vm::VjVmOpDesc one = op;
        one.flags = 0;
        one.ptr0 = vw + uint64_t(ids_host[j]) * w_stride;
        one.ptr1 = vwd + uint64_t(ids_host[j]) * s_stride;
        one.ptr2 = vxs + uint64_t(j) * cols;
        one.ptr3 = vxds + uint64_t(j) * ns * sizeof(float);
        one.ptr4 = vy1;
        check(vmi::run_op(a.mem, one, &why), "plain down GemvQ8Dp4a on slice " + std::to_string(j) + " runs");
        const float* ref = a.mem.ptr<float>(vy1, rows);
        for (uint32_t rr = 0; rr < rows; ++rr)
            check_close(ys[j * rows + rr], ref[rr], 0.0,
                        "split-activation y[" + std::to_string(j) + "] equals the plain GEMV on slice " +
                            std::to_string(j));
    }

    // An id past the tensor, a zero stride and k == 0 are descriptor bugs, not silent reads of a neighbour.
    std::vector<uint32_t> bad_ids = {0, 7, 1};
    vm::VjExpertGemvDesc bad = d;
    bad.ids = a.put(bad_ids);
    op.flags = vm::ExpertIndexed; op.ptr0 = vw; op.ptr2 = vx; op.ptr3 = a.put_one(bad);
    op.ptr4 = a.take(size_t(k) * rows * sizeof(float));
    why.clear();
    check(!vmi::run_op(a.mem, op, &why) && why.find("out of range") != std::string::npos,
          "an id past the expert count is refused: " + why);
    vm::VjExpertGemvDesc no_stride = d;
    no_stride.w_stride = 0;
    op.ptr3 = a.put_one(no_stride);
    why.clear();
    check(!vmi::run_op(a.mem, op, &why) && why.find("strides") != std::string::npos,
          "a zero per-expert stride is refused: " + why);
    vm::VjExpertGemvDesc no_k = d;
    no_k.k = 0;
    op.ptr3 = a.put_one(no_k);
    why.clear();
    check(!vmi::run_op(a.mem, op, &why) && why.find("non-zero k") != std::string::npos,
          "k == 0 is refused: " + why);
}

// The same contract for the other routable formats: Q4Dot8 (packed Q4 activations), Q4A8 (int8 activations) and
// the sub-4-bit pair, each against the plain GEMV over one selected slab.
void gemv_experts_q4_and_sub4() {
    const uint32_t cols = 64, rows = 2, ns = (cols + 31) / 32, E = 4, k = 2;
    const uint32_t ids_host[k] = {2, 0};
    std::mt19937 rng(51);
    std::uniform_int_distribution<int> i4(-8, 7);
    const uint32_t wrow = cols / 8;
    std::vector<int> codes(size_t(E) * rows * cols);
    for (auto& v : codes) v = i4(rng);
    std::vector<uint32_t> W(size_t(E) * rows * wrow, 0);
    for (uint32_t e = 0; e < E; ++e)
        for (uint32_t rr = 0; rr < rows; ++rr)
            for (uint32_t c = 0; c < cols; ++c)
                W[(size_t(e) * rows + rr) * wrow + c / 8] |=
                    (uint32_t(codes[(size_t(e) * rows + rr) * cols + c]) & 0xFu) << (4 * (c % 8));

    std::vector<uint16_t> Wd(size_t(E) * rows * ns);
    for (size_t i = 0; i < Wd.size(); ++i) Wd[i] = ref_f2h(0.005f * float(1 + i % 6));
    std::vector<int> acts(cols);
    for (auto& v : acts) v = i4(rng);
    std::vector<uint32_t> xq(size_t(ns) * 4, 0);
    for (uint32_t c = 0; c < cols; ++c)
        xq[size_t(c) / 32 * 4 + (c % 32) / 8] |= (uint32_t(acts[c]) & 0xFu) << (4 * (c % 8));
    std::vector<int8_t> xa(cols);
    for (auto& v : xa) v = int8_t(i4(rng));
    std::vector<float> xd(ns);
    for (uint32_t b = 0; b < ns; ++b) xd[b] = 0.04f * float(1 + b);

    const uint64_t w_stride = uint64_t(rows) * wrow * sizeof(uint32_t);
    const uint64_t s_stride = uint64_t(rows) * ns * sizeof(uint16_t);
    Arena a;
    const uint64_t vw = a.put(W), vwd = a.put(Wd), vxq = a.put(xq), vxa = a.put(xa), vxd = a.put(xd);
    const uint64_t vids = a.put(std::vector<uint32_t>(ids_host, ids_host + k));
    vm::VjExpertGemvDesc d{};
    d.ids = vids; d.x_scales = vxd; d.w_stride = w_stride; d.s_stride = s_stride; d.k = k; d.experts = E;
    const uint64_t vd = a.put_one(d);

    for (int pass = 0; pass < 2; ++pass) {
        const bool act4 = pass == 0;
        const std::string tag = act4 ? "GemvQ4Dot8" : "GemvQ4A8";
        vm::VjVmOpDesc op{};
        op.opcode = act4 ? vm::GemvQ4Dot8 : vm::GemvQ4A8;
        op.flags = vm::ExpertIndexed;
        op.rows = rows; op.cols = cols;
        op.ptr0 = vw; op.ptr1 = vwd; op.ptr2 = act4 ? vxq : vxa; op.ptr3 = vd;
        op.ptr4 = a.take(size_t(k) * rows * sizeof(float));
        std::string why;
        check(vmi::run_op(a.mem, op, &why), "ExpertIndexed " + tag + " runs" + (why.empty() ? "" : ": " + why));
        const float* y = a.mem.ptr<float>(op.ptr4, size_t(k) * rows);
        for (uint32_t j = 0; j < k; ++j) {
            const uint64_t vy1 = a.take(size_t(rows) * sizeof(float));
            vm::VjVmOpDesc one = op;
            one.flags = 0;
            one.ptr0 = vw + uint64_t(ids_host[j]) * w_stride;
            one.ptr1 = vwd + uint64_t(ids_host[j]) * s_stride;
            one.ptr3 = vxd;
            one.ptr4 = vy1;
            check(vmi::run_op(a.mem, one, &why),
                  "plain " + tag + " on slab " + std::to_string(ids_host[j]) + " runs");
            const float* ref = a.mem.ptr<float>(vy1, rows);
            for (uint32_t rr = 0; rr < rows; ++rr)
                check_close(y[j * rows + rr], ref[rr], 0.0,
                            tag + " y[" + std::to_string(j) + "] equals slab " + std::to_string(ids_host[j]));
        }
    }

    // Sub-4-bit: 128 columns, because ptr1 is one metadata word per 64 weights.
    for (int pass = 0; pass < 2; ++pass) {
        const uint32_t bits = pass == 0 ? 3u : 2u;
        const std::string tag = bits == 3 ? "GemvQ3Dot8" : "GemvQ2Dot8";
        const uint32_t c128 = 128, nb = c128 / 32, nm = c128 / 64, top = (1u << bits) - 1u;
        std::uniform_int_distribution<uint32_t> dc(0, top);
        std::vector<uint32_t> scodes(size_t(E) * rows * c128);
        for (auto& v : scodes) v = dc(rng);
        std::vector<uint32_t> plane(size_t(E) * rows * nb * bits, 0);
        for (uint32_t e = 0; e < E; ++e)
            for (uint32_t rr = 0; rr < rows; ++rr)
                for (uint32_t c = 0; c < c128; ++c) {
                    const uint32_t b = c / 32, kk = c % 32, nib = (kk % 16) / 2;
                    uint32_t* blk = plane.data() + ((size_t(e) * rows + rr) * nb + b) * bits;
                    const uint32_t code = scodes[(size_t(e) * rows + rr) * c128 + c];
                    blk[kk / 16] |= (code & 0x3u) << (4 * nib + 2 * (kk % 2));
                    if (bits == 3) blk[2] |= ((code >> 2) & 1u) << (4 * nib + 2 * (kk / 16) + (kk % 2));
                }
        std::vector<uint32_t> dm(size_t(E) * rows * nm);
        for (uint32_t e = 0; e < E; ++e)
            for (uint32_t rr = 0; rr < rows; ++rr)
                for (uint32_t g = 0; g < nm; ++g)
                    dm[(size_t(e) * rows + rr) * nm + g] = uint32_t(ref_f2h(0.4f + 0.2f * float(g))) |
                                                           (uint32_t(ref_f2h(0.3f + 0.5f * float(g))) << 16);
        std::vector<int> sacts(c128);
        for (auto& v : sacts) v = i4(rng);
        std::vector<uint32_t> sxq(size_t(nb) * 4, 0);
        std::vector<int> bsum(nb, 0);
        for (uint32_t c = 0; c < c128; ++c) {
            sxq[size_t(c) / 32 * 4 + (c % 32) / 8] |= (uint32_t(sacts[c]) & 0xFu) << (4 * (c % 8));
            bsum[c / 32] += sacts[c];
        }
        std::vector<float> sxs(size_t(nb) * 2);
        for (uint32_t b = 0; b < nb; ++b) {
            sxs[2 * b] = 0.03f * float(1 + b);
            sxs[2 * b + 1] = sxs[2 * b] * float(bsum[b]);
        }
        const uint64_t pw = uint64_t(rows) * nb * bits * sizeof(uint32_t);
        const uint64_t pm = uint64_t(rows) * nm * sizeof(uint32_t);
        const uint64_t vp = a.put(plane), vdm = a.put(dm), vsx = a.put(sxq), vsxs = a.put(sxs);
        vm::VjExpertGemvDesc sd{};
        sd.ids = vids; sd.x_scales = vsxs; sd.w_stride = pw; sd.s_stride = pm; sd.k = k; sd.experts = E;
        vm::VjVmOpDesc op{};
        op.opcode = bits == 3 ? vm::GemvQ3Dot8 : vm::GemvQ2Dot8;
        op.flags = vm::ExpertIndexed;
        op.rows = rows; op.cols = c128;
        op.ptr0 = vp; op.ptr1 = vdm; op.ptr2 = vsx; op.ptr3 = a.put_one(sd);
        op.ptr4 = a.take(size_t(k) * rows * sizeof(float));
        std::string why;
        check(vmi::run_op(a.mem, op, &why), "ExpertIndexed " + tag + " runs" + (why.empty() ? "" : ": " + why));
        const float* y = a.mem.ptr<float>(op.ptr4, size_t(k) * rows);
        for (uint32_t j = 0; j < k; ++j) {
            const uint64_t vy1 = a.take(size_t(rows) * sizeof(float));
            vm::VjVmOpDesc one = op;
            one.flags = 0;
            one.ptr0 = vp + uint64_t(ids_host[j]) * pw;
            one.ptr1 = vdm + uint64_t(ids_host[j]) * pm;
            one.ptr3 = vsxs;
            one.ptr4 = vy1;
            check(vmi::run_op(a.mem, one, &why),
                  "plain " + tag + " on slab " + std::to_string(ids_host[j]) + " runs");
            const float* ref = a.mem.ptr<float>(vy1, rows);
            for (uint32_t rr = 0; rr < rows; ++rr)
                check_close(y[j * rows + rr], ref[rr], 0.0,
                            tag + " y[" + std::to_string(j) + "] equals slab " + std::to_string(ids_host[j]));
        }
    }
}

// Exercise the real interpreter opcode with IoBlock-like storage and a standalone token slot.
void reduce_argmax() {
    for (const auto& logits : {std::vector<float>{-4.0f, -1.5f, -3.0f},
                               std::vector<float>{-2.0f, -1.0f, -1.0f}}) {
        Arena a;
        vm::ArgmaxDesc d{};
        d.logits = a.put(logits);
        d.rows = static_cast<uint32_t>(logits.size());
        d.row_offset = 100;
        d.n = 1;
        d.out_next = a.put(std::vector<uint32_t>(14, 0x7f7f7f7f));
        vm::VjVmOpDesc op{};
        op.opcode = vm::ReduceArgmax;
        op.ptr0 = a.put_one(d);
        std::string why;
        check(vmi::run_op(a.mem, op, &why), "ReduceArgmax runs");
        check(*a.mem.ptr<int32_t>(d.out_next) == 101, "ReduceArgmax shard offset and first tie");
        check(*a.mem.ptr<uint32_t>(d.out_next + 52) == 0x7f7f7f7f, "standalone buffer has no implicit score slot");
        check(!vmi::run_token_argmax(a.mem, op, d.out_next + 4, &why), "reject a foreign token output");
        check(vmi::run_token_argmax(a.mem, op, d.out_next, &why), "bound token argmax runs");
        const float expected = logits[1];
        float score;
        std::memcpy(&score, a.mem.raw(d.out_next + 52, sizeof score), sizeof score);
        check(score == expected, "ReduceArgmax publishes winning score");
    }
    Arena a;
    vm::ArgmaxDesc d{};
    d.logits = a.put(std::vector<float>{-3.0f, -2.0f});
    d.rows = 2;
    d.n = 1;
    d.out_next = a.put_one(int32_t{-1});
    vm::VjVmOpDesc op{};
    op.opcode = vm::ReduceArgmax;
    op.ptr0 = a.put_one(d);
    std::string why;
    try {
        check(!vmi::run_token_argmax(a.mem, op, d.out_next, &why), "reject truncated token block");
        check(*a.mem.ptr<int32_t>(d.out_next) == -1, "reject before writing token");
        check(vmi::run_op(a.mem, op, &why), "ReduceArgmax truncated destination runs");
        check(*a.mem.ptr<int32_t>(d.out_next) == 1, "ReduceArgmax truncated destination token");
    } catch (const std::out_of_range&) {
        check(false, "ReduceArgmax truncated destination stays in bounds");
    }
}

}  // namespace

int main() {
    reduce_argmax();
    memory();
    gemv_experts_q8();
    gemv_experts_q4_and_sub4();
    producer_sub4_activation();
    program_and_unsupported();
    gemv_q8_dp4a();
    gemv_q4(false);
    gemv_q4(true);
    gemv_sub4(3);
    gemv_sub4(2);
    moe_router();
    paged_kv_store();
    quantize_f32();
    elementwise();
    gemv_f32();
    moe_expert_combine();
    rms_f32();
    ar_res_rms_q8();
    act_mul_q8();
    qk_norm_rope();
    gated_norm();
    flash_decode_gqa();
    barriers_and_unsupported();
    if (failures) {
        std::printf("test_vm_interp: %d of %d checks failed\n", failures, checks);
        return 1;
    }
    std::printf("test_vm_interp: all %d checks passed (20 opcodes: ArResRmsQ8 GemvQ4A8 GemvQ8Dp4a QkNormRopeKv "
                "FlashDecodeGqa GridBarrier GemvQ4Dot8 MoeRouterTopK ActMulQ8 MoeExpertCombine RmsF32 PagedKvStore "
                "ResidualAddF32 QuantizeF32 GemvF32 ActMulF32 ConvertF32ToF16 GemvQ3Dot8 GemvQ2Dot8 GatedNorm)\n",
                checks);
    return 0;
}
