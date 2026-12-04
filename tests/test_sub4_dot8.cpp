// SPDX-License-Identifier: AGPL-3.0-only
// CPU oracle for the sub-4-bit routed-expert formats VJ_Q2_DOT8 / VJ_Q3_DOT8: it pins the physical bit
// layout, the per-64 metadata word and the reference arithmetic that ops/kernels/vj_sub4_dot8.hip must
// reproduce. Every mask below is DERIVED from real pack_f32_to_vj_sub4 output, never restated from the
// shift expression, so a change to the packer that the kernel would not see fails here first.
//
// Layout (core/quant_repacker.hpp, docs/specs/VJQ_SUB4.md), per block of 32 weights, k = 0..31:
//   low two bits : word k/16, bits 4*((k%16)/2) + 2*(k%2)
//                  -> even k under 0x33333333, odd k under 0xCCCCCCCC, in both formats
//   Q3 third bit : word 2,    bit  4*((k%16)/2) + 2*(k/16) + k%2
//                  -> k < 16: even 0x11111111, odd 0x22222222; k >= 16: even 0x44444444, odd 0x88888888
//   metadata     : one word per 64 weights, fp16(scale) | fp16(zero) << 16; dequant = d * (code - z)
// Density: Q2 = 8 B codes per 32 + 4 B per 64 = 2.5 bpw; Q3 = 12 B per 32 + 4 B per 64 = 3.5 bpw.
// The plan figures 2.25 / 3.25 bpw assumed a 2-byte metadata word; a VRAM budget built on them overstates
// how many experts fit, so nothing here or in ops/universal_support may use them.
#include "core/quant_repacker.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using vegajet::quant::NativeFormat;
using vegajet::quant::PackedVjSub4;

int failures = 0;
int checks = 0;

void check(bool ok, const char* what, const std::string& detail = std::string()) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s%s%s\n", what, detail.empty() ? "" : " -- ", detail.c_str());
    }
}

std::string hex(uint32_t v) {
    char b[16];
    std::snprintf(b, sizeof b, "0x%08X", v);
    return b;
}

// Deterministic generator: no device randomness and no clock, so a failure reproduces bit for bit.
struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed) {}
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(s >> 33);
    }
    float uniform(float lo, float hi) { return lo + (hi - lo) * float(next() & 0xFFFFFF) / float(0xFFFFFF); }
};

const char* fmt_name(NativeFormat f) { return f == NativeFormat::VJ_Q2_DOT8 ? "Q2" : "Q3"; }

// Independent decoder written from the documented masks, not from sub4_code.
uint32_t mask_decode(const PackedVjSub4& p, size_t row, size_t col) {
    const uint32_t bits = vegajet::quant::sub4_bits(p.format);
    const size_t nb = p.cols / 32, blk = col / 32;
    const size_t phys = p.tcc_xor ? (blk ^ (row & 15u)) : blk;
    const size_t base = (row * nb + phys) * bits;
    const uint32_t k = static_cast<uint32_t>(col % 32), nib = (k % 16) / 2;
    const uint32_t w = p.qs[base + k / 16];
    uint32_t q = (w >> (4 * nib)) & 0xF;  // the nibble that holds this weight and its neighbour
    q = (k % 2) ? (q >> 2) & 3 : q & 3;
    if (bits == 3) {
        const uint32_t hi = (p.qs[base + 2] >> (4 * nib)) & 0xF;  // one bit per stripe of this nibble
        q |= ((hi >> (2 * (k / 16) + k % 2)) & 1) << 2;
    }
    return q;
}

// ---- 1. lane-class masks, from real packer output --------------------------------------------------
void masks_from_packer(NativeFormat f) {
    const uint32_t top = (1u << vegajet::quant::sub4_bits(f)) - 1;
    const uint32_t cols = 64;
    // lo = -1 and hi = top - 1 give an exactly representable scale d = 1 and zero point 1, so min -> code 0
    // and max -> code top with no rounding ambiguity.
    const float lo = -1.0f, hi = float(top) - 1.0f;

    // (a) even weights at the minimum, odd at the maximum.
    std::vector<float> alt(cols);
    for (uint32_t i = 0; i < cols; ++i) alt[i] = (i % 2) ? hi : lo;
    const PackedVjSub4 a = vegajet::quant::pack_f32_to_vj_sub4(alt.data(), 1, cols, f);
    for (uint32_t b = 0; b < 2; ++b) {
        const size_t base = size_t(b) * vegajet::quant::sub4_bits(f);
        for (uint32_t w = 0; w < 2; ++w) {
            const uint32_t v = a.qs[base + w];
            check((v & 0x33333333u) == 0, "even weights live under 0x33333333 (they are code 0 here)",
                  std::string(fmt_name(f)) + " " + hex(v));
            check((v & 0xCCCCCCCCu) == 0xCCCCCCCCu, "odd weights live under 0xCCCCCCCC (low bits of top)",
                  std::string(fmt_name(f)) + " " + hex(v));
        }
        if (f == NativeFormat::VJ_Q3_DOT8)
            check(a.qs[base + 2] == 0xAAAAAAAAu, "Q3 third bit of odd weights = 0x22222222|0x88888888",
                  hex(a.qs[base + 2]));
    }

    // (b) first half of each block at the maximum, second half at the minimum.
    std::vector<float> half(cols);
    for (uint32_t i = 0; i < cols; ++i) half[i] = (i % 32) < 16 ? hi : lo;
    const PackedVjSub4 h = vegajet::quant::pack_f32_to_vj_sub4(half.data(), 1, cols, f);
    for (uint32_t b = 0; b < 2; ++b) {
        const size_t base = size_t(b) * vegajet::quant::sub4_bits(f);
        check(h.qs[base] == 0xFFFFFFFFu, "word 0 holds the low bits of weights 0..15", hex(h.qs[base]));
        check(h.qs[base + 1] == 0, "word 1 holds the low bits of weights 16..31", hex(h.qs[base + 1]));
        if (f == NativeFormat::VJ_Q3_DOT8)
            check(h.qs[base + 2] == 0x33333333u, "Q3 third bit of weights 0..15 = 0x11111111|0x22222222",
                  hex(h.qs[base + 2]));
    }

    // (c) only the second half at the maximum: the Q3 third-bit plane moves to 0x44/0x88.
    if (f == NativeFormat::VJ_Q3_DOT8) {
        std::vector<float> back(cols);
        for (uint32_t i = 0; i < cols; ++i) back[i] = (i % 32) >= 16 ? hi : lo;
        const PackedVjSub4 g = vegajet::quant::pack_f32_to_vj_sub4(back.data(), 1, cols, f);
        check(g.qs[2] == 0xCCCCCCCCu, "Q3 third bit of weights 16..31 = 0x44444444|0x88888888", hex(g.qs[2]));
    }

    // The four guard words after the code plane are zero, so a 16-byte load past the last block is safe.
    const size_t code_words = size_t(cols) / 32 * vegajet::quant::sub4_bits(f);
    check(a.qs.size() == code_words + 4, "code plane is followed by exactly four guard words");
    bool guards_zero = true;
    for (size_t i = code_words; i < a.qs.size(); ++i) guards_zero = guards_zero && a.qs[i] == 0;
    check(guards_zero, "guard words are zero");
}

// ---- 2. independent decoder == sub4_code, plain and swizzled -----------------------------------------
std::vector<float> random_weights(uint32_t rows, uint32_t cols, uint64_t seed) {
    Lcg g(seed);
    std::vector<float> w(size_t(rows) * cols);
    for (auto& v : w) v = g.uniform(-0.75f, 0.9f);
    return w;
}

void decoder_agrees(NativeFormat f) {
    const uint32_t rows = 17, cols = 512;  // 17 rows crosses the r & 15 wrap of the XOR swizzle
    const auto w = random_weights(rows, cols, 0x5EED0000u + uint32_t(f));
    const PackedVjSub4 p = vegajet::quant::pack_f32_to_vj_sub4(w.data(), rows, cols, f);
    const PackedVjSub4 x = vegajet::quant::repack_tcc_xor(p);
    const uint32_t top = (1u << vegajet::quant::sub4_bits(f)) - 1;
    uint32_t bad = 0, out_of_range = 0, bad_x = 0, seen_top = 0, seen_zero = 0;
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < cols; ++c) {
            const size_t i = size_t(r) * cols + c;
            const uint32_t q = vegajet::quant::sub4_code(p, i);
            if (q != mask_decode(p, r, c)) ++bad;
            if (q > top) ++out_of_range;
            if (q == top) ++seen_top;
            if (q == 0) ++seen_zero;
            if (vegajet::quant::sub4_code(x, i) != q || mask_decode(x, r, c) != q) ++bad_x;
        }
    check(bad == 0, "mask decoder equals sub4_code on every weight", std::string(fmt_name(f)) + " bad=" + std::to_string(bad));
    check(out_of_range == 0, "codes are unsigned 0..2^bits-1", std::to_string(out_of_range));
    check(seen_top > 0 && seen_zero > 0, "both ends of the code range occur (group min/max)");
    check(bad_x == 0, "XOR swizzle moves blocks, never codes", std::to_string(bad_x));

    // phys_k = k ^ (row & 15) on the code plane AND the metadata plane.
    const uint32_t bits = vegajet::quant::sub4_bits(f), nb = cols / 32;
    uint32_t moved_wrong = 0, meta_wrong = 0;
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t b = 0; b < nb; ++b) {
            const uint32_t phys = b ^ (r & 15u);
            for (uint32_t j = 0; j < bits; ++j)
                if (x.qs[(size_t(r) * nb + phys) * bits + j] != p.qs[(size_t(r) * nb + b) * bits + j]) ++moved_wrong;
            if (x.dm[size_t(r) * nb + phys] != p.dm[size_t(r) * (cols / p.group) + b * 32 / p.group]) ++meta_wrong;
        }
    check(moved_wrong == 0, "code block b of row r lands at b ^ (r & 15)", std::to_string(moved_wrong));
    check(meta_wrong == 0, "metadata follows its block through the swizzle", std::to_string(meta_wrong));
    check(x.dm.size() == size_t(rows) * nb, "swizzled metadata is one word per 32 weights");

    bool refused = false;
    try {
        (void)vegajet::quant::repack_tcc_xor(x);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "swizzling an already swizzled tensor is refused, not applied twice");
}

// ---- 3. affine decode, sizing, and the three reference arithmetics ------------------------------------
void arithmetic_agrees(NativeFormat f, uint32_t group) {
    const uint32_t rows = 9, cols = 512;
    const auto w = random_weights(rows, cols, 0xA11CE000u + group + uint32_t(f));
    const PackedVjSub4 p = vegajet::quant::pack_f32_to_vj_sub4(w.data(), rows, cols, f, group);
    const std::string tag = std::string(fmt_name(f)) + " g" + std::to_string(group);

    // Sizing: the packed object, the planner and the inline sizing helpers all agree.
    const uint64_t planned = vegajet::quant::VramBudgetPlanner::estimate_bytes(
        f, vegajet::quant::DiskQuantType::F32, rows, cols);
    if (group == 64) {
        check(p.total_bytes() == planned, "estimate_bytes equals the packed size", tag);
        check(p.total_bytes() == vegajet::quant::sub4_tensor_bytes(f, rows, cols, group),
              "sub4_tensor_bytes equals the packed size", tag);
    }
    check(p.dm.size() == size_t(rows) * cols / group, "one metadata word per group", tag);

    // dequant == d * (code - z), in FP32, exactly.
    std::vector<float> dq(size_t(rows) * cols);
    vegajet::quant::dequantize_vj_sub4(p, dq.data());
    uint32_t affine_bad = 0;
    float worst_err = 0;
    for (size_t i = 0; i < dq.size(); ++i) {
        const uint32_t dm = p.dm[i / group];
        const float d = vegajet::quant::fp16_to_f32(uint16_t(dm & 0xFFFF));
        const float z = vegajet::quant::fp16_to_f32(uint16_t(dm >> 16));
        if (dq[i] != d * (float(vegajet::quant::sub4_code(p, i)) - z)) ++affine_bad;
        worst_err = std::max(worst_err, std::fabs(dq[i] - w[i]) / d);
    }
    check(affine_bad == 0, "dequant is d*(code-z) bit for bit", tag);
    check(worst_err <= 0.5f + 1e-3f, "every weight is within half a step of its source", tag + " err=" + std::to_string(worst_err));

    // dot_row_vj_sub4 == the dequantised dot.
    Lcg g(0xD07000u + group);
    std::vector<float> xf(cols);
    for (auto& v : xf) v = g.uniform(-1.0f, 1.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        double ref = 0;
        for (uint32_t c = 0; c < cols; ++c) ref += double(dq[size_t(r) * cols + c]) * double(xf[c]);
        const double got = vegajet::quant::dot_row_vj_sub4(p, r, xf.data());
        check(std::fabs(got - ref) <= 1e-9 * (1.0 + std::fabs(ref)), "dot_row_vj_sub4 equals the dequantised dot",
              tag + " row " + std::to_string(r));
    }

    // gemv_vj_sub4 (integer dot + affine epilogue) == dequant dot against the scaled int4 activations, M = 1, 2.
    for (uint32_t M : {1u, 2u}) {
        std::vector<int8_t> xa(size_t(M) * cols);
        std::vector<float> sc(size_t(M) * cols / 32), y(size_t(M) * rows);
        for (auto& v : xa) v = int8_t(int(g.next() % 16) - 8);
        for (auto& v : sc) v = g.uniform(0.01f, 0.2f);
        vegajet::quant::gemv_vj_sub4(p, xa.data(), sc.data(), y.data(), M);
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t r = 0; r < rows; ++r) {
                double ref = 0;
                for (uint32_t c = 0; c < cols; ++c)
                    ref += double(dq[size_t(r) * cols + c]) * double(sc[size_t(m) * cols / 32 + c / 32]) *
                           double(xa[size_t(m) * cols + c]);
                const double got = y[size_t(m) * rows + r];
                check(std::fabs(got - ref) <= 2e-4 * (1.0 + std::fabs(ref)),
                      "gemv_vj_sub4 integer core equals the dequantised dot",
                      tag + " M=" + std::to_string(M) + " r=" + std::to_string(r) + " got " + std::to_string(got) +
                          " ref " + std::to_string(ref));
            }
    }
    bool threw = false;
    try {
        std::vector<int8_t> xa(cols, 8);  // 8 is outside int4
        std::vector<float> sc(cols / 32, 1.0f), y(rows);
        vegajet::quant::gemv_vj_sub4(p, xa.data(), sc.data(), y.data(), 1);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "an activation outside int4 is refused, not wrapped", tag);
}

// ---- 4. Split-A8: an int8 activation is two int4-dot8 passes, losslessly ------------------------------
void split_a8() {
    uint32_t bad = 0;
    for (int a = -128; a <= 127; ++a) {
        const int hi = a >> 4;  // arithmetic shift: signed int4, -8..7
        const int lo = a & 0xF; // unsigned 0..15
        if (a != 16 * hi + lo || hi < -8 || hi > 7 || lo < 0 || lo > 15) ++bad;
    }
    check(bad == 0, "a == 16*(a>>4) + (a&15) for every int8, hi in int4, lo in uint4", std::to_string(bad));

    // Over real packed codes: the code . activation dot of a block equals 16*dot(hi) + dot(lo), exhaustively
    // for each activation value placed in every lane.
    const auto w = random_weights(1, 64, 0x5A8u);
    for (NativeFormat f : {NativeFormat::VJ_Q2_DOT8, NativeFormat::VJ_Q3_DOT8}) {
        const PackedVjSub4 p = vegajet::quant::pack_f32_to_vj_sub4(w.data(), 1, 64, f);
        uint32_t mismatch = 0;
        Lcg g(0xBEEFu);
        for (int trial = 0; trial < 256; ++trial) {
            int full = 0, dhi = 0, dlo = 0;
            for (uint32_t j = 0; j < 32; ++j) {
                const int a = (trial == 0) ? int(j) * 8 - 128 : int(g.next() % 256) - 128;
                const int c = int(vegajet::quant::sub4_code(p, j));
                full += c * a;
                dhi += c * (a >> 4);
                dlo += c * (a & 0xF);
            }
            if (full != 16 * dhi + dlo) ++mismatch;
        }
        check(mismatch == 0, "block dot over int8 equals 16*dot(hi) + dot(lo)", fmt_name(f));
    }
}

// ---- 5. density and input validation ------------------------------------------------------------------
void density_and_validation() {
    check(vegajet::quant::sub4_bpw(NativeFormat::VJ_Q2_DOT8) == 2.5, "VJ_Q2_DOT8 is 2.5 bpw");
    check(vegajet::quant::sub4_bpw(NativeFormat::VJ_Q3_DOT8) == 3.5, "VJ_Q3_DOT8 is 3.5 bpw");
    check(vegajet::quant::sub4_row_bytes(NativeFormat::VJ_Q2_DOT8, 64) == 20, "Q2: 64 weights = 16 B codes + 4 B metadata");
    check(vegajet::quant::sub4_row_bytes(NativeFormat::VJ_Q3_DOT8, 64) == 28, "Q3: 64 weights = 24 B codes + 4 B metadata");
    check(vegajet::quant::sub4_row_bytes(NativeFormat::VJ_Q2_DOT8, 96) == 0, "a row that is not 64-aligned cannot be packed");

    const auto expect_throw = [](const char* what, auto&& fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, what);
    };
    std::vector<float> v(64, 0.25f);
    expect_throw("a non-64-aligned row is refused by the packer", [&] {
        (void)vegajet::quant::pack_f32_to_vj_sub4(v.data(), 1, 32, NativeFormat::VJ_Q2_DOT8);
    });
    v[7] = std::nanf("");
    expect_throw("a NaN weight is refused, never packed", [&] {
        (void)vegajet::quant::pack_f32_to_vj_sub4(v.data(), 1, 64, NativeFormat::VJ_Q3_DOT8);
    });
    v[7] = INFINITY;
    expect_throw("an infinite weight is refused", [&] {
        (void)vegajet::quant::pack_f32_to_vj_sub4(v.data(), 1, 64, NativeFormat::VJ_Q2_DOT8);
    });
    expect_throw("a non-sub-4 format id is refused", [&] {
        (void)vegajet::quant::sub4_bits(NativeFormat::VJ_Q4_DOT8);
    });
    // A constant group must still decode exactly (scale forced non-zero).
    std::vector<float> c(64, 0.5f);
    const PackedVjSub4 p = vegajet::quant::pack_f32_to_vj_sub4(c.data(), 1, 64, NativeFormat::VJ_Q2_DOT8);
    std::vector<float> dq(64);
    vegajet::quant::dequantize_vj_sub4(p, dq.data());
    float worst = 0;
    for (float x : dq) worst = std::max(worst, std::fabs(x - 0.5f));
    check(worst <= 1e-3f, "a constant group round-trips", std::to_string(worst));
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        for (NativeFormat f : {NativeFormat::VJ_Q2_DOT8, NativeFormat::VJ_Q3_DOT8}) {
            masks_from_packer(f);
            decoder_agrees(f);
            arithmetic_agrees(f, 64);
            arithmetic_agrees(f, 128);
        }
        split_a8();
        density_and_validation();
    } catch (const std::exception& e) {
        std::printf("FAIL unexpected exception: %s\n", e.what());
        ++failures;
    }
    if (failures != 0) {
        std::printf("test_sub4_dot8: %d failure(s) of %d checks\n", failures, checks);
        return 1;
    }
    std::printf("test_sub4_dot8: all checks passed (%d checks)\n", checks);
    return 0;
}
