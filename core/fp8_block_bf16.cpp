// SPDX-License-Identifier: AGPL-3.0-only
#include "core/fp8_block_bf16.hpp"

#include "core/fp4_ue8m0.hpp"
#include "core/quant_repacker.hpp"

#include <cmath>
#include <cstring>

namespace vegajet::fp8bf16 {

uint16_t f32_to_bf16_rne(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);  // NaN stays NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t v) {
    const uint32_t u = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

namespace {
bool dequant_check(const uint8_t* w, const uint8_t* scale, const float* out, uint64_t rows, uint64_t cols, uint64_t br,
                   uint64_t bc, uint64_t r0, uint64_t r1, const char* tag, std::string* why) {
    const auto no = [&](const std::string& m) {
        if (why) *why = std::string(tag) + ": " + m;
        return false;
    };
    if (!w || !scale || !out) return no("null operand");
    if (!rows || !cols || !br || !bc) return no("zero geometry");
    if (r1 <= r0 || r1 > rows)
        return no("row range [" + std::to_string(r0) + ", " + std::to_string(r1) + ") outside " + std::to_string(rows));
    return true;
}
}  // namespace

bool dequant_rows(const uint8_t* w, const uint8_t* scale, uint64_t rows, uint64_t cols, uint64_t br, uint64_t bc,
                  uint64_t r0, uint64_t r1, uint16_t* out, std::string* why) {
    const auto no = [&](const std::string& m) {
        if (why) *why = "fp8->bf16: " + m;
        return false;
    };
    if (!dequant_check(w, scale, reinterpret_cast<const float*>(out), rows, cols, br, bc, r0, r1, "fp8->bf16", why))
        return false;
    const uint64_t sc_cols = (cols + bc - 1) / bc;
    for (uint64_t r = r0; r < r1; ++r) {
        const uint8_t* sr = scale + (r / br) * sc_cols;
        for (uint64_t c = 0; c < cols; ++c) {
            const uint8_t e = sr[c / bc];
            if (e == 0xFFu) return no("non-finite UE8M0 scale at row " + std::to_string(r) + " col " + std::to_string(c));
            const float v = quant::fp8_e4m3_to_f32(w[r * cols + c]) * quant::ue8m0_to_f32(e);
            out[(r - r0) * cols + c] = f32_to_bf16_rne(v);
        }
    }
    return true;
}

bool dequant_rows_f32(const uint8_t* w, const uint8_t* scale, uint64_t rows, uint64_t cols, uint64_t br,
                      uint64_t bc, uint64_t r0, uint64_t r1, float* out, std::string* why) {
    if (!dequant_check(w, scale, out, rows, cols, br, bc, r0, r1, "fp8->f32", why)) return false;
    const auto no = [&](const std::string& m) {
        if (why) *why = "fp8->f32: " + m;
        return false;
    };
    const uint64_t sc_cols = (cols + bc - 1) / bc;
    for (uint64_t r = r0; r < r1; ++r) {
        const uint8_t* sr = scale + (r / br) * sc_cols;
        for (uint64_t c = 0; c < cols; ++c) {
            const uint8_t e = sr[c / bc];
            if (e == 0xFFu) return no("non-finite UE8M0 scale at row " + std::to_string(r) + " col " + std::to_string(c));
            out[(r - r0) * cols + c] = quant::fp8_e4m3_to_f32(w[r * cols + c]) * quant::ue8m0_to_f32(e);
        }
    }
    return true;
}

}  // namespace vegajet::fp8bf16
