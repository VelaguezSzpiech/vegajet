// SPDX-License-Identifier: AGPL-3.0-only
// Block-scaled FP8 (E4M3 codes, UE8M0 power-of-two scale per block) -> bf16 row image.
//
// Used for projections whose kernel reads bf16 weights (the grouped output projection vj_mla_olora_mt*:
// [groups][R][dg] bf16) instead of the FP8->Q8 trunk repack. Dequantisation is exact (E4M3 x 2^k fits an fp32), the only
// rounding is the final fp32 -> bf16 (round to nearest even), so the image is reproducible bit for bit.
#pragma once

#include <cstdint>
#include <string>

namespace vegajet::fp8bf16 {

uint16_t f32_to_bf16_rne(float v);
float bf16_to_f32(uint16_t v);

// Bytes of a bf16 [groups][R][dg] image.
inline uint64_t grouped_image_bytes(uint64_t groups, uint64_t R, uint64_t dg) { return groups * R * dg * 2ull; }

// Rows [r0, r1) of a [rows][cols] E4M3 weight with a UE8M0 scale grid [ceil(rows/br)][ceil(cols/bc)] -> bf16
// [r1 - r0][cols] at `out`. Refuses (false, *why set) on a non-finite scale (UE8M0 0xFF), bad geometry or an empty range.
bool dequant_rows(const uint8_t* w, const uint8_t* scale, uint64_t rows, uint64_t cols, uint64_t br, uint64_t bc,
                  uint64_t r0, uint64_t r1, uint16_t* out, std::string* why);

// The same rows in exact FP32 (no intermediate bf16 rounding), used by the FP8-block -> VJ_Q8 upload path.
bool dequant_rows_f32(const uint8_t* w, const uint8_t* scale, uint64_t rows, uint64_t cols, uint64_t br,
                      uint64_t bc, uint64_t r0, uint64_t r1, float* out, std::string* why);

}  // namespace vegajet::fp8bf16
