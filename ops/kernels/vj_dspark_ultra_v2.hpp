// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>
#include "vj_dspark_woa.hpp"
#include "vj_dspark_straight_abi.hpp"

namespace vjdsparkv2 {
inline constexpr char kObject[] = "vj_dspark_ultra_v2.hsaco";
inline constexpr unsigned kParts = 64;
inline constexpr unsigned kBlockBytes = 40; // two Q8 vectors + scale and 8*sum
inline constexpr unsigned kQ8Exact = 4; // F32Args::format, only for the Markov kernel
constexpr uint64_t markov_bytes(uint64_t elements, unsigned format) {
    return format == kQ8Exact ? elements + elements / 32 * 4 :
           elements * (format == vjdsparkstraight::BF16 ? 2 : 4);
}
} // namespace vjdsparkv2
