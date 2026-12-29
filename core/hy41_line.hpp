// SPDX-License-Identifier: AGPL-3.0-only
// The 64-byte cell for exchanges between cards: 15 values and one check word over all of them and the tag, in one line of the bus.
// Four lanes write or read a line, 16 bytes each ("quarter"). Nothing promises that the four arrive together, so the check covers all 60 bytes:
//   part(q, a, b, c, d) = one word per quarter, a bijection of each of its words when the others stay, with a start value of its own per quarter;
//   check = part(0) ^ part(1) ^ part(2) ^ part(3, .., 0), and then ^ tag * kLineTag.
// Certain: a whole line of another tag is refused (tag * odd number is different for every tag), and so is a line in which old and new differ in
// one word or, for the same tag, within one word of a quarter. Any other mixture passes with a chance of 2^-32 for each look at a torn line.
// A box must hold lines ONLY: cells of 16 bytes (hy41_layout.hpp) in the same memory could pass for each other much more easily (16 bits).
#pragma once
#include "core/hy41_layout.hpp"
namespace vegajet::hy41 {
constexpr uint32_t kLineValues = 15u, kLineBytes = 64u, kLineTag = 0x9E3779B1u;
struct alignas(64) Line { uint32_t v[kLineValues], check; };
static_assert(sizeof(Line) == kLineBytes);
HY41_HD constexpr uint32_t line_mix(uint32_t h, uint32_t w) { h = (h ^ w) * 0xCC9E2D51u; return h ^ h >> 15; }
// The two multiplications at the end are needed: without them a changed sign in the last word of two quarters cancelled (tests/test_hy41_line.cpp found it).
HY41_HD constexpr uint32_t line_part(uint32_t quarter, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    uint32_t h = line_mix(line_mix(line_mix(line_mix(0x1B873593u * (2u * quarter + 1u), a), b), c), d);
    h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; return h ^ h >> 16;
}
HY41_HD constexpr uint32_t line_tag(uint32_t tag) { return tag * kLineTag; }
HY41_HD constexpr uint32_t line_check(const uint32_t* v, uint32_t tag) {
    return line_part(0u, v[0], v[1], v[2], v[3]) ^ line_part(1u, v[4], v[5], v[6], v[7]) ^ line_part(2u, v[8], v[9], v[10], v[11])
         ^ line_part(3u, v[12], v[13], v[14], 0u) ^ line_tag(tag);
}
// Fresh memory (all zero) is no line of any tag 1..65535: the only tag it would fit is H(0) / kLineTag modulo 2^32.
constexpr uint32_t line_inverse(uint32_t a) { uint32_t x = a; for (int i = 0; i < 5; ++i) x *= 2u - a * x; return x; }
constexpr uint32_t kLineZeros[kLineValues] = {};
static_assert(line_inverse(kLineTag) * kLineTag == 1u && line_check(kLineZeros, 0u) * line_inverse(kLineTag) > 65535u);

// The sum of a mixing site in lines: a wave of 64 lanes owns the 3 x 64 values i * kCells + 64 * wave + lane, value n = 64 i + lane; 13 lines, the last
// three values are zero. So every wave can check and take its own lines alone: 52 of its lanes load a quarter.
constexpr uint32_t kSiteWaveLines = 13u, kSiteWaves = kCells / 64u, kSiteLines = kSiteWaveLines * kSiteWaves;
static_assert(kSiteWaveLines * kLineValues >= 192u && (kSiteWaveLines - 1u) * kLineValues < 192u && kSiteWaves * 64u == kCells);
static_assert(kSiteLines * kLineBytes <= kCells * sizeof(Cell));                          // 13,312 instead of 16,384 bytes: fits a box of cells
// Mixing sites (vj_hy41_site4_send64) spread the same 192 values otherwise, so that hardly any of them has to change its lane: lane l < 52 holds quarter
// l % 4 of line l / 4, words 0..2 are the three values of its OWN column 64 * wave + l; word 3 of quarters 0..2 is number e = l / 4 * 3 + l % 4 of the
// 36 values of the columns 52..63 (column 52 + e / 3, value e % 3), zero for e >= 36.
constexpr uint32_t kSiteLineLanes = 4u * kSiteWaveLines, kSiteLineRest = 3u * (64u - kSiteLineLanes);
static_assert(kSiteLineLanes == 52u && kSiteLineRest == 36u && kSiteLineRest <= 3u * kSiteWaveLines);
// Lines and cells never share memory: the lines lie in row 1 of the same half of the box, rows 1..7 are for several tokens at once (not with this kernel).
constexpr uint64_t kSiteLineAt = uint64_t(kCells) * sizeof(Cell);
static_assert(kRows >= 2u && kSiteLines * kLineBytes <= kCells * sizeof(Cell));
}  // namespace vegajet::hy41
