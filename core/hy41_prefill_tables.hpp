// Code books in the form the prefill kernels copy into LDS, one buffer per format.
#pragma once
#include <cstring>
#include <vector>
#include "core/hy41_iq_grids.hpp"
#include "core/hy41_layout.hpp"
namespace vegajet::hy41 {
// IQ4_XS: float2[256], byte -> (value of the low nibble, value of the high nibble).
// others: uint2[16] sign words {0xff per negative byte, 0x01 per negative byte}, then the code book (2 or 1 words per entry).
inline std::vector<uint32_t> prefill_table(uint32_t fmt) {
    std::vector<uint32_t> t;
    if (fmt == kIQ4_XS) { t.resize(512); for (int b = 0; b < 256; ++b) { const float f[2] = {(float)iq::kvalues_iq4nl[b & 15], (float)iq::kvalues_iq4nl[b >> 4]}; std::memcpy(&t[2 * b], f, 8); } return t; }
    for (uint32_t s = 0; s < 16; ++s) { uint32_t m = 0; for (int i = 0; i < 4; ++i) if (s >> i & 1) m |= 0xffu << (8 * i); t.push_back(m); t.push_back(m & 0x01010101u); }
    const auto two = [&](const uint64_t* g, int n) { for (int i = 0; i < n; ++i) { t.push_back((uint32_t)g[i]); t.push_back((uint32_t)(g[i] >> 32)); } };
    if (fmt == kIQ2_XXS) two(iq::iq2xxs_grid, 256);
    else if (fmt == kIQ2_S) two(iq::iq2s_grid, 1024);
    else if (fmt == kIQ3_XXS) t.insert(t.end(), iq::iq3xxs_grid, iq::iq3xxs_grid + 256);
    else if (fmt == kIQ3_S) t.insert(t.end(), iq::iq3s_grid, iq::iq3s_grid + 512);
    else t.clear();
    return t;
}
}  // namespace vegajet::hy41
