// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>

namespace vegajet::m5n {
inline constexpr uint32_t kMtpFrontRows = 64;
// Draft block inputs x[t] = [rms(embed(tok[t])) * enorm, rms(h of the position before) * hnorm]; grid rows, block 1024.
struct MtpFrontKA {
    const int8_t* q;     // token table, Q8
    const uint16_t* d;   // fp16 scales
    const float* h0;     // hidden before row 0
    const float* h;      // hidden before row t > 0: h[t - 1]
    const float *enorm, *hnorm;
    float* x;            // [rows][2 * dim]
    uint32_t tok[kMtpFrontRows];
};
}  // namespace vegajet::m5n
