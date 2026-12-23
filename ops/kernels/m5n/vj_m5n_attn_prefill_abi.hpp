// SPDX-License-Identifier: AGPL-3.0-only
// Host/device ABI for GPU MTP prefill append kernels (vj_m5n_attn_prefill.hip).
#pragma once
#include <stdint.h>

namespace vegajet::m5n {

struct MtpPrepQ8KA {
    const int8_t* embd_q;
    const uint16_t* embd_d;
    const float* h_cur;     // [M][3072] current chunk's final normed hidden
    const float* prev_h;    // [3072] previous chunk's last hidden (0 at pos==0)
    const float* enorm;     // [3072]
    const float* hnorm;     // [3072]
    int8_t* out_q;          // [M][6144]
    float* out_s;           // [M][192]
    uint32_t toks[64];
    uint32_t M;
    uint32_t pad;
};

struct MtpNormQ8KA {
    const float* x;         // [M][3072] eh_proj output
    const float* gamma;     // [3072] mtp.attn_norm
    const float* h_cur;     // [M][3072]
    float* prev_h;          // [3072] updated by WG M-1
    int8_t* out_q;          // [M][3072]
    float* out_s;           // [M][96]
    uint32_t M;
    uint32_t pad;
};

}  // namespace vegajet::m5n
