// SPDX-License-Identifier: AGPL-3.0-only
// Shared host / device math of the DS41 mHC coefficient encoder (see vj_ds41_hc.hip). hc_mult = 4 only.
#pragma once
#include <stdint.h>
#include <math.h>
#if defined(__HIPCC__)
#define VJ_DS41_HD __host__ __device__ inline
#else
#define VJ_DS41_HD inline
#endif
namespace vj_ds41 {
VJ_DS41_HD float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
// mixes: 24 floats (pre 4 | post 4 | comb 16); outputs pre[4], post[4], comb[16] (row j, column k)
VJ_DS41_HD void hc_split_sinkhorn(const float* mixes, const float* scale, const float* base, float* pre, float* post,
                                  float* comb, uint32_t iters, float eps) {
    for (int j = 0; j < 4; ++j) pre[j] = sigmoidf(mixes[j] * scale[0] + base[j]) + eps;
    for (int j = 0; j < 4; ++j) post[j] = 2.0f * sigmoidf(mixes[j + 4] * scale[1] + base[j + 4]);
    float c[16];
    for (int i = 0; i < 16; ++i) c[i] = mixes[8 + i] * scale[2] + base[8 + i];
    for (int j = 0; j < 4; ++j) {  // softmax over k, + eps
        float m = c[j * 4];
        for (int k = 1; k < 4; ++k) m = c[j * 4 + k] > m ? c[j * 4 + k] : m;
        float s = 0.0f;
        for (int k = 0; k < 4; ++k) { c[j * 4 + k] = expf(c[j * 4 + k] - m); s += c[j * 4 + k]; }
        for (int k = 0; k < 4; ++k) c[j * 4 + k] = c[j * 4 + k] / s + eps;
    }
    for (uint32_t it = 0; it < iters; ++it) {
        if (it) {  // rows (the first pass only column-normalises)
            for (int j = 0; j < 4; ++j) {
                const float s = c[j * 4] + c[j * 4 + 1] + c[j * 4 + 2] + c[j * 4 + 3];
                for (int k = 0; k < 4; ++k) c[j * 4 + k] = c[j * 4 + k] / (s + eps);
            }
        }
        for (int k = 0; k < 4; ++k) {  // columns
            const float s = c[k] + c[4 + k] + c[8 + k] + c[12 + k];
            for (int j = 0; j < 4; ++j) c[j * 4 + k] = c[j * 4 + k] / (s + eps);
        }
    }
    for (int i = 0; i < 16; ++i) comb[i] = c[i];
}
}  // namespace vj_ds41
