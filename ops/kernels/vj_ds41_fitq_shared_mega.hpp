// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#ifndef VJ_DS41_K7_MOE_HIP  // that file defines the same structs
#include "vj_ds41_spec_abi.hpp"
#endif
#include "ops/kernels/vj_ds41_verify_ar_post_v5.hpp"
#ifndef __HIPCC__
#ifndef __host__
#define __host__
#define __device__
#define VJ_SM_UNDEF
#endif
#endif
#include <climits>
#include <stdint.h>
namespace vjsm {
constexpr uint32_t kGroups = 59, kGuOff = 256;
constexpr uint64_t scratch_bytes(uint32_t max_m) { return kGuOff + uint64_t(max_m) * 1536 * 4; } // zero once; rank-local
struct alignas(16) Args {
    vjds41spec::K7DownArgs d;       // as for the combine it replaces
    uint64_t gate, up, x, scratch;  // x: fp32 [5120] at M=1, w4_pack output for verify
    uint32_t m; float limit; uint64_t reserved;
};
static_assert(sizeof(Args) == 304);
// Verify, 2..6 tokens. ArArgs first: the template cache patches the epoch at offset 120.
struct VerifyArgs {
    vjds41split::ArArgs ar;                  // partial = fp32 [M][5120] output when the exchange is not included
    uint64_t down_img, sh_down, idx, w, gate, up, x, scratch;
    uint32_t experts; float limit; uint64_t reserved;
};
static_assert(sizeof(VerifyArgs) == 208 && offsetof(vjds41split::ArArgs, epoch) == 120);
// The attention entry of the next layer as well (replaces vj_ds41_verify_moe_prep_pre6). Distances in units of 4 bytes.
constexpr int32_t kNone = INT32_MIN;
struct PreArgs {
    VerifyArgs v;
    uint64_t fn, gamma, pre;
    int32_t scale, base;                                  // from fn
    int32_t pre_in, post, comb, y, ybf16, yq8, yq8s, yq1; // from pre; the last five may be kNone
    float hc_eps, norm_eps;
};
static_assert(sizeof(PreArgs) == 280);
constexpr uint32_t kPreCount = 1, kPreTok = 8; // words of `scratch`
__host__ __device__ inline uint64_t at(uint64_t b, int32_t d) { return d == kNone ? 0 : b + int64_t(d) * 4; }
}
#ifdef VJ_SM_UNDEF
#undef __host__
#undef __device__
#undef VJ_SM_UNDEF
#endif
