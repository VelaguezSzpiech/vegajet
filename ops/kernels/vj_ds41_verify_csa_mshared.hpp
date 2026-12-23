// SPDX-License-Identifier: AGPL-3.0-only
// Shared host/device helpers for the VJ_DS41_VERIFY_CSA_M_SHARED=1 verify kernel.
#pragma once
#include "ops/kernels/vj_ds41_csa_common.hpp"
#if !defined(VJ_DS41_CSA_CPU_EMU) && (defined(__HIPCC__) || defined(__HIP__))
#include <hip/hip_fp16.h>
#endif

#if defined(VJ_DS41_CSA_CPU_EMU) || !defined(__HIPCC__)
#define VJ_MS_HD inline
#else
#define VJ_MS_HD __host__ __device__ __forceinline__
#endif

namespace vjmshared {

#ifdef VJ_DS41_CSA_CPU_EMU
using csa_gu8_t = uint8_t;
using csa_gcu8_t = const uint8_t;
#else
typedef __attribute__((address_space(1))) uint8_t csa_gu8_t;
typedef __attribute__((address_space(1))) const uint8_t csa_gcu8_t;
#endif

// Same bits as vj_ds41_csa.hip::csa_e4m3_scaled8 (E4M3 -> fp32 * 2^-8).
VJ_MS_HD float e4_scaled8(uint32_t c) {
#ifdef VJ_DS41_CSA_CPU_EMU
    return vj_csa::e4m3_dec(static_cast<uint8_t>(c)) * (1.0f / 256.0f);
#else
    const float v = __half2float(__ushort_as_half(static_cast<uint16_t>(
        ((c & 0x80u) << 8) | ((c & 0x7fu) << 7))));
    return ((c & 0x7fu) == 0x7fu) ? vj_csa::nan_f() : v;
#endif
}

// Window block scale LUT entry: UE8M0 * 256 (folded back into e4_scaled8).
VJ_MS_HD float e8m0_scaled(uint8_t b) { return vj_csa::e8m0_dec(b) * 256.0f; }

// Exact E2M1 nibble decode; table order 0,.5,1,1.5,2,3,4,6 with sign bit.
VJ_MS_HD float e2m1(uint32_t code) { return vj_csa::e2m1_dec(code & 15u); }

VJ_MS_HD csa_gcu8_t* row_ptr(uint64_t va) { return reinterpret_cast<csa_gcu8_t*>(uintptr_t(va)); }

VJ_MS_HD bool validate(const vjds41spec::MlaLatentArgs& a) {
    if (!a.status || !a.qh || !a.win || !a.cmp || !a.sel || !a.sink || !a.rope || !a.oq) return false;
    if (!(a.flags & 1u)) return false;  // BF16 output only
    if (a.heads == 0u || a.heads > 64u || a.lat != 512u || a.rope_dim != 64u || a.window != 128u) return false;
    if (a.win_slots < 128u || a.win_stride < 528u || a.cmp_stride < 288u) return false;
    if (a.n_sel > 512u || a.pad > 16u) return false;
    if (!(a.softmax_scale > 0.0f) || !(a.softmax_scale < 1.0f)) return false;
    return true;
}

VJ_MS_HD uint32_t head0(const vjds41spec::MlaLatentArgs& a) {
    return (a.flags & vjds41spec::kMlaHead0Mask) >> vjds41spec::kMlaHead0Shift;
}
VJ_MS_HD uint32_t local_heads(const vjds41spec::MlaLatentArgs& a) {
    const uint32_t lh = (a.flags & vjds41spec::kMlaHeadsMask) >> vjds41spec::kMlaHeadsShift;
    return lh ? lh : a.heads;
}

// Decode one KV row pair (dims 2*tid, 2*tid+1) for tid in [0,256).
VJ_MS_HD void decode_window_pair(csa_gcu8_t* row, uint32_t tid, float* k0, float* k1) {
    const uint32_t c0 = row[2u * tid];
    const uint32_t c1 = row[2u * tid + 1u];
    const float bs = e8m0_scaled(row[512u + (tid >> 4u)]);
    *k0 = e4_scaled8(c0) * bs;
    *k1 = e4_scaled8(c1) * bs;
}
VJ_MS_HD void decode_cmp_pair(csa_gcu8_t* row, uint32_t tid, float* k0, float* k1) {
    const uint32_t byte = row[tid];
    const float bs = e4_scaled8(row[256u + (tid >> 3u)]) * 256.0f;
    *k0 = e2m1(byte & 15u) * bs;
    *k1 = e2m1(byte >> 4u) * bs;
}

}  // namespace vjmshared
#undef VJ_MS_HD
