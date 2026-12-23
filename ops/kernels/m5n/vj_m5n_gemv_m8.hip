// SPDX-License-Identifier: AGPL-3.0-only
// vj_m5n_gemv_m for 5..8 rows (steps of several chats).
#include "ops/kernels/m5n/vj_m5n_gemv_m_body.hiph"
#include "ops/kernels/m5n/vj_m5n_set_wide.hiph"

using namespace vegajet::m5n;

#define VJ_KERNARG(T) (const __attribute__((address_space(4))) T*)__builtin_amdgcn_kernarg_segment_ptr()

extern "C" __global__ __launch_bounds__(256, 5) void vj_m5n_gemv_set_fast_m6(const GemvSetFastKA) { set_wide<6u>(); }
extern "C" __global__ __launch_bounds__(256, 5) void vj_m5n_gemv_set_fast_m8(const GemvSetFastKA) { set_wide<8u>(); }
