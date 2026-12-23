// SPDX-License-Identifier: AGPL-3.0-only
// Reference translation unit for test_ds41_olora_w4_v2_parity: the old 16-row/WG W4 wo_a body (VJ_MLA_PART=4).
#include "tests/ds41_olora_emu_shim.h"
#define VJ_CPU_EMU 1
#define VJ_MLA_PART 4
#include "ops/kernels/vj_mla_olora_sliding_delta.hip"
extern "C" int vj_test_ref_olora_w4_launch(const void* o, const void* w, void* out, uint32_t m, uint32_t groups,
                                          uint32_t R, uint32_t dg, uint32_t o_stride, uint32_t out_stride,
                                          uint32_t flags) {
    return vj_olora_wo_a_w4_launch(o, w, out, m, groups, R, dg, o_stride, out_stride, flags, nullptr);
}
