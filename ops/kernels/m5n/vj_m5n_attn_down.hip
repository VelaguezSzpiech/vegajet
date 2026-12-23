// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/kernels/m5n/vj_m5n_attn_body.hiph"
#include "ops/kernels/m5n/vj_m5n_moe_body.hiph"
#include "ops/kernels/m5n/vj_m5n_stage_abi.hpp"

// The attention scratch (29 KB) allows two groups per CU, 120 on the card: use down.nchunk = 1 (120 groups).
extern "C" __global__ __launch_bounds__(256) void vj_m5n_attn_down(const vegajet::m5n::AttnDownKA) {
    const auto* k = (const __attribute__((address_space(4))) vegajet::m5n::AttnDownKA*)__builtin_amdgcn_kernarg_segment_ptr();
    uint32_t g = blockIdx.x;
    if (g < k->attn.nchunk) {
        attn_chunk_wg(*(const m5n::AttnChunkArgs*)&k->attn, make_uint3(0u, g, 0u));
        return;
    }
    g -= k->attn.nchunk;
    moe_down_wg<true>(*(const m5n::DownArgs*)&k->down, make_uint3(g % k->items, g / k->items % 12u, g / k->items / 12u));
}
