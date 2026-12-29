// SPDX-License-Identifier: AGPL-3.0-only
#include <hip/hip_runtime.h>
#include "ops/kernels/m5n/vj_m5n_lanes_abi.hpp"
using namespace vegajet::m5n;
struct DraftRows {
    LaneRows loc;
    unsigned window;
    unsigned* selected;
};
static_assert(sizeof(DraftRows) == 184);
extern "C" __global__ __launch_bounds__(256) void recent_ids(const DraftRows) {
    const auto* a = (const __attribute__((address_space(4))) DraftRows*)__builtin_amdgcn_kernarg_segment_ptr();
    unsigned lane = blockIdx.x;
    unsigned p = (a->loc.row[lane] & kPositionMask) + 1;
    unsigned w = a->window;
    unsigned base = p > w ? p - w : 0;
    for (unsigned j = threadIdx.x; j < w; j += 256)
        a->selected[lane * 2048 + j] = (base + j) & 2047u;
}
