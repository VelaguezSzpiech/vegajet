// SPDX-License-Identifier: AGPL-3.0-only
// Single scalar packet. All consumers remain in later, ordered packets.
#define VJ_FITQ_HELPERS_ONLY
#include "vj_ds41_fitq_gu.hip"
#undef DEV
#undef VJ_FITQ_HELPERS_ONLY
#define VJ_DS41_K7_NO_ENTRIES
#include "vj_ds41_k7_moe.hip"

namespace {
using Shared = vjds41spec::K7GuFusedArgs;
namespace k7 = vegajet::ds41k7::dev;
struct Args {
    Shared shared;
    fitq_hdr::GuArgs routed;
};
static_assert(sizeof(Args) == 208 && offsetof(Args, routed) == 112);
union Storage {
    fitq_hdr::GuLds routed;
    k7::GuLds shared;
};
static_assert(sizeof(Storage) == 7808);
}

extern "C" __global__ __launch_bounds__(256, 6) __attribute__((amdgpu_num_vgpr(40)))
void vj_ds41_fitq_gu_shared(Args a) {
    __shared__ Storage sm;
    const unsigned b = blockIdx.x;
    if (b < 288) {
        fitq_hdr::gu_band(a.routed, b / 48, b % 48, sm.routed);
    } else if (b < 312 && a.shared.dim == 5120 && a.shared.inter == 768) {
        k7::gu_impl<true, Shared, false, true, false, 256>(a.shared, b - 288, sm.shared);
        vegajet::bar0::drain_own_stores();
    }
}
