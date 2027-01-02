// SPDX-License-Identifier: AGPL-3.0-only
// The products of core/hy41_ahead.hpp alone. AHEAD_V 4: old streams, 1: own partial. LDS floats of group memory: 8124 as beside the site. Compile with -ffp-contract=off.
#include "ops/kernels/hy41/vj_hy41_ahead_role.hiph"
extern "C" __global__ __launch_bounds__(256, 1) __attribute__((amdgpu_num_vgpr(VG))) void vj_hy41_ahead(vegajet::hy41::SiteAheadKA k) {
    __shared__ float part[LDS];
    ahead::products<AHEAD_V>(k.site.s, k.a, blockIdx.x, part);
}
