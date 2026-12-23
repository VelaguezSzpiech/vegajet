// SPDX-License-Identifier: AGPL-3.0-only
#include "vj_dspark_v4_finish.hiph"
namespace vjdsparkv4 {
extern "C" __global__ __launch_bounds__(256,6) void vj_dspark_v4_head(Head a) {
    struct Row { uint64_t x, pre, y; unsigned n, dim; };
    const unsigned t = blockIdx.x, i = threadIdx.x;
    const auto row = record<Row>(a.collapse.table,t);
    const auto p = ptr<const float>(row.pre);
    const auto dst = ptr<float>(row.y);
    const unsigned dim = row.dim;
    // Keep dhead_x live: the Markov confidence tail also reads this row.
    for (unsigned j = i; j < dim; j += 256) {
        const auto x = ptr<const float>(row.x)+j;
        dst[j] = p[0]*x[0] + p[1]*x[dim] + p[2]*x[2*dim] + p[3]*x[3*dim];
    }
    __threadfence_block();
    __syncthreads();
    draft_norm({a.norm.row[t],dim,a.norm.mode,a.norm.eps,0});
    __threadfence();
}
} // namespace vjdsparkv4
