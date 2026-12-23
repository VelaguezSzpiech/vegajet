// SPDX-License-Identifier: AGPL-3.0-only
// LuckySpec mismatch-only probe over one materialized vocabulary shard. Reuse the
// verifier's global argmax as the common softmax origin. No cross-rank GPU barrier.
#include <hip/hip_runtime.h>
#include "ops/kernels/vj_ds41_driftguard_abi.hpp"

using namespace ds41::driftguard;

extern "C" __global__ __launch_bounds__(kProbeThreads)
void vj_ds41_drift_probe(ProbeArgs a) {
    using GlobalLogits = const float __attribute__((address_space(1)))*;
    using GlobalWords = uint32_t __attribute__((address_space(1)))*;
    const auto row = reinterpret_cast<GlobalLogits>(a.row);
    const auto out = reinterpret_cast<GlobalWords>(a.out);
    const uint32_t lane = threadIdx.x;
    float mass = 0.0f;
    uint32_t ahead = 0, winner_seen = 0, invalid = 0;
    for (uint32_t j = lane; j < a.rows; j += kProbeThreads) {
        const float v = row[j];
        const uint32_t id = a.row0 + j;
        if (!isfinite(v) || v > a.winner_logit || (v == a.winner_logit && id < a.winner_id)) {
            invalid = 1;
            continue;
        }
        if (id == a.winner_id) winner_seen = (v == a.winner_logit);
        ahead += v > a.draft_logit || (v == a.draft_logit && id < a.draft_id);
        mass += expf(v - a.winner_logit);
    }
    __shared__ float sums[kProbeThreads];
    __shared__ uint32_t ranks[kProbeThreads], winners[kProbeThreads], bad[kProbeThreads];
    sums[lane] = mass;
    ranks[lane] = ahead;
    winners[lane] = winner_seen;
    bad[lane] = invalid;
    __syncthreads();
    for (uint32_t stride = kProbeThreads / 2; stride; stride /= 2) {
        if (lane < stride) {
            sums[lane] += sums[lane + stride];
            ranks[lane] += ranks[lane + stride];
            winners[lane] += winners[lane + stride];
            bad[lane] |= bad[lane + stride];
        }
        __syncthreads();
    }
    if (!lane) {
        out[0] = __float_as_uint(sums[0]);
        out[1] = ranks[0];
        out[2] = winners[0];
        out[3] = bad[0];
    }
}
