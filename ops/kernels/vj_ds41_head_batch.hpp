// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <stddef.h>
#include <stdint.h>
#include "ops/kernels/vj_ds41_spec_abi.hpp"

namespace vjds41headbatch {
inline constexpr uint32_t kMinM = 1, kMaxM = 6, kThreads = 256, kMaxWgs = 240;
inline constexpr uint32_t kMaxDim = 8192, kBarrierBytes = 128;
inline constexpr uint32_t kNextLogitOffset = 52;

struct Pair {
    float value;
    uint32_t index;
};

// The fixed slot stride allows scalar and batched verify to share the same
// flag and epoch stream while keeping their ping-pong payloads disjoint.
inline constexpr uint32_t kPeerPairBytes = 2 * 4 * kMaxM * sizeof(Pair);
static_assert(kPeerPairBytes <= 512);

#if defined(__HIP__) || defined(__HIPCC__)
#define VJ_HEAD_BATCH_HD __host__ __device__ __forceinline__
#else
#define VJ_HEAD_BATCH_HD inline
#endif
VJ_HEAD_BATCH_HD uint32_t peer_offset(uint32_t epoch, uint32_t tp, uint32_t rank, uint32_t token, uint32_t rows = kMaxM) {
    // Wide packets use a disjoint region: a width change cannot overwrite
    // a prior epoch's ping-pong payload while a peer still reads it.
    if (rows > kMaxM) return kPeerPairBytes + ((epoch & 1u) * tp * 12 + rank * 12 + token) * sizeof(Pair);
    return ((epoch & 1u) * tp * kMaxM + rank * kMaxM + token) * sizeof(Pair);
}
#undef VJ_HEAD_BATCH_HD

// Pre-permuted Q8 bytes, FP32 scale, and XOR-8 correction. Structure of
// arrays keeps each 16-byte vector plane aligned for gfx906 loads.
inline constexpr uint32_t kActivationBlockBytes = 40;
inline constexpr uint32_t kActivationBytes = kMaxM * (kMaxDim / 32) * kActivationBlockBytes;
inline constexpr uint32_t kPartialBytes = kMaxM * kMaxWgs * sizeof(Pair);

struct PrepArgs {
    uint64_t x, gamma, activation;
    uint32_t dim, M;
    float eps;
    uint32_t pad;
};
struct Args {
    vjds41spec::HeadArgs head;
    uint64_t activation;
    uint32_t M, out_stride;
};
inline constexpr const char* kPrepSymbol = "vj_ds41_head_batch_prep";
inline constexpr const char* kM4Symbol = "vj_ds41_head_batch_m4";
inline constexpr const char* kM6Symbol = "vj_ds41_head_batch_m6";
inline constexpr const char* kM4Object = "vj_ds41_head_batch_m4.hsaco";
inline constexpr const char* kM6Object = "vj_ds41_head_batch_m6.hsaco";
inline constexpr uint32_t kPrepKernargBytes = 40;
inline constexpr uint32_t kM4KernargBytes = 176;
inline constexpr uint32_t kM6KernargBytes = 176;
static_assert(sizeof(PrepArgs) == kPrepKernargBytes && sizeof(Args) == kM4KernargBytes);
static_assert(kM4KernargBytes == kM6KernargBytes && offsetof(Args, activation) == 160);
} // namespace vjds41headbatch
