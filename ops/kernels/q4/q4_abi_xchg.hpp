// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>
#include "ops/kernels/q4/q4_abi.hpp"

namespace vegajet::q4 {
constexpr unsigned kInputTokenBytes = kD / 32u * 18u;
constexpr unsigned kInputPleBytes = kD / 32u * 34u;
constexpr unsigned kInputBytes = kInputTokenBytes + kInputPleBytes;
// Pinned host input: IDs, positions, then the original quantized blocks.
constexpr unsigned kHostSlots = 128;
constexpr unsigned kHostHeader = 2*kHostSlots*sizeof(uint32_t);
struct HostInputKA {
    uint64_t host, ple, streams;
    uint64_t ids, positions, starts;
    uint32_t M, runs; // 0: plain; otherwise runs+1 starts follow the packed rows
};
// Batch the host's rollback publications. Only rejected sequences need
// convolution copies, so their descriptors come first. One packet per rank.
constexpr unsigned kBackSlots=32,kBackLayers=32;
struct BackBatchKA {
    uint64_t dst[kBackLayers+1], snap[kBackLayers+1]; // linear layers, then optional PLE
    uint64_t pend;
    uint32_t sid[kBackSlots], meta[kBackSlots]; // keep in low byte, next ring slot above
    uint32_t count,cuts,layers,dim;
};
static_assert(sizeof(BackBatchKA)+72<=1024);
struct EarlyOutputKA {
    GemvKA product;
    uint64_t *to0, *to2;
    uint32_t *done; // [tile, stripe], cleared by last publisher
    uint32_t tag, pad;
};
struct RawInputsKA {
    uint64_t raw;     // [M, kInputBytes] IQ4_NL token followed by 16 Q8_0 rows
    uint64_t ple;     // [M, kD] float
    uint64_t streams; // [M, kHcDim] float
    uint32_t M, pad;
};
} // namespace vegajet::q4
