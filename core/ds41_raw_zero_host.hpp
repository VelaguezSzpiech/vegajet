// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "ops/kernels/vj_ds41_verify_seed.hpp"
#include "core/vm_host_stage.hpp"
#include <array>
#include <cstddef>
#include <cstring>

namespace vegajet::vmengine::rawhost {
// No alternate layout for token/head values: the shared verify seed writes the
// exact raw x/res/hc images. Never parallelize overlapping destinations.
inline bool seed_geometry(const vjds41seed::Q8Args& a, uint64_t row_bytes) {
    return a.cols && a.cols % 32 == 0 && row_bytes == vjds41seed::q8_row_bytes(a.cols) &&
           (a.x || a.hc) && vjds41seed::disjoint({a.x, a.res, a.hc, a.premix, a.cols, a.streams}, 1);
}

inline bool seed_geometry_bf16(const vjds41seed::Q8Args& a, uint64_t row_bytes) {
    return a.cols && row_bytes == vjds41seed::bf16_row_bytes(a.cols) &&
           (a.x || a.hc) && vjds41seed::disjoint({a.x, a.res, a.hc, a.premix, a.cols, a.streams}, 1);
}

inline bool finite_q8_scales(const uint8_t* row, size_t bytes) {
    for (size_t off = 0; off < bytes; off += 34)
        if ((row[off + 1] & 0x7cu) == 0x7cu) return false;
    return true;
}

inline void stage_q8(void* dst, const uint8_t* src, size_t n, size_t& calls, size_t& bytes) {
    std::memcpy(dst, src, n);
    ++calls;
    bytes += n;
}

// Gather the split legacy head ABI into one coherent cache line with the
// existing kfd_step_inputs helper. This transfers only 8 result bytes and the
// mandatory status dword; records are immutable after setup.
struct alignas(64) ResultSlot {
    int32_t token;
    uint32_t logit_bits, status;
    alignas(16) std::array<StageRecord, 3> records;
};
static_assert(sizeof(ResultSlot) == 64 && offsetof(ResultSlot, logit_bits) == 4);

template<class Io>
ResultSlot result_slot(uint64_t va) {
    ResultSlot slot{};
    slot.records = {{
        {va + offsetof(ResultSlot, token), offsetof(Io, next), 1},
        {va + offsetof(ResultSlot, logit_bits), offsetof(Io, reserved) + 11 * sizeof(uint32_t), 1},
        {va + offsetof(ResultSlot, status), offsetof(Io, status), 1},
    }};
    return slot;
}

template<class Io>
Io result(const ResultSlot& slot) {
    Io out{};
    out.next = slot.token;
    out.reserved[11] = slot.logit_bits;
    out.status = slot.status;
    return out;
}
} // namespace vegajet::vmengine::rawhost
