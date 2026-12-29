// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stddef.h>
#include "core/hy41_step_abi.hpp"
namespace vegajet::hy41 {
struct SliceKA {
    AttendKA a;
    uint64_t tmp;
    uint32_t first, n, tiles, pad;
};
constexpr unsigned kSliceStride = 516;
constexpr unsigned kSliceBytes = 32 * 32 * kSliceStride * 4;
// One row; the caller checks the underlying AttendKA buffers and the selected tile list.
inline bool slice_plan(AttendKA a, uint64_t tmp, size_t capacity, SliceKA& b) {
    if (!a.qh || !a.lat || !a.sinks || !a.cache || !a.nh || a.nh > 32 || a.sparse > 1 ||
        a.pos >= kMaxContext || (a.sparse && a.pos >= kMirrored) ||
        bool(a.sel) != bool(a.sparse && a.pos >= kTopPositions)) return false;
    const unsigned first = !a.sparse && a.pos >= kWindow ? a.pos + 1 - kWindow : 0;
    const unsigned n = a.sel ? kTopPositions - kPool + 1 + a.pos % kPool : a.pos + 1 - first;
    const unsigned tiles = (n + 63) / 64;
    if (tiles > 1 && (!tmp || capacity < a.nh * tiles * kSliceStride * sizeof(float))) return false;
    b = {a,tmp,first,n,tiles,0};
    return true;
}
} // namespace vegajet::hy41
