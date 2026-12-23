// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace vjds41list {
constexpr uint32_t kDim = 5120, kBlocks = kDim / 32, kLimit = 4096;
constexpr const char* kListSymbol = "vj_ds41_head_rescore_list";
constexpr const char* kListObject = "vj_ds41_head_rescore_list.hsaco";
constexpr uint32_t kListKernargBytes = 64;
struct alignas(8) Args {
    uint64_t x, gamma, w, ws;       // gamma == 0 if absorbed
    uint64_t cand_ids, out_scores;  // non-aliasing u32[n_cands], f32[n_cands]
    uint32_t rows, dim, n_cands;
    float eps;
};
static_assert(sizeof(Args) == kListKernargBytes && alignof(Args) == 8 &&
              offsetof(Args, cand_ids) == 32 && offsetof(Args, out_scores) == 40 &&
              offsetof(Args, rows) == 48 && offsetof(Args, n_cands) == 56 && offsetof(Args, eps) == 60);
} // namespace vjds41list
