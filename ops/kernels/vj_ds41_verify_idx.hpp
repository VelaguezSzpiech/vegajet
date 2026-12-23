// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stdint.h>
namespace vjidx {
#if defined(__HIPCC__)
#define IDX_HD __host__ __device__
#else
#define IDX_HD
#endif
// Pointer and scalar fields retain the order of the scalar CSA kernargs.
struct Args {
    uint64_t base[5], stride[5];
    uint32_t param[4], pos0, ratio;
    IDX_HD uint64_t row(unsigned i, unsigned m) const { return base[i] + m * stride[i]; }
    // A group slot becomes visible only at completion. Suppress intermediate
    // writers, retaining the final incomplete row exactly as scalar replay does.
    IDX_HD bool publish(unsigned m, unsigned count) const {
        return !ratio || m+1 == count || (pos0+m+1) % ratio == 0;
    }
    IDX_HD uint64_t destination(unsigned m) const { return row(1, ratio ? (pos0+m)/ratio : m); }
    IDX_HD uint32_t visible(unsigned m) const { return (pos0 + m + 1) / ratio; }
};
// Wide stateful pooling may wrap a slot several times. The ordered WG saves
// the previous bits immediately before each overwrite, not at window start.
struct PoolArgs {
    Args rows;
    uint64_t undo;
    IDX_HD uint64_t live(unsigned m) const {
        return rows.base[3] + ((rows.pos0 + m) % rows.param[1]) * (8ull * rows.param[2]);
    }
    IDX_HD uint64_t saved(unsigned m) const { return undo + m * (8ull * rows.param[2]); }
};
static_assert(sizeof(Args) == 104 && sizeof(PoolArgs) == 112);
#undef IDX_HD
inline constexpr const char* symbols[] = {"vj_ds41_fp4_row_fast_m", "vj_ds41_pool_m", "vj_ds41_idx_score_m", "vj_ds41_idx_select_fast_m"};
inline constexpr const char* wide_symbols[] = {"vj_ds41_fp4_row_fast_m12", "vj_ds41_pool_m12", "vj_ds41_idx_score_m12", "vj_ds41_idx_select_fast_m12"};
// VJ_DS41_IKEY_MXFP4=1 twins (vj_ds41_ikey_mx4.hsaco): packed MXFP4 ikey write / score, same Args packing.
// Pool and Select never touch ikey and keep the default kernels.
inline constexpr const char* mx4_symbols[] = {"vj_ds41_ikey_mx4_write_m", "vj_ds41_pool_m", "vj_ds41_idx_score_mx4_m", "vj_ds41_idx_select_fast_m"};
inline constexpr const char* mx4_wide_symbols[] = {"vj_ds41_ikey_mx4_write_m12", "vj_ds41_pool_m12", "vj_ds41_idx_score_mx4_m12", "vj_ds41_idx_select_fast_m12"};
} // namespace vjidx
