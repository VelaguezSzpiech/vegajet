// SPDX-License-Identifier: AGPL-3.0-only
// 5..8 rows (--step-opts up-wide8): vj_m5n_up_lat_wide_m4 for more rows.
#define VJ_GEMV_ROWS 2
#define VJ_UP_WIDE vj_m5n_up_lat_wide_m6
#define VJ_UP_ROWS 6u
#include "ops/kernels/m5n/vj_m5n_up_wide_body.hiph"
#define VJ_UP_WIDE vj_m5n_up_lat_wide_m8
#define VJ_UP_ROWS 8u
#include "ops/kernels/m5n/vj_m5n_up_wide_body.hiph"
