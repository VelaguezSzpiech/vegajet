// SPDX-License-Identifier: AGPL-3.0-only
// One-row steps (--step-opts up-wide1): vj_m5n_up_lat with 16 waves a group.
#define VJ_GEMV_ROWS 2
#define VJ_UP_WIDE vj_m5n_up_lat_wide_m1
#define VJ_UP_ROWS 1u
#include "ops/kernels/m5n/vj_m5n_up_wide_body.hiph"
