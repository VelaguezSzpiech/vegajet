// SPDX-License-Identifier: AGPL-3.0-only
// vj_m5n_set with four row groups in flight per pass: half the dependent round trips, more registers.
#define VJ_GEMV_BURST 4
#include "ops/kernels/m5n/vj_m5n_set.hip"
