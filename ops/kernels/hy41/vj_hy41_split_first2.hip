// SPDX-License-Identifier: AGPL-3.0-only
// split_r2: vj_hy41_split_first with the shared gate/up product as third segment. Launches without barrier do not overlap on our queue, groups of one launch do.
#define VJ_SPLIT_SHARED 1
#include "ops/kernels/hy41/vj_hy41_split_first.hip"
