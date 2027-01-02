// SPDX-License-Identifier: AGPL-3.0-only
// vj_hy41_split_pick2 with the ranking as loops (C512_STEP): the same bits from a few lines of code, with clocks.
#ifndef C512_STEP
#define C512_STEP 8
#endif
#define VJ_SPLIT_LOG 1
#ifndef VJ_PICK2_NAME
#define VJ_PICK2_NAME vj_hy41_split_pick3_log
#endif
#include "ops/kernels/hy41/vj_hy41_split_pick2.hip"
