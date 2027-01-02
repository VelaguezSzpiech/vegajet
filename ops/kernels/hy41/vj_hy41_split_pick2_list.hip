// SPDX-License-Identifier: AGPL-3.0-only
// Choice of 16 for k rows and the list of the distinct experts of all rows in one launch: the group that is counted last makes the list.
// Compile with -ffp-contract=off.
#define VJ_SPLIT_ROWS 1
#define VJ_PICK_LIST 1
#include "ops/kernels/hy41/vj_hy41_split_pick2.hip"
