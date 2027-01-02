// SPDX-License-Identifier: AGPL-3.0-only
// Choice of the experts and shared gate/up product in one launch: the choice is one group and reads no weights, card memory stands idle beside it.
// Launches of one queue do not overlap here (MEASURED, flow pair1), so the product comes as further groups of the same launch. Nobody waits for another group:
// group 0 waits for cells of the other cards only (sent by the launch before), the groups of the product wait for nothing.
// Compile with -ffp-contract=off.
#define VJ_PICK_GLU 1
#include "ops/kernels/hy41/vj_hy41_split_pick2.hip"
