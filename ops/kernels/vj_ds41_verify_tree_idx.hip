// SPDX-License-Identifier: AGPL-3.0-only
// W87 Lane 4 tree-verify compressor/indexer/commit object (VJ_DS41_VERIFY_TREE=1). Same source as
// vj_ds41_verify_idx_m (VJ_DS41_CSA_PART=7); the linear batched kernels are compiled out here.
#define VJ_VERIFY_TREE 1
#define VJ_DS41_CSA_PART 7
#include "vj_ds41_csa.hip"
