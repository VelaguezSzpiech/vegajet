// SPDX-License-Identifier: AGPL-3.0-only
// W87 Lane 4 tree-verify attention object (VJ_DS41_VERIFY_TREE=1): RoPE/ring tree twin plus the Split-KV CSA
// partial/reduce tree twins. Same sources as VJ_DS41_CSA_PART=6; the linear kernels are compiled out here and
// the linear objects are byte-identical with or without this lane (see vj_ds41_verify_tree.hpp).
#define VJ_VERIFY_TREE 1
#define VJ_DS41_CSA_PART 6
#include "vj_ds41_csa.hip"
