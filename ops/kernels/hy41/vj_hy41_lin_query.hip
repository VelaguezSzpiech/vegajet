// SPDX-License-Identifier: AGPL-3.0-only
// vj_hy41_lin_beside (attention core, index_store, gate rows; same arguments, groups and bits) that asks for its query once and in one trip and
// for four rows of the final sum at a time. Switch @query, core/hy41_lin_step.hpp. Compile with -ffp-contract=off.
#define VJ_HY_LIN
#define VJ_HY_QUERY
#include "ops/kernels/hy41/vj_hy41_q8s_loop.hiph"
#include "core/hy41_lin.hpp"
#include "ops/kernels/hy41/vj_hy41_beside.hip"
