// SPDX-License-Identifier: AGPL-3.0-only
// Mixing site and the product behind it in one launch (core/hy41_site_next.hpp). Compile without -ffp-contract=off, as vj_hy41_site_duo.hip.
#define VJ_HY_SITE_NEXT
#include "ops/kernels/hy41/vj_hy41_q8s_loop.hiph"
#include "core/hy41_site_next.hpp"
#include "ops/kernels/hy41/vj_hy41_site_duo.hip"
