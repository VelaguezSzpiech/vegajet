// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/q4/q4_abi_attn.hpp"
namespace vegajet::q4 {
// saved = 0: the state is written on every check, exactly like verify_quad.
// Otherwise the records of GdnReplayKA are shared with the plain path: the
// matrix in ssm_state plus up to three rank-one updates per head. A tag names
// the position after its last update. Accepted drafts that still stand in
// pend_* follow it, so tag == position of the check - pend_n.
struct GdnCheckKA { LinAttnStepKA a; uint64_t saved; };
struct GdnCheckHalfKA { LinAttnStepKA a; uint64_t saved, half; };  // half as in GdnHalfKA, records always kept
struct GdnCheckFlushKA { GdnFlushKA f; uint64_t pend_n; };
}
