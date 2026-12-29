// SPDX-License-Identifier: AGPL-3.0-only
// Launches of the draft step in which some groups do a second, independent job (vj_hy41_draft_duo.hip): launches of one queue never overlap, groups of one launch do.
// Every body is the one of the launch that it replaces; the check below says that no part reads or writes what another part writes.
//   start       copy of the block's inputs | norm of the bonus row | norm of the anchor's hidden row | embedding half of slot 0 (its token IS the bonus)
//   qa_append   norm of the absorbed query | cache rows of the block
//   bound_conf  bounds of a slot | its confidence
//   results     tokens | confidences | status, into pinned memory
#pragma once
#include "core/hy41_draft.hpp"
#include "core/hy41_draft_gpu.hpp"
#include "core/hy41_draft_screen.hpp"
namespace vegajet::hy41::draft {
struct DraftStartKA { DraftCopyKA copy; NormKA n[3]; };                 // groups: words / 256, then one for each norm
struct DraftQaAppendKA { NormKA n; AppendKA a; };                       // groups: n.M, then a.M
struct DraftBoundConfKA { HsBoundKA b; ConfKA c; };                     // groups: rows / 256, then one
struct DraftResultsKA { DraftCopyKA c[3]; };                            // three groups, at most 256 words each
static_assert(sizeof(DraftStartKA) == 168 && sizeof(DraftQaAppendKA) == 88 && sizeof(DraftBoundConfKA) == 112 && sizeof(DraftResultsKA) == 72);
}  // namespace vegajet::hy41::draft
