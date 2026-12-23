// SPDX-License-Identifier: AGPL-3.0-only
// Fallback macro AR (non-V5). AR_OPT uses vj_ds41_verify_combine_v5_opt in compact.hsaco;
// this kernel remains unchanged with no atomic-ticket spin loops.
#define VJ_MACRO_COMBINE
#include "vj_ds41_verify_ar_post_m.hip"
