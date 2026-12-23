// SPDX-License-Identifier: AGPL-3.0-only
// Draft head over the whole vocabulary (--draft-screen 1): a 1-bit copy of this rank's output rows picks 192 candidates,
// whose logits are then computed from the Q8 rows with the bits of the full product; the best two go to the host.
#pragma once
#include <stdint.h>

namespace vegajet::m5n {

inline constexpr uint32_t kDraftScreenWgs = 96, kDraftCands = 2 * kDraftScreenWgs;  // two per workgroup

// Once at load; grid rows, block 256. A row is 24 chunks of 128 columns: sign bits and the mean magnitude.
struct DraftPackKA {
    const int8_t* wq; const uint16_t* wd;  // [rows][3072], fp16 [rows][96]
    uint32_t* wbits;   // [rows][96]
    uint16_t* wscale;  // fp16 [rows][24]
    uint32_t rows;
};
struct DraftScreenKA {  // grid kDraftScreenWgs, block 256
    const uint32_t* wbits; const uint16_t* wscale;
    const float* x;      // [3072]
    uint32_t* cand_ids;  // [kDraftCands] local rows, 0xFFFFFFFF: none
    uint32_t rows;
};
struct DraftRerankKA {  // grid kDraftCands / 4, block 256
    const int8_t* wq; const uint16_t* wd;
    const float* x;
    const uint32_t* cand_ids;
    float* cand_logits;  // [kDraftCands]
};
struct DraftTop2KA {  // grid 1, block 64
    const uint32_t* cand_ids; const float* cand_logits;
    uint32_t* out;  // {bits of the logit, base + row} of the best and of the second; ties: lower row
    uint32_t base;
};

}  // namespace vegajet::m5n
