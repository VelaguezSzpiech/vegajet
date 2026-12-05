// SPDX-License-Identifier: AGPL-3.0-only
// HY4 Engram row hash on the host (llama.cpp hy-v4-flash.cpp engram_hash, one token at a time for decode).
#pragma once

#include "models/model_blueprints.hpp"

#include <cstdint>
#include <vector>

namespace vegajet::engram {

// Rows and validity of every lookup column of injecting layer `e` for the token `token` at position `pos`.
// history[i] is the token at position pos - 1 - i (most recent first); positions < 0 count as dead and are padded.
// n_gram = dims.engram_ngram, n_head = lookups / (n_gram - 1). ids / valid get n_cols = (n_gram - 1) * n_head.
void hash_token(const blueprint::EngramHash& h, uint32_t e, uint32_t n_gram, uint32_t n_head, int32_t token, int64_t pos,
                const int32_t* history, uint32_t n_history, std::vector<int32_t>* ids, std::vector<float>* valid);

}  // namespace vegajet::engram
