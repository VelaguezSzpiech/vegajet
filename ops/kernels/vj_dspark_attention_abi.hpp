// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstdint>

namespace vjdsparkattn {
inline constexpr unsigned kMaxQueries = 6;

struct Query {
    uint64_t q, out;
};

// One WG per (query, local head). All queries share exactly the same KV window
// and complete non-causal draft block. Only pos is patched between submissions.
struct alignas(8) BatchArgs {
    uint64_t window, block, sinks;
    uint32_t pos, block_rows, heads, queries;
    float scale;
    Query query[kMaxQueries];
};
static_assert(sizeof(BatchArgs) == 144);

struct alignas(8) BlockStoreArgs {
    uint64_t block, table;
    uint32_t pos, rows;
    uint64_t kv[kMaxQueries];
};
static_assert(sizeof(BlockStoreArgs) == 72);
}  // namespace vjdsparkattn
