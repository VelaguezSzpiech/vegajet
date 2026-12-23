// SPDX-License-Identifier: AGPL-3.0-only
// Launch arguments of the prompt-cache copies (vj_m5n_cache.hip).
#pragma once
#include <cstdint>

namespace vegajet::m5n {

inline constexpr uint32_t kCacheCopyGroup = 4096;  // bytes one workgroup moves per round

struct StateCopyKA { uint64_t dst, src; uint32_t bytes, pad; };  // bytes: a multiple of 16; grid (bytes / 4096, rounded up)
// Row pages between a chat's cache and the page pool; one workgroup per page. table: page numbers, two per workgroup
// (in the chat, in the pool). save: chat -> pool, else pool -> chat. page_bytes: a multiple of 16.
struct PageCopyKA { uint64_t chat, pool, table; uint32_t page_bytes, save; };

}  // namespace vegajet::m5n
