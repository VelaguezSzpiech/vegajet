// SPDX-License-Identifier: AGPL-3.0-only
// The host writes StepInputs (embedding, rotation tables, Engram rows) into pinned memory. Kernels that read it there cross PCIe for every
// access, because that memory is uncached: MEASURED begin 8.1 against 2.5 us, engram_rows 10.0 / 4.8, query_norm 6.0 / 3.8.
// card_inputs_patch: one copy launch at the head of a finished list, and every other launch reads the copy on its own card. Same bytes, same results.
#pragma once
#include "core/hy41_step.hpp"
#include <cstring>
#include <vector>
namespace vegajet::hy41 {
constexpr uint32_t kInputWords = sizeof(StepInputs) / 4u;
static_assert(sizeof(StepInputs) % 4u == 0u);
struct HostWord { size_t launch; uint32_t off; uint64_t at; };           // argument word `off` of a launch points `at` bytes into the host range
// Every argument word of a list that points into [base, base + bytes).
template <class List, class Get> inline std::vector<HostWord> host_words(const List& list, uint64_t base, uint64_t bytes, Get launch_of) {
    std::vector<HostWord> r;
    for (size_t i = 0; i < list.size(); ++i) {
        const Launch& x = launch_of(list[i]);
        for (uint32_t o = 0; o + 8u <= x.bytes; o += 8u) {
            uint64_t v;
            std::memcpy(&v, x.ka + o, 8);
            if (v >= base && v - base < bytes) r.push_back({i, o, v - base});
        }
    }
    return r;
}
inline bool reads_inputs(const char* k) {                                // the kernels known to take an address of StepInputs (the last two carry it unread)
    for (const char* n : {"vj_hy41_begin", "vj_hy41_engram_rows", "vj_hy41_query_norm", "vj_hy41_split_norm", "vj_hy41_split_norm_log", "vj_hy41_absorb", "vj_hy41_q8s_kb_loop", "vj_hy41_q8_k_exact_32",
                          "vj_hy41_q8_ks16_64", "vj_hy41_q8_ks16_32", "vj_hy41_q8_k8", "vj_hy41_index_store", "vj_hy41_index_query", "vj_hy41_beside", "vj_hy41_lin_qk", "vj_hy41_lin_beside", "vj_hy41_lin_query", "vj_hy41_core2_win", "vj_hy41_core2_spr",
                          "vj_hy41_engram_apply", "vj_hy41_engram_parallel"}) if (!std::strcmp(k, n)) return true;
    return false;
}
// False and the list untouched: a kernel that is not on the list above, an address outside, or nothing to move.
template <class List> inline bool card_inputs_patch(List& target, uint64_t host, uint64_t card, uint64_t bytes = sizeof(StepInputs)) {   // bytes: only this first part is copied, what lies behind stays in host memory
    if (!bytes || (bytes & 3u) || bytes > sizeof(StepInputs) || target.empty() || !host || !card || (card & 3u) || (card < host + sizeof(StepInputs) && host < card + sizeof(StepInputs))) return false;
    List list = target;
    const auto words = host_words(list, host, bytes, [](const auto& p) -> const Launch& { return p.x; });
    if (words.empty()) return false;
    for (const HostWord& w : words) {
        Launch& x = list[w.launch].x;
        if (!reads_inputs(x.kernel)) return false;
        const uint64_t v = card + w.at;
        std::memcpy(x.ka + w.off, &v, 8);
    }
    auto first = list[0];
    const uint32_t copy_words = uint32_t(bytes / 4u);
    const CopyKA k{card, host, copy_words};
    first.x = {};
    first.x.kernel = "vj_hy41_copy"; first.x.what = "inputs"; first.x.gx = (copy_words + 255u) / 256u; first.x.gy = 1u; first.x.block = 256u;
    first.x.bytes = sizeof k; first.x.layer = target[0].x.layer;
    std::memcpy(first.x.ka, &k, sizeof k);
    first.barrier = true; first.covers = 0;
    list[0].barrier = true;                                              // everything after it waits for the copy
    list.insert(list.begin(), first);
    target = std::move(list);
    return true;
}
}  // namespace vegajet::hy41
