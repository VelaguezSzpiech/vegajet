// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/vm_engine.hpp"

namespace vegajet::vmengine {
using HostRecurrentSnapshot = std::vector<std::vector<std::vector<uint8_t>>>;
inline bool restore_host_recurrent(Backend& be, const Replica& r, const HostRecurrentSnapshot& snap,
                                   std::string* why) {
    // Validate the entire snapshot before changing even the first rank.
    const auto reject = [&] {
        if (why) *why = "incompatible host recurrent snapshot";
        return false;
    };
    if (r.ranks.empty() || r.st.size() != r.ranks.size() || snap.size() != r.ranks.size()) return reject();
    for (size_t t = 0; t < r.ranks.size(); ++t) {
        const auto& regs = r.st[t].recurrent_regions;
        if (r.ranks[t] >= be.ranks() || regs.size() != snap[t].size()) return reject();
        for (size_t j = 0; j < regs.size(); ++j) {
            const auto& [va, bytes] = regs[j];
            if (!va || !bytes || bytes != snap[t][j].size() || va > UINT64_MAX - bytes) return reject();
        }
    }
    for (size_t t = 0; t < r.ranks.size(); ++t) {
        const auto& regs = r.st[t].recurrent_regions;
        for (size_t j = 0; j < regs.size(); ++j) {
            const auto& [va, bytes] = regs[j];
            if (!be.upload(r.ranks[t], va, snap[t][j].data(), bytes, why)) return false;
        }
    }
    return true;
}
} // namespace vegajet::vmengine
