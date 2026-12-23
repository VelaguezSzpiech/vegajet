// SPDX-License-Identifier: AGPL-3.0-only
// Judge warm A/B (run --universal --warm-arms): may a code object be hot-swapped under resident state?
//
// Reject load-time or one-shot kernel changes even though the judge restores a
// pre-run checkpoint of mutable arenas, host state and peer mailboxes. The name
// check alone cannot establish that per-run kernels are stateless. The judge
// also requires a fresh cold confirmation before promoting a warm win.
#pragma once

#include <cstdlib>
#include <string>
#include <unordered_set>
#include <vector>

namespace vegajet::kfd {

using KernelSet = std::unordered_set<std::string>;

// Empty string = swappable; otherwise the reason a cold reload is required.
inline std::string swap_refusal(const std::string& module, const std::vector<std::string>& module_kernels,
                                const KernelSet& load, const std::vector<KernelSet>& runs) {
    const char* allow_dyn = std::getenv("VJ_HOTSWAP_ALLOW_DYNAMIC_M");
    const bool skip_partial_run = allow_dyn && allow_dyn[0] == '1';
    for (const auto& k : module_kernels) {
        if (load.count(k)) return "module " + module + " changed and its kernel " + k + " ran while the model loaded";
        if (skip_partial_run) continue;
        size_t seen = 0;
        for (const auto& r : runs) seen += r.count(k);
        if (seen != 0 && seen != runs.size())
            return "module " + module + " changed and its kernel " + k + " ran in " + std::to_string(seen) + " of " +
                   std::to_string(runs.size()) + " runs (one-shot state would survive the swap)";
    }
    return {};
}

}  // namespace vegajet::kfd
