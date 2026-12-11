// SPDX-License-Identifier: AGPL-3.0-only
// Judge warm A/B (run --universal --warm-arms): may a code object be hot-swapped under resident state?
//
// State a kernel builds can outlive the swap only if the kernel ran once (model load, first-generate lazy setup, a
// one-shot table build). Per-run work is rewritten by every sweep run, and each arm starts with an untimed warm-up run
// on the new code, so state written by per-run kernels is refreshed before anything is timed. A changed module is
// therefore swappable only if none of its kernels ran while the model loaded and every one of its kernels that ran
// during the previous arm ran in every one of that arm's runs. Anything else needs a cold reload.
//
// Limits: the check sees kernel names (every engine dispatch goes through Device::enqueue_kernel), not what a kernel
// writes; a per-run kernel that keeps first-call state would pass. The judge therefore treats a warm window as a
// screen and confirms every warm WIN with a cold window before it can promote (tools/vj_judge_rig.py evaluate).
#pragma once

#include <string>
#include <unordered_set>
#include <vector>

namespace vegajet::kfd {

using KernelSet = std::unordered_set<std::string>;

// Empty string = swappable; otherwise the reason a cold reload is required.
inline std::string swap_refusal(const std::string& module, const std::vector<std::string>& module_kernels,
                                const KernelSet& load, const std::vector<KernelSet>& runs) {
    for (const auto& k : module_kernels) {
        if (load.count(k)) return "module " + module + " changed and its kernel " + k + " ran while the model loaded";
        size_t seen = 0;
        for (const auto& r : runs) seen += r.count(k);
        if (seen != 0 && seen != runs.size())
            return "module " + module + " changed and its kernel " + k + " ran in " + std::to_string(seen) + " of " +
                   std::to_string(runs.size()) + " runs (one-shot state would survive the swap)";
    }
    return {};
}

}  // namespace vegajet::kfd
