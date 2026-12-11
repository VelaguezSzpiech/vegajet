// SPDX-License-Identifier: AGPL-3.0-only
// kfd::swap_refusal: which changed code objects the judge may hot-swap under resident state (warm Tier 3).
#include "core/kfd_swap_guard.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}
}  // namespace

int main() {
    using vegajet::kfd::KernelSet;
    using vegajet::kfd::swap_refusal;
    const std::vector<std::string> iq{"vj_vm_moe_iq_16", "vj_vm_moe_iq_22"};
    const KernelSet load{"kfd_memcpy_u32", "vj_repack"};
    const std::vector<KernelSet> runs{{"vj_vm_moe_iq_16", "vj_vm_ffn"}, {"vj_vm_moe_iq_16", "vj_vm_ffn"},
                                      {"vj_vm_moe_iq_16", "vj_vm_ffn"}};
    check(swap_refusal("vj_vm_moe_iq", iq, load, runs).empty(), "per-run kernels are swappable");
    check(swap_refusal("vj_vm_moe_iq", iq, load, {}).empty(), "first swap (no runs yet) checks load only");
    check(swap_refusal("vj_kfd_base", {"kfd_memcpy_u32"}, load, runs).find("while the model loaded") !=
              std::string::npos, "a kernel that ran during load refuses the swap");
    std::vector<KernelSet> lazy = runs;
    lazy[0].insert("vj_lazy_table");
    check(swap_refusal("vj_tables", {"vj_lazy_table"}, load, lazy).find("1 of 3 runs") != std::string::npos,
          "a one-shot kernel in the first run (lazy setup) refuses the swap");
    check(swap_refusal("vj_unused", {"vj_never_ran"}, load, runs).empty(), "a module that never ran is swappable");
    if (failures) return 1;
    std::puts("test_kfd_swap_guard: OK");
    return 0;
}
