// SPDX-License-Identifier: AGPL-3.0-only
// Host build of the m5n device sources for tools/m5n tests: m5n_emu_launch(name, args, grid, block).
#define M5N_EMU
#include "vj_m5n_moe.hip"
#if __has_include("vj_m5n_attn.hip")
#include "vj_m5n_attn.hip"
#endif

#define M5N_K(fn, T) \
    if (!strcmp(name, #fn)) { T a; memcpy(&a, args, sizeof a); emu::launch(gx, gy, gz, block, [&] { fn(a); }); return 0; }

extern "C" int m5n_emu_launch(const char* name, const void* args, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t block) {
#include "emu_kernels.inc"
    return 1;
}
