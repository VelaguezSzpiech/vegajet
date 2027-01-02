// SPDX-License-Identifier: AGPL-3.0-only
// Expert gate/up and expert down of one row in ONE launch (switch join64, needs gu64 and down64). Kernel: vj_hy41_join.hip.
// Groups 0 .. 767: vj_hy41_gu_s64, expert by expert. Groups 768 .. 1535: vj_hy41_down_x64, expert by expert; a wave asks for table and weights, then waits for the two
// tiles (128 activations) it reads. The card hands groups out in order of their number, so every gate/up group has its place before the first down group, and gate/up waits
// for nobody: a down group can never keep out what it waits for. A wait ends after 0.2 s, or at once when status is set; it then sets status 1 and the wave goes on with
// what is there (all addresses stay legal), because its partner wave needs it at the barrier.
// ready: u32[16][4] tiles ended (0..2) of each quarter of an expert's activations, then [64] = ended tiles of down. The last of the 24 sets all 65 to zero: at that point
// every down group has read its inputs. Zero before the first step.
#pragma once
#include "ops/kernels/hy41/vj_hy41_down_x64_abi.hpp"
namespace vegajet::hy41 {
constexpr uint32_t kJoinAbi = 0x4a4f494eu, kJoinGuGroups = 768u, kJoinGroups = kJoinGuGroups + kDownX64Groups, kJoinThreads = 128u, kJoinReadyWords = 65u, kJoinReadyBytes = 512u;
struct alignas(8) JoinKA {
    uint64_t gate, ids, u, gate_part, a, gate_sync;      // as GuLutArgs
    uint64_t down, wt, down_part, down_sync, out;        // as DownX64Args
    uint64_t ready, status;
    uint32_t gate_stride, down_stride;
    float clamp;
    uint32_t abi;
};
static_assert(sizeof(JoinKA) == 120);
inline const char* join_kernel(uint32_t gf, uint32_t uf, uint32_t df) {
    if (gf == 23u && uf == 23u && df == 23u) return "vj_hy41_join_23_23";
    if (gf == 21u && uf == 21u && df == 23u) return "vj_hy41_join_21_23";
    if (gf == 18u && uf == 18u && df == 21u) return "vj_hy41_join_18_21";
    if (gf == 22u && uf == 18u && df == 21u) return "vj_hy41_join_2218_21";
    if (gf == 22u && uf == 22u && df == 21u) return "vj_hy41_join_22_21";
    if (gf == 22u && uf == 22u && df == 18u) return "vj_hy41_join_22_18";
    if (gf == 16u && uf == 16u && df == 18u) return "vj_hy41_join_16_18";
    return nullptr;
}
}  // namespace vegajet::hy41
