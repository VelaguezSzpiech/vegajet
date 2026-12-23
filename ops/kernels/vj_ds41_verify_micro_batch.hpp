#pragma once
#include "vj_ds41_spec_abi.hpp"

namespace vjmicro {
struct Row {
    vjds41spec::RmsQuantArgs base;
    uint32_t x, out, q, sc; // byte strides, including planner padding
};
struct Args { Row rows[2]; };
inline constexpr const char* kRmsSymbol = "vj_ds41_micro_rms";
inline constexpr const char* kAuxSymbol = "vj_ds41_micro_aux";
inline constexpr uint32_t kRmsKernargBytes = 160, kAuxKernargBytes = 160;
// More WGs per (row, token) so the tiny norm grid uses more of the 60 CUs.
// The kernel maps 8 WGs/token as 8 groups for a single row and 4+4 for the pair.
inline constexpr uint32_t kRmsWorkgroups = 8;
static_assert(sizeof(Args) == kRmsKernargBytes && sizeof(Args) == kAuxKernargBytes && alignof(Args) >= 8);
#ifdef __HIPCC__
__host__ __device__
#endif
inline vjds41spec::RmsQuantArgs at(const Row& r, uint32_t token) {
    auto a = r.base;
    a.x += uint64_t(token) * r.x;
    a.out += uint64_t(token) * r.out;
    a.q += uint64_t(token) * r.q;
    a.sc += uint64_t(token) * r.sc;
    return a;
}
} // namespace vjmicro
