// SPDX-License-Identifier: AGPL-3.0-only
// Run the actual HIP body under the cooperative Wave64 emulator. The reference
// uses signed nibbles (no XOR or sum correction), scalar K and v3's XOR tree.
#include "vjt_emu.hpp"
#include "ops/kernels/vj_ds41_verify_gu_woa_v3.hpp"
#include <random>
#include <type_traits>

namespace vjverify::dev {
using namespace vjt_emu;
inline srd_t make_srd(uint64_t a) { return srd(reinterpret_cast<const void*>(a)); }
template<unsigned> uint4 ld_b128(srd_t p, unsigned off) { return ld128(p, off, 0); }
template<unsigned> unsigned ld_b16(srd_t p, unsigned off) { return ld16(p, off, 0); }
template<class T> T* gptr(uint64_t a) { return reinterpret_cast<T*>(a); }
inline float h2f(unsigned h) { return f16(uint16_t(h)); }
inline int half_dot(unsigned a, unsigned b, uint4 x, int d) {
    a ^= 0x88888888u;
    b ^= 0x88888888u;
    d = dot4(a & 0x0f0f0f0fu, x.x, d);
    d = dot4((a >> 4) & 0x0f0f0f0fu, x.y, d);
    d = dot4(b & 0x0f0f0f0fu, x.z, d);
    return dot4((b >> 4) & 0x0f0f0f0fu, x.w, d);
}
inline int dot_q4_bias_lo(uint4 w, uint4 x) { return half_dot(w.x, w.y, x, 0); }
inline int dot_q4_bias_hi(uint4 w, uint4 x, int d) { return half_dot(w.z, w.w, x, d); }
inline float sum8(float v) {
    for (int k : {4, 2, 1}) v += swizzle_xor(v, k);
    return v;
}
inline bool corrupt = false;
inline int swizzle(int v, unsigned mask) {
    if (mask != 0x401f) std::abort();
    return int(exchange(v, g_cur ^ 16));
}
inline int dpp(int v, unsigned op, unsigned rows, unsigned banks, bool) {
    if (op != 0x128 || rows != 15 || banks != 15) std::abort();
    return int(exchange(v, (g_cur & ~15) | ((g_cur + (corrupt ? 7 : 8)) & 15)));
}
} // namespace vjverify::dev

#define VJ_V_DEV inline
#define __global__
#define __shared__ static
#define __launch_bounds__(n)
#define __builtin_amdgcn_sched_barrier(n) ((void)0)
#define __builtin_amdgcn_fence(a, b) ((void)0)
#define __builtin_amdgcn_readfirstlane(v) (v) // used only for the wave index
#define __builtin_amdgcn_ds_swizzle swizzle
#define __builtin_amdgcn_mov_dpp dpp
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
#include "ops/kernels/vj_ds41_verify_woa_pair12.hip"
#pragma GCC diagnostic pop

namespace p = vjverify::pair12;
namespace v3 = vjverify::v3;
static_assert(p::shape_ok(12, 1024, 4096) && !p::shape_ok(11, 1024, 4096) &&
              !p::shape_ok(12, 1016, 4096) && !p::shape_ok(12, 1024, 2048) && !p::shape_ok(12, 0, 4096));

template<class T> bool check(unsigned rows, bool corrupt, bool full = false) {
    constexpr unsigned groups = 3, nb = 128, m = 12;
    constexpr bool fp32 = std::is_same_v<T, float>;
    const unsigned blocks = rows * groups * nb, stride = groups * rows + 7;
    std::mt19937 rng(0x41906);
    std::vector<uint32_t> w(blocks * 4 + blocks / 2);
    for (auto& word : w) word = rng();
    auto* scales = reinterpret_cast<uint8_t*>(w.data() + blocks * 4);
    for (unsigned i = 0; i < blocks; ++i) {
        uint16_t h = (i % 41 == 0) ? 1 : uint16_t(0x1400 + rng() % 8192);
        std::memcpy(scales + i * 2, &h, 2);
    }
    std::vector<v3::Q8Block> x(groups * m * nb);
    for (auto& q : x) {
        q.scale = float(rng() % 10000) * 0.00001f;
        q.sum = 0;
        for (auto& c : q.q) { c = uint8_t(rng()); q.sum += 8 * int8_t(c); }
    }
    std::vector<T> got(m * stride + 16, T(123)), ref(got);
    v3::WoAArgs a{{uintptr_t(x.data()), uintptr_t(w.data()), uintptr_t(got.data()), m, rows,
                    4096, groups * 4096, stride, fp32 ? 2u : 0u}, uintptr_t(x.data())};
    // Default CTest: full small grid and first/last WGs at production stride.
    // --full additionally covers every interior WG of the production grid.
    gridDim = {rows / p::kRows, groups, 1};
    vjverify::dev::corrupt = corrupt;
    for (unsigned g = 0; g < groups; ++g) {
        for (unsigned bx = 0; bx < gridDim.x; ++bx) {
            if (!full && bx && bx + 1 != gridDim.x) continue;
            blockIdx = {bx, g, 0};
            vjt_emu::run_block(p::kThreads, [&] { p::vj_woa_w4_verify_pair12(a); });
            for (unsigned t = 0; t < m; ++t) for (unsigned r = 0; r < p::kRows; ++r) {
                const unsigned row = g * rows + bx * p::kRows + r;
                float lane[64]{};
                for (unsigned b = 0; b < nb; ++b) {
                    const unsigned wb = row * nb + b;
                    const auto& q = x[(g * m + t) * nb + b];
                    int d = 0;
                    for (unsigned k = 0; k < 32; ++k)
                        d += vjverify::q4_code(w[wb * 4 + k / 8], k) * int8_t(q.q[vjverify::perm_nibble(k)]);
                    uint16_t h;
                    std::memcpy(&h, scales + wb * 2, 2);
                    float& z = lane[b % 64];
                    z = std::fma(float(d), vjverify::f16_to_f32(h) * q.scale, z);
                }
                for (unsigned k = 32; k; k >>= 1)
                    for (unsigned j = 0; j < k; ++j) lane[j] += lane[j + k];
                if constexpr (fp32) ref[t * stride + row] = lane[0];
                else {
                    const unsigned bits = __float_as_uint(lane[0]);
                    ref[t * stride + row] = uint16_t((bits + 32767 + ((bits >> 16) & 1)) >> 16);
                }
            }
        }
    }
    unsigned mismatches = 0;
    for (size_t i = 0; i < ref.size(); ++i) mismatches += std::memcmp(&got[i], &ref[i], sizeof(T)) != 0;
    const unsigned outputs = (full ? gridDim.x : 2) * p::kRows * groups * m;
    std::printf("pair12 rows=%u %s outputs=%u corrupt_DPP=%d mismatches=%u\n", rows, fp32 ? "FP32" : "BF16",
                outputs, corrupt, mismatches);
    return (mismatches != 0) == corrupt;
}
int main(int argc, char** argv) {
    const bool full = argc == 2 && !std::strcmp(argv[1], "--full");
    if (argc != 1 && !full) return 2;
    return check<float>(32, false) && check<uint16_t>(32, false) && check<float>(1024, false, full) &&
           check<uint16_t>(1024, false, full) && check<float>(32, true) ? 0 : 1;
}
