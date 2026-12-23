// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstdint>

namespace vjds41seed {
inline constexpr const char* kSymbol = "vj_ds41_verify_seed";
inline constexpr const char* kQ8Symbol = "vj_ds41_verify_seed_q8";
inline constexpr const char* kBf16Symbol = "vj_ds41_verify_seed_bf16";
inline constexpr const char* kEngramRawSymbol = "vj_ds41_verify_enraw";
inline constexpr uint32_t kThreads = 256;
struct Args {
    uint64_t x, res, hc, premix;
    uint32_t cols, streams;
};
static_assert(sizeof(Args) == 40);
// VJ_DS41_VERIFY_ZERO_HOST=1: decode raw ggml Q8_0 token-embedding rows on the device and
// expand them into x/res/hc/premix (bit-exact with DecoderRegistry::decode_row_f32).
struct Q8Args {
    uint64_t q8, x, res, hc, premix;
    uint32_t cols, streams;
};
static_assert(sizeof(Q8Args) == 48);
// VJ_DS41_VERIFY_ZERO_HOST=1: decode raw assembled 264-byte Engram rows (dim fp8 + scales)
// into the fp32 [M][cols][dim] $en<L> batch image (bit-exact with decode_row_bf16).
struct EngramRawArgs {
    uint64_t src, dst;
    uint32_t M, cols, dim, row_bytes;
};
static_assert(sizeof(EngramRawArgs) == 32);

#ifdef __HIPCC__
__host__ __device__
#endif
inline uint32_t premix_word(uint32_t stream) { return stream ? 0u : 0x3f800000u; }
#ifdef __HIPCC__
__host__ __device__
#endif
inline constexpr uint64_t q8_row_bytes(uint32_t cols) { return uint64_t(cols / 32u) * 34u; }
#ifdef __HIPCC__
__host__ __device__
#endif
inline constexpr uint64_t bf16_row_bytes(uint32_t cols) { return uint64_t(cols) * 2u; }

// The legacy host transfers have ordered overwrite semantics. Only use the
// parallel initializer if all four batch images are disjoint.
inline bool disjoint(const Args& a, uint32_t m) {
    const uint64_t row = uint64_t(a.cols) * m * 4;
    const uint64_t addr[] = {a.x, a.res, a.hc, a.premix};
    const uint64_t size[] = {row, row, row * a.streams, uint64_t(m) * 16};
    if (!a.cols || (a.hc && !a.streams)) return false;  // a.x=0 is allowed for output-only Q8 seed
    for (unsigned i = 0; i < 4; ++i) {
        if (!addr[i]) continue;
        if (addr[i] % 4 || addr[i] > UINT64_MAX - size[i]) return false;
        for (unsigned j = 0; j < i; ++j)
            if (addr[j] && addr[i] < addr[j] + size[j] && addr[j] < addr[i] + size[i]) return false;
    }
    return true;
}
} // namespace vjds41seed
