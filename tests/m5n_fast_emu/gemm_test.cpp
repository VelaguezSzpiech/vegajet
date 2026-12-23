// SPDX-License-Identifier: AGPL-3.0-only
// The 32x32 Q8 prefill products on the CPU (one binary per kernel file: -DWIDE for vj_m5n_gemm_q8_wide.hip): every output
// byte against a plain loop that adds the 32-column blocks in the same order. gemm_test OUT also writes all outputs, so that
// the outputs of two kernel files can be compared. Checks the source, not the compiled GPU code.
#define M5N_EMU 1
#include <hip/hip_runtime.h>
#include <immintrin.h>
#include <algorithm>
#include <random>
struct alignas(8) float2 { float x, y; };
inline float2 make_float2(float x, float y) { return {x, y}; }
inline uint2 make_uint2(uint32_t x, uint32_t y) { return {x, y}; }
struct Rsrc { const char* p; };
#define __amdgpu_buffer_rsrc_t Rsrc
static uint64_t g_oob = 0;
template <class T>
T rsrc_load(Rsrc r, uint32_t voff, uint32_t soff) {
    T v{};
    const uint64_t at = uint64_t(voff) + soff;
    if (at + sizeof(T) <= 0x7fffffffull) memcpy(&v, r.p + at, sizeof(T));
    else ++g_oob;  // outside the buffer: zero, as on the card
    return v;
}
struct B128 { uint32_t v[4]; };
struct B64 { uint32_t v[2]; };
#define __builtin_amdgcn_make_buffer_rsrc(p, stride, n, flags) Rsrc{static_cast<const char*>(p)}
#define __builtin_amdgcn_raw_buffer_load_b128(r, v, s, aux) rsrc_load<B128>(r, v, s)
#define __builtin_amdgcn_raw_buffer_load_b64(r, v, s, aux) rsrc_load<B64>(r, v, s)
#define __builtin_amdgcn_raw_buffer_load_b32(r, v, s, aux) rsrc_load<uint32_t>(r, v, s)
#define __builtin_amdgcn_raw_buffer_load_b16(r, v, s, aux) rsrc_load<uint16_t>(r, v, s)
#define __builtin_amdgcn_raw_buffer_store_b32(x, r, v, s, aux) (void)(*reinterpret_cast<uint32_t*>(const_cast<char*>((r).p) + (v)) = (x))
#ifndef __builtin_amdgcn_sched_barrier
#define __builtin_amdgcn_sched_barrier(x) (void)0
#endif
#ifndef __builtin_amdgcn_mov_dpp
#define __builtin_amdgcn_mov_dpp(v, c, r, b, i) (abort(), (v))  // only the kernels that are not run here
#endif
#ifdef WIDE
#include "ops/kernels/m5n/vj_m5n_gemm_q8_wide.hip"
#define FP32 vegajet::m5n::vj_m5n_gemm_q8_wide
#define ROUTER vegajet::m5n::vj_m5n_router_gemm_wide
#define SK vegajet::m5n::vj_m5n_gemm_q8_wide_sk
#else
#include "ops/kernels/m5n/vj_m5n_gemm_q8.hip"
#define FP32 vegajet::m5n::vj_m5n_gemm_q8_32x32
#define ROUTER vegajet::m5n::vj_m5n_router_gemm_bf16_sk4
#define SK vegajet::m5n::vj_m5n_gemm_q8_32x32_sk
#endif
int main(int argc, char** argv) {
    FILE* f = argc > 1 ? fopen(argv[1], "wb") : nullptr;
    struct Case { uint32_t M, N, K, xpad, sk; };
    const Case cases[] = {{32, 96, 3072, 0, 1}, {32, 64, 3072, 0, 2}, {32, 64, 1632, 1440, 4}, {32, 70, 1376, 32, 3}, {17, 33, 1632, 0, 4},
                          {1, 40, 704, 0, 1}, {5, 32, 704, 64, 2}, {31, 65, 4096, 0, 3}, {32, 32, 32, 0, 1}, {32, 64, 1536, 0, 4}, {16, 32, 96, 0, 1}};
    int bad = 0;
    std::mt19937 rng(7);
    for (const Case& c : cases) {
        const uint32_t xld = c.K + c.xpad, B = c.K / 32;
        std::vector<int8_t> w(size_t(c.N) * c.K), x(size_t(c.M) * xld);
        std::vector<uint16_t> wd(size_t(c.N) * B);
        std::vector<float> xs(size_t(c.M) * (xld / 32)), y(size_t(c.sk) * c.M * c.N, -77.f);
        for (auto& v : w) v = int8_t(int(rng() % 255) - 127);
        for (auto& v : x) v = int8_t(int(rng() % 255) - 127);
        for (auto& v : wd) v = uint16_t((rng() & 0x83ff) | ((8 + rng() % 8) << 10));
        for (auto& v : xs) v = float(rng() % 10007 + 1) * 1.7e-6f;
        const vegajet::m5n::GemmQ8KA a{w.data(), wd.data(), x.data(), xs.data(), y.data(), nullptr, c.N, c.K, c.M, xld, c.N, c.sk};
        emu::launch((c.M + 31) / 32, (c.N + 31) / 32, c.sk, 128, [&] { c.sk > 1 ? SK(a) : FP32(a); });
        const uint32_t per = ((B + 1) / 2 + c.sk - 1) / c.sk * 2;
        size_t diff = 0;
        for (uint32_t s = 0; s < c.sk; ++s)
            for (uint32_t m = 0; m < c.M; ++m)
                for (uint32_t n = 0; n < c.N; ++n) {
                    float acc = 0;
                    for (uint32_t b = s * per; b < std::min(B, (s + 1) * per); ++b) {
                        int d = 0;
                        for (uint32_t k = b * 32; k < b * 32 + 32; ++k) d += int(w[size_t(n) * c.K + k]) * int(x[size_t(m) * xld + k]);
                        const float sc = _cvtsh_ss(wd[size_t(n) * B + b]) * xs[size_t(m) * (xld / 32) + b];
                        acc = fmaf(sc, float(d), acc);
                    }
                    diff += memcmp(&acc, &y[(size_t(s) * c.M + m) * c.N + n], 4) != 0;
                }
        printf("gemm M %u N %u K %u x_ld %u sk %u: %zu of %zu differ\n", c.M, c.N, c.K, xld, c.sk, diff, y.size());
        bad += diff != 0;
        if (f) fwrite(y.data(), 4, y.size(), f);
    }
    for (const uint32_t M : {32u, 13u, 1u}) {  // the router product: columns 1, 0, 3, 2, 5, .. of each quarter
        const uint32_t N = M == 13 ? 24 : 64, K = M == 1 ? 256 : 3072;
        std::vector<uint16_t> w(size_t(N) * K);
        std::vector<float> x(size_t(M) * K), y(size_t(4) * M * N, -77.f);
        for (auto& v : w) v = uint16_t((rng() & 0x80ff) | ((0x3a + rng() % 6) << 8));
        for (auto& v : x) v = (float(rng() % 20011) - 10005.f) * 1.3e-4f;
        const vegajet::m5n::RouterGemmKA a{w.data(), x.data(), y.data(), N, K, M, 0u};
        emu::launch((M + 31) / 32, (N + 15) / 16, 4, 128, [&] { ROUTER(a); });
        size_t diff = 0;
        for (uint32_t s = 0; s < 4; ++s)
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t n = 0; n < N; ++n) {
                    float acc = 0;
                    for (uint32_t i = 0; i < K / 4; ++i) {
                        const uint32_t k = s * (K / 4) + (i ^ 1u), u = uint32_t(w[size_t(n) * K + k]) << 16;
                        float wf;
                        memcpy(&wf, &u, 4);
                        acc = fmaf(wf, x[size_t(m) * K + k], acc);
                    }
                    diff += memcmp(&acc, &y[(size_t(s) * M + m) * N + n], 4) != 0;
                }
        printf("router M %u N %u K %u: %zu of %zu differ\n", M, N, K, diff, y.size());
        bad += diff != 0;
        if (f) fwrite(y.data(), 4, y.size(), f);
    }
    if (f) fclose(f);
    printf("gemm: %d bad cases\n", bad);
    return bad != 0;
}
