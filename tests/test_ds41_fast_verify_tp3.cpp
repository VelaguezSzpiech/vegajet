// SPDX-License-Identifier: AGPL-3.0-only
// Replay the bound dispatches captured by test_ds41_fast_verify.cpp. Mock VAs are
// checked before translating them to CPU storage. No device or model is needed.
#define VJ_VERIFY_DENSE_CPU_EMU
#include "ops/kernels/vj_ds41_verify_fast_dense_tile.hip"
#include "ops/kernels/vj_ds41_fused_math.hpp"
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace vegajet::vmengine {
namespace {
constexpr uint64_t batch(uint64_t offset) { return 0x400000 + 6 * offset; }

bool dense(const void* args, size_t bytes, uint32_t M, uint32_t rank) {
    using namespace vjfastdense;
    VerifyDenseTileArgs a{};
    if (bytes != sizeof a) return false;
    std::memcpy(&a, args, bytes);
    if (a.rows != 65 || a.cols != 32 || a.M != M || a.format != kQ8 || a.flags ||
        a.w != 0x820000 || a.ws != 0x830000 || a.x != batch(13312) || a.xs != batch(13568) ||
        a.y != batch(13824) || a.x_tok_bytes != 32 || a.xs_tok_bytes != 4 || a.y_tok_bytes != 260) return false;
    std::vector<int8_t> x(M * 32), w(65 * 32);
    std::vector<uint16_t> ws(65, 0x3800); // 0.5 in FP16
    std::vector<float> xs(M), y(M * 65, NAN), ref(y.size());
    for (size_t i = 0; i < x.size(); ++i) x[i] = int((i * 13 + rank) % 97) - 48;
    for (size_t i = 0; i < w.size(); ++i) w[i] = int((i * 7 + rank) % 83) - 41;
    for (uint32_t m = 0; m < M; ++m) {
        xs[m] = 0.03125f * (m + 1);
        for (uint32_t r = 0; r < a.rows; ++r) {
            int dot = 0;
            for (unsigned k = 0; k < 32; ++k) dot += w[32*r+k] * x[32*m+k];
            ref[65*m+r] = dot * (0.5f * xs[m]);
            int quad = 0;
            for (unsigned p = 0; p < 4; ++p) {
                uint32_t u[2], v[2];
                std::memcpy(u, &w[32*r+8*p], 8);
                std::memcpy(v, &x[32*m+8*p], 8);
                quad += dt_partial(a.format, u[0], u[1], v[0], v[1]);
            }
            if (quad != dot) return false;
        }
    }
    a.w = reinterpret_cast<uint64_t>(w.data()); a.ws = reinterpret_cast<uint64_t>(ws.data());
    a.x = reinterpret_cast<uint64_t>(x.data()); a.xs = reinterpret_cast<uint64_t>(xs.data());
    a.y = reinterpret_cast<uint64_t>(y.data());
    vj_verify_dense_tile_cpu(a, dense_tile_grid(a.rows));
    if (std::memcmp(y.data(), ref.data(), y.size()*4)) return false;
    y.back() += 1.f;
    return std::memcmp(y.data(), ref.data(), y.size()*4) != 0;
}

struct Hc {
    uint64_t x, fn, scale, base, pre_in, gamma, pre, post, comb, y, ybf16, yq8, yq8s, yq1, status;
    uint32_t n, dim, iters, flags;
    float hc_eps, norm_eps;
};
static_assert(sizeof(Hc) == 144);

// Same four independent FMA chains, 32-lane XOR tree and ordered eight-way
// final sum as the decode path. Only the storage of the collapsed row changes.
template<class Get> float inv_rms(uint32_t dim, float eps, Get get) {
    std::array<float, 256> partial{};
    for (unsigned t = 0; t < 256; ++t) {
        float q[4]{};
        for (unsigned i = t * 4; i < dim; i += 1024)
            for (unsigned j = 0; j < 4; ++j) {
                const float y = get(i+j);
                q[j] = std::fma(y, y, q[j]);
            }
        partial[t] = (q[0]+q[1]) + (q[2]+q[3]);
    }
    float sum = 0;
    for (unsigned b = 0; b < 256; b += 32) {
        for (unsigned s = 16; s; s >>= 1)
            for (unsigned i = 0; i < s; ++i) partial[b+i] += partial[b+i+s];
        sum += partial[b];
    }
    return 1.f / std::sqrt(sum / dim + eps);
}

bool hc(const void* args, size_t bytes, uint32_t M, uint32_t rank) {
    Hc a{};
    if (bytes != sizeof a) return false;
    std::memcpy(&a, args, bytes);
    const auto n = a.dim;
    if (n != 5120 || a.n != 1 || a.flags != 5 || bool(a.gamma) != (M == 6) || a.x != batch(32768) ||
        a.yq8 != batch(180224) || a.yq8s != batch(188416) ||
        a.pre_in != batch(11520) || a.y != batch(131072) || a.status != 0xb000) return false;
    std::vector<float> x(M * n * 4), pin(M * 4), out(n*M, NAN), ref(n*M), staged(n);
    for (size_t i = 0; i < x.size(); ++i) x[i] = (int((i*37 + rank) % 257) - 128) * 0.013f;
    for (size_t i = 0; i < pin.size(); ++i) pin[i] = (i+1) * 0.031f;
    for (unsigned m = 0; m < M; ++m) {
        Hc row = a;
        vjf::hc_verify_row(row, m);
        if (row.x != a.x + m*n*16 || row.pre_in != a.pre_in + m*16 || row.status != a.status + m*4 ||
            row.y != a.y + m*n*4 || row.pre != a.pre + m*16 || row.post != a.post + m*16 ||
            row.comb != a.comb + m*64 || row.ybf16 || row.yq8 != a.yq8 + m*n ||
            row.yq8s != a.yq8s + m*n/8 || row.yq1) return false;
        const float* p = &pin[4*m];
        const float* v = &x[4*m*n];
        for (unsigned i = 0; i < n; ++i)
            staged[i] = vjf::hc_pre_elem<true>(v, n, i, p);
        const float* q = &pin[(row.pre_in-a.pre_in)/4];
        const float* u = &x[(row.x-a.x)/4];
        auto stream = [&](unsigned i) {
            return vjf::hc_verify_collapse(q[0], q[1], q[2], q[3], u[i], u[n+i], u[2*n+i], u[3*n+i]);
        };
        const float old_inv = inv_rms(n, a.norm_eps, [&](unsigned i) { return staged[i]; });
        const float new_inv = inv_rms(n, a.norm_eps, stream);
        for (unsigned b = 0; b < n; b += 32) {
            float old_max = 0, new_max = 0, old_raw[32], new_raw[32];
            for (unsigned j = 0; j < 32; ++j) {
                const unsigned i = b+j;
                const float gamma = a.gamma ? 0.8f + 0.01f * (i % 31) : 1.f;
                ref[m*n+i] = (staged[i] * old_inv) * gamma;
                old_raw[j] = a.gamma ? ref[m*n+i] : staged[i];
                new_raw[j] = row.gamma ? (stream(i) * new_inv) * gamma : stream(i);
                out[(row.y-a.y)/4+i] = row.gamma ? new_raw[j] : new_raw[j] * new_inv;
                old_max = std::fmax(old_max, std::fabs(old_raw[j]));
                new_max = std::fmax(new_max, std::fabs(new_raw[j]));
            }
            const float os = vjf::q8_scale(old_max) * (a.gamma ? 1.f : old_inv);
            const float ns = vjf::q8_scale(new_max) * (row.gamma ? 1.f : new_inv);
            if (std::memcmp(&os, &ns, sizeof os)) return false;
            for (unsigned j = 0; j < 32; ++j)
                if (vjf::q8_code(old_raw[j], old_max) != vjf::q8_code(new_raw[j], new_max)) return false;
        }
    }
    if (std::memcmp(out.data(), ref.data(), out.size()*4)) return false;
    out.back() += 1.f;
    return std::memcmp(out.data(), ref.data(), out.size()*4) != 0;
}
} // namespace
bool replay_bound(uint64_t ko, const void* args, size_t bytes, uint32_t M, uint32_t rank) {
    return ko == 0xa007 ? hc(args, bytes, M, rank) : dense(args, bytes, M, rank);
}
} // namespace vegajet::vmengine
