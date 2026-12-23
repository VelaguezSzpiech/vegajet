// SPDX-License-Identifier: AGPL-3.0-only
// CPU schedule/codec emulation against an independent token-major scalar oracle.
// This does not execute AMD ISA; resource and ABI checks run on the gfx906 ELFs.
#include "core/ds41_shard_attn_tp3.hpp"
#include "core/ds41_woa_tp3.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "ops/kernels/vj_ds41_verify_gu_woa_v3.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <vector>

namespace {
using namespace vjverify;
namespace v3 = vjverify::v3;
using Codes = std::array<int8_t, 32>;
struct Q8 { Codes q; float scale; int32_t sum; };
struct Weight { uint32_t w[4]; float scale, zero; };

Q8 quant_ref(const float* x) {
    float amax = 0;
    for (uint32_t j = 0; j < 32; ++j) amax = std::max(amax, std::abs(x[j]));
    const float inv = amax ? 127.0f / amax : 0;
    Q8 q{{}, amax * (1.0f / 127.0f), 0};
    for (uint32_t j = 0; j < 32; ++j) {
        q.q[j] = static_cast<int8_t>(std::clamp(std::nearbyint(x[j] * inv), -127.0f, 127.0f));
        q.sum += q.q[j];
    }
    return q;
}

Q8 quant_v3(const float* x) {
    float amax = 0;
    for (uint32_t j = 0; j < 32; ++j) amax = std::max(amax, std::abs(x[j]));
    Q8 q{{}, q8_scale(amax), 0};
    for (uint32_t j = 0; j < 32; ++j) {
        q.q[j] = static_cast<int8_t>(q8_round(x[j], q8_inv(amax)));
        q.sum += q.q[j];
    }
    return q;
}

v3::Q8Block pack_x(const Q8& x, bool w4, int sum_factor) {
    v3::Q8Block out{};
    out.scale = x.scale;
    out.sum = x.sum * sum_factor;
    for (uint32_t j = 0; j < 32; ++j) out.q[w4 ? perm_nibble(j) : perm_stripe(j)] = static_cast<uint8_t>(x.q[j]);
    return out;
}

float fma_ref(const Weight& w, bool w4, const Q8& x, float acc) {
    int dot = 0;
    for (uint32_t j = 0; j < 32; ++j) {
        const int c = w4 ? q4_code(w.w[j / 8], j) : static_cast<int>(q3_code(w.w[0], w.w[1], w.w[2], j));
        dot += c * x.q[j];
    }
    return std::fma(w.scale * x.scale, w4 ? float(dot) : float(dot) - w.zero * float(x.sum), acc);
}

float fma_v3(const Weight& w, bool w4, const v3::Q8Block& x, float acc, int sum_factor) {
    uint32_t words[8];
    if (w4) {
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t biased = w.w[i] ^ 0x88888888u;
            words[2 * i] = biased & 0x0f0f0f0fu;
            words[2 * i + 1] = (biased >> 4) & 0x0f0f0f0fu;
        }
    } else q3_lanes(w.w[0], w.w[1], w.w[2], words);
    int dot = 0;
    for (uint32_t j = 0; j < 32; ++j) dot += int((words[j / 4] >> (8 * (j % 4))) & 255u) * int(int8_t(x.q[j]));
    return std::fma(w.scale * x.scale, w4 ? float(dot - sum_factor * x.sum) : float(dot) - w.zero * float(x.sum), acc);
}

template <size_t N> float reduce(std::array<float, N> x) {
    // Lane 0's XOR tree, in the same order as the kernel.
    for (uint32_t d = N / 2; d; d >>= 1)
        for (uint32_t i = 0; i < d; ++i) x[i] += x[i + d];
    return x[0];
}

void putQ8(Q8 q, bool w4, bool actual, Q8& out) {
    out.scale = q.scale;
    out.sum = q.sum;
    for (uint32_t j = 0; j < 32; ++j) {
        uint32_t index = 0;
        if (actual) index = w4 ? perm_nibble(j) : perm_stripe(j);
        else {
            while ((w4 ? q4_elem(index / 4, index % 4) : q3_elem(index / 4, index % 4)) != j) ++index;
        }
        out.q[index] = q.q[j];
    }
}

void gu_case(uint32_t M, bool cp, bool fused, bool inactive, uint32_t kmin) {
    constexpr uint32_t B = v3::kGuBlocks, E = 16, R = 32, K = kVerifyRouted;
    std::mt19937 rng(123u + M);
    std::vector<int32_t> ids(M * K);
    std::vector<float> probs(M * K);
    for (uint32_t t = 0; t < M; ++t) {
        // Include both same-token duplicate slots and cross-token owners,
        // and ensure M6 crosses the schedule's 18-pair word boundary.
        const int32_t expert[K] = {0, 1, 0, static_cast<int32_t>(2 + t), -1, static_cast<int32_t>(8 + t)};
        for (uint32_t j = 0; j < K; ++j) {
            ids[t * K + j] = inactive ? -1 : expert[j];
            probs[t * K + j] = (ids[t * K + j] < 0) ? 0.0f : float(9u - j) / 32.0f;
        }
    }
    const auto original = ids;
    if (cp) {
        vjcoprune::Config cfg;
        cfg.enabled = true;
        cfg.k_min = kmin;
        cfg.max_unique = 3;
        cfg.w_min = 0.12f;
        vjcoprune::HostOutput out;
        VJ_CHECK(vjcoprune::select_host(ids.data(), probs.data(), E, K, M, cfg, out));
        for (uint32_t p = 0; p < ids.size(); ++p) if (!out.admitted[p]) ids[p] = -1;
        VJ_CHECK(ids != original);
    }
    std::vector<std::array<float, 32>> x(M * B);
    std::vector<Q8> xq(M * B);
    std::vector<v3::Q8Block> packed[2];
    for (auto& plane : packed) plane.resize(xq.size());
    for (size_t i = 0; i < x.size(); ++i) {
        for (float& v : x[i]) v = i % 31u ? float(int32_t(rng() % 129u) - 64) / 16.0f : 0.0f;
        xq[i] = quant_ref(x[i].data());
        for (uint32_t codec = 0; codec < 2; ++codec)
            packed[codec][i] = pack_x(fused ? quant_v3(x[i].data()) : xq[i], codec != 0, 1);
    }
    const uint32_t np = M * K;
    std::vector<Weight> w((E + 1) * 2 * R * B);
    for (auto& wt : w) {
        for (uint32_t& word : wt.w) word = static_cast<uint32_t>(rng());
        wt.scale = f16_to_f32(static_cast<uint16_t>(0x1c00u + rng() % 1024u));
        wt.zero = f16_to_f32(static_cast<uint16_t>(0x4200u + rng() % 1024u));
    }
    const auto weight = [&](uint32_t e, uint32_t ph, uint32_t r, uint32_t b) -> const Weight& {
        return w[((e * 2 + ph) * R + r) * B + b];
    };
    std::vector<std::array<float, R>> ref(M * kVerifySlots), got(ref);
    for (auto& row : got) row.fill(NAN);
    std::set<int32_t> expected_ids;
    for (uint32_t t = 0; t < M; ++t) {
        for (uint32_t s = 0; s <= K; ++s) {
            const bool shared = s == K;
            const int32_t id = shared ? E : ids[t * K + s];
            if (id < 0) continue;
            expected_ids.insert(id);
            for (uint32_t r = 0; r < R; ++r) {
                float z[2];
                for (uint32_t ph = 0; ph < 2; ++ph) {
                    std::array<float, 32> lane{};
                    for (uint32_t b = 0; b < B; ++b) lane[b % 32] = fma_ref(weight(id, ph, r, b), shared, xq[t * B + b], lane[b % 32]);
                    z[ph] = reduce(lane);
                }
                const float g = std::min(z[0], 10.0f);
                ref[t * kVerifySlots + s][r] = g / (1 + std::exp(-g)) * std::clamp(z[1], -10.0f, 10.0f);
            }
        }
    }
    size_t reads = 0;
    std::set<int32_t> owners;
    for (uint32_t u = 0; u <= np; ++u) {
        const auto slot = v3::make_slot(ids.data(), np, u);
        if (slot.expert < 0) continue;
        const bool shared = u == np;
        const int32_t id = shared ? E : slot.expert;
        VJ_CHECK(owners.insert(id).second);
        for (uint32_t h = 0; h < 8; ++h) for (uint32_t r = h; r < R; r += 8) {
            float z[2][v3::kMaxM] = {};
            for (uint32_t ph = 0; ph < 2; ++ph) {
                std::array<float, 32> lane[v3::kMaxM]{};
                for (uint32_t b = 0; b < B; ++b) {
                    const Weight& wt = weight(id, ph, r, b);
                    ++reads;
                    for (uint32_t t = 0; t < M; ++t)
                        if (shared || slot.mask(t))
                            lane[t][b % 32] = fma_v3(wt, shared, packed[shared][t * B + b], lane[t][b % 32], 8);
                }
                for (uint32_t t = 0; t < M; ++t) z[ph][t] = reduce(lane[t]);
            }
            for (uint32_t t = 0; t < M; ++t) {
                const float v = vswiglu(z[0][t], z[1][t], 10);
                if (shared) got[t * kVerifySlots + K][r] = v;
                for (uint32_t s = 0; s < K; ++s)
                    if (slot.mask(t) & (1u << s)) got[t * kVerifySlots + s][r] = shared ? 0.0f : v;
            }
        }
    }
    VJ_CHECK(expected_ids == owners && reads == owners.size() * 2 * R * B);
    for (size_t p = 0; p < got.size(); ++p) {
        for (uint32_t j = 0; j < R; ++j) VJ_CHECK(std::abs(got[p][j] - ref[p][j]) <= 1e-4f);
        Q8 lhs{}, rhs{};
        const bool w4 = p % kVerifySlots == K;
        putQ8(quant_v3(got[p].data()), w4, true, lhs);
        putQ8(quant_ref(ref[p].data()), w4, false, rhs);
        VJ_CHECK(lhs.q == rhs.q && std::memcmp(&lhs.scale, &rhs.scale, 4) == 0 && lhs.sum == rhs.sum);
        if (p == K) {
            // Negative control: a corrupted activation image must fail the byte check.
            lhs.q[3] ^= 1;
            VJ_CHECK(lhs.q != rhs.q);
        }
    }
}

// TP=3, with rank-local scales following the complete local code plane. Use
// real K=4096 on the head/group path and a partial wave K tail on row strips.
void woa_case(uint32_t M, bool row_shard) {
    using namespace vegajet;
    constexpr uint32_t G = 8, H = 64;
    const uint32_t dg = row_shard ? 2080u : 4096u, nb = dg / 32u;
    const uint32_t global_r = row_shard ? 128u : 13u;
    const uint32_t o_stride = G * dg + 32u, out_stride = G * global_r + 11u;
    std::mt19937 rng(400 + M);
    for (uint32_t rank = 0; rank < 3; ++rank) {
        const auto hs = shard_attn_tp3::head_slice(H, 3, rank);
        const auto gs = row_shard ? shard_attn_tp3::GroupSpan{0, G} : shard_attn_tp3::groups_touched(G, H, hs);
        const auto rs = row_shard ? woa_tp3::r_slice(global_r, 3, rank) : woa_tp3::Span{0, global_r};
        const uint32_t R = static_cast<uint32_t>(rs.size()), B = gs.size() * R * nb;
        const uint32_t scale_base = B * 16u;
        std::vector<uint8_t> image(B * 18u);
        const auto gen = [&](uint32_t g, uint32_t r, uint32_t b) {
            Weight w{};
            const uint32_t i = (g * global_r + r) * nb + b;
            for (uint32_t j = 0; j < 4; ++j) w.w[j] = (i ^ (j * 51347u)) * 2654435761u;
            w.scale = f16_to_f32(static_cast<uint16_t>(0x1400u + i % 1024u));
            return w;
        };
        for (uint32_t g = 0; g < gs.size(); ++g) for (uint32_t r = 0; r < R; ++r) for (uint32_t b = 0; b < nb; ++b) {
            const Weight w = gen(gs.begin + g, static_cast<uint32_t>(rs.begin) + r, b);
            const uint32_t i = (g * R + r) * nb + b;
            const uint16_t s = f32_to_f16(w.scale);
            std::memcpy(&image[i * 16u], w.w, 16);
            std::memcpy(&image[scale_base + i * 2u], &s, 2);
        }
        std::vector<uint16_t> o(M * o_stride, 0x7fc0u);
        for (uint32_t t = 0; t < M; ++t) for (uint32_t g = 0; g < gs.size(); ++g) for (uint32_t k = 0; k < dg; ++k) {
            const uint32_t head = (gs.begin + g) * (H / G) + k / (dg / (H / G));
            const uint16_t bits = static_cast<uint16_t>(0x3e00u + rng() % 256u + 0x8000u * (rng() & 1u));
            o[t * o_stride + (gs.begin + g) * dg + k] = row_shard || (head >= hs.begin && head < hs.end) ? bits : 0u;
        }
        const uint16_t* src = o.data() + gs.begin * dg;
        const auto read = [](const uint16_t* p) {
            std::array<float, 32> v{};
            for (uint32_t j = 0; j < 32; ++j) {
                const uint32_t u = uint32_t(p[j]) << 16;
                std::memcpy(&v[j], &u, 4);
            }
            return v;
        };
        std::vector<v3::Q8Block> tiles(gs.size() * M * nb);
        for (uint32_t g = 0; g < gs.size(); ++g) for (uint32_t t = 0; t < M; ++t) for (uint32_t b = 0; b < nb; ++b) {
            const auto v = read(src + t * o_stride + g * dg + b * 32u);
            tiles[v3::woa_block(g, t, b, M, nb)] = pack_x(quant_v3(v.data()), true, 8);
        }
        std::vector<float> dst(M * out_stride, NAN);
        bool caught_bad_scale_plane = false;
        size_t loads = 0;
        for (uint32_t g = 0; g < gs.size(); ++g) for (uint32_t wg = 0; wg < (R + 7) / 8; ++wg)
            for (uint32_t wave = 0; wave < 4; ++wave) for (uint32_t rr = 0; rr < 2; ++rr) {
                const uint32_t r = wg * 8 + wave + rr * 4;
                if (r >= R) continue;
                std::array<float, 64> lanes[v3::kMaxM]{};
                for (uint32_t b = 0; b < nb; ++b) {
                    Weight w{};
                    uint16_t sc;
                    const uint32_t i = v3::woa_weight_block(g, r, b, R, nb);
                    std::memcpy(w.w, &image[i * 16u], 16);
                    std::memcpy(&sc, &image[scale_base + i * 2u], 2);
                    w.scale = f16_to_f32(sc);
                    ++loads;
                    for (uint32_t t = 0; t < M; ++t) {
                        float& z = lanes[t][b % 64];
                        const auto& q = tiles[v3::woa_block(g, t, b, M, nb)];
                        z = fma_v3(w, true, q, z, 1);
                        if (i == 0 && t == 0) {
                            Weight corrupt = w;
                            corrupt.scale *= 2.0f;
                            caught_bad_scale_plane = std::abs(z - fma_v3(corrupt, true, q, 0, 1)) > 1e-4f;
                        }
                    }
                }
                for (uint32_t t = 0; t < M; ++t) dst[t * out_stride + g * R + r] = reduce(lanes[t]);
            }
        // Compare all rows, with scalar dots and independent global (group,row)
        // coordinates for weights. Quantize the reference input once per token.
        for (uint32_t t = 0; t < M; ++t) for (uint32_t g = 0; g < gs.size(); ++g) {
            std::vector<Q8> ref(nb);
            for (uint32_t b = 0; b < nb; ++b) ref[b] = quant_ref(read(src + t * o_stride + g * dg + b * 32u).data());
            for (uint32_t r = 0; r < R; ++r) {
                std::array<float, 64> lane{};
                for (uint32_t b = 0; b < nb; ++b)
                    lane[b % 64] = fma_ref(gen(gs.begin + g, static_cast<uint32_t>(rs.begin) + r, b), true, ref[b], lane[b % 64]);
                VJ_CHECK(std::abs(dst[t * out_stride + g * R + r] - reduce(lane)) <= 1e-4f);
            }
        }
        for (uint32_t t = 0; t < M; ++t) for (uint32_t i = gs.size() * R; i < out_stride; ++i)
            VJ_CHECK(std::isnan(dst[t * out_stride + i]));
        // The first K block may be masked by a head shard. The row-shard
        // fixture (no head masks) must detect the deliberate scale error.
        VJ_CHECK(loads == B && (!row_shard || caught_bad_scale_plane));
    }
}
} // namespace

int main() {
    unsetenv("VJ_DS41_VERIFY_GU_WOA_V3");
    VJ_CHECK(!vegajet::vmds41::verify_gu_woa_v3_on());
    for (const char* off : {"0", "off", "11"}) {
        setenv("VJ_DS41_VERIFY_GU_WOA_V3", off, 1);
        VJ_CHECK(!vegajet::vmds41::verify_gu_woa_v3_on());
    }
    setenv("VJ_DS41_VERIFY_GU_WOA_V3", "1", 1);
    VJ_CHECK(vegajet::vmds41::verify_gu_woa_v3_on());
    for (uint32_t M = 2; M <= 6; ++M) {
        for (bool fused : {false, true}) {
            gu_case(M, false, fused, false, 2);
            gu_case(M, true, fused, false, 2);
            gu_case(M, true, fused, false, 3);
        }
        gu_case(M, false, true, true, 2);
        woa_case(M, false);
        woa_case(M, true);
        std::printf("M=%u: GU Q8_1 exact; WoA TP3 group/row strips within 1e-4\n", M);
    }
}
