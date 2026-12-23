// SPDX-License-Identifier: AGPL-3.0-only
#ifdef NDEBUG
#undef NDEBUG
#endif
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#define VJ_DS41_RMS_QUANT_CPU_EMU 1
#define VJ_TM_CPU_TEST 1
#include "ops/kernels/vj_ds41_verify_dense_v5_m12.hip"
#include "ops/kernels/vj_ds41_verify_trunk_mega_pre.hip"
#include "ops/kernels/vj_ds41_rms_quant.hip"
// The device source declares its own mirror of the host spec ABI.
#define vjds41spec test_device_spec
#include "ops/kernels/vj_ds41_k7_moe.hip"
#undef vjds41spec
#include <algorithm>
#include <cassert>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

template <class T> uint64_t va(std::vector<T>& v) {
    return reinterpret_cast<uint64_t>(v.data());
}

// Exercise the actual MEGA issue strips against the existing v5 octet
// oracle. Include cancellation, negative codes and nonuniform scales.
struct Images { std::vector<float> gold, got; };
template <bool Q8, unsigned K = Q8 ? 160 : 64> Images replay(unsigned M, unsigned n, bool second) {
    namespace tb = vjds41trunk_b;
    constexpr unsigned words = Q8 ? 8 : 4, scales = Q8 ? 1 : 2;
    constexpr unsigned fmt = Q8 ? vjdensev3::kW4A8 : vjdensev3::kW4A4;
    std::mt19937 rng(718 + n + M);
    std::vector<unsigned> w(n * K * 4), x(M * K * words);
    std::vector<uint16_t> ws(n * K);
    std::vector<float> xs(M * K * scales), gold(M * n), got(M * n);
    for (auto& v : w)
        v = rng();
    for (auto& v : x)
        v = rng();
    for (auto& v : ws)
        v = 0x2000 + rng() % 4096;
    for (auto& v : xs)
        v = (1 + rng() % 1024) / 8192.f;
    vjtm::Post a{va(w), va(ws), 0,   0, va(x), va(xs),        va(gold),       0,     n,
                 0,     K * 32, fmt, 0, M,     K * words * 4, K * scales * 4, n * 4, 0};
    std::vector<unsigned> decoy(n * K * 4);
    if (second) {
        a.w_b = a.w_a; a.ws_b = a.ws_a; a.w_a = va(decoy);
        a.rows_b = n; a.y_b = va(got); a.y_b_tok_bytes = n * 4;
    }
    std::vector<float> sums(n * 8 * 12);
    for (unsigned base = 0; base < K; base += 16) {
        vjburst::Tile<fmt> tile{};
        for (unsigned t = 0; t < 192; ++t)
            vjburst::stage(tile, a, base, t);
        for (unsigned r = 0; r < n; ++r)
            for (unsigned k = 0; k < 16; k += 8)
                for (unsigned l = 0; l < 8; ++l) {
                    float partial[2][6];
                    float* dst = sums.data() + (r * 8 + l) * 12;
                    std::memcpy(partial, dst, sizeof partial);
                    vjburst::product(tile, tb::tb_make_srd(va(w)), tb::tb_make_srd(va(ws)), r * K + base + k + l, k + l,
                                     partial);
                    std::memcpy(dst, partial, sizeof partial);
                }
    }
    // Replay the actual shared-weight slices, including padded token slots.
    std::vector<float> projected(sums.size());
    auto staged = [&](auto width) {
        constexpr unsigned W = decltype(width)::value;
        constexpr unsigned blocks = Q8 ? vjpair::Tile<W>::span : vjdensev3::kBlocks<fmt>;
        std::conditional_t<Q8, vjpair::Tile<W>, vjdensev3::Stage<W, fmt>> tile{};
        auto weights = tb::tb_make_srd(second ? a.w_b : a.w_a);
        auto scales = tb::tb_make_srd(second ? a.ws_b : a.ws_a);
        for (unsigned base = 0; base < K; base += blocks) {
            for (unsigned t = 0; t < (Q8 ? 192 : 1024); ++t) {
                if constexpr (Q8) vjtm::pre_stage(tile, a, t, base);
                else vjtm::stage<W, fmt>(tile, a, base, t);
            }
            for (unsigned r = 0; r < n; ++r)
                for (unsigned l = 0; l < 8; ++l) {
                    float acc[W];
                    float* dst = projected.data() + (r * 8 + l) * 12;
                    std::memcpy(acc, dst, sizeof acc);
                    unsigned block = r * K + base + l;
                    if constexpr (Q8) {
                        auto first = vjpair::fetch<fmt>(weights, scales, block);
                        vjtm::pre_product(tile, first, weights, scales, block, l, M, acc);
                        if (M <= 4) assert(acc[4] == 0 && acc[5] == 0);
                    } else vjtm::product<W, fmt>(tile, weights, scales, block, l, acc);
                    std::memcpy(dst, acc, sizeof acc);
                }
        }
    };
    if (!Q8 && M == 2) {
        for (unsigned r = 0; r < n; ++r)
            for (unsigned l = 0; l < 8; ++l) {
                float* dst = projected.data() + (r * 8 + l) * 12;
                dst[0] = vjtm::strip<false, 8, true>(a, false, r, 0, 0, 0.f, l, dst + 1);
                for (unsigned base = 64; base < K; base += 32)
                    dst[0] = vjtm::strip<false, 4, true>(a, false, r, 0, base, dst[0], l, dst + 1);
            }
    } else if (M > 1) {
        if (M <= 6) staged(std::integral_constant<unsigned, 6>{});
        else staged(std::integral_constant<unsigned, 12>{});
    }
    for (unsigned m = 0; m < M; ++m) {
        for (unsigned r = 0; r < n; ++r) {
            float ref[8]{}, candidate[8]{};
            for (unsigned l = 0; l < 8; ++l) {
                ref[l] = sums[(r * 8 + l) * 12 + m];
                if (M > 1) candidate[l] = projected[(r * 8 + l) * 12 + m];
                else if constexpr (Q8) {
                    candidate[l] = vjtm::strip<true, 14>(a, second, r, 0, 0, 0.f, l);
                    for (unsigned base = 112; base < K; base += 16)
                        candidate[l] = vjtm::strip<true, 2>(a, second, r, 0, base, candidate[l], l);
                } else {
                    candidate[l] = vjtm::strip<false, K / 8>(a, false, r, 0, 0, 0.f, l);
                }
                assert(!std::memcmp(ref + l, candidate + l, 4));
            }
            for (unsigned d = 4; d; d /= 2)
                for (unsigned l = 0; l < d; ++l) candidate[l] += candidate[l + d];
            gold[m * n + r] = ((ref[0] + ref[4]) + (ref[2] + ref[6])) +
                              ((ref[1] + ref[5]) + (ref[3] + ref[7]));
            got[m * n + r] = candidate[0];
        }
    }
    assert(!std::memcmp(gold.data(), got.data(), gold.size() * 4));
    if (second) assert((vjtm::strip<true, 20>(a, false, 0, 0, 0, 0.f, 0) != sums[0]));
    return {std::move(gold), std::move(got)};
}

// Independent, scalar lane tree and byte packing, not the CPU row emulator.
static std::vector<float> normalized(const float* x, const float* gamma, unsigned n) {
    float ss[64]{};
    for (unsigned i = 0; i < n; ++i) ss[i % 64] = std::fma(x[i], x[i], ss[i % 64]);
    for (unsigned d = 32; d; d /= 2)
        for (unsigned i = 0; i < d; ++i) ss[i] += ss[i + d];
    float inv = 1.f / std::sqrt(ss[0] / n + 1e-20f);
    std::vector<float> out(n);
    for (unsigned i = 0; i < n; ++i) out[i] = x[i] * inv * gamma[i];
    for (unsigned lane = 0; lane < 64; ++lane) {
        float panel[4]{};
        for (unsigned c = lane; c < n; c += 64)
            assert(vjrmsq::panel_value(panel, x, gamma, c / 32, c, inv) == out[c]);
    }
    return out;
}

static void last_arriver(unsigned m, Images& q, Images& kv, unsigned mode) {
    std::vector<float> gamma(1280), out(m * 1280), tail(m * 512), scales(m * 80);
    std::vector<int8_t> codes(m * 1280);
    for (unsigned i = 0; i < gamma.size(); ++i) gamma[i] = (i % 19 + 1) / 16.f;
    vjtm::Pre f{};
    f.dense.M = m;
    f.rms.rows[0] = {{va(q.got), va(gamma), va(out), va(codes), va(scales), 1280, mode, 1e-20f, 0, 0},
                     5120, 5120, mode ? 1280u : 640u, mode ? 160u : 320u};
    f.rms.rows[1] = {{va(kv.got), va(gamma), va(tail), 0, 0, 512, 2, 1e-20f, 0, 0}, 2048, 2048, 0, 0};
    unsigned ticket = 0, calls = 0;
    for (unsigned wg = 0; wg < 76; ++wg) {
        const unsigned old = ticket;
        ticket = (ticket + 1) % 76;
        if (old != 75) continue;
        for (unsigned wave = 0; wave < 3; ++wave)
            vjtm::continuation(f, wave, [&](const auto& row) {
                ++calls;
                vjrmsq::vj_ds41_rms_quant_cpu(row);
            });
    }
    assert(!ticket && calls == 2 * m);
    auto matches = [&] {
        for (unsigned t = 0; t < m; ++t) {
            auto x = normalized(q.gold.data() + t * 1280, gamma.data(), 1280);
            auto y = normalized(kv.gold.data() + t * 512, gamma.data(), 512);
            if (!std::equal(x.begin(), x.end(), out.begin() + t * 1280) ||
                !std::equal(y.begin(), y.end(), tail.begin() + t * 512)) return false;
            for (unsigned b = 0; b < 40; ++b) {
                const unsigned block = t * 40 + b;
                float peak = 0;
                for (unsigned i = 0; i < 32; ++i) peak = std::max(peak, std::abs(x[b * 32 + i]));
                const float cap = mode ? 127.f : 7.f, scale = peak * (1.f / cap);
                int sum = 0;
                for (unsigned i = 0; i < 32; ++i) {
                    const int code = std::lrint(x[b * 32 + i] * (peak ? cap / peak : 0.f));
                    sum += code;
                    unsigned k = block * 32 + i;
                    if (mode ? codes[k] != code : ((unsigned(codes[k / 2]) >> (4 * (i % 2))) & 15) != unsigned(code & 15))
                        return false;
                }
                if (scales[block * (2 - mode)] != scale || (!mode && scales[2 * block + 1] != scale * sum)) return false;
            }
        }
        return true;
    };
    assert(matches());
    codes[0] ^= 1;
    assert(!matches());
    codes[0] ^= 1;
    tail.back() += 1.f;
    assert(!matches());
}

// Packed half-wave GU and octet down, versus natural-order signed nibbles.
// A different source block per lane catches permutation and bias mistakes.
template <unsigned Width, unsigned Steps>
static float w4(const float* x, unsigned seed, bool reference, bool corrupt = false) {
    using namespace vegajet::ds41k7;
    float lanes[Width]{};
    for (unsigned b = 0; b < Width * Steps; ++b) {
        const float* src = x + b * 32;
        const float weight_scale = float(1 + b % 7) / 1024;
        unsigned w[4];
        for (auto& word : w) word = (seed = seed * 1664525u + 1013904223u);
        float scale;
        int dot = 0;
        if (reference) {
            float peak = 0;
            for (unsigned i = 0; i < 32; ++i) peak = std::max(peak, std::abs(src[i]));
            scale = peak * (1.f / 127);
            for (unsigned i = 0; i < 32; ++i) {
                int nib = (w[i / 8] >> (4 * (i % 8))) & 15;
                dot += (nib < 8 ? nib : nib - 16) * std::lrint(src[i] * (peak ? 127.f / peak : 0.f));
            }
        } else {
            int8_t codes[32], packed[32];
            int sum;
            k7_quant_block(src, codes, &scale, &sum);
            for (unsigned i = 0; i < 32; ++i) packed[k7_perm_nibble(i)] = codes[i];
            if (corrupt && !b) ++sum;
            for (unsigned j = 0; j < 8; ++j)
                for (unsigned k = 0; k < 4; ++k)
                    dot += int(((w[j / 2] ^ 0x88888888u) >> (8 * k + 4 * (j % 2))) & 15) * packed[4 * j + k];
            dot -= 8 * sum;
        }
        lanes[b % Width] = std::fma(scale * weight_scale, float(dot), lanes[b % Width]);
    }
    for (unsigned d = Width / 2; d; d /= 2)
        for (unsigned i = 0; i < d; ++i) lanes[i] += lanes[i + d];
    return lanes[0];
}

static void shared_w4() {
    using namespace vegajet::ds41k7;
    float x[5120], act[768], ref[768];
    for (unsigned i = 0; i < 5120; ++i) x[i] = (int(i * 73 % 301) - 150) / 32.f;
    for (unsigned i = 0; i < 768; ++i) {
        float g = w4<32, 5>(x, i, false), u = w4<32, 5>(x, i + 768, false);
        float rg = w4<32, 5>(x, i, true), ru = w4<32, 5>(x, i + 768, true);
        assert(g == rg && u == ru);
        act[i] = k7_swiglu(g, u, 10.f);
        rg = std::min(rg, 10.f);
        ref[i] = rg / (1.f + std::exp(-rg)) * std::clamp(ru, -10.f, 10.f);
        assert(act[i] == ref[i]);
    }
    const float y = w4<8, 3>(act, 21, false), gold = w4<8, 3>(ref, 21, true);
    assert(y == gold && (w4<8, 3>(act, 21, false, true) != gold));
    for (unsigned mask = 0; mask < 64; ++mask) {
        float p[6]{}, sum = 0;
        for (unsigned i = 0; i < 6; ++i) {
            int id = mask & (1u << i) ? int(i) : -1;
            float weight = (i + 1) / 21.f;
            if (k7_slot_active(id, weight)) p[i] = weight * act[i];
            if (id >= 0) sum += weight * ref[i];
        }
        assert(k7_combine7(p[0], p[1], p[2], p[3], p[4], p[5], y) == sum + gold);
    }
}

int main() {
    // The inherited 76-WG grid contains 75 zipped WGs and a ticket-only tail.
    unsigned hits[1792]{};
    vjtm::Post shape{};
    shape.rows_a = 1280;
    shape.rows_b = 512;
    assert(vjsol::grid(shape) == 76 && vjsol::stream_grid(shape) == 75);
    for (unsigned wave = 0; wave < 3 * vjsol::stream_grid(shape); ++wave) {
        auto r = vjpair::route(wave, shape.rows_a, shape.rows_b);
        for (unsigned row = r.start; row < r.start + 8 && row < (r.second ? 512u : 1280u); ++row)
            ++hits[(r.second ? 1280 : 0) + row];
    }
    for (auto count : hits) assert(count == 1);
    for (unsigned m = 1; m <= 12; ++m) {
        auto q = replay<true>(m, 1280, false);
        auto kv = replay<true>(m, 512, true);
        for (unsigned mode : {0u, 1u}) last_arriver(m, q, kv, mode);
        replay<false>(m, 5120, false);
        replay<false, 96>(m, 5120, false);
        replay<false, 128>(m, 5120, false);
    }
    shared_w4();
}
