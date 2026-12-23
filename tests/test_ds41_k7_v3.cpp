// SPDX-License-Identifier: AGPL-3.0-only
// CPU schedule parity, not a test of gfx906 execution or PCIe coherency.
#include "ops/kernels/vj_ds41_k7_moe.hip"
#include "ops/kernels/vj_ds41_k7_v3.hpp"
#include "ops/kernels/vj_ds41_k7_v3_math.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace vegajet::ds41k7;
using namespace vjds41k7v3;
using Bytes = std::vector<uint8_t>;

struct Q8 {
    std::array<int8_t, 32> codes{};
    float scale = 0;
    int32_t sum = 0;
};

// Baseline enumerates the source elements consumed by each dot stripe. V3 instead
// enumerates the source lanes writing bytes, like the kernel's quant prologue.
Q8 quant(const float x[32], bool w4, bool paired) {
    Q8 q;
    if (!paired) {
        int8_t nat[32];
        k7_quant_block(x, nat, &q.scale, &q.sum);
        for (uint32_t j = 0; j < 8; ++j)
            for (uint32_t k = 0; k < 4; ++k)
                q.codes[4u*j + k] = nat[w4 ? k7_q4_elem(j, k) : k7_q3_elem(j, k)];
    } else {
        float m = 0.0f;
        for (uint32_t i = 0; i < 32; ++i) m = std::fmax(m, std::fabs(x[i]));
        q.scale = k7_q8_scale(m);
        const float inv = k7_q8_inv(m);
        for (uint32_t i = 0; i < 32; ++i) {
            const int32_t c = k7_q8_round(x[i], inv);
            q.codes[w4 ? k7_perm_nibble(i) : k7_perm_stripe(i)] = static_cast<int8_t>(c);
            q.sum += c;
        }
    }
    return q;
}

bool equal(const Q8& a, const Q8& b) {
    return a.codes == b.codes && a.sum == b.sum && std::memcmp(&a.scale, &b.scale, sizeof(float)) == 0;
}

template <class T>
T read(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

template <bool W4>
Bytes weights(uint32_t nblk, uint32_t rows, std::mt19937& rng) {
    Bytes ps(rows * nblk * (W4 ? 18u : 14u));
    for (auto& b : ps) b = static_cast<uint8_t>(rng());
    for (uint32_t r = 0; r < rows; ++r) {
        auto* m = ps.data() + r * nblk * (W4 ? 18u : 14u) + nblk * (W4 ? 16u : 12u);
        for (uint32_t b = 0; b < nblk; b += W4 ? 1u : 2u) {
            const uint16_t s = k7_f32_to_f16((1u + rng() % 32u) / 2048.f);
            std::memcpy(m + 2u*b, &s, 2);
            if constexpr (!W4) {
                const uint16_t z = k7_f32_to_f16(static_cast<float>(rng() & 7u));
                std::memcpy(m + 2u*b + 2u, &z, 2);
            }
        }
    }
    return ps;
}

template <uint32_t Step>
float reduce_lanes(float (&a)[Step]) {
    for (uint32_t s = Step / 2u; s; s >>= 1)
        for (uint32_t i = 0; i < s; ++i) a[i] += a[i + s];
    return a[0];
}

template <bool W4, uint32_t Step>
float reference(const uint8_t* w, const std::vector<Q8>& x) {
    const uint32_t n = static_cast<uint32_t>(x.size());
    float a[Step]{};
    for (uint32_t lane = 0; lane < Step; ++lane) {
        for (uint32_t b = lane; b < n; b += Step) {
            uint32_t word[W4 ? 4 : 3];
            std::memcpy(word, w + b * sizeof(word), sizeof(word));
            int32_t d = 0;
            for (uint32_t j = 0; j < 8; ++j) {
                for (uint32_t k = 0; k < 4; ++k) {
                    const uint32_t e = W4 ? k7_q4_elem(j, k) : k7_q3_elem(j, k);
                    const int32_t v = W4 ? k7_q4_code(word[e/8u], e) : static_cast<int32_t>(k7_q3_code(word[0], word[1], word[2], e));
                    d += v * x[b].codes[4u*j + k];
                }
            }
            const auto* meta = w + n * sizeof(word) + (W4 ? b * 2u : (b / 2u) * 4u);
            float corrected = static_cast<float>(d);
            if constexpr (!W4) corrected -= k7_f16_to_f32(read<uint16_t>(meta + 2)) * static_cast<float>(x[b].sum);
            a[lane] = std::fma(k7_f16_to_f32(read<uint16_t>(meta)) * x[b].scale, corrected, a[lane]);
        }
    }
    return reduce_lanes(a);
}

template <bool W4, uint32_t Step>
Pair paired(const uint8_t* a, const uint8_t* b, const std::vector<Q8>& x) {
    const uint32_t n = static_cast<uint32_t>(x.size());
    float lane_a[Step]{}, lane_b[Step]{};
    for (uint32_t lane = 0; lane < Step; ++lane) {
        for (uint32_t k = lane; k < n; k += Step) {
            uint32_t w[2][4], str[2][8];
            const uint32_t off = code_offset<W4>(k), meta = meta_offset<W4>(n, k);
            std::memcpy(w[0], a + off, sizeof(w[0]));
            std::memcpy(w[1], b + off, sizeof(w[1]));
            for (uint32_t row = 0; row < 2; ++row) {
                if constexpr (W4) {
                    for (uint32_t j = 0; j < 8; ++j)
                        str[row][j] = ((w[row][j/2u] ^ 0x88888888u) >> ((j & 1u) * 4u)) & 0x0F0F0F0Fu;
                } else {
                    k7_q3_lanes(w[row][0], w[row][1], w[row][2], str[row]);
                }
            }
            int32_t da = 0, db = 0;
            for (uint32_t j = 0; j < 8; ++j) {
                for (uint32_t s = 0; s < 4; ++s) {
                    const int32_t q = x[k].codes[4u*j + s];
                    da += q * static_cast<int32_t>((str[0][j] >> (8u*s)) & 0xFFu);
                    db += q * static_cast<int32_t>((str[1][j] >> (8u*s)) & 0xFFu);
                }
            }
            const uint32_t ma = W4 ? read<uint16_t>(a + meta) : read<uint32_t>(a + meta);
            const uint32_t mb = W4 ? read<uint16_t>(b + meta) : read<uint32_t>(b + meta);
            lane_a[lane] = accum_dot<W4>(lane_a[lane], da, ma, x[k].scale, x[k].sum);
            lane_b[lane] = accum_dot<W4>(lane_b[lane], db, mb, x[k].scale, x[k].sum);
        }
    }
    return {reduce_lanes(lane_a), reduce_lanes(lane_b)};
}

float max_abs_err = 0.0f;
void compare(float a, float b) {
    VJ_CHECK(std::isfinite(a) && std::isfinite(b));
    max_abs_err = std::max(max_abs_err, std::fabs(a - b));
    VJ_CHECK(std::fabs(a - b) <= 1e-4f);
}

template <bool W4>
void project(uint32_t nblk, uint32_t inter, uint32_t rows, float route, std::mt19937& rng,
             const std::vector<float>& fr, std::vector<float>& baseline, std::vector<float>& candidate) {
    const uint32_t s = nblk * (W4 ? 18u : 14u), d = inter / 32u * (W4 ? 18u : 14u);
    const auto gate = weights<W4>(nblk, inter, rng), up = weights<W4>(nblk, inter, rng);
    std::vector<Q8> x0(nblk), x1(nblk), ea0(inter / 32u), ea1(inter / 32u);
    for (uint32_t b = 0; b < nblk; ++b) {
        x0[b] = quant(fr.data() + 32u*b, W4, false);
        x1[b] = quant(fr.data() + 32u*b, W4, true);
        VJ_CHECK(equal(x0[b], x1[b]));
    }
    for (uint32_t b = 0; b < inter / 32u; ++b) {
        float f0[32], f1[32];
        for (uint32_t r = 0; r < 32u; ++r) {
            const uint32_t off = (32u*b + r) * s;
            const float g = reference<W4, kKStepGu>(gate.data() + off, x0);
            const float u = reference<W4, kKStepGu>(up.data() + off, x0);
            const Pair v = paired<W4, kKStepGu>(gate.data() + off, up.data() + off, x1);
            compare(g, v.a);
            compare(u, v.b);
            f0[r] = k7_swiglu(g, u, 10.0f);
            f1[r] = k7_swiglu(v.a, v.b, 10.0f);
        }
        ea0[b] = quant(f0, W4, false);
        ea1[b] = quant(f1, W4, true);
        VJ_CHECK(equal(ea0[b], ea1[b]));
    }

    const auto down = weights<W4>(inter / 32u, rows, rng);
    if (route == 0.0f) return;  // A valid ID with zero route still ran GU.
#ifdef VJ_TEST_K7_V2
    const uint32_t tr = v2_tile_rows(rows);
#else
    const uint32_t tr = tile_rows(rows);
#endif
    std::vector<uint8_t> visited(rows);
    for (uint32_t r = 0; r < rows; ++r) baseline[r] += route * reference<W4, kKStepDown>(down.data() + r*d, ea0);
    for (uint32_t tile = 0, start = 0; start < rows; ++tile, start += tr) {
        VJ_CHECK(tile < vegajet::bar0::kFlagTiles);
        const uint32_t valid = std::min(tr, rows - start);
        for (uint32_t stripe = 0; stripe * kRowsPerWave < valid; ++stripe) {
            for (uint32_t lane = 0; lane < 64; lane += kKStepDown) {
                const uint32_t local = row_pair(stripe, lane);
                if (local >= valid) continue;
                VJ_CHECK(local + 1u < valid);
                const uint32_t r = start + local;
                const Pair v = paired<W4, kKStepDown>(down.data() + r*d, down.data() + (r+1u)*d, ea1);
                candidate[r] += v.a * route;
                candidate[r+1u] += v.b * route;
                ++visited[r]; ++visited[r+1u];
            }
        }
    }
    for (uint32_t r = 0; r < rows; ++r) VJ_CHECK(visited[r] == 1u);

    // Negative control: alter one activation word and ensure the paired down
    // arithmetic (not just the byte comparator) detects it.
    if (inter > 64u) {
        auto corrupt = ea1;
        std::fill(corrupt[0].codes.begin(), corrupt[0].codes.end(), 127);
        corrupt[0].sum = 32 * 127;
        corrupt[0].scale = 1.0f;
        const Pair broken = paired<W4, kKStepDown>(down.data(), down.data() + d, corrupt);
        const Pair clean = paired<W4, kKStepDown>(down.data(), down.data() + d, ea1);
        VJ_CHECK(std::fabs(broken.a - clean.a) > 1e-4f || std::fabs(broken.b - clean.b) > 1e-4f);
    }
}

void parity(uint32_t dim, uint32_t inter, bool shared_w4) {
    constexpr uint32_t tp = 3;
    const uint32_t half = dim / 2u;
    const uint32_t required = 2u * tp * dim * 2u;
    VJ_CHECK(vegajet::bar0::rx_fits(1u, tp, dim, 2u, required));
    VJ_CHECK(!vegajet::bar0::rx_fits(1u, tp, dim, 2u, required - 1u));
    std::vector<uint32_t> rx(2u*tp*half), want(tp*half);
    std::mt19937 rng(dim);
    for (uint32_t rank = 0; rank < tp; ++rank) {
        std::vector<float> fr(dim), a(dim), b(dim);
        for (uint32_t i = 32; i < dim; ++i) fr[i] = (static_cast<int32_t>(rng() % 257u) - 128) / 16.0f;
        for (uint32_t slot = 0; slot < kSlots; ++slot) {
            if (!k7_slot_active(slot == 3u ? -1 : static_cast<int32_t>(slot), 1.0f)) continue;
            const float rw = slot == 6u ? 1.0f : (slot == 2u ? 0.0f : (slot + 1u) / 19.0f);
            // Legacy runtime's shared bank is W4. Also exercise the paired Q3
            // decoder in the unweighted shared slot using the scalar Q3 oracle.
            if (slot == 6u && shared_w4) project<true>(dim/32u, inter, dim, rw, rng, fr, a, b);
            else project<false>(dim/32u, inter, dim, rw, rng, fr, a, b);
        }
        for (uint32_t p = 0; p < half; ++p) {
            compare(a[2u*p], b[2u*p]); compare(a[2u*p+1u], b[2u*p+1u]);
            want[rank*half + p] = k7_pack_pair_f16(a[2u*p], a[2u*p + 1u]);
            for (uint32_t epoch : {6u, 7u}) {
                const uint64_t i = k7_rx_word_index(epoch, tp, half, rank, 2u*p);
                rx.at(i) = k7_pack_pair_f16(b[2u*p], b[2u*p + 1u]);
                VJ_CHECK(rx[i] == want[rank*half + p]);
            }
        }
    }
    for (uint32_t epoch : {6u, 7u}) {
        const uint32_t bank = (epoch & 1u) * tp * half;
        for (uint32_t r = 0; r < dim; ++r) {
            const float f = k7_wire_reduce3(rx[bank + r/2u], rx[bank + half + r/2u], rx[bank + 2u*half + r/2u], r & 1u);
            auto h = [&](uint32_t rank) {
                return k7_f16_to_f32(static_cast<uint16_t>(want[rank*half + r/2u] >> (16u * (r & 1u))));
            };
            const float ref = (h(0u) + h(1u)) + h(2u);
            compare(f, ref);
            const float residual[4] = {0.01f * r, -0.02f * r, 0.04f * r, -0.08f * r};
            for (uint32_t k = 0; k < 4; ++k) {
                const float c[4] = {0.9f + 0.01f*k, 0.1f, 0.2f - 0.02f*k, -0.1f};
                const float post = 0.5f + 0.25f*k;
                float mix = c[0] * residual[0];
                for (uint32_t j = 1; j < 4; ++j) mix += c[j] * residual[j];
                compare(post * ref + mix, k7_hc_post_elem(f, residual[0], residual[1], residual[2], residual[3],
                                                         post, c[0], c[1], c[2], c[3]));
            }
        }
    }
}
}  // namespace

int main() {
    VJ_CHECK(tile_rows(5120u) == 80u && 5120u / tile_rows(5120u) == 64u);
    VJ_CHECK(tile_rows(1344u) == 22u && 1344u % 22u != 0u);
#ifdef VJ_TEST_K7_V2
    VJ_CHECK(v2_tile_rows(5120u) == 86u && (5120u + 85u) / 86u == 60u);
    // The raw Down maps three independently arriving producers to each
    // flag tile. Even the empty third producer of tile 59 must arrive.
    std::array<unsigned, 3> order{0,1,2};
    do {
        unsigned arrivals[60]{};
        for (unsigned epoch = 0; epoch < 2; ++epoch) {
            for (unsigned tile = 0; tile < 60; ++tile) {
                const unsigned valid = std::min(86u, 5120u - tile*86);
                std::vector<unsigned> ready(valid);
                unsigned publishes = 0;
                for (auto producer : order) {
                    const unsigned first = producer * 2 * kSlots;
                    const unsigned end = std::min(first + 2*kSlots, ((valid+15)/16)*kSlots);
                    for (unsigned wave = 0; wave < 8; ++wave)
                        for (unsigned unit = first + wave; unit < end; unit += 8)
                            for (unsigned lane = 0; lane < 64; lane += 8) {
                                const auto r = row_pair(unit/kSlots, lane);
                                if (r >= valid) continue;
                                VJ_CHECK(r/32 == producer);
                                ++ready[r]; ++ready[r+1];
                            }
                    if (++arrivals[tile] == 3) {
                        VJ_CHECK(std::all_of(ready.begin(), ready.end(), [](auto n) { return n == kSlots; }));
                        arrivals[tile] = 0;
                        ++publishes;
                    }
                }
                VJ_CHECK(publishes == 1);
            }
        }
    } while (std::next_permutation(order.begin(), order.end()));
    // Check round-robin work distribution, including an even partial tile.
    for (uint32_t valid : {2u, 16u, 70u, 86u}) {
        std::vector<uint32_t> seen(kSlots * valid);
        for (uint32_t wave = 0; wave < kThreads / 64; ++wave)
            for (uint32_t unit = wave; unit < ((valid + 15u) / 16u) * kSlots; unit += kThreads / 64)
                for (uint32_t lane = 0; lane < 64; lane += kKStepDown) {
                    const uint32_t row = row_pair(unit / kSlots, lane);
                    if (row >= valid) continue;
                    VJ_CHECK(row + 1u < valid);
                    ++seen[(unit % kSlots) * valid + row];
                    ++seen[(unit % kSlots) * valid + row + 1u];
                }
        VJ_CHECK(std::all_of(seen.begin(), seen.end(), [](auto n) { return n == 1u; }));
    }
#endif
    parity(5120, 768, true);    // production TP=3 shape, exact packed Q8/W4 shared + Q3 routed
    parity(1344, 320, false);   // K and spatial tails; scalar-Q3 oracle for the shared slot
    parity(64, 64, true);       // K shorter than a subwave
    std::printf("Paired K7 CPU parity: max_abs_err=%.9g, Q8 codes/scales/sums and TP=3 FP16 wire byte-exact\n", max_abs_err);
}
