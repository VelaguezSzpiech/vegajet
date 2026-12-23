// SPDX-License-Identifier: AGPL-3.0-only
// CPU schedule parity: original indexed K loops vs the device's paired offset traversal.
// This models gfx906 lane reductions and the BAR0 data format, not device execution/coherence.
#include "ops/kernels/vj_ds41_k7_moe.hip"
#include "ops/kernels/vj_ds41_k7_ultra.hpp"
#include "tests/test_common.hpp"

#include <array>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

using namespace vegajet::ds41k7;

namespace {
using Bytes = std::vector<uint8_t>;

struct QBlock {
    std::array<int8_t, 32> code{};
    float scale = 0;
    int32_t sum = 0;
};

// Verifies the two output permutations as well as the bytes actually passed to down.
template <bool Shared>
QBlock quant(const float x[32], bool ultra) {
    QBlock q;
    int8_t natural[32];
    if (!ultra) {
        k7_quant_block(x, natural, &q.scale, &q.sum);
        for (uint32_t j = 0; j < 8; ++j)
            for (uint32_t k = 0; k < 4; ++k)
                q.code[4 * j + k] = natural[Shared ? k7_q4_elem(j, k) : k7_q3_elem(j, k)];
    } else {
        float m = 0.f;
        for (uint32_t i = 0; i < 32; ++i) m = std::fmax(m, std::fabs(x[i]));
        q.scale = k7_q8_scale(m);
        const float inv = k7_q8_inv(m);
        for (uint32_t i = 0; i < 32; ++i) {
            const int32_t c = k7_q8_round(x[i], inv);
            q.code[Shared ? k7_perm_nibble(i) : k7_perm_stripe(i)] = static_cast<int8_t>(c);
            q.sum += c;
        }
    }
    return q;
}

bool equal(const QBlock& a, const QBlock& b) {
    return a.code == b.code && a.sum == b.sum && std::memcmp(&a.scale, &b.scale, sizeof(float)) == 0;
}

template <typename T>
T read(const Bytes& data, uint32_t off) {
    T v;
    VJ_CHECK(off + sizeof(v) <= data.size());
    std::memcpy(&v, data.data() + off, sizeof(v));
    return v;
}

template <bool Shared>
Bytes weights(uint32_t blocks, uint32_t stride, uint32_t rows, std::mt19937& rng) {
    Bytes bytes(rows * stride);
    for (auto& b : bytes) b = static_cast<uint8_t>(rng());
    for (uint32_t row = 0; row < rows; ++row) {
        const auto start = bytes.data() + row * stride + blocks * (Shared ? 16u : 12u);
        for (uint32_t b = 0; b < blocks; b += Shared ? 1u : 2u) {
            const uint16_t scale = k7_f32_to_f16((1u + rng() % 32u) / 512.f);
            std::memcpy(start + b * 2u, &scale, sizeof(scale));
            if constexpr (!Shared) {
                const uint16_t zp = k7_f32_to_f16(static_cast<float>(rng() & 7u));
                std::memcpy(start + b * 2u + 2u, &zp, sizeof(zp));
            }
        }
    }
    return bytes;
}

template <bool Shared>
float block(const Bytes& bytes, uint32_t code, uint32_t meta, const QBlock& x, float accum, bool ultra) {
    const uint32_t w0 = read<uint32_t>(bytes, code), w1 = read<uint32_t>(bytes, code + 4), w2 = read<uint32_t>(bytes, code + 8);
    int32_t dot = 0;
    if constexpr (Shared) {
        const uint32_t w[4] = {w0, w1, w2, read<uint32_t>(bytes, code + 12)};
        if (!ultra) {
            for (uint32_t j = 0; j < 8; ++j)
                for (uint32_t k = 0; k < 4; ++k) {
                    const uint32_t e = k7_q4_elem(j, k);
                    dot += k7_q4_code(w[e / 8], e) * x.code[4 * j + k];
                }
        } else {
            for (uint32_t j = 0; j < 8; ++j)
                for (uint32_t k = 0; k < 4; ++k)
                    dot += static_cast<int32_t>(((w[j / 2] ^ 0x88888888u) >> ((4 * (j & 1u)) + 8 * k)) & 15u) * x.code[4 * j + k];
            dot -= 8 * x.sum;
        }
    } else {
        uint32_t stripes[8];
        if (ultra) k7_q3_lanes(w0, w1, w2, stripes);
        for (uint32_t j = 0; j < 8; ++j)
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t c = ultra ? (stripes[j] >> (8 * k)) & 7u : k7_q3_code(w0, w1, w2, k7_q3_elem(j, k));
                dot += static_cast<int32_t>(c) * x.code[4 * j + k];
            }
    }
    float d = static_cast<float>(dot);
    if constexpr (!Shared) d -= k7_f16_to_f32(read<uint16_t>(bytes, meta + 2)) * static_cast<float>(x.sum);
    return std::fmaf(k7_f16_to_f32(read<uint16_t>(bytes, meta)) * x.scale, d, accum);
}

template <bool Shared, uint32_t Step>
float row(const Bytes& bytes, uint32_t row_bytes, const std::vector<QBlock>& x,
          uint32_t blocks, uint32_t slot, bool ultra) {
    float lanes[Step]{};
    for (uint32_t lane = 0; lane < Step; ++lane) {
        uint32_t b = lane;
        const uint32_t base = slot * blocks;
        if (!ultra) {
            for (; b < blocks; b += Step) {
                const uint32_t code = row_bytes + b * (Shared ? 16u : 12u);
                const uint32_t meta = row_bytes + blocks * (Shared ? 16u : 12u) + (Shared ? b * 2u : (b / 2u) * 4u);
                lanes[lane] = block<Shared>(bytes, code, meta, x[base + b], lanes[lane], false);
            }
        } else {
            auto visit = [&](const auto& p) {
                VJ_CHECK(b < blocks && p.lds == (base + b) * 48u);
                lanes[lane] = block<Shared>(bytes, p.code, p.meta, x[p.lds / 48u], lanes[lane], true);
                b += Step;
            };
            ultra_visit<Shared, Step>(row_bytes, blocks, lane, base * 48u,
                [&](const auto& a, const auto& b2) { visit(a); visit(b2); }, visit);
            VJ_CHECK(b >= blocks);
        }
    }
    // Lane zero of the XOR butterfly, exactly the baseline sum32 / sum8 order.
    for (uint32_t stride = Step / 2; stride; stride /= 2)
        for (uint32_t j = 0; j < stride; ++j) lanes[j] += lanes[j + stride];
    return lanes[0];
}

template <bool Shared>
void gu(std::mt19937& rng, uint32_t blocks, uint32_t down_blocks, uint32_t slot,
        std::vector<QBlock>& baseline, std::vector<QBlock>& candidate) {
    std::vector<QBlock> a(blocks), b(blocks);
    for (uint32_t i = 0; i < blocks; ++i) {
        float x[32];
        for (float& v : x) v = i % 7u == 0 ? 0.f : (static_cast<int>(rng() % 513u) - 256) / 32.f;
        a[i] = quant<Shared>(x, false);
        b[i] = quant<Shared>(x, true);
        VJ_CHECK(equal(a[i], b[i]));
    }
    const uint32_t stride = blocks * (Shared ? 18u : 14u) + 32u;
    const Bytes gate = weights<Shared>(blocks, stride, 32, rng), up = weights<Shared>(blocks, stride, 32, rng);
    for (uint32_t i = 0; i < down_blocks; ++i) {
        float f[32], g[32];
        for (uint32_t j = 0; j < 32; ++j) {
            const uint32_t r = ((i + j) & 31u) * stride;
            f[j] = k7_swiglu(row<Shared, 32>(gate, r, a, blocks, 0, false), row<Shared, 32>(up, r, a, blocks, 0, false), 10.f);
            g[j] = k7_swiglu(row<Shared, 32>(gate, r, b, blocks, 0, true), row<Shared, 32>(up, r, b, blocks, 0, true), 10.f);
            VJ_CHECK(std::fabs(f[j] - g[j]) <= 1e-5f);
        }
        const uint32_t dest = slot * down_blocks + i;
        baseline[dest] = quant<Shared>(f, false);
        candidate[dest] = quant<Shared>(g, true);
        VJ_CHECK(equal(baseline[dest], candidate[dest]));
        if (i == 0u) {
            QBlock corrupt = candidate[dest];
            corrupt.code[3] ^= 1;
            VJ_CHECK(!equal(baseline[dest], corrupt));
        }
    }
}

void parity(uint32_t dim_blocks, uint32_t inter_blocks) {
    constexpr uint32_t rows = 10, slots = 7, ranks = 3;
    std::mt19937 rng(dim_blocks);
    uint32_t wire[2][ranks][rows / 2]{};
    for (uint32_t rank = 0; rank < ranks; ++rank) {
        std::vector<QBlock> ref(slots * inter_blocks), got(slots * inter_blocks);
        for (uint32_t slot = 0; slot < slots - 1; ++slot)
            if (slot != 4u) gu<false>(rng, dim_blocks, inter_blocks, slot, ref, got);
        gu<true>(rng, dim_blocks, inter_blocks, 6, ref, got);
        float sums[2][rows]{};
        const uint32_t s3 = inter_blocks * 14u + 16u, s4 = inter_blocks * 18u + 16u;
        for (uint32_t slot = 0; slot < slots; ++slot) {
            const bool shared = slot == slots - 1;
            const int32_t id = slot == 4u ? -1 : static_cast<int32_t>(slot);
            const float route = (slot + 1u) / 20.f;
            if (!shared && !k7_slot_active(id, route)) continue;
            const Bytes down = shared ? weights<true>(inter_blocks, s4, rows, rng) : weights<false>(inter_blocks, s3, rows, rng);
            for (uint32_t r = 0; r < rows; ++r) {
                const float a = shared ? row<true, 8>(down, r * s4, ref, inter_blocks, slot, false)
                                       : row<false, 8>(down, r * s3, ref, inter_blocks, slot, false) * route;
                const float b = shared ? row<true, 8>(down, r * s4, got, inter_blocks, slot, true)
                                       : row<false, 8>(down, r * s3, got, inter_blocks, slot, true) * route;
                VJ_CHECK(std::fabs(a - b) <= 1e-5f);
                sums[0][r] += a;
                sums[1][r] += b;
            }
        }
        for (uint32_t p = 0; p < rows / 2; ++p) {
            wire[0][rank][p] = k7_pack_pair_f16(sums[0][2 * p], sums[0][2 * p + 1]);
            wire[1][rank][p] = k7_pack_pair_f16(sums[1][2 * p], sums[1][2 * p + 1]);
            VJ_CHECK(wire[0][rank][p] == wire[1][rank][p]);
        }
    }
    for (uint32_t r = 0; r < rows; ++r) {
        auto reduce = [&](uint32_t i) { return k7_wire_reduce3(wire[i][0][r / 2], wire[i][1][r / 2], wire[i][2][r / 2], r & 1u); };
        VJ_CHECK(std::fabs(reduce(0) - reduce(1)) <= 1e-5f);
    }
}
}  // namespace

int main() {
    parity(160, 24);   // full 5120 x 768 TP=3 K geometry, including the odd stripe count
    parity(128, 24);   // 4096-wide raw path
    parity(98, 18);    // divergent tail lanes after complete pairs
    parity(34, 10);    // only tail in GU, two partial stripes in down
    parity(2, 2);      // no full stripe in either kernel
    const UltraCursor<false, 32> wide(0x02000000u, 160, 31, 0);
    VJ_CHECK(wide.code == 0x02000174u && wide.meta == 0x020007bcu);
    std::puts("K7 Ultra CPU schedule parity: fp32 <= 1e-5, Q8 bytes/scales/sums and FP16 wire exact");
}
