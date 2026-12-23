// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_DS41_HEAD_CPU_EMU 1
#include "ops/kernels/vj_ds41_head.hip"
#include "ops/kernels/vj_ds41_head_batch.hpp"
#include "core/vm_ds41_dispatch.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
namespace h = vjds41head;
namespace b = vjds41headbatch;
using b::Pair;
using vjds41spec::HeadArgs;

void check(bool yes, const char* message) {
    if (!yes) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

using Lanes = std::array<float, 32>;
constexpr unsigned width = 12;
using Pairs = std::array<Pair, width>;

float halfwave_sum(Lanes lanes) {
    for (uint32_t mask = 16; mask; mask >>= 1) {
        const auto old = lanes;
        for (uint32_t l = 0; l < 32; ++l) lanes[l] = old[l] + old[l ^ mask];
    }
    return lanes[0];
}

void merge(Pair& best, Pair other) {
    h::head_merge(best.value, best.index, other.value, other.index);
}

void equal(Pair a, Pair b) {
    check(a.index == b.index && h::as_u32(a.value) == h::as_u32(b.value), "bitwise tropical pair parity");
}

struct Activation {
    std::vector<int8_t> q;
    std::vector<float> d;
};
using Activations = std::array<Activation, width>;

// Scalar head reference. Each lane accumulates ascending b + 32, then the
// half-wave reduces in the same XOR butterfly order as the scalar kernel.
Pair scalar_head(const HeadArgs& a, const Activation& x, const uint32_t* w, const uint16_t* s) {
    const uint32_t nb = a.dim / 32;
    Pair best{-INFINITY, a.row0};
    for (uint32_t row = 0; row < a.rows; ++row) {
        Lanes lanes{};
        for (uint32_t lane = 0; lane < 32; ++lane)
            for (uint32_t k = lane; k < nb; k += 32) {
                const uint32_t block = row * nb + k;
                int32_t dot = 0;
                for (uint32_t j = 0; j < 32; ++j) {
                    const uint32_t nib = (w[4 * block + j / 8] >> (4 * (j % 8))) & 15;
                    const int32_t signed_nib = nib < 8 ? int32_t(nib) : int32_t(nib) - 16;
                    dot += signed_nib * x.q[k * 32 + j];
                }
                lanes[lane] = fmaf(float(dot), h::f16_to_f32(s[block]) * x.d[k], lanes[lane]);
            }
        merge(best, {halfwave_sum(lanes), a.row0 + row});
    }
    return best;
}

Pairs batched_head(const HeadArgs& a, const Activations& x, uint32_t M, const uint32_t* w, const uint16_t* s) {
    constexpr uint32_t groups = 3;
    const uint32_t nb = a.dim / 32;
    std::array<Pairs, groups> partials{};
    size_t weight_blocks = 0;
    for (uint32_t wg = 0; wg < groups; ++wg) {
        for (auto& pair : partials[wg]) pair = {-INFINITY, a.row0};
        for (uint32_t hw = 0; hw < 8; ++hw) {
            for (uint32_t row = wg * 8 + hw; row < a.rows; row += groups * 8) {
                std::array<Lanes, width> lanes{};
                for (uint32_t k = 0; k < nb; ++k) {
                    const uint32_t block = row * nb + k;
                    const auto* src = w + block * 4;
                    const std::array<uint32_t, 4> weights{src[0], src[1], src[2], src[3]};
                    const float scale = h::f16_to_f32(s[block]);
                    ++weight_blocks;
                    for (uint32_t m = 0; m < M; ++m) {
                        int32_t dot = 0, sum = 0;
                        for (uint32_t j = 0; j < 32; ++j) {
                            const uint32_t word = weights[j / 8] ^ 0x88888888u;
                            const int32_t code = x[m].q[k * 32 + j];
                            dot += int32_t((word >> (4 * (j % 8))) & 15) * code;
                            sum += code;
                        }
                        auto& acc = lanes[m][k % 32];
                        acc = fmaf(float(dot - 8 * sum), scale * x[m].d[k], acc);
                    }
                }
                for (uint32_t m = 0; m < M; ++m) merge(partials[wg][m], {halfwave_sum(lanes[m]), a.row0 + row});
            }
        }
    }
    check(weight_blocks == a.rows * nb, "each W4 block read once");
    Pairs local{};
    for (uint32_t m = 0; m < M; ++m) {
        local[m] = {-INFINITY, a.row0};
        for (const auto& part : partials) merge(local[m], part[m]);
    }
    return local;
}

void parity(uint32_t dim) {
    constexpr uint32_t tp = 3;
    constexpr uint32_t rows[] = {51, 49, 26};
    const uint32_t nb = dim / 32;
    uint32_t seed = 19;
    const auto rng = [&] { return seed = seed * 1664525u + 1013904223u; };
    std::vector<float> input(dim), gamma(dim);
    for (auto& g : gamma) g = 0.75f + float(rng() >> 24) / 512.0f;
    Activations x;
    HeadArgs a{};
    a.dim = dim;
    a.eps = 1e-20f;
    for (uint32_t m = 0; m < width; ++m) {
        for (auto& v : input) v = m ? float(int32_t(rng() >> 16) - 32768) / 32768.0f : 0.0f;
        x[m] = {std::vector<int8_t>(dim), std::vector<float>(nb)};
        a.x = reinterpret_cast<uintptr_t>(input.data());
        a.gamma = m % 2 ? reinterpret_cast<uintptr_t>(gamma.data()) : 0;
        h::head_cpu_activation(a, x[m].q.data(), x[m].d.data());
    }
    std::array<std::vector<uint32_t>, tp> w;
    std::array<std::vector<uint16_t>, tp> scales;
    std::array<Pairs, tp> oracle{};
    for (uint32_t r = 0, row0 = 0; r < tp; row0 += rows[r++]) {
        w[r].resize(rows[r] * nb * 4);
        scales[r].resize(rows[r] * nb);
        for (auto& word : w[r]) word = rng();
        for (auto& scale : scales[r]) scale = 0x2800u | (rng() >> 22);
        scales[r][0] = 0x7e00; // NaN candidate must lose even at the first row.
        a.rows = rows[r];
        a.row0 = row0;
        for (uint32_t m = 0; m < width; ++m)
            oracle[r][m] = scalar_head(a, x[m], w[r].data(), scales[r].data());
    }
    std::array<Pair, 3 * b::kPeerPairBytes / sizeof(Pair)> rx{};
    for (uint32_t M = 1; M <= width; ++M) {
        const uint32_t epoch = M < 4 ? UINT32_MAX - (3 - M) : M - 3;
        for (uint32_t r = 0, row0 = 0; r < tp; row0 += rows[r++]) {
            a.rows = rows[r];
            a.row0 = row0;
            const auto part = batched_head(a, x, M, w[r].data(), scales[r].data());
            for (uint32_t m = 0; m < M; ++m) {
                equal(part[m], oracle[r][m]);
                rx.at(b::peer_offset(epoch, tp, r, m, M) / sizeof(Pair)) = part[m];
            }
        }
        for (uint32_t m = 0; m < M; ++m) {
            Pair got{-INFINITY, UINT32_MAX}, want = got;
            for (uint32_t r = 0; r < tp; ++r) {
                merge(got, rx.at(b::peer_offset(epoch, tp, r, m, M) / sizeof(Pair)));
                merge(want, oracle[r][m]);
            }
            equal(got, want);
        }
    }
}

void dispatch() {
    namespace v = vegajet::vmds41;
    namespace l = vegajet::vmling;
    HeadArgs a{};
    a.x = 0x1000; a.w = 0x2000; a.ws = 0x3000; a.part = 0x4000;
    a.out_next = 0x5000; a.bar = 0x8000; a.status = 0x9000;
    a.rows = 43094; a.dim = 5120; a.tp_n = 1;
    l::Dispatch prep, project;
    // The k=0 path also uses the M4 head for a single row.
    for (uint32_t M = 1; M <= 6; ++M) {
        check(v::pack_verify_head_batch(a, 0xa000, M, 64, 60, &prep, &project), "M=1..6 accepted");
        check(prep.symbol == b::kPrepSymbol && prep.grid_x == M * b::kThreads &&
                   prep.kernarg_bytes == sizeof(b::PrepArgs), "one prep WG per token");
        check(project.symbol == (M <= 4 ? b::kM4Symbol : b::kM6Symbol) &&
                   project.grid_x == 240 * b::kThreads && project.kernarg_bytes == sizeof(b::Args), "resident projection dispatch");
    }
    for (unsigned m = 7; m <= width; ++m)
        check(v::pack_verify_head_batch(a, 0xa000, m, 64, 60, &prep, &project) &&
              project.symbol == "vj_ds41_head_batch_m12" && project.grid_x == 60 * b::kThreads, "wide dispatch");
    check(v::pack_verify_head_batch(a, 0xa000, 6, 64, 56, &prep, &project) &&
               project.grid_x == 224 * b::kThreads, "smaller CU count bounds persistent grid");
    check(!v::pack_verify_head_batch(a, 0xa000, 0, 64, 60, &prep, &project), "empty batch rejected");
    check(!v::pack_verify_head_batch(a, 0xa000, width + 1, 64, 60, &prep, &project), "oversize batch rejected");
    a.tp_n = 3;
    check(!v::pack_verify_head_batch(a, 0xa000, 6, 64, 60, &prep, &project), "missing mailboxes rejected");
}
} // namespace

int main() {
    parity(96);
    parity(5120);
    dispatch();
    std::puts("test_ds41_head_batch_cpu: PASS");
}
