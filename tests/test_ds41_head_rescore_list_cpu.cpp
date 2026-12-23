// SPDX-License-Identifier: AGPL-3.0-only
// Standalone CPU replay. Build with -std=c++17 -O3 -ffp-contract=off -I.
// This compares lane schedules, not head_cpu_row's serial block accumulation.
#define VJ_DS41_HEAD_CPU_EMU 1
#include "ops/kernels/vj_ds41_head_rescore_list.hip"
#include "core/certified_head_rescan.hpp"

#include <array>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace h = vjds41head;
namespace l = vjds41list;
namespace ch = vegajet::sampling::certified_head;
using vegajet::sampling::PresenceWindow;
using std::vector;
constexpr uint32_t rows = 1000, dim = 5120, nb = dim / 32;
static_assert(l::kDim == dim && l::kBlocks == nb && sizeof(l::Words) == 16);

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
bool same(float a, float b) { return h::as_u32(a) == h::as_u32(b); }

// Exercise the shared packing and DOT8 correction over the complete byte and
// signed-weight domains, including the extreme negative codes.
void exhaustive_dot() {
    for (int q = -128; q <= 127; ++q) {
        const uint32_t p = l::pack4(q, q, q, q);
        const uint32_t lo = l::low8(p, p), hi = l::high8(p, p);
        for (int w = -8; w <= 7; ++w) {
            const uint32_t u = (uint32_t(w) & 15u) * 0x11111111u;
            check(l::block_dot({u,u,u,u}, {lo,lo,lo,lo}, {hi,hi,hi,hi}) == 32*w*q, "DOT8 identity");
        }
    }
}

template<size_t N>
float butterfly(std::array<float, N> x) {
    for (size_t mask = N / 2; mask; mask >>= 1) {
        const auto prev = x;
        for (size_t i = 0; i < N; ++i) x[i] += prev[i ^ mask];
    }
    return x[0];
}

struct Stage {
    l::Words lo[nb], hi[nb];
    float xd[nb];

    // Independently stage four columns per lane. Both CPU paths use
    // 1/sqrtf as the host surrogate for the identical device rsqrtf call.
    Stage(const float* x, const float* gamma, float eps, const int8_t* ref, const float* scales) {
        std::array<float, 64> ss{};
        for (unsigned c = 0; c < dim; ++c) ss[c % 64] = fmaf(x[c], x[c], ss[c % 64]);
        const float inv = 1.f / sqrtf(butterfly(ss) / dim + eps);
        for (unsigned b = 0; b < nb; ++b) {
            float v[32], mx[8]{};
            for (unsigned j = 0; j < 32; ++j) {
                const unsigned c = b * 32 + j;
                v[j] = (x[c] * inv) * (gamma ? gamma[c] : 1.f);
                mx[j/4] = fmaxf(mx[j/4], fabsf(v[j]));
            }
            for (unsigned mask : {4u, 2u, 1u})
                for (unsigned i = 0; i < mask; ++i) mx[i] = fmaxf(mx[i], mx[i + mask]);
            xd[b] = mx[0] * (1.f / 127.f);
            check(same(xd[b], scales[b]), "activation scale differs");
            const float id = mx[0] > 0 ? 127.f / mx[0] : 0.f;
            uint32_t p[8];
            for (unsigned i = 0; i < 8; ++i) {
                int q[4];
                for (unsigned k = 0; k < 4; ++k) {
                    q[k] = l::quant(v[4*i+k], id);
                    check(q[k] == ref[32*b+4*i+k], "activation code differs");
                }
                p[i] = l::pack4(q[0], q[1], q[2], q[3]);
            }
            lo[b] = {l::low8(p[0],p[1]), l::low8(p[2],p[3]), l::low8(p[4],p[5]), l::low8(p[6],p[7])};
            hi[b] = {l::high8(p[0],p[1]), l::high8(p[2],p[3]), l::high8(p[4],p[5]), l::high8(p[6],p[7])};
        }
    }
};

// Stock device replay: unsigned XOR-8 weights times signed bytes with the
// correction subtracted once per block. Paired loads plus the fifth tail.
float head_row(const uint32_t* w, const uint16_t* ws, const int8_t* q, const float* xd) {
    auto step = [&](unsigned b, float acc) {
        int sum = 0, dot = 0;
        for (unsigned j = 0; j < 32; ++j) {
            const int a = q[32*b+j];
            const uint32_t word = w[4*b+j/8] ^ 0x88888888u;
            dot += int((word >> (4*(j%8))) & 15u) * a;
            sum += a;
        }
        return fmaf(float(dot - 8*sum), h::f16_to_f32(ws[b]) * xd[b], acc);
    };
    float lane[32]{};
    for (unsigned i = 0; i < 32; ++i) {
        unsigned b = i;
        for (; b + 32 < nb; b += 64) lane[i] = step(b + 32, step(b, lane[i]));
        if (b < nb) lane[i] = step(b, lane[i]);
    }
    // Only lane zero is stored; retain just its dependency tree.
    for (unsigned mask = 16; mask; mask >>= 1)
        for (unsigned i = 0; i < mask; ++i) lane[i] += lane[i + mask];
    return lane[0];
}

// Emulate the launch using the side kernel's actual pack, dot and FMA loop.
void launch(const l::Args& a, const Stage& act) {
    const auto* ids = reinterpret_cast<const uint32_t*>(a.cand_ids);
    const auto* w = reinterpret_cast<const uint32_t*>(a.w);
    const auto* ws = reinterpret_cast<const uint16_t*>(a.ws);
    auto* out = reinterpret_cast<float*>(a.out_scores);
    for (unsigned wg = 0; wg < (a.n_cands + 7) / 8; ++wg) {
        for (unsigned hw = 0; hw < 8; ++hw) {
            const unsigned i = wg * 8 + hw;
            const uint32_t r = ids[i < a.n_cands ? i : 0];
            if (i >= a.n_cands) continue;
            if (r >= a.rows) { out[i] = NAN; continue; }
            std::array<float, 32> lanes;
            for (unsigned sub = 0; sub < 32; ++sub) {
                l::Words weights[5];
                uint32_t scales[5];
                for (unsigned k = 0; k < 5; ++k) {
                    const unsigned off = r * nb + sub + 32 * k;
                    std::memcpy(&weights[k], w + 4 * off, 16);
                    scales[k] = ws[off];
                }
                lanes[sub] = l::lane(sub, weights, scales, act.lo, act.hi, act.xd);
            }
            out[i] = butterfly(lanes);
        }
    }
}

void run(bool gamma) {
    std::mt19937 rng(906);
    float x[dim], g[dim];
    for (unsigned i = 0; i < dim; ++i) {
        x[i] = i < 32 ? 0.f : float(int(rng() % 8193) - 4096) / 2048.f;
        g[i] = float(512 + rng() % 1025) / 1024.f;
    }
    vector<uint32_t> w(rows * nb * 4);
    vector<uint16_t> ws(rows * nb);
    for (auto& word : w) word = uint32_t(rng());
    for (auto& scale : ws) scale = uint16_t(rng() % 0x1000); // include subnormals and zero
    vjds41spec::HeadArgs a{};
    a.dim = dim; a.rows = rows; a.eps = 1e-20f;
    a.x = uintptr_t(x); a.gamma = gamma ? uintptr_t(g) : 0;
    a.w = uintptr_t(w.data()); a.ws = uintptr_t(ws.data());
    int8_t q[dim];
    float xd[nb];
    h::head_cpu_activation(a, q, xd);
    const Stage act(x, gamma ? g : nullptr, a.eps, q, xd);
    vector<float> dense(rows);
    vector<ch::Shard> shards;
    ch::Pair raw;
    unsigned serial_diff = 0;
    for (unsigned base : {0u, 493u}) {
        const unsigned n = base ? rows - base : 493u;
        ch::Shard sh{base, n, vector<ch::Pair>((n + 7) / 8)};
        for (unsigned r = 0; r < n; ++r) {
            const unsigned id = base + r;
            dense[id] = head_row(w.data() + id * nb * 4, ws.data() + id * nb, q, xd);
            serial_diff += !same(dense[id], h::head_cpu_row(a, q, xd, id));
            sh.maxima[r / 8].offer(dense[id], id);
            raw.offer(dense[id], id);
        }
        shards.push_back(sh);
    }
    check(serial_diff != 0, "serial negative control insensitive");
    auto evaluate = [&](unsigned base, unsigned n, const vector<uint32_t>& ids) {
        check(!ids.empty() && ids.size() <= l::kLimit, "bad list length");
        vector<float> out(ids.size() + 8, -INFINITY);
        launch({a.x, a.gamma, uintptr_t(w.data() + base * nb * 4), uintptr_t(ws.data() + base * nb),
                uintptr_t(ids.data()), uintptr_t(out.data()), n, dim, uint32_t(ids.size()), a.eps}, act);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] >= n) check(std::isnan(out[i]), "invalid local ID");
            else check(same(out[i], dense[base + ids[i]]), "raw score bits or list order differ");
        }
        for (size_t i = ids.size(); i < out.size(); ++i) check(out[i] == -INFINITY, "padding store");
        out.resize(ids.size());
        return out;
    };
    for (unsigned n : {1u, 7u, 8u, 9u, 997u, rows, l::kLimit}) {
        vector<uint32_t> ids(n);
        for (unsigned i = 0; i < n; ++i) ids[i] = (337*i + 999) % rows; // bijection, then duplicates
        evaluate(0, rows, ids);
    }
    evaluate(0, rows, {rows, UINT32_MAX, 0});

    ch::Rules rules;
    rules.presence = 1.5f;
    PresenceWindow history(20480);
    history.accept(int32_t(raw.id));
    history.accept(int32_t(raw.id));
    auto rescan = [&](bool corrupt) {
        return ch::rescan(raw, shards, history, rules, [&](size_t rank, const vector<uint32_t>& ids) {
            const auto& sh = shards.at(rank);
            auto scores = evaluate(sh.row0, sh.rows, ids);
            if (corrupt) for (size_t i = 0; i < ids.size(); ++i)
                if (sh.row0 + ids[i] == raw.id) scores[i] += 1.f;
            return scores;
        });
    };
    auto verify = [&]() {
        const auto result = rescan(false);
        ch::Pair best;
        for (unsigned id = 0; id < rows; ++id) {
            const float v = history.contains(int32_t(id)) ? dense[id] - 1.5f : dense[id];
            if (v > best.value) best = {v, id};
        }
        check(result.winner.identical(best) && result.tau == 1.5, "presence ID or adjusted bits");
        return result.winner.id;
    };
    const unsigned adjusted = verify();
    check(adjusted != raw.id, "winner must change");
    for (unsigned i = 0; i < rows; ++i) history.accept(int32_t(i));
    check(verify() == raw.id, "all-seen winner");
    bool caught = false;
    try { rescan(true); } catch (const std::runtime_error& e) {
        caught = std::strcmp(e.what(), "rescored head partial mismatch") == 0;
    }
    check(caught, "corrupted partial escaped");
    std::printf("PASS gamma=%d dim=%u %u/%u raw FP32; lists=1,7,8,9,997,1000,4096; "
                "serial_diff=%u presence=1.5 ids=%u->%u all-seen=%u corruption rejected\n",
                int(gamma), dim, rows, rows, serial_diff, raw.id, adjusted, raw.id);
}
} // namespace

int main() {
    exhaustive_dot();
    run(true);
    run(false);
}
