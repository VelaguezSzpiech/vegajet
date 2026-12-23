// SPDX-License-Identifier: AGPL-3.0-only
// Replay the two different lane schedules, including the complete TP3 wire.
// This models flag visibility; it cannot establish ordering on real PCIe.
#include "core/vm_lower_ds41.hpp"
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU
#define VJ_DS41_HC_PRE_V2_CPU_EMU
#define VJ_DS41_ROUTER_CPU_EMU
#include "ops/kernels/vj_ds41_raw_wob.hiph"
#include "ops/kernels/vj_ds41_raw_wob_ar_overlap.hpp"
#include "ops/kernels/vj_ds41_hc_boundary_v3.hpp"
#include "ops/kernels/vj_ds41_hc_pre_v2.hip"
#include "ops/kernels/vj_ds41_router_dpp.hip"
#include "ops/kernels/vj_bar0_direct_push.hiph"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {
using namespace vegajet;
using namespace vjwob;
using namespace vjds41trunk_b;
using vjhcv2::cpu::hc_dot_tree;
#define REQUIRE(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)
using F = std::vector<float>;
std::mt19937 rng(52);
template<class T> uint64_t va(T& x) { return reinterpret_cast<uintptr_t>(x.data()); }
F random_f(unsigned n) {
    F v(n);
    for (auto& f : v) f = (int(rng() % 2048) - 1024) / 4096.f;
    return v;
}
template<class T> bool equal_bits(const T& a, const T& b) {
    return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0]));
}
struct Wire {
    std::array<uint16_t, 2 * 3 * dim> rx{};
    std::array<unsigned, 3 * vmar::kPeerFlagU32Stride> flag{};
    unsigned& word(unsigned rank, unsigned tile) { return flag.at(rank * vmar::kPeerFlagU32Stride + tile * 16); }
    bool acquire(unsigned epoch, unsigned tile, unsigned& status, uint64_t elapsed) {
        if (!epoch) status |= 1u;
        if (status) return false;
        for (unsigned rank = 0; rank < 3; ++rank) {
            if (bar0::epoch_reached(word(rank, tile), epoch)) continue;
            if (elapsed >= bar0::kTimeoutTicks) vmar::ar_note_site(&status, vmar::kSiteArTile, rank * 64 + tile, epoch);
            return false;
        }
        return true;
    }
};

void project(unsigned cols, unsigned rank, unsigned epoch, unsigned wg, Wire& ref, Wire& got) {
    const unsigned nb = cols / 32;
    auto x = random_f(cols);
    std::vector<uint4> w(dim * nb), q(nb);
    std::vector<uint16_t> ws(w.size());
    F scale(nb), partial(dim);
    for (auto& v : w) v = {unsigned(rng()), unsigned(rng()), unsigned(rng()), unsigned(rng())};
    for (auto& h : ws) h = 0x2000 + rng() % 1024;
    const TrunkGemvBArgs p{va(w), va(ws), va(x), 0, va(partial), dim, cols, kW4A4, kFlagFuseQ, 0};
    tb_stage_fused_cpu(p, q.data(), nullptr, scale.data(), nullptr, cols, kW4A4);
    // Raw strip reference: two rows per half wave -> HBM partial -> RN-even wire.
    for (unsigned r = 0; r < dim; r += 2) {
        float a[32], b[32];
        for (unsigned l = 0; l < 32; ++l) vjraw::wob_pair(p, r, l, q.data(), scale.data(), a[l], b[l]);
        partial[r] = hc_dot_tree(a); partial[r + 1] = hc_dot_tree(b);
    }
    for (unsigned r = 0; r < dim; ++r) ref.rx.at(((epoch & 1) * 3 + rank) * dim + r) = vjf::f2h(partial[r]);
    const auto sw = tb_make_srd(va(w)), ss = tb_make_srd(va(ws));
    std::array<unsigned, tiles> order{};
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    for (unsigned t : order) {
        std::array<uint16_t, rows> wire{};
        std::array<unsigned, rows> owners{};
        for (unsigned half = 0; half < wg / 32; ++half)
            for (unsigned pass = 0; pass < rows * 16 / wg; ++pass)
                for (unsigned k = 0; k < 2; ++k) {
                    const unsigned r = pair_row(t, half, pass, wg) + k;
                    float a[32];
                    for (unsigned l = 0; l < 32; ++l)
                        a[l] = vjraw::tile_lane(sw, ss, r, l, q.data(), scale.data(), nb);
                    const float y = hc_dot_tree(a);
                    REQUIRE(vjf::as_u32(partial.at(r)) == vjf::as_u32(y));
                    REQUIRE(++owners.at(r - t * rows) == 1);
#ifdef __FLT16_MANT_DIG__
                    const _Float16 half_value = static_cast<_Float16>(y);
                    std::memcpy(&wire[r % rows], &half_value, 2);
#else
                    wire[r % rows] = vjf::f2h(y);
#endif
                }
        for (unsigned v = 0; v < 16; ++v) {
            const unsigned pos = vector_slot(epoch, rank, t, v) * 8;
            REQUIRE(pos + 8 <= got.rx.size());
            std::memcpy(got.rx.data() + pos, wire.data() + v * 8, 16);
        }
        ref.word(rank, t) = got.word(rank, t) = epoch;
    }
    REQUIRE(ref.rx == got.rx && ref.flag == got.flag);
}

void route_test(const F& y) {
    std::vector<uint16_t> w(experts * dim);
    for (auto& h : w) h = vjf::f2bf((int(rng() % 2048) - 1024) / 16384.f);
    auto bias = random_f(experts);
    F ref(experts), got(experts);
    std::array<unsigned, mix> arrivals{};
    std::iota(arrivals.begin(), arrivals.end(), 0);
    std::shuffle(arrivals.begin(), arrivals.end(), rng);
    std::array<unsigned, experts> owners{};
    for (unsigned tile = 0; tile < tiles; ++tile) {
        const unsigned arrival = tile < mix ? arrivals[tile] : 0;
        const unsigned group = route_group(tile, arrival);
        if (arrival == mix - 1) REQUIRE(group >= route); // Sinkhorn never delays a router owner
        if (group < route) for (unsigned row = 0; row < 4; ++row) ++owners.at(4 * group + row);
    }
    for (unsigned r = 0; r < experts; ++r) {
        REQUIRE(owners[r] == 1);
        float a[64]{}, b[64]{};
        const auto append = [&](float& acc, unsigned c) {
            for (unsigned j = c; j < c + 8; ++j)
                acc = fmaf(vjf::as_f32(unsigned(w.at(r * dim + j)) << 16), y.at(j), acc);
        };
        for (unsigned lane = 0; lane < 64; ++lane)
            for (unsigned c = lane * 8; c < dim; c += 512) append(a[lane], c);
        for (unsigned wave = 0; wave < 2; ++wave)
            for (unsigned l = 0; l < 32; ++l) {
                const unsigned logical = logical_lane((r % 4) * 128 + wave * 64 + l);
                for (unsigned base = 0; base < dim; base += 1024) {
                    append(b[logical], base + logical * 8);
                    append(b[logical], base + logical * 8 + 512);
                }
            }
        for (unsigned l = 0; l < 32; ++l) { a[l] += a[l + 32]; b[l] += b[l + 32]; }
        ref[r] = hc_dot_tree(a); got[r] = hc_dot_tree(b);
    }
    REQUIRE(equal_bits(ref, got));
    // Include ties across the three ballot bands and the padded-tail boundary.
    for (bool ties : {false, true}) {
        if (ties) for (unsigned r : {0, 3, 63, 64, 127, 128, 135}) {
            ref[r] = got[r] = 0; bias[r] = 100;
        }
        std::array<int, 6> ids{};
        std::array<float, 6> weights{};
        REQUIRE(!vj_ds41_router_dpp_cpu_run(experts, 6, ref.data(), bias.data(), 1, 6, 1, 1.5f,
                                            ids.data(), weights.data()));
        F sigma(experts);
        std::array<unsigned, experts> key{};
        for (unsigned r = 0; r < experts; ++r) {
            sigma[r] = vj_rtr::sqrtsoftplus(got[r]);
            key[r] = unsigned(vj_rtr::make_key(sigma[r] + bias[r], 0) >> 32);
        }
        float sum = 0;
        for (int id : ids) {
            const auto best = std::max_element(key.begin(), key.end());
            REQUIRE(best - key.begin() == id);
            *best = 0; sum += sigma[id];
        }
        for (unsigned j = 0; j < 6; ++j)
            REQUIRE(vjf::as_u32(weights[j]) == vjf::as_u32((sigma[ids[j]] / (sum + 1e-20f)) * 1.5f));
    }
}

void boundary(const Wire& ref, Wire& got, unsigned epoch, bool gamma) {
    auto h = random_f(4 * dim), h2 = h, post = random_f(4), comb = random_f(16), pin = random_f(4);
    auto fn = random_f(24 * 4 * dim), norm = random_f(dim), sc = random_f(3), base = random_f(24);
    F raw(dim), y(dim), y2(dim), coef(24), coef2(24), scales(dim / 32);
    std::vector<int8_t> codes(dim);
    unsigned status = 0;
    const unsigned bank = (epoch & 1) * 3 * dim;
    for (unsigned d = 0; d < dim; ++d) {
        float f = 0;
        for (unsigned r = 0; r < 3; ++r) f += vjf::h2f(ref.rx[bank + r * dim + d]);
        for (unsigned k = 0; k < 4; ++k) {
            float v = 0;
            for (unsigned j = 0; j < 4; ++j) v += comb[4 * j + k] * h2[j * dim + d];
            h[k * dim + d] = post[k] * f + v;
        }
    }
    for (int t = tiles - 1; t >= 0; --t) {
        REQUIRE(got.acquire(epoch, t, status, 0));
        for (unsigned lp = 0; lp < 64; ++lp) for (unsigned l = 0; l < 2; ++l) {
            const unsigned d = t * rows + lp * 2 + l;
            const auto* p = got.rx.data() + bank + d;
            const float f = ((0.f + vjf::h2f(p[0])) + vjf::h2f(p[dim])) + vjf::h2f(p[2 * dim]);
            float q[4];
            for (unsigned j = 0; j < 4; ++j) q[j] = h2[j * dim + d];
            for (unsigned k = 0; k < 4; ++k) {
                float v = 0;
                for (unsigned j = 0; j < 4; ++j) v += comb[4 * j + k] * q[j];
                h2[k * dim + d] = post[k] * f + v;
            }
            raw[d] = vjhcboundaryv3::collapse(pin[0], pin[1], pin[2], pin[3], h2[d], h2[dim + d],
                                               h2[2 * dim + d], h2[3 * dim + d]);
        }
    }
    REQUIRE(equal_bits(h, h2));
    vjhcv2::VjDs41HcPreV2Args a{};
    a.x = va(h); a.hc_fn = va(fn); a.hc_scale = va(sc); a.hc_base = va(base); a.pre_in = va(pin);
    a.pre = va(coef); a.post = a.pre + 16; a.comb = a.post + 16; a.norm_w = gamma ? va(norm) : 0;
    a.n = 1; a.dim = dim; a.iters = 20; a.hc_eps = 1e-6f; a.norm_eps = 1e-20f;
    a.flags = vjhcv2::kOutF32 | vjhcv2::kOutQ8; a.y = va(y); a.yq8 = va(codes); a.yq8s = va(scales);
    vjhcv2::cpu::run(a);
    // Only the first 256 logical threads contribute to either reduction.
    const auto dot = [](const F& v, const float* w) {
        float parts[256];
        for (unsigned t = 0; t < 256; ++t) {
            float s[4]{};
            for (unsigned i = t * 4; i < v.size(); i += 1024)
                for (unsigned j = 0; j < 4; ++j) s[j] = fmaf(v[i+j], w[i+j], s[j]);
            parts[t] = (s[0] + s[1]) + (s[2] + s[3]);
        }
        return vjhcv2::cpu::block8_sum(parts);
    };
    const float inv = 1.f / sqrtf(dot(h2, h2.data()) / (4 * dim) + a.norm_eps);
    float dots[24];
    for (unsigned r = 0; r < 24; ++r) dots[r] = dot(h2, fn.data() + r * 4 * dim) * inv;
    vj_ds41::hc_split_sinkhorn(dots, sc.data(), base.data(), coef2.data(), coef2.data()+4, coef2.data()+8, 20, a.hc_eps);
    REQUIRE(equal_bits(coef, coef2));
    const float rms = 1.f / sqrtf(dot(raw, raw.data()) / dim + a.norm_eps);
    for (unsigned b = 0; b < dim / 32; ++b) {
        float mx = 0;
        for (unsigned i = b * 32; i < (b + 1) * 32; ++i) {
            if (gamma) raw[i] = (raw[i] * rms) * norm[i];
            y2[i] = gamma ? raw[i] : raw[i] * rms;
            mx = fmaxf(mx, fabsf(raw[i]));
        }
        REQUIRE(vjf::as_u32(scales[b]) == vjf::as_u32(gamma ? vjf::q8_scale(mx) : vjf::q8_scale(mx) * rms));
        for (unsigned i = b * 32; i < (b + 1) * 32; ++i) REQUIRE(codes[i] == vjf::q8_code(raw[i], mx));
    }
    REQUIRE(equal_bits(y, y2));
    route_test(y2);
}

const char* knob = nullptr;
const char* other = "";
const char* env(const char* key) {
    if (!std::strcmp(key, "VJ_DS41_RAW_WOB_AR_OVERLAP")) return knob;
    return !std::strcmp(key, other) ? "1" : nullptr;
}
} // namespace
int main() try {
    REQUIRE(!vmplan::ds41_toggles_from_env(env).raw_wob_ar_overlap);
    knob = "1";
    REQUIRE(vmplan::ds41_toggles_from_env(env).raw_wob_ar_overlap);
    for (auto key : {"VJ_DS41_DSPARK", "VEGAJET_DS41_VERIFY"}) {
        other = key;
        REQUIRE(!vmplan::ds41_toggles_from_env(env).raw_wob_ar_overlap);
    }
    other = "VJ_DS41_FAST_PREFILL";
    REQUIRE(vmplan::ds41_toggles_from_env(env).raw_wob_ar_overlap);
    REQUIRE(vjf::f2h(1.f + 0x1p-11f) == 0x3c00 && vjf::f2h(1.f + 3 * 0x1p-11f) == 0x3c02);
    REQUIRE(vjf::f2h(0x1p-24f) == 1 && vjf::f2h(-0.f) == 0x8000);
    Wire ref, got;
    // Epoch zero is invalid. 2 and 3 exercise physical banks zero and one.
    for (unsigned epoch : {2, 3}) {
        for (unsigned r = 0; r < 3; ++r)
            project(r == 0 ? 3072 : r == 1 ? 4096 : 2080, r, epoch, epoch == 2 ? 512 : 256, ref, got);
        boundary(ref, got, epoch, epoch == 2);
        const auto offset = vector_slot(epoch, 2, 39, 15) * 8 + 7;
        got.rx[offset] ^= 1;
        REQUIRE(ref.rx != got.rx); // deliberate corruption in the last peer/tile/vector
        got.rx[offset] ^= 1;
    }
    unsigned status = 0;
    REQUIRE(!got.acquire(0, 0, status, 0) && status == 1);
    status = 0;
    got.word(1, 39) = 2;
    REQUIRE(!got.acquire(3, 39, status, bar0::kTimeoutTicks - 1) && status == 0);
    REQUIRE(!got.acquire(3, 39, status, bar0::kTimeoutTicks) && status == 2);
    got.word(1, 39) = 4;
    REQUIRE(!got.acquire(3, 39, status, 0)); // sticky abort even if the late flag arrives
    status = 0;
    REQUIRE(got.acquire(3, 39, status, 0));
    REQUIRE(bar0::epoch_reached(1u, UINT32_MAX) && !bar0::epoch_reached(UINT32_MAX, 1u));
    std::puts("WO-B TP3: FP32, both FP16 banks, HC, RMS/Q8, logits, Top6 and abort replay exact");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
