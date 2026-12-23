// SPDX-License-Identifier: AGPL-3.0-only
// CPU parity gate for Opus Spec 1 (ops/kernels/vj_ds41_k7_moe.hip).
//
// Packs real random FP32 weights with the production VJ_Q3_DOT8 / VJ_Q4_DOT8 packers into the
// row-interleaved images the kernels read, then runs the kernel's own shared decoder, SwiGLU clamp,
// slot combine and FP16-wire BAR0 math on the full DS41 geometry (dim=5120, inter=768, k=7 slots).
// Checks <= 1e-6 relL2 against an independent fp64 reference before the FP16 wire, <= 3e-4 after it.
#include "core/quant_repacker.hpp"
#include "ops/kernels/vj_ds41_k7_moe.hip"
#include "ops/kernels/vj_router_math.h"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using vegajet::quant::NativeFormat;
using vegajet::quant::PackedVjQ4Dot8;
using vegajet::quant::PackedVjSub4;
using namespace vegajet::ds41k7;
using namespace vjds41spec;

namespace {

constexpr uint32_t kDim = 5120u;
constexpr uint32_t kInter = 768u;
constexpr uint32_t kExperts = 2u;
constexpr uint32_t kSlots7 = 7u;
constexpr uint32_t kTopK6 = 6u;
constexpr float kLimit = 10.0f;

uint32_t rd32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
uint16_t rd16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}
int8_t rd_i8(const uint8_t* p) { return static_cast<int8_t>(*p); }

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(s >> 32);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>(next() & 0xFFFFFFu) / static_cast<float>(0xFFFFFFu);
    }
};

float sum8_host(const float a[8]) {
    float x[8], y[8];
    for (uint32_t i = 0; i < 8u; ++i) x[i] = a[i];
    for (uint32_t off = 4u; off != 0u; off >>= 1) {
        for (uint32_t i = 0; i < 8u; ++i) y[i] = x[i] + x[i ^ off];
        for (uint32_t i = 0; i < 8u; ++i) x[i] = y[i];
    }
    return x[0];
}

double rel_l2_f32_f64(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / (den > 0.0 ? den : 1.0));
}

double swiglu_ref64(double g, double u, double limit) {
    const double gc = (g < limit) ? g : limit;
    const double uc = (u > limit) ? limit : ((u < -limit) ? -limit : u);
    return (gc / (1.0 + std::exp(-gc))) * uc;
}

// --- production packer -> row-interleaved image (codes then meta per row) -------------------------
struct Q3Plane {
    uint32_t rows = 0, cols = 0, stride = 0;
    std::vector<uint8_t> bytes;  // rows * stride
};

Q3Plane pack_q3_plane(const std::vector<float>& w, uint32_t rows, uint32_t cols, uint64_t seed, bool edge_groups) {
    std::vector<float> src = w;
    if (edge_groups) {
        // Force one group with zero point 0 and one with zero point 7 through the real packer.
        Rng g(seed ^ 0x51u);
        // group 0 (row 0, cols 0..63): min=0, max=1 -> zero point 0
        for (uint32_t j = 0; j < 64u; ++j) src[j] = g.uniform(0.0f, 1.0f);
        src[0] = 0.0f;
        src[1] = 1.0f;
        // group 1 (row 0, cols 64..127): min=-7, max=0 -> d=1, zero point 7
        for (uint32_t j = 64u; j < 128u; ++j) src[j] = g.uniform(-7.0f, 0.0f);
        src[64] = -7.0f;
        src[65] = 0.0f;
    }
    const PackedVjSub4 p = vegajet::quant::pack_f32_to_vj_sub4(src.data(), rows, cols, NativeFormat::VJ_Q3_DOT8, 64u);
    Q3Plane out;
    out.rows = rows;
    out.cols = cols;
    const uint32_t nblk = cols / 32u;
    const uint32_t code_bytes = nblk * 12u;
    const uint32_t meta_bytes = (cols / 64u) * 4u;
    out.stride = code_bytes + meta_bytes;
    out.bytes.resize(static_cast<size_t>(rows) * out.stride);
    VJ_CHECK(p.qs.size() == static_cast<size_t>(rows) * nblk * 3u + 4u);
    for (uint32_t r = 0; r < rows; ++r) {
        uint8_t* dst = out.bytes.data() + static_cast<size_t>(r) * out.stride;
        std::memcpy(dst, reinterpret_cast<const uint8_t*>(p.qs.data()) + static_cast<size_t>(r) * code_bytes, code_bytes);
        std::memcpy(dst + code_bytes,
                    reinterpret_cast<const uint8_t*>(p.dm.data()) + static_cast<size_t>(r) * meta_bytes, meta_bytes);
    }
    return out;
}

struct Q4Plane {
    uint32_t rows = 0, cols = 0, stride = 0;
    std::vector<uint8_t> bytes;
};

Q4Plane pack_q4_plane(const std::vector<float>& w, uint32_t rows, uint32_t cols) {
    const PackedVjQ4Dot8 p = vegajet::quant::pack_f32_to_vj_q4_dot8(w.data(), rows, cols, false);
    Q4Plane out;
    out.rows = rows;
    out.cols = cols;
    const uint32_t code_bytes = cols / 2u;
    const uint32_t meta_bytes = (cols / 32u) * 2u;
    out.stride = code_bytes + meta_bytes;
    out.bytes.resize(static_cast<size_t>(rows) * out.stride);
    for (uint32_t r = 0; r < rows; ++r) {
        uint8_t* dst = out.bytes.data() + static_cast<size_t>(r) * out.stride;
        std::memcpy(dst, reinterpret_cast<const uint8_t*>(p.qs.data()) + static_cast<size_t>(r) * code_bytes, code_bytes);
        std::memcpy(dst + code_bytes,
                    reinterpret_cast<const uint8_t*>(p.ds.data()) + static_cast<size_t>(r) * meta_bytes, meta_bytes);
    }
    return out;
}

std::vector<Q3Plane> make_experts(uint32_t rows, uint32_t cols, uint64_t seed0, bool edge) {
    std::vector<Q3Plane> v;
    for (uint32_t e = 0; e < kExperts; ++e) {
        Rng rg(seed0 + e * 0x9E3779B97F4A7C15ull);
        std::vector<float> w(static_cast<size_t>(rows) * cols);
        for (float& x : w) x = rg.uniform(-1.0f, 1.0f);
        v.push_back(pack_q3_plane(w, rows, cols, seed0 + e, edge));
    }
    return v;
}

Q4Plane make_shared(uint32_t rows, uint32_t cols, uint64_t seed) {
    Rng rg(seed);
    std::vector<float> w(static_cast<size_t>(rows) * cols);
    for (float& x : w) x = rg.uniform(-1.0f, 1.0f);
    return pack_q4_plane(w, rows, cols);
}

// --- kernel-shared decoders on host --------------------------------------------------------------
int32_t host_dot_q3(const uint8_t* row, uint32_t b, const uint8_t* act_block) {
    const uint32_t* w = reinterpret_cast<const uint32_t*>(row + static_cast<size_t>(b) * 12u);
    uint32_t s[8];
    k7_q3_lanes(w[0], w[1], w[2], s);
    int32_t d = 0;
    for (uint32_t j = 0; j < 8u; ++j) {
        uint32_t xw;
        std::memcpy(&xw, act_block + 4u * j, 4);
        for (uint32_t k = 0; k < 4u; ++k) {
            const int8_t a = static_cast<int8_t>((s[j] >> (8u * k)) & 0xFFu);
            const int8_t x = static_cast<int8_t>((xw >> (8u * k)) & 0xFFu);
            d += static_cast<int32_t>(a) * static_cast<int32_t>(x);
        }
    }
    return d;
}
int32_t host_dot_q4(const uint8_t* row, uint32_t cols, uint32_t b, const uint8_t* act_block) {
    const uint32_t* w = reinterpret_cast<const uint32_t*>(row + static_cast<size_t>(b) * 16u);
    uint32_t ww[4] = {w[0], w[1], w[2], w[3]};
    int8_t codes[32];
    k7_q4_codes(ww, codes);
    int32_t d = 0;
    (void)cols;
    for (uint32_t at = 0; at < 32u; ++at)
        d += static_cast<int32_t>(codes[at]) * static_cast<int32_t>(rd_i8(act_block + k7_perm_nibble(at)));
    return d;
}
void q3_meta(const uint8_t* row, uint32_t cols, uint32_t b, float* sc, float* zp) {
    const uint32_t code_bytes = (cols / 32u) * 12u;
    const uint32_t word = rd32(row + code_bytes + (b >> 1) * 4u);
    *sc = k7_f16_to_f32(static_cast<uint16_t>(word & 0xFFFFu));
    *zp = k7_f16_to_f32(static_cast<uint16_t>(word >> 16));
}
float q4_scale(const uint8_t* row, uint32_t cols, uint32_t b) {
    const uint32_t code_bytes = cols / 2u;
    return k7_f16_to_f32(rd16(row + code_bytes + b * 2u));
}

void codec_checks() {
    Rng r(0xC0DEC0DEu);
    for (uint32_t it = 0; it < 200000u; ++it) {
        const uint32_t w0 = r.next(), w1 = r.next(), w2 = r.next();
        uint32_t s[8];
        k7_q3_lanes(w0, w1, w2, s);
        for (uint32_t j = 0; j < 8u; ++j)
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint32_t got = (s[j] >> (8u * k)) & 0xFFu;
                const uint32_t want = k7_q3_code(w0, w1, w2, k7_q3_elem(j, k));
                VJ_CHECK(got == want);
            }
    }
    for (uint32_t e = 0; e < 32u; ++e) {
        const uint32_t ps = k7_perm_stripe(e), pn = k7_perm_nibble(e);
        VJ_CHECK(k7_q3_elem(ps >> 2, ps & 3u) == e);
        VJ_CHECK(k7_q4_elem(pn >> 2, pn & 3u) == e);
    }
    // XOR-8 nibble bias used by the W4 dot: (signed_code + 8) == ((word ^ 0x88888888) nibble).
    for (uint32_t it = 0; it < 10000u; ++it) {
        const uint32_t word = r.next();
        const uint32_t bw = word ^ 0x88888888u;
        int32_t signed_dot = 0, biased_dot = 0;
        int8_t x[32];
        for (uint32_t i = 0; i < 32u; ++i) x[i] = static_cast<int8_t>(r.next() & 0xFFu);
        for (uint32_t e = 0; e < 8u; ++e) {
            const int32_t c = k7_q4_code(word, e);
            const int32_t bias = static_cast<int32_t>((bw >> (4u * e)) & 0xFu);
            VJ_CHECK(bias == c + 8);
            signed_dot += c * static_cast<int32_t>(x[e]);
            biased_dot += bias * static_cast<int32_t>(x[e]);
        }
        int32_t xsum = 0;
        for (uint32_t e = 0; e < 8u; ++e) xsum += x[e];
        VJ_CHECK(biased_dot - 8 * xsum == signed_dot);
    }
}

void nucleus_skip_checks() {
    // VEGAJET_DS41_TOPP: inactive tail slots (id=-1 and/or weight=0) contribute exactly zero and leave the active
    // combine sum unchanged; the shared slot 6 stays active.
    VJ_CHECK(!k7_slot_active(-1, 0.0f) && !k7_slot_active(0, 0.0f) && !k7_slot_active(-1, 0.5f));
    VJ_CHECK(k7_slot_active(0, 0.5f) && k7_slot_active(200, 1.0f));
    const float s[7] = {1.25f, -0.5f, 3.0f, 0.75f, 0.0f, 0.0f, 2.5f};  // slots 4,5 skipped tail experts
    const float full = k7_combine7(s[0], s[1], s[2], s[3], s[4], s[5], s[6]);
    const float kept = k7_combine7(s[0], s[1], s[2], s[3], 0.0f, 0.0f, s[6]);
    VJ_CHECK(full == kept);

    // Router parity for VEGAJET_DS41_TOPP = 0.90 / 0.92 / 0.95. The selection order is deliberately unsorted by
    // weight: vj_router_weights sorts by unbiased weight, cuts at the smallest prefix crossing top_p * total mass
    // (never below min_k=4), renormalises the kept weights to route_scale, and emits tail slots as id=-1 / w=0.
    const float route_scale = 1.5f;
    const int win_idx[6] = {33, 11, 66, 22, 55, 44};
    const float win_raw[6] = {0.12f, 0.48f, 0.03f, 0.24f, 0.06f, 0.07f};
    // Sorted-by-weight reference: (id, raw) = (11,.48) (22,.24) (33,.12) (44,.07) (55,.06) (66,.03).
    const int sorted_ids[6] = {11, 22, 33, 44, 55, 66};
    const double sorted_raw[6] = {0.48, 0.24, 0.12, 0.07, 0.06, 0.03};
    double total_raw = 0.0;
    for (double v : sorted_raw) total_raw += v;
    // Per-slot expert outputs used to prove a skipped tail never corrupts an active expert's contribution.
    const float slot_val[7] = {2.5f, -1.25f, 4.0f, 0.75f, -3.5f, 1.75f, 2.25f};
    for (float top_p : {0.90f, 0.92f, 0.95f}) {
        int ids[6];
        float ws[6];
        const int keff = vj_router_weights<6>(win_idx, win_raw, 6, route_scale, top_p, 4, 1, ids, ws);
        const double target = static_cast<double>(top_p) * total_raw;
        double cum = 0.0;
        int want_cut = 6;
        for (int j = 0; j < 6; ++j) {
            cum += sorted_raw[j];
            if (cum >= target && (j + 1) >= 4) { want_cut = j + 1; break; }
        }
        VJ_CHECK(keff == want_cut && keff >= 4 && keff < 6);  // every tested threshold truncates at least one tail slot
        // The skipped tail lies strictly below the cumulative top_p mass (no tail weight survives).
        double kept_mass = 0.0;
        for (int j = 0; j < keff; ++j) kept_mass += sorted_raw[j];
        double tail_mass = 0.0;
        for (int j = keff; j < 6; ++j) tail_mass += sorted_raw[j];
        VJ_CHECK(kept_mass >= target && kept_mass - tail_mass >= 0.0 && tail_mass > 0.0);
        float wsum = 0.0f;
        for (int j = 0; j < 6; ++j) {
            if (j < keff) {
                VJ_CHECK(ids[j] == sorted_ids[j]);
                VJ_CHECK(ws[j] > 0.0f && k7_slot_active(ids[j], ws[j]));
                wsum += ws[j];
            } else {
                VJ_CHECK(ids[j] == -1 && ws[j] == 0.0f && !k7_slot_active(ids[j], ws[j]));
            }
        }
        VJ_CHECK(std::fabs(wsum - route_scale) <= 1e-5f);
        // k7_gu/k7_down skip id=-1/weight=0 slots: the combine must equal the left-to-right sum of the kept slots
        // plus the shared slot, even if the skipped slots' hypothetical expert outputs are huge garbage.
        float active_sum = 0.0f;
        for (int j = 0; j < 6; ++j)
            if (k7_slot_active(ids[j], ws[j])) active_sum += slot_val[j] * ws[j];
        active_sum += slot_val[6];
        float kernel_slots[7];
        for (int j = 0; j < 6; ++j)
            kernel_slots[j] = k7_slot_active(ids[j], ws[j]) ? slot_val[j] * ws[j] : 0.0f;
        kernel_slots[6] = slot_val[6];
        const float combined = k7_combine7(kernel_slots[0], kernel_slots[1], kernel_slots[2], kernel_slots[3],
                                           kernel_slots[4], kernel_slots[5], kernel_slots[6]);
        VJ_CHECK(combined == active_sum);
        // Active slot contributions themselves are bit-unchanged by the skip (no tail overwrite/corruption).
        for (int j = 0; j < 6; ++j) {
            if (j < keff) VJ_CHECK(kernel_slots[j] == slot_val[j] * ws[j]);
            else VJ_CHECK(!k7_slot_active(ids[j], ws[j]) && kernel_slots[j] == 0.0f);
        }
    }
    // min_k=4 clamp must keep four experts even when top_p is tiny.
    {
        int ids[6];
        float ws[6];
        const int keff = vj_router_weights<6>(win_idx, win_raw, 6, route_scale, 0.10f, 4, 1, ids, ws);
        VJ_CHECK(keff == 4);
        VJ_CHECK(ids[0] == 11 && ids[1] == 22 && ids[2] == 33 && ids[3] == 44);
        VJ_CHECK(ids[4] == -1 && ids[5] == -1 && ws[4] == 0.0f && ws[5] == 0.0f);
    }
    std::printf("VEGAJET_DS41_TOPP 0.90/0.92/0.95: sorted tail slots id=-1/weight=0, kept weight sum == route_scale, active slots intact\n");
}

void swiglu_checks() {
    // DS41 clamp form is silu(min(g,L)) * clamp(u,-L,L), NOT min(silu(g),L).
    const float a = k7_swiglu(50.0f, 50.0f, kLimit);
    const float b = k7_swiglu(1.0f, -50.0f, kLimit);
    const float c = k7_swiglu(-1.0f, -50.0f, kLimit);
    const double silu10 = 10.0 / (1.0 + std::exp(-10.0));
    const double silu1 = 1.0 / (1.0 + std::exp(-1.0));
    const double silu_m1 = -1.0 / (1.0 + std::exp(1.0));
    VJ_CHECK(std::fabs(static_cast<double>(a) - silu10 * 10.0) <= 1e-5);
    VJ_CHECK(std::fabs(static_cast<double>(b) - silu1 * -10.0) <= 1e-5);
    VJ_CHECK(std::fabs(static_cast<double>(c) - silu_m1 * -10.0) <= 1e-5);
    // min(silu(50),10) would be 10; silu(min(50,10))*10 is 100/(1+e^-10) ~ 99.9955, not 100.
    VJ_CHECK(std::fabs(static_cast<double>(a) - 100.0) > 1e-3);
}

// The k7_quant producer: per 32-block Q8 codes, f32 scale and the plain i32 code sum, checked against an independent double-precision
// reference (scale = max|x| / 127, codes = rint(x * 127 / max|x|) clamped to +-127, sum of the codes), then fed through the same dot the
// gu kernel runs: sum_k code_k * w_k - zp * sum_k code_k must reproduce the float dot to quantisation error.
void quant_checks() {
    Rng r(0x51A7C0DEu);
    uint32_t zero_blocks = 0;
    for (uint32_t it = 0; it < 20000u; ++it) {
        float x[32];
        const float mag = (it % 7u == 0u) ? 1e-3f : (it % 5u == 0u) ? 300.0f : 3.0f;
        for (uint32_t i = 0; i < 32u; ++i) x[i] = (static_cast<int32_t>(r.next() % 2001u) - 1000) * (mag / 1000.0f);
        if (it % 97u == 0u) for (uint32_t i = 0; i < 32u; ++i) x[i] = 0.0f;  // an all-zero block: scale 0, codes 0, sum 0, no NaN
        int8_t q[32];
        float sc = -1.0f;
        int32_t sm = -1;
        k7_quant_block(x, q, &sc, &sm);
        double mx = 0.0;
        for (uint32_t i = 0; i < 32u; ++i) mx = std::max(mx, std::fabs(static_cast<double>(x[i])));
        int32_t want_sum = 0;
        for (uint32_t i = 0; i < 32u; ++i) {
            VJ_CHECK(q[i] >= -127 && q[i] <= 127);
            if (mx > 0.0) {
                const double ref = std::nearbyint(static_cast<double>(x[i]) * (127.0 / mx));
                VJ_CHECK(std::fabs(static_cast<double>(q[i]) - ref) <= 1.0);  // float vs double rounding of the same quotient: at most one code apart
                VJ_CHECK(std::fabs(static_cast<double>(q[i]) * static_cast<double>(sc) - static_cast<double>(x[i])) <= static_cast<double>(sc) * 0.5001 + 1e-30);
            } else {
                VJ_CHECK(q[i] == 0);
            }
            want_sum += q[i];
        }
        VJ_CHECK(sm == want_sum);
        VJ_CHECK(std::fabs(static_cast<double>(sc) - mx / 127.0) <= mx * 1e-6);
        zero_blocks += (mx == 0.0);
    }
    VJ_CHECK(zero_blocks > 0u);
    // the half-wave decomposition of the device kernel: block b = blockIdx * 8 + (tid >> 5), grid = ceil(nblk / 8)
    for (uint32_t dim : {64u, 4096u, 5120u}) {
        const uint32_t nblk = dim / 32u, grid = (nblk + 7u) / 8u;
        std::vector<uint8_t> hit(nblk, 0);
        for (uint32_t g = 0; g < grid; ++g)
            for (uint32_t tid = 0; tid < 256u; ++tid) {
                const uint32_t blk = g * 8u + (tid >> 5);
                if (blk < nblk) ++hit[blk];
            }
        for (uint32_t b = 0; b < nblk; ++b) VJ_CHECK(hit[b] == 32u);  // every block is covered by exactly its 32 lanes
    }
    std::printf("quant: 20000 blocks (%u all-zero) match the reference\n", zero_blocks);
}

}  // namespace

int main() {
    codec_checks();
    nucleus_skip_checks();
    swiglu_checks();
    quant_checks();

    // ---- Build real packed weight images ---------------------------------------------------------
    const std::vector<Q3Plane> gate_img = make_experts(kInter, kDim, 0x1001u, true);
    const std::vector<Q3Plane> up_img = make_experts(kInter, kDim, 0x2002u, true);
    const std::vector<Q3Plane> down_img = make_experts(kDim, kInter, 0x3003u, false);
    const Q4Plane sh_gate_img = make_shared(kInter, kDim, 0x4004u);
    const Q4Plane sh_up_img = make_shared(kInter, kDim, 0x5005u);
    const Q4Plane sh_down_img = make_shared(kDim, kInter, 0x6006u);

    const uint32_t q3_gate_stride = kDim / 32u * 12u + (kDim / 64u) * 4u;  // 2240
    const uint32_t q4_gate_stride = kDim / 2u + (kDim / 32u) * 2u;        // 2880
    const uint32_t q3_down_stride = kInter / 32u * 12u + (kInter / 64u) * 4u;  // 336
    const uint32_t q4_down_stride = kInter / 2u + (kInter / 32u) * 2u;         // 432
    VJ_CHECK(q3_gate_stride == 2240u && q4_gate_stride == 2880u);
    VJ_CHECK(q3_down_stride == 336u && q4_down_stride == 432u);
    for (uint32_t e = 0; e < kExperts; ++e) {
        VJ_CHECK(gate_img[e].stride == q3_gate_stride && gate_img[e].rows == kInter && gate_img[e].cols == kDim);
        VJ_CHECK(up_img[e].stride == q3_gate_stride);
        VJ_CHECK(down_img[e].stride == q3_down_stride && down_img[e].rows == kDim && down_img[e].cols == kInter);
    }
    VJ_CHECK(sh_gate_img.stride == q4_gate_stride && sh_up_img.stride == q4_gate_stride);
    VJ_CHECK(sh_down_img.stride == q4_down_stride);

    // Zero point 0 and 7 must really occur in the packed images.
    uint32_t seen_z0 = 0, seen_z7 = 0;
    for (uint32_t e = 0; e < kExperts; ++e) {
        for (uint32_t b = 0; b < kDim / 32u; b += 2u) {
            float sc, zp;
            q3_meta(gate_img[e].bytes.data(), kDim, b, &sc, &zp);
            seen_z0 += (zp == 0.0f);
            seen_z7 += (zp == 7.0f);
        }
    }
    VJ_CHECK(seen_z0 > 0u && seen_z7 > 0u);
    std::printf("packed zero points: z0=%u z7=%u\n", seen_z0, seen_z7);

    // Fractional routing weights below 1.0 (W31 readfirstlane truncation would zero these).
    std::vector<float> w7 = {0.0625f, 0.125f, 0.25f, 0.375f, 0.5f, 0.75f};
    for (float v : w7) VJ_CHECK(v > 0.0f && v < 1.0f);
    std::vector<int32_t> idx6 = {0, 1, 0, 1, 0, 1};

    // ---- Input Q8 activation x [dim] -------------------------------------------------------------
    Rng xr(0x7777u);
    std::vector<float> xf(kDim);
    for (float& v : xf) v = xr.uniform(-1.0f, 1.0f);
    std::vector<int8_t> xq(kDim);
    std::vector<float> xs(kDim / 32u);
    std::vector<int32_t> xsum(kDim / 32u);
    for (uint32_t b = 0; b < kDim / 32u; ++b) {
        float mx = 0.0f;
        for (uint32_t i = 0; i < 32u; ++i) mx = std::max(mx, std::fabs(xf[b * 32u + i]));
        const float sc = k7_q8_scale(mx), inv = k7_q8_inv(mx);
        int32_t s = 0;
        for (uint32_t i = 0; i < 32u; ++i) {
            const int32_t q = k7_q8_round(xf[b * 32u + i], inv);
            xq[b * 32u + i] = static_cast<int8_t>(q);
            s += q;
        }
        xs[b] = sc;
        xsum[b] = s;
    }

    // Stage input x in the two codec orders (exactly as 1a does).
    const uint32_t nblk_k = kDim / 32u;
    std::vector<uint8_t> staged_q3(kDim), staged_q4(kDim);
    for (uint32_t b = 0; b < nblk_k; ++b) {
        for (uint32_t j = 0; j < 8u; ++j)
            for (uint32_t k = 0; k < 4u; ++k) {
                staged_q3[b * 32u + 4u * j + k] = static_cast<uint8_t>(xq[b * 32u + k7_q3_elem(j, k)]);
                staged_q4[b * 32u + 4u * j + k] = static_cast<uint8_t>(xq[b * 32u + k7_q4_elem(j, k)]);
            }
    }

    // Fused k7_gu LDS prologue parity: quantising fr directly per 32-element block and writing the code at
    // k7_perm_{stripe,nibble}(lane) must reproduce the separate k7_quant image staged in codec order above.
    {
        std::vector<uint8_t> fused_q3(kDim), fused_q4(kDim);
        for (uint32_t blk = 0; blk < nblk_k; ++blk) {
            int8_t q[32];
            float sc = -1.0f;
            int32_t sm = -1;
            k7_quant_block(&xf[blk * 32u], q, &sc, &sm);
            VJ_CHECK(sc == xs[blk] && sm == xsum[blk]);
            for (uint32_t i = 0; i < 32u; ++i) {
                fused_q3[blk * 32u + k7_perm_stripe(i)] = static_cast<uint8_t>(q[i]);
                fused_q4[blk * 32u + k7_perm_nibble(i)] = static_cast<uint8_t>(q[i]);
            }
        }
        VJ_CHECK(fused_q3 == staged_q3 && fused_q4 == staged_q4);
        std::printf("fused k7_gu quant staging matches k7_quant codec order\n");
    }

    const uint32_t nblk_out = kInter / 32u;
    std::vector<int8_t> eaq(static_cast<size_t>(kSlots7) * kInter);
    std::vector<float> eas(static_cast<size_t>(kSlots7) * nblk_out);
    std::vector<int32_t> easum(static_cast<size_t>(kSlots7) * nblk_out);

    // ---- 1a CPU model (kernel shared decoder + SwiGLU + Q8 quant), plus fp64 ref ---------------
    std::vector<float> act_f32_all(static_cast<size_t>(kSlots7) * kInter);
    std::vector<double> act_f64_all(static_cast<size_t>(kSlots7) * kInter);
    bool seen_g_gt10 = false, seen_u_gt10 = false, seen_u_ltm10 = false;

    for (uint32_t slot = 0; slot < kSlots7; ++slot) {
        const bool shared = (slot == 6u);
        const Q3Plane* gp = nullptr;
        const Q3Plane* up = nullptr;
        if (!shared) {
            const uint32_t e = static_cast<uint32_t>(idx6[slot]);
            gp = &gate_img[e];
            up = &up_img[e];
        }
        const uint32_t nblk = nblk_k;
        std::vector<float> gate_vals(kInter), act_vals(kInter);
        std::vector<double> gate_ref64(kInter), act_ref64(kInter);
        for (uint32_t phase = 0; phase < 2u; ++phase) {
            for (uint32_t r = 0; r < kInter; ++r) {
                float lane_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (uint32_t l = 0; l < 8u; ++l) {
                    float acc = 0.0f;
                    for (uint32_t b = l; b < nblk; b += 8u) {
                        if (!shared) {
                            const uint8_t* row = (phase == 0u ? gp : up)->bytes.data() + static_cast<size_t>(r) * q3_gate_stride;
                            const int32_t dot = host_dot_q3(row, b, staged_q3.data() + b * 32u);
                            float sc, zp;
                            q3_meta(row, kDim, b, &sc, &zp);
                            acc = std::fmaf(sc * xs[b], static_cast<float>(dot) - zp * static_cast<float>(xsum[b]), acc);
                        } else {
                            const Q4Plane& sp = (phase == 0u) ? sh_gate_img : sh_up_img;
                            const uint8_t* row = sp.bytes.data() + static_cast<size_t>(r) * q4_gate_stride;
                            const int32_t dot = host_dot_q4(row, kDim, b, staged_q4.data() + b * 32u);
                            const float sc = q4_scale(row, kDim, b);
                            acc = std::fmaf(sc * xs[b], static_cast<float>(dot), acc);
                        }
                    }
                    lane_acc[l] = acc;
                }
                const float val = sum8_host(lane_acc);
                if (phase == 0u) gate_vals[r] = val;
                else act_vals[r] = k7_swiglu(gate_vals[r], val, kLimit);
                if (phase == 0u && val > 10.0f) seen_g_gt10 = true;
                if (phase == 1u && val > 10.0f) seen_u_gt10 = true;
                if (phase == 1u && val < -10.0f) seen_u_ltm10 = true;

                // Independent fp64 reference over the same packed bytes, in element order.
                double acc64 = 0.0;
                for (uint32_t b = 0; b < nblk; ++b) {
                    if (!shared) {
                        const uint8_t* row = (phase == 0u ? gp : up)->bytes.data() + static_cast<size_t>(r) * q3_gate_stride;
                        const uint32_t* ww = reinterpret_cast<const uint32_t*>(row + static_cast<size_t>(b) * 12u);
                        const uint32_t w0 = ww[0], w1 = ww[1], w2 = ww[2];
                        double dot = 0.0;
                        for (uint32_t e = 0; e < 32u; ++e)
                            dot += static_cast<double>(k7_q3_code(w0, w1, w2, e)) *
                                   static_cast<double>(xq[b * 32u + e]);
                        float sc, zp;
                        q3_meta(row, kDim, b, &sc, &zp);
                        acc64 += static_cast<double>(sc) * static_cast<double>(xs[b]) *
                                 (dot - static_cast<double>(zp) * static_cast<double>(xsum[b]));
                    } else {
                        const Q4Plane& sp = (phase == 0u) ? sh_gate_img : sh_up_img;
                        const uint8_t* row = sp.bytes.data() + static_cast<size_t>(r) * q4_gate_stride;
                        const uint32_t* ww = reinterpret_cast<const uint32_t*>(row + static_cast<size_t>(b) * 16u);
                        const uint32_t w4[4] = {ww[0], ww[1], ww[2], ww[3]};
                        int8_t codes[32];
                        k7_q4_codes(w4, codes);
                        double dot = 0.0;
                        for (uint32_t e = 0; e < 32u; ++e)
                            dot += static_cast<double>(codes[e]) * static_cast<double>(xq[b * 32u + e]);
                        acc64 += static_cast<double>(q4_scale(row, kDim, b)) * static_cast<double>(xs[b]) * dot;
                    }
                }
                if (phase == 0u) gate_ref64[r] = acc64;
                else act_ref64[r] = swiglu_ref64(gate_ref64[r], acc64, static_cast<double>(kLimit));
            }
        }
        for (uint32_t r = 0; r < kInter; ++r) {
            act_f32_all[static_cast<size_t>(slot) * kInter + r] = act_vals[r];
            act_f64_all[static_cast<size_t>(slot) * kInter + r] = act_ref64[r];
        }
        // Q8 quantise each 32-row block exactly as 1a, then write in the slot's codec order.
        for (uint32_t blk = 0; blk < nblk_out; ++blk) {
            float mx = 0.0f;
            for (uint32_t i = 0; i < 32u; ++i) mx = std::max(mx, std::fabs(act_vals[blk * 32u + i]));
            const float sc = k7_q8_scale(mx), inv = k7_q8_inv(mx);
            int32_t isum = 0;
            for (uint32_t i = 0; i < 32u; ++i) {
                const int32_t q = k7_q8_round(act_vals[blk * 32u + i], inv);
                isum += q;
                const uint32_t p = shared ? k7_perm_nibble(i) : k7_perm_stripe(i);
                eaq[static_cast<size_t>(slot) * kInter + blk * 32u + p] = static_cast<int8_t>(q);
            }
            eas[static_cast<size_t>(slot) * nblk_out + blk] = sc;
            easum[static_cast<size_t>(slot) * nblk_out + blk] = isum;
        }
    }
    VJ_CHECK(seen_g_gt10 && seen_u_gt10 && seen_u_ltm10);
    // easum is the integer sum of the 32 code bytes of its block (permutation invariant).
    for (uint32_t slot = 0; slot < kSlots7; ++slot)
        for (uint32_t blk = 0; blk < nblk_out; ++blk) {
            int32_t s = 0;
            for (uint32_t p = 0; p < 32u; ++p)
                s += static_cast<int32_t>(eaq[static_cast<size_t>(slot) * kInter + blk * 32u + p]);
            VJ_CHECK(s == easum[static_cast<size_t>(slot) * nblk_out + blk]);
        }
    const double rel_1a = rel_l2_f32_f64(act_f32_all, act_f64_all);
    std::printf("1a activation relL2 (f32 shared math vs fp64): %.3e\n", rel_1a);
    VJ_CHECK(rel_1a <= 1e-6);

    // ---- 1b CPU model (down + combine in order 0..6) and fp64 reference -------------------------
    std::vector<float> out_f32(kDim);
    std::vector<double> out_f64(kDim);
    const uint32_t nblk_d = kInter / 32u;
    for (uint32_t r = 0; r < kDim; ++r) {
        float ed[7];
        for (uint32_t slot = 0; slot < kSlots7; ++slot) {
            const bool shared = (slot == 6u);
            float lane_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (!shared) {
                const uint32_t e = static_cast<uint32_t>(idx6[slot]);
                const uint8_t* row = down_img[e].bytes.data() + static_cast<size_t>(r) * q3_down_stride;
                for (uint32_t l = 0; l < 8u; ++l) {
                    float acc = 0.0f;
                    for (uint32_t b = l; b < nblk_d; b += 8u) {
                        const uint8_t* actb = reinterpret_cast<const uint8_t*>(eaq.data()) + static_cast<size_t>(slot) * kInter + b * 32u;
                        const int32_t dot = host_dot_q3(row, b, actb);
                        float sc, zp;
                        q3_meta(row, kInter, b, &sc, &zp);
                        const size_t ai = static_cast<size_t>(slot) * nblk_d + b;
                        acc = std::fmaf(sc * eas[ai], static_cast<float>(dot) - zp * static_cast<float>(easum[ai]), acc);
                    }
                    lane_acc[l] = acc;
                }
                ed[slot] = w7[slot] * sum8_host(lane_acc);
            } else {
                const uint8_t* row = sh_down_img.bytes.data() + static_cast<size_t>(r) * q4_down_stride;
                for (uint32_t l = 0; l < 8u; ++l) {
                    float acc = 0.0f;
                    for (uint32_t b = l; b < nblk_d; b += 8u) {
                        const uint8_t* actb = reinterpret_cast<const uint8_t*>(eaq.data()) + static_cast<size_t>(6u) * kInter + b * 32u;
                        const int32_t dot = host_dot_q4(row, kInter, b, actb);
                        const float sc = q4_scale(row, kInter, b);
                        const size_t ai = static_cast<size_t>(6u) * nblk_d + b;
                        acc = std::fmaf(sc * eas[ai], static_cast<float>(dot), acc);
                    }
                    lane_acc[l] = acc;
                }
                ed[slot] = sum8_host(lane_acc);
            }
        }
        out_f32[r] = k7_combine7(ed[0], ed[1], ed[2], ed[3], ed[4], ed[5], ed[6]);

        // fp64 reference from the same packed weights and the same quantised activation bytes.
        double sum64 = 0.0;
        for (uint32_t slot = 0; slot < kSlots7; ++slot) {
            double acc = 0.0;
            if (slot < 6u) {
                const uint32_t e = static_cast<uint32_t>(idx6[slot]);
                const uint8_t* row = down_img[e].bytes.data() + static_cast<size_t>(r) * q3_down_stride;
                for (uint32_t b = 0; b < nblk_d; ++b) {
                    const uint32_t* ww = reinterpret_cast<const uint32_t*>(row + static_cast<size_t>(b) * 12u);
                    const uint32_t w0 = ww[0], w1 = ww[1], w2 = ww[2];
                    double dot = 0.0;
                    for (uint32_t e2 = 0; e2 < 32u; ++e2) {
                        const uint32_t p = k7_perm_stripe(e2);
                        const int8_t xa = eaq[static_cast<size_t>(slot) * kInter + b * 32u + p];
                        dot += static_cast<double>(k7_q3_code(w0, w1, w2, e2)) * static_cast<double>(xa);
                    }
                    float sc, zp;
                    q3_meta(row, kInter, b, &sc, &zp);
                    const size_t ai = static_cast<size_t>(slot) * nblk_d + b;
                    acc += static_cast<double>(sc) * static_cast<double>(eas[ai]) *
                           (dot - static_cast<double>(zp) * static_cast<double>(easum[ai]));
                }
                sum64 += static_cast<double>(w7[slot]) * acc;
            } else {
                const uint8_t* row = sh_down_img.bytes.data() + static_cast<size_t>(r) * q4_down_stride;
                for (uint32_t b = 0; b < nblk_d; ++b) {
                    const uint32_t* ww = reinterpret_cast<const uint32_t*>(row + static_cast<size_t>(b) * 16u);
                    const uint32_t w4[4] = {ww[0], ww[1], ww[2], ww[3]};
                    int8_t codes[32];
                    k7_q4_codes(w4, codes);
                    double dot = 0.0;
                    for (uint32_t e2 = 0; e2 < 32u; ++e2) {
                        const uint32_t p = k7_perm_nibble(e2);
                        const int8_t xa = eaq[static_cast<size_t>(6u) * kInter + b * 32u + p];
                        dot += static_cast<double>(codes[e2]) * static_cast<double>(xa);
                    }
                    const size_t ai = static_cast<size_t>(6u) * nblk_d + b;
                    acc += static_cast<double>(q4_scale(row, kInter, b)) * static_cast<double>(eas[ai]) * dot;
                }
                sum64 += acc;
            }
        }
        out_f64[r] = sum64;
    }
    const double rel_1b = rel_l2_f32_f64(out_f32, out_f64);
    std::printf("1b pre-wire output relL2 (f32 shared math vs fp64): %.3e\n", rel_1b);
    VJ_CHECK(rel_1b <= 1e-6);

    // ---- Fused k7_down hc_post epilogue (VJ_DS41_K7_HC_POST=1) ----------------------------------
    // The fused kernel applies y[k] = post[k] * f + sum_j comb[j][k] * res[j] to each reduced output row of fo
    // while fo is still in registers, updating all four hc streams in place. Check the same element expression
    // (k7_hc_post_elem, left-associative sum) against an independent fp64 transcription of model.py hc_post on
    // the FP16-wire output (frozen f = wire_f32), and against the separate-launch formula on the same f. relL2 limit 1e-4.
    std::vector<float> wire_f32(kDim);
    for (uint32_t p = 0; p < kDim / 2u; ++p) {
        const uint32_t w0 = k7_pack_pair_f16(out_f32[2u * p], out_f32[2u * p + 1u]);
        wire_f32[2u * p] = k7_wire_reduce3(w0, 0u, 0u, 0u);
        wire_f32[2u * p + 1u] = k7_wire_reduce3(w0, 0u, 0u, 1u);
    }
    {
        Rng hr(0x4C0FFEE1u);
        std::vector<float> res_all(static_cast<size_t>(4u) * kDim);
        for (float& v : res_all) v = hr.uniform(-1.5f, 1.5f);
        float post[4], comb[16];
        for (uint32_t k = 0; k < 4u; ++k) post[k] = hr.uniform(0.05f, 2.0f);
        for (uint32_t i = 0; i < 16u; ++i) comb[i] = hr.uniform(-0.6f, 0.9f);
        std::vector<float> fused(static_cast<size_t>(4u) * kDim), separate(static_cast<size_t>(4u) * kDim);
        std::vector<double> fused_ref(static_cast<size_t>(4u) * kDim);
        for (uint32_t r = 0; r < kDim; ++r) {
            const float fv = wire_f32[r];
            const float r0 = res_all[0u * kDim + r], r1 = res_all[1u * kDim + r];
            const float r2 = res_all[2u * kDim + r], r3 = res_all[3u * kDim + r];
            for (uint32_t k = 0; k < 4u; ++k) {
                const float c0 = comb[0u * 4u + k], c1 = comb[1u * 4u + k];
                const float c2 = comb[2u * 4u + k], c3 = comb[3u * 4u + k];
                fused[k * kDim + r] = k7_hc_post_elem(fv, r0, r1, r2, r3, post[k], c0, c1, c2, c3);
                // Separate-launch formula: po[k] * f + (c0*r0 + c1*r1 + c2*r2 + c3*r3), same operand order.
                separate[k * kDim + r] = post[k] * fv + (c0 * r0 + c1 * r1 + c2 * r2 + c3 * r3);
                // Independent fp64 model.py hc_post reference over the same f / residual / coefficients.
                fused_ref[k * kDim + r] =
                    static_cast<double>(post[k]) * static_cast<double>(fv) +
                    (static_cast<double>(c0) * static_cast<double>(r0) +
                     static_cast<double>(c1) * static_cast<double>(r1) +
                     static_cast<double>(c2) * static_cast<double>(r2) +
                     static_cast<double>(c3) * static_cast<double>(r3));
            }
        }
        const double rel_fused = rel_l2_f32_f64(fused, fused_ref);
        const double rel_sep = rel_l2_f32_f64(separate, fused_ref);
        std::printf("fused hc_post relL2 (shared math vs fp64): %.3e (separate %.3e)\n", rel_fused, rel_sep);
        VJ_CHECK(rel_fused <= 1e-4);
        VJ_CHECK(rel_sep <= 1e-4);
        // Negative control: a transposed-comb implementation (comb[k][j]) must be clearly distinguishable.
        std::vector<float> transposed(static_cast<size_t>(4u) * kDim);
        for (uint32_t r = 0; r < kDim; ++r) {
            const float fv = wire_f32[r];
            const float rv[4] = {res_all[0u * kDim + r], res_all[1u * kDim + r],
                                 res_all[2u * kDim + r], res_all[3u * kDim + r]};
            for (uint32_t k = 0; k < 4u; ++k) {
                float sum = 0.0f;
                for (uint32_t j = 0; j < 4u; ++j) sum += comb[k * 4u + j] * rv[j];
                transposed[k * kDim + r] = post[k] * fv + sum;
            }
        }
        const double rel_bad = rel_l2_f32_f64(transposed, fused_ref);
        std::printf("fused hc_post transposed-comb negative control relL2: %.3e\n", rel_bad);
        VJ_CHECK(rel_bad > 1e-4);
    }

    // ---- FP16 wire BAR0 math --------------------------------------------------------------------
    // A) single-rank result through the FP16 wire (other two cards zero) -> <= 3e-4 vs fp64.
    const double rel_wire = rel_l2_f32_f64(wire_f32, out_f64);
    std::printf("FP16-wire output relL2 vs fp64: %.3e\n", rel_wire);
    VJ_CHECK(rel_wire <= 3e-4);

    // B) three cards with different data on each rank, both banking epochs, slot = me formula.
    {
        const uint32_t n = 3u, half = kDim / 2u;
        std::vector<std::vector<float>> part(3, std::vector<float>(kDim));
        for (uint32_t c = 0; c < 3u; ++c)
            for (uint32_t r = 0; r < kDim; ++r)
                part[c][r] = (0.5f + 0.25f * static_cast<float>(c)) *
                             (1.0f + 0.3f * std::sin(0.017f * static_cast<float>(r) + static_cast<float>(c)));
        for (uint32_t epoch = 1u; epoch <= 2u; ++epoch) {
            std::vector<uint32_t> rx(static_cast<size_t>(2u) * n * half, 0u);
            for (uint32_t me = 0; me < n; ++me)
                for (uint32_t p = 0; p < half; ++p) {
                    const uint64_t wi = k7_rx_word_index(epoch, n, half, me, 2u * p);
                    VJ_CHECK(wi == static_cast<uint64_t>(epoch & 1u) * n * half + static_cast<uint64_t>(me) * half + p);
                    rx[wi] = k7_pack_pair_f16(part[me][2u * p], part[me][2u * p + 1u]);
                }
            const uint64_t bank = static_cast<uint64_t>(epoch & 1u) * n * half;
            std::vector<float> got(kDim);
            std::vector<double> ref(kDim);
            for (uint32_t r = 0; r < kDim; ++r) {
                const uint32_t p = r >> 1;
                const uint32_t w0 = rx[bank + 0ull * half + p];
                const uint32_t w1 = rx[bank + 1ull * half + p];
                const uint32_t w2 = rx[bank + 2ull * half + p];
                got[r] = k7_wire_reduce3(w0, w1, w2, r & 1u);
                ref[r] = static_cast<double>(part[0][r]) + static_cast<double>(part[1][r]) + static_cast<double>(part[2][r]);
            }
            const double rl = rel_l2_f32_f64(got, ref);
            std::printf("FP16-wire 3-rank epoch=%u relL2 vs fp64: %.3e\n", epoch, rl);
            VJ_CHECK(rl <= 3e-4);
        }
    }

    // The routing weights are all fractional < 1 and were applied in the combine reference.
    std::printf("DS41 spec 1 CPU parity PASS\n");
    return 0;
}
