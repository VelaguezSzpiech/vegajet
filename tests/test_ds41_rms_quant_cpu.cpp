// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU parity gate for ops/kernels/vj_ds41_rms_quant.hip.
// Replays the exact RmsF32 + Sub4/Q8 block arithmetic on the three DS41 attention norm widths (512 / 1280 / 5120)
// and all three modes:
//   mode 0: fp32 out + packed int4 Sub4 {q_packed, scale, sum}
//   mode 1: fp32 out + Canonical Q8_1 {q_i8, scale} (also the out=null attn_norm form)
//   mode 2: fp32 out only
// The reference is an independent host transcription of vj_universal_vm.hip's rms_f32 + quant_block.
#define VJ_DS41_RMS_QUANT_CPU_EMU 1
#include "ops/kernels/vj_ds41_rms_quant.hip"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using vjds41spec::RmsQuantArgs;
using vjds41spec::RmsQuantPairArgs;
using namespace vjrmsq;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

float f32_from_bits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
uint32_t bits_from_f32(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

// Host transcription of vj_universal_vm.hip's rms_f32 (row 0) + quant_block(Sub4Activation / Q8).
struct Ref {
    std::vector<float> out, sc, deq;
    std::vector<uint8_t> q;
    float inv = 0.0f;
};

Ref reference(uint32_t cols, const std::vector<float>& x, const std::vector<float>& w, float eps, uint32_t mode) {
    Ref r;
    r.out.resize(cols);
    const uint32_t nb = cols / 32u;
    // wave_sum(ss): 64 lanes, c = lane .. cols step 64, then the xor butterfly 32,16,8,4,2,1
    float lanes[64];
    for (uint32_t l = 0; l < 64u; ++l) {
        float ss = 0.0f;
        for (uint32_t c = l; c < cols; c += 64u) ss = std::fma(x[c], x[c], ss);
        lanes[l] = ss;
    }
    for (uint32_t mask = 32u; mask != 0u; mask >>= 1u) {
        float tmp[64];
        for (uint32_t i = 0; i < 64u; ++i) tmp[i] = lanes[i] + lanes[i ^ mask];
        for (uint32_t i = 0; i < 64u; ++i) lanes[i] = tmp[i];
    }
    r.inv = 1.0f / std::sqrt(lanes[0] / static_cast<float>(cols) + eps);
    for (uint32_t i = 0; i < cols; ++i) r.out[i] = (x[i] * r.inv) * w[i];
    if (mode == 2u) return r;
    r.deq.resize(cols);
    if (mode == 1u) {
        r.q.resize(cols);
        r.sc.resize(nb);
        for (uint32_t b = 0; b < nb; ++b) {
            float mx = 0.0f;
            for (uint32_t j = 0; j < 32u; ++j) mx = std::fmax(mx, std::fabs(r.out[b * 32u + j]));
            const float d = mx * (1.0f / 127.0f);
            const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
            r.sc[b] = d;
            for (uint32_t j = 0; j < 32u; ++j) {
                int32_t c = static_cast<int32_t>(std::nearbyint(r.out[b * 32u + j] * id));
                c = c > 127 ? 127 : (c < -127 ? -127 : c);
                r.q[b * 32u + j] = static_cast<uint8_t>(static_cast<int8_t>(c));
                r.deq[b * 32u + j] = static_cast<float>(c) * d;
            }
        }
    } else {
        r.q.resize(cols / 2u);
        r.sc.resize(nb * 2u);
        for (uint32_t b = 0; b < nb; ++b) {
            float mx = 0.0f;
            for (uint32_t j = 0; j < 32u; ++j) mx = std::fmax(mx, std::fabs(r.out[b * 32u + j]));
            const float d = mx * (1.0f / 7.0f);
            const float id = mx > 0.0f ? 7.0f / mx : 0.0f;
            int32_t code[32];
            float sum = 0.0f;
            for (uint32_t j = 0; j < 32u; ++j) {
                int32_t c = static_cast<int32_t>(std::nearbyint(r.out[b * 32u + j] * id));
                c = c > 7 ? 7 : (c < -8 ? -8 : c);
                code[j] = c;
                sum += static_cast<float>(c);
            }
            r.sc[2u * b] = d;
            r.sc[2u * b + 1u] = d * sum;
            for (uint32_t j = 0; j < 32u; j += 2u) {
                const uint32_t lo = static_cast<uint32_t>(code[j]) & 0xFu;
                const uint32_t hi = static_cast<uint32_t>(code[j + 1u]) & 0xFu;
                r.q[b * 16u + (j >> 1)] = static_cast<uint8_t>(lo | (hi << 4));
                int32_t c0 = code[j];
                int32_t c1 = code[j + 1u];
                r.deq[b * 32u + j] = static_cast<float>(c0) * d;
                r.deq[b * 32u + j + 1u] = static_cast<float>(c1) * d;
            }
        }
    }
    return r;
}

double rel_l2(const std::vector<float>& got, const std::vector<float>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return den > 0.0 ? std::sqrt(num / den) : (num > 0.0 ? 1.0 : 0.0);
}

void run_case(uint32_t cols, uint32_t mode, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(cols), w(cols);
    for (uint32_t i = 0; i < cols; ++i) { x[i] = nd(rng); w[i] = 0.5f + 0.5f * std::fabs(nd(rng)); }
    const float eps = 1e-20f;
    const Ref ref = reference(cols, x, w, eps, mode);

    std::vector<float> out(cols, -7.0f), sc(cols / 16u + 4u, -3.0f);
    std::vector<uint8_t> q(cols, 0xA5u);
    RmsQuantArgs a{};
    a.x = reinterpret_cast<uint64_t>(x.data());
    a.w = reinterpret_cast<uint64_t>(w.data());
    a.out = reinterpret_cast<uint64_t>(out.data());
    a.q = reinterpret_cast<uint64_t>(q.data());
    a.sc = reinterpret_cast<uint64_t>(sc.data());
    a.cols = cols;
    a.mode = mode;
    a.eps = eps;
    vj_ds41_rms_quant_cpu(a);

    const double out_rel = rel_l2(out, ref.out);
    if (!(out_rel < 1e-6)) {
        std::printf("  cols=%u mode=%u out relL2=%.3g\n", cols, mode, out_rel);
        ++fails;
    }
    if (mode == 2u) {
        std::printf("mode 2 cols=%-4u out relL2=%.3g\n", cols, out_rel);
        return;
    }
    if (mode == 0u) {
        const bool q_eq = std::memcmp(q.data(), ref.q.data(), cols / 2u) == 0;
        const bool sc_eq = std::memcmp(sc.data(), ref.sc.data(), (cols / 32u) * 2u * sizeof(float)) == 0;
        CHECK(q_eq);
        CHECK(sc_eq);
        std::vector<float> deq(cols), got_deq(cols);
        for (uint32_t b = 0; b < cols / 32u; ++b)
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint32_t c = b * 32u + j;
                const uint8_t byte = q[b * 16u + (j >> 1)];
                uint32_t nib = (j & 1u) ? (byte >> 4) : (byte & 0xFu);
                int32_t iv = static_cast<int32_t>(nib);
                if (iv & 8) iv -= 16;
                got_deq[c] = static_cast<float>(iv) * sc[2u * b];
            }
        const double deq_rel = rel_l2(got_deq, ref.deq);
        CHECK(deq_rel < 1e-6);
        std::printf("mode 0 cols=%-4u out relL2=%.3g deq relL2=%.3g q_exact=%d sc_exact=%d\n",
                    cols, out_rel, deq_rel, int(q_eq), int(sc_eq));
    } else {
        const bool q_eq = std::memcmp(q.data(), ref.q.data(), cols) == 0;
        const bool sc_eq = std::memcmp(sc.data(), ref.sc.data(), (cols / 32u) * sizeof(float)) == 0;
        CHECK(q_eq);
        CHECK(sc_eq);
        std::vector<float> got_deq(cols);
        for (uint32_t b = 0; b < cols / 32u; ++b)
            for (uint32_t j = 0; j < 32u; ++j) {
                const uint32_t c = b * 32u + j;
                got_deq[c] = static_cast<float>(static_cast<int8_t>(q[c])) * sc[b];
            }
        const double deq_rel = rel_l2(got_deq, ref.deq);
        CHECK(deq_rel < 1e-6);
        std::printf("mode 1 cols=%-4u out relL2=%.3g deq relL2=%.3g q_exact=%d sc_exact=%d\n",
                    cols, out_rel, deq_rel, int(q_eq), int(sc_eq));
    }
}

void run_mode1_no_out(uint32_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(cols), w(cols);
    for (uint32_t i = 0; i < cols; ++i) { x[i] = nd(rng); w[i] = 0.5f + 0.5f * std::fabs(nd(rng)); }
    const float eps = 1e-20f;
    const Ref ref = reference(cols, x, w, eps, 1u);
    std::vector<uint8_t> q(cols, 0);
    std::vector<float> sc(cols / 32u, -1.0f);
    RmsQuantArgs a{};
    a.x = reinterpret_cast<uint64_t>(x.data());
    a.w = reinterpret_cast<uint64_t>(w.data());
    a.out = 0;
    a.q = reinterpret_cast<uint64_t>(q.data());
    a.sc = reinterpret_cast<uint64_t>(sc.data());
    a.cols = cols;
    a.mode = 1u;
    a.eps = eps;
    vj_ds41_rms_quant_cpu(a);
    CHECK(std::memcmp(q.data(), ref.q.data(), cols) == 0);
    CHECK(std::memcmp(sc.data(), ref.sc.data(), (cols / 32u) * sizeof(float)) == 0);
    std::printf("mode 1 (out=null) cols=%-4u q/sc exact\n", cols);
}

void run_pair_case(uint32_t q_cols, uint32_t q_mode, uint32_t kv_cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> xq(q_cols), wq(q_cols), xkv(kv_cols), wkv(kv_cols);
    for (uint32_t i = 0; i < q_cols; ++i) { xq[i] = nd(rng); wq[i] = 0.5f + 0.5f * std::fabs(nd(rng)); }
    for (uint32_t i = 0; i < kv_cols; ++i) { xkv[i] = nd(rng); wkv[i] = 0.5f + 0.5f * std::fabs(nd(rng)); }
    const float eps = 1e-20f;
    const Ref refq = reference(q_cols, xq, wq, eps, q_mode);
    const Ref refkv = reference(kv_cols, xkv, wkv, eps, 2u);

    std::vector<float> outq(q_cols, -7.0f), outkv(kv_cols, -7.0f);
    std::vector<float> scq(q_cols / 16u + 4u, -3.0f);
    std::vector<uint8_t> qq(q_cols, 0xA5u);
    RmsQuantPairArgs a{};
    a.q.x = reinterpret_cast<uint64_t>(xq.data());
    a.q.w = reinterpret_cast<uint64_t>(wq.data());
    a.q.out = reinterpret_cast<uint64_t>(outq.data());
    a.q.q = reinterpret_cast<uint64_t>(qq.data());
    a.q.sc = reinterpret_cast<uint64_t>(scq.data());
    a.q.cols = q_cols; a.q.mode = q_mode; a.q.eps = eps;
    a.kv.x = reinterpret_cast<uint64_t>(xkv.data());
    a.kv.w = reinterpret_cast<uint64_t>(wkv.data());
    a.kv.out = reinterpret_cast<uint64_t>(outkv.data());
    a.kv.cols = kv_cols; a.kv.mode = 2u; a.kv.eps = eps;
    vj_ds41_rms_quant_pair_cpu(a);

    const double q_out_rel = rel_l2(outq, refq.out);
    const double kv_out_rel = rel_l2(outkv, refkv.out);
    CHECK(q_out_rel < 1e-6);
    CHECK(kv_out_rel < 1e-6);
    if (q_mode == 0u) {
        CHECK(std::memcmp(qq.data(), refq.q.data(), q_cols / 2u) == 0);
        CHECK(std::memcmp(scq.data(), refq.sc.data(), (q_cols / 32u) * 2u * sizeof(float)) == 0);
    } else {
        CHECK(std::memcmp(qq.data(), refq.q.data(), q_cols) == 0);
        CHECK(std::memcmp(scq.data(), refq.sc.data(), (q_cols / 32u) * sizeof(float)) == 0);
    }
    std::printf("pair q cols=%u mode=%u kv cols=%u: q_out relL2=%.3g kv_out relL2=%.3g exact\n",
                q_cols, q_mode, kv_cols, q_out_rel, kv_out_rel);
}

}  // namespace

int main() {
    for (uint32_t cols : {512u, 1280u, 5120u})
        for (uint32_t mode = 0; mode <= 2u; ++mode)
            run_case(cols, mode, 1000u + cols * 4u + mode);
    for (uint32_t cols : {512u, 1280u, 5120u})
        run_mode1_no_out(cols, 777u + cols);
    for (uint32_t qm : {0u, 1u})
        run_pair_case(1280u, qm, 512u, 4242u + qm);
    std::printf(fails ? "test_ds41_rms_quant_cpu FAIL (%d)\n" : "test_ds41_rms_quant_cpu PASS\n", fails);
    return fails ? 1 : 0;
}
