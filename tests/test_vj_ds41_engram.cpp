// SPDX-License-Identifier: AGPL-3.0-only
// CPU parity gate for the DS41 Engram op (Gate 6 of the DS41 attention/Engram seam spec) plus the
// host dispatch image and the row -> BF16 decoder.
//
// The reference is a direct transcription of the reference model's Engram.forward:
//   rstd = rsqrt(mean(x^2) + eps) * rsqrt(mean(key^2) + eps)
//   dot  = sum(x * qk * key) * rstd * dim^-0.5
//   gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))
//   x   += gate * value
// Cases include dot == 0 (zero qk and exact cancellation), negative dot, a non-unit E8M0 row
// scale, and an eps-sensitive tiny-x / large-key case. No device, no backend.
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_ds41_engram_host.hpp"
#include "core/engram_io.hpp"
#include "core/vj_engram_iouring.hpp"
#include "ops/kernels/vj_ds41_engram_math.hpp"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace vegajet;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

template <typename T> static T at(const vmling::Dispatch& d, size_t off) {
    T v;
    std::memcpy(&v, d.args.data() + off, sizeof v);
    return v;
}

static float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Independent transcription of the reference model's Engram.forward in double.
static void ref_engram(const float* hc, const float* ekv, const float* qk, uint32_t n_tokens, uint32_t dim,
                       float eps_f, std::vector<double>* out) {
    const uint32_t S = 4;
    out->assign(size_t(n_tokens) * S * dim, 0.0);
    const double eps = static_cast<double>(eps_f);
    const double inv_sqrt_dim = 1.0 / std::sqrt(static_cast<double>(dim));
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const float* hc_t = hc + size_t(t) * S * dim;
        const float* kv_t = ekv + size_t(t) * (S + 1) * dim;
        const float* val = kv_t + size_t(S) * dim;
        for (uint32_t c = 0; c < S; ++c) {
            const float* x = hc_t + size_t(c) * dim;
            const float* key = kv_t + size_t(c) * dim;
            const float* q = qk + size_t(c) * dim;
            double sx = 0.0, sk = 0.0, sd = 0.0;
            for (uint32_t d = 0; d < dim; ++d) {
                const double xv = x[d], kv = key[d], qv = q[d];
                sx += xv * xv;
                sk += kv * kv;
                sd += xv * qv * kv;
            }
            const double rstd = (1.0 / std::sqrt(sx / double(dim) + eps)) * (1.0 / std::sqrt(sk / double(dim) + eps));
            const double dot = sd * rstd * inv_sqrt_dim;
            const double mag = std::sqrt(std::fmax(std::fabs(dot), 1e-6));
            const double gate = 1.0 / (1.0 + std::exp(-std::copysign(mag, dot)));
            double* o = out->data() + (size_t(t) * S + c) * dim;
            for (uint32_t d = 0; d < dim; ++d) o[d] = double(x[d]) + gate * double(val[d]);
        }
    }
}

// Host emulation of the device kernel: 256 thread accumulators per (token, stream), float reduction
// through the shared vj_ds41 scalar helpers, then the in-place delta.
static void sim_engram(const float* hc, const float* ekv, const float* qk, uint32_t n_tokens, uint32_t dim,
                       float eps, std::vector<float>* out) {
    const uint32_t S = 4;
    *out = std::vector<float>(hc, hc + size_t(n_tokens) * S * dim);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t c = 0; c < S; ++c) {
            const float* x = out->data() + (size_t(t) * S + c) * dim;
            const float* key = ekv + size_t(t) * (S + 1) * dim + size_t(c) * dim;
            const float* val = ekv + size_t(t) * (S + 1) * dim + size_t(S) * dim;
            const float* q = qk + size_t(c) * dim;
            float ax[256], ak[256], ad[256];
            for (uint32_t i = 0; i < 256; ++i) ax[i] = ak[i] = ad[i] = 0.0f;
            for (uint32_t d = 0; d < dim; ++d) {
                const uint32_t tid = d & 255u;
                const float xv = x[d], kv = key[d];
                ax[tid] = std::fmaf(xv, xv, ax[tid]);
                ak[tid] = std::fmaf(kv, kv, ak[tid]);
                ad[tid] = std::fmaf(xv * q[d], kv, ad[tid]);
            }
            float sx = 0.0f, sk = 0.0f, sd = 0.0f;
            for (uint32_t i = 0; i < 256; ++i) {
                sx += ax[i];
                sk += ak[i];
                sd += ad[i];
            }
            const float dot = vj_ds41::engram_dot(sd, sx, sk, dim, eps);
            const float gate = vj_ds41::engram_gate(dot);
            float* o = out->data() + (size_t(t) * S + c) * dim;
            for (uint32_t d = 0; d < dim; ++d) o[d] = vj_ds41::engram_delta(o[d], gate, val[d]);
        }
    }
}

static void check_parity(const std::vector<float>& hc, const std::vector<float>& ekv,
                         const std::vector<float>& qk, uint32_t n_tokens, uint32_t dim, float eps,
                         double* worst_out, double* worst_gate) {
    std::vector<float> got;
    sim_engram(hc.data(), ekv.data(), qk.data(), n_tokens, dim, eps, &got);
    std::vector<double> ref;
    ref_engram(hc.data(), ekv.data(), qk.data(), n_tokens, dim, eps, &ref);
    double mx = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double scale = 1.0 + std::fabs(ref[i]);
        mx = std::fmax(mx, std::fabs(double(got[i]) - ref[i]) / scale);
    }
    const double eps_d = double(eps);
    const double inv_sqrt_dim = 1.0 / std::sqrt(double(dim));
    (void)worst_gate;
    (void)eps_d;
    (void)inv_sqrt_dim;
    *worst_out = std::fmax(*worst_out, mx);
}

static void test_dispatch() {
    vmds41::EngramIn in;
    in.hc = 0x1000; in.ekv = 0x2000; in.qk = 0x3000;
    in.n_tokens = 2; in.dim = 5120; in.eps = 1e-20f;
    in.hc_bytes = uint64_t(2) * 4 * 5120 * 4;
    in.ekv_bytes = uint64_t(2) * 5 * 5120 * 4;
    in.qk_bytes = uint64_t(4) * 5120 * 4;
    vmling::Dispatch d;
    std::string why;
    CHECK(vmds41::pack_engram(in, &d, &why));
    CHECK(d.kernarg_bytes == 36 && d.args.size() == 36);
    CHECK(at<uint64_t>(d, 0) == in.hc && at<uint64_t>(d, 8) == in.ekv && at<uint64_t>(d, 16) == in.qk);
    CHECK(at<uint32_t>(d, 24) == 2 && at<uint32_t>(d, 28) == 5120 && at<float>(d, 32) == 1e-20f);
    CHECK(d.symbol == "vj_ds41_engram" && d.object == "vj_ds41_engram.hsaco");
    CHECK(d.wg_x == 256 && d.grid_x == 8 * 256 && d.grid_y == 1);  // 2 tokens x 4 streams
    CHECK(std::string(vmds41::kTagEngram) == "engram");
    in.hc_mult = 2;
    CHECK(!vmds41::pack_engram(in, &d, &why));
    in.hc_mult = 4; in.n_tokens = 0;
    CHECK(!vmds41::pack_engram(in, &d, &why));
    in.n_tokens = 1; in.qk = 0;
    CHECK(!vmds41::pack_engram(in, &d, &why));
    in.qk = 0x3000; in.ekv_bytes = 100;
    CHECK(!vmds41::pack_engram(in, &d, &why));
}

// Independent reference decode of one 264 B row (payload E4M3 + 8 E8M0 scale bytes of 32).
static uint16_t ref_decode_elem(uint8_t code, uint8_t scale) {
    if ((code & 0x7Fu) == 0x7Fu || scale == 0xFFu) return 0xFFFFu;
    const uint8_t ax = code & 0x7Fu;
    const int exp = (ax >> 3) & 0x0F, man = ax & 7;
    float v = exp == 0 ? std::ldexp(float(man), -9) : std::ldexp(1.0f + float(man) / 8.0f, exp - 7);
    if (code & 0x80u) v = -v;
    const float s = std::ldexp(1.0f, int(scale) - 127);
    const float p = v * s;
    if (std::isnan(p)) return 0xFFFFu;
    if (std::isinf(p)) return (std::signbit(p) ? 0xFF80u : 0x7F80u);
    uint32_t u;
    std::memcpy(&u, &p, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static void test_decode_row() {
    // All E4M3 codes at every UE8M0 scale, including signed zeros, NaNs,
    // extreme products and a partial last block. Compare raw BF16 bits.
    for (unsigned e = 0; e < 256; ++e) {
        uint8_t input[256 + 9];
        for (unsigned x = 0; x < 256; ++x) input[x] = uint8_t(x);
        std::memset(input + 256, e, 9);
        uint16_t decoded[256];
        CHECK(vj::decode_row_bf16(input, sizeof input, decoded, 256, 31));
        for (unsigned x = 0; x < 256; ++x)
            CHECK(decoded[x] == ref_decode_elem(uint8_t(x), uint8_t(e)));
    }
    const uint8_t scales[8] = {127, 128, 126, 130, 120, 0, 254, 121};  // non-unit + subnormal + overflow range
    uint8_t row[264];
    for (int i = 0; i < 256; ++i) row[i] = static_cast<uint8_t>(i);
    for (int b = 0; b < 8; ++b) row[256 + b] = scales[b];
    uint16_t got[256];
    CHECK(vj::decode_row_bf16(row, sizeof(row), got, 256, 32));
    size_t bad = 0;
    for (int i = 0; i < 256; ++i) {
        const uint16_t want = ref_decode_elem(static_cast<uint8_t>(i), scales[i / 32]);
        if (got[i] != want) {
            if (bad < 5) std::printf("decode mismatch i=%d got=%04x want=%04x\n", i, got[i], want);
            ++bad;
        }
    }
    CHECK(bad == 0);
    // Non-unit scale 129 (4x = 2^(129-127)) versus 127 (1x): finite values scale exactly by 4.
    uint8_t row1[264], row4[264];
    for (int i = 0; i < 256; ++i) { row1[i] = row4[i] = static_cast<uint8_t>(i); }
    for (int b = 0; b < 8; ++b) { row1[256 + b] = 127; row4[256 + b] = 129; }
    uint16_t one[256], four[256];
    CHECK(vj::decode_row_bf16(row1, sizeof row1, one, 256, 32));
    CHECK(vj::decode_row_bf16(row4, sizeof row4, four, 256, 32));
    size_t scaled_bad = 0;
    for (int i = 0; i < 256; ++i) {
        if ((i & 0x7F) == 0x7F) continue;  // NaN codes
        const float a = bf16_to_f32(one[i]), b = bf16_to_f32(four[i]);
        if (std::fabs(b - 4.0f * a) > std::fabs(4.0f * a) * 1e-6f) ++scaled_bad;
    }
    CHECK(scaled_bad == 0);
    // malformed geometry is refused
    CHECK(!vj::decode_row_bf16(row, 100, got, 256, 32));
    CHECK(!vj::decode_row_bf16(nullptr, sizeof row, got, 256, 32));
    CHECK(!vj::decode_row_bf16(row, sizeof row, got, 256, 0));

    // A decoded synthetic row with non-unit scale drives the op-reference check.
    for (int i = 0; i < 256; ++i) row4[i] = static_cast<uint8_t>(i * 37 + 11);
    for (int b = 0; b < 8; ++b) row4[256 + b] = static_cast<uint8_t>(118 + (b % 5));  // 118..122, never 127
    uint16_t dec[256];
    CHECK(vj::decode_row_bf16(row4, sizeof row4, dec, 256, 32));
    std::vector<float> hc(4 * 5120), ekv(5 * 5120), qk(4 * 5120);
    for (int c = 0; c < 4; ++c)
        for (int d = 0; d < 5120; ++d) {
            hc[size_t(c) * 5120 + d] = bf16_to_f32(dec[d % 256]) * (c == 0 ? 1.0f : 0.5f);
            ekv[size_t(c) * 5120 + d] = bf16_to_f32(dec[(d + c * 17) % 256]);
            qk[size_t(c) * 5120 + d] = bf16_to_f32(dec[(d + c * 31) % 256]);
        }
    for (int d = 0; d < 5120; ++d) ekv[4 * 5120 + d] = bf16_to_f32(dec[(d * 7) % 256]);
    // The embed row has all non-unit E8M0 scales (118..122); its decoded values are the op inputs below.
    double worst_out = 0.0, worst_gate = 0.0;
    check_parity(hc, ekv, qk, 1, 5120, 1e-20f, &worst_out, &worst_gate);
    std::printf("non-unit-scale row op parity: max rel err = %.3g\n", worst_out);
    CHECK(worst_out < 2e-5);
}

static void test_gate_edges() {
    const float g0 = vj_ds41::engram_gate(0.0f);
    const float expect0 = 1.0f / (1.0f + std::exp(-std::sqrt(1e-6f)));
    CHECK(std::fabs(g0 - expect0) < 1e-7f);
    CHECK(g0 > 0.5f);
    const float gneg = vj_ds41::engram_gate(-4.0f);
    CHECK(std::fabs(gneg - 1.0f / (1.0f + std::exp(2.0f))) < 1e-7f);
    CHECK(gneg < 0.5f);
    CHECK(std::fabs(vj_ds41::engram_gate(-1e-12f) - (1.0f / (1.0f + std::exp(std::sqrt(1e-6f))))) < 1e-7f);
    const float glarge = vj_ds41::engram_gate(100.0f);
    const float gsmall = vj_ds41::engram_gate(-100.0f);
    CHECK(glarge > 0.99f && glarge <= 1.0f && gsmall >= 0.0f && gsmall < 0.01f);

    // dot == 0 from sum cancellation: x[0]=x[1]=1, key=1, qk = +1 / -1, rest 0.
    std::vector<float> x(5120, 0.0f), key(5120, 0.0f), q(5120, 0.0f);
    x[0] = x[1] = 1.0f; key[0] = key[1] = 1.0f; q[0] = 1.0f; q[1] = -1.0f;
    const float sd = x[0] * q[0] * key[0] + x[1] * q[1] * key[1];
    CHECK(sd == 0.0f);
    const float dot0 = vj_ds41::engram_dot(sd, 2.0f, 2.0f, 5120, 1e-20f);
    CHECK(dot0 == 0.0f);
    CHECK(vj_ds41::engram_gate(dot0) == g0);
    // dot == 0 from all-zero x (rstd is the eps limit; must stay finite)
    const float dot_zero_x = vj_ds41::engram_dot(0.0f, 0.0f, 1.0e24f, 5120, 1e-20f);
    CHECK(std::isfinite(dot_zero_x) && dot_zero_x == 0.0f);
    // negative dot gives a gate below 0.5
    const float dotneg = vj_ds41::engram_dot(-4.0f * 5120.0f, 5120.0f, 5120.0f, 5120, 1e-20f);
    CHECK(dotneg < 0.0f);
    CHECK(vj_ds41::engram_gate(dotneg) < 0.5f);
    // Full-op parity for dot == 0 (qk all zero) and for a negative dot (qk all -1).
    {
        std::vector<float> hc(4 * 5120), ekv(5 * 5120), qk(4 * 5120, 0.0f);
        std::mt19937 rng(77);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto& v : hc) v = dist(rng);
        for (auto& v : ekv) v = dist(rng);
        double wo = 0.0, wg = 0.0;
        check_parity(hc, ekv, qk, 1, 5120, 1e-20f, &wo, &wg);
        std::printf("dot==0 op parity: max rel err = %.3g (gate = %.7f)\n", wo, vj_ds41::engram_gate(0.0f));
        CHECK(wo < 2e-5);
        // Make every x/key entry strictly positive and qk = -1, so dot is guaranteed negative.
        for (auto& v : hc) v = std::fabs(v) + 0.125f;
        for (auto& v : ekv) v = std::fabs(v) + 0.125f;
        for (auto& v : qk) v = -1.0f;
        wo = 0.0;
        check_parity(hc, ekv, qk, 1, 5120, 1e-20f, &wo, &wg);
        std::printf("negative-dot op parity: max rel err = %.3g (scalar gate at dot=-71.5: %.7f)\n", wo,
                    vj_ds41::engram_gate(vj_ds41::engram_dot(-5120.0f, 1.0f, 1.0f, 5120, 1e-20f)));
        CHECK(wo < 2e-5);
    }
    // eps-sensitive case: x = 1e-10, key = 1e10, qk = 1, sum_xqk = 5120 * 1.0 = 5120
    std::vector<float> hc(4 * 5120), ekv(5 * 5120), qk(4 * 5120);
    for (int c = 0; c < 4; ++c) {
        for (int d = 0; d < 5120; ++d) {
            hc[size_t(c) * 5120 + d] = 1e-10f;
            ekv[size_t(c) * 5120 + d] = 1e10f;
            qk[size_t(c) * 5120 + d] = 1.0f;
        }
    }
    for (int d = 0; d < 5120; ++d) ekv[4 * 5120 + d] = 1.0f;
    double wo = 0.0, wg = 0.0;
    check_parity(hc, ekv, qk, 1, 5120, 1e-20f, &wo, &wg);
    std::printf("eps-sensitive op parity: max rel err = %.3g\n", wo);
    CHECK(wo < 2e-5);
}

static void test_random_parity() {
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    double worst = 0.0, wg = 0.0;
    for (int trial = 0; trial < 8; ++trial) {
        const uint32_t n_tokens = trial == 0 ? 2 : 1;
        std::vector<float> hc(size_t(n_tokens) * 4 * 5120), ekv(size_t(n_tokens) * 5 * 5120), qk(4 * 5120);
        for (auto& v : hc) v = dist(rng);
        for (auto& v : ekv) v = dist(rng);
        for (auto& v : qk) v = dist(rng);
        check_parity(hc, ekv, qk, n_tokens, 5120, 1e-20f, &worst, &wg);
    }
    std::printf("random op parity: max rel err = %.3g\n", worst);
    CHECK(worst < 2e-5);
}

// ---------------------------------------------------------------------------------------------------------
// Batched EngramHost path (M=2..6): ONE overlapped io_uring submission for all drafted tokens' Layer 1 +
// Layer 14 lookups, repeated n-gram dedup across the M tokens, host-RAM LRU hits with zero syscalls, and
// bit-exact parity against serial M=1 lookups. Offline CPU + synthetic file only (no device node).
// ---------------------------------------------------------------------------------------------------------
static uint8_t synthetic_pat(uint64_t o) {
    uint64_t h = o * 0x9E3779B97F4A7C15ull;
    h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 32;
    return static_cast<uint8_t>(h);
}

static std::string find_engram_tables(int argc, char** argv) {
    std::vector<std::string> cands;
    if (argc > 1 && argv[1] && *argv[1]) cands.emplace_back(argv[1]);
    const std::string self = __FILE__;
    const size_t slash = self.find_last_of('/');
    if (slash != std::string::npos) cands.push_back(self.substr(0, slash) + "/data/engram_hash_tables.bin");
    cands.insert(cands.end(), {"tests/data/engram_hash_tables.bin", "../tests/data/engram_hash_tables.bin",
                               "../../tests/data/engram_hash_tables.bin"});
    for (const auto& c : cands) {
        std::ifstream f(c, std::ios::binary);
        if (f.good()) return c;
    }
    return {};
}

static void test_host_batch(int argc, char** argv) {
    using namespace vegajet::vmds41;
    const std::string tables_path = find_engram_tables(argc, argv);
    if (tables_path.empty()) {
        std::printf("SKIP host batch: tests/data/engram_hash_tables.bin not found\n");
        return;
    }
    const uint64_t N = 2048, HDR = 4096 + 40;  // unaligned base, like a safetensors shard header
    const uint64_t w1 = HDR, s1 = w1 + N * 256, w14 = s1 + N * 8, s14 = w14 + N * 256, total = s14 + N * 8;
    const std::string tmp = "vj_ds41_engram_batch_" + std::to_string(static_cast<long>(::getpid())) + ".bin";
    {
        // Complete the last aligned direct-I/O window for varied M=12 scale IDs.
        std::vector<uint8_t> b((total + 4095u) & ~uint64_t(4095));
        for (uint64_t i = 0; i < total; ++i) b[i] = synthetic_pat(i);
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        CHECK(f != nullptr);
        if (!f) return;
        CHECK(std::fwrite(b.data(), 1, b.size(), f) == b.size());
        std::fclose(f);
    }
    vj::HashTables tables;
    std::string err;
    CHECK(tables.load(tables_path, &err));
    if (fails) { std::remove(tmp.c_str()); return; }
    const uint32_t cols = tables.n_hash_cols(), dim = tables.head_dim();
    CHECK(tables.n_layers() == 2u);
    const uint64_t wo[2] = {w1, w14}, so[2] = {s1, s14};
    std::vector<EngramSource> src(2);
    for (uint32_t i = 0; i < 2; ++i) {
        src[i].layer = tables.layer_id(i);
        src[i].shard_path = tmp;
        src[i].rows = tables.n_rows(i);  // real table geometry; physical I/O folded into the synthetic file
        src[i].weight_offset = wo[i];
        src[i].scale_offset = so[i];
    }
    EngramHostConfig no_lru;  // dedup + single-submission path with no host cache hits
    no_lru.max_batch = 8;
    no_lru.lru_bytes = 0;
    no_lru.io_fold_rows = {N, N};
    EngramHostConfig with_lru;
    with_lru.max_batch = 8;
    with_lru.lru_bytes = size_t(4) << 20;
    with_lru.io_fold_rows = {N, N};

    EngramHost batch, serial, cached;
    CHECK(batch.open(tables_path, src, &err, no_lru));
    CHECK(serial.open(tables_path, src, &err, no_lru));
    CHECK(cached.open(tables_path, src, &err, with_lru));
    if (fails) { std::remove(tmp.c_str()); return; }
    CHECK(batch.max_batch() == 8u && batch.layers() == 2u && batch.n_cols() == cols && batch.head_dim() == dim);
    // T0 opens eagerly when requested; otherwise only the first batch arms it.
    CHECK(batch.batch_path_active() == batch.t0_active());

    // Interleaved committed rows must match independent linear planners, including
    // after a slot restarts at zero and the other sequence has a longer history.
    {
        EngramHost shared;
        CHECK(shared.open(tables_path, src, &err, no_lru));
        const size_t width = tables.n_layers() * cols;
        std::vector<int32_t> histories[2];
        for (unsigned step = 0; step < 32; ++step) {
            auto& h = histories[step % 2];
            if (step == 20) h.clear();
            const uint32_t tok = 101 + 313 * step;
            std::vector<uint32_t> ids(h.begin(), h.end());
            ids.push_back(tok);
            vj::HashPlanner reference;
            CHECK(reference.init(tables, 64, &err));
            std::vector<uint32_t> want(ids.size() * width);
            reference.plan(ids.data(), ids.size(), 0, nullptr, want.data());
            CHECK(shared.seed_slot_history(h.data(), h.size(), &err));
            const auto* got = shared.plan_ids(&tok, 1, h.size(), &err);
            CHECK(got && std::equal(got, got + width, want.data() + h.size() * width));
            h.push_back(tok);
        }
        std::puts("PASS Engram interleaved slot lookback and reuse");
    }
    // Warm the position-addressed hash history (all identical tokens -> identical n-grams across positions, so
    // every M-token burst has repeated (layer,row) addresses to deduplicate).
    const uint32_t warm_tok = 42, target_tok = 42, warm_n = 32, pos = 32;
    std::vector<uint32_t> warm(warm_n, warm_tok);
    for (uint32_t off = 0; off < warm_n; off += 8) {
        const uint32_t m = std::min<uint32_t>(8u, warm_n - off);
        std::string why;
        CHECK(batch.prefetch_batch(warm.data() + off, m, off, &why));
        batch.end();
        CHECK(serial.prefetch_batch(warm.data() + off, m, off, &why));
        serial.end();
        CHECK(cached.prefetch_batch(warm.data() + off, m, off, &why));
        cached.end();
    }
    CHECK(batch.batch_path_active());
    const size_t row_elems = size_t(cols) * dim;

    // Serial M=1 baseline for every target token (the existing single-token lookup shape).
    const uint32_t max_m = 6;
    std::vector<std::vector<float>> serial_rows(size_t(max_m) * 2, std::vector<float>(row_elems));
    for (uint32_t m = 0; m < max_m; ++m) {
        const uint32_t one = target_tok;
        std::string why;
        // Exercise step's begin/rows API when T0 is enabled. Only the T0 reader
        // supports folding full-size table indices onto this tiny fixture.
        const bool t0 = serial.t0_active();
        CHECK(t0 ? serial.begin(one, pos + m, &why) : serial.prefetch_batch(&one, 1, pos + m, &why));
        for (size_t slot = 0; slot < 2; ++slot) {
            auto* dst = serial_rows[m * 2 + slot].data();
            CHECK(t0 ? serial.rows(slot, dst, &why) : serial.rows_batch(slot, 0, dst, &why));
        }
        serial.end();
    }

    for (uint32_t M = 2; M <= 6; ++M) {
        std::vector<uint32_t> toks(M, target_tok);
        batch.reset_batch_stats();
        std::string why;
        CHECK(batch.prefetch_batch(toks.data(), M, pos, &why));
        std::vector<std::vector<float>> got(2, std::vector<float>(size_t(M) * row_elems));
        // Join per layer (the async submission is shared; layer 1 may already be complete when layer 0 is joined).
        for (size_t slot = 0; slot < 2; ++slot)
            for (uint32_t m = 0; m < M; ++m)
                CHECK(batch.rows_batch(slot, m, got[slot].data() + size_t(m) * row_elems, &why));
        batch.end();
        const EngramBatchStats st = batch.batch_stats();
        CHECK(st.steps == 1u && st.tokens == M);
        CHECK(st.lookups == uint64_t(M) * 2u * cols);
        CHECK(st.unique_rows < st.lookups && st.duplicate_lookups() > 0u);  // repeated n-gram rows deduped
        CHECK(st.unique_rows <= uint64_t(2u * cols));
        CHECK(st.lru_hits == 0u && st.no_io_batches == 0u);  // cache disabled: every unique row hits the device
        CHECK(st.windows > 0u && st.reads_issued > 0u);
        CHECK(st.submits == 1u);  // one io_uring submission for all M tokens and both layers
        // Bit-exact versus serial M=1 lookups at the same positions.
        for (uint32_t m = 0; m < M; ++m)
            for (size_t slot = 0; slot < 2; ++slot)
                CHECK(std::memcmp(got[slot].data() + size_t(m) * row_elems,
                                  serial_rows[m * 2 + slot].data(), row_elems * sizeof(float)) == 0);
    }

    // Exact expected bytes for one row pair against the synthetic file pattern (independent of both host paths).
    {
        vj::HashTables t2;
        std::string e2;
        CHECK(t2.load(tables_path, &e2));
        vj::HashPlanner planner;
        CHECK(planner.init(t2, 1u << 20, &e2));
        std::vector<uint32_t> history(warm_n + max_m, target_tok);
        std::vector<uint32_t> ids(size_t(history.size()) * 2u * cols);
        planner.plan(history.data(), history.size(), 0, nullptr, ids.data());
        const uint32_t m = 5, pos_rec = pos + m;  // token index 37, one of the M=6 batch rows
        std::vector<float> want(row_elems);
        for (size_t slot = 0; slot < 2; ++slot) {
            for (uint32_t c = 0; c < cols; ++c) {
                const uint32_t real_row = ids[(size_t(pos_rec) * 2u + slot) * cols + c];
                const uint64_t io_row = real_row % N;
                uint8_t row264[264];
                for (uint32_t b = 0; b < 256; ++b)
                    row264[b] = synthetic_pat(wo[slot] + io_row * 256 + b);
                for (uint32_t b = 0; b < 8; ++b)
                    row264[256 + b] = synthetic_pat(so[slot] + io_row * 8 + b);
                uint16_t bf[256];
                CHECK(vj::decode_row_bf16(row264, sizeof row264, bf, dim));
                for (uint32_t d = 0; d < dim; ++d) {
                    const uint32_t u = uint32_t(bf[d]) << 16;
                    float fv;
                    std::memcpy(&fv, &u, 4);
                    want[size_t(c) * dim + d] = fv;
                }
            }
            std::vector<uint32_t> toks6(6, target_tok);
            std::string why;
            CHECK(batch.prefetch_batch(toks6.data(), 6, pos, &why));
            std::vector<float> got(row_elems);
            CHECK(batch.rows_batch(slot, m, got.data(), &why));
            batch.end();
            CHECK(std::memcmp(got.data(), want.data(), row_elems * sizeof(float)) == 0);
        }
    }

    // Host-RAM LRU: the warm pass cached every (layer,row) needed by the burst, so the next batch issues ZERO
    // SQEs and ZERO submit syscalls while returning the exact same decoded rows.
    {
        const uint32_t M = 6;
        std::vector<uint32_t> toks(M, target_tok);
        cached.reset_batch_stats();
        std::string why;
        CHECK(cached.prefetch_batch(toks.data(), M, pos, &why));
        CHECK(cached.batch_ready());
        CHECK(vegajet::vmds41::verify_engram_cuts(cached.batch_ready(), 2, 600, {{10, 300}}).empty());
        std::vector<float> got(size_t(M) * row_elems);
        for (uint32_t m = 0; m < M; ++m)
            CHECK(cached.rows_batch(0, m, got.data() + size_t(m) * row_elems, &why));
        cached.end();
        const EngramBatchStats st = cached.batch_stats();
        CHECK(st.steps == 1u && st.tokens == M);
        CHECK(st.unique_rows > 0u && st.lru_hits == st.unique_rows);
        CHECK(st.windows == 0u && st.reads_issued == 0u && st.submits == 0u && st.no_io_batches == 1u);
        for (uint32_t m = 0; m < M; ++m)
            CHECK(std::memcmp(got.data() + size_t(m) * row_elems, serial_rows[m * 2].data(),
                              row_elems * sizeof(float)) == 0);
        // Repeat exactly: still zero syscalls.
        cached.reset_batch_stats();
        CHECK(cached.prefetch_batch(toks.data(), M, pos, &why));
        CHECK(cached.rows_batch(1, M - 1, got.data(), &why));
        cached.end();
        const EngramBatchStats st2 = cached.batch_stats();
        CHECK(st2.windows == 0u && st2.submits == 0u && st2.no_io_batches == 1u);
    }

    // FAST: submit just the known root, replace with the finalized verify
    // width at the SAME position, then re-enter as prefill_chunk does. Check
    // every raw payload and scale byte against independent file addressing.
    {
        EngramHost fast;
        with_lru.max_batch = 12;
        CHECK(fast.open(tables_path, src, &err, with_lru));
        std::vector<int32_t> prefix(warm_n, warm_tok);
        CHECK(fast.seed_history(prefix.data(), warm_n, &err));
        vj::HashPlanner oracle;
        CHECK(oracle.init(tables, 1u << 20, &err));
        std::vector<uint32_t> history(warm_n, warm_tok);
        for (uint32_t M : {1u, 2u, 3u, 4u, 5u, 6u, 12u}) {
            const uint32_t start = history.size();
            for (uint32_t m = 0; m < M; ++m) history.push_back(1000 + 17 * M + m);
            const auto* tok = history.data() + start;
            std::vector<uint32_t> ids(history.size() * 2 * cols);
            oracle.plan(history.data(), history.size(), 0, nullptr, ids.data());
            for (int repeat = 0; repeat < 2; ++repeat) {
                fast.reset_batch_stats();
                CHECK(fast.prefetch_batch(tok, 1, start, &err));
                CHECK(fast.prefetch_batch(tok, M, start, &err));
                CHECK(fast.prefetch_batch(tok, M, start, &err));
                if (repeat) CHECK(fast.batch_ready());
                CHECK(!fast.batch_raw_view(0, M + 1));
                CHECK(!fast.batch_raw_view(2, M));
                const auto* second = fast.batch_raw_view(1, M, &err);
                const auto* first = fast.batch_raw_view(0, M, &err);
                if (!first || !second) std::fprintf(stderr, "M=%u view: %s\n", M, err.c_str());
                CHECK(first && second);
                for (uint32_t slot : {1u, 0u}) for (uint32_t m = 0; m < M; ++m) {
                    std::vector<uint8_t> got(cols * 264), want(cols * 264);
                    CHECK(fast.rows_batch_raw(slot, m, got.data(), &err));
                    for (uint32_t c = 0; c < cols; ++c) {
                        const auto row = ids[((start + m) * 2 + slot) * cols + c] % N;
                        for (unsigned j = 0; j < 264; ++j)
                            want[c * 264 + j] = synthetic_pat(j < 256 ? wo[slot] + 256 * row + j
                                                                      : so[slot] + 8 * row + j - 256);
                    }
                    CHECK(got == want);
                    const uint8_t* view = slot ? second : first;
                    CHECK(view && !std::memcmp(view + m * want.size(), want.data(), want.size()));
                    got.back() ^= 1;  // negative control: a one-bit scale error must be detected
                    CHECK(got != want);
                }
                fast.end();
                CHECK(!fast.batch_raw_view(0, M));
                const auto st = fast.batch_stats();
                CHECK(st.steps == (M == 1 ? 1u : 2u) && st.submits == (repeat ? 0u : st.steps));
                if (repeat) CHECK(!st.reads_issued && !st.batch_bytes && st.lru_hits == st.unique_rows);
                else CHECK(st.reads_issued && st.batch_bytes && (M == 1 || st.lru_hits >= 2 * cols));
            }
            history.resize(start + 1);  // reject the suffix; overwrite it at the next step
        }
        std::printf("FAST raw M=1..6,12: cold + repeat, rollback, scale-bit control exercised\n");
    }

    // Compare the actual prefill scheduler with single-token T0 on varied IDs.
    // The final group crosses the 12-position capacity at nonzero history.
    {
        EngramHost host;
        no_lru.max_batch = 12;
        no_lru.prefer_t0 = true;
        ::setenv("VJ_DS41_ENGRAM_T0", "1", 1);
        CHECK(host.open(tables_path, src, &err, no_lru));
        std::vector<int32_t> prefix(pos, warm_tok);
        CHECK(host.seed_history(prefix.data(), pos, &err));
        for (uint32_t M : {6u, 12u, 25u}) {
            std::vector<int32_t> tokens(M);
            for (uint32_t m = 0; m < M; ++m) tokens[m] = 77 + m * 43;
            std::vector<float> expected;
            for (bool enabled : {false, true}) {
                ::setenv("VJ_ENGRAM_VERIFY_BATCH_PREFETCH", enabled ? "1" : "0", 1);
                host.reset_batch_stats();
                std::vector<float> got;
                CHECK(vegajet::vmengine::ds41_prefill_engram_rows(host, tokens.data(), pos, M,
                    [&](uint32_t m, size_t e, const std::vector<float>& row) {
                        CHECK(got.size() == (m * 2 + e) * row_elems);
                        got.insert(got.end(), row.begin(), row.end());
                        return true;
                    }, &err));
                if (got.size() != M * 2 * row_elems) std::fprintf(stderr, "M=%u rows: %s\n", M, err.c_str());
                const auto stats = host.batch_stats();
                CHECK(stats.steps == (enabled ? (M + 11) / 12 : M));
                CHECK(stats.submits == stats.steps); // no LRU; one enter per group on this fixture
                std::printf("prefill M=%u opt=%d T0 submits=%llu\n", M, int(enabled),
                            static_cast<unsigned long long>(stats.submits));
                if (!enabled) expected = got;
                else {
                    CHECK(got.size() == expected.size() && got.size() == M * 2 * row_elems &&
                          !std::memcmp(got.data(), expected.data(), got.size() * sizeof(float)));
                }
            }
        }
    }

    // Convenience all-layer lookup_batch + argument validation.
    {
        const uint32_t M = 4;
        std::vector<uint32_t> toks(M, target_tok);
        std::vector<float> all;
        std::string why;
        CHECK(batch.lookup_batch(toks.data(), M, pos, &all, &why));
        CHECK(all.size() == size_t(M) * 2u * row_elems);
        for (uint32_t m = 0; m < M; ++m)
            for (size_t slot = 0; slot < 2; ++slot)
                CHECK(std::memcmp(all.data() + (size_t(m) * 2u + slot) * row_elems,
                                  serial_rows[m * 2 + slot].data(), row_elems * sizeof(float)) == 0);
        std::vector<float> one_layer(size_t(M) * row_elems);
        CHECK(batch.lookup_batch(toks.data(), M, pos, 1, one_layer.data(), &why));
        for (uint32_t m = 0; m < M; ++m)
            CHECK(std::memcmp(one_layer.data() + size_t(m) * row_elems, serial_rows[m * 2 + 1].data(),
                              row_elems * sizeof(float)) == 0);
        CHECK(!batch.prefetch_batch(toks.data(), 0, pos, &why));
        CHECK(!batch.prefetch_batch(nullptr, M, pos, &why));
        CHECK(!batch.prefetch_batch(toks.data(), batch.max_batch() + 1u, pos, &why));
        CHECK(!batch.rows_batch(0, M, one_layer.data(), &why));  // batch_m == 0 after end() or m out of range
        CHECK(!batch.rows_batch(2, 0, one_layer.data(), &why));  // layer slot out of range
    }

    batch.end();
    serial.end();
    cached.end();
    // Drain a failed speculative root without consuming it. Its failed
    // windows must not become apparently valid LRU hits on re-arm.
    const uint32_t bad[] = {2785, 245};
    CHECK(::truncate(tmp.c_str(), 0) == 0);
    CHECK(cached.prefetch_batch(bad, 1, pos, &err));
    CHECK(cached.prefetch_batch(bad, 2, pos, &err));
    CHECK(!cached.batch_raw_view(0, 2, &err));
    cached.end();
    CHECK(cached.prefetch_batch(bad, 1, pos, &err));
    CHECK(!cached.batch_raw_view(0, 1, &err));
    cached.end();
    std::remove(tmp.c_str());
    std::printf("host batch M=2..6: dedup + single-submission + LRU zero-syscall + serial parity OK\n");
}

int main(int argc, char** argv) {
    test_dispatch();
    test_decode_row();
    test_gate_edges();
    test_random_parity();
    test_host_batch(argc, argv);
    std::printf(fails ? "test_vj_ds41_engram: %d FAILED\n" : "test_vj_ds41_engram: PASS\n", fails);
    return fails ? 1 : 0;
}
