// SPDX-License-Identifier: AGPL-3.0-only
// Standalone CPU differential test. Include the W4 codec/bench headers and
// the audited FITQ dot4 HIP source with -I. Build with -std=c++17 -O3 -mavx2
// -mf16c -ffp-contract=off -fopenmp. Input: W4 manifest (L2 E0 w1 and w2).
#define FITQ_LIBRARY
#define FITQ_BEAM 32
#include "fitq_encode_cpu.cpp"
#include "bench.hpp"
#include "vj_ds41_fitq_dot4.hip"
#include "../ops/kernels/vj_ds41_fitq_act_bridge.hip"
#include <functional>
#include <numeric>

namespace {
using syav::Vec;
using syav::U;
using syav::Packed;
using Signs = std::vector<U>;
struct Frame { fitq_act::Header h; int8_t q[5120]; };
static_assert(offsetof(Frame, q) == 8);
void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }

// Model the device partner exchanges (including half-row mirror), not VMEM
// or synchronization. On the host the sign, butterfly, finish and quantize
// functions come directly from the bridge source.
template<size_t N, class T, class Op>
T reduce(std::array<T, N> x, Op op) {
    for (int d = N/2; d; d /= 2) {
        auto prev = x;
        for (size_t i = 0; i < N; ++i) x[i] = op(prev[i], prev[i ^ (d == 4 ? 7 : d)]);
    }
    for (auto v : x) check(v == x[0], "nonuniform reduction");
    return x[0];
}
Frame bridge(Vec v, const U* signs) {
    int k = int(v.size()), waves = k == 5120 ? 8 : 6;
    std::array<float, 8> peaks{};
    auto maximum = [](float a, float b) { return std::max(a, b); };
    for (int w = 0; w < waves; ++w) {
        std::array<float, 64> mx{};
        for (int j = 128*w; j < k; j += 128*waves) {
            float* p = &v[j];
            if (signs) for (int i = 0; i < 128; ++i)
                p[i] = fitq_act::apply_sign(p[i], signs[(i+j)/32], i);
            for (int d = 1; d < 64; d *= 2) {
                float prev[128];
                std::copy_n(p, 128, prev);
                for (int i = 0; i < 128; ++i)
                    p[i] = fitq_act::butterfly(prev[i], prev[i ^ d], i & d);
            }
            for (int i = 0; i < 64; ++i) {
                fitq_act::finish(p[i], p[i+64]);
                mx[i] = std::max({mx[i], std::abs(p[i]), std::abs(p[i+64])});
            }
        }
        peaks[w] = reduce(mx, maximum);
    }
    Frame f{};
    f.h.act_scale = reduce(peaks, maximum) / 127.f;
    float inv = fitq_act::prepare_inv(f.h.act_scale, v.data(), k);
    std::array<int, 8> sums{};
    for (int w = 0; w < waves; ++w) {
        std::array<int, 64> acc{};
        for (int j = 128*w; j < k; j += 128*waves)
            for (int i = j; i < j+128; ++i) {
                f.q[i] = int8_t(fitq_act::quant(v[i], inv));
                acc[i & 63] += f.q[i];
            }
        sums[w] = reduce(acc, std::plus<int>{});
    }
    f.h.sum_q = reduce(sums, std::plus<int>{});
    check(f.h.sum_q == std::accumulate(f.q, f.q+k, 0), "signed sum");
    return f;
}

// Dense Sylvester oracle for dyadic probes (all butterfly sums exact).
void dense_check(const Vec& x, const Signs* signs) {
    Frame f = bridge(x, signs ? signs->data() : nullptr);
    Vec ref(x.size());
    float peak = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        double z = 0;
        for (int c = 0; c < 128; ++c) {
            int j = int(i/128)*128+c;
            double a = x[j] * (signs ? syav::sign(*signs, j) : 1.f);
            z += __builtin_parity(i & c) ? -a : a;
        }
        ref[i] = float(z) * float(1/std::sqrt(128.));
        peak = std::max(peak, std::abs(ref[i]));
    }
    float step = peak/127.f;
    check(f.h.act_scale == step, "global step");
    for (size_t i = 0; i < x.size(); ++i)
        check(f.q[i] == (step ? std::lrint(ref[i]*(1.f/step)) : 0), "dense H128 Q8");
}

// W4 uses signed rotations on BOTH sides. Invert the output after GEMV;
// separately invert the quantized input to check W_decoded * x_hat.
void inverse(Vec& v, const Signs& signs) {
    for (int d = 1; d < 128; d *= 2)
        for (size_t i = 0; i < v.size(); ++i) if (!(i & d)) {
            float a = v[i], b = v[i+d];
            v[i] = a+b; v[i+d] = a-b;
        }
    for (size_t i = 0; i < v.size(); ++i) v[i] *= syav::sign(signs, i)/std::sqrt(128.f);
}
struct Error {
    double ss = 0, ee = 0;
    void add(double y, double ref) { ss += ref*ref; ee += (y-ref)*(y-ref); }
    double rel() const { return std::sqrt(ee/ss); }
};

void test(const study::Input& input, const char* prefix) {
    bool down = input.op == "w2";
    Vec original = input.read();
    // Same seeds and full-matrix row fit as W4. Take rank zero only AFTER
    // packing; refitting a down shard would change the replicated row scales.
    auto p = syav::encode(original, input.n, input.k, 12, 1234000+down, 1235000+2*down);
    if (prefix) syav::parts(true, std::string(prefix)+input.op, p);
    Vec decoded = syav::decode(p);
    int n = down ? p.n : 768, k = down ? 768 : p.k;
    std::vector<uint8_t> codes(n*k);
    Error weights;
    for (int r = 0; r < n; r += 16) for (int c = 0; c < k; c += 16) {
        uint8_t tile[256];
        syav::unpack(&p.streams[(r/16*(p.k/16)+c/16)*24], 12, tile);
        for (int i = 0; i < 16; ++i) std::copy_n(tile+16*i, 16, &codes[(r+i)*k+c]);
    }
    for (int r = 0; r < n; ++r) for (int c = 0; c < k; ++c)
        weights.add(decoded[r*p.k+c], original[r*p.k+c]);

    Vec x(k), xhat(k), y(n);
    dense_check(x, nullptr);
    x[0] = 0x1p-120f; x[128] = 0x1p-122f;
    Frame tiny = bridge(x, nullptr);
    check(tiny.h.act_scale > 0.f && tiny.h.act_scale < 0x1p-126f &&
          tiny.q[0] == 127 && tiny.q[128] == 32 && tiny.q[256] == 0 &&
          tiny.h.sum_q == (127+32)*128, "subnormal Q8 step");
    for (int sign : {1, -1}) {
        for (int c = 0; c < k; c += 128) x[c] = float(sign);
        check(bridge(x, nullptr).h.sum_q == sign*127*k, "full-range signed sum");
    }
    x[k-128] = 4;
    dense_check(x, nullptr);
    dense_check(x, &p.in);
    std::mt19937 rng(1214);
    constexpr int probes = 64;
    Error total, parity;
    int corrupt = 0;
    for (int t = 0; t < probes; ++t) {
        for (float& a : x) {
            a = (int(rng() & 16383)-8192)/8192.f;
            if (t & 1) a = _cvtsh_ss(_cvtss_sh(a, 0));
        }
        if (t < 2) dense_check(x, &p.in);
        Frame f = bridge(x, p.in.data());
        fitq::GemvArgs g{};
        g.step = f.h.act_scale; g.suma = f.h.sum_q; g.unit = p.unit;
        for (int c = 0; c < k; ++c) xhat[c] = f.q[c]*g.step;
        inverse(xhat, p.in);
        int bad = 0;
#pragma omp parallel for reduction(+:bad,corrupt)
        for (int r = 0; r < n; ++r) {
            int acc = 0;
            U start = (r & 15)*48, off = fitq::window_start<12>(start >> 5);
            for (int c = 0; c < k; c += 16) {
                auto w = &p.streams[(r/16*(p.k/16)+c/16)*24];
                struct Window { U x, y, z, w; } window;
                U a[4];
                std::memcpy(&window, w+off, 16);
                std::memcpy(a, f.q+c, 16);
                auto row = fitq::window_decode<12>(window, w[23], start);
                acc += fitq::block(row, a[0], a[1], a[2], a[3]);
            }
            // Exact integer oracle: 128*256 - 32347 = 421. No float tolerance
            // and no possible cancellation between rows. Corrupt the header
            // by one count to check sensitivity of this same equality.
            int64_t direct = 0;
            for (int c = 0; c < k; ++c) direct += (256*codes[r*k+c]-32347)*f.q[c];
            auto matches = [&](int sum) { return 256LL*acc + 421LL*sum == direct; };
            bad += !matches(g.suma);
            corrupt += !matches(g.suma+1);
            y[r] = fitq::epilogue(acc, g.suma, g.step, g.unit, _cvtsh_ss(p.scales[r]));
        }
        check(!bad, "SWAR signed-centre drift");
        inverse(y, p.out);
        for (int r = 0; r < n; ++r) {
            float ref = 0, rec = 0;
            for (int c = 0; c < k; ++c) {
                ref += original[r*p.k+c] * x[c];
                rec += decoded[r*p.k+c] * xhat[c];
            }
            total.add(y[r], ref); parity.add(y[r], rec);
        }
    }
    printf("L2 E0 %s %dx%d t3/32: weights %.6f%% GEMV %.6f%% decoded parity %.3g "
           "exact bias mismatches 0/%d corrupted sums rejected %d/%d\n",
           input.op.c_str(), n, k, 100*weights.rel(), 100*total.rel(), parity.rel(),
           n*probes, corrupt, n*probes);
    check(corrupt == n*probes && parity.rel() < 1e-5, "parity/negative control");
    check(std::abs(weights.rel()-.156) < .005 && std::abs(total.rel()-.156) < .01, "quality");
}
} // namespace

int main(int argc, char** argv) try {
    check(argc == 2 || argc == 3, "usage: test_bridge W4_manifest [parts_prefix]");
    check(fitq_act::quant(0.5f, 1.f) == 0 && fitq_act::quant(-1.5f, 1.f) == -2 &&
          fitq_act::quant(2.5f, 1.f) == 2, "round-to-nearest-even");
    int seen = 0;
    for (auto& m : study::manifest(argv[1])) {
        if (m.layer != 2 || m.id || (m.op != "w1" && m.op != "w2")) continue;
        test(m, argc == 3 ? argv[2] : nullptr);
        seen |= m.op == "w1" ? 1 : 2;
    }
    check(seen == 3, "missing L2 E0 w1 or w2");
    puts("PASS: dense H128, zero, signed DC, null/mixed signs, global Q8, 32 FP32 + 32 FP16 probes per projection");
} catch (const std::exception& e) {
    fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
