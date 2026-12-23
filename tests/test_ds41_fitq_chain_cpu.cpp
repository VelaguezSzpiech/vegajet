// SPDX-License-Identifier: AGPL-3.0-only
// CPU model of ordered dispatches, not a GPU execution or timing test.
// g++ -std=c++17 -O3 -mavx2 -mf16c -ffp-contract=off -fopenmp -I<W4 codec>
//   -I<audited SyAv> -I<W9B-3 ops/kernels> test_ds41_fitq_chain_cpu.cpp
// W4 manifest: L2 E0 w1 and w2; add w3 for a full rank-zero expert probe.
// Bridge CPU model and probes from W9B-3.
#define FITQ_LIBRARY
#define FITQ_BEAM 32
#include "fitq_encode_cpu.cpp"
#include "bench.hpp"
#include "vj_ds41_fitq_dot4.hip"
#include "vj_ds41_fitq_act_bridge.hip"
#include "../ops/kernels/vj_ds41_fitq_dot4_hdr.hip"
#include <functional>
#include <map>
#include <numeric>

namespace {
using syav::Vec;
using syav::U;
using Signs = std::vector<U>;
using fitq_hdr::GemvArgs;
struct Frame { fitq_hdr::Header h; int8_t q[5120]; };
static_assert(offsetof(Frame, q) == sizeof(fitq_act::Header) && offsetof(Frame, q) == 8);
static_assert(offsetof(fitq_act::Header, act_scale) == 0 && offsetof(fitq_act::Header, sum_q) == 4);
template<class T> uint64_t va(T* p) { return reinterpret_cast<uint64_t>(p); }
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
void bridge(Vec v, const U* signs, Frame& f) {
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
    f.h.act_scale = reduce(peaks, maximum) / 127.f;
    float inv = f.h.act_scale ? 1.f / f.h.act_scale : 0.f;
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
}

// Dense Sylvester oracle for dyadic probes (all butterfly sums exact).
void dense_check(const Vec& x, const Signs* signs) {
    Frame f{};
    bridge(x, signs ? signs->data() : nullptr, f);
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
// Independent wave-pair model for the companion inverse kernel. In particular
// the signs belong AFTER H128, not on the raw GEMV for these W4 records.
void inverse_wave(Vec& v, const Signs& signs) {
    for (size_t j = 0; j < v.size(); j += 128) {
        float prev[128];
        for (int d = 1; d < 64; d *= 2) {
            std::copy_n(&v[j], 128, prev);
            for (int i = 0; i < 128; ++i)
                v[j+i] = prev[i^d] + ((i&d) ? -prev[i] : prev[i]);
        }
        for (int i = 0; i < 64; ++i) {
            float l = v[j+i], h = v[j+i+64];
            constexpr float norm = 0.08838834764831844f;
            v[j+i] = fitq_hdr::sign((l+h)*norm, va(signs.data()), j+i);
            v[j+i+64] = fitq_hdr::sign((l-h)*norm, va(signs.data()), j+i+64);
        }
    }
}
struct Window { U x, y, z, w; };
// One wave per row. Lanes beyond the bounded descriptor contribute zero.
// The only activation argument is act_buf; no decoded scalars are passed in.
template<int B> int consume(GemvArgs a, U r) {
    using namespace fitq_hdr;
    Header h = header(a);
    auto q = ptr<const int8_t>(payload(a));
    auto band = ptr<const U>(a.codes) + (r/16)*(a.k/16)*(2*B);
    U start = (r&15)*4*B, off = window_start<B>(start>>5);
    int lanes[64]{};
    for (U tile = 0; tile < a.k/16; ++tile) {
        auto w = band + tile*(2*B);
        Window win;
        U x[4];
        std::memcpy(&win, w+off, sizeof(win));
        std::memcpy(x, q+16*tile, sizeof(x));
        auto row = window_decode<B>(win, w[2*B-1], start);
        lanes[tile&63] += block(row, x[0], x[1], x[2], x[3]);
    }
    for (int mask : {1, 2, 7, 15, 16, 32}) {
        int prev[64];
        std::copy_n(lanes, 64, prev);
        for (int i = 0; i < 64; ++i) lanes[i] += prev[i^mask];
    }
    float scale = _cvtsh_ss(ptr<const uint16_t>(a.s_row)[r]);
    ptr<float>(a.out)[r] = sign(epilogue(lanes[0], h, a.unit, scale), a.signs_out, r);
    return lanes[0];
}

// Independent unsigned tile decoder; no SWAR window selection or wave ops.
std::vector<int> scalar_dot(const syav::Packed& p, const Frame& frame) {
    std::vector<int> acc(p.n);
    for (int r = 0; r < p.n; r += 16) for (int c = 0; c < p.k; c += 16) {
        uint8_t tile[256];
        syav::unpack(&p.streams[(r/16*(p.k/16)+c/16)*2*p.b], p.b, tile);
        for (int j = 0; j < 256; ++j) acc[r+j/16] += (int(tile[j])-128)*frame.q[c+j%16];
    }
    return acc;
}

template<int B> void smoke() {
    std::mt19937 rng(193+B);
    syav::Packed p(128, 768, B);
    for (auto& word : p.streams) word = rng();
    syav::signs(p.out, 15);
    std::fill(p.scales.begin(), p.scales.end(), _cvtss_sh(1.f, 0));
    Vec x(p.k), y(p.n);
    Frame frame{};
    GemvArgs a{va(p.streams.data()), va(p.scales.data()), va(&frame), va(y.data()),
               va(p.out.data()), U(p.n), U(p.k), p.unit, fitq_hdr::abi_v1};
    auto bad = a; bad.abi = 0;
    check(!valid(bad), "stale ABI");
    bad = a; bad.act_buf = 0;
    check(!valid(bad), "null frame");
    bad = a; bad.k = 767;
    check(!valid(bad), "short K");
    bridge(x, nullptr, frame);
    for (int r = 0; r < p.n; ++r) check(!consume<B>(a, r) && y[r] == 0, "zero vector");
    for (auto& v : x) v = (int(rng()&255)-128)/64.f;
    bridge(x, nullptr, frame);
    auto ref = scalar_dot(p, frame);
    for (int r = 0; r < p.n; ++r) {
        float want = fitq::epilogue(ref[r], frame.h.sum_q, frame.h.act_scale, p.unit, 1.f);
        check(consume<B>(a, r) == ref[r] && y[r] == want*syav::sign(p.out,r), "sign-only GEMV");
    }
    frame.h.act_scale = 0;
    for (int r = 0; r < p.n; ++r) {
        consume<B>(a, r);
        check(y[r] == 0, "stale scale");
    }
}
struct Error {
    double ss = 0, ee = 0;
    void add(double y, double ref) { ss += ref*ref; ee += (y-ref)*(y-ref); }
    double rel() const { return std::sqrt(ee/ss); }
};

using Slices = std::map<std::string, syav::Packed>;
int test(const study::Input& input, const char* prefix, Slices& slices) {
    bool down = input.op == "w2", up = input.op == "w3";
    Vec original = input.read();
    // Same seeds and full-matrix row fit as W4. Take rank zero only AFTER
    // packing; refitting a down shard would change the replicated row scales.
    auto p = syav::encode(original, input.n, input.k, 12, 1234000+down, 1235000+2*down+up);
    if (prefix) syav::parts(true, std::string(prefix)+input.op, p);
    int n = down ? p.n : 768, k = down ? 768 : p.k;
    // Compact the TP3 down bands: the kernel never sees the full K stride.
    auto entry = slices.try_emplace(input.op, n, k, 12);
    check(entry.second, "duplicate matrix");
    auto& s = entry.first->second;
    s.unit = p.unit;
    std::copy_n(p.in.begin(), k/32, s.in.begin());
    std::copy_n(p.out.begin(), n/32, s.out.begin());
    std::copy_n(p.scales.begin(), n, s.scales.begin());
    for (int band = 0; band < n/16; ++band)
        std::copy_n(&p.streams[band*(p.k/16)*24], (k/16)*24, &s.streams[band*(k/16)*24]);
    s.check();
    if (up) return 0; // extra chain probe only; keep W9B-3 counts unchanged
    Vec decoded = syav::decode(p);
    std::vector<uint8_t> codes(n*k);
    Error weights;
    for (int r = 0; r < n; r += 16) for (int c = 0; c < k; c += 16) {
        uint8_t tile[256];
        auto w = &p.streams[(r/16*(p.k/16)+c/16)*24];
        syav::unpack(w, 12, tile);
        for (int i = 0; i < 16; ++i) std::copy_n(tile+16*i, 16, &codes[(r+i)*k+c]);
    }
    for (int r = 0; r < n; ++r) for (int c = 0; c < k; ++c)
        weights.add(decoded[r*p.k+c], original[r*p.k+c]);

    Vec x(k), xhat(k), y(n), w9(n);
    Frame f{};
    // Bind once, BEFORE any producer dispatch. The consumer sees the very
    // same storage on every iteration, never a freshly patched kernarg.
    const GemvArgs g{va(s.streams.data()), va(s.scales.data()), va(&f), va(y.data()),
                     0, U(n), U(k), s.unit, fitq_hdr::abi_v1};
    check(valid(g) && payload(g) == va(f.q), "frame layout");
    dense_check(x, nullptr);
    for (int sign : {1, -1}) {
        for (int c = 0; c < k; c += 128) x[c] = float(sign);
        bridge(x, nullptr, f);
        check(header(g).sum_q == sign*127*k, "full-range signed sum");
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
        std::vector<int> accum(n);
        bridge(x, p.in.data(), f);
#pragma omp parallel for
        for (int r = 0; r < n; ++r) accum[r] = consume<12>(g, r);

        // Only the oracle below reads the producer's fields separately.
        for (int c = 0; c < k; ++c) xhat[c] = f.q[c]*f.h.act_scale;
        inverse(xhat, p.in);
        int bad = 0, wrong = 0;
        std::vector<int64_t> direct(n);
#pragma omp parallel for reduction(+:bad,wrong)
        for (int r = 0; r < n; ++r) {
            int acc = 0;
            U start = (r & 15)*48, off = fitq::window_start<12>(start >> 5);
            for (int c = 0; c < k; c += 16) {
                auto w = &p.streams[(r/16*(p.k/16)+c/16)*24];
                Window window;
                U a[4];
                std::memcpy(&window, w+off, 16);
                std::memcpy(a, f.q+c, 16);
                auto row = fitq::window_decode<12>(window, w[23], start);
                acc += fitq::block(row, a[0], a[1], a[2], a[3]);
            }
            for (int c = 0; c < k; ++c) direct[r] += (256*codes[r*k+c]-32347)*f.q[c];
            bad += 256LL*accum[r] + 421LL*header(g).sum_q != direct[r];
            w9[r] = fitq::epilogue(acc, f.h.sum_q, f.h.act_scale, p.unit, _cvtsh_ss(p.scales[r]));
            wrong += acc != accum[r] || std::memcmp(&w9[r], &y[r], sizeof(float)) != 0;
        }
        check(!bad && !wrong, "exact bias / W9 by-value parity");
        // Change the frame itself, not the kernarg or the reference sum.
        ++f.h.sum_q;
        for (int r = 0; r < n; ++r) corrupt += 256LL*accum[r] + 421LL*header(g).sum_q != direct[r];
        consume<12>(g, 0);
        check(y[0] != w9[0], "consumer ignored mutated sum");
        --f.h.sum_q;
        consume<12>(g, 0);
        inverse_wave(y, p.out);
        inverse(w9, p.out);
        check(!std::memcmp(y.data(), w9.data(), n*sizeof(float)), "inverse W9 bit parity");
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
    return n*probes;
}

// One additional real GU -> hidden Q8 -> down probe. Unlike the independent
// W9 projection probes, both halves here depend on the same initial input.
void expert(const Slices& slices) {
    const auto& gate = slices.at("w1");
    const auto& up = slices.at("w3");
    const auto& down = slices.at("w2");
    check(gate.in == up.in && gate.out != up.out, "GU signs");
    Vec x(gate.k);
    std::mt19937 rng(6248);
    for (float& v : x) v = (int(rng()&16383)-8192)/64.f;
    auto run = [&](bool reference) {
        Frame frame{};
        auto project = [&](const syav::Packed& p) {
            Vec y(p.n);
            if (reference) {
                auto acc = scalar_dot(p, frame);
                for (int i = 0; i < p.n; ++i)
                    y[i] = fitq::epilogue(acc[i], frame.h.sum_q, frame.h.act_scale,
                                          p.unit, _cvtsh_ss(p.scales[i]));
                inverse(y, p.out);
            } else {
                GemvArgs a{va(p.streams.data()), va(p.scales.data()), va(&frame), va(y.data()),
                           0, U(p.n), U(p.k), p.unit, fitq_hdr::abi_v1};
                for (int r = 0; r < p.n; ++r) consume<12>(a, r);
                inverse_wave(y, p.out);
            }
            return y;
        };
        bridge(x, gate.in.data(), frame);
        Vec h = project(gate), u = project(up);
        int clipped = 0;
        for (int i = 0; i < gate.n; ++i) {
            clipped += h[i] > 10 || std::abs(u[i]) > 10;
            float g = std::min(h[i], 10.f);
            h[i] = reference ? (g/(1.f+std::exp(-g)))*std::clamp(u[i], -10.f, 10.f)
                             : fitq_hdr::swiglu(h[i], u[i]);
        }
        check(clipped > 0, "expert probe did not exercise clamp");
        bridge(h, down.in.data(), frame);
        return project(down);
    };
    Vec y = run(false), ref = run(true);
    check(!std::memcmp(y.data(), ref.data(), y.size()*sizeof(float)), "expert output parity");
    check(std::all_of(y.begin(), y.end(), [](float v) { return std::isfinite(v); }) &&
          std::any_of(y.begin(), y.end(), [](float v) { return v != 0; }), "nonfinite or dead expert");
    printf("Extra TP3 rank-0 probe: shared GU -> inverse + clamped SwiGLU -> bridge -> down -> inverse: %zu/%zu bitwise\n",
           y.size(), ref.size());
}
} // namespace

int main(int argc, char** argv) try {
    check(argc == 2 || argc == 3, "usage: test_chain W4_manifest [parts_prefix]");
    smoke<8>(); smoke<10>(); smoke<12>();
    for (float gate : {-20.f, -10.f, 0.f, 10.f, 20.f}) for (float up : {-11.f, -5.f, 5.f, 11.f}) {
        float g = std::min(gate, 10.f);
        float ref = (g/(1.f+std::exp(-g)))*std::clamp(up,-10.f,10.f);
        check(fitq_hdr::swiglu(gate,up) == ref, "asymmetric SwiGLU");
    }
    check(fitq_act::quant(0.5f, 1.f) == 0 && fitq_act::quant(-1.5f, 1.f) == -2 &&
          fitq_act::quant(2.5f, 1.f) == 2, "round-to-nearest-even");
    Slices slices;
    int rows = 0;
    for (auto& m : study::manifest(argv[1])) {
        if (m.layer != 2 || m.id || (m.op != "w1" && m.op != "w2" && m.op != "w3")) continue;
        rows += test(m, argc == 3 ? argv[2] : nullptr, slices);
    }
    check(rows == 376832, "missing L2 E0 w1 or w2");
    if (slices.count("w3")) expert(slices);
    printf("PASS: 0/%d bias mismatches; W9B-3 bitwise parity before and after inverse H128; "
           "32 FP32 + 32 FP16 probes per projection; t2/t2p5/t3 signs, Q8 and SwiGLU controls\n", rows);
} catch (const std::exception& e) {
    fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
