// SPDX-License-Identifier: AGPL-3.0-only
// Rung 1 silicon falsification: Q2 2.25-bpw dp4a streamer vs the sealed G1 T3 streamer.
// Standalone probe only. No model, pack or production dispatch is touched.
//
//   bench_q2_streamer --cpu-test                 offline: format + exact-math self tests
//   bench_q2_streamer --oracle FIXTURE           offline: tools/repack_t3_to_q2.py fixture, bit-exact
//   bench_q2_streamer (--quick|--full) HSACO_DIR  exclusive TP3 lease only (gpuq)
//
// Streams ~3.19 GB per rank per pass of (a) the Q2 stream-only control, (b) the Q2
// dp4a GEMV and (c) the G1 T3 GEMV (tile 3072, the sealed eta_T3 = 0.491581 shape),
// every output checked bit-exactly against a CPU oracle on the first and last pass.
// stdout is exactly one JSON object; runtime chatter goes to stderr.
#include "tests/bench_op_common.hpp"
#include "ops/kernels/vj_ds41_q2.hpp"
#include "ops/kernels/vj_moonshot.hpp"
#include "ops/kernels/vj_ds41_fitq_dot4_hdr.hip"
#include <array>
#include <fstream>
#include <iterator>
#include <random>
#include <sstream>
#include <thread>
#include <unistd.h>

namespace {
using namespace vjbench;
using vegajet::kfd::Device;
using Kernel = vegajet::kfd::LoadedKernel;
using Clock = std::chrono::steady_clock;
using U = uint32_t;
using Word = unsigned long long;
constexpr U ranks = 3, ticks_us = 25;
constexpr U order[] = {0, 1, 2};
constexpr double hbm_gbs = 839.7; // sealed critical-card HBM2 GB/s (specs/hw/3x_mi50_gfx906.json)
constexpr U q2_batches = 24;      // 24 x 1440 x 92160 B = 3,185,049,600 B per rank
constexpr U t3_batches = 481;     // G1: 481 x 360 x 16 x 1152 B = 3,191,685,120 B per rank
template<class T> using Trio = std::array<T, ranks>;

U bits(float x) { U v; std::memcpy(&v, &x, 4); return v; }
float half_bits(uint16_t h) { _Float16 f; std::memcpy(&f, &h, 2); return float(f); }

// ---------------------------------------------------------------- Q2 host model
struct Q2Data {
    std::vector<uint8_t> stripe;   // one batch: waves x block_bytes
    std::vector<uint8_t> act;      // act_bytes
    float act_scale = 1.f / 127.f;
};

uint16_t random_scale(std::mt19937& rng) {
    // Normal FP16 magnitudes 2^-9 .. 2^-4, random sign: realistic FWHT-basis scales.
    const U e = 6 + rng() % 6, m = rng() & 1023, s = rng() & 1;
    return uint16_t((s << 15) | (e << 10) | m);
}

Q2Data make_q2(U seed, size_t blocks) {
    std::mt19937 rng(seed);
    Q2Data d;
    d.stripe.resize(blocks * vjq2::block_bytes);
    for (size_t b = 0; b < blocks; ++b) {
        uint8_t* blk = d.stripe.data() + b * vjq2::block_bytes;
        for (U i = 0; i < vjq2::codes_bytes; i += 4) {
            const U r = rng();
            std::memcpy(blk + i, &r, 4);
        }
        for (U i = vjq2::codes_bytes; i < vjq2::block_bytes; i += 2) {
            const uint16_t h = random_scale(rng);
            std::memcpy(blk + i, &h, 2);
        }
    }
    d.act.resize(vjq2::act_bytes);
    for (U g = 0; g < vjq2::groups_per_row; ++g) {
        int sum = 0;
        for (U j = 0; j < vjq2::group; ++j) {
            const int8_t x = int8_t(int(rng() % 255) - 127);
            d.act[g * vjq2::group + j] = uint8_t(x);
            sum += x;
        }
        const int nx3 = -3 * sum;
        std::memcpy(d.act.data() + vjq2::k + 4 * g, &nx3, 4);
    }
    return d;
}

// Exact replica of the kernel: integer group dot, then fma(f16 scale, t, acc) in group order.
float q2_row(const uint8_t* blk, U lane, const std::vector<uint8_t>& act, float act_scale) {
    auto x = [&](U g) { return [&, g](U i) { U v; std::memcpy(&v, act.data() + g * 64 + 4 * i, 4); return v; }; };
    float acc = 0.f;
    for (U g = 0; g < vjq2::groups_per_row; ++g) {
        U c[4];
        std::memcpy(c, blk + (size_t(g) * vjq2::lanes + lane) * 16, 16);
        int nx3;
        std::memcpy(&nx3, act.data() + vjq2::k + 4 * g, 4);
        const int t = vjq2::group_dot_ref(c, x(g), nx3);
        uint16_t h;
        std::memcpy(&h, blk + vjq2::codes_bytes + (size_t(g / 8) * vjq2::lanes + lane) * 16 + 2 * (g % 8), 2);
        acc = std::fma(half_bits(h), float(t), acc);
    }
    return acc * act_scale;
}

// Independent dequantised reference (doubles): sum(scale * (2c-3) * x) * act_scale.
double q2_row_dequant(const uint8_t* blk, U lane, const std::vector<uint8_t>& act, float act_scale) {
    double acc = 0;
    for (U g = 0; g < vjq2::groups_per_row; ++g) {
        uint16_t h;
        std::memcpy(&h, blk + vjq2::codes_bytes + (size_t(g / 8) * vjq2::lanes + lane) * 16 + 2 * (g % 8), 2);
        const uint8_t* grp = blk + (size_t(g) * vjq2::lanes + lane) * 16;
        for (U j = 0; j < vjq2::group; ++j) {
            const U word = grp[4 * vjq2::code_dword(j)] | grp[4 * vjq2::code_dword(j) + 1] << 8 |
                           grp[4 * vjq2::code_dword(j) + 2] << 16 | U(grp[4 * vjq2::code_dword(j) + 3]) << 24;
            const int c = (word >> vjq2::code_shift(j)) & 3;
            acc += double(half_bits(h)) * (2 * c - 3) * int8_t(act[g * 64 + j]);
        }
    }
    return acc * act_scale;
}

std::vector<float> q2_oracle(const Q2Data& d) {
    const size_t blocks = d.stripe.size() / vjq2::block_bytes;
    std::vector<float> out(blocks * vjq2::lanes);
    for (size_t b = 0; b < blocks; ++b)
        for (U l = 0; l < vjq2::lanes; ++l)
            out[b * vjq2::lanes + l] = q2_row(d.stripe.data() + b * vjq2::block_bytes, l, d.act, d.act_scale);
    return out;
}

std::vector<U> fold_oracle(const Q2Data& d) {
    const size_t blocks = d.stripe.size() / vjq2::block_bytes;
    std::vector<U> out(blocks * vjq2::lanes, 0);
    for (size_t b = 0; b < blocks; ++b)
        for (U l = 0; l < vjq2::lanes; ++l) {
            U f = 0;
            const uint8_t* blk = d.stripe.data() + b * vjq2::block_bytes;
            for (U g = 0; g < vjq2::groups_per_row; ++g)
                for (U i = 0; i < 4; ++i) { U v; std::memcpy(&v, blk + (size_t(g) * 64 + l) * 16 + 4 * i, 4); f ^= v; }
            for (U p = 0; p < vjq2::packs_per_row; ++p)
                for (U i = 0; i < 4; ++i) { U v; std::memcpy(&v, blk + vjq2::codes_bytes + (size_t(p) * 64 + l) * 16 + 4 * i, 4); f ^= v; }
            out[b * vjq2::lanes + l] = f;
        }
    return out;
}

// ---------------------------------------------------------------- G1 T3 oracle (verbatim G1)
std::vector<float> t3_oracle(const std::vector<U>& stripe) {
    using namespace moon;
    std::vector<float> out(groups * rows);
    const U row_bytes = k * 3 / 8;
    for (U wg = 0; wg < groups; ++wg) for (U row = 0; row < rows; ++row) {
        auto base = stripe.data() + wg * rows * row_bytes / 4;
        float dot = 0;
        for (U j = 0; j < k / 16; ++j) {
            auto r = fitq_hdr::ring_decode_t3(base + j * 24, row);
            dot += fitq_hdr::block(r, 0xff01ff01, 0xff01ff01, 0xff01ff01, 0xff01ff01);
        }
        out[wg * rows + row] = dot;
    }
    return out;
}

// ---------------------------------------------------------------- CPU self test
void cpu_test() {
    // 1. Code placement is a bijection over the 128 bits of a group.
    std::vector<int> used(128, 0);
    for (U j = 0; j < 64; ++j) {
        const U bit = 32 * vjq2::code_dword(j) + vjq2::code_shift(j);
        check(bit % 2 == 0 && bit < 128, "code bit range");
        ++used[bit]; ++used[bit + 1];
    }
    check(std::all_of(used.begin(), used.end(), [](int v) { return v == 1; }), "code placement not a bijection");
    // 2. Mask trick == naive (2c-3)x on random and extreme groups, exact integers.
    std::mt19937 rng(7);
    for (U n = 0; n < 200000; ++n) {
        U c[4], xs[16];
        int8_t x[64];
        for (auto& v : c) v = n < 4 ? (n & 1 ? 0xffffffffu : 0u) : U(rng());
        int sum = 0;
        for (U j = 0; j < 64; ++j) { x[j] = int8_t(n < 2 ? -128 : n < 4 ? 127 : int(rng() % 256) - 128); sum += x[j]; }
        std::memcpy(xs, x, 64);
        int naive = 0;
        for (U j = 0; j < 64; ++j) naive += (2 * int((c[vjq2::code_dword(j)] >> vjq2::code_shift(j)) & 3) - 3) * x[j];
        const int fast = vjq2::group_dot_ref(c, [&](U i) { return xs[i]; }, -3 * sum);
        check(fast == naive, "group dot mismatch");
    }
    // 3. One-block oracle vs dequantised double reference (independent decode path).
    auto d = make_q2(11, 2);
    double worst = 0;
    for (U b = 0; b < 2; ++b) for (U l = 0; l < 64; ++l) {
        const float fast = q2_row(d.stripe.data() + b * vjq2::block_bytes, l, d.act, d.act_scale);
        const double ref = q2_row_dequant(d.stripe.data() + b * vjq2::block_bytes, l, d.act, d.act_scale);
        worst = std::max(worst, std::abs(fast - ref) / std::max(1e-6, std::abs(ref)));
    }
    check(worst < 1e-5, "oracle vs dequant reference");
    // 4. Bytes per weight and ABI.
    check(vjq2::block_bytes * 8.0 / (64.0 * vjq2::k) == 2.25 && sizeof(vjq2::Stream) == 48, "format/ABI");
    std::cout << "{\"cpu_test\":\"pass\",\"group_dots\":200000,\"oracle_rel_err_max\":" << worst
              << ",\"bpw\":2.25,\"q2_bytes_per_pass\":" << uint64_t(q2_batches) * vjq2::waves * vjq2::block_bytes
              << ",\"t3_bytes_per_pass\":" << uint64_t(t3_batches) * moon::groups * moon::rows * (moon::k * 3 / 8) << "}\n";
}

// ---------------------------------------------------------------- silicon
uint64_t alloc(Device& d, U r, size_t bytes) {
    auto va = d.vram_arena(r).alloc(bytes);
    check(va && !(va & 63), "bad allocation");
    return va;
}

template<class Args>
void launch(Device& d, const Trio<Kernel>& kernels, U wgs, const Trio<Args>& args) {
    check(!Device::drain_requested(), "drain requested");
    check(d.submit_group(order, ranks, 1, [&](size_t r) {
        auto a = args[r];
        return d.enqueue_kernel(r, kernels[r], wgs * 256, 1, 1, 256, 1, 1, &a, sizeof(a), true, 0);
    }), "AQL group prepare failed");
    bool ok = true;
    for (U r : order) ok &= d.wait_group_rank(r);
    check(ok, "AQL timeout; quarantine");
}

double span(const std::vector<Word>& t, U n) {
    Word first = ~0ull, last = 0;
    for (U j = 0; j < n; ++j) {
        check(t[2 * j] && t[2 * j + 1] > t[2 * j], "missing or unordered WG stamps");
        first = std::min(first, t[2 * j]);
        last = std::max(last, t[2 * j + 1]);
    }
    return double(last - first) / ticks_us;
}

void check_clock(Device& d) {
    struct Stamp { uint64_t dst; U index, pad; };
    for (U r : order) {
        auto kernel = d.get_kernel(r, "kfd_stamp_clock_u64");
        Stamp a{alloc(d, r, 16), 0, 0};
        auto start = Clock::now();
        for (; a.index < 2; ++a.index) {
            if (a.index) std::this_thread::sleep_for(std::chrono::milliseconds(30));
            check(kernel && d.dispatch_sync(r, *kernel, 64, 1, 1, 64, 1, 1, &a, sizeof(a)), "clock dispatch");
        }
        double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        auto t = get<Word>(d, r, a.dst, 2);
        check(t[1] > t[0] && std::abs((t[1] - t[0]) / us - ticks_us) < 1, "not the sealed 25 MHz clock");
    }
}

struct Results {
    double q2_us = 0, stream_us = 0, t3_us = 0;
    uint64_t q2_bytes = 0, t3_bytes = 0;
    U reps = 0;
    std::string json(bool ok) const {
        auto m = [](double x) { return x > 0 && std::isfinite(x) ? std::to_string(x) : std::string("null"); };
        const double q2_eta = q2_us > 0 ? q2_bytes / (q2_us * hbm_gbs * 1000) : 0;
        const double st_eta = stream_us > 0 ? q2_bytes / (stream_us * hbm_gbs * 1000) : 0;
        const double t3_eta = t3_us > 0 ? t3_bytes / (t3_us * hbm_gbs * 1000) : 0;
        const double q2_w = q2_bytes * 8.0 / 2.25, t3_w = t3_bytes * 8.0 / 3.0;
        // Time per routed weight, T3 over Q2 (> 1 means Q2 is faster per weight).
        const double speed = q2_us > 0 && t3_us > 0 ? (t3_us / t3_w) / (q2_us / q2_w) : 0;
        std::ostringstream j;
        j << std::boolalpha << "{\"measurement_ok\":" << ok << ",\"q2_eta\":" << m(q2_eta)
          << ",\"q2_gbs\":" << m(q2_us > 0 ? q2_bytes / (q2_us * 1000) : 0) << ",\"q2_us\":" << m(q2_us)
          << ",\"q2_bytes\":" << q2_bytes << ",\"stream_eta\":" << m(st_eta) << ",\"stream_us\":" << m(stream_us)
          << ",\"t3_eta\":" << m(t3_eta) << ",\"t3_gbs\":" << m(t3_us > 0 ? t3_bytes / (t3_us * 1000) : 0)
          << ",\"t3_us\":" << m(t3_us) << ",\"t3_bytes\":" << t3_bytes << ",\"speedup_x\":" << m(speed)
          << ",\"eta_ratio_q2_over_t3\":" << m(t3_eta > 0 ? q2_eta / t3_eta : 0)
          << ",\"decode_overhead\":" << m(st_eta > 0 ? 1 - q2_eta / st_eta : 0)
          << ",\"reps\":" << reps << ",\"hbm_peak_gbs\":" << hbm_gbs
          << ",\"q2_pass\":" << (ok && q2_eta >= 0.80) << "}";
        return j.str();
    }
};

void run(Device& d, const std::string& dir, Results& res, bool full) {
    std::string err;
    if (!d.init(3.125, 48, &err)) throw std::runtime_error(err);
    check(d.num_gpus() == ranks, "need three GPUs");
    d.set_dispatch_fences(vegajet::kfd::kFenceScopeSystem, vegajet::kfd::kFenceScopeSystem);
    Trio<Kernel> q2k, stk, t3k;
    Summary summary;
    for (U r : order) {
        auto& info = d.devices()[r];
        check(info.n_cu == 60 && info.gfx_target_version == 90006, "device is not a 60-CU gfx906");
        load(d, dir + "/vj_kfd_base.hsaco", r);
        const std::string q2 = dir + "/" + vjq2::kObject, g1 = dir + "/vj_moonshot_g1_streamer.hsaco";
        load(d, q2, r);
        load(d, g1, r);
        for (auto [out, path, name, ka] : {std::tuple{&q2k, q2, vjq2::kSymbol, sizeof(vjq2::Stream)},
                                           std::tuple{&stk, q2, vjq2::kStreamSymbol, sizeof(vjq2::Stream)},
                                           std::tuple{&t3k, g1, "vj_moonshot_g1_streamer", sizeof(moon::Stream)}}) {
            const Kernel fn = kernel(d, r, path, name, summary, 40);
            check(fn.from_msgpack_note && fn.kd_gpu_va && fn.kernarg_size == 256 + ka && fn.wavefront_size == 64 &&
                  fn.max_flat_workgroup_size == 256 && fn.resident_waves_per_simd >= 6 && summary.text_bytes <= 16384,
                  std::string("kernel ABI, residency or L1I refused: ") + name);
            (*out)[r] = fn;
        }
    }
    check_clock(d);
    const U reps = full ? 6 : 3;
    res.reps = reps - 1;
    // ---- Q2: stream-only control then dp4a decode, same buffers.
    {
        const auto data = make_q2(2026, vjq2::waves);
        const auto expect = q2_oracle(data);
        const auto folds = fold_oracle(data);
        const uint64_t stripe = data.stripe.size();
        res.q2_bytes = stripe * q2_batches;
        Trio<vjq2::Stream> a{};
        for (U r : order) {
            d.vram_arena(r).reset();
            a[r] = {alloc(d, r, res.q2_bytes), alloc(d, r, vjq2::act_bytes), alloc(d, r, size_t(q2_batches) * vjq2::waves * 64 * 4),
                    alloc(d, r, vjq2::wgs * 16), q2_batches, vjq2::k, data.act_scale, vjq2::abi_v1};
            for (U b = 0; b < q2_batches; ++b) put(d, r, a[r].weights + uint64_t(b) * stripe, data.stripe);
            put(d, r, a[r].act, data.act);
        }
        for (bool decode : {false, true}) {
            std::vector<double> samples;
            for (U rep = 0; rep < reps; ++rep) {
                for (U r : order) {
                    put(d, r, a[r].times, std::vector<Word>(2 * vjq2::wgs));
                    put(d, r, a[r].output, std::vector<U>(size_t(q2_batches) * vjq2::waves * 64, 0xdeadbeefu));
                }
                launch(d, decode ? q2k : stk, vjq2::wgs, a);
                double critical = 0;
                for (U r : order) {
                    critical = std::max(critical, span(get<Word>(d, r, a[r].times, 2 * vjq2::wgs), vjq2::wgs));
                    if (!rep || rep + 1 == reps) {
                        auto out = get<U>(d, r, a[r].output, size_t(q2_batches) * vjq2::waves * 64);
                        for (U b = 0; b < q2_batches; ++b)
                            for (size_t i = 0; i < expect.size(); ++i)
                                check(out[b * expect.size() + i] == (decode ? bits(expect[i]) : folds[i]),
                                      decode ? "Q2 GEMV != CPU oracle (bit-exact)" : "Q2 stream fold mismatch");
                    }
                }
                if (rep) samples.push_back(critical);
            }
            (decode ? res.q2_us : res.stream_us) = median(samples);
            const double eta = res.q2_bytes / ((decode ? res.q2_us : res.stream_us) * hbm_gbs * 1000);
            check(eta > 0 && eta < 1.05, "Q2 implausible bandwidth");
        }
    }
    // ---- T3: the sealed G1 streamer at its best tile (3072 B), identical stripe recipe.
    {
        using namespace moon;
        const U size = groups * rows * (k * 3 / 8);
        res.t3_bytes = uint64_t(size) * t3_batches;
        std::vector<U> stripe(size / 4);
        U seed_value = 17;
        for (auto& v : stripe) { seed_value ^= seed_value << 13; seed_value ^= seed_value >> 17; seed_value ^= seed_value << 5; v = seed_value; }
        const auto expect = t3_oracle(stripe);
        Trio<Stream> a{};
        for (U r : order) {
            d.vram_arena(r).reset();
            a[r] = {alloc(d, r, res.t3_bytes), alloc(d, r, size_t(groups) * rows * t3_batches * 4), alloc(d, r, groups * 16),
                    t3_batches, 3072, 1, 0};
            for (U b = 0; b < t3_batches; ++b) put(d, r, a[r].weights + uint64_t(b) * size, stripe);
        }
        std::vector<double> samples;
        for (U rep = 0; rep < reps; ++rep) {
            for (U r : order) put(d, r, a[r].times, std::vector<Word>(2 * groups));
            launch(d, t3k, groups, a);
            double critical = 0;
            for (U r : order) {
                critical = std::max(critical, span(get<Word>(d, r, a[r].times, 2 * groups), groups));
                if (!rep || rep + 1 == reps) {
                    auto out = get<float>(d, r, a[r].output, size_t(groups) * rows * t3_batches);
                    for (U b = 0; b < t3_batches; ++b)
                        check(std::equal(expect.begin(), expect.end(), out.begin() + size_t(b) * expect.size()), "G1 T3 GEMV mismatch");
                }
            }
            if (rep) samples.push_back(critical);
        }
        res.t3_us = median(samples);
    }
}
} // namespace

// Cross-language oracle: tools/repack_t3_to_q2.py oracle-file writes a T3 ring section (decoded by
// fitq_hdr::ring_decode_t3, the device decoder) and a VJ_Q2G64 section (decoded by q2_row, the exact
// replica the silicon run checks bit-for-bit) together with the Python results.
void oracle(const char* path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), {});
    size_t pos = 0;
    auto take = [&](size_t n) { check(pos + n <= raw.size(), "oracle fixture truncated"); pos += n; return raw.data() + pos - n; };
    auto u32 = [&]() { U v; std::memcpy(&v, take(4), 4); return v; };
    check(u32() == 0x524f3354u, "oracle fixture: T3OR magic");
    const U tiles = u32();
    std::vector<U> words(size_t(tiles) * 24);
    std::memcpy(words.data(), take(words.size() * 4), words.size() * 4);
    const uint8_t* want_t3 = take(size_t(tiles) * 256);
    size_t t3_checked = 0;
    for (U t = 0; t < tiles; ++t)
        for (U r = 0; r < 16; ++r) {
            const auto q = fitq_hdr::ring_decode_t3(words.data() + size_t(t) * 24, r);
            const U qs[4] = {q.q0, q.q1, q.q2, q.q3};
            for (U i = 0; i < 16; ++i, ++t3_checked)
                check(uint8_t(qs[i / 4] >> 8 * (i % 4)) == want_t3[size_t(t) * 256 + r * 16 + i], "T3 ring decode mismatch");
        }
    check(u32() == 0x524f3251u, "oracle fixture: Q2OR magic");
    const U blocks = u32();
    float act_scale;
    std::memcpy(&act_scale, take(4), 4);
    const uint8_t* act0 = take(vjq2::act_bytes);
    const std::vector<uint8_t> act(act0, act0 + vjq2::act_bytes);
    const uint8_t* blob = take(size_t(blocks) * vjq2::block_bytes);
    const uint8_t* want = take(size_t(blocks) * vjq2::lanes * 4);
    check(pos == raw.size(), "oracle fixture: trailing bytes");
    for (U b = 0; b < blocks; ++b)
        for (U l = 0; l < vjq2::lanes; ++l) {
            float w;
            std::memcpy(&w, want + (size_t(b) * vjq2::lanes + l) * 4, 4);
            const float got = q2_row(blob + size_t(b) * vjq2::block_bytes, l, act, act_scale);
            check(bits(got) == bits(w), "Q2 oracle mismatch (python vs C++)");
        }
    std::cout << "{\"oracle\":\"pass\",\"t3_weights\":" << t3_checked << ",\"q2_rows\":" << blocks * vjq2::lanes
              << "}\n";
}

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--cpu-test") { cpu_test(); return 0; }
    if (argc == 3 && std::string_view(argv[1]) == "--oracle") { oracle(argv[2]); return 0; }
    check(argc == 3 && (std::string_view(argv[1]) == "--full" || std::string_view(argv[1]) == "--quick"),
          "usage: bench_q2_streamer --cpu-test | (--quick|--full) HSACO_DIR");
    auto env = [](const char* key) { const char* v = std::getenv(key); return std::string_view(v ? v : ""); };
    check(env("VJ_ALLOW_GPU") == "1" && !env("GPUQ_JOB_ID").empty() && env("GPUQ_CARDS") == "0,1,2" &&
          env("GPUQ_EXCLUSIVE") == "1" && env("VJ_ALLOW_SPILLS").empty() && env("VJ_DS41_AQL_CONCURRENT_MOE").empty(),
          "requires an exclusive TP3 lease; no overrides");
    int out = dup(STDOUT_FILENO);
    check(out >= 0 && dup2(STDERR_FILENO, STDOUT_FILENO) >= 0, "stdout redirect");
    Results res;
    bool ok = false;
    auto before = Device::release_refusal_count();
    {
        Device d;
        try { run(d, argv[2], res, std::string_view(argv[1]) == "--full"); ok = true; }
        catch (const std::exception& e) { std::cerr << e.what() << '\n'; }
        d.shutdown();
    }
    ok &= Device::teardown_verified(before) && !Device::retained_buffer_count();
    std::fflush(stdout);
    check(dup2(out, STDOUT_FILENO) >= 0, "stdout restore");
    close(out);
    std::cout << res.json(ok) << '\n';
    return ok ? 0 : 2;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 4; }
