// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU gate for VJ_DS41_IKEY_MXFP4=1 (packed MXFP4 CSA indexer keys, 68 B instead of 512 B per row).
//
//  1. Format: e2m1_dec_lut == e2m1_dec for all 16 codes; the packed writer (ikey_mx4_pack_row, cpu fp4_row mode 2)
//     decodes BIT-EXACTLY to the fp32 E8M0-32 image (fp4_e8m0_row / cpu fp4_row mode 0) on random, realistic
//     (RMS-normed, RoPE'd, outlier-channel) and edge rows (zeros, subnormal, 2^127 overflow, NaN, ties, +-0).
//  2. Device-order arithmetic: the exact lane schedule of vj_ds41_idx_score(_m) and raw_idx_score_select
//     (8 lanes per head, d = lane8 + 8 j, xor-1/2/4 butterfly, 32-slot head sum) reproduced with the shared
//     device helpers ikey_mx4_dot_lane8 / ikey_mx4_dot4_lane8 (the four-head interchange of the raw twin) is
//     bit-identical to the fp32 key path for every row.
//  3. Scores + selection: vj_ds41_cpu_idx_score_mx4 == vj_ds41_cpu_idx_score bit-for-bit; top-512 selections and
//     level-1 candidate masks identical (top-k overlap reported; gate >= 99.9 %, observed 100 %), including a
//     needle-in-a-haystack key over up to 65536 rows.
//  4. Fused raw replay: vj_ds41_raw_idx_score_select_cpu with kSelIkeyMx4 on packed keys == the fp32 run
//     (sel, mask) for cv = 0..20000, flags 0..3, fused fp4 iq on/off.
//  5. Packers / toggle / lowering: mode-2 fp4 row -> vj_ds41_ikey_mx4_write, idx_score -> vj_ds41_idx_score_mx4,
//     raw -> vj_ds41_raw_idx_score_select_mx4 (flags bit 3, dim 128 only), byte-size checks; the 40-layer plan
//     keeps its launch count, writes ikey with mode 2, tags every reader, and never uses the fp32-only fused tail.
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa.hip"
#define VJ_DS41_RAW_IDX_CPU_EMU 1
#include "ops/kernels/vj_ds41_raw_idx_score_select.hip"
#include "core/ds41_verify_idx.hpp"
#include "core/ds41_dispatch_hot.hpp"
#include "core/ds41_verify_tree.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_lower_ds41.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {
using namespace vegajet;
namespace vp = vmplan;
int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

constexpr uint32_t kDim = 128, kHeads = 32, kRow = 68;
uint64_t va(const void* p) { return reinterpret_cast<uint64_t>(p); }
uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) if (bits(a[i]) != bits(b[i])) return false;
    return true;
}

// ---- vector generators ----------------------------------------------------------------------------------------
// Realistic indexer rows: an RMS-normalised 128-d key with log-normal per-channel gains, a few outlier channels,
// and the DS4.1 compressed-layer RoPE (theta 160000, adjacent pairs, tail 64 dims) at position `pos`.
struct Realistic {
    std::vector<float> gain;
    std::vector<int> outliers;
    explicit Realistic(uint32_t seed) : gain(kDim) {
        std::mt19937 rng(seed);
        std::lognormal_distribution<float> ln(0.0f, 0.6f);
        for (auto& g : gain) g = ln(rng);
        for (int i = 0; i < 4; ++i) outliers.push_back(static_cast<int>(rng() % kDim));
    }
    void row(std::mt19937& rng, uint32_t pos, float* out) const {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        double ss = 0.0;
        for (uint32_t d = 0; d < kDim; ++d) { out[d] = nd(rng); ss += double(out[d]) * out[d]; }
        const float rstd = 1.0f / std::sqrt(float(ss / kDim) + 1e-20f);
        for (uint32_t d = 0; d < kDim; ++d) out[d] *= rstd * gain[d];
        for (int o : outliers) out[o] *= 12.0f;
        for (uint32_t i = 0; i < 32u; ++i) {  // tail 64 dims: 32 adjacent pairs
            const double inv = std::pow(160000.0, -2.0 * i / 64.0);
            const double a = double(pos) * inv;
            const float c = float(std::cos(a)), s = float(std::sin(a));
            float& x0 = out[64 + 2 * i];
            float& x1 = out[64 + 2 * i + 1];
            const float y0 = x0 * c - x1 * s, y1 = x0 * s + x1 * c;
            x0 = y0; x1 = y1;
        }
    }
};

// fp32 key image (the default path) and packed image of the same pre-quantisation rows.
struct Keys { std::vector<float> f32; std::vector<uint8_t> mx4; uint32_t n = 0; };
Keys quantise(const std::vector<float>& raw, uint32_t n) {
    Keys k;
    k.n = n;
    k.f32.assign(size_t(n) * kDim, -1.0f);
    k.mx4.assign(size_t(n) * kRow, 0xEE);
    vj_ds41_cpu_fp4_row(raw.data(), k.f32.data(), n, kDim, 0u, 0u);
    vj_ds41_cpu_fp4_row(raw.data(), k.mx4.data(), n, kDim, 2u, 0u);
    return k;
}

// ---- 1. format ------------------------------------------------------------------------------------------------
void test_format() {
    for (uint32_t c = 0; c < 16u; ++c) CHECK(bits(vj_csa::e2m1_dec_lut(c)) == bits(vj_csa::e2m1_dec(c)));
    CHECK(vj_csa::ikey_mx4_row_bytes(128) == 68u && vmds41::ikey_mx4_row_bytes(128) == 68u);
    CHECK(vmds41::ikey_row_bytes(128, vmds41::kIkeyFmtF32) == 512u && vmds41::ikey_row_bytes(128, vmds41::kIkeyFmtMx4) == 68u);
    // 17 D / 32 bytes: dword-aligned only for D % 128 == 0 (the packers reject other widths).
    CHECK((vj_csa::ikey_mx4_row_bytes(128) & 3u) == 0u && (vj_csa::ikey_mx4_row_bytes(256) & 3u) == 0u &&
          (vj_csa::ikey_mx4_row_bytes(64) & 3u) != 0u);

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<std::vector<float>> rows;
    for (int i = 0; i < 2000; ++i) {  // random, wide dynamic range
        std::vector<float> r(kDim);
        const float sc = std::ldexp(1.0f, int(rng() % 80) - 40);
        for (auto& v : r) v = nd(rng) * sc;
        rows.push_back(r);
    }
    Realistic real(11);
    for (int i = 0; i < 2000; ++i) { std::vector<float> r(kDim); real.row(rng, uint32_t(i * 4 + 3), r.data()); rows.push_back(r); }
    // Edge rows.
    const float tiny = std::ldexp(1.0f, -140), huge = std::ldexp(1.0f, 127) * 1.9f;
    const float inf = std::numeric_limits<float>::infinity(), qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> z(kDim, 0.0f), nz(kDim, -0.0f), sub(kDim, tiny), big(kDim, huge), mix(kDim), ties(kDim), special(kDim);
    for (uint32_t d = 0; d < kDim; ++d) {
        mix[d] = (d & 1u) ? -huge : tiny * float(d);
        static const float tv[] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f, 6.0f, -0.25f, -0.75f, -2.5f, -5.0f};
        ties[d] = tv[d % 12] * ((d / 32u) % 2 ? 4.0f : 1.0f);
        special[d] = d == 3 ? qnan : d == 40 ? inf : d == 77 ? -inf : nd(rng);
    }
    for (auto* r : {&z, &nz, &sub, &big, &mix, &ties, &special}) rows.push_back(*r);

    size_t elems = 0, mismatches = 0;
    for (const auto& r : rows) {
        std::vector<float> ref(kDim);
        vj_csa::fp4_e8m0_row(r.data(), ref.data(), kDim);
        uint8_t packed[kRow];
        std::memset(packed, 0xCD, sizeof packed);
        vj_csa::ikey_mx4_pack_row(r.data(), packed, kDim);
        for (uint32_t d = 0; d < kDim; ++d) {
            ++elems;
            const float got = vj_csa::decode_ikey_mx4_elem(packed, d, kDim);
            if (bits(got) != bits(ref[d]) && !(std::isnan(got) && std::isnan(ref[d]))) ++mismatches;
        }
        // cpu fp4_row mode 2 with a padded stride writes the same bytes and leaves the pad untouched.
        uint8_t strided[2 * 80];
        std::memset(strided, 0x5A, sizeof strided);
        std::vector<float> two(r);
        two.insert(two.end(), r.begin(), r.end());
        vj_ds41_cpu_fp4_row(two.data(), strided, 2u, kDim, 2u, 80u);
        CHECK(std::memcmp(strided, packed, kRow) == 0 && std::memcmp(strided + 80, packed, kRow) == 0);
        CHECK(strided[kRow] == 0x5A && strided[79] == 0x5A);
    }
    CHECK(mismatches == 0);
    std::printf("format: %zu rows, %zu elements, %zu bit mismatches (decode(MXFP4) vs fp32 E8M0-32 image)\n",
                rows.size(), elems, mismatches);
}

// ---- 2. device lane-order arithmetic ---------------------------------------------------------------------------
// The device per-head dot: 8 lanes, lane8 partial over d = lane8 + 8 j, then the shfl_xor 1/2/4 butterfly. Every
// lane ends with the same value only up to the butterfly's evaluation order; lane 0's value is what is consumed.
float butterfly_lane0(float p[8]) {
    float a[8];
    for (int i = 0; i < 8; ++i) a[i] = p[i];
    for (int off : {1, 2, 4}) {
        float b[8];
        for (int i = 0; i < 8; ++i) b[i] = a[i] + a[i ^ off];
        for (int i = 0; i < 8; ++i) a[i] = b[i];
    }
    return a[0];
}
// Score of one row with the device schedule. mode 0: fp32 keys (vj_ds41_idx_score / raw fp32 loops);
// 1: idx_score_mx4 (ikey_mx4_dot_lane8); 2: raw _mx4 twin (four-head interchange ikey_mx4_dot4_lane8).
float device_score(const float* iq, const float* iw, const float* kf32, const uint8_t* kmx4, uint32_t heads, int mode) {
    float hs[32] = {};
    uint32_t words[kRow / 4];
    if (kmx4) std::memcpy(words, kmx4, kRow);
    float dot4[32][8] = {};
    if (mode == 2) {
        for (uint32_t hl = 0; hl < 8; ++hl)
            for (uint32_t lane8 = 0; lane8 < 8; ++lane8) {
                float d4[4] = {0, 0, 0, 0};
                vj_csa::ikey_mx4_dot4_lane8<kDim>(iq + size_t(hl) * kDim, words, lane8, hl, heads, d4);
                for (uint32_t g = 0; g < 4; ++g) dot4[8 * g + hl][lane8] = d4[g];
            }
    }
    for (uint32_t h = 0; h < 32; ++h) {
        float p[8] = {};
        if (h < heads) {
            for (uint32_t lane8 = 0; lane8 < 8; ++lane8) {
                const float* q = iq + size_t(h) * kDim;
                if (mode == 0) {
                    float dot = 0.0f;
                    for (uint32_t d = lane8; d < kDim; d += 8u) dot += q[d] * kf32[d];
                    p[lane8] = dot;
                } else if (mode == 1) {
                    p[lane8] = vj_csa::ikey_mx4_dot_lane8(q, words, lane8, kDim);
                } else {
                    p[lane8] = dot4[h][lane8];
                }
            }
        }
        const float dot = butterfly_lane0(p);
        float my = 0.0f;
        if (h < heads) my += (dot > 0.0f ? dot : 0.0f) * iw[h];
        hs[h] = my;
    }
    float s = 0.0f;
    for (int h = 0; h < 32; ++h) s += hs[h];
    return s * (1.0f / std::sqrt(float(kDim) * float(heads)));
}

// Exercise the real scalar packers and tree packet builder at the end of a 1 Mi-token cache.
// Two interleaved chains (odd/even physical rows) complete different keys at the same logical position.
void test_tree() {
    using namespace vmengine;
    CHECK(ds41tree::prose_tree_on() && vp::ds41_toggles_from_env().ikey_mx4);
    constexpr uint32_t M = 12, ratio = 4, n = (1u << 20) / ratio, pitch = 80;
    constexpr uint32_t pos = (1u << 20) - 14;  // completions at depths 1 and 5
    uint64_t anc = vjds41tree::kWide;
    for (uint32_t m = 3; m < M; ++m)
        for (int j = int(m) - 2; j > 0; j -= 2) anc |= 1ull << (vjds41tree::offset(m) + j - 1);
    MockBackend be(1, 1ull << 26, [](const auto&) { return 0; });
    RankState s{};
    auto& tr = s.ds41_tree;
    tr.ready = true;
    s.batch_M = tr.rows = M;
    CHECK(be.kernel(0, vjds41tree::kMx4WriteSymbol, &tr.k_mx4_write, nullptr));
    CHECK(be.kernel(0, vjds41tree::kMx4ScoreSymbol, &tr.k_mx4_score, nullptr));
    std::vector<uint8_t> live(n * kRow, 0), tree(M * pitch, 0xee);
    tr.by_live[va(live.data())] = 0;
    tr.commits.push_back({va(live.data()), va(tree.data()), 1, ratio, kRow, kRow, pitch, {}});
    vp::TokenPlan plan{};
    plan.launches.resize(2);
    plan.launches[0].tag = vmds41::kTagCsaFp4;
    plan.launches[1].tag = vmds41::kTagCsaScore;
    s.standalone_args = std::make_shared<std::vector<std::vector<uint8_t>>>();
    const auto add = [&](const vmling::Dispatch& d) {
        RankState::StandaloneDispatch sd{};
        sd.launch = s.standalone.size(); sd.symbol = d.symbol; sd.grid_x = d.grid_x;
        sd.wg_x = d.wg_x; sd.kernarg_bytes = d.args.size();
        s.standalone.push_back(sd);
        s.standalone_args->push_back(d.args);
    };
    vmling::Dispatch d;
    std::string why;
    uint32_t off = 0;
    vmds41::Fp4RowIn f{};
    f.src = 0x10000; f.dst = va(live.data()); f.src_bytes = kDim * 4; f.dst_bytes = kRow;
    f.rows = 1; f.dim = kDim; f.mode = 2;
    CHECK(vmds41::pack_fp4_row(f, &d, &off, &why));
    add(d);
    s.pos_patches.push_back({0, off, 3, ratio, f.dst, kRow});
    vmds41::IdxScoreIn q{};
    q.iq = 0x100000; q.iw = 0x200000; q.score = 0x300000; q.ikey = f.dst;
    q.n_max = n; q.ikey_bytes = live.size(); q.score_bytes = n * 4; q.ikey_fmt = vmds41::kIkeyFmtMx4;
    CHECK(vmds41::pack_idx_score(q, &d, &off, &why));
    add(d);
    s.pos_patches.push_back({1, off, 1, ratio});
    s.ds41_tok_state = {{f.src, {0, 512}}, {q.iq, {0, 16384}}, {q.iw, {0, 128}}, {q.score, {0, n * 4}}};
    for (const auto& pair : s.ds41_tok_state) s.ds41_tok_state_va[pair.first] = pair.first;
    BatchDispatch batch[2];
    vjidx::TreeIdxArgs a[2]{};
    for (unsigned i = 0; i < 2; ++i) {
        const bool ok = ds41hot::ds41_tree_idx_step(plan, s, i, i, M, pos, anc, batch[i]);
        CHECK(ok);
        if (!ok) return;
        CHECK(batch[i].kernel_object == (i ? tr.k_mx4_score : tr.k_mx4_write));
        uint32_t visible = 1;
        for (uint32_t m = 0; m < M; ++m)
            visible = std::max(visible, (pos + vjds41tree::depth(anc, m) + 1u) / ratio);
        CHECK(batch[i].grid_y == M && batch[i].grid_x == (i ? visible : 1u) * 256 && batch[i].kernarg_bytes == sizeof(a[i]));
        std::memcpy(&a[i], batch[i].kernarg, sizeof(a[i]));
        CHECK(a[i].anc == anc && a[i].tree == va(tree.data()) && a[i].tree_stride == pitch && a[i].rows.pos0 == pos);
    }
    CHECK(a[0].rows.stride[1] == kRow && a[1].rows.stride[3] == n * 4);
    // Replaying the first exact grid at the bucket end would miss completed groups.
    const auto key_at = [&](uint32_t p) {
        Ds41VerifyTemplateCache::Key key{};
        key.M = M;
        key.tree_anc = anc;
        ds41hot::ds41_bind_template_rank(key, s, p, 2, false);
        return key;
    };
    constexpr uint32_t first = 1295, bucket_end = 1535;
    const auto key = key_at(first);
    CHECK(key == key_at(bucket_end) && !(key == key_at(bucket_end + 1)));
    BatchDispatch cold{}, cached{}, end{};
    CHECK(ds41hot::ds41_tree_idx_step(plan, s, 1, 1, M, first, anc, cold));
    CHECK(ds41hot::ds41_tree_idx_step(plan, s, 1, 1, M, first, anc, cached, key.score_end - first));
    CHECK(ds41hot::ds41_tree_idx_step(plan, s, 1, 1, M, bucket_end, anc, end));
    CHECK(cold.grid_x < end.grid_x && cached.grid_x == end.grid_x);
    std::mt19937 rng(44);
    std::normal_distribution<float> nd;
    std::vector<float> raw(M * kDim), iq(kHeads * kDim), iw(kHeads, 1.f);
    for (auto& x : raw) x = nd(rng);
    for (auto& x : iq) x = nd(rng);
    auto keys = quantise(raw, M);
    const uint32_t last = (pos + 1) / ratio - 1;
    std::memcpy(live.data() + last * kRow, keys.mx4.data(), kRow);
    for (unsigned m : {1u, 2u, 9u, 10u}) std::memcpy(tree.data() + m * pitch, keys.mx4.data() + m * kRow, kRow);
    for (unsigned m = 0; m < M; ++m) {
        const unsigned depth = (m + 1) / 2;
        CHECK(vjds41tree::depth(anc, m) == depth);
        for (unsigned t = last; t < (pos + depth + 1) / ratio; ++t) {
            const unsigned row = t == last ? 0 : (t == last + 1 ? 1 : 9) + (m % 2 == 0);
            const auto* key = reinterpret_cast<const uint8_t*>(vjds41tree::mx4_key(a[1], m, t));
            const float ref = device_score(iq.data(), iw.data(), keys.f32.data() + row * kDim, nullptr, kHeads, 0);
            CHECK(bits(ref) == bits(device_score(iq.data(), iw.data(), nullptr, key, kHeads, 1)));
        }
    }
    const auto score = [&] { return device_score(iq.data(), iw.data(), nullptr,
        reinterpret_cast<const uint8_t*>(vjds41tree::mx4_key(a[1], 11, last + 1)), kHeads, 1); };
    const float before = score();
    tree[pitch + 64] ^= 1;  // corrupt the ancestor's first scale
    CHECK(bits(before) != bits(score()));
    tr.commits[0].live_stride = 512;
    for (unsigned i = 0; i < 2; ++i) CHECK(!ds41hot::ds41_tree_idx_step(plan, s, i, i, M, pos, anc, batch[i]));
}

void test_device_order() {
    std::mt19937 rng(21);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Realistic real(5);
    size_t rows_checked = 0, bad1 = 0, bad2 = 0;
    for (uint32_t heads : {32u, 20u, 8u, 1u}) {
        const uint32_t n = 3000;
        std::vector<float> raw(size_t(n) * kDim);
        for (uint32_t t = 0; t < n; ++t) {
            if (t % 2) real.row(rng, t * 4 + 3, raw.data() + size_t(t) * kDim);
            else for (uint32_t d = 0; d < kDim; ++d) raw[size_t(t) * kDim + d] = nd(rng) * std::ldexp(1.0f, int(rng() % 30) - 15);
        }
        const Keys k = quantise(raw, n);
        std::vector<float> iq_raw(size_t(kHeads) * kDim), iq(size_t(kHeads) * kDim), iw(kHeads);
        for (uint32_t h = 0; h < kHeads; ++h) real.row(rng, 4 * n, iq_raw.data() + size_t(h) * kDim);
        vj_ds41_cpu_fp4_row(iq_raw.data(), iq.data(), kHeads, kDim, 0u, 0u);  // the fp4 query image
        for (auto& v : iw) v = nd(rng) * 0.2f;
        for (uint32_t t = 0; t < n; ++t) {
            const float ref = device_score(iq.data(), iw.data(), k.f32.data() + size_t(t) * kDim, nullptr, heads, 0);
            const float s1 = device_score(iq.data(), iw.data(), nullptr, k.mx4.data() + size_t(t) * kRow, heads, 1);
            const float s2 = device_score(iq.data(), iw.data(), nullptr, k.mx4.data() + size_t(t) * kRow, heads, 2);
            ++rows_checked;
            if (bits(s1) != bits(ref)) ++bad1;
            if (bits(s2) != bits(ref)) ++bad2;
        }
    }
    CHECK(bad1 == 0 && bad2 == 0);
    std::printf("device order: %zu rows x {32,20,8,1} heads: idx_score_mx4 %zu / raw_mx4 four-head %zu bit mismatches\n",
                rows_checked, bad1, bad2);
}

// ---- 3. scores + top-512 selection on random / realistic / needle vectors ------------------------------------------
double overlap(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    std::set<int32_t> sa, sb;
    for (int32_t v : a) if (v >= 0) sa.insert(v);
    for (int32_t v : b) if (v >= 0) sb.insert(v);
    if (sa.empty() && sb.empty()) return 1.0;
    size_t inter = 0;
    for (int32_t v : sa) inter += sb.count(v);
    return double(inter) / double(std::max(sa.size(), sb.size()));
}

void test_selection() {
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Realistic real(3);
    double worst = 1.0;
    int cases = 0;
    for (uint32_t n : {600u, 4096u, 16384u, 65536u}) {
        for (int kind = 0; kind < 3; ++kind) {  // 0 random, 1 realistic, 2 realistic + needle
            std::vector<float> raw(size_t(n) * kDim);
            for (uint32_t t = 0; t < n; ++t) {
                float* r = raw.data() + size_t(t) * kDim;
                if (kind == 0) for (uint32_t d = 0; d < kDim; ++d) r[d] = nd(rng);
                else real.row(rng, t * 4 + 3, r);
            }
            std::vector<float> iq_raw(size_t(kHeads) * kDim), iq(size_t(kHeads) * kDim), iw(kHeads);
            for (uint32_t h = 0; h < kHeads; ++h) {
                float* q = iq_raw.data() + size_t(h) * kDim;
                if (kind == 0) for (uint32_t d = 0; d < kDim; ++d) q[d] = nd(rng);
                else real.row(rng, 4 * n, q);
            }
            for (auto& v : iw) v = std::fabs(nd(rng)) * 0.3f;
            uint32_t needle = n / 3u + 7u;
            if (kind == 2)  // plant a key aligned with the mean query direction (NIAH)
                for (uint32_t d = 0; d < kDim; ++d) {
                    float m = 0.0f;
                    for (uint32_t h = 0; h < kHeads; ++h) m += iq_raw[size_t(h) * kDim + d];
                    raw[size_t(needle) * kDim + d] = m * 0.5f;
                }
            vj_ds41_cpu_fp4_row(iq_raw.data(), iq.data(), kHeads, kDim, 0u, 0u);
            const Keys k = quantise(raw, n);
            std::vector<float> s_f32(n), s_mx4(n, -5.0f);
            vj_ds41_cpu_idx_score(iq.data(), k.f32.data(), iw.data(), s_f32.data(), n, kHeads, kDim);
            vj_ds41_cpu_idx_score_mx4(iq.data(), k.mx4.data(), iw.data(), s_mx4.data(), n, kHeads, kDim);
            CHECK(same_bits(s_f32, s_mx4));
            for (uint32_t flags : {0u, 1u, 3u}) {
                std::vector<int32_t> sel_a(512, -9), sel_b(512, -8);
                std::vector<uint8_t> m_a(n, 0), m_b(n, 0);
                vj_ds41_cpu_idx_select(s_f32.data(), sel_a.data(), m_a.data(), n, flags, 8u, 2048u);
                vj_ds41_cpu_idx_select(s_mx4.data(), sel_b.data(), m_b.data(), n, flags, 8u, 2048u);
                CHECK(sel_a == sel_b && m_a == m_b);
                const double ov = overlap(sel_a, sel_b);
                worst = std::min(worst, ov);
                ++cases;
                if (kind == 2 && flags == 0) {
                    CHECK(std::find(sel_a.begin(), sel_a.end(), int32_t(needle)) != sel_a.end());
                    CHECK(std::find(sel_b.begin(), sel_b.end(), int32_t(needle)) != sel_b.end());
                }
            }
        }
    }
    CHECK(worst >= 0.999);
    std::printf("selection: %d cases (n 600..65536, random / realistic / needle, flags 0/1/3): "
                "scores bit-identical, worst top-512 overlap %.4f%%\n", cases, worst * 100.0);
}

// ---- 4. fused raw replay ----------------------------------------------------------------------------------------
void test_raw_fused() {
    int cases = 0;
    for (uint32_t cv : {0u, 1u, 20u, 128u, 512u, 513u, 1024u, 4096u, 20000u}) {
        for (uint32_t flags : {0u, 1u, 2u, 3u}) {
            for (bool fuse : {false, true}) {
                std::mt19937 rng(cv * 31u + flags * 7u + (fuse ? 1u : 0u));
                std::normal_distribution<float> nd(0.0f, 1.0f);
                Realistic real(cv + 1u);
                const uint32_t n_max = std::max(cv, 512u);
                std::vector<float> raw(size_t(n_max) * kDim);
                for (uint32_t t = 0; t < n_max; ++t) real.row(rng, t * 2 + 1, raw.data() + size_t(t) * kDim);
                if (n_max >= 8) for (uint32_t d = 0; d < kDim; ++d) { raw[2 * kDim + d] = raw[d]; raw[5 * kDim + d] = 0.0f; }
                const Keys k = quantise(raw, n_max);
                std::vector<float> iq_raw(size_t(kHeads) * kDim), iq_pre(size_t(kHeads) * kDim), iw(kHeads);
                for (auto& v : iq_raw) v = nd(rng);
                vj_ds41_cpu_fp4_row(iq_raw.data(), iq_pre.data(), kHeads, kDim, 0u, 0u);
                for (auto& v : iw) v = nd(rng);
                std::vector<uint8_t> mask0(n_max);
                for (auto& m : mask0) m = (rng() % 100u < 55u) ? 1u : 0u;
                struct Out { std::vector<int32_t> sel; std::vector<uint8_t> mask; };
                const auto run = [&](bool mx4) {
                    Out o{std::vector<int32_t>(512, -99), mask0};
                    std::vector<float> iq = fuse ? std::vector<float>(iq_pre.size(), 555.0f) : iq_pre;
                    std::vector<float> score(n_max, 999.0f);
                    vjrawidx::Args a{};
                    a.iq = va(iq.data());
                    a.ikey = mx4 ? va(k.mx4.data()) : va(k.f32.data());
                    a.iw = va(iw.data()); a.score = va(score.data()); a.sel = va(o.sel.data());
                    a.cand_mask = va(o.mask.data()); a.iq_raw = fuse ? va(iq_raw.data()) : 0ull;
                    a.n = cv; a.heads = kHeads; a.dim = kDim;
                    a.flags = flags | (fuse ? vjrawidx::kSelFuseFp4 : 0u) | (mx4 ? vjrawidx::kSelIkeyMx4 : 0u);
                    a.block_size = 8; a.topk_blocks = 2048;
                    vj_ds41_raw_idx_score_select_cpu(a);
                    return o;
                };
                const Out f = run(false), m = run(true);
                CHECK(f.sel == m.sel && f.mask == m.mask);
                ++cases;
            }
        }
    }
    // dim != 128 is rejected by the twin (no partial writes).
    {
        std::vector<int32_t> sel(512, -3);
        std::vector<float> iq(32 * 64, 1.0f), iw(32, 1.0f), score(4096, 0.0f);
        std::vector<uint8_t> keys(4096 * 36, 0);
        vjrawidx::Args a{};
        a.iq = va(iq.data()); a.ikey = va(keys.data()); a.iw = va(iw.data()); a.score = va(score.data());
        a.sel = va(sel.data()); a.n = 1000; a.heads = 32; a.dim = 64; a.flags = vjrawidx::kSelIkeyMx4;
        vj_ds41_raw_idx_score_select_cpu(a);
        CHECK(sel[0] == -3);
    }
    std::printf("raw fused replay: %d cases (cv 0..20000, flags 0..3, fused fp4 on/off): sel + mask identical\n", cases);
}

// ---- 5. packers / verify symbols / toggle / lowering -----------------------------------------------------------
void test_packers() {
    vmling::Dispatch d;
    uint32_t off = 0;
    std::string why;
    // fp4 row mode 2 (ikey writer)
    vmds41::Fp4RowIn f{};
    f.src = 1; f.dst = 2; f.src_bytes = kDim * 4; f.dst_bytes = kRow; f.rows = 1; f.dim = kDim; f.mode = 2; f.dst_stride = 0;
    CHECK(vmds41::pack_fp4_row(f, &d, &off, &why));
    CHECK(d.symbol == "vj_ds41_ikey_mx4_write" && d.object == "vj_ds41_ikey_mx4.hsaco" && d.wg_x == 256u && d.grid_x == 256u);
    CHECK(d.args.size() == 32u && off == 8u);
    uint32_t tail[4];
    std::memcpy(tail, d.args.data() + 16, 16);
    CHECK(tail[0] == 1u && tail[1] == kDim && tail[2] == 2u && tail[3] == 0u);
    auto bf = f; bf.dst_bytes = kRow - 1; CHECK(!vmds41::pack_fp4_row(bf, &d, &off, &why));
    bf = f; bf.dim = 100; CHECK(!vmds41::pack_fp4_row(bf, &d, &off, &why));
    bf = f; bf.dim = 64; bf.src_bytes = 256; CHECK(!vmds41::pack_fp4_row(bf, &d, &off, &why));  // 34 B rows
    bf = f; bf.dst_stride = 64; CHECK(!vmds41::pack_fp4_row(bf, &d, &off, &why));
    bf = f; bf.mode = 3; CHECK(!vmds41::pack_fp4_row(bf, &d, &off, &why));
    bf = f; bf.mode = 0; bf.dst_bytes = kDim * 4; CHECK(vmds41::pack_fp4_row(bf, &d, &off, &why));
    CHECK(d.symbol != "vj_ds41_ikey_mx4_write");  // default writer untouched

    // idx score
    vmds41::IdxScoreIn s{};
    s.iq = 1; s.ikey = 2; s.iw = 3; s.score = 4; s.n_max = 1000; s.heads = 32; s.dim = kDim; s.score_bytes = 4000;
    s.ikey_bytes = 1000ull * kRow; s.ikey_fmt = vmds41::kIkeyFmtMx4;
    CHECK(vmds41::pack_idx_score(s, &d, &off, &why));
    CHECK(d.symbol == "vj_ds41_idx_score_mx4" && d.object == "vj_ds41_ikey_mx4.hsaco" && d.args.size() == 44u && off == 32u);
    auto bs = s; bs.ikey_bytes -= 1; CHECK(!vmds41::pack_idx_score(bs, &d, &off, &why));
    bs = s; bs.dim = 96; CHECK(!vmds41::pack_idx_score(bs, &d, &off, &why));
    bs = s; bs.ikey_fmt = vmds41::kIkeyFmtF32; CHECK(!vmds41::pack_idx_score(bs, &d, &off, &why));  // fp32 needs 512 B rows
    bs.ikey_bytes = 1000ull * 512; CHECK(vmds41::pack_idx_score(bs, &d, &off, &why) && d.symbol == "vj_ds41_idx_score");

    // raw fused
    vmds41::RawIdxScoreSelectIn r{};
    r.iq = 1; r.ikey = 2; r.iw = 3; r.score = 4; r.sel = 5; r.cand_mask = 6; r.iq_raw = 7;
    r.iq_bytes = 32ull * 128 * 4; r.ikey_bytes = 512ull * kRow; r.score_bytes = 512ull * 4; r.sel_bytes = 512ull * 4;
    r.n_max = 512; r.heads = 32; r.dim = 128; r.flags = 1; r.fuse_fp4 = true; r.ikey_fmt = vmds41::kIkeyFmtMx4;
    CHECK(vmds41::pack_raw_idx_score_select(r, &d, &off, &why));
    CHECK(d.symbol == "vj_ds41_raw_idx_score_select_mx4" && d.object == "vj_ds41_raw_idx_score_select_mx4.hsaco");
    vjrawidx::Args packed{};
    std::memcpy(&packed, d.args.data(), sizeof packed);
    CHECK(d.args.size() == 80u && off == 56u && packed.flags == (1u | 4u | 8u) && packed.dim == 128u);
    auto br = r; br.ikey_bytes -= 1; CHECK(!vmds41::pack_raw_idx_score_select(br, &d, &off, &why));
    br = r; br.dim = 64; br.iq_bytes = 32ull * 64 * 4; CHECK(!vmds41::pack_raw_idx_score_select(br, &d, &off, &why));
    br = r; br.flags = 8; CHECK(!vmds41::pack_raw_idx_score_select(br, &d, &off, &why));  // bit 3 is engine-owned

    // batched verify / prefill symbol tables
    CHECK(vjidx::classify("vj_ds41_ikey_mx4_write") == vjidx::Fp4 && vjidx::classify("vj_ds41_idx_score_mx4") == vjidx::Score);
    CHECK(vjidx::ikey_mx4("vj_ds41_idx_score_mx4") && !vjidx::ikey_mx4("vj_ds41_idx_score"));
    CHECK(std::string(vjidx::batched_symbol(vjidx::Score, false, true)) == "vj_ds41_idx_score_mx4_m");
    CHECK(std::string(vjidx::batched_symbol(vjidx::Fp4, true, true)) == "vj_ds41_ikey_mx4_write_m12");
    CHECK(std::string(vjidx::batched_symbol(vjidx::Select, false, true)) == "vj_ds41_idx_select_fast_m");
    CHECK(std::string(vjidx::batched_symbol(vjidx::Score, true, false)) == "vj_ds41_idx_score_m12");

    // toggle
    const char* old = std::getenv("VJ_DS41_IKEY_MXFP4");
    const std::string sold = old ? old : "";
    ::unsetenv("VJ_DS41_IKEY_MXFP4");
    CHECK(!vp::ds41_toggles_from_env().ikey_mx4);
    ::setenv("VJ_DS41_IKEY_MXFP4", "1", 1);
    CHECK(vp::ds41_toggles_from_env().ikey_mx4);
    ::setenv("VJ_DS41_IKEY_MXFP4", "0", 1);
    CHECK(!vp::ds41_toggles_from_env().ikey_mx4);
    if (old) ::setenv("VJ_DS41_IKEY_MXFP4", sold.c_str(), 1); else ::unsetenv("VJ_DS41_IKEY_MXFP4");
}

vp::Ds41Spec plan_spec(bool raw_fuse, bool mx4, bool tail) {
    vp::Ds41Spec s;
    s.cfg.n_layers = 40; s.cfg.norm_eps = 1e-20f;
    s.hidden = 5120; s.heads = 64; s.head_dim = 512; s.rope = 64;
    s.q_lora = 1280; s.o_lora = 1024; s.o_groups = 8; s.window = 128;
    s.idx_heads = 32; s.idx_dim = 128; s.idx_topk = 512;
    s.hc = 4; s.hc_iters = 20; s.hc_eps = 1e-6f;
    s.top_k = 6; s.n_experts = 384; s.vocab = 129280;
    s.norm_topk_prob = true; s.swiglu_limit = 10.0f; s.route_scale = 1.5f;
    s.engram_cols = 24; s.engram_head_dim = 256;
    s.cand_block_size = 8; s.cand_topk_blocks = 2048; s.candidate_source = 2;
    s.cfg.kv_source_layers = {2, 10, 20, 30};
    s.cfg.index_source_layers = {2, 6, 10, 15, 20, 25, 30, 35};
    for (int id = 0; id < 40; ++id) {
        vp::Ds41LayerSpec l;
        l.id = id;
        l.ratio = id < 2 ? 0 : id < 20 ? 2 : 16;
        l.kv_source = ::ds41::guards::contains(s.cfg.kv_source_layers, id);
        l.index_source = ::ds41::guards::contains(s.cfg.index_source_layers, id);
        l.engram = id == 1 || id == 14;
        if (l.kv_source) {
            l.t["attn_comp_kv.weight"] = {};
            l.t["attn_comp_gate.weight"] = {};
            l.t["indexer.attn_k.weight"] = {};
        }
        if (l.engram) {
            auto& w = l.t["engram_kv.weight"];
            w.rows = 5ull * s.hidden; w.cols = uint64_t(s.engram_cols) * s.engram_head_dim;
            w.dtype = "F8_E4M3";
        }
        s.layers.push_back(l);
        s.selection_backbone.push_back(id);
    }
    auto& t = s.toggles;
    t.hc_fused = t.woa_tp3 = t.trunk_gemv = t.fuse_qkv = t.rms_quant = true;
    t.fuse_rope_ring = t.k7_moe = t.k7_fuse_q = t.k7_hc_post = t.router_fused = true;
    t.fast_head = true;
    t.zero_vm_blocks = true;
    t.raw_idx_fuse = raw_fuse;
    t.ikey_mx4 = mx4;
    t.tail_fuse = tail;
    return s;
}

void test_lowering() {
    for (bool raw_fuse : {false, true}) {
        const auto p0 = vp::lower_ds41(plan_spec(raw_fuse, false, false), vp::Ds41Recipe::DTrunkW4, 3);
        const auto p1 = vp::lower_ds41(plan_spec(raw_fuse, true, false), vp::Ds41Recipe::DTrunkW4, 3);
        CHECK(p0.complete() && p1.complete());
        CHECK(p0.launches.size() == p1.launches.size());  // zero extra launches
        int ikey_writers = 0, readers = 0;
        for (size_t i = 0; i < p0.launches.size() && i < p1.launches.size(); ++i) {
            const auto& a = p0.launches[i];
            const auto& b = p1.launches[i];
            CHECK(a.tag == b.tag);
            CHECK(!a.attrs.count("ikey_fmt"));  // default plan carries no new attr
            if (b.tag == vmds41::kTagCsaFp4 && b.attrs.at("dst") == 1.0) {
                CHECK(a.attrs.at("mode") == 0.0 && b.attrs.at("mode") == 2.0);
                ++ikey_writers;
            } else if (b.tag == vmds41::kTagCsaScore || b.tag == vmds41::kTagCsaScoreSelect) {
                CHECK(b.attrs.count("ikey_fmt") && b.attrs.at("ikey_fmt") == 1.0);
                ++readers;
            } else {
                CHECK(a.attrs == b.attrs);  // everything else is byte-identical
            }
        }
        CHECK(ikey_writers == 4 && readers == 8);  // 4 kv-source layers write keys, 8 index layers read them
    }
    // The fp32-only fused index tail is never selected with MXFP4 keys.
    const auto pt = vp::lower_ds41(plan_spec(false, true, true), vp::Ds41Recipe::DTrunkW4, 3);
    for (const auto& l : pt.launches) CHECK(l.tag != vmds41::kTagCsaIndexTail && l.tag != "kv_comp_fused");
    std::printf("lowering: 40-layer plan, raw-fuse off/on: identical launch count, 4 mode-2 ikey writers, 8 tagged readers\n");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--tree")) {
        test_tree();
        return fails ? 1 : 0;
    }
    test_format();
    test_device_order();
    test_selection();
    test_raw_fused();
    test_packers();
    test_lowering();
    const double gib = 1073741824.0;
    std::printf("ikey bytes/row: fp32 %u B -> MXFP4 %u B (x%.3f smaller); per 1M ctx positions at ratio 4: %.4f -> %.4f GiB\n",
                kDim * 4, kRow, double(kDim * 4) / kRow, (1048576.0 / 4) * kDim * 4 / gib, (1048576.0 / 4) * kRow / gib);
    std::printf(fails ? "test_ds41_ikey_mx4_cpu FAIL (%d)\n" : "test_ds41_ikey_mx4_cpu PASS\n", fails);
    return fails ? 1 : 0;
}
