// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU evidence for VJ_DS41_DENSE_TRUNK_FUSED=1:
//  A. Dense W4A8 fused staged replay (dense_stage_issue/commit + dense_consume3) is
//     bit-identical to the dense_v3 reference for all valid rows/tokens; a weight
//     corruption control changes the result.
//  B. Host peephole: dense+rms and WoA+quant rewrites across 3 ranks, ABI fields,
//     counter/relocation/disjointness, consumer re-pointing at offset 0 and 128,
//     patch/cut remap, idempotence, flag-off, missing-symbol and cross-rank refusal.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#define VJ_DS41_RMS_QUANT_CPU_EMU 1
#include "ops/kernels/vj_ds41_verify_dense_trunk_fused.hip"
#include "core/ds41_verify_dense_trunk_fused.hpp"

namespace d = vjdensev3;
namespace tb = vjds41trunk_b;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)
template <class T> uint64_t va(std::vector<T>& v) { return reinterpret_cast<uint64_t>(v.data()); }

// ------------------------------------------------------------------ A: dense replay
static bool dense_case(uint32_t rows_a, uint32_t rows_b, uint32_t cols, bool corrupt) {
    constexpr uint32_t M = 12;
    const uint32_t blocks = cols / 32u, ystride = 37;
    std::mt19937 rng(0x906 + rows_a + rows_b + cols + corrupt);
    std::vector<uint32_t> wa(rows_a * cols / 4u), wb(rows_b * cols / 4u);
    for (auto& v : wa) v = rng();
    for (auto& v : wb) v = rng();
    std::vector<uint16_t> wsa(rows_a * blocks), wsb(rows_b * blocks);
    for (auto& v : wsa) v = uint16_t(0x2000 + rng() % 0x2000);
    for (auto& v : wsb) v = uint16_t(0x2000 + rng() % 0x2000);
    std::vector<uint8_t> x(M * cols);
    for (auto& v : x) v = uint8_t(rng());
    std::vector<float> xs(M * blocks);
    for (auto& v : xs) v = (1 + rng() % 1000) / 4096.f;
    std::vector<float> ref_a(M * ystride, -9.f), got_a(M * ystride, 0.f);
    std::vector<float> ref_b(M * ystride, -9.f), got_b(M * ystride, 0.f);
    auto ref_one = [&](uint32_t rows, std::vector<uint32_t>& w, std::vector<uint16_t>& ws,
                       std::vector<float>& out) {
        d::Args a{va(w), va(ws), va(x), va(xs), va(out), rows, cols, d::kW4A8, 0u, M,
                  cols, blocks * 4u, ystride * 4u};
        d::replay<12, d::kW4A8>(a);
    };
    ref_one(rows_a, wa, wsa, ref_a);
    ref_one(rows_b, wb, wsb, ref_b);
    if (corrupt) wsa[0] ^= 0x0001;
    vjdensev3::DualArgs a{va(wa), va(wsa), va(wb), va(wsb), va(x), va(xs), va(got_a), va(got_b),
                          rows_a, rows_b, cols, d::kW4A8, 0u, M,
                          cols, blocks * 4u, ystride * 4u, ystride * 4u};
    const uint32_t split = rows_a / vjdt::kDenseRows;
    const uint32_t total = split + rows_b / vjdt::kDenseRows;
    for (uint32_t bx = 0; bx < total; ++bx) {
        const bool second = bx >= split;
        const uint32_t locbx = second ? bx - split : bx;
        const uint32_t n = second ? rows_b : rows_a;
        const auto w = tb::tb_make_srd(second ? a.w_b : a.w_a);
        const auto ws = tb::tb_make_srd(second ? a.ws_b : a.ws_a);
        float acc[512][3]{};
        uint32_t act_row[512]{};
        uint8_t active[512]{};
        for (uint32_t tid = 0; tid < 512u; ++tid) {
            const uint32_t wave = tid >> 6u, sub = tid & 63u;
            const uint32_t row_local = sub >> 3u, half = wave & 1u;
            const uint32_t row = locbx * vjdt::kDenseRows + half * 8u + row_local;
            active[tid] = row < n;
            act_row[tid] = row;
        }
        for (uint32_t base = 0; base < blocks; base += 32u) {
            vjdt::DenseTile t0{}, t1{};
            for (uint32_t tid = 0; tid < 512u; ++tid) {
                uint4 v{}; uint32_t sc = 0;
                vjdt::dense_stage_issue(a, base, tid, v, sc);
                vjdt::dense_stage_commit(t0, base, tid, v, sc);
                vjdt::dense_stage_issue(a, base + 16u, tid, v, sc);
                vjdt::dense_stage_commit(t1, base + 16u, tid, v, sc);
            }
            for (uint32_t tid = 0; tid < 512u; ++tid) {
                if (!active[tid]) continue;
                const uint32_t wave = tid >> 6u, sub = tid & 63u;
                const uint32_t lane = sub & 7u, panel = wave >> 1u;
                const uint32_t row = act_row[tid];
                const uint32_t rb = row * blocks + base + lane;
                vjdt::DenseW4 w0 = vjdt::dense_fetch_w4(w, ws, rb);
                vjdt::dense_consume3(w0, t0, lane, panel, acc[tid]);
                vjdt::DenseW4 w1 = vjdt::dense_fetch_w4(w, ws, rb + 8u);
                vjdt::dense_consume3(w1, t0, 8u + lane, panel, acc[tid]);
                vjdt::DenseW4 w2 = vjdt::dense_fetch_w4(w, ws, rb + 16u);
                vjdt::dense_consume3(w2, t1, lane, panel, acc[tid]);
                vjdt::DenseW4 w3 = vjdt::dense_fetch_w4(w, ws, rb + 24u);
                vjdt::dense_consume3(w3, t1, 8u + lane, panel, acc[tid]);
            }
        }
        for (uint32_t t0 = 0; t0 < 512u; t0 += 64u)
            for (uint32_t r = 0; r < 8u; ++r) {
                const uint32_t start = t0 + r * 8u;
                if (!active[start]) continue;
                const uint32_t row = act_row[start], panel = (start >> 6u) >> 1u;
                float v[3][8];
                for (uint32_t l = 0; l < 8u; ++l)
                    for (uint32_t j = 0; j < 3u; ++j) v[j][l] = acc[start + l][j];
                for (uint32_t j = 0; j < 3u; ++j) {
                    for (uint32_t i = 4u; i; i >>= 1u)
                        for (uint32_t l = 0; l < i; ++l) v[j][l] += v[j][l + i];
                    ((second ? got_b : got_a).data())[(panel * 3u + j) * ystride + row] = v[j][0];
                }
            }
    }
    uint32_t bad_a = 0, bad_b = 0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t r = 0; r < rows_a; ++r)
            bad_a += std::memcmp(&ref_a[m * ystride + r], &got_a[m * ystride + r], 4) != 0;
        for (uint32_t r = 0; r < rows_b; ++r)
            bad_b += std::memcmp(&ref_b[m * ystride + r], &got_b[m * ystride + r], 4) != 0;
    }
    const bool ok = corrupt ? (bad_a != 0 || bad_b != 0) : (bad_a == 0 && bad_b == 0);
    if (!ok) std::printf("dense replay rows_a=%u rows_b=%u cols=%u corrupt=%d bad_a=%u bad_b=%u\n",
                         rows_a, rows_b, cols, int(corrupt), bad_a, bad_b);
    return ok;
}


// ------------------------------------------------------------------ A2: RMS tail map
// The fused dense tail runs both RMS rows x 12 tokens inside the last-arriving
// 512-thread WG: 8 Wave64s, each wave owns one (row, token) pair via
// i = wave; i < 24; i += 8 (even -> rows[0]/Q, odd -> rows[1]/KV). Verify the
// schedule touches every pair exactly once, honors the padded token strides in
// vjmicro::at(), and is bit-identical to the standalone micro_rms reference for
// modes 0/1/2 with a corruption control.
static bool rms_tail_case(uint32_t mode0, uint32_t mode1) {
    constexpr uint32_t M = 12;
    struct RowCfg { uint32_t cols, mode, xb, ob, qb, sb; };
    const RowCfg cfg[2] = {
        {1280u, mode0, 1280u * 4u + 32u, 1280u * 4u + 16u, 1280u * (mode0 == 0u ? 1u : 1u) + 8u, 40u * (mode0 == 0u ? 8u : 4u) + 12u},
        {512u,  mode1, 512u * 4u + 48u,  512u * 4u + 24u,  512u + 16u, 16u * (mode1 == 0u ? 8u : 4u) + 8u},
    };
    std::mt19937 rng(0x5a17 + mode0 * 3 + mode1 * 7);
    std::vector<float> gamma[2], xref[2], xgot[2], oref[2], ogot[2], sref[2], sgot[2];
    std::vector<int8_t> qref[2], qgot[2];
    vjmicro::Args rms{};
    for (uint32_t r = 0; r < 2u; ++r) {
        const auto& c = cfg[r];
        gamma[r].resize(c.cols);
        for (auto& v : gamma[r]) v = 0.5f + (rng() % 1024) / 512.f;
        xref[r].assign(M * (c.xb / 4u), 0.f);
        xgot[r].assign(xref[r].size(), 0.f);
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t j = 0; j < c.cols; ++j) {
                const float v = (int(rng() % 2001) - 1000) / 257.f;
                xref[r][m * (c.xb / 4u) + j] = v;
                xgot[r][m * (c.xb / 4u) + j] = v;
            }
        oref[r].assign(M * (c.ob / 4u), -7.f);
        ogot[r].assign(oref[r].size(), -7.f);
        qref[r].assign(M * (c.qb / (mode0 == 0u ? 2u : mode0 == 1u ? 1u : 1u)), 0);
        // Keep allocations generous: q bytes per token >= cols for mode 1 or cols/2 for mode 0.
        qref[r].assign(M * c.qb + 32u, 0x5a);
        qgot[r].assign(qref[r].size(), 0x5a);
        sref[r].assign(M * (c.sb / 4u) + 8u, -3.f);
        sgot[r].assign(sref[r].size(), -3.f);
    }
    // q byte stride: mode 0 packs 2 codes/byte => cols/2; mode 1/2 => cols (mode 2 writes none).
    const uint32_t qcols[2] = {1280u, 512u};
    for (uint32_t r = 0; r < 2u; ++r) {
        const auto& c = cfg[r];
        rms.rows[r].base.w = va(gamma[r]);
        rms.rows[r].base.cols = c.cols;
        rms.rows[r].base.mode = c.mode;
        rms.rows[r].base.eps = 1e-20f;
        rms.rows[r].x = c.xb;
        rms.rows[r].out = c.ob;
        rms.rows[r].q = (c.mode == 0u ? qcols[r] / 2u : qcols[r]) + (c.mode == 0u ? 8u : 4u);
        rms.rows[r].sc = c.sb;
    }
    auto bind = [&](uint32_t r, bool got) {
        rms.rows[r].base.x = va(got ? xgot[r] : xref[r]);
        rms.rows[r].base.out = va(got ? ogot[r] : oref[r]);
        rms.rows[r].base.q = va(got ? qgot[r] : qref[r]);
        rms.rows[r].base.sc = va(got ? sgot[r] : sref[r]);
    };
    // Reference: independent call for each (row, token) (standalone micro_rms math).
    for (uint32_t r = 0; r < 2u; ++r) {
        bind(r, false);
        for (uint32_t m = 0; m < M; ++m) vjrmsq::vj_ds41_rms_quant_cpu(vjmicro::at(rms.rows[r], m));
    }
    // Fused tail schedule: 8 waves, i = wave; i < 2*M; i += 8.
    uint32_t seen[2][M]{};
    for (uint32_t r = 0; r < 2u; ++r) bind(r, true);
    for (uint32_t wave = 0; wave < 8u; ++wave) {
        for (uint32_t i = wave; i < 2u * M; i += 8u) {
            const uint32_t row = i & 1u, tok = i / 2u;
            if (tok < M) ++seen[row][tok];
            vjrmsq::vj_ds41_rms_quant_cpu(vjmicro::at(rms.rows[row], tok));
        }
    }
    bool ok = true;
    for (uint32_t r = 0; r < 2u; ++r)
        for (uint32_t m = 0; m < M; ++m) ok = ok && seen[r][m] == 1u;
    uint32_t bad_out = 0, bad_q = 0, bad_s = 0;
    const uint32_t qbytes[2] = {640u, 512u};  // mode0 row0 packs 1280/2; row1 general <=512
    (void)qbytes;
    for (uint32_t r = 0; r < 2u; ++r) {
        const auto& c = cfg[r];
        const uint32_t qb = (c.mode == 0u ? qcols[r] / 2u : c.mode == 1u ? qcols[r] : 0u);
        const uint32_t sb = (c.mode == 2u ? 0u : (c.cols / 32u) * (c.mode == 0u ? 2u : 1u));
        for (uint32_t m = 0; m < M; ++m) {
            const float* ro = &oref[r][m * (c.ob / 4u)];
            const float* go = &ogot[r][m * (c.ob / 4u)];
            bad_out += std::memcmp(ro, go, c.cols * 4u) != 0;
            if (c.mode != 2u) {
                const float* rs = &sref[r][m * (c.sb / 4u)];
                const float* gs = &sgot[r][m * (c.sb / 4u)];
                bad_s += std::memcmp(rs, gs, sb * 4u) != 0;
            }
            if (qb) {
                const int8_t* rq = &qref[r][m * c.qb];
                const int8_t* gq = &qgot[r][m * c.qb];
                bad_q += std::memcmp(rq, gq, qb) != 0;
            }
        }
        // Mode-2 rows must not write q/sc at all (sentinel preserved).
        if (c.mode == 2u) {
            for (size_t i = 0; i < qgot[r].size(); ++i) bad_q += qgot[r][i] != int8_t(0x5a);
            for (float v : sgot[r]) bad_s += v != -3.f;
        }
    }
    ok = ok && bad_out == 0 && bad_q == 0 && bad_s == 0;
    // Corruption control: flip one input element and rerun reference; output must differ.
    if (ok) {
        xref[0][3u] += 1.0f;
        bind(0, false);
        std::vector<float> before = oref[0];
        for (uint32_t m = 0; m < M; ++m) vjrmsq::vj_ds41_rms_quant_cpu(vjmicro::at(rms.rows[0], m));
        ok = std::memcmp(before.data(), oref[0].data(), before.size() * 4u) != 0;
    }
    if (!ok) std::printf("rms tail mode0=%u mode1=%u bad_out=%u bad_q=%u bad_s=%u\n",
                         mode0, mode1, bad_out, bad_q, bad_s);
    return ok;
}

// ------------------------------------------------------------------ B: host peephole
struct FakeDispatch {
    uint64_t kernel_object = 0;
    uint32_t grid_x = 1, grid_y = 1, grid_z = 1;
    uint32_t wg_x = 256, wg_y = 1, wg_z = 1;
    uint8_t kernarg[288] = {};
    uint32_t kernarg_bytes = 0;
    bool barrier = true;
    uint8_t system_collective = 0, bar0_collective = 0, bar0_tropical = 0;
    bool operator==(const FakeDispatch& o) const {
        return kernel_object == o.kernel_object && grid_x == o.grid_x && grid_y == o.grid_y &&
               grid_z == o.grid_z && wg_x == o.wg_x && wg_y == o.wg_y && wg_z == o.wg_z &&
               kernarg_bytes == o.kernarg_bytes && barrier == o.barrier &&
               system_collective == o.system_collective && bar0_collective == o.bar0_collective &&
               bar0_tropical == o.bar0_tropical && !std::memcmp(kernarg, o.kernarg, sizeof kernarg);
    }
};
struct FakePatch {
    enum Kind { Position, Bar0, Handoff, UndoSrc, Coprune, TreeRing } kind = Bar0;
    size_t packet = 0;
    uint32_t offset = 0;
    size_t down_packet = 0;
    bool operator==(const FakePatch& o) const {
        return kind == o.kind && packet == o.packet && offset == o.offset && down_packet == o.down_packet;
    }
};
struct FakeRank {
    std::map<std::string, uint64_t> ds41_verify_k;
    uint64_t ds41_verify_v3_scratch = 0;
    uint64_t ds41_verify_v3_scratch_bytes = 0;
    uint64_t ds41_verify_arrivals = 0;
};
template <class T>
FakeDispatch pkt(uint64_t ko, uint32_t wg, uint32_t gx, uint32_t gy, const T& a) {
    FakeDispatch p;
    p.kernel_object = ko;
    p.wg_x = wg; p.grid_x = gx * wg; p.grid_y = gy;
    p.barrier = true;
    p.kernarg_bytes = sizeof(T);
    std::memcpy(p.kernarg, &a, sizeof(T));
    return p;
}

static void host_test() {
    const uint64_t scratch_off = 0x40000000ull;
    const uint64_t scratch_bytes = 0x40000ull;  // 256 KiB: covers WoA input + relocated quant
    std::vector<std::vector<FakeDispatch>> ds(3);
    std::vector<std::vector<FakePatch>> patches(3);
    std::vector<std::vector<uint32_t>> cuts(3);
    for (unsigned r = 0; r < 3; ++r) {
        const uint64_t base = 0x7000000000ull + uint64_t(r) * 0x10000000ull;
        const uint64_t scratch = scratch_off + uint64_t(r) * 0x1000000ull;
        FakeRank fr;
        fr.ds41_verify_k = {
            {"vj_woa_w4_verify_v3_m12", base + 1}, {"vj_verify_dense_v5_quant", base + 2},
            {vjdt::kWoAQuantSymbol, base + 3}, {"vj_verify_dense_v5_m12_w4a8", base + 4},
            {"vj_ds41_micro_rms", base + 5}, {vjdt::kDenseSymbol, base + 6},
            {"vj_verify_dense_v5_m12_w4a4", base + 7}, {"vj_ds41_verify_wob_ar_v6_m12", base + 8},
            {"vj_ds41_verify_trunk_mega_post", base + 9}, {"vj_ds41_verify_wob_ar_v7_m12", base + 10}};
        fr.ds41_verify_v3_scratch = scratch;
        fr.ds41_verify_v3_scratch_bytes = scratch_bytes;
        fr.ds41_verify_arrivals = 0x18000000ull + uint64_t(r) * 0x10000ull;
        // Dense stock DualArgs + micro_rms.
        const uint64_t w_a = 0x20000000ull + r * 0x1000, ws_a = w_a + 0x1000;
        const uint64_t w_b = 0x30000000ull + r * 0x1000, ws_b = w_b + 0x1000;
        const uint64_t x = 0x40000000ull + r * 0x1000, xs = x + 0x1000;
        const uint64_t y_a = 0x50000000ull + r * 0x1000, y_b = y_a + 0x10000;
        vjsol::DualArgs da{};
        da.w_a = w_a; da.ws_a = ws_a; da.w_b = w_b; da.ws_b = ws_b;
        da.x = x; da.xs = xs; da.y_a = y_a; da.y_b = y_b;
        da.rows_a = 1280; da.rows_b = 512; da.cols = 5120; da.format = vjdensev3::kW4A8;
        da.flags = 0; da.M = 12; da.x_tok_bytes = 5120; da.xs_tok_bytes = 640;
        da.y_a_tok_bytes = 1280 * 4; da.y_b_tok_bytes = 512 * 4;
        vjmicro::Args rms{};
        auto row = [&](vjmicro::Row& rr, uint64_t out, uint64_t q, uint64_t sc, uint64_t nw, uint32_t cols,
                       uint32_t mode) {
            rr.base.w = 0x60000000ull + r * 0x1000; rr.base.x = out; rr.base.out = out;
            rr.base.q = q; rr.base.sc = sc; rr.base.cols = cols; rr.base.mode = mode;
            rr.base.eps = 1e-20f; rr.x = cols * 4u; rr.out = cols * 4u; rr.q = cols / 2u; rr.sc = cols / 32u * 8u;
            (void)nw;
        };
        row(rms.rows[0], y_a, 0x61000000ull + r * 0x1000, 0x62000000ull + r * 0x1000, 0, 1280, 0);
        row(rms.rows[1], y_b, 0, 0, 0, 512, 2);
        // WoA + quant + wobar_v6 consumer.
        vjverify::v3::WoAArgs woa{};
        woa.base = {0x11000000ull, 0x12000000ull + r * 0x1000, 0x13000000ull, 12, 1024, 4096, 3 * 4096,
                    3 * 1024 + 8, 2u};
        woa.scratch = scratch;
        vjsol::Quant q{};
        q.src = woa.base.out; q.q = scratch; q.scale = scratch + uint64_t(12) * (3 * 1024) / 2;
        q.stride = woa.base.out_stride * 4u; q.cols = 3072; q.format = 0u; q.M = 12;
        vjsol::DualArgs c{};
        c.w_a = 0x14000000ull; c.ws_a = 0x14001000ull; c.x = q.q; c.xs = q.scale; c.y_a = 0x15000000ull;
        c.rows_a = 5120; c.rows_b = 0; c.cols = 3072; c.format = 0u; c.flags = 0; c.M = 12;
        c.x_tok_bytes = 3072 / 2; c.xs_tok_bytes = 3072 / 4; c.y_a_tok_bytes = 5120 * 4;
        vjwar6::Args wa6{};
        wa6.ar.epoch = 11; wa6.ar.M = 12; wa6.ar.me = 0;
        wa6.d = c;
        FakeDispatch p_dense = pkt(base + 4, 192, ((1280 + 23) / 24) + ((512 + 23) / 24), 1, da);
        FakeDispatch p_rms = pkt(base + 5, 256, 8, 12, rms);
        FakeDispatch p_other;
        p_other.kernel_object = base + 99; p_other.grid_x = 256; p_other.kernarg_bytes = 8;
        FakeDispatch p_woa = pkt(base + 1, 256, (1024 + 7) / 8, 3, woa);
        FakeDispatch p_q = pkt(base + 2, 32, 3072 / 256, 12, q);
        FakeDispatch p_cons = pkt(base + 8, 1024, 40, 1, wa6);
        p_cons.bar0_collective = p_cons.system_collective = 1;
        FakeDispatch p_end;
        p_end.kernel_object = base + 98; p_end.grid_x = 256; p_end.kernarg_bytes = 8;
        ds[r] = {p_dense, p_rms, p_other, p_woa, p_q, p_cons, p_end};
        patches[r].push_back(FakePatch{FakePatch::Bar0, 5, 120, 0});
        cuts[r] = {7};
    }
    // proper ranks
    std::vector<FakeRank> ranks(3);
    for (unsigned r = 0; r < 3; ++r) {
        const uint64_t base = 0x7000000000ull + uint64_t(r) * 0x10000000ull;
        ranks[r].ds41_verify_k = {
            {"vj_woa_w4_verify_v3_m12", base + 1}, {"vj_verify_dense_v5_quant", base + 2},
            {vjdt::kWoAQuantSymbol, base + 3}, {"vj_verify_dense_v5_m12_w4a8", base + 4},
            {"vj_ds41_micro_rms", base + 5}, {vjdt::kDenseSymbol, base + 6},
            {"vj_verify_dense_v5_m12_w4a4", base + 7}, {"vj_ds41_verify_wob_ar_v6_m12", base + 8},
            {"vj_ds41_verify_trunk_mega_post", base + 9}, {"vj_ds41_verify_wob_ar_v7_m12", base + 10}};
        ranks[r].ds41_verify_v3_scratch = scratch_off + uint64_t(r) * 0x1000000ull;
        ranks[r].ds41_verify_v3_scratch_bytes = scratch_bytes;
        ranks[r].ds41_verify_arrivals = 0x18000000ull + uint64_t(r) * 0x10000ull;
    }
    // flag off leaves everything untouched
    unsetenv("VJ_DS41_DENSE_TRUNK_FUSED");
    auto before = ds;
    auto p_before = patches;
    CHECK(vjdt::fuse_run(ds, ranks, patches, cuts, 12) == 0);
    CHECK(ds == before && patches == p_before);
    setenv("VJ_DS41_DENSE_TRUNK_FUSED", "1", 1);
    // missing fused symbol on one rank refuses all ranks
    auto missing_ranks = ranks;
    missing_ranks[1].ds41_verify_k.erase(vjdt::kDenseSymbol);
    auto snap = ds;
    CHECK(vjdt::fuse_run(ds, missing_ranks, patches, cuts, 12) == 0);
    CHECK(ds == snap);
    // cross-rank plan mismatch refuses all ranks
    auto bad_ds = ds;
    vjsol::DualArgs da_bad{};
    std::memcpy(&da_bad, bad_ds[1][0].kernarg, sizeof da_bad);
    da_bad.rows_a = 1280 - 16;  // different geometry on rank 1
    std::memcpy(bad_ds[1][0].kernarg, &da_bad, sizeof da_bad);
    auto bad_snap = bad_ds;
    CHECK(vjdt::fuse_run(bad_ds, ranks, patches, cuts, 12) == 0);
    CHECK(bad_ds == bad_snap);
    // valid fusion
    auto p0 = patches;
    const unsigned removed = vjdt::fuse_run(ds, ranks, patches, cuts, 12);
    CHECK(removed == 2u);
    for (unsigned r = 0; r < 3; ++r) {
        CHECK(ds[r].size() == 5u);
        const uint64_t base = 0x7000000000ull + uint64_t(r) * 0x10000000ull;
        const FakeDispatch& fd = ds[r][0];
        CHECK(fd.kernel_object == base + 6 && fd.wg_x == 512 && fd.grid_x == ((1280 / 16) + (512 / 16)) * 512);
        CHECK(fd.kernarg_bytes == sizeof(vjshort::Args));
        vjshort::Args f{};
        std::memcpy(&f, fd.kernarg, sizeof f);
        CHECK(f.counter == ranks[r].ds41_verify_arrivals + vjshort::offset);
        CHECK(f.dense.rows_a == 1280 && f.dense.rows_b == 512 && f.rms.rows[0].base.cols == 1280);
        const FakeDispatch& fw = ds[r][2];
        CHECK(fw.kernel_object == base + 3 && fw.wg_x == vjdt::kWoAThreads && fw.grid_x == (1024 / 32) * 1024 && fw.grid_y == 3);
        CHECK(fw.kernarg_bytes == sizeof(vjdt::WoAQuantArgs));
        vjdt::WoAQuantArgs fq{};
        std::memcpy(&fq, fw.kernarg, sizeof fq);
        const uint64_t xbytes = vjdt::woa_x_bytes(fq.woa, 3);
        CHECK(fq.q.q >= ranks[r].ds41_verify_v3_scratch + xbytes && (fq.q.q & 255u) == 0);
        CHECK(fq.q.scale == fq.q.q + vjdt::q_bytes(fq.q));
        CHECK(fq.q.scale + vjdt::scale_bytes(fq.q) <= ranks[r].ds41_verify_v3_scratch + scratch_bytes);
        const FakeDispatch& fc = ds[r][3];
        CHECK(fc.kernel_object == base + 8 && fc.bar0_collective && fc.system_collective);
        vjwar6::Args ca{};
        std::memcpy(&ca, fc.kernarg, sizeof ca);
        CHECK(ca.ar.epoch == 11 && ca.d.x == fq.q.q && ca.d.xs == fq.q.scale);
        CHECK(patches[r].size() == 1 && patches[r][0].packet == 3 && patches[r][0].offset == 120);
        CHECK(cuts[r].size() == 1 && cuts[r][0] == 5);
    }
    // idempotent second pass
    auto again = ds;
    CHECK(vjdt::fuse_run(ds, ranks, patches, cuts, 12) == 0);
    CHECK(ds == again);
    // consumer at offset 0 (stock W4A4 dense)
    std::vector<std::vector<FakeDispatch>> ds3(3);
    std::vector<std::vector<FakePatch>> p3(3);
    std::vector<std::vector<uint32_t>> c3(3);
    for (unsigned r = 0; r < 3; ++r) {
        const uint64_t base = 0x7000000000ull + uint64_t(r) * 0x10000000ull;
        const uint64_t scratch = scratch_off + uint64_t(r) * 0x1000000ull;
        vjverify::v3::WoAArgs woa{};
        woa.base = {0x11000000ull, 0x12000000ull + r * 0x1000, 0x13000000ull, 12, 1024, 4096, 3 * 4096,
                    3 * 1024 + 8, 2u};
        woa.scratch = scratch;
        vjsol::Quant q{};
        q.src = woa.base.out; q.q = scratch; q.scale = scratch + uint64_t(12) * (3 * 1024) / 2;
        q.stride = woa.base.out_stride * 4u; q.cols = 3072; q.format = 0u; q.M = 12;
        vjsol::DualArgs c{};
        c.w_a = 0x14000000ull; c.ws_a = 0x14001000ull; c.x = q.q; c.xs = q.scale; c.y_a = 0x15000000ull;
        c.rows_a = 5120; c.rows_b = 0; c.cols = 3072; c.format = 0u; c.flags = 0; c.M = 12;
        c.x_tok_bytes = 3072 / 2; c.xs_tok_bytes = 3072 / 4; c.y_a_tok_bytes = 5120 * 4;
        ds3[r] = {pkt(base + 1, 256, (1024 + 7) / 8, 3, woa), pkt(base + 2, 32, 3072 / 256, 12, q),
                  pkt(base + 7, 192, (((5120 + 23) / 24)) , 1, c)};
    }
    CHECK(vjdt::fuse_run(ds3, ranks, p3, c3, 12) == 1u);
    for (unsigned r = 0; r < 3; ++r) {
        CHECK(ds3[r].size() == 2u && ds3[r][0].kernel_object == 0x7000000000ull + r * 0x10000000ull + 3);
        vjdt::WoAQuantArgs fq{};
        std::memcpy(&fq, ds3[r][0].kernarg, sizeof fq);
        vjsol::DualArgs cc{};
        std::memcpy(&cc, ds3[r][1].kernarg, sizeof cc);
        CHECK(cc.x == fq.q.q && cc.xs == fq.q.scale && ds3[r][1].kernel_object == 0x7000000000ull + r * 0x10000000ull + 7);
    }
    unsetenv("VJ_DS41_DENSE_TRUNK_FUSED");
}

int main() {
    CHECK(rms_tail_case(0u, 0u));
    CHECK(rms_tail_case(1u, 2u));
    CHECK(rms_tail_case(2u, 1u));
    bool ok = true;
    ok &= dense_case(32, 16, 5120, false);
    ok &= dense_case(32, 16, 5120, true);
    ok &= dense_case(16, 32, 1024, false);
    host_test();
    if (!ok || fails) {
        std::puts("DENSE TRUNK FUSED CPU FAIL");
        return 1;
    }
    std::puts("DENSE TRUNK FUSED CPU PASS");
    return 0;
}
