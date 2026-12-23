// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_VERIFY_LAUNCH_COLLAPSE host pass + fused-dense phase geometry (no device).
//  1. Every replayed phase covers the original launch's blocks exactly once: WoA (bx, group,
//     wave) triples, quant (column block, token) pairs, and the micro-RMS (row, token, 32-col
//     block) set under the 6-half-wave rms_quant_row loop vs the 8-half-wave original.
//  2. vjfx::phases() accepts only the three fusion shapes.
//  3. collapse_run(): spin-free static collapse only -- the ticket-chained dense_fx path is
//     fenced off and the static pass leaves packets/patches byte-identical.
//  4. VJ_DS41_VERIFY_LAUNCH_COLLAPSE cannot re-arm the atomic-ticket spin chain.
#include "core/ds41_verify_collapse.hpp"
#include "core/ds41_dispatch_hot.hpp"
#include "core/vm_engine.hpp"
#include "tests/test_common.hpp"
#include <algorithm>
#include <cstdio>
#include <set>
#include <tuple>
#include <vector>

using namespace vegajet::vmengine;
using Patch = Ds41VerifyTemplateCache::Patch;

namespace {
constexpr uint64_t kWoA = 0x1000, kQuant = 0x2000, kMicro = 0x3000, kOther = 0x9000;
constexpr uint64_t kDense[3] = {0x4000, 0x5000, 0x6000}, kFx[3] = {0x7000, 0x7100, 0x7200};
constexpr uint64_t kSync = 0x10000;

vjfx::Kernels kernels() {
    vjfx::Kernels k;
    k.woa = kWoA;
    k.quant = kQuant;
    k.micro = kMicro;
    for (int f = 0; f < 3; ++f) {
        k.dense[f] = kDense[f];
        k.fx[f] = kFx[f];
    }
    return k;
}
template <class T> BatchDispatch packet(uint64_t ko, const T& a, uint32_t gx, uint32_t gy, uint32_t wg) {
    BatchDispatch d{};
    d.kernel_object = ko;
    std::memcpy(d.kernarg, &a, sizeof a);
    d.kernarg_bytes = sizeof a;
    d.grid_x = gx;
    d.grid_y = gy;
    d.wg_x = wg;
    return d;
}
vjsol::DualArgs dense_args(uint32_t f, uint32_t M, uint32_t rows_a, uint32_t rows_b, uint32_t cols) {
    vjsol::DualArgs a{};
    a.w_a = 0xa000;
    a.ws_a = 0xa100;
    a.x = 0xb000;
    a.xs = 0xb100;
    a.y_a = 0xc000;
    if (rows_b) {
        a.w_b = 0xa200;
        a.ws_b = 0xa300;
        a.y_b = 0xc100;
    }
    a.rows_a = rows_a;
    a.rows_b = rows_b;
    a.cols = cols;
    a.format = f;
    a.M = M;
    a.x_tok_bytes = cols;
    a.xs_tok_bytes = cols / 8;
    a.y_a_tok_bytes = rows_a * 4;
    a.y_b_tok_bytes = rows_b * 4;
    return a;
}
BatchDispatch dense_packet(uint32_t f, const vjsol::DualArgs& a) {
    return packet(kDense[f], a, vjsol::grid(a) * vjsol::threads, 1, vjsol::threads);
}
vjsol::Quant quant_args(uint32_t f, uint32_t M, uint32_t cols) {
    return vjsol::Quant{0xd000, 0xb000, 0xb100, cols * 4, cols, f, M};
}
BatchDispatch quant_packet(const vjsol::Quant& q) {
    return packet(kQuant, q, q.cols / vjsol::quant_cols * vjsol::quant_threads, q.M, vjsol::quant_threads);
}
vjverify::v3::WoAArgs woa_args(uint32_t M) {
    vjverify::v3::WoAArgs w{};
    w.base.o = 0xe000;
    w.base.weights = 0xe100;
    w.base.out = 0xd000;
    w.base.m = M;
    w.base.rows = 1024;
    w.base.dg = 4096;
    w.base.o_stride = 32768;
    w.base.out_stride = 4096;
    w.base.flags = 2;
    w.scratch = 0xe200;
    return w;
}
vjmicro::Args micro_args(bool pair) {
    vjmicro::Args r{};
    r.rows[0].base.cols = 1536;
    r.rows[0].base.x = 0xc000;
    r.rows[0].base.w = 0xf000;
    r.rows[0].x = 1536 * 4;
    if (pair) {
        r.rows[1].base.cols = 512;
        r.rows[1].base.x = 0xc100;
        r.rows[1].base.w = 0xf100;
        r.rows[1].x = 512 * 4;
    }
    return r;
}
BatchDispatch micro_packet(const vjmicro::Args& r, uint32_t M) {
    return packet(kMicro, r, vjmicro::kRmsWorkgroups * 256u, M, 256u);
}
BatchDispatch other(uint32_t tag) {
    BatchDispatch d{};
    d.kernel_object = kOther + tag;
    d.kernarg_bytes = 8;
    d.barrier = false;
    return d;
}
vjfx::Args fused_args(const BatchDispatch& d) {
    vjfx::Args f{};
    VJ_CHECK(d.kernarg_bytes == sizeof f);
    std::memcpy(&f, d.kernarg, sizeof f);
    return f;
}

void coverage() {
    // WoA: every (bx, group, wave) of the woa_wgs x groups x 4-wave launch exactly once.
    for (uint32_t wgs : {1u, 5u, 32u, 128u})
        for (uint32_t groups : {1u, 2u, 3u}) {
            vjfx::Head h{};
            h.woa_wgs = wgs;
            h.woa_groups = groups;
            std::set<std::tuple<uint32_t, uint32_t, uint32_t>> seen;
            for (uint32_t gw = 0; gw < vjfx::woa_waves(h); ++gw) {
                const auto c = vjfx::woa_coord(h, gw);
                VJ_CHECK(c.bx < wgs && c.group < groups && c.wave < vjfx::kWoAWaves);
                VJ_CHECK(seen.insert({c.bx, c.group, c.wave}).second);
            }
            VJ_CHECK(seen.size() == size_t(wgs) * groups * vjfx::kWoAWaves);
            VJ_CHECK(vjfx::woa_wgs(h) * vjfx::kWavesPerWg >= vjfx::woa_waves(h) &&
                     (vjfx::woa_wgs(h) - 1u) * vjfx::kWavesPerWg < vjfx::woa_waves(h));
        }
    // Quant: every (column block, token) exactly once.
    for (uint32_t cols : {256u, 512u, 4096u, 7168u})
        for (uint32_t M = 2; M <= 6; ++M) {
            const auto q = quant_args(vjdensev3::kW4A4, M, cols);
            std::set<std::pair<uint32_t, uint32_t>> seen;
            for (uint32_t b = 0; b < vjfx::quant_blocks(q); ++b) {
                const auto c = vjfx::quant_coord(q, b);
                VJ_CHECK(c.bx < cols / vjsol::quant_cols && c.token < M);
                VJ_CHECK(seen.insert({c.bx, c.token}).second);
            }
            VJ_CHECK(seen.size() == size_t(cols / vjsol::quant_cols) * M);
            VJ_CHECK(vjfx::quant_wgs(q) * vjfx::kQuantPerWg >= vjfx::quant_blocks(q));
        }
    // Micro RMS: the rms_quant_row MICRO_ROWS_ONLY block loop
    //   for (b = hw + group*HW; b < nb; b += groups*HW), hw in [0, HW)
    // covers every (row, token, block) once for HW = 6 (fused) exactly as for HW = 8 (original).
    for (bool pair : {false, true})
        for (uint32_t M = 2; M <= 6; ++M)
            for (uint32_t cols : {512u, 1536u, 7168u}) {
                auto r = micro_args(pair);
                r.rows[0].base.cols = cols;
                for (uint32_t hw_count : {6u, 8u}) {
                    std::set<std::tuple<uint32_t, uint32_t, uint32_t>> seen;
                    size_t expect = 0;
                    for (uint32_t row = 0; row < (pair ? 2u : 1u); ++row) expect += size_t(r.rows[row].base.cols / 32) * M;
                    for (uint32_t wg = 0; wg < vjfx::rms_wgs(M); ++wg) {
                        const auto c = vjfx::rms_coord(r, wg);
                        VJ_CHECK(c.token < M && c.row < (pair ? 2u : 1u) && c.group < c.groups);
                        const uint32_t nb = r.rows[c.row].base.cols / 32;
                        for (uint32_t hw = 0; hw < hw_count; ++hw)
                            for (uint32_t b = hw + c.group * hw_count; b < nb; b += c.groups * hw_count)
                                VJ_CHECK(seen.insert({c.row, c.token, b}).second);
                    }
                    VJ_CHECK(seen.size() == expect);
                }
            }
}

void phase_rules() {
    const auto d = dense_args(vjdensev3::kW4A8, 6, 1536, 512, 4096);
    vjfx::Args f{};
    f.d = d;
    f.sync = kSync;
    VJ_CHECK(!vjfx::phases(f).ok);  // no flags
    f.flags = vjfx::kRms;
    f.aux.rms = micro_args(true);
    auto p = vjfx::phases(f);
    VJ_CHECK(p.ok && p.woa == 0 && p.quant == 0 && p.dense == vjsol::grid(d) && p.rms == 48);
    f.sync = kSync + 8;
    VJ_CHECK(!vjfx::phases(f).ok);  // misaligned sync block
    f.sync = 0;
    VJ_CHECK(!vjfx::phases(f).ok);
    f.sync = kSync;
    f.flags = vjfx::kRms | vjfx::kQuant;
    VJ_CHECK(!vjfx::phases(f).ok);  // head and tail never share a launch
    f.flags = vjfx::kWoA;
    VJ_CHECK(!vjfx::phases(f).ok);  // WoA requires its quant
    f.flags = vjfx::kQuant;
    f.aux.head = {};
    f.aux.head.quant = quant_args(vjdensev3::kW4A8, 6, 4096);
    p = vjfx::phases(f);
    VJ_CHECK(p.ok && p.quant == (16u * 6u + 5u) / 6u && p.total() == p.quant + p.dense);
    f.aux.head.quant.format = vjdensev3::kW4A4;
    VJ_CHECK(!vjfx::phases(f).ok);  // quant format must match the GEMV
    vjfx::Args w{};
    w.d = dense_args(vjdensev3::kW4A4, 4, 4096, 0, 4096);
    w.sync = kSync;
    w.flags = vjfx::kRms;
    VJ_CHECK(!vjfx::phases(w).ok);  // no RMS tail after W4A4
    w.flags = vjfx::kQuant | vjfx::kWoA;
    w.aux.head.quant = quant_args(vjdensev3::kW4A4, 4, 4096);
    w.aux.head.woa = woa_args(4);
    w.aux.head.woa_wgs = 128;
    w.aux.head.woa_groups = 3;
    p = vjfx::phases(w);
    VJ_CHECK(p.ok && p.woa == 512 && p.quant == (16u * 4u + 5u) / 6u);
    w.aux.head.woa.base.m = 5;
    VJ_CHECK(!vjfx::phases(w).ok);
    w.d.flags = 1;
    VJ_CHECK(!vjfx::phases(w).ok);
}

void collapse() {
    const auto k = kernels();
    const uint32_t M = 6;
    // [o0][WoA][quant][W4A4][o1][W4A8][micro][quant][W4A8][o2]
    const auto wo_b = dense_args(vjdensev3::kW4A4, M, 4096, 0, 4096);
    const auto qkv = dense_args(vjdensev3::kW4A8, M, 1536, 512, 4096);
    const auto eng = dense_args(vjdensev3::kW4A8, M, 19200, 0, 1024);
    const auto woa = woa_args(M);
    const auto q4 = quant_args(vjdensev3::kW4A4, M, 4096), q8 = quant_args(vjdensev3::kW4A8, M, 1024);
    const auto rms = micro_args(true);
    std::vector<BatchDispatch> ds{other(99)};
    const size_t base = ds.size();
    ds.push_back(other(0));
    ds.push_back(packet(kWoA, woa, 128 * 256, 3, 256));
    ds.push_back(quant_packet(q4));
    ds.push_back(dense_packet(vjdensev3::kW4A4, wo_b));
    ds.push_back(other(1));
    ds.push_back(dense_packet(vjdensev3::kW4A8, qkv));
    ds.push_back(micro_packet(rms, M));
    ds.push_back(quant_packet(q8));
    ds.push_back(dense_packet(vjdensev3::kW4A8, eng));
    ds.push_back(other(2));
    const auto original = ds;
    std::vector<Patch> patches;
    Patch pos{Patch::Position, 3};
    pos.position.offset = offsetof(vjsol::DualArgs, cols);
    patches.push_back(pos);
    patches.push_back(Patch{Patch::Bar0, 4, 8});
    Patch cp{Patch::Coprune, 9, 4};
    cp.down_packet = 4;
    patches.push_back(cp);
    const auto original_patches = patches;
    const auto coprune = [](const Patch& p) { return p.kind == Patch::Coprune; };
    // Any nonzero sync asks for the banned atomic-ticket cross-wave chain: refuse byte-identically.
    for (uint64_t sync : {uint64_t{kSync}, uint64_t{0}, uint64_t{kSync + 4}}) {
        const auto st = vjfx::collapse_run(ds, base, &patches, k, M, sync, coprune);
        VJ_CHECK(st.removed() == 0u && st.woa_quant == 0u && st.quant == 0u && st.rms == 0u);
        VJ_CHECK(ds.size() == original.size());
        for (size_t i = 0; i < ds.size(); ++i) VJ_CHECK(!std::memcmp(&ds[i], &original[i], sizeof ds[i]));
        VJ_CHECK(patches.size() == original_patches.size());
        for (size_t i = 0; i < patches.size(); ++i)
            VJ_CHECK(!std::memcmp(&patches[i], &original_patches[i], sizeof patches[i]));
    }
}

void spin_fence() {
    // VJ_DS41_VERIFY_LAUNCH_COLLAPSE=1 must never re-arm the old atomic-ticket dense_fx path.
    ::unsetenv("VJ_DS41_VERIFY_LAUNCH_COLLAPSE");
    VJ_CHECK(!ds41hot::ds41_verify_collapse_on());
    ::setenv("VJ_DS41_VERIFY_LAUNCH_COLLAPSE", "1", 1);
    VJ_CHECK(!ds41hot::ds41_verify_collapse_on());
    ::unsetenv("VJ_DS41_VERIFY_LAUNCH_COLLAPSE");
    // AR_OPT / PREBUILT flags are opt-in; AR_OPT also arms the per-M spec cache.
    ::unsetenv("VJ_DS41_VERIFY_AR_OPT");
    ::unsetenv("VJ_DS41_VERIFY_PREBUILT_PACKETS");
    VJ_CHECK(!ds41hot::ds41_verify_ar_opt_on() && !ds41hot::ds41_verify_prebuilt_packets_on());
    ::setenv("VJ_DS41_VERIFY_AR_OPT", "1", 1);
    VJ_CHECK(ds41hot::ds41_verify_ar_opt_on() && ds41hot::ds41_verify_prebuilt_packets_on());
    ::unsetenv("VJ_DS41_VERIFY_AR_OPT");
    ::setenv("VJ_DS41_VERIFY_PREBUILT_PACKETS", "1", 1);
    VJ_CHECK(!ds41hot::ds41_verify_ar_opt_on() && ds41hot::ds41_verify_prebuilt_packets_on());
    ::unsetenv("VJ_DS41_VERIFY_PREBUILT_PACKETS");
    // Static packet-list validation still accepts the historical geometry helpers.
    const auto k = kernels();
    VJ_CHECK(k.any());
    VJ_CHECK(vjfx::phases(vjfx::Args{}).ok == false);
}
} // namespace

int main() {
    coverage();
    phase_rules();
    collapse();
    spin_fence();
    std::puts("DS41 verify launch collapse: spin-free static pass, ticket fence and geometry OK");
    return 0;
}
