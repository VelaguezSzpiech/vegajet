// SPDX-License-Identifier: AGPL-3.0-only
// Host-contract test for core/fast_prefill_suite (the large-M prefill kernel suite, VJ_FAST_PREFILL). CPU only:
// nothing here dispatches a kernel, it pins the two invariants the code objects were gated on and the descriptor
// semantics the engine relies on.
//   A. ABI: every descriptor is the byte size / field offset its .hsaco was compiled against.
//   B. Launch invariants: grid_x is a WORKITEM count (workgroups * wg_x) and kernarg_bytes is always 24.
//   C. vj_prefill_gemm_q8: tile selection (32 vs 64 tokens), 2D grid = (token tiles, N tiles), rejections.
//   D. vj_mla_flash_prefill: grid = (ceil(M / 8), heads) workgroups, rejections of another latent geometry.
//   E. vj_vm_moe_iq_grouped: CSR ordering contract, tile oracle, stage grid, rejections.
#include "core/fast_prefill_suite.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace vegajet::fpsuite;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

std::string str(uint64_t v) { return std::to_string(v); }

// ---- A. ABI ----------------------------------------------------------------------------------------------------
void test_abi() {
    check(sizeof(Args) == 24 && offsetof(Args, status) == 16, "A: Args is 24 B with status at +16 (hidden args at +24)");
    check(kKernargBytes == 24, "A: kernarg_bytes == hidden_block_count_x offset == 24");
    check(sizeof(Q8Desc) == 96 && offsetof(Q8Desc, flags) == 80, "A: Q8Desc is 96 B with flags at +80");
    check(sizeof(MlaDesc) == 128 && offsetof(MlaDesc, scale) == 112, "A: FlashMlaDesc is 128 B with scale at +112");
    check(sizeof(GroupedMoeDesc) % 16 == 0 && offsetof(GroupedMoeDesc, x) == 72, "A: GroupedMoeDesc x at +72");
    check(sizeof(GroupedArgs) == 24 && offsetof(GroupedArgs, status) == 16, "A: GroupedArgs is 24 B with status +16");
    check(kMlaDKv == 512 && kMlaDRope == 64 && kMlaQueries == 8 && kMlaThreads == 256,
          "A: MLA tile constants == the kernel's compile-time tiles");
    check(kMoeThreads == 256 && moe_rows_per_unit(16) == 8 && moe_rows_per_unit(8) == 16 && moe_rows_per_unit(4) == 32,
          "A: MoE stage geometry");
}

// ---- B. launch invariants --------------------------------------------------------------------------------------
void test_launch_invariants() {
    Launch l{};
    l.symbol = "x";
    l.wg_x = 256;
    l.wgs_x = 3;
    std::string why;
    check(finish_launch(&l, &why), "B: a well formed launch passes");
    check(l.grid_x() == 768, "B: grid_x is wgs_x * wg_x (workitems), never workgroups");

    Launch bad = l;
    bad.kernarg_bytes = 32;
    check(!finish_launch(&bad, &why), "B: kernarg_bytes != 24 is refused");
    bad = l;
    bad.wgs_x = 0;
    check(!finish_launch(&bad, &why), "B: an empty grid is refused");
    bad = l;
    bad.wg_x = 0;
    check(!finish_launch(&bad, &why), "B: a zero workgroup size is refused");
    bad = l;
    bad.symbol = "";
    check(!finish_launch(&bad, &why), "B: a launch without a symbol is refused");
}

// ---- C. Q8 GEMM ------------------------------------------------------------------------------------------------
Q8Desc q8_fixture(uint32_t N, uint32_t K, uint32_t M) {
    return make_q8_desc(reinterpret_cast<const void*>(0x10000), reinterpret_cast<const void*>(0x20000),
                        reinterpret_cast<const void*>(0x30000), reinterpret_cast<const void*>(0x40000),
                        reinterpret_cast<void*>(0x50000), N, K, M);
}

void test_q8() {
    std::string why;
    {
        const Q8Desc d = q8_fixture(576, 3072, 16);
        check(d.wds_ld == (3072 / 32) * 2 && d.wds_bstep == 2, "C: weight scale plane is 2 B per 32-block");
        check(d.xds_ld == (3072 / 32) * 4 && d.xds_bstep == 4, "C: activation scale plane is one f32 per 32-block");
        check(d.w_ld == 3072 && d.x_ld == 3072 && d.y_ld == 576, "C: default strides are dense rows");
        Launch l{};
        check(make_q8_launch(d, 0x60000, 0x70000, &l, &why), "C: kv_a M=16 dispatches");
        check(std::strcmp(l.symbol, "vj_prefill_gemm_q8_32x64_kernel") == 0, "C: M<=32 picks the 32-token tile");
        check(l.wg_x == 128 && l.grid_x() == l.wgs_x * 128, "C: 128 threads, grid_x = wgs_x * 128");
        check(l.wgs_x == 1 && l.wgs_y == 9, "C: grid = (ceil(16/32), ceil(576/64)) = (1, 9)");
        check(l.args.m == l.wgs_x, "C: Args::m_tiles is the gridDim.x the kernel compares against");
        check(l.args.pos0 == 0u && l.args.desc == 0x60000 && l.args.status == 0x70000, "C: kernarg body");
        check(l.kernarg_bytes == 24, "C: kernarg_bytes == 24");
    }
    {
        const Q8Desc d = q8_fixture(128, 512, 64);
        Launch l{};
        check(make_q8_launch(d, 0x60000, 0x70000, &l, &why), "C: M=64 dispatches");
        check(std::strcmp(l.symbol, "vj_prefill_gemm_q8_64x64_kernel") == 0, "C: M>32 picks the 64-token tile");
        check(l.wg_x == 256 && l.wgs_x == 1 && l.wgs_y == 2, "C: grid = (ceil(64/64), ceil(128/64)) = (1, 2)");
        check(l.args.m == 1u, "C: m_tiles == 1 token tile");
    }
    {
        const Q8Desc d = q8_fixture(192, 3072, 128);
        Launch l{};
        check(make_q8_launch(d, 0x60000, 0x70000, &l, &why), "C: M=128 dispatches");
        check(l.wgs_x == 2 && l.wgs_y == 3 && l.grid_x() == 512, "C: grid = (2, 3) -> 512 workitems");
    }
    // Rejections: every one of these must keep the M = 1 path.
    Launch l{};
    check(!make_q8_launch(q8_fixture(64, 3000, 16), 0x60000, 0, &l, &why), "C: K % 32 != 0 is refused");
    check(!make_q8_launch(q8_fixture(64, 512, 0), 0x60000, 0, &l, &why), "C: M == 0 is refused");
    check(!make_q8_launch(q8_fixture(0, 512, 16), 0x60000, 0, &l, &why), "C: N == 0 is refused");
    Q8Desc d = q8_fixture(64, 512, 16);
    d.y_ld = 32;
    check(!make_q8_launch(d, 0x60000, 0, &l, &why), "C: y_ld < N is refused");
    d = q8_fixture(64, 512, 16);
    d.flags = kQ8FlagWScaleBf16;
    check(!make_q8_launch(d, 0x60000, 0, &l, &why), "C: a bf16 weight scale plane is refused by this caller");
    d = q8_fixture(64, 512, 16);
    d.xds_bstep = 8;
    check(!make_q8_launch(d, 0x60000, 0, &l, &why), "C: a {d,s} activation scale plane is refused (plain f32 only)");
    d = q8_fixture(64, 512, 16);
    d.w_qs = 0;
    check(!make_q8_launch(d, 0x60000, 0, &l, &why), "C: a missing weight plane is refused");
}

// ---- D. MLA flash prefill --------------------------------------------------------------------------------------
MlaDesc mla_fixture(uint32_t heads, uint32_t k_n) {
    MlaDesc d{};
    d.q_lat = 0x10000;
    d.q_rot = 0x20000;
    d.k_lat = 0x30000;
    d.k_rot = 0x40000;
    d.out_q8 = 0x50000;
    d.out_sc = 0x60000;
    d.heads = heads;
    d.k_n = k_n;
    d.q_st = 1024u * heads;
    d.qr_st = 128u * heads;
    d.k_st = 1024u;
    d.kr_st = 128u;
    d.oq_st = 512u * heads;
    d.osc_st = 64u * heads;
    d.d_kv = kMlaDKv;
    d.d_rope = kMlaDRope;
    d.scale = 1.0f / std::sqrt(256.0f);
    return d;
}

void test_mla() {
    std::string why;
    {
        const MlaDesc d = mla_fixture(22, 128);
        Launch l{};
        check(make_mla_launch(d, 0x90000, 0x91000, 16, 64, &l, &why), "D: M=16, 22 heads dispatches");
        check(std::strcmp(l.symbol, "vj_mla_flash_prefill") == 0, "D: kernel symbol");
        check(l.wgs_x == 2 && l.wgs_y == 22 && l.wg_x == 256, "D: grid = (ceil(16/8), 22) workgroups of 256");
        check(l.grid_x() == 512, "D: grid_x = 2 * 256 workitems");
        check(l.args.m == 16u && l.args.pos0 == 64u, "D: kernarg carries M and pos0");
        check(l.kernarg_bytes == 24, "D: kernarg_bytes == 24");
    }
    {
        const MlaDesc d = mla_fixture(11, 4096);
        Launch l{};
        check(make_mla_launch(d, 0x90000, 0, 128, 0, &l, &why), "D: M=128 dispatches");
        check(l.wgs_x == 16 && l.wgs_y == 11, "D: grid = (16, 11)");
    }
    Launch l{};
    MlaDesc d = mla_fixture(22, 64);
    d.d_kv = 256;
    check(!make_mla_launch(d, 0x90000, 0, 16, 0, &l, &why), "D: another d_kv is refused (compile-time tile)");
    d = mla_fixture(22, 64);
    d.d_rope = 32;
    check(!make_mla_launch(d, 0x90000, 0, 16, 0, &l, &why), "D: another d_rope is refused");
    d = mla_fixture(22, 64);
    d.k_st = 512;
    check(!make_mla_launch(d, 0x90000, 0, 16, 0, &l, &why), "D: a short KV row stride is refused");
    d = mla_fixture(22, 64);
    d.out_sc = 0;
    check(!make_mla_launch(d, 0x90000, 0, 16, 0, &l, &why), "D: a missing Q8 scale plane is refused");
    d = mla_fixture(22, 64);
    d.heads = 0;
    check(!make_mla_launch(d, 0x90000, 0, 16, 0, &l, &why), "D: heads == 0 is refused");
    check(!make_mla_launch(mla_fixture(22, 64), 0x90000, 0, 0, 0, &l, &why), "D: M == 0 is refused");
}

// ---- E. grouped MoE --------------------------------------------------------------------------------------------
GroupedMoeDesc moe_fixture(uint32_t cols, uint32_t rows, uint32_t drows, uint32_t k, uint32_t experts, uint32_t tile) {
    GroupedMoeDesc d{};
    d.g_scale = 0x10000;
    d.g_sign = 0x11000;
    d.g_index = 0x12000;
    d.u_scale = 0x20000;
    d.u_sign = 0x21000;
    d.u_index = 0x22000;
    d.d_scale = 0x30000;
    d.d_sign = 0x31000;
    d.d_index = 0x32000;
    d.x = 0x40000;
    d.ea = 0x50000;
    d.ed = 0x60000;
    d.out = 0x70000;
    d.xq = 0x80000;
    d.xs = 0x81000;
    d.eq = 0x82000;
    d.es = 0x83000;
    d.expert_ids = 0x90000;
    d.token_off = 0x91000;
    d.token_idx = 0x92000;
    d.token_wts = 0x93000;
    d.slot_of = 0x94000;
    d.tile_meta = 0x95000;
    d.sync = 0x96000;
    d.g_ss = d.u_ss = d.d_ss = 0x1000;
    d.g_gs = d.u_gs = d.d_gs = 0x1000;
    d.g_is = d.u_is = d.d_is = 0x2000;
    d.x_st = d.drows * 4u;
    d.out_st = d.drows * 4u;
    d.ea_st = d.rows * 4u;
    d.ed_st = d.drows * 4u;
    d.cols = cols;
    d.rows = rows;
    d.drows = drows;
    d.k = k;
    d.experts = experts;
    d.tile = tile;
    d.aflags = kMoeSwigluClamp;
    d.aeps = 10.0f;
    return d;
}

// A synthetic routing: token m selects experts (m*7 + j*13) % 8 for j < 4, all weights 0.25.
void test_moe_csr() {
    const uint32_t M = 6, top_k = 4, ne = 8;
    std::vector<uint32_t> ids(M * top_k);
    std::vector<float> wts(M * top_k, 0.25f);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t j = 0; j < top_k; ++j) ids[m * top_k + j] = (m * 7u + j * 13u) % ne;
    Route in{ids.data(), wts.data(), M, top_k, ne};
    Csr c;
    check(moe_build_csr(in, kMoeTile4, c), "E: the CSR builds");
    check(c.total == M * top_k, "E: every selection is covered");
    check(c.nb >= 1 && c.nb <= ne, "E: bucket count is inside the expert range");
    // buckets ascend by expert id, and token_off is the prefix of the bucket sizes
    bool asc = true;
    for (uint32_t b = 1; b < c.nb; ++b) asc = asc && c.expert_ids[b] > c.expert_ids[b - 1u];
    check(asc, "E: expert_ids ascend (that is what makes consecutive buckets consecutive slabs)");
    check(c.token_off[c.nb] == c.total, "E: token_off prefix ends at M * top_k");
    // inside a bucket the selections keep token-major order
    bool tok_major = true;
    for (uint32_t b = 0; b < c.nb && tok_major; ++b) {
        const uint32_t beg = c.token_off[b], end = c.token_off[b + 1u];
        check(end >= beg, "E: bucket range is ordered");
        for (uint32_t p = beg + 1u; p < end; ++p) tok_major = tok_major && c.token_idx[p] >= c.token_idx[p - 1u];
    }
    check(tok_major, "E: selections inside a bucket keep token-major order");
    // slot_of inverts the scatter: selection (m, j) sits at slot_of[m * k + j] and that slot holds m
    bool slot_ok = true;
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t j = 0; j < top_k; ++j) {
            const uint32_t p = c.slot_of[m * top_k + j];
            slot_ok = slot_ok && p < c.total && c.token_idx[p] == m && c.token_wts[p] == 0.25f;
        }
    check(slot_ok, "E: slot_of[m * k + j] is the CSR index of selection (m, j)");
    // tile_meta: {bucket, first selection, selections in the tile, 0}; only the last tile of a bucket is short
    bool tiles_ok = c.ntiles >= c.nb;
    uint32_t covered = 0;
    for (uint32_t t = 0; t < c.ntiles; ++t) {
        const uint32_t b = c.tile_meta[t * 4u], s0 = c.tile_meta[t * 4u + 1u], cnt = c.tile_meta[t * 4u + 2u];
        const uint32_t pad = c.tile_meta[t * 4u + 3u];
        tiles_ok = tiles_ok && b < c.nb && cnt >= 1u && cnt <= 4u && pad == 0u && s0 >= c.token_off[b] &&
                   s0 + cnt <= c.token_off[b + 1u];
        covered += cnt;
    }
    check(tiles_ok, "E: tile_meta carries {bucket, first selection, count, 0} inside the bucket");
    check(covered == c.total, "E: the tiles cover every selection exactly once");
    // the tile oracle widens with the mean bucket fill, and retile() re-cuts without touching the scatter
    check(moe_best_tile(200, 10) == 16u && moe_best_tile(100, 15) == 8u && moe_best_tile(100, 40) == 4u,
          "E: best_tile follows the mean bucket fill (>=12 -> 16, >=6 -> 8, else 4)");
    Csr wide = c;
    std::vector<uint32_t> slot_before = c.slot_of, idx_before = c.token_idx;
    check(moe_retile(wide), "E: retile succeeds on a built CSR");
    check(wide.slot_of == slot_before && wide.token_idx == idx_before, "E: retile only touches tile_meta");
    check(wide.ntiles >= 1 && wide.ntiles <= wide.total, "E: retiled tile count is sane");
    // malformed routings are refused instead of silently bucketing
    std::vector<uint32_t> bad_ids = ids;
    bad_ids[3] = ne;
    Route bad{bad_ids.data(), wts.data(), M, top_k, ne};
    Csr c2;
    check(!moe_build_csr(bad, kMoeTile4, c2), "E: an expert id >= n_experts is refused");
    std::vector<float> bad_wts = wts;
    bad_wts[5] = std::nanf("");
    Route bad2{ids.data(), bad_wts.data(), M, top_k, ne};
    check(!moe_build_csr(bad2, kMoeTile4, c2), "E: a non-finite router weight is refused");
    check(!moe_build_csr(in, 5, c2), "E: an unsupported tile width is refused");
    check(moe_pick_tile(128, 16, 512) == 4u || moe_pick_tile(128, 16, 512) == 8u,
          "E: the pre-build oracle stays inside the tile widths at M = 128 / 512 experts");
    check(moe_pick_tile(128, 16, 16) == 16u, "E: the pre-build oracle widens when few experts share the selections");
}

void test_moe_launch() {
    std::string why;
    for (uint32_t tile : {4u, 8u, 16u}) {
        GroupedMoeDesc d = moe_fixture(1536, 512, 7168, 16, 512, tile);
        Csr c;
        std::vector<uint32_t> ids(size_t(16) * 16, 1u);
        std::vector<float> wts(size_t(16) * 16, 1.0f / 16.0f);
        for (uint32_t i = 0; i < 256; ++i) ids[i] = i % 37u;
        Route in{ids.data(), wts.data(), 16, 16, 512};
        check(moe_build_csr(in, tile, c), "E: CSR for the launch fixture");
        d.nb = c.nb;
        d.ntiles = c.ntiles;
        Launch gu{}, dn{};
        const std::string what = " (tile " + str(tile) + ")";
        check(make_moe_launches(d, 0xA0000, 0xB0000, 16, &gu, &dn, &why), "E: both stages dispatch" + what);
        check(std::strcmp(gu.symbol, moe_gu_symbol(tile)) == 0 && std::strcmp(dn.symbol, moe_dn_symbol(tile)) == 0,
              "E: gate/up and down resolve their own export" + what);
        const uint32_t wgs = moe_stage_wgs(d);
        check(wgs >= 1u && wgs <= 60u * moe_wgs_per_cu(tile), "E: stage grid is inside the resident budget" + what);
        check(gu.wg_x == 256 && gu.grid_x() == wgs * 256u && gu.wgs_y == 1 && gu.wg_y == 1,
              "E: grid_x = wgs * 256 workitems and one workgroup row" + what);
        check(gu.kernarg_bytes == 24 && dn.kernarg_bytes == 24, "E: kernarg_bytes == 24" + what);
        check(gu.args.m == 16u && gu.args.pos0 == 0u, "E: the MoE kernarg is {desc, M, pos0, status}" + what);
    }
    check(moe_rowgroups(512, 16) == 64u && moe_rowgroups(512, 4) == 16u, "E: rows per unit is the tile's geometry");
    check(moe_lds_bytes(16) == 10240u + 2u * 16u * 72u * 4u, "E: LDS per workgroup");
    // shape gates
    GroupedMoeDesc bad = moe_fixture(1536, 512, 7168, 16, 512, 16);
    bad.nb = bad.ntiles = 1u;
    Launch gu{}, dn{};
    bad.cols = 1000;
    check(!moe_shape_ok(16, 16, bad.cols, bad.rows, bad.drows, bad.k, bad.experts, bad.nb, bad.ntiles),
          "E: cols % 256 != 0 is outside the shape contract");
    bad = moe_fixture(1536, 512, 7168, 16, 512, 16);
    bad.nb = bad.ntiles = 1u;
    bad.tile = 5;
    check(!make_moe_launches(bad, 0xA0000, 0, 16, &gu, &dn, &why), "E: an unsupported tile width is refused");
    bad = moe_fixture(1536, 512, 7168, 16, 512, 16);
    bad.nb = bad.ntiles = 1u;
    bad.eq = 0;
    check(!make_moe_launches(bad, 0xA0000, 0, 16, &gu, &dn, &why), "E: a missing scratch plane is refused");
    bad = moe_fixture(1536, 512, 7168, 16, 512, 16);
    bad.nb = bad.ntiles = 0u;
    check(!make_moe_launches(bad, 0xA0000, 0, 16, &gu, &dn, &why), "E: an empty work list is refused");
}

} // namespace

int main() {
    test_abi();
    test_launch_invariants();
    test_q8();
    test_mla();
    test_moe_csr();
    test_moe_launch();
    if (failures) {
        std::printf("FAILED %d check(s)\n", failures);
        return 1;
    }
    std::printf("PASS: fast prefill suite host contract (ABI, launch invariants, Q8 / MLA / MoE)\n");
    return 0;
}
