// Host-only ABI + launch-contract + CSR checks for the staged DS-style prefill kernels.
// Compile with: c++ -std=c++17 -O2 -I ops/kernels tools/ds41_prefill_host_test.cpp -o /tmp/host_test
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "core/prefill_stage_host.hpp"
#include "ops/kernels/vj_mla_attn_abi.hpp"
#include "ops/kernels/vj_moe_q3_grouped_abi.hpp"
#include "ops/kernels/vj_prefill_gemm_abi.hpp"

static int fails = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        ++fails;
        std::printf("FAIL %s\n", what);
    }
}

int main() {
    // ---- A. ABI sizes/offsets are pinned by the static_asserts in the headers ---------------------
    check(sizeof(vjq8_abi::Args) == 24 && vjq8_abi::shape_ok(vjq8_abi::make_desc(
                                                      reinterpret_cast<const void*>(0x10000),
                                                      reinterpret_cast<const void*>(0x20000),
                                                      reinterpret_cast<const void*>(0x30000),
                                                      reinterpret_cast<const void*>(0x40000),
                                                      reinterpret_cast<void*>(0x50000), 5120, 5120, 32)),
          "q8: DS41 (5120x5120, M=32) descriptor shape_ok");
    {
        auto d = vjq8_abi::make_desc(reinterpret_cast<const void*>(0x10000), reinterpret_cast<const void*>(0x20000),
                                     reinterpret_cast<const void*>(0x30000), reinterpret_cast<const void*>(0x40000),
                                     reinterpret_cast<void*>(0x50000), 129280, 5120, 128);
        check(d.xds_bstep == 4u && d.xds_ld == (5120u / 32u) * 4u, "q8: plain f32 per-32 activation scale default");
        check(vjq8_abi::shape_ok(d), "q8: DS41 head (N=129280, K=5120, M=128) fits");
        d.K = 3000;
        check(!vjq8_abi::shape_ok(d), "q8: K % 32 != 0 refused");
        d = vjq8_abi::make_desc(reinterpret_cast<const void*>(0x10000), reinterpret_cast<const void*>(0x20000),
                                reinterpret_cast<const void*>(0x30000), reinterpret_cast<const void*>(0x40000),
                                reinterpret_cast<void*>(0x50000), 5120, 5120, 128);
        d.y_ld = 4096;
        check(!vjq8_abi::shape_ok(d), "q8: y_ld < N refused");
        d.y_ld = 5120;
        d.M = 2000000;  // output > 2 GiB MUBUF offset
        check(!vjq8_abi::shape_ok(d), "q8: output beyond 32-bit MUBUF offset refused");
    }

    // ---- B. MLA Split-KV ABI + bounds ------------------------------------------------------------
    {
        vjmla_abi::SplitDesc s{};
        s.q = 0x100000;
        s.win_kv = 0x200000;
        s.cmp_kv = 0x300000;
        s.win_idx = 0x400000;
        s.cmp_idx = 0x410000;
        s.sink = 0x420000;
        s.rope = 0x430000;
        s.out_q = 0x500000;
        s.out_s = 0x510000;
        s.ws = 0x600000;
        s.heads = 64;
        s.d = 512;
        s.rope_dim = 64;
        s.n_win = 128;
        s.n_cmp = 512;
        s.win_stride = 528;
        s.cmp_stride = 288;
        s.sm_scale = 1.0f / std::sqrt(512.0f);
        check(vjmla_abi::split_desc_ok(s, 7), "mla split: DS41 64 heads x 7 splits / 128+512 rows ok");
        check(vjmla_abi::kSplitWsBytes == 448ull * 2112ull + 64ull * 128ull, "mla split: workspace bytes");
        check(vjmla_abi::kSplitWsBytes == 954368u, "mla split: workspace = 954,368 B");
        check(vjmla_abi::kSplitSlots == 448 && vjmla_abi::kSplitThreads == 64, "mla split: 448 slots, 64-thread WG");
        // 448 one-wave WGs fit the gfx906 residency budget at <=64 VGPR: 8 WGs/CU * 60 CUs = 480 >= 448.
        check(448u <= 8u * 60u, "mla split: 448 WGs resident at 4 waves/SIMD on 60 CUs");
        auto bad = s;
        bad.heads = 65;
        check(!vjmla_abi::split_desc_ok(bad, 7), "mla split: heads > 64 refused");
        bad = s;
        bad.ws = 0;
        check(!vjmla_abi::split_desc_ok(bad, 7), "mla split: wph > 1 without workspace refused");
        check(vjmla_abi::split_desc_ok(bad, 1), "mla split: wph == 1 direct path without workspace ok");
        bad = s;
        bad.n_win = 129;
        check(!vjmla_abi::split_desc_ok(bad, 7), "mla split: n_win > 128 refused");
        bad = s;
        bad.n_cmp = 513;
        check(!vjmla_abi::split_desc_ok(bad, 7), "mla split: n_cmp > 512 refused");
        bad = s;
        bad.n_win = 128;
        bad.n_cmp = 513;
        check(!vjmla_abi::split_desc_ok(bad, 7), "mla split: > 512 compressed rows refused");
        bad = s;
        bad.d = 256;
        check(!vjmla_abi::split_desc_ok(bad, 7), "mla split: d != 512 refused");
    }
    // ---- C. MLA flash prefill ABI ----------------------------------------------------------------
    {
        vjmla_abi::FlashDesc f{};
        f.q = 0x100000;
        f.win_kv = 0x200000;
        f.cmp_kv = 0x300000;
        f.win_span_idx = 0x400000;
        f.win_lo = 0x410000;
        f.win_hi = 0x420000;
        f.cmp_idx = 0x430000;
        f.sink = 0x440000;
        f.rope = 0x450000;
        f.out_q = 0x500000;
        f.out_s = 0x510000;
        f.heads = 64;
        f.span = 135;
        f.n_cmp = 512;
        f.q_st = 64u * 512u * 4u;
        f.oq_st = 64u * 512u;
        f.os_st = 64u * 16u;
        f.d = 512;
        f.rope_dim = 64;
        f.sm_scale = 1.0f / std::sqrt(512.0f);
        for (uint32_t M : {8u, 16u, 128u}) {
            f.n_tiles = (M + 7u) / 8u;
            check(vjmla_abi::flash_desc_ok(f, M), "mla flash: DS41 shape ok");
        }
        f.n_tiles = 2;
        check(!vjmla_abi::flash_desc_ok(f, 20), "mla flash: n_tiles != ceil(M/8) refused");
        f.n_tiles = 16;
        f.span = 137;
        check(!vjmla_abi::flash_desc_ok(f, 128), "mla flash: span > 136 refused");
        f.span = 135;
        f.d = 256;
        check(!vjmla_abi::flash_desc_ok(f, 128), "mla flash: d != 512 refused");
    }

    // ---- D. Q3/W4 grouped MoE ABI + CSR builder ---------------------------------------------------
    {
        check(vjq3::q3_row_bytes(768) == 336 && vjq3::q3_row_bytes(5120) == 2240, "q3 row strides 336 / 2240");
        check(vjq3::w4_row_bytes(768) == 432 && vjq3::w4_row_bytes(5120) == 2880, "w4 row strides 432 / 2880");
        vjq3::GroupedQ3Desc d{};
        d.gu_w1 = 0x100000; d.gu_w3 = 0x300000; d.sh_w1 = 0x500000; d.sh_w3 = 0x520000;
        d.dn_w2 = 0x600000; d.sh_w2 = 0x900000;
        d.xq_stripe = 0xa00000; d.xq_nibble = 0xb00000; d.xs = 0xc00000; d.xsum = 0xd00000;
        d.idx = 0xe00000; d.wts = 0xe10000;
        d.eaq = 0x1000000; d.eas = 0x1000000 + 0x400000; d.ed = 0x1000000 + 0x500000; d.out = 0x2000000;
        d.x = 0x3000000;
        d.rel_offsets = vjq3::make_rel_offsets(0x400000, 0x500000);
        d.expert_ids = 0x4000000; d.token_off = 0x4001000; d.token_idx = 0x4002000;
        d.token_wts = 0x4003000; d.slot_of = 0x4004000; d.tile_meta = 0x4005000;
        d.gu_row_stride = 2240; d.gu_expert_stride = 768u * 2240u; d.sh_gu_stride = 2880;
        d.dn_row_stride = 336; d.dn_expert_stride = 5120u * 336u; d.sh_dn_stride = 432;
        d.dim = 5120; d.inter = 768; d.drows = 5120; d.top_k = 7; d.experts = 136;
        d.nb = 137; d.ntiles = 400; d.tile = 8; d.swiglu_limit = 10.0f;
        check(vjq3::shape_ok(d, 128), "moe: DS41 exact shape (d=5120, inter=768, drows=5120, 136 experts, top-7) ok");
        auto bad = d;
        bad.swiglu_limit = 0.0f;
        check(!vjq3::shape_ok(bad, 128), "moe: swiglu_limit 0 refused (missing clamp)");
        bad = d;
        bad.dim = 5000;
        check(!vjq3::shape_ok(bad, 128), "moe: dim % 256 != 0 refused");
        bad = d;
        bad.inter = 1020;
        check(!vjq3::shape_ok(bad, 128), "moe: inter % 128 != 0 refused");
        bad = d;
        bad.eas = d.eaq + 8;
        check(!vjq3::shape_ok(bad, 128), "moe: eas not at eaq + off_eas refused");
    }
    {
        // CSR builder invariants on DS41 routing: M=128, 136 experts, top-6 routed + shared.
        std::mt19937 rng(1234);
        const uint32_t M = 128, top_k = 7, experts = 136, routed_k = 6;
        std::vector<int32_t> ids(M * top_k);
        std::vector<float> wts(M * top_k);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t j = 0; j < routed_k; ++j) {
                ids[m * top_k + j] = static_cast<int32_t>(rng() % experts);
                wts[m * top_k + j] = 0.1f + 0.01f * j;
            }
            ids[m * top_k + routed_k] = static_cast<int32_t>(experts);
            wts[m * top_k + routed_k] = 1.0f;
        }
        for (uint32_t tile : {vjq3::kTile4, vjq3::kTile8}) {
            vjq3::Csr csr{};
            check(vjq3::build_csr(ids.data(), wts.data(), M, top_k, experts, tile, csr), "moe csr: builds");
            check(csr.total == M * top_k && csr.token_off[csr.nb] == csr.total, "moe csr: total coverage");
            check(csr.expert_ids[csr.nb - 1] == experts, "moe csr: shared bucket is last");
            bool asc = true;
            for (uint32_t i = 0; i + 2 < csr.nb; ++i)
                if (csr.expert_ids[i] >= csr.expert_ids[i + 1]) asc = false;
            check(asc, "moe csr: routed buckets ascend by expert id");
            // slot_of inversion
            bool inv = true;
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t j = 0; j < top_k; ++j) {
                    const uint32_t pos = csr.slot_of[m * top_k + j];
                    if (pos >= csr.total || csr.token_idx[pos] != m) inv = false;
                    if (std::fabs(csr.token_wts[pos] - wts[m * top_k + j]) > 1e-6f) inv = false;
                }
            check(inv, "moe csr: slot_of inverts to the right token + routing weight");
            // tile_meta contract
            bool tm_ok = true;
            uint32_t expect_first = 0;
            for (uint32_t t = 0; t < csr.ntiles; ++t) {
                const uint32_t b = csr.tile_meta[t * 4 + 0], first = csr.tile_meta[t * 4 + 1];
                const uint32_t cnt = csr.tile_meta[t * 4 + 2], flags = csr.tile_meta[t * 4 + 3];
                if (first != expect_first) tm_ok = false;
                if (cnt == 0 || cnt > tile) tm_ok = false;
                if ((flags & 1u) != (b == csr.nb - 1 ? 1u : 0u)) tm_ok = false;
                expect_first = first + cnt;
            }
            check(tm_ok && expect_first == csr.total, "moe csr: tile_meta contiguous and flag-correct");
            check(csr.ntiles <= 128u * 8u, "moe csr: ntiles/easum pair bounds");
            check(vjq3::pick_tile(csr.total, csr.nb, vjq3::kTile8) == vjq3::kTile8, "moe csr: tile oracle picks 8 on dense fill");
        }
        // all routed selections on one expert (bucket full 128 -> 16 tiles at tile=8)
        std::vector<int32_t> one(M * top_k);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t j = 0; j < routed_k; ++j) one[m * top_k + j] = 7;
            one[m * top_k + routed_k] = static_cast<int32_t>(experts);
        }
        vjq3::Csr csr{};
        check(vjq3::build_csr(one.data(), wts.data(), M, top_k, experts, vjq3::kTile8, csr), "moe csr: single-expert builds");
        check(csr.nb == 2 && csr.ntiles == 768 / 8 + 128 / 8, "moe csr: one dense routed bucket = 96 tiles + shared 16 tiles");
        // rejection: routed id out of range
        one[0] = static_cast<int32_t>(experts);
        check(!vjq3::build_csr(one.data(), wts.data(), M, top_k, experts, vjq3::kTile8, csr), "moe csr: routed id >= experts refused");
    }

    // ---- E. Launch builders (24 B kernargs, workitem grid_x) --------------------------------------
    {
        using namespace vegajet::prefill_stage;
        vjq8_abi::Desc q8 = vjq8_abi::make_desc(
            reinterpret_cast<const void*>(0x10000), reinterpret_cast<const void*>(0x20000),
            reinterpret_cast<const void*>(0x30000), reinterpret_cast<const void*>(0x40000),
            reinterpret_cast<void*>(0x50000), 5120, 5120, 16);
        Launch l{};
        std::string why;
        check(make_q8_launch(q8, 0x60000, 0x70000, &l, &why), "launch q8: DS41 (5120x5120, M=16) builds");
        check(l.wgs_x == 1 && l.wgs_y == 80 && l.wg_x == 128 && l.grid_x() == 128, "launch q8: grid (1,80) x 128 workitems");
        check(l.args.word1 == l.wgs_x && l.kernarg_bytes == 24, "launch q8: m_tiles == wgs_x, kernarg 24");
        q8.M = 64;
        check(make_q8_launch(q8, 0x60000, 0x70000, &l, &why), "launch q8: M=64 builds 64x64 tile");
        check(l.wg_x == 256 && l.args.word1 == 1, "launch q8: 64-token tile, 256 threads");
        vjmla_abi::SplitDesc sd{};
        sd.q = sd.win_kv = sd.cmp_kv = sd.win_idx = sd.cmp_idx = sd.sink = sd.rope = 0x100000;
        sd.out_q = sd.out_s = 0x200000;
        sd.ws = 0x300000;
        sd.heads = 64; sd.d = 512; sd.rope_dim = 64; sd.n_win = 128; sd.n_cmp = 512;
        sd.win_stride = 528; sd.cmp_stride = 288; sd.sm_scale = 1.0f / std::sqrt(512.0f);
        check(make_split_mla_launch(sd, 0x400000, 0x410000, 7, &l, &why), "launch split mla: 64 heads x 7 builds");
        check(l.wgs_x == 448 && l.wg_x == 64 && l.grid_x() == 448 * 64 && l.args.word1 == 7,
              "launch split mla: 448 WGs x 64 threads, wph=7");
        vjmla_abi::FlashDesc fd{};
        fd.q = fd.win_kv = fd.cmp_kv = fd.win_span_idx = fd.win_lo = fd.win_hi = fd.cmp_idx = 0x100000;
        fd.sink = fd.rope = fd.out_q = fd.out_s = 0x200000;
        fd.heads = 64; fd.n_tiles = 16; fd.span = 135; fd.n_cmp = 512;
        fd.q_st = 64u * 512u * 4u; fd.oq_st = 64u * 512u; fd.os_st = 64u * 16u;
        fd.d = 512; fd.rope_dim = 64; fd.sm_scale = 1.0f / std::sqrt(512.0f);
        check(make_flash_mla_launch(fd, 0x400000, 0x410000, 128, &l, &why), "launch flash mla: M=128 builds");
        check(l.wgs_x == 16 && l.wgs_y == 64 && l.wg_x == 512 && l.grid_x() == 8192 && l.args.word1 == 128,
              "launch flash mla: grid (16,64) x 512 workitems");
        vjq3::GroupedQ3Desc gd{};
        gd.gu_w1 = gd.gu_w3 = gd.sh_w1 = gd.sh_w3 = gd.dn_w2 = gd.sh_w2 = 0x100000;
        gd.xq_stripe = gd.xq_nibble = gd.xs = gd.xsum = gd.idx = gd.wts = 0x200000;
        gd.eaq = 0x300000; gd.rel_offsets = vjq3::make_rel_offsets(0x400000, 0x500000);
        gd.eas = 0x300000 + 0x400000; gd.ed = 0x300000 + 0x500000; gd.out = 0x400000;
        gd.x = 0x500000;
        gd.expert_ids = gd.token_off = gd.token_idx = gd.token_wts = gd.slot_of = gd.tile_meta = 0x600000;
        gd.gu_row_stride = 2240; gd.gu_expert_stride = 768u * 2240u; gd.sh_gu_stride = 2880;
        gd.dn_row_stride = 336; gd.dn_expert_stride = 5120u * 336u; gd.sh_dn_stride = 432;
        gd.dim = 5120; gd.inter = 768; gd.drows = 5120; gd.top_k = 7; gd.experts = 136;
        gd.nb = 137; gd.ntiles = 400; gd.tile = 8; gd.swiglu_limit = 10.0f;
        MoeLaunches ml{};
        check(make_grouped_moe_launches(gd, 0x700000, 0x710000, 128, &ml, &why), "launch moe: DS41 M=128 tile=8 builds");
        check(ml.gu.wgs_x == 240 && ml.dn.wgs_x == 240 && ml.dns.wgs_x == 240 && ml.gu.wg_x == 256,
              "launch moe: gu/dn/dns 240 WGs x 256 threads");
        check(std::string(ml.gu.symbol) == "vj_prefill_moe_q3_gu8" &&
                  std::string(ml.dn.symbol) == "vj_prefill_moe_q3_dn8" &&
                  std::string(ml.dns.symbol) == "vj_prefill_moe_q3_dns8",
              "launch moe: tile=8 selects the gu8/dn8/dns8 objects");
        check(ml.prep.wgs_x == (128u * 160u + 3u) / 4u && ml.prep.wg_x == 128, "launch moe: prep grid 5120 WGs x 128");
        check(ml.combine.wgs_x == 240 && ml.combine.wg_x == 256, "launch moe: combine 240 WGs x 256");
    }

    if (fails == 0) std::printf("PASS: ds41 prefill host contract (q8 + MLA split/flash + MoE q3 CSR/ABI)\n");
    else std::printf("FAIL: %d host-contract checks failed\n", fails);
    return fails ? 1 : 0;
}
