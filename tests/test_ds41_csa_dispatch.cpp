// SPDX-License-Identifier: AGPL-3.0-only
// Pure checks of the DS41 CSA / Engram dispatch packers (core/vm_ds41_dispatch.cpp): argument layouts against the kernels' device entry
// points (ops/kernels/vj_ds41_csa.hip), the per-token patch offsets, and every refusal. `--kernarg-map FILE` writes the
// {symbol: explicit kernarg bytes} map tools/vj_strict_gate.py --kernarg-map checks against each HSACO's `.kernarg_segment_size`.
#include "core/vm_ds41_dispatch.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"

#include <cstdio>
#include <cstring>
#include <map>
#include <string>

using namespace vegajet;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)
template <typename T> static T at(const vmling::Dispatch& d, size_t off) { T v{}; std::memcpy(&v, d.args.data() + off, sizeof v); return v; }

int main(int argc, char** argv) {
    std::map<std::string, uint32_t> kmap;
    std::string why;
    vmling::Dispatch d;
    uint32_t off = 0;
    {  // rope_tail(float* x, u32 rows, u32 dim, u32 pos, const float* table, i32 sign)
        vmds41::RopeTailIn in; in.x = 0x1000; in.table = 0x2000; in.rows = 64; in.dim = 512; in.x_bytes = 64ull * 512 * 4;
        CHECK(vmds41::pack_rope_tail(in, &d, &off, &why));
        CHECK(d.args.size() == 36 && off == 16 && at<uint64_t>(d, 0) == 0x1000 && at<uint32_t>(d, 8) == 64 && at<uint32_t>(d, 12) == 512);
        CHECK(at<uint64_t>(d, 24) == 0x2000 && at<int32_t>(d, 32) == 1);
        CHECK(d.symbol == "vj_ds41_rope_tail" && d.object == "vj_ds41_csa.hsaco" && d.wg_x == 256 && d.grid_x == 256u * 8u);
        kmap[d.symbol] = d.kernarg_bytes;
        vmds41::RopeTailIn bad = in; bad.dim = 32; CHECK(!vmds41::pack_rope_tail(bad, &d, &off, &why));
        bad = in; bad.sign = 0; CHECK(!vmds41::pack_rope_tail(bad, &d, &off, &why));
        bad = in; bad.table = 0; CHECK(!vmds41::pack_rope_tail(bad, &d, &off, &why));
        bad = in; bad.x_bytes -= 4; CHECK(!vmds41::pack_rope_tail(bad, &d, &off, &why));
    }
    {  // rope_tail_multi(RopeMultiArgs): up to 5 independent rope_tail tasks in one launch, one pos patch per task
        vmds41::RopeMultiIn in; in.n = 3;
        for (uint32_t i = 0; i < 3; ++i) {
            in.t[i].x = 0x1000 + 0x10000ull * i; in.t[i].table = 0x2000 + 0x100ull * i;
            in.t[i].rows = i == 0 ? 64 : (i == 1 ? 1 : 32); in.t[i].dim = i == 1 ? 128 : 512;
            in.t[i].x_bytes = uint64_t(in.t[i].rows) * in.t[i].dim * 4; in.t[i].sign = i == 2 ? -1 : 1;
        }
        uint32_t poffs[vjds41spec::kRopeMultiMax] = {};
        CHECK(vmds41::pack_rope_tail_multi(in, &d, poffs, &why));
        CHECK(d.args.size() == sizeof(vjds41spec::RopeMultiArgs));
        CHECK(d.symbol == "vj_ds41_rope_tail_multi" && d.object == "vj_ds41_csa.hsaco" && d.wg_x == 256);
        CHECK(d.grid_x == 256u * (uint32_t(64 * 32 + 1 * 32 + 32 * 32 + 255) / 256u));
        CHECK(poffs[0] == 120 && poffs[1] == 124 && poffs[2] == 128);
        vjds41spec::RopeMultiArgs a{}; std::memcpy(&a, d.args.data(), sizeof a);
        CHECK(a.n == 3 && a.x[0] == 0x1000 && a.table[2] == 0x2200 && a.rows[0] == 64 && a.dim[1] == 128 && a.sign[2] == -1);
        kmap[d.symbol] = d.kernarg_bytes;
        vmds41::RopeMultiIn bad = in; bad.n = 0; CHECK(!vmds41::pack_rope_tail_multi(bad, &d, poffs, &why));
        bad = in; bad.n = vjds41spec::kRopeMultiMax + 1; CHECK(!vmds41::pack_rope_tail_multi(bad, &d, poffs, &why));
        bad = in; bad.t[1].dim = 32; CHECK(!vmds41::pack_rope_tail_multi(bad, &d, poffs, &why));
        bad = in; bad.t[2].sign = 0; CHECK(!vmds41::pack_rope_tail_multi(bad, &d, poffs, &why));
        bad = in; bad.t[0].x_bytes -= 4; CHECK(!vmds41::pack_rope_tail_multi(bad, &d, poffs, &why));
    }
    {  // rope_ring_fused(RopeRingFusedArgs): batched rope_tail tasks + the ring write of ring_task in one launch
        vmds41::RopeRingFusedIn in;
        in.rope.n = 3;
        for (uint32_t i = 0; i < 3; ++i) {
            in.rope.t[i].x = 0x1000 + 0x10000ull * i; in.rope.t[i].table = 0x2000 + 0x100ull * i;
            in.rope.t[i].rows = i == 1 ? 1 : (i == 0 ? 64 : 32);
            in.rope.t[i].dim = i == 1 ? 512 : (i == 0 ? 512 : 128);
            in.rope.t[i].x_bytes = uint64_t(in.rope.t[i].rows) * in.rope.t[i].dim * 4;
            in.rope.t[i].sign = i == 2 ? -1 : 1;
        }
        in.ring_task = 1; in.m = 1; in.D = 512; in.start_pos = 77; in.ring_slots = 128;
        in.ring_dst = 0x900000; in.ring_dst_bytes = 128ull * 528;
        uint32_t poffs[vjds41spec::kRopeMultiMax] = {}, ring_poff = 0;
        CHECK(vmds41::pack_rope_ring_fused(in, &d, poffs, &ring_poff, &why));
        CHECK(d.args.size() == sizeof(vjds41spec::RopeRingFusedArgs));
        kmap[d.symbol] = d.kernarg_bytes;
        CHECK(d.symbol == "vj_ds41_rope_ring_fused" && d.object == "vj_ds41_csa.hsaco" && d.wg_x == 256);
        CHECK(d.grid_x == 256u * (uint32_t(64 * 32 + 32 * 32 + 255) / 256u + 1u));
        CHECK(poffs[0] == 120 && poffs[1] == 124 && poffs[2] == 128 && ring_poff == 192);
        vjds41spec::RopeRingFusedArgs a{}; std::memcpy(&a, d.args.data(), sizeof a);
        CHECK(a.rope.n == 3 && a.ring_task == 1 && a.m == 1 && a.D == 512 && a.start_pos == 77 &&
              a.ring_slots == 128 && a.fmt == vmds41::kFmtFp8E4m3 && a.ring_dst == 0x900000);
        CHECK(a.rope.x[0] == 0x1000 && a.rope.table[2] == 0x2200 && a.rope.rows[1] == 1 && a.rope.dim[2] == 128);
        // m > 1 adds one ring work-group per 1024 elements and zero rope blocks when only the ring task exists.
        vmds41::RopeRingFusedIn one = in; one.rope.n = 1; one.ring_task = 0; one.m = 2; one.rope.t[0].rows = 2;
        one.rope.t[0].dim = 512; one.rope.t[0].x_bytes = 2ull * 512 * 4;
        CHECK(vmds41::pack_rope_ring_fused(one, &d, poffs, &ring_poff, &why) && d.grid_x == 256u * 1u);
        vmds41::RopeRingFusedIn bad = in; bad.rope.n = 0; CHECK(!vmds41::pack_rope_ring_fused(bad, &d, poffs, &ring_poff, &why));
        bad = in; bad.ring_task = 3; CHECK(!vmds41::pack_rope_ring_fused(bad, &d, poffs, &ring_poff, &why));
        bad = in; bad.D = 520; CHECK(!vmds41::pack_rope_ring_fused(bad, &d, poffs, &ring_poff, &why));
        bad = in; bad.fmt = vmds41::kFmtFp4E2m1; CHECK(!vmds41::pack_rope_ring_fused(bad, &d, poffs, &ring_poff, &why));
        bad = in; bad.ring_dst_bytes -= 1; CHECK(!vmds41::pack_rope_ring_fused(bad, &d, poffs, &ring_poff, &why));
        bad = in; bad.rope.t[1].rows = 2; CHECK(!vmds41::pack_rope_ring_fused(bad, &d, poffs, &ring_poff, &why));  // rows != m
        bad = in; bad.rope.t[0].x_bytes -= 4; CHECK(!vmds41::pack_rope_ring_fused(bad, &d, poffs, &ring_poff, &why));
    }
    {  // wq_b + rope/ring: persistent projection WGs followed by independent side + ring WGs
        vmds41::TrunkGemvIn q;
        q.w = 0x10000; q.ws = 0x100000; q.x = 0x2000; q.xs = 0x3000; q.y = 0x200000;
        q.rows = 22 * 512; q.cols = 1280;
        q.x_bytes = q.cols / 2; q.xs_bytes = q.cols / 4; q.y_bytes = q.rows * 4;
        vmds41::RopeRingFusedIn ring;
        ring.D = 512; ring.m = 1; ring.start_pos = 129; ring.ring_slots = 128;
        ring.ring_dst = 0x300000; ring.ring_dst_bytes = 128 * 528;
        ring.rope.n = 2; ring.ring_task = 1;
        ring.rope.t[0].x = 0x400000; ring.rope.t[0].x_bytes = 32 * 128 * 4;
        ring.rope.t[0].rows = 32; ring.rope.t[0].dim = 128; ring.rope.t[0].table = 0x4000;
        ring.rope.t[1].x = 0x500000; ring.rope.t[1].x_bytes = 512 * 4;
        ring.rope.t[1].rows = 1; ring.rope.t[1].dim = 512; ring.rope.t[1].table = 0x4000;
        ring.rope.t[1].pos = ring.start_pos;
        uint32_t poffs[vjds41spec::kRopeMultiMax] = {}, ring_poff = 0;
        CHECK(vmds41::pack_attn_chain(q, ring, &d, poffs, &ring_poff, &why));
        CHECK(d.symbol == "vj_ds41_attn_chain" && d.object == "vj_ds41_attn_chain.hsaco");
        CHECK(d.kernarg_bytes == 256 && d.wg_x == 256 && d.grid_x == 365u * 256u);
        CHECK(poffs[0] == 168 && poffs[1] == 172 && ring_poff == 240);
        if (d.args.size() == sizeof(vjds41spec::AttnChainArgs)) {
            auto a = at<vjds41spec::AttnChainArgs>(d, 0);
            CHECK(a.qh == q.y && a.rows == q.rows && a.cols == q.cols && a.ring.start_pos == ring.start_pos);
            CHECK(a.ring.rope.pos[1] == a.ring.start_pos && a.ring.ring_dst == ring.ring_dst);
            kmap[d.symbol] = d.kernarg_bytes;
        }
        auto bad_q = q; bad_q.rows -= 1; CHECK(!vmds41::pack_attn_chain(bad_q, ring, &d, nullptr, nullptr, &why));
        bad_q = q; bad_q.xs = 0; CHECK(!vmds41::pack_attn_chain(bad_q, ring, &d, nullptr, nullptr, &why));
        bad_q = q; bad_q.fmt = vmds41::kTrunkQ8; CHECK(!vmds41::pack_attn_chain(bad_q, ring, &d, nullptr, nullptr, &why));
        auto bad_ring = ring; bad_ring.rope.t[0].x = q.y;
        CHECK(!vmds41::pack_attn_chain(q, bad_ring, &d, nullptr, nullptr, &why));
        bad_ring = ring; bad_ring.rope.t[1].pos++;
        CHECK(!vmds41::pack_attn_chain(q, bad_ring, &d, nullptr, nullptr, &why));
    }
    {  // fp4_row(const float* src, void* dst, u32 rows, u32 dim, u32 mode, u32 dst_stride)
        vmds41::Fp4RowIn in; in.src = 0x1000; in.dst = 0x3000; in.src_bytes = 512 * 4; in.dst_bytes = 288; in.rows = 1; in.dim = 512; in.mode = 1;
        CHECK(vmds41::pack_fp4_row(in, &d, &off, &why));
        CHECK(off == 8 && at<uint64_t>(d, 8) == 0x3000 && at<uint32_t>(d, 16) == 1 && at<uint32_t>(d, 20) == 512 && at<uint32_t>(d, 24) == 1 && d.args.size() == 32);
        kmap[d.symbol] = d.kernarg_bytes;
        vmds41::Fp4RowIn bad = in; bad.dst_bytes = 287; CHECK(!vmds41::pack_fp4_row(bad, &d, &off, &why));  // one 288 B row at least
        bad = in; bad.dim = 520; CHECK(!vmds41::pack_fp4_row(bad, &d, &off, &why));
        in.mode = 0; in.rows = 32; in.dim = 128; in.src_bytes = 32 * 128 * 4; in.dst_bytes = 32 * 128 * 4;
        CHECK(vmds41::pack_fp4_row(in, &d, &off, &why));
        bad = in; bad.dst_bytes -= 4; CHECK(!vmds41::pack_fp4_row(bad, &d, &off, &why));
        // VJ_DS41_FAST_MISC=1: warp-coalesced fast fp4 kernel, one lane group per block (32 / 16 lanes).
        const char* old_fm = std::getenv("VJ_DS41_FAST_MISC");
        const std::string old_fms = old_fm ? old_fm : "";
        ::setenv("VJ_DS41_FAST_MISC", "1", 1);
        vmds41::Fp4RowIn m1; m1.src = 0x1000; m1.dst = 0x3000; m1.src_bytes = 512 * 4; m1.dst_bytes = 288; m1.rows = 1; m1.dim = 512; m1.mode = 1;
        CHECK(vmds41::pack_fp4_row(m1, &d, &off, &why));
        CHECK(d.symbol == "vj_ds41_fp4_row_fast" && d.object == "vj_ds41_csa.hsaco" && d.args.size() == 32 && off == 8);
        CHECK(d.wg_x == 256 && d.grid_x == 256u * 2u);  // 32 blocks / 16 lane groups per WG
        kmap[d.symbol] = d.kernarg_bytes;
        CHECK(vmds41::pack_fp4_row(in, &d, &off, &why));
        CHECK(d.symbol == "vj_ds41_fp4_row_fast" && d.grid_x == 256u * 16u);  // 128 blocks / 8 lane groups per WG
        kmap[d.symbol] = d.kernarg_bytes;
        d.symbol = "vj_ds41_fp4_row";  // keep the default-symbol map entry written above
        kmap[d.symbol] = d.kernarg_bytes;
        ::setenv("VJ_DS41_FAST_MISC", "0", 1);
        CHECK(vmds41::pack_fp4_row(m1, &d, &off, &why) && d.symbol == "vj_ds41_fp4_row");
        if (old_fm) ::setenv("VJ_DS41_FAST_MISC", old_fms.c_str(), 1);
        else ::unsetenv("VJ_DS41_FAST_MISC");
    }
    {  // pool(value, gate, norm_w, pool, lat, u32 pos, u32 ratio, u32 dim, float eps)
        vmds41::PoolIn in; in.value = 1; in.gate = 2; in.norm_w = 3; in.pool = 4; in.lat = 5; in.value_bytes = 2048; in.lat_bytes = 2048; in.pool_bytes = 2ull * 2 * 512 * 4;
        in.ratio = 2; in.dim = 512;
        CHECK(vmds41::pack_pool(in, &d, &off, &why));
        CHECK(off == 40 && d.args.size() == 56 && at<uint32_t>(d, 44) == 2 && at<uint32_t>(d, 48) == 512 && d.grid_x == 256);
        kmap[d.symbol] = d.kernarg_bytes;
        vmds41::PoolIn bad = in; bad.pool = 0; CHECK(!vmds41::pack_pool(bad, &d, &off, &why));
        bad = in; bad.pool_bytes -= 4; CHECK(!vmds41::pack_pool(bad, &d, &off, &why));
        bad = in; bad.ratio = 17; CHECK(!vmds41::pack_pool(bad, &d, &off, &why));
        bad = in; bad.ratio = 1; bad.gate = 0; bad.pool = 0; CHECK(vmds41::pack_pool(bad, &d, &off, &why));  // ratio 1: no gate, no pool state
    }
    {  // idx_score(iq, ikey, iw, score, u32 n, u32 heads, u32 dim): n patched, grid = n_max blocks
        vmds41::IdxScoreIn in; in.iq = 1; in.ikey = 2; in.iw = 3; in.score = 4; in.n_max = 128; in.ikey_bytes = 128ull * 128 * 4; in.score_bytes = 512;
        CHECK(vmds41::pack_idx_score(in, &d, &off, &why));
        CHECK(off == 32 && at<uint32_t>(d, 32) == 0 && at<uint32_t>(d, 36) == 32 && at<uint32_t>(d, 40) == 128 && d.grid_x == 256u * 128u);
        kmap[d.symbol] = d.kernarg_bytes;
        vmds41::IdxScoreIn bad = in; bad.ikey_bytes -= 4; CHECK(!vmds41::pack_idx_score(bad, &d, &off, &why));
    }
    {  // idx_select(score, sel, cand_mask, u32 n, flags, block_size, topk_blocks)
        vmds41::IdxSelectIn in; in.score = 1; in.sel = 2; in.cand_mask = 3; in.score_bytes = 512; in.sel_bytes = 2048; in.flags = vmds41::kIdxSelBuildMask;
        CHECK(vmds41::pack_idx_select(in, &d, &off, &why));
        CHECK(off == 24 && at<uint32_t>(d, 28) == 1 && at<uint32_t>(d, 32) == 8 && at<uint32_t>(d, 36) == 2048 && d.args.size() == 40 && d.grid_x == 256);
        kmap[d.symbol] = d.kernarg_bytes;
        vmds41::IdxSelectIn bad = in; bad.cand_mask = 0; CHECK(!vmds41::pack_idx_select(bad, &d, &off, &why));
        bad = in; bad.flags = 4; CHECK(!vmds41::pack_idx_select(bad, &d, &off, &why));
        bad = in; bad.sel_bytes = 2044; CHECK(!vmds41::pack_idx_select(bad, &d, &off, &why));
        bad = in; bad.flags = 0; bad.cand_mask = 0; CHECK(vmds41::pack_idx_select(bad, &d, &off, &why));
        // VJ_DS41_FAST_MISC=1: cached-key / 64-lane-threshold top-k variant, same 40 B kernarg and 1 WG.
        const char* old_fm = std::getenv("VJ_DS41_FAST_MISC");
        const std::string old_fms = old_fm ? old_fm : "";
        ::setenv("VJ_DS41_FAST_MISC", "1", 1);
        CHECK(vmds41::pack_idx_select(in, &d, &off, &why));
        CHECK(d.symbol == "vj_ds41_idx_select_fast" && d.object == "vj_ds41_csa.hsaco" && d.args.size() == 40 && off == 24 && d.grid_x == 256);
        kmap[d.symbol] = d.kernarg_bytes;
        ::setenv("VJ_DS41_FAST_MISC", "0", 1);
        CHECK(vmds41::pack_idx_select(in, &d, &off, &why) && d.symbol == "vj_ds41_idx_select");
        if (old_fm) ::setenv("VJ_DS41_FAST_MISC", old_fms.c_str(), 1);
        else ::unsetenv("VJ_DS41_FAST_MISC");
    }
    {  // csa_attn: the 128 B MlaLatentArgs, pos at 72, flags bit 0 (BF16 ob), pad = ratio, 64 groups
        vmds41::CsaAttnIn in; in.qh = 1; in.win = 2; in.cmp = 3; in.sel = 4; in.sink = 5; in.rope = 6; in.oq = 7; in.status = 8;
        in.qh_bytes = 64 * 512 * 4; in.oq_bytes = 64 * 512 * 2; in.ratio = 2; in.n_sel = 512; in.src_layer = 1;
        CHECK(vmds41::pack_csa_attn(in, &d, &off, &why));
        vjds41spec::MlaLatentArgs m{}; CHECK(d.args.size() == sizeof m); std::memcpy(&m, d.args.data(), sizeof m);
        CHECK(off == 72 && offsetof(vjds41spec::MlaLatentArgs, pos) == 72 && m.flags == 1u && m.pad == 2u && m.n_sel == 512 && m.window == 128 && m.heads == 64 && m.lat == 512);
        CHECK(m.win_stride == 528 && m.cmp_stride == 288 && m.os == 0 && m.src_layer == 1 && m.softmax_scale > 0.0441f && m.softmax_scale < 0.0443f);
        CHECK(d.symbol == "vj_ds41_csa_attn" && d.object == "vj_ds41_csa_attn.hsaco" && d.grid_x == 256u * 64u);
        kmap[d.symbol] = d.kernarg_bytes;
        for (uint64_t vjds41spec::MlaLatentArgs::*p : {&vjds41spec::MlaLatentArgs::qh}) { (void)p; }
        for (int z = 0; z < 8; ++z) {  // spec s3 line 19: a zero address refuses at bind time, for each of the eight pointers
            vmds41::CsaAttnIn bad = in;
            uint64_t* f[8] = {&bad.qh, &bad.win, &bad.cmp, &bad.sel, &bad.sink, &bad.rope, &bad.oq, &bad.status};
            *f[z] = 0;
            CHECK(!vmds41::pack_csa_attn(bad, &d, &off, &why));
        }
        vmds41::CsaAttnIn bad = in; bad.ratio = 17; CHECK(!vmds41::pack_csa_attn(bad, &d, &off, &why));
        bad = in; bad.n_sel = 513; CHECK(!vmds41::pack_csa_attn(bad, &d, &off, &why));
        bad = in; bad.bf16_out = false; CHECK(!vmds41::pack_csa_attn(bad, &d, &off, &why));
        bad = in; bad.oq_bytes -= 2; CHECK(!vmds41::pack_csa_attn(bad, &d, &off, &why));
        vmds41::CsaAttnIn sp = in; sp.wph = 4; sp.ws = 0x9000;
        CHECK(vmds41::pack_csa_attn(sp, &d, &off, &why));
        vjds41spec::MlaLatentArgs ms{}; CHECK(d.args.size() == sizeof ms); std::memcpy(&ms, d.args.data(), sizeof ms);
        CHECK(ms.os == 0x9000 && ms.flags == 1u && d.grid_x == 256u * 64u * 4u && off == 72);
        bad = sp; bad.ws = 0; CHECK(!vmds41::pack_csa_attn(bad, &d, &off, &why));
        bad = sp; bad.wph = 5; CHECK(!vmds41::pack_csa_attn(bad, &d, &off, &why));
        bad = sp; bad.wph = 0; CHECK(!vmds41::pack_csa_attn(bad, &d, &off, &why));
        // Dynamic per-token grid: single-WG (64 WGs) below pos 128, wph splits per head from pos 128.
        CHECK(vmds41::csa_attn_grid_x(1, 0) == 256u * 64u);
        CHECK(vmds41::csa_attn_grid_x(4, 0) == 256u * 64u);
        CHECK(vmds41::csa_attn_grid_x(4, 127) == 256u * 64u);
        CHECK(vmds41::csa_attn_grid_x(4, 128) == 256u * 64u * 4u);
        CHECK(vmds41::csa_attn_grid_x(2, 256) == 256u * 64u * 2u);
    }
    {  // splitkv: 24 B SplitArgs {desc, wph, flags, status}, grid = heads * wph workgroups of 64 threads
        vmds41::SplitKVIn in; in.desc = 0x1000; in.status = 0x2000; in.heads = 64; in.wph = 7;
        CHECK(vmds41::pack_splitkv(in, &d, &why));
        CHECK(d.args.size() == 24 && d.kernarg_bytes == 24 && at<uint64_t>(d, 0) == 0x1000 && at<uint32_t>(d, 8) == 7 &&
              at<uint32_t>(d, 12) == 0 && at<uint64_t>(d, 16) == 0x2000);
        CHECK(d.symbol == "vj_mla_splitkv" && d.object == "vj_mla_splitkv.hsaco" && d.wg_x == 64 && d.grid_x == 64u * 448u);
        CHECK(vjmla_abi::kSplitWsBytes == 954368u && vjmla_abi::kSplitSlots == 448u && vjmla_abi::kSplitThreads == 64u);
        kmap[d.symbol] = d.kernarg_bytes;
        vmds41::SplitKVIn bad = in; bad.desc = 0; CHECK(!vmds41::pack_splitkv(bad, &d, &why));
        bad = in; bad.heads = 65; CHECK(!vmds41::pack_splitkv(bad, &d, &why));
        bad = in; bad.wph = 0; CHECK(!vmds41::pack_splitkv(bad, &d, &why));
        bad = in; bad.wph = 8; CHECK(!vmds41::pack_splitkv(bad, &d, &why));
        bad = in; bad.flags = 1; CHECK(!vmds41::pack_splitkv(bad, &d, &why));
        bad = in; bad.heads = 1; bad.wph = 1; bad.status = 0; CHECK(vmds41::pack_splitkv(bad, &d, &why));
    }
    {  // engram (vj_ds41_engram_kernel ABI, w1-engram lane): hc, ekv, qk, u32 n, u32 dim, float eps
        vmds41::EngramIn in; in.hc = 1; in.ekv = 2; in.qk = 3; in.hc_bytes = 4ull * 5120 * 4; in.ekv_bytes = 5ull * 5120 * 4; in.qk_bytes = 4ull * 5120 * 4; in.dim = 5120;
        CHECK(vmds41::pack_engram(in, &d, &why));
        kmap[d.symbol] = d.kernarg_bytes;
    }
    for (int i = 1; i + 1 < argc; ++i)
        if (std::string(argv[i]) == "--kernarg-map") {
            std::FILE* f = std::fopen(argv[i + 1], "w");
            if (!f) { std::printf("cannot write %s\n", argv[i + 1]); return 1; }
            for (const auto& kv : kmap) std::fprintf(f, "%s=%u\n", kv.first.c_str(), kv.second);
            std::fclose(f);
        }
    if (fails) { std::printf("test_ds41_csa_dispatch: %d FAILED\n", fails); return 1; }
    std::printf("test_ds41_csa_dispatch: PASS (%zu dispatches)\n", kmap.size());
    return 0;
}
