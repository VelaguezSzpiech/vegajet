// SPDX-License-Identifier: AGPL-3.0-only
// TP split policy (core/vm_split_policy.hpp) on the real geometries: whole-head attention splits, KV replication at
// a rank boundary (Flash-Next 24q / 2kv at TP=3) with the flash kernel's head-offset mapping, the GDN family by K
// group and V head (multi-range attn_qkv / conv channels, V-aligned ssm_out K slices), the MLA family by query head
// with the latent replicated, the replicated mixers (hyper-connection / PLE / Engram / indexer), FF rows vs down
// input columns agreeing, block-aligned K slices, and every named gap.
#include "core/vm_split_policy.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {
using vegajet::shard::Range;
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}
std::string str(const std::vector<Range>& r) {
    std::string s;
    for (const auto& x : r) s += (s.empty() ? "" : " ") + std::to_string(x.begin) + "-" + std::to_string(x.end);
    return s;
}
// a multi-range slice: "(a-b c-d ...)"
std::string strp(const std::vector<Range>& r) {
    std::string s = "(";
    for (size_t i = 0; i < r.size(); ++i)
        s += (i ? " " : "") + std::to_string(r[i].begin) + "-" + std::to_string(r[i].end);
    return s + ")";
}
std::string strp(const std::vector<std::vector<Range>>& p) {
    std::string s;
    for (const auto& r : p) s += (s.empty() ? "" : " ") + strp(r);
    return s;
}
// every element of [0, n) inside exactly one of the ranks' ranges: no gap, no overlap, nothing dropped
bool covers_once(const std::vector<std::vector<Range>>& p, uint64_t n, std::string* why) {
    std::vector<uint32_t> c(n, 0);
    for (const auto& r : p)
        for (const auto& x : r) {
            if (x.begin > x.end || x.end > n) {
                *why = "range " + std::to_string(x.begin) + "-" + std::to_string(x.end) + " is outside [0," +
                       std::to_string(n) + ")";
                return false;
            }
            for (uint64_t i = x.begin; i < x.end; ++i) ++c[i];
        }
    for (uint64_t i = 0; i < n; ++i)
        if (c[i] != 1) {
            *why = "element " + std::to_string(i) + " is owned " + std::to_string(c[i]) + " time(s)";
            return false;
        }
    why->clear();
    return true;
}
bool split_covers_once(const vegajet::vmsplit::Split& s, uint32_t tp, uint64_t n, std::string* why) {
    std::vector<std::vector<Range>> p;
    for (uint32_t t = 0; t < tp; ++t) p.push_back(s.of_rank(t));
    return covers_once(p, n, why);
}
std::vector<std::vector<Range>> wrap(const std::vector<Range>& r) {
    std::vector<std::vector<Range>> o;
    for (const auto& x : r) o.push_back({x});
    return o;
}
// The V rows of one rank's attn_qkv pieces, shifted to V space (the producer side of an ssm_out K slice).
std::vector<Range> v_rows_of(const vegajet::vmsplit::Split& qkv, uint32_t rank, uint64_t vbase, size_t v_pieces) {
    std::vector<Range> v;
    const auto p = qkv.of_rank(rank);
    for (size_t i = 2; i < p.size() && v.size() < v_pieces; ++i) v.push_back({p[i].begin - vbase, p[i].end - vbase});
    return v;
}
}  // namespace

int main() {
    namespace vs = vegajet::vmsplit;
    namespace bp = vegajet::blueprint;

    check(int(vs::Mode::Replicate) == 0 && int(vs::Mode::Rows) == 1 && int(vs::Mode::Cols) == 2 &&
              int(vs::Mode::Vector) == 3,
          "Mode keeps the engine's wire values (Replicate 0 / Rows 1 / Cols 2) and appends Vector");

    {
        vs::Context c;
        c.tp = 1;
        const auto matrix = vs::split_for(c, "projection.weight", 97, 32, false);
        check(matrix.mode == vs::Mode::Rows && str(matrix.ranges) == "0-97" && !matrix.gap,
              "single rank owns the entire matrix including the ragged tail");
        const auto vector = vs::split_for(c, "norm.weight", 97, 1, true);
        check(vector.mode == vs::Mode::Replicate && vector.ranges.empty(), "single-rank vector stays replicated");
    }

    {  // Flash-Next attention: 24 query heads, 2 KV heads, head_dim 256, d 2560, expert FF 640
        bp::Description d;
        d.dims.n_q_heads = 24;
        d.dims.n_kv_heads = 2;
        d.dims.head_dim = 256;
        d.mixer.assign(4, bp::Mixer::Gdn);
        d.mixer[3] = bp::Mixer::Gqa;
        vs::Context c;
        c.dims = &d.dims;
        c.desc = &d;
        c.tp = 3;
        c.ff_unit = 32;
        c.attn_out_block = 256;
        std::vector<Range> q, kv;
        check(vs::head_ranges(c, &q, &kv, nullptr), "24q / 2kv at TP=3 plans (KV replicated at the boundary)");
        check(str(q) == "0-8 8-16 16-24", "query heads 8/8/8: " + str(q));
        check(str(kv) == "0-1 0-2 1-2", "KV heads cover their query heads, the middle rank holds both: " + str(kv));
        bool map_ok = true;  // the flash kernel: kv_local = (h + reserved) / group must hit a local KV head
        for (size_t t = 0; t < q.size(); ++t) {
            const uint64_t group = 12, reserved = q[t].begin - kv[t].begin * group;
            for (uint64_t h = 0; h < q[t].size(); ++h) {
                const uint64_t global_kv = (q[t].begin + h) / group, local = (h + reserved) / group;
                map_ok = map_ok && local < kv[t].size() && kv[t].begin + local == global_kv;
            }
        }
        check(map_ok, "every local query head maps to its own KV head through the descriptor's head offset");
        const auto sq = vs::split_for(c, "blk.3.attn_q.weight", 24 * 256 * 2, 2560, false);  // q + packed gate
        check(sq.mode == vs::Mode::Rows && str(sq.ranges) == "0-4096 4096-8192 8192-12288" && !sq.gap,
              "attn_q (q + gate packed, 512 rows per head) splits by heads: " + str(sq.ranges));
        const auto sk = vs::split_for(c, "blk.3.attn_k.weight", 2 * 256, 2560, false);
        check(str(sk.ranges) == "0-256 0-512 256-512", "attn_k rows follow the KV ranges: " + str(sk.ranges));
        const auto so = vs::split_for(c, "blk.3.attn_output.weight", 2560, 24 * 256, false);
        check(so.mode == vs::Mode::Cols && str(so.ranges) == "0-2048 2048-4096 4096-6144" && !so.gap,
              "attn_output K-split on the local query heads' columns: " + str(so.ranges));
        const auto up = vs::split_for(c, "blk.0.ffn_up_exps.weight", 640, 2560, false);
        const auto dn = vs::split_for(c, "blk.0.ffn_down_exps.weight", 2560, 640, false);
        check(up.mode == vs::Mode::Rows && dn.mode == vs::Mode::Cols && str(up.ranges) == str(dn.ranges),
              "expert FF rows of gate / up equal the K columns of down: " + str(up.ranges));
        const auto rt = vs::split_for(c, "blk.0.ffn_gate_inp.weight", 512, 2560, false);
        check(rt.mode == vs::Mode::Replicate, "the router is replicated (every rank needs every expert's logit)");
        check(vs::split_for(c, "output.weight", 151936, 2560, false).mode == vs::Mode::Replicate, "the head is replicated");
    }
    {  // dense GQA 32q / 8kv at TP=3 with bandwidth weights 34.61 / 30.71 / 34.68 %, Q4_K down (256-element blocks)
        bp::Description d;
        d.dims.n_q_heads = 32;
        d.dims.n_kv_heads = 8;
        d.dims.head_dim = 128;
        d.mixer.assign(2, bp::Mixer::Gqa);
        vs::Context c;
        c.dims = &d.dims;
        c.desc = &d;
        c.tp = 3;
        c.weights = {0.3461, 0.3071, 0.3468};
        c.ff_unit = 256;
        c.attn_out_block = 256;
        const auto q = vs::split_for(c, "blk.0.attn_q.weight", 4096, 4096, false);
        check(str(q.ranges) == "0-1536 1536-2560 2560-4096", "32q/8kv weighted: 12/8/12 query heads x 128: " + str(q.ranges));
        const auto dn = vs::split_for(c, "blk.0.ffn_down.weight", 4096, 12288, false);
        bool aligned = dn.mode == vs::Mode::Cols;
        uint64_t sum = 0;
        for (const auto& r : dn.ranges) {
            aligned = aligned && r.begin % 256 == 0 && (r.end % 256 == 0 || r.end == 12288);
            sum += r.size();
        }
        check(aligned && sum == 12288, "down K slices are 256-element (disk block) aligned and cover FF: " + str(dn.ranges));
        const auto o = vs::split_for(c, "blk.0.attn_output.weight", 4096, 4096, false);
        check(o.mode == vs::Mode::Cols && str(o.ranges) == str(q.ranges), "attn_output K slices equal the attn_q head rows");
    }

    // ---- GDN, qwen4exp Flash-Next: d 2560, 16 K groups x 128, 48 V heads x 128 (3 per group), conv kernel 4
    bp::Description gdn;
    gdn.dims.n_q_heads = 24;
    gdn.dims.n_kv_heads = 2;
    gdn.dims.head_dim = 256;
    gdn.dims.gdn_k_groups = 16;
    gdn.dims.gdn_v_heads = 48;
    gdn.dims.gdn_k_dim = 128;
    gdn.dims.gdn_v_dim = 128;
    gdn.dims.conv_kernel = 4;
    gdn.dims.d_model = 2560;
    gdn.dims.expert_ff = 640;
    gdn.mixer.assign(4, bp::Mixer::Gdn);
    gdn.mixer[3] = bp::Mixer::Gqa;
    {  // TP=3 at the rig's measured bandwidth shares
        vs::Context c;
        c.dims = &gdn.dims;
        c.desc = &gdn;
        c.tp = 3;
        c.weights = {0.3461, 0.3071, 0.3468};
        c.attn_out_block = 32;  // ssm_out is Q8_0 in the shipped 35B file
        std::string w;
        vs::GdnHeads gh;
        check(vs::gdn_heads(c, &gh, &w), "GDN 16 K groups / 48 V heads at TP=3 plans: " + w);
        check(str(gh.k_groups) == "0-5 5-10 10-16", "K groups 5/5/6 by bandwidth: " + str(gh.k_groups));
        check(covers_once(wrap(gh.k_groups), 16, &w), "every K group belongs to exactly one rank: " + w);
        check(strp(gh.v_heads) == "(0-5 16-21 32-37) (5-10 21-26 37-42) (10-16 26-32 42-48)",
              "V heads are one band per V slot (V head h -> K group h % 16): " + strp(gh.v_heads));
        check(covers_once(gh.v_heads, 48, &w), "every V head belongs to exactly one rank: " + w);

        const auto qkv = vs::split_for(c, "blk.0.attn_qkv.weight", 10240, 2560, false);
        check(qkv.mode == vs::Mode::Rows && qkv.multi_range() && !qkv.gap,
              "attn_qkv splits by K group and V head into several row ranges: " + qkv.why);
        check(strp(qkv.pieces) == "(0-640 2048-2688 4096-4736 6144-6784 8192-8832) "
                                 "(640-1280 2688-3328 4736-5376 6784-7424 8832-9472) "
                                 "(1280-2048 3328-4096 5376-6144 7424-8192 9472-10240)",
              "attn_qkv [q | k | v(3 bands)] per rank: " + strp(qkv.pieces));
        check(qkv.pieces[0][0].begin == 0 && qkv.pieces[0][1].begin == 2048 && qkv.pieces[0][2].begin == 4096,
              "attn_qkv is [q | k | v] contiguous (q 0-2048, k 2048-4096, v 4096-10240), not interleaved per group");
        check(split_covers_once(qkv, 3, 10240, &w), "the three attn_qkv slices cover every row exactly once: " + w);

        const auto conv = vs::split_for(c, "blk.0.ssm_conv1d.weight", 10240, 4, false);
        check(conv.mode == vs::Mode::Rows && strp(conv.pieces) == strp(qkv.pieces),
              "ssm_conv1d channels follow the q|k|v row pieces: " + strp(conv.pieces[0]));

        const auto out = vs::split_for(c, "blk.0.ssm_out.weight", 2560, 6144, false);
        check(out.mode == vs::Mode::Cols && out.multi_range() && !out.gap,
              "ssm_out K-splits on the local V heads' channels: " + out.why);
        check(strp(out.pieces) == "(0-640 2048-2688 4096-4736) (640-1280 2688-3328 4736-5376) "
                                  "(1280-2048 3328-4096 5376-6144)",
              "ssm_out K columns per rank: " + strp(out.pieces));
        check(split_covers_once(out, 3, 6144, &w), "ssm_out K columns cover every V channel exactly once: " + w);
        bool k_matches = true;
        for (uint32_t t = 0; t < 3; ++t) k_matches = k_matches && str(v_rows_of(qkv, t, 4096, 3)) == str(out.of_rank(t));
        check(k_matches, "the ssm_out K slice of every rank equals the V rows attn_qkv produces there (one AllReduce)");

        const auto gate = vs::split_for(c, "blk.0.attn_gate.weight", 6144, 2560, false);
        check(gate.mode == vs::Mode::Rows && strp(gate.pieces) == strp(out.pieces),
              "attn_gate rows are the same V head bands: " + strp(gate.pieces[0]));

        const auto al = vs::split_for(c, "blk.0.ssm_alpha.weight", 48, 2560, false);
        check(al.mode == vs::Mode::Rows && strp(al.pieces[0]) == "(0-5 16-21 32-37)",
              "ssm_alpha rows follow the V heads: " + strp(al.pieces[0]));
        const auto be = vs::split_for(c, "blk.0.ssm_beta.weight", 48, 2560, false);
        check(be.mode == vs::Mode::Rows && strp(be.pieces) == strp(al.pieces), "ssm_beta rows follow the V heads");
        const auto dt = vs::split_for(c, "blk.0.ssm_dt.bias", 48, 1, false);
        check(dt.mode == vs::Mode::Vector && strp(dt.pieces[0]) == "(0-5 16-21 32-37)" && !dt.gap,
              "ssm_dt.bias is a per-V-head vector split (a 1-D tensor is detected, no flag needed): " + strp(dt.pieces[0]));
        const auto sa = vs::split_for(c, "blk.0.ssm_a", 48, 1, true);
        check(sa.mode == vs::Mode::Vector && strp(sa.pieces) == strp(dt.pieces), "ssm_a is the same vector split");
        check(vs::split_for(c, "blk.0.ssm_norm.weight", 128, 1, true).mode == vs::Mode::Replicate &&
                  vs::split_for(c, "blk.0.ssm_norm.weight", 128, 1, true).gap == false,
              "ssm_norm (one gamma per V channel, shared by every head) is replicated");
    }
    {  // the same GDN geometry at TP=2 (weights of the two fastest cards)
        vs::Context c;
        c.dims = &gdn.dims;
        c.desc = &gdn;
        c.tp = 2;
        c.weights = {0.3461, 0.3468};
        std::string w;
        vs::GdnHeads gh;
        check(vs::gdn_heads(c, &gh, &w), "GDN 16 K / 48 V at TP=2 plans: " + w);
        check(str(gh.k_groups) == "0-8 8-16", "K groups 8/8: " + str(gh.k_groups));
        check(covers_once(gh.v_heads, 48, &w), "TP=2: every V head belongs to exactly one rank: " + w);
        const auto qkv = vs::split_for(c, "blk.0.attn_qkv.weight", 10240, 2560, false);
        check(split_covers_once(qkv, 2, 10240, &w), "TP=2: attn_qkv covers every row exactly once: " + w);
        check(strp(qkv.pieces[0]) == "(0-1024 2048-3072 4096-5120 6144-7168 8192-9216)",
              "TP=2 rank 0 [q|k|v(3 bands)]: " + strp(qkv.pieces[0]));
        const auto out = vs::split_for(c, "blk.0.ssm_out.weight", 2560, 6144, false);
        check(split_covers_once(out, 2, 6144, &w), "TP=2: ssm_out K columns cover every V channel once: " + w);
        const auto dt = vs::split_for(c, "blk.0.ssm_dt.bias", 48, 1, true);
        check(dt.mode == vs::Mode::Vector && strp(dt.pieces[1]) == "(8-16 24-32 40-48)",
              "TP=2: ssm_dt.bias rank 1 bands: " + strp(dt.pieces[1]));
    }
    {  // GDN, qwen4exp 35B-A3B (q4_35b): d 2048, 16 K groups x 128, 32 V heads x 128 (2 per group), gate packed
        bp::Description d;
        d.dims.n_q_heads = 16;
        d.dims.n_kv_heads = 2;
        d.dims.head_dim = 256;
        d.dims.gdn_k_groups = 16;
        d.dims.gdn_v_heads = 32;
        d.dims.gdn_k_dim = 128;
        d.dims.gdn_v_dim = 128;
        d.dims.conv_kernel = 4;
        d.mixer.assign(2, bp::Mixer::Gdn);
        vs::Context c;
        c.dims = &d.dims;
        c.desc = &d;
        c.tp = 3;
        c.weights = {0.3461, 0.3071, 0.3468};
        c.attn_out_block = 32;  // Q8_0
        std::string w;
        const auto qkv = vs::split_for(c, "blk.0.attn_qkv_gate.weight", 12288, 2048, false);
        check(qkv.mode == vs::Mode::Rows && !qkv.gap && qkv.pieces[0].size() == 6,
              "attn_qkv_gate packs [q | k | v | gate] = 12288 rows: " + qkv.why);
        check(strp(qkv.pieces[0]) == "(0-640 2048-2688 4096-4736 6144-6784 8192-8832 10240-10880)",
              "35B rank 0 rows (2 V bands at 4096 and the gate block at 8192): " + strp(qkv.pieces[0]));
        check(strp(qkv.pieces[2]) == "(1280-2048 3328-4096 5376-6144 7424-8192 9472-10240 11520-12288)",
              "35B rank 2 rows: " + strp(qkv.pieces[2]));
        check(split_covers_once(qkv, 3, 12288, &w), "35B: attn_qkv_gate covers every row exactly once: " + w);
        const auto conv = vs::split_for(c, "blk.0.ssm_conv1d.weight", 8192, 4, false);
        check(conv.mode == vs::Mode::Rows && !conv.gap && conv.pieces[1].size() == 4,
              "35B conv channels = [q|k|v] with no gate block: " + strp(conv.pieces[1]));
        const auto out = vs::split_for(c, "blk.0.ssm_out.weight", 2048, 4096, false);
        check(out.mode == vs::Mode::Cols && split_covers_once(out, 3, 4096, &w),
              "35B ssm_out K columns (Q8_0, 32-element blocks) cover every V channel once: " + w);
        const auto ba = vs::split_for(c, "blk.0.ssm_beta_alpha.weight", 64, 2048, false);
        check(ba.mode == vs::Mode::Rows && strp(ba.pieces[0]) == "(0-5 16-21 32-37 48-53)",
              "merged beta | alpha takes both blocks of the local V heads: " + strp(ba.pieces[0]));
        check(ba.pieces[0].size() == 4, "beta | alpha is 2 V slots x 2 blocks: " + std::to_string(ba.pieces[0].size()));
    }
    {  // the GDN geometries a TP=3 plan cannot express
        bp::Description d;
        d.dims.gdn_k_groups = 2;
        d.dims.gdn_v_heads = 8;
        d.dims.gdn_k_dim = 128;
        d.dims.gdn_v_dim = 128;
        d.mixer.assign(1, bp::Mixer::Gdn);
        vs::Context c;
        c.dims = &d.dims;
        c.desc = &d;
        c.tp = 3;
        const auto qkv = vs::split_for(c, "blk.0.attn_qkv.weight", 2 * 2 * 128 + 8 * 128, 2560, false);
        check(qkv.gap && qkv.why.find("cannot cover") != std::string::npos,
              "2 K groups over 3 ranks is a named gap, not a silent replication: " + qkv.why);
        d.dims.gdn_k_groups = 6;
        d.dims.gdn_v_heads = 32;  // 32 % 6 != 0
        const auto bad = vs::split_for(c, "blk.0.ssm_out.weight", 2560, 32 * 128, false);
        check(bad.gap && bad.why.find("multiple") != std::string::npos,
              "V heads that are not a multiple of the K groups are a named gap: " + bad.why);
    }
    {  // the shipped preview file: ssm_out is Q6_K (256-element blocks) and one V head is 128 columns
        vs::Context c;
        c.dims = &gdn.dims;
        c.desc = &gdn;
        c.tp = 3;
        c.weights = {0.3461, 0.3071, 0.3468};
        c.attn_out_block = 256;
        const auto out = vs::split_for(c, "blk.0.ssm_out.weight", 2560, 6144, false);
        check(out.gap && out.why.find("disk block") != std::string::npos,
              "a Q6_K ssm_out (256-element block) cannot take a 128-column V head slice: " + out.why);
    }

    // ---- MLA, hy_v4_flash: d 3072, 32 q heads, kv_lora 512, qk 192 nope + 64 rope, v head 256
    bp::Description mla;
    mla.dims.n_q_heads = 32;
    mla.dims.n_kv_heads = 1;
    mla.dims.head_dim = 0;
    mla.dims.q_lora = 1024;
    mla.dims.kv_lora = 512;
    mla.dims.qk_rope = 64;
    mla.dims.qk_nope = 192;
    mla.dims.v_head_dim = 256;
    mla.dims.d_model = 3072;
    mla.dims.hc_streams = 4;
    mla.dims.idx_heads = 16;
    mla.dims.idx_dim = 128;
    mla.mixer.assign(2, bp::Mixer::Mla);
    {
        vs::Context c;
        c.dims = &mla.dims;
        c.desc = &mla;
        c.tp = 3;
        c.weights = {0.3461, 0.3071, 0.3468};
        c.attn_out_block = 32;  // Q8_0
        std::string w;
        std::vector<Range> h;
        check(vs::mla_heads(c, &h, &w), "MLA 32 query heads at TP=3 plans: " + w);
        check(str(h) == "0-11 11-21 21-32", "query heads 11/10/11: " + str(h));
        const auto qb = vs::split_for(c, "blk.0.attn_q_b.weight", 32 * 256, 1024, false);
        check(qb.mode == vs::Mode::Rows && str(qb.ranges) == "0-2816 2816-5376 5376-8192" && !qb.gap,
              "attn_q_b rows by query head (nope 192 + rope 64 = 256 rows each): " + str(qb.ranges));
        const auto kb = vs::split_for(c, "blk.0.attn_k_b.weight", 32 * 192, 512, false);
        check(kb.mode == vs::Mode::Rows && str(kb.ranges) == "0-2112 2112-4032 4032-6144",
              "attn_k_b rows by query head (192 nope rows each): " + str(kb.ranges));
        const auto vb = vs::split_for(c, "blk.0.attn_v_b.weight", 32 * 256, 512, false);
        check(vb.mode == vs::Mode::Rows && str(vb.ranges) == str(qb.ranges), "attn_v_b rows by query head (256 each)");
        const auto o = vs::split_for(c, "blk.0.attn_output.weight", 3072, 32 * 256, false);
        check(o.mode == vs::Mode::Cols && str(o.ranges) == str(vb.ranges) && !o.gap,
              "attn_output K columns equal the attn_v_b head rows: " + str(o.ranges));
        const auto gate = vs::split_for(c, "blk.0.attn_gate.weight", 32 * 256, 3072, false);
        check(gate.mode == vs::Mode::Rows && str(gate.ranges) == str(vb.ranges), "the MLA gate rows are per V head");
        const auto sinks = vs::split_for(c, "blk.0.attn_sinks.weight", 32, 1, true);
        check(sinks.mode == vs::Mode::Vector && str(sinks.ranges) == "0-11 11-21 21-32" && !sinks.gap,
              "attn_sinks splits one sink per query head (a vector split, its input is not reduced): " + str(sinks.ranges));
        for (const char* n : {"attn_q_a.weight", "attn_q_a_norm.weight", "attn_kv_a_mqa.weight", "attn_kv_a_norm.weight"}) {
            const uint64_t rows = std::string(n) == "attn_q_a.weight" ? 1024 : std::string(n) == "attn_kv_a_mqa.weight" ? 576
                                 : std::string(n) == "attn_q_a_norm.weight" ? 1024 : 512;
            const auto r = vs::split_for(c, std::string("blk.0.") + n, rows, rows == 576 ? 3072 : 1, rows != 576);
            check(r.mode == vs::Mode::Replicate && !r.gap, std::string("the MLA latent is replicated: ") + n);
        }
        check(split_covers_once(qb, 3, 32 * 256, &w), "MLA q_b rows cover every head row exactly once: " + w);
    }
    {  // MLA at TP=2 and the geometries it cannot split
        vs::Context c;
        c.dims = &mla.dims;
        c.desc = &mla;
        c.tp = 2;
        std::string w;
        const auto qb = vs::split_for(c, "blk.0.attn_q_b.weight", 32 * 256, 1024, false);
        check(qb.mode == vs::Mode::Rows && str(qb.ranges) == "0-4096 4096-8192",
              "MLA at TP=2: 16/16 query heads: " + str(qb.ranges));
        check(split_covers_once(qb, 2, 32 * 256, &w), "MLA TP=2 covers every head row once: " + w);
        mla.dims.n_q_heads = 2;
        c.tp = 3;
        const auto bad = vs::split_for(c, "blk.0.attn_q_b.weight", 2 * 256, 1024, false);
        check(bad.gap && bad.why.find("cannot cover") != std::string::npos,
              "2 query heads over 3 ranks is a named gap: " + bad.why);
        mla.dims.n_q_heads = 32;
    }

    // ---- the replicated mixers: hyper-connections, PLE, Engram, indexer
    {
        vs::Context c;
        c.dims = &mla.dims;
        c.desc = &mla;
        c.tp = 3;
        c.weights = {0.3461, 0.3071, 0.3468};
        struct Role { const char* name; uint64_t rows, cols; bool vec; };
        const Role roles[] = {
            {"blk.0.hc_attn_fn.weight", 8, 12288, false},          // iHC (no low rank): W_fn -> 2 hc mixes
            {"blk.0.hc_attn_base.weight", 8, 1, true},
            {"blk.0.hc_ffn_fn.weight", 8, 12288, false},
            {"output_hc_fn.weight", 4, 12288, false},              // the global output mix
            {"blk.0.hc_attn_down.weight", 320, 10240, false},      // gated hc (qwen4exp): low-rank + inject
            {"blk.0.hc_attn_inject.weight", 4, 10240, false},
            {"blk.0.hc_attn_up.weight", 10240, 320, false},
            {"blk.1.ple_key.weight", 10240, 2560, false},
            {"blk.1.ple_value.weight", 2560, 2560, false},
            {"blk.1.ple_conv1d.weight", 10240, 4, false},
            {"blk.1.engram_kv.weight", 15360, 1536, false},
            {"blk.1.engram_kv_b.weight", 5, 3072, false},
            {"blk.1.engram_gate.weight", 4, 3072, false},
            {"blk.0.indexer.attn_k.weight", 128, 3072, false},
            {"blk.0.indexer.attn_q_b.weight", 2048, 1024, false},
            {"blk.0.indexer.proj.weight", 16, 3072, false},
            {"blk.0.indexer_compressor_value.weight", 128, 128, false},
            {"blk.0.indexer_compressor_gate.weight", 128, 128, false},
        };
        bool all_rep = true;
        std::string first_gap;
        for (const auto& r : roles) {
            const auto s = vs::split_for(c, r.name, r.rows, r.cols, r.vec);
            if (s.mode != vs::Mode::Replicate || s.gap) {
                all_rep = false;
                if (first_gap.empty()) first_gap = std::string(r.name) + ": " + s.why;
            }
        }
        check(all_rep, "hyper-connection / PLE / Engram / indexer are replicated, none is a gap: " + first_gap);
        const auto idx = vs::split_for(c, "blk.0.indexer.attn_q_b.weight", 2048, 1024, false);
        check(idx.why.find("selection") != std::string::npos || idx.why.find("same keys") != std::string::npos,
              "the indexer is replicated because its top-k must agree on every rank: " + idx.why);
    }

    std::printf("test_vm_split_policy: %d failure(s)\n", failures);
    return failures ? 1 : 0;
}
