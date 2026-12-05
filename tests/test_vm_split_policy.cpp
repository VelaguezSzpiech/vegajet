// SPDX-License-Identifier: AGPL-3.0-only
// TP split policy (core/vm_split_policy.hpp) on the real geometries: whole-head attention splits, KV replication
// at a rank boundary (Flash-Next 24q / 2kv at TP=3) with the flash kernel's head-offset mapping, FF rows vs down
// input columns agreeing, block-aligned K slices, replicated router / head, and named gaps.
#include "core/vm_split_policy.hpp"

#include <cstdio>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}
std::string str(const std::vector<vegajet::shard::Range>& r) {
    std::string s;
    for (const auto& x : r) s += (s.empty() ? "" : " ") + std::to_string(x.begin) + "-" + std::to_string(x.end);
    return s;
}
}  // namespace

int main() {
    namespace vs = vegajet::vmsplit;
    namespace bp = vegajet::blueprint;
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
        std::vector<vegajet::shard::Range> q, kv;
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
        const auto gdn = vs::split_for(c, "blk.0.attn_qkv.weight", 8192, 2560, false);
        check(gdn.gap, "a GDN projection is a named TP gap, not a silent cut: " + gdn.why);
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
    {  // MLA layers have no defined head split yet: a named gap
        bp::Description d;
        d.dims.n_q_heads = 32;
        d.dims.n_kv_heads = 1;
        d.mixer.assign(1, bp::Mixer::Mla);
        vs::Context c;
        c.dims = &d.dims;
        c.desc = &d;
        c.tp = 3;
        check(vs::split_for(c, "blk.0.attn_output.weight", 3072, 8192, false).gap, "MLA attn_output is a named gap");
    }
    std::printf("test_vm_split_policy: %d failure(s)\n", failures);
    return failures ? 1 : 0;
}
