// SPDX-License-Identifier: AGPL-3.0-only
// w29 Trap 4a: the mHC pre-mix is a ONE-STEP PIPELINE (model.py Block.forward / Transformer.forward):
//   attention hc_pre  <- the PREVIOUS block's ffn_pre   (identity one-hot [1,0,0,0] for the first block of a chain)
//   FFN hc_pre        <- THIS block's attn_pre
//   head hc_pre       <- the LAST block's ffn_pre
// A scalar dataflow walk over the lowered plan gives every produced coefficient a unique identity (so apre != fpre by
// construction: the old wiring that consumed a block's own apre / fpre cannot pass) and checks which one every HcReduce
// reads. CPU only, hermetic (a hand-built Ds41Spec, no checkpoint).
#include "core/vm_lower_ds41.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace vegajet;
using namespace vegajet::vmplan;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static std::vector<std::string> names(const std::string& list) {
    std::vector<std::string> v;
    std::stringstream ss(list);
    std::string t;
    while (std::getline(ss, t, ',')) if (!t.empty()) v.push_back(t);
    return v;
}
static std::string qualify(const std::string& n, int32_t layer) {
    if (n[0] == '$' || n[0] == '!') return n;
    return (layer < 0 ? std::string("H.") : "L" + std::to_string(layer) + ".") + n;
}

struct Use { std::string site; int32_t layer; std::string coeff; };

// Walks the plan in launch order. HcActScale mints a coefficient identity "<attn|ffn>_pre@<layer>"; HcReduce records what it reads.
static std::vector<Use> walk(const TokenPlan& p) {
    std::map<std::string, std::string> val;
    val["$premix0"] = "identity";
    std::vector<Use> uses;
    for (const Launch& l : p.launches)
        for (size_t i = 0; i < l.ops.size(); ++i) {
            if (i >= l.io.size() || l.io[i].empty()) continue;
            const size_t lt = l.io[i].find('<');
            const std::vector<std::string> w = names(l.io[i].substr(0, lt)), r = names(l.io[i].substr(lt + 1));
            if (l.ops[i] == vm::HcActScale && !w.empty()) {
                const std::string site = l.roles[i].find("hc_attn") != std::string::npos ? "attn" : "ffn";
                val[qualify(w[0], l.layer)] = site + "_pre@" + std::to_string(l.layer);
            } else if (l.ops[i] == vm::HcReduce && r.size() >= 2 && !w.empty()) {
                const std::string site = w[0] == "ac" ? "attn" : w[0] == "fc" ? "ffn" : "head";
                const auto it = val.find(qualify(r[1], l.layer));
                uses.push_back({site, l.layer, it == val.end() ? "<unwritten:" + r[1] + ">" : it->second});
            }
        }
    return uses;
}

static Ds41Spec fake_spec() {
    Ds41Spec S;
    S.toggles.dspark = true;  // this test exercises the 3 backbone + 1 DSpark MTP chain; the default is off
    S.cfg.n_layers = 3;
    S.hidden = 5120; S.heads = 64; S.head_dim = 512; S.rope = 64; S.q_lora = 1280; S.o_lora = 1024; S.o_groups = 8; S.window = 128;
    S.hc = 4; S.hc_iters = 20; S.hc_eps = 1e-6f; S.top_k = 6; S.n_experts = 384; S.mtp_top_k = 3; S.mtp_n_experts = 128;
    S.norm_topk_prob = true; S.route_scale = 1.5f; S.swiglu_limit = 10.0f;
    S.cand_block_size = 8; S.cand_topk_blocks = 2048; S.candidate_source = -1;
    for (int id = 0; id < 3; ++id) { Ds41LayerSpec L; L.id = id; L.t["attn_norm.weight"] = {}; S.layers.push_back(L); S.selection_backbone.push_back(id); }
    Ds41LayerSpec m; m.id = 0; m.mtp = true; m.t["attn_norm.weight"] = {}; S.layers.push_back(m); S.selection_mtp.push_back(0);
    return S;
}

int main() {
    const Ds41Spec S = fake_spec();
    const TokenPlan p = lower_ds41(S, Ds41Recipe::B, 1);
    const std::vector<Use> u = walk(p);
    // 3 backbone blocks x (attn + ffn) + 1 MTP block x 2 + head
    CHECK(u.size() == 3 * 2 + 2 + 1);
    const auto find = [&](const std::string& site, int32_t layer) -> std::string {
        for (const Use& x : u) if (x.site == site && x.layer == layer) return x.coeff;
        return "<none>";
    };
    const int32_t n = 3;  // MTP block 0 has plan layer index n_layers + 0
    CHECK(find("attn", 0) == "identity");          // first block: the seeded one-hot, never its own attn_pre
    CHECK(find("attn", 1) == "ffn_pre@0");         // previous block's FFN pre, not this block's attn_pre
    CHECK(find("attn", 2) == "ffn_pre@1");
    CHECK(find("ffn", 0) == "attn_pre@0");         // THIS block's attention pre, not its own ffn_pre
    CHECK(find("ffn", 1) == "attn_pre@1");
    CHECK(find("ffn", 2) == "attn_pre@2");
    CHECK(find("head", -1) == "ffn_pre@2");        // the LAST backbone block's ffn_pre
    CHECK(find("attn", n) == "identity");          // the DSpark chain re-seeds; it never reads the backbone's ffn_pre@2
    CHECK(find("ffn", n) == "attn_pre@" + std::to_string(n));
    // the seed is a host write (16 B one-hot), never produced by a launch
    bool seeded = false;
    for (const auto& h : p.host_writes) seeded |= h == "$premix0";
    CHECK(seeded);
    // sensitivity: the pre-w29 wiring (attention <- own apre, FFN <- own fpre, head unweighted) must be rejected by the same walk
    TokenPlan bad = p;
    for (Launch& l : bad.launches)
        for (size_t i = 0; i < l.ops.size(); ++i) {
            if (l.ops[i] != vm::HcReduce || i >= l.io.size()) continue;
            if (l.io[i].rfind("ac<", 0) == 0) l.io[i] = "ac<$hc,apre";
            if (l.io[i].rfind("fc<", 0) == 0) l.io[i] = "fc<$hc,fpre";
        }
    bool old_attn_passes = false, old_ffn_passes = false;
    for (const Use& x : walk(bad)) {
        if (x.site == "attn" && x.layer == 1) old_attn_passes = x.coeff == "ffn_pre@0";
        if (x.site == "ffn" && x.layer == 1) old_ffn_passes = x.coeff == "attn_pre@1";
    }
    CHECK(!old_attn_passes && !old_ffn_passes);  // apre != fpre, so the old wiring is told apart from the model.py pipeline
    // the collapse is the standalone hc_pre kernel everywhere (attention, FFN, head): 2 per block + 1
    uint32_t pre = 0, split = 0;
    for (const Launch& l : p.launches) { pre += l.tag == "hc_pre"; split += l.tag == "hc_split"; }
    CHECK(pre == 2 * 4 + 1 && split == 2 * 4);
    // ---- w29 s4b: TP geometry of the grouped wo_a (o_groups = 8): replicated mixer at TP=3, shardable only when it divides evenly
    {
        const auto mixer_ar = [](const TokenPlan& pl) {
            uint32_t n = 0;
            for (const Launch& l : pl.launches)
                for (size_t i = 0; i < l.ops.size(); ++i) n += l.ops[i] == vm::ArTile && i < l.io.size() && l.io[i] == "mo<mo";
            return n;
        };
        const auto has_role = [](const TokenPlan& pl, const char* r) {
            return std::find(pl.replicated_roles.begin(), pl.replicated_roles.end(), r) != pl.replicated_roles.end();
        };
        ::unsetenv("VEGAJET_REPLICATE_MIXER");
        CHECK(8 % 3 == 2);  // the reason
        const TokenPlan t3 = lower_ds41(S, Ds41Recipe::B, 3);
        CHECK(t3.replicate_mixer && mixer_ar(t3) == 0);                 // exact: every rank runs the whole attention half
        CHECK(has_role(t3, "attn_o_a.weight") && has_role(t3, "attn_o_b.weight") && has_role(t3, "attn_q_b.weight"));
        CHECK(ds41_replicate_mixer(S, 3) && ds41_replicate_mixer(S, 2) && !ds41_replicate_mixer(S, 1));
        const TokenPlan t1 = lower_ds41(S, Ds41Recipe::B, 1);
        CHECK(!t1.replicate_mixer && !has_role(t1, "attn_o_a.weight"));
        ::setenv("VEGAJET_REPLICATE_MIXER", "0", 1);                     // explicit opt-out of replication
        CHECK(ds41_replicate_mixer(S, 3));                              // ... still replicated: 3 does not divide the 8 groups
        CHECK(!ds41_replicate_mixer(S, 2) && !ds41_replicate_mixer(S, 4));  // 64 heads / 8 groups divide by 2 and 4
        const TokenPlan t2 = lower_ds41(S, Ds41Recipe::B, 2);
        CHECK(!t2.replicate_mixer && mixer_ar(t2) == 4);                // one mixer AllReduce per block (3 backbone + 1 DSpark)
        ::unsetenv("VEGAJET_REPLICATE_MIXER");
    }
    if (fails) { std::printf("test_mhc_pipeline_skew: %d FAIL\n", fails); return 1; }
    std::puts("test_mhc_pipeline_skew: PASS");
    return 0;
}
