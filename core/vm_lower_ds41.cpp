// SPDX-License-Identifier: AGPL-3.0-only
// DeepSeek-V4.1-Flash-1214 lowering; contract in core/vm_lower_ds41.hpp. References: the checkpoint's own
// inference/model.py (Block, Attention, Compressor, Indexer, Gate, Engram, DSparkBlock) and config.json.
#include "core/vm_lower_ds41.hpp"
#include "core/vjpack_manifest.hpp"
#include "core/ds41_defaults.hpp"
#include "core/ds41_trunk_mega_env.hpp"
#include "core/ds41_dspark_dloop.hpp"
#include "core/ds41_verify_tree.hpp"

#include "core/dspark_shortlist.hpp"
#include "core/ds41_woa_tp3.hpp"
#include "core/ds41_shard_attn_tp3.hpp"
#include "ops/kernels/vj_ds41_engram_gather.hpp"
#include "core/ds41_woa_w4.hpp"
#include "core/ds41_dspark_q2.hpp"
#include "core/vm_dataflow.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "models/ds41_names.hpp"
#include "ops/kernels/vj_ds41_hc_mega.hpp"
#include "ops/kernels/vj_dspark_straight_abi.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <set>
#include <sstream>

namespace vegajet::vmplan {
namespace {

using vm::Opcode;
namespace g = ::ds41::guards;

// w29 Trap 5: DSpark (mtp.0/1/2) standalone tags, the two M dispatch paths and the Markov/confidence metadata.
namespace dmtp {
inline constexpr const char* kTagMainTap = "mtp_main_tap";
inline constexpr const char* kTagMainProj = "mtp_main_proj";
inline constexpr const char* kTagDraftEmbed = "mtp_draft_embed";
inline constexpr const char* kTagPrefillSeed = "mtp_prefill_seed";
inline constexpr const char* kTagMainKv = "mtp_main_kv";
inline constexpr const char* kTagInvRope = "mtp_inv_rope";
inline constexpr const char* kTagAttnM4 = "mtp_attn_m4";
inline constexpr const char* kTagAttnM6 = "mtp_attn_m6";
inline constexpr const char* kTagFfnM4 = "mtp_ffn_m4";
inline constexpr const char* kTagFfnM6 = "mtp_ffn_m6";
inline constexpr const char* kTagMarkovEmbed = "mtp_markov_embed";
inline constexpr const char* kTagMarkovFull = "mtp_markov_full_tp";
inline constexpr const char* kTagMarkovShortlist = "mtp_markov_shortlist_tp";
inline constexpr const char* kTagHeadCollapse = "mtp_head_collapse";
inline constexpr const char* kTagHeadNorm = "mtp_head_norm";
inline constexpr const char* kTagHeadBase = "mtp_head_base";
inline constexpr const char* kTagConfidence = "mtp_confidence";
// Two template/kernel dispatch paths for the DSpark block (DIAGNOSIS): M <= 4 fits the 12 KB LDS row-tile template
// (8 KB fixed + M * 512 bf16 columns = 1 KB/row -> M=4 is exactly 12288 B); M = 5..6 needs the split-row M6 template.
inline constexpr uint32_t kSmallMaxM = 4u;
inline constexpr uint32_t kLargeMaxM = 6u;
inline constexpr uint32_t kSmallLdsMax = 12u * 1024u;
inline constexpr uint32_t kShortlistRows = 32768u;  // w21 32K shortlist, lossless for a drafter
// DSparkAttention is compress_ratio == 0 -> model.py Attention.__init__ takes the else branch: plain adjacent-pair RoPE,
// theta 10000, original_seq_len 0 (NO YaRN; the YaRN block in config.json only applies to ratio > 0 backbone layers).
inline constexpr double kPlainRopeTheta = 10000.0;
inline constexpr double kPlainRopeFactor = 0.0;
inline constexpr double kPlainRopeOriginalSeqLen = 0.0;
inline uint32_t lds_bytes(uint32_t m) { return 8192u + m * 512u * 2u; }
inline bool small_path(uint32_t m) { return m >= 1u && m <= kSmallMaxM && lds_bytes(m) <= kSmallLdsMax; }
inline uint32_t first_rank_rows(uint64_t rows, uint32_t tp) {
    return static_cast<uint32_t>(tp ? rows / tp + (rows % tp ? 1u : 0u) : rows);
}
inline uint32_t env_shortlist_rows() {
    return dspark::armed_path().empty() ? 0u : kShortlistRows;
}
}  // namespace dmtp

// ---------------------------------------------------------------------------------------------- selection / config
bool parse_list(const std::string& s, uint32_t max_exclusive, std::vector<int>* out, std::string* err) {
    out->clear();
    if (s == "none" || s.empty()) return true;
    if (s == "all") {
        for (uint32_t i = 0; i < max_exclusive; ++i) out->push_back(static_cast<int>(i));
        return true;
    }
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        const size_t dash = tok.find('-');
        int a = 0, b = 0;
        try {
            a = std::stoi(tok.substr(0, dash));
            b = dash == std::string::npos ? a : std::stoi(tok.substr(dash + 1));
        } catch (...) {
            if (err) *err = "bad layer list '" + s + "'";
            return false;
        }
        if (a < 0 || b < a || static_cast<uint32_t>(b) >= max_exclusive) {
            if (err) *err = "layer range '" + tok + "' outside the checkpoint (0.." + std::to_string(max_exclusive) + ")";
            return false;
        }
        for (int i = a; i <= b; ++i) out->push_back(i);
    }
    std::sort(out->begin(), out->end());
    out->erase(std::unique(out->begin(), out->end()), out->end());
    return true;
}

const json::Value* jget(const json::Value* v, const char* k) { return v && v->is_object() ? v->get(k) : nullptr; }

// Alias table (w29 s3.1/s3.3): a key is a list of spellings, HF text_config first, the checkpoint's inference/config.json second.
using Keys = std::initializer_list<const char*>;

double cnum(const SafetensorsSet& s, Keys ks, double dflt = 0.0) {
    for (const char* k : ks) {
        double v = 0;
        if (s.config_num(k, v)) return v;
    }
    return dflt;
}
double cnum(const SafetensorsSet& s, const char* k, double dflt = 0.0) { return cnum(s, Keys{k}, dflt); }

std::vector<int> cints(const SafetensorsSet& s, Keys ks) {
    for (const char* k : ks) {
        std::vector<int64_t> v;
        if (!s.config_int_array(k, v)) continue;
        std::vector<int> r;
        for (int64_t x : v) r.push_back(static_cast<int>(x));
        return r;
    }
    return {};
}
std::vector<int> cints(const SafetensorsSet& s, const char* k) { return cints(s, Keys{k}); }

bool toggle_on(const char* (*gv)(const char*), const char* name) {
    const char* v = gv ? gv(name) : std::getenv(name);
    if (!v || !*v) return true;
    const std::string t(v);
    return !(t == "0" || t == "off" || t == "false" || t == "no");
}
// Opt-in toggle (default 0): only an explicit 1 / on / true / yes enables it. VJ_DS41_DSPARK / VJ_DS41_HC_FUSED /
// VJ_DS41_RING_FUSE / VJ_DS41_ROPE_FUSE use this so the default Raw M=1 plan is untouched.
bool toggle_opt_in(const char* (*gv)(const char*), const char* name) {
    const char* v = gv ? gv(name) : std::getenv(name);
    if (!v || !*v) return false;
    const std::string t(v);
    return !(t == "0" || t == "off" || t == "false" || t == "no");
}

Ds41Tensor tensor_of(const SafetensorsSet& s, const StTensor& t) {
    Ds41Tensor o;
    o.dtype = t.dtype;
    o.rows = t.n_dims >= 2 ? t.ne[0] : 1;
    o.cols = t.n_dims >= 2 ? t.ne[1] : t.ne[0];
    o.src_bytes = t.n_bytes;
    if (const StTensor* sc = s.scale_of(t.name)) o.src_bytes += sc->n_bytes;
    // two FP4 codes per stored I8 byte (decode rule of tools/vj_fp8_pack normalize_packed_fp4)
    if (t.dtype == "I8" && s.scale_of(t.name)) o.cols *= 2;
    return o;
}

// ---------------------------------------------------------------------------------------------- activation format
// A quantised activation has one representation per consumer family: GemvQ8Dp4a reads int8 codes + one scale per block,
// the Dot8 family (GemvQ4Dot8 / Q3 / Q2) reads packed int4 codes + float2{scale, scale * sum(codes)} (vm::Sub4Activation).
// The producer (QuantizeF32 / ActMulQ8 / ArResRmsQ8) must emit exactly what its consumers read, so the flag is derived from
// the dataflow of this plan -- never from a value name -- and a value read by both families is a named gap, not a guess.
std::vector<std::string> io_names(const std::string& list) {
    std::vector<std::string> v;
    std::stringstream ss(list);
    std::string t;
    while (std::getline(ss, t, ',')) {
        while (!t.empty() && (t[0] == '$' || t[0] == '!')) t.erase(0, 1);
        if (!t.empty()) v.push_back(t);
    }
    return v;
}
bool is_dot8_family(vm::Opcode o) { return o == vm::GemvQ4Dot8 || o == vm::GemvQ3Dot8 || o == vm::GemvQ2Dot8; }
bool is_quant_producer(vm::Opcode o) { return o == vm::QuantizeF32 || o == vm::ActMulQ8 || o == vm::ArResRmsQ8; }

}  // namespace

void assign_activation_formats(TokenPlan& p, std::vector<std::string>* conflicts) {
    for (size_t li = 0; li < p.launches.size(); ++li) {
        Launch& l = p.launches[li];
        l.flags.resize(l.ops.size(), 0u);
        for (size_t i = 0; i < l.ops.size(); ++i) {
            if (!is_quant_producer(l.ops[i]) || i >= l.io.size()) continue;
            const size_t lt = l.io[i].find('<');
            if (lt == std::string::npos) continue;
            const std::vector<std::string> w = io_names(l.io[i].substr(0, lt));
            if (w.empty()) continue;
            bool dot8 = false, other = false;
            // Values are layer-scoped, not launch-scoped: frq (read behind the router launch) and qq (read by the Index launch
            // and the second attention half) have their consumers in LATER launches of the layer. Scan until the value is
            // rewritten or the layer ends.
            bool live = true;
            for (size_t lj = li; live && lj < p.launches.size() && p.launches[lj].layer == l.layer; ++lj) {
                const Launch& c = p.launches[lj];
                for (size_t j = lj == li ? i + 1 : 0; live && j < c.ops.size() && j < c.io.size(); ++j) {
                    const size_t rt = c.io[j].find('<');
                    if (rt == std::string::npos) continue;
                    if (is_gemv_op(c.ops[j]))
                        for (const std::string& r : io_names(c.io[j].substr(rt + 1)))
                            if (r == w[0]) (is_dot8_family(c.ops[j]) ? dot8 : other) = true;
                    for (const std::string& o : io_names(c.io[j].substr(0, rt)))
                        if (o == w[0]) live = false;
                }
            }
            if (dot8 && other) {
                if (conflicts) conflicts->push_back(w[0]);
            } else if (dot8) {
                l.flags[i] |= vm::Sub4Activation;
            }
        }
    }
}

namespace {
}  // namespace

const char* recipe_name(Ds41Recipe r) {
    switch (r) {
        case Ds41Recipe::Verbatim: return "verbatim";
        case Ds41Recipe::B: return "b";
        case Ds41Recipe::BTrunkW4: return "b-trunk-w4";
        case Ds41Recipe::DTrunkW4: return "d-trunk-w4";
    }
    return "?";
}
bool parse_recipe(const std::string& s, Ds41Recipe* out) {
    for (Ds41Recipe r : {Ds41Recipe::Verbatim, Ds41Recipe::B, Ds41Recipe::BTrunkW4, Ds41Recipe::DTrunkW4})
        if (s == recipe_name(r)) { *out = r; return true; }
    return false;
}

namespace {
float topp_from_env(const char* (*gv)(const char*)) {
    const char* v = gv ? gv("VEGAJET_DS41_TOPP") : std::getenv("VEGAJET_DS41_TOPP");
    if (!v || !*v) return 0.0f;
    const std::string s(v);
    if (s == "0" || s == "off" || s == "false" || s == "no") return 0.0f;
    char* end = nullptr;
    const float p = std::strtof(v, &end);
    if (end == v) return 0.0f;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0') return 0.0f;
    if (!(p > 0.0f) || p >= 1.0f) return 0.0f;  // 0 = off, 1 = full top_k (no tail skip)
    return p;
}
uint32_t max_experts_from_env(const char* (*gv)(const char*)) {
    const char* v = gv ? gv("VEGAJET_DS41_MAX_EXPERTS") : std::getenv("VEGAJET_DS41_MAX_EXPERTS");
    if (!v || !*v) return 6u;
    const std::string s(v);
    if (s == "off" || s == "false" || s == "no") return 6u;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v) return 6u;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0') return 6u;
    if (n < 1 || n > 6) return 6u;  // default 6: uncapped routed top-k
    return static_cast<uint32_t>(n);
}
}  // namespace

std::vector<int> parse_hybrid_q2_layers(const std::string& csv) {
    // Q2_SENSITIVITY_REPORT.md ranks each backbone layer by its worst routed gate/up cosine (min(w1, w3),
    // the two matrices VJ_DS41_HYBRID_Q2_LAYERS transcodes to VJ_Q2_DOT8; w2 stays VJ_Q3_DOT8).  The
    // existing 13-layer preset is exactly the top 13 of this order.  `auto<N>` selects the N cleanest
    // backbone layers from this table (N = 1..40), so auto12 / auto16 / auto20 / auto22 are reproducible.
    static constexpr int kCleanest[40] = {
        39, 10, 15, 38, 6, 31, 11, 37, 19, 13, 20, 3, 1, 14, 33, 5, 36, 30, 22, 24,
        16, 29, 27, 18, 8, 17, 35, 26, 12, 21, 0, 28, 25, 34, 32, 23, 7, 9, 2, 4};
    std::vector<int> out;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        const size_t b = tok.find_first_not_of(" \t\r\n");
        if (b == std::string::npos) continue;
        const size_t e = tok.find_last_not_of(" \t\r\n");
        const std::string t = tok.substr(b, e - b + 1);
        if (t.empty() || t == "none" || t == "off" || t == "false" || t == "no") continue;
        auto parse_int = [](const std::string& s, int* out) -> bool {
            if (s.empty()) return false;
            char* end = nullptr;
            const long v = std::strtol(s.c_str(), &end, 10);
            if (end == s.c_str() || *end != '\0' || v < 0 || v > 2147483647L) return false;
            *out = static_cast<int>(v);
            return true;
        };
        if (t.rfind("auto", 0) == 0) {
            int n = 0;
            if (!parse_int(t.substr(4), &n) || n < 1 || n > 40) continue;
            for (int i = 0; i < n; ++i) out.push_back(kCleanest[i]);
            continue;
        }
        const size_t dash = t.find('-');
        int a = -1, c = -1;
        if (dash == std::string::npos) {
            if (!parse_int(t, &a)) continue;
            c = a;
        } else {
            if (!parse_int(t.substr(0, dash), &a) || !parse_int(t.substr(dash + 1), &c) || c < a) continue;
        }
        if (c - a > 65535) continue; // bound expansion of malformed environment ranges
        for (int i = a; ; ++i) {
            out.push_back(i);
            if (i == c) break;
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

bool ds41_hybrid_q2_layer(const Ds41Spec& spec, int layer) {
    return std::find(spec.toggles.hybrid_q2_layers.begin(), spec.toggles.hybrid_q2_layers.end(), layer) !=
           spec.toggles.hybrid_q2_layers.end();
}

Ds41Toggles ds41_toggles_from_env(const char* (*gv)(const char*)) {
    Ds41Toggles t;
    t.hc = toggle_on(gv, "VJ_DS41_HC");
    t.aux = toggle_on(gv, "VJ_DS41_AUX");
    t.olora = toggle_on(gv, "VJ_DS41_OLORA");
    t.kvring = toggle_on(gv, "VJ_DS41_KVRING");
    t.router = toggle_on(gv, "VJ_DS41_ROUTER");
    t.cand = toggle_on(gv, "VJ_DS41_CAND");
    t.dspark = toggle_opt_in(gv, "VJ_DS41_DSPARK");  // default 0: Raw M=1 / backbone untouched
    t.dspark_fast_draft = toggle_opt_in(gv, "VJ_DS41_DSPARK_FAST_DRAFT");  // default 0: standard DSpark path
    t.dspark_head_q2 = toggle_opt_in(gv, "VJ_DS41_DSPARK_HEAD_Q2");  // default 0: 2-bit DSpark draft head copy
    t.dspark_ultra_v2 = toggle_opt_in(gv, "VJ_DS41_DSPARK_ULTRA_V2");
    t.dspark_v4 = toggle_opt_in(gv, "VJ_DS41_DSPARK_V4");
    t.dspark_ultra_v5 = toggle_opt_in(gv, "VJ_DS41_DSPARK_ULTRA_V5");
    t.dspark_ultra_v6 = toggle_opt_in(gv, "VJ_DS41_DSPARK_ULTRA_V6");
    // A standalone M12 request also needs the V3 Top2 head. Respect explicit
    // parent opt-outs, including when pack-default injection is disabled.
    const bool m12 = ds41tree::tree_verify_requested(gv ? gv("VJ_DS41_DSPARK_M12_TREE") :
                                                       std::getenv("VJ_DS41_DSPARK_M12_TREE"));
    const bool tree_v3 = m12 && t.dspark && toggle_on(gv, "VJ_DS41_DSPARK_STRAIGHT") &&
                         toggle_on(gv, "VJ_DS41_DSPARK_ULTRA_DRAFT") && toggle_on(gv, "VJ_DS41_DSPARK_ULTRA_V3");
    t.dspark_ultra_v3 = tree_v3 || t.dspark_ultra_v6 || t.dspark_ultra_v5 || t.dspark_v4 ||
                        toggle_opt_in(gv, "VJ_DS41_DSPARK_ULTRA_V3");
    t.dspark_markov_conf = toggle_opt_in(gv, "VJ_DS41_DSPARK_MARKOV_CONF");
    t.dspark_shard_attn = toggle_opt_in(gv, "VJ_DS41_DSPARK_SHARD_ATTN");
    t.dspark_ultra_draft = t.dspark_ultra_v2 || t.dspark_ultra_v3 || toggle_opt_in(gv, "VJ_DS41_DSPARK_ULTRA_DRAFT");
    t.dspark_straight = t.dspark_ultra_draft || toggle_opt_in(gv, "VJ_DS41_DSPARK_STRAIGHT");
    t.dspark_w4_mtp = toggle_opt_in(gv, "VJ_DS41_DSPARK_W4_MTP");    // default 0: W4 transcode of mtp FP8 weights
    t.dspark_q2_experts = ds41_dspark_q2::q2_experts_env_on(gv);     // default 0: Q3->Q2 mtp routed experts
    t.dspark_max_experts = ds41_dspark_q2::max_experts_from_env(gv); // default 3: cap DSpark mtp.0/1/2 top-k
    t.engram = toggle_on(gv, "VJ_DS41_ENGRAM");
    {  // opt-in: only an explicit 1 / on / true / yes arms it
        const char* v = gv ? gv("VJ_DS41_K7_MOE") : std::getenv("VJ_DS41_K7_MOE");
        t.k7_moe = v && *v && (!std::strcmp(v, "1") || !std::strcmp(v, "on") || !std::strcmp(v, "true") || !std::strcmp(v, "yes"));
    }
    {  // opt-in: unset / empty / "0" / "off" / "false" / "no" keep the v1 bytecode GEMVs
        const char* v = gv ? gv("VJ_DS41_TRUNK_GEMV") : std::getenv("VJ_DS41_TRUNK_GEMV");
        t.trunk_gemv = v && *v && !(std::string(v) == "0" || std::string(v) == "off" || std::string(v) == "false" || std::string(v) == "no");
    }
    t.trunk_ultra = toggle_opt_in(gv, "VJ_DS41_TRUNK_ULTRA");
    t.shard_engram_and_tail = toggle_opt_in(gv, "VJ_DS41_SHARD_ENGRAM_AND_TAIL");
    t.shard_engram_kv = toggle_opt_in(gv, "VJ_DS41_SHARD_ENGRAM_KV");
    if (t.shard_engram_and_tail) { t.shard_engram_kv = true; t.tail_fuse = true; }
    t.fuse_qkv = toggle_opt_in(gv, "VJ_DS41_FUSE_QKV");  // default 0 until A/B verified; needs VJ_DS41_TRUNK_GEMV=1
    const char* dual_rms = gv ? gv("VJ_DS41_FUSE_DUAL_QKV_RMS") : std::getenv("VJ_DS41_FUSE_DUAL_QKV_RMS");
    t.fuse_dual_qkv_rms = dual_rms && std::strcmp(dual_rms, "1") == 0;
    const char* dual_rms_v2 = gv ? gv("VJ_DS41_FUSE_DUAL_RMS_V2") : std::getenv("VJ_DS41_FUSE_DUAL_RMS_V2");
    const char* qkv_rms = gv ? gv("VJ_DS41_FUSE_QKV_RMS") : std::getenv("VJ_DS41_FUSE_QKV_RMS");
    t.fuse_dual_rms_v2 = (dual_rms_v2 && std::strcmp(dual_rms_v2, "1") == 0) ||
                        (qkv_rms && std::strcmp(qkv_rms, "1") == 0);
    {  // VJ_DS41_ROUTER_GEMV is opt-in (default 0), same explicit truthy spellings
        const char* v = gv ? gv("VJ_DS41_ROUTER_GEMV") : std::getenv("VJ_DS41_ROUTER_GEMV");
        t.router_gemv = v && *v && (!std::strcmp(v, "1") || !std::strcmp(v, "on") || !std::strcmp(v, "true") || !std::strcmp(v, "yes"));
    }
    t.hc_fused = toggle_opt_in(gv, "VJ_DS41_HC_FUSED");
    t.hc_pre_fast = toggle_opt_in(gv, "VJ_DS41_HC_PRE_FAST");
    t.hc_pre_v2 = toggle_opt_in(gv, "VJ_DS41_HC_PRE_V2");
    t.router_fused = toggle_opt_in(gv, "VJ_DS41_ROUTER_FUSED");  // default 0 until A/B verified; single-pass norm+GEMV+Top-K
    t.router_super = toggle_opt_in(gv, "VJ_DS41_ROUTER_SUPER");
    t.router_onepass = toggle_opt_in(gv, "VJ_DS41_ROUTER_ONEPASS");
    t.router_136_ultra = toggle_opt_in(gv, "VJ_DS41_ROUTER_136_ULTRA");  // default 0: 136e/top6 fused raw-logits + DPP
    t.fuse_boundary = toggle_opt_in(gv, "VJ_DS41_FUSE_BOUNDARY");
    t.hc_mega = toggle_opt_in(gv, "VJ_DS41_HC_MEGA");
    t.hc_boundary_v3 = toggle_opt_in(gv, "VJ_DS41_HC_BOUNDARY_V3");
    t.hc_mega_v2 = toggle_opt_in(gv, "VJ_DS41_HC_MEGA_V2");
    t.fuse_attn_boundary = toggle_opt_in(gv, "VJ_DS41_FUSE_ATTN_BOUNDARY");
    {  // VJ_DS41_K7_HC_POST is opt-in (default 0), same explicit truthy spellings as VJ_DS41_K7_MOE
        const char* v = gv ? gv("VJ_DS41_K7_HC_POST") : std::getenv("VJ_DS41_K7_HC_POST");
        t.k7_hc_post = v && *v && (!std::strcmp(v, "1") || !std::strcmp(v, "on") || !std::strcmp(v, "true") || !std::strcmp(v, "yes"));
    }
    t.k7_fuse_q = toggle_opt_in(gv, "VJ_DS41_K7_FUSE_Q");
    const char* gu = gv ? gv("VJ_DS41_FITQ_GU_FUSE") : std::getenv("VJ_DS41_FITQ_GU_FUSE");
    // EP3 uses seven ordered full-width stages, never the TP-only 768 fusions.
    const bool fuse_gu = gu && std::string(gu) == "1";
    const char* ep3 = gv ? gv("VJ_DS41_MOE_EP3") : std::getenv("VJ_DS41_MOE_EP3");
    t.fitq_gu_fuse = fuse_gu && (!ep3 || std::strcmp(ep3,"1"));
    const char* ultra_env = gv ? gv("VJ_DS41_K7_ULTRA") : std::getenv("VJ_DS41_K7_ULTRA");
    t.k7_ultra = ultra_env && std::strcmp(ultra_env, "1") == 0;
    const char* v3_env = gv ? gv("VJ_DS41_K7_V3") : std::getenv("VJ_DS41_K7_V3");
    t.k7_v3 = v3_env && std::strcmp(v3_env, "1") == 0;
    const char* k7_v2 = gv ? gv("VJ_DS41_K7_V2") : std::getenv("VJ_DS41_K7_V2");
    t.k7_v2 = k7_v2 && std::strcmp(k7_v2, "1") == 0;
    t.verify_dedup = toggle_on(gv, "VJ_DS41_VERIFY_DEDUP");  // default ON; explicit 0/off/false/no = serial A/B control
    t.fuse_wo_q = toggle_opt_in(gv, "VJ_DS41_FUSE_WO_Q");
    t.ring_fuse = toggle_opt_in(gv, "VJ_DS41_RING_FUSE");
    t.woa_tp3 = woa_tp3::env_on(gv);
    t.shard_attn_tp3 = shard_attn_tp3::env_on(gv);
    t.trunk_all_w4 = woa_w4::trunk_all_env_on(gv);
    t.woa_w4 = woa_w4::env_on(gv);  // WOA_W4 || TRUNK_ALL_W4 umbrella
    t.qkv_w4 = woa_w4::qkv_env_on(gv);  // QKV_W4 || TRUNK_ALL_W4 umbrella
    {  // opt-in: unset / empty / "0" / "off" / "false" / "no" keep the tiny RmsF32 launches inside the bytecode VM
        const char* v = gv ? gv("VJ_DS41_RMS_QUANT") : std::getenv("VJ_DS41_RMS_QUANT");
        t.rms_quant = v && *v && !(std::string(v) == "0" || std::string(v) == "off" || std::string(v) == "false" || std::string(v) == "no");
    }
    t.fuse_rope_ring = toggle_opt_in(gv, "VJ_DS41_FUSE_ROPE_RING");
    const char* chain = gv ? gv("VJ_DS41_FUSE_ATTN_CHAIN") : std::getenv("VJ_DS41_FUSE_ATTN_CHAIN");
    t.fuse_attn_chain = chain && std::strcmp(chain, "1") == 0;
    t.rope_fuse = toggle_opt_in(gv, "VJ_DS41_ROPE_FUSE");
    t.fast_prefill = ds41_fast_prefill_on(gv);
    // The scalar Engram gather has one RX slot per rank, not M slots.
    // Bind full KV weights on every rank for the wide plan (including its
    // subsequent decode). Never elide a gather on an already sharded plan.
    // VJ_PREFILL_SPLIT_ENGRAM=1 keeps the split weights: the wide path gathers in groups of 12 rows (prefill_chunk_ds41).
    if (t.fast_prefill && toggle_opt_in(gv, "VJ_DS41_BATCH_TRUNK") && !toggle_opt_in(gv, "VJ_PREFILL_SPLIT_ENGRAM")) t.shard_engram_kv = false;
    const char* verify = gv ? gv("VEGAJET_DS41_VERIFY") : ds41_verify_setting();
    if (gv && !verify && (m12 || toggle_opt_in(gv, "VJ_DS41_VERIFY_M12"))) verify = "12";
    const char* sol = gv ? gv("VJ_DS41_VERIFY_SOL_V2") : std::getenv("VJ_DS41_VERIFY_SOL_V2");
    const bool mega = toggle_opt_in(gv, "VJ_DS41_VERIFY_TRUNK_MEGA") || vjtm::post_only(gv);
    if ((mega || (sol && !std::strcmp(sol, "1"))) && verify && *verify && std::strcmp(verify, "0")) {
        // Request canonical producers without changing the model's weight
        // precision. Non-W4A8 pairs remain unfused at packet selection.
        if (mega) {
            t.verify_trunk_mega = true;
            t.trunk_gemv = t.rms_quant = t.hc_fused = t.hc_mega = t.fuse_wo_q = true;
        }
        // Expose the dual descriptor to the M-token promoter. The decode-only
        // last-arrival QKV+RMS descriptor would serialize M complete GEMVs.
        t.fuse_qkv = true;
        t.fuse_dual_qkv_rms = t.fuse_dual_rms_v2 = false;
    }
    const bool scalar = !t.dspark && (!verify || !*verify || !std::strcmp(verify, "0"));
    // Only the scalar path executes H128. Grouped verify can recover its
    // bank from either scalar down descriptor and emits its own stages 5+6.
    const char* down = gv ? gv("VJ_DS41_FITQ_DOWN_H128") : std::getenv("VJ_DS41_FITQ_DOWN_H128");
    const char* raw_down = gv ? gv("VJ_DS41_FITQ_RAW_DOWN_H128") : std::getenv("VJ_DS41_FITQ_RAW_DOWN_H128");
    t.fitq_raw_down_h128 = raw_down && !std::strcmp(raw_down, "1");
    const bool batch = toggle_opt_in(gv, "VJ_DS41_FITQ_VERIFY_BATCH");
    // Raw requests select the H128 route directly, never the verify descriptor.
    t.fitq_down_h128 = t.fitq_gu_fuse && (t.fitq_raw_down_h128 ? scalar && !batch :
                       (scalar || batch) && down && !std::strcmp(down, "1"));
    const char* overlap = gv ? gv("VJ_DS41_RAW_WOB_AR_OVERLAP") : std::getenv("VJ_DS41_RAW_WOB_AR_OVERLAP");
    const char* wob59 = gv ? gv("VJ_DS41_RAW_WOB_MEGA_59") : std::getenv("VJ_DS41_RAW_WOB_MEGA_59");
    t.raw_wob_ar_overlap = scalar && ((overlap && !std::strcmp(overlap, "1")) || (wob59 && !std::strcmp(wob59, "1")));
    t.raw_sol_v2 = t.raw_wob_ar_overlap || (scalar && toggle_opt_in(gv, "VJ_DS41_RAW_SOL_V2"));
    if (scalar && t.raw_sol_v2 && t.fitq_down_h128 && !batch) {
        t.fitq_raw_fuse_in = toggle_opt_in(gv, "VJ_DS41_FITQ_RAW_FUSE_IN");
        t.fitq_raw_fuse_bridge = toggle_opt_in(gv, "VJ_DS41_FITQ_RAW_FUSE_BRIDGE");
    }
    t.raw_650 = t.raw_sol_v2 || (scalar && toggle_opt_in(gv, "VJ_DS41_RAW_650GBS"));
    t.raw_mega = t.raw_sol_v2 || (scalar && toggle_opt_in(gv, "VJ_DS41_RAW_MEGA_FUSE"));
    t.raw_idx_fuse = scalar && toggle_opt_in(gv, "VJ_DS41_RAW_IDX_FUSE");
    t.ikey_mx4 = toggle_opt_in(gv, "VJ_DS41_IKEY_MXFP4");
    if (t.raw_mega) {
        t.router_super = t.fuse_dual_rms_v2 = t.fuse_attn_chain = true;
        t.hc_mega = t.fuse_wo_q = t.fuse_rope_ring = true;
    }
    t.fast_head = toggle_opt_in(gv, "VJ_DS41_FAST_HEAD");
    t.head_q2_screen = toggle_opt_in(gv, "VJ_DS41_HEAD_Q2_SCREEN");
    t.fast_misc = toggle_opt_in(gv, "VJ_DS41_FAST_MISC");
    t.zero_vm_blocks = toggle_opt_in(gv, "VJ_DS41_ZERO_VM_BLOCKS");
    t.kv_comp_fuse = toggle_opt_in(gv, "VJ_DS41_KV_COMP_FUSE");
    t.fuse_router_logits_r3k6 = toggle_opt_in(gv, "VJ_DS41_FUSE_ATTN_PRE");
    if (t.zero_vm_blocks) t.trunk_gemv = true;  // zero-VM block elimination routes the trunk / index / engram GEMVs through trunk_gemv_b
    t.topp = topp_from_env(gv);
    t.max_experts = max_experts_from_env(gv);
    {
        const char* v = gv ? gv("VJ_DS41_HYBRID_Q2_LAYERS") : std::getenv("VJ_DS41_HYBRID_Q2_LAYERS");
        t.hybrid_q2_layers = v ? parse_hybrid_q2_layers(v) : std::vector<int>{};
        v = gv ? gv("VJ_DS41_Q2_MOE_LAYERS") : std::getenv("VJ_DS41_Q2_MOE_LAYERS");
        if (v) t.q2_moe_layers = parse_hybrid_q2_layers(v);
        v = gv ? gv("VJ_DS41_Q2_DOWN") : std::getenv("VJ_DS41_Q2_DOWN");
        t.q2_down = !t.q2_moe_layers.empty() && v && !std::strcmp(v, "1");
        if (!t.q2_moe_layers.empty()) t.k7_moe = true;
    }
    return t;
}

bool ds41_fast_prefill_on(const char* (*gv)(const char*)) {
    const auto get = [&](const char* name) -> const char* {
        return gv ? gv(name) : std::getenv(name);
    };
    const char* v = get("VJ_DS41_FAST_PREFILL");
    if (!v || !*v) v = get("VEGAJET_DS41_FAST_PREFILL");
    if (!v || !*v) return false;
    const std::string t(v);
    return !(t == "0" || t == "off" || t == "false" || t == "no");
}

bool load_ds41_spec(const SafetensorsSet& s, const std::string& layers, const std::string& mtp, Ds41Spec& o,
                    std::string* err) {
    o = Ds41Spec{};
    const json::Value* root = s.config();
    if (!root) { if (err) *err = "no config.json beside the checkpoint"; return false; }
    const json::Value* tc = jget(root, "text_config");
    const json::Value* cfg = tc ? tc : root;
    g::Ds41Config& c = o.cfg;
    c.n_layers = static_cast<uint32_t>(cnum(s, {"num_hidden_layers", "n_layers"}));
    c.n_mtp_layers = static_cast<uint32_t>(cnum(s, {"num_nextn_predict_layers", "n_mtp_layers"}));
    c.dim = static_cast<uint32_t>(cnum(s, {"hidden_size", "dim"}));
    c.dspark_block_size = static_cast<uint32_t>(cnum(s, "dspark_block_size"));
    c.window_size = static_cast<uint32_t>(cnum(s, {"sliding_window", "window_size"}));
    c.rope_head_dim = static_cast<uint32_t>(cnum(s, {"qk_rope_head_dim", "rope_head_dim"}));
    c.rope_theta = cnum(s, "rope_theta");
    c.compress_rope_theta = cnum(s, "compress_rope_theta");
    if (const json::Value* rs = jget(cfg, "rope_scaling")) {
        const json::Value* f = jget(rs, "factor");
        const json::Value* of = jget(rs, "original_max_position_embeddings");
        const json::Value* bf = jget(rs, "beta_fast");
        const json::Value* bs = jget(rs, "beta_slow");
        c.rope_factor = f && f->is_number() ? f->num : 0.0;
        c.original_seq_len = of && of->is_number() ? static_cast<uint32_t>(of->num) : 0;
        c.beta_fast = bf && bf->is_number() ? static_cast<uint32_t>(bf->num) : 0;
        c.beta_slow = bs && bs->is_number() ? static_cast<uint32_t>(bs->num) : 0;
    } else {  // inference/config.json spells the YaRN block flat
        c.rope_factor = cnum(s, "rope_factor");
        c.original_seq_len = static_cast<uint32_t>(cnum(s, "original_seq_len"));
        c.beta_fast = static_cast<uint32_t>(cnum(s, "beta_fast"));
        c.beta_slow = static_cast<uint32_t>(cnum(s, "beta_slow"));
    }
    c.route_scale = cnum(s, {"routed_scaling_factor", "route_scale"});
    c.swiglu_limit = cnum(s, "swiglu_limit");
    c.norm_eps = cnum(s, {"rms_norm_eps", "norm_eps"});
    if (const json::Value* v = jget(cfg, "norm_topk_prob")) {
        c.norm_topk_prob_present = true;
        c.norm_topk_prob = v->type == json::Value::Type::Bool ? v->b : false;
    }
    if (!c.norm_topk_prob_present)
        if (const json::Value* v = jget(root, "norm_topk_prob")) {
            c.norm_topk_prob_present = true;
            c.norm_topk_prob = v->type == json::Value::Type::Bool ? v->b : false;
        }
    for (const char* k : {"scoring_func", "score_func"})
        if (const json::Value* v = jget(cfg, k); v && v->is_string()) { c.score_func = v->str; break; }
    if (c.score_func.empty())  // the checkpoint config carries it under score_func; flat configs at the root too
        for (const char* k : {"scoring_func", "score_func"})
            if (const json::Value* v = jget(root, k); v && v->is_string()) { c.score_func = v->str; break; }
    c.compress_ratios = cints(s, "compress_ratios");
    c.kv_source_layers = cints(s, {"kv_source_layer_ids", "kv_source_layers"});
    c.index_source_layers = cints(s, {"index_source_layer_ids", "index_source_layers"});
    const std::vector<int> engram_layers = cints(s, "engram_layer_ids");
    {
        double cs = -1;
        o.candidate_source = (s.config_num("candidate_source_layer_id", cs) || s.config_num("candidate_source_layer", cs)) ? static_cast<int>(cs) : -1;
    }

    o.cand_topk_blocks = static_cast<uint32_t>(cnum(s, "candidate_topk_blocks"));
    o.cand_block_size = static_cast<uint32_t>(cnum(s, "candidate_block_size"));
    o.hc_iters = static_cast<uint32_t>(cnum(s, "hc_sinkhorn_iters"));
    o.hc_eps = static_cast<float>(cnum(s, "hc_eps", 1e-6));
    // model.py ModelArgs.norm_topk_prob defaults to True when the checkpoint config does not carry the key
    o.norm_topk_prob = c.norm_topk_prob_present ? c.norm_topk_prob : true;
    o.toggles = ds41_toggles_from_env();
    o.mtp_n_experts = static_cast<uint32_t>(cnum(s, "dspark_n_routed_experts"));
    o.hidden = c.dim;
    o.heads = static_cast<uint32_t>(cnum(s, {"num_attention_heads", "n_heads"}));
    o.head_dim = static_cast<uint32_t>(cnum(s, "head_dim"));
    o.rope = c.rope_head_dim;
    o.q_lora = static_cast<uint32_t>(cnum(s, "q_lora_rank"));
    o.o_lora = static_cast<uint32_t>(cnum(s, "o_lora_rank"));
    o.o_groups = static_cast<uint32_t>(cnum(s, "o_groups"));
    o.window = c.window_size;
    o.idx_heads = static_cast<uint32_t>(cnum(s, "index_n_heads"));
    o.idx_dim = static_cast<uint32_t>(cnum(s, "index_head_dim"));
    o.idx_topk = static_cast<uint32_t>(cnum(s, "index_topk"));
    o.hc = static_cast<uint32_t>(cnum(s, "hc_mult"));
    o.top_k = static_cast<uint32_t>(cnum(s, {"num_experts_per_tok", "n_activated_experts"}));
    o.n_experts = static_cast<uint32_t>(cnum(s, "n_routed_experts"));
    o.mtp_top_k = static_cast<uint32_t>(cnum(s, {"dspark_num_experts_per_tok", "dspark_n_activated_experts"}));
    // w29 Trap 5: real config carries dspark_markov_rank, dspark_noise_token_id and dspark_target_layer_ids.
    o.dspark_markov_rank = static_cast<uint32_t>(cnum(s, "dspark_markov_rank", 256));
    o.dspark_noise_token_id = static_cast<uint32_t>(cnum(s, "dspark_noise_token_id"));
    {
        std::vector<int64_t> tv;
        if (s.config_int_array("dspark_target_layer_ids", tv)) {
            for (int64_t x : tv) o.dspark_target_layer_ids.push_back(static_cast<int>(x));
            std::sort(o.dspark_target_layer_ids.begin(), o.dspark_target_layer_ids.end());
            o.dspark_target_layer_ids.erase(std::unique(o.dspark_target_layer_ids.begin(), o.dspark_target_layer_ids.end()),
                                            o.dspark_target_layer_ids.end());
        }
    }
    o.engram_cols = static_cast<uint32_t>((cnum(s, "engram_max_ngram_size") - 1) * cnum(s, "engram_n_heads"));
    o.engram_head_dim = static_cast<uint32_t>(cnum(s, "engram_head_dim"));
    o.vocab = static_cast<uint32_t>(cnum(s, "vocab_size"));
    o.swiglu_limit = static_cast<float>(c.swiglu_limit);
    o.route_scale = static_cast<float>(c.route_scale);
    // The day-one config audit is diagnostic only. A missing scale otherwise
    // becomes zero on *every* packed layer, including the dynamic verify ABI.
    // Validate the trained backbone contract before lowering (not DSpark's K).
    if (c.score_func != "sqrtsoftplus" || !o.norm_topk_prob || o.top_k != 6 || c.route_scale != 1.5) {
        if (err) *err = "DS4.1 backbone requires sqrtsoftplus, norm_topk_prob, top_k=6 and route_scale=1.5";
        return false;
    }
    if (!c.n_layers || !c.dim || c.compress_ratios.size() != c.n_layers + c.n_mtp_layers) {
        if (err) *err = "config.json does not carry a consistent layer table (n_layers / hidden_size / compress_ratios)";
        return false;
    }
    if (!parse_list(layers, c.n_layers, &o.selection_backbone, err) ||
        !parse_list(mtp, c.n_mtp_layers, &o.selection_mtp, err))
        return false;
    if (!o.toggles.dspark) o.selection_mtp.clear();  // VJ_DS41_DSPARK=0: backbone only

    // layer shells
    const auto shell = [&](int id, bool is_mtp) {
        Ds41LayerSpec L;
        L.id = id;
        L.mtp = is_mtp;
        const int gid = is_mtp ? static_cast<int>(c.n_layers) + id : id;
        L.ratio = c.compress_ratios[static_cast<size_t>(gid)];
        L.kv_source = !is_mtp && g::contains(c.kv_source_layers, id);
        L.index_source = !is_mtp && g::contains(c.index_source_layers, id);
        L.engram = !is_mtp && g::contains(engram_layers, id);
        const int sh = g::classify_layer(c, gid);
        L.shape = sh < 0 ? g::MlaShape::Count : static_cast<g::MlaShape>(sh);
        return L;
    };
    std::map<std::pair<bool, int>, size_t> at;
    for (int id : o.selection_backbone) { at[{false, id}] = o.layers.size(); o.layers.push_back(shell(id, false)); }
    for (int id : o.selection_mtp) { at[{true, id}] = o.layers.size(); o.layers.push_back(shell(id, true)); }

    // one pass over the whole checkpoint: name-map audit + the selected blocks' inventory
    for (const StTensor& t : s.tensors()) {
        ++o.n_tensors;
        ds41::Name n;
        if (!ds41::classify(t.name, n)) {
            if (o.unknown.size() < 16) o.unknown.push_back(t.name);
            continue;
        }
        ++o.n_classified;
        ++o.per_group[ds41::group_name(n.group)];
        if (n.group == ds41::Group::Vision) { ++o.n_vision; continue; }
        if (n.scale) {
            ++o.n_scales;
            std::string w = t.name.substr(0, t.name.size() - 6) + ".weight";
            if (s.tensor(w)) ++o.n_scales_resolved;
            continue;  // folded into its weight's src_bytes through scale_of()
        }
        if (n.layer < 0 && n.mtp < 0) { o.global[n.role] = tensor_of(s, t); continue; }
        const auto it = at.find({n.mtp >= 0, n.mtp >= 0 ? n.mtp : n.layer});
        if (it == at.end()) continue;
        Ds41LayerSpec& L = o.layers[it->second];
        if (n.expert >= 0) {
            ++L.experts_present;  // counted once per expert below
            const int k = n.role == "ffn_gate_exps.weight" ? 0 : n.role == "ffn_down_exps.weight" ? 1 : 2;
            if (!L.expert[k].rows) L.expert[k] = tensor_of(s, t);
            if (k != 0) --L.experts_present;
            continue;
        }
        L.t[n.role] = tensor_of(s, t);
    }
    for (const Ds41LayerSpec& L : o.layers)
        if (L.t.empty()) {
            if (err) *err = std::string(L.mtp ? "mtp." : "layers.") + std::to_string(L.id) + " has no tensors in this checkpoint";
            return false;
        }
    return true;
}

// ------------------------------------------------------------------------------------------------------------ lowering
namespace {

struct B {
    Launch l;
    B(Kernel k, int32_t layer, const char* tag = "") { l.kernel = k; l.layer = layer; l.tag = tag; }
    struct Op { Opcode op; std::string role, io; };
    void phase(std::initializer_list<Op> ops) {
        if (!l.ops.empty()) {
            l.ops.push_back(vm::GridBarrier);
            l.roles.emplace_back();
            l.io.emplace_back();
            l.activation_layout.push_back(ActivationLayout::Unknown);
        }
        for (const Op& o : ops) {
            l.ops.push_back(o.op);
            l.roles.push_back(o.role);
            l.io.push_back(o.io);
            l.activation_layout.push_back(ActivationLayout::Unknown);
        }
    }
};

}  // namespace

bool ds41_replicate_mixer(const Ds41Spec& S, uint32_t tp) {
    if (tp <= 1) return false;
    const char* rep_env = std::getenv("VEGAJET_REPLICATE_MIXER");
    const bool force_rep = rep_env && rep_env[0] != '\0' && std::string(rep_env) != "0";
    const bool force_shard = rep_env && std::string(rep_env) == "0";
    const bool even = S.o_groups && S.heads % tp == 0 && S.o_groups % tp == 0 && (uint64_t(S.o_groups) * S.o_lora) % tp == 0 &&
                      (uint64_t(S.heads) * S.head_dim) % tp == 0;
    return force_rep || !even || !force_shard;
}

// The checkpoint plan describes a whole noise block. VM GEMVs operate on a single
// row, so materialize the row dependencies before binding. In particular every
// block KV must be visible before the first non-causal query is evaluated.
bool expand_dspark(TokenPlan& p, std::string* why, uint32_t verify_rows) {
    namespace ds = vjdsparkstraight;
    bool straightened = false;
    auto fail = [&](const char* msg) { if (why) *why = msg; return false; };
    std::vector<Launch> out;
    auto& src = p.launches;
    auto row = [](Launch l, unsigned m, bool tile = false, bool independent = false) {
        l.attrs["draft_row"] = m;
        for (auto& io : l.io) {
            for (size_t i = 0; i < io.size();) {
                size_t end = io.find_first_of(",<", i);
                if (end == std::string::npos) end = io.size();
                const auto name = io.substr(i, end - i);
                if ((independent && !name.empty() && name.front() != '$') || name == "$mhc" || name == "$mfpre" || name == "apre" || name == "apost" ||
                    name == "acomb" || name == "qh" || name == "dhead_x" || name == "logits_all" ||
                    (tile && (name == "arq" || name == "ars" || name == "o" || name == "ob" || name == "oa" || name == "mo"))) {
                    auto suffix = "_" + std::to_string(m);
                    io.insert(end, suffix);
                    end += suffix.size();
                }
                i = end + 1;
            }
        }
        return l;
    };
    for (size_t i = 0; i < src.size();) {
        const auto& l = src[i];
        if (!l.attrs.count("mtp_stage")) { out.push_back(l); ++i; continue; }
        const unsigned M = unsigned(l.attrs.at("m_block"));
        if (!M || M > 6) return fail("invalid DSpark row count");
        // Every non-causal attention needs ALL block keys/values. Only the last
        // stage's output rows beyond the verifier's proposal budget are dead.
        // M12 needs both the standalone block store (scratch seeding) and the
        // fused V3 Markov Top2 heads. Only lower the attention body as V2.
        const bool m12 = verify_rows == vjds41tree::kMaxRows && M == ds41tree::kBlock &&
                         l.attrs.count("dspark_ultra_v3") && ds41tree::m12_tree_on();
        const bool dloop = !m12 && M >= dsparkdloop::kWidth && M <= 5 && l.attrs.count("dspark_ultra_draft") &&
                           dsparkdloop::config(verify_rows).stages >= 2;
        // DLoop rebinds the V2 attention/store ABI for its scratch window.
        const bool v3 = M <= 5 && !dloop && l.attrs.count("dspark_ultra_v3") &&
                        !(m12 && l.tag == dmtp::kTagPrefillSeed);
        const unsigned outputs = dloop ? dsparkdloop::kWidth : verify_rows >= 2 ? std::min(M, verify_rows - 1) : M;
        const std::string h_prefix = (dloop || m12) ? "$dhead_x" : "dhead_x";
        const std::string logits_prefix = dloop ? "$logits_all" : "logits_all";
        if ((l.tag == dmtp::kTagMarkovEmbed || l.tag == dmtp::kTagMarkovFull ||
             l.tag == dmtp::kTagMarkovShortlist) && unsigned(l.attrs.at("step")) >= outputs) {
            ++i;
            continue;
        }
        auto emit = [&](B b, const Launch& base) -> Launch& {
            b.l.attrs = base.attrs;
            if (!v3) b.l.attrs.erase("dspark_ultra_v3");
            out.push_back(std::move(b.l));
            return out.back();
        };
        const bool straight = l.attrs.count("dspark_straight");
        straightened |= straight;
        auto direct = [&](B b, const Launch& base, ds::Kind kind) -> Launch& {
            b.l.kernel = Kernel::Ds41Aux;
            auto& dst = emit(std::move(b), base);
            dst.attrs[ds::kKind] = kind;
            return dst;
        };
        auto append = [](B& dst, Opcode op, const std::string& role, const std::string& io) {
            dst.l.ops.push_back(op);
            dst.l.roles.push_back(role);
            dst.l.io.push_back(io);
            dst.l.activation_layout.push_back(ActivationLayout::Unknown);
        };
        const bool ultra_batch = M <= 5 && l.attrs.count("dspark_ultra_draft");
        auto merge_rows = [&](size_t start, unsigned count) {
            if (!ultra_batch || count < 2) return;
            auto& first = out[start];
            first.attrs["draft_batch"] = count;
            for (size_t j=start+1; j<start+count; ++j) {
                const auto& next = out[j];
                // A collective has one spatial epoch, not one epoch per token.
                const size_t from = first.tag == vmds41::kTagHcPostArFused ? next.ops.size()-1 : 0;
                auto extend = [from](auto& dst, const auto& src) { dst.insert(dst.end(), src.begin()+from, src.end()); };
                extend(first.ops, next.ops); extend(first.io, next.io);
                extend(first.roles, next.roles); extend(first.activation_layout, next.activation_layout);
            }
            out.resize(start+1);
        };
        auto seed_projection = [&](const char* tag, const Launch& base, Opcode op, const std::string& role,
                                   const std::string& qio, const std::string& gio,
                                   const std::string& norm, const std::string& nio) {
            B q(Kernel::Ds41Aux, l.layer, "mtp_seed_quant"), g(Kernel::Ds41Aux, l.layer, tag), n(Kernel::Ds41Aux, l.layer, "mtp_seed_norm");
            q.phase({{vm::QuantizeF32, "", qio}});
            g.phase({{op, role, gio}});
            n.phase({{vm::RmsF32, norm, nio}});
            direct(q, base, ds::Quant).attrs["verify_seed"] = 1;
            direct(g, base, ds::Dense).attrs["verify_seed"] = 1;
            direct(n, base, ds::Norm).attrs["verify_seed"] = 1;
        };
        auto rope = [&](const std::string& x, unsigned offset, int sign) {
            B b(Kernel::Ds41Csa, l.layer, vmds41::kTagCsaRope);
            b.phase({{vm::QkNormRopeKv, "", x + "<" + x}});
            auto& rot = emit(b, l);
            rot.attrs["draft_offset"] = offset;
            rot.attrs["sign"] = sign;
            rot.attrs["dim"] = l.attrs.at("D");
        };
        if (l.tag == dmtp::kTagMainProj) {
            B mp(Kernel::Ffn, l.layer, l.tag.c_str());
            mp.phase({{vm::QuantizeF32, "", "mpq,mps<$main_hidden"}});
            mp.phase({{l.ops.front(), l.roles.front(), "mp<mpq,mps"}});
            mp.phase({{vm::RmsF32, "mtp_main_norm.weight", "$dspark_main_x<mp"}});
            if (straight)
                seed_projection(l.tag.c_str(), l, Opcode(l.ops.front()), l.roles.front(), "mpq,mps<$main_hidden",
                                "mp<mpq,mps", "mtp_main_norm.weight", "$dspark_main_x<mp");
            else emit(mp, l).attrs["verify_seed"] = 1;
        } else if (l.tag == dmtp::kTagDraftEmbed) {
            for (unsigned m = 0; m < M; ++m) out.push_back(row(l, m));
            merge_rows(out.size()-M, M);
        } else if (l.tag == dmtp::kTagPrefillSeed) {
            size_t end = i + 1;
            while (end < src.size() && src[end].layer == l.layer && src[end].tag != dmtp::kTagHeadCollapse) ++end;
            size_t mk = i + 1, qb = end;
            for (size_t j = i + 1; j < end; ++j) {
                if (src[j].tag == dmtp::kTagMainKv) mk = j;
                if (src[j].attrs.count("non_causal_block_self")) qb = j;
            }
            if (mk <= i + 1 || qb <= mk || qb + 1 >= end || src[qb + 1].tag != dmtp::kTagInvRope)
                return fail("incomplete DSpark attention stage");
            // The same main row seeds prefill and advances decode. Never store it twice.
            B kv(Kernel::Mla, l.layer, dmtp::kTagMainKv);
            kv.phase({{vm::QuantizeF32, "", "mkq,mks<$dspark_main_x"}});
            kv.phase({{src[mk].ops.front(), "attn_kv.weight", "mkv<mkq,mks"}});
            kv.phase({{vm::RmsF32, "attn_kv_norm.weight", "mkvn<mkv"}});
            const size_t seed = out.size();
            if (straight)
                seed_projection(dmtp::kTagMainKv, l, Opcode(src[mk].ops.front()), "attn_kv.weight", "mkq,mks<$dspark_main_x",
                                "mkv<mkq,mks", "attn_kv_norm.weight", "mkvn<mkv");
            else emit(kv, l);
            rope("mkvn", 0, 1);
            for (size_t j = mk + 1; j < qb; ++j) out.push_back(src[j]);
            for (size_t j = seed; j < out.size(); ++j) out[j].attrs["verify_seed"] = 1;
            const bool last = end < src.size() && src[end].tag == dmtp::kTagHeadCollapse;
            const unsigned queries = last ? outputs : M;
            if (straight) {
                if (M > vjds41spec::kRopeMultiMax) return fail("DSpark straight exceeds the independent RoPE task budget");
                // Move only independent row work. Every query still sees all M keys;
                // give tile operands distinct names so the arena keeps them alive.
                if (mk != i + 3 || src[i+1].tag != vmds41::kTagHcPreFused)
                    return fail("DSpark straight requires fused attention HC pre");
                const bool batch = ultra_batch;
                // Transpose row-major chains. Keep every operand visible to the
                // arena, including temporaries, until its last batched consumer.
                auto transpose = [&](size_t start, unsigned rows) {
                    if (!batch || rows < 2) return;
                    const size_t stride = (out.size() - start) / rows;
                    std::vector<Launch> chain(std::make_move_iterator(out.begin()+start), std::make_move_iterator(out.end()));
                    out.resize(start);
                    for (size_t j = 0; j < stride; ++j) {
                        for (unsigned m = 0; m < rows; ++m) out.push_back(std::move(chain[m*stride+j]));
                        merge_rows(out.size()-rows, rows);
                    }
                };
                const size_t pre_start = out.size();
                const auto& qkv = src[i+2];
                const auto op_of = [](const Launch& u, const char* role) {
                    const auto it = std::find(u.roles.begin(), u.roles.end(), role);
                    return it == u.roles.end() ? vm::GridBarrier : Opcode(u.ops[it - u.roles.begin()]);
                };
                const Opcode qa_op = op_of(qkv, "attn_q_a.weight"), kv_op = op_of(qkv, "attn_kv.weight");
                if (qa_op == vm::GridBarrier || kv_op == vm::GridBarrier)
                    return fail("DSpark straight missing Q/KV projections");
                B qa(Kernel::Ds41Aux, l.layer, "mtp_qa"), bk(Kernel::Ds41Aux, l.layer, "mtp_block_kv"),
                  qr(Kernel::Ds41Aux, l.layer, "mtp_q_norm"), kr(Kernel::Ds41Aux, l.layer, "mtp_kv_norm"),
                  qt(Kernel::Ds41Aux, l.layer, "mtp_qb");
                for (unsigned m = 0; m < M; ++m) {
                    const auto s = "_" + std::to_string(m);
                    auto hc = row(src[i+1], m, true, batch);
                    if (m >= queries)
                        for (auto& io : hc.io) if (io.rfind("apre_", 0) == 0)
                            io = "!apre" + s + ",!apost" + s + ",!acomb" + s + "<amx" + (batch ? s : "");
                    out.push_back(std::move(hc));
                    append(bk, kv_op, "attn_kv.weight", "kv" + s + "<arq" + s + ",ars" + s);
                    append(kr, vm::RmsF32, "attn_kv_norm.weight", "kvn" + s + "<kv" + s);
                    if (m >= queries) continue;
                    append(qa, qa_op, "attn_q_a.weight", "qr" + s + "<arq" + s + ",ars" + s);
                    append(qr, vm::RmsF32, "attn_q_a_norm.weight", "qn" + s + "<qr" + s);
                    append(qt, Opcode(src[qb].ops.front()), "attn_q_b.weight", "qh" + s + "<qq" + s + ",qs" + s);
                }
                transpose(pre_start, M);
                const auto pair = [&](B& q, B& kv, ds::Kind kind) {
                    const size_t split = q.l.ops.size();
                    if (batch) {
                        for (size_t j=0; j<kv.l.ops.size(); ++j)
                            append(q, Opcode(kv.l.ops[j]), kv.l.roles[j], kv.l.io[j]);
                        direct(q, qkv, kind).attrs["draft_pair_split"] = split;
                    } else {
                        direct(q, qkv, kind);
                        direct(kv, qkv, kind);
                    }
                };
                pair(qa, bk, ds::Dense);
                append(qr, vm::GridBarrier, "", "");
                for (unsigned m = 0; m < queries; ++m) {
                    const auto s = "_" + std::to_string(m);
                    append(qr, vm::QuantizeF32, "", "qq" + s + ",qs" + s + "<qn" + s);
                }
                pair(qr, kr, ds::Norm);
                direct(qt, src[qb], ds::Dense);
                const auto rope_tile = [&](const char* value, unsigned n, int sign) {
                    B b(Kernel::Ds41Csa, l.layer, vmds41::kTagCsaRopeFused);
                    for (unsigned m = 0; m < n; ++m) {
                        const auto x = value + std::string("_") + std::to_string(m);
                        append(b, vm::QkNormRopeKv, "", x + "<" + x);
                    }
                    auto& r = emit(b, l);
                    r.attrs["draft_rope_rows"] = n;
                    r.attrs["ntasks"] = n;
                    r.attrs["sign"] = sign;
                };
                if (!v3) rope_tile("qh", queries, 1);
                if (l.attrs.count("dspark_ultra_draft")) {
                    if (v3 && src[qb].ops.front() == vm::GemvQ4Dot8) {
                        auto& qbl = out.back();
                        for (unsigned m = 0; m < M; ++m) {
                            qbl.ops.push_back(vm::PagedKvStore);
                            qbl.roles.push_back("");
                            qbl.io.push_back("<kvn_" + std::to_string(m));
                            qbl.activation_layout.push_back(ActivationLayout::Unknown);
                        }
                        qbl.attrs["dspark_qb_store"] = M;
                    } else {
                        B store(Kernel::Ds41KvRing, l.layer, "mtp_block_store_batch");
                        for (unsigned m = 0; m < M; ++m)
                            append(store, vm::PagedKvStore, "", "<kvn_" + std::to_string(m));
                        emit(store, l);
                    }
                } else {
                    rope_tile("kvn", M, 1);
                    for (unsigned m = 0; m < M; ++m) {
                        const auto s = "_" + std::to_string(m);
                        B store(Kernel::Ds41KvRing, l.layer, "mtp_block_store");
                        store.phase({{vm::PagedKvStore, "", "<kvn" + s}});
                        emit(store, l).attrs["draft_row"] = m;
                    }
                }
                const size_t wob = qb + 4;
                if (wob + 1 >= end || src[qb+2].tag != vmds41::kTagBf16 || src[qb+3].tag != vmds41::kTagWoA ||
                    src[wob].ops.size() != 3 || src[wob].roles.back() != "attn_o_b.weight" ||
                    (src[wob+1].tag != vmds41::kTagHcPostArFused && src[wob+1].tag != vmds41::kTagHcPost))
                    return fail("DSpark straight requires standalone wo_a and HC post");
                B oq(Kernel::Ds41Aux, l.layer, "mtp_ob_quant"), ob(Kernel::Ds41Aux, l.layer, "mtp_ob");
                if (l.attrs.count("dspark_ultra_draft")) {
                    B att(Kernel::Ds41CsaAttn, l.layer, "mtp_attention_batch");
                    for (unsigned m = 0; m < queries; ++m) {
                        const auto s = "_" + std::to_string(m);
                        append(att, vm::LatentAttention, "attn_sinks.weight", "o" + s + "<qh" + s);
                    }
                    emit(att, l);
                } else for (unsigned m = 0; m < queries; ++m) {
                    const auto s = "_" + std::to_string(m);
                    B att(Kernel::Ds41CsaAttn, l.layer, "mtp_attention");
                    att.phase({{vm::LatentAttention, "attn_sinks.weight", "o" + s + "<qh" + s}});
                    emit(att, l);
                }
                if (!v3) rope_tile("o", queries, -1);
                const bool batch_woa = queries <= 5 && src[qb+3].attrs.count("draft_woa_w4");
                const bool staged = batch_woa && (l.attrs.count("dspark_ultra_v2") || v3);
                B prep(Kernel::Ds41OLora, l.layer, vmds41::kTagWoA);
                B wa(Kernel::Ds41OLora, l.layer, vmds41::kTagWoA);
                for (unsigned m = 0; m < queries; ++m) {
                    const auto s = "_" + std::to_string(m);
                    if (batch_woa) {
                        if (staged) append(prep, vm::QuantizeF32, "", "opack" + s + "<o" + s);
                        append(wa, vm::GemvQ8Dp4a, "attn_o_a.weight", "oa" + s + (staged ? "<opack" : "<o") + s);
                    } else {
                        out.push_back(row(src[qb+2], m, true));
                        out.push_back(row(src[qb+3], m, true));
                    }
                    append(oq, vm::QuantizeF32, "", "oaq" + s + ",oas" + s + "<oa" + s);
                    append(ob, Opcode(src[wob].ops.back()), "attn_o_b.weight", "mo" + s + "<oaq" + s + ",oas" + s);
                }
                // Keep prep and GEMV separated by a dispatch boundary: consumer WGs
                // must not occupy the machine while waiting for unscheduled prep WGs.
                if (staged) {
                    auto& p = emit(std::move(prep), src[qb+3]);
                    p.attrs["draft_woa_rows"] = queries;
                    p.attrs["draft_woa_prep"] = 1;
                }
                if (batch_woa) emit(std::move(wa), src[qb+3]).attrs["draft_woa_rows"] = queries;
                direct(oq, src[wob], ds::Quant);
                direct(ob, src[wob], ds::Dense);
                const size_t ob_idx = out.size() - 1;
                const size_t ffn_start = out.size();
                for (unsigned m = 0; m < queries; ++m) {
                    for (size_t j = wob + 1; j < end; ++j) {
                        auto a = row(src[j], m, true, batch);
                        if (is_standalone(a.kernel)) { out.push_back(std::move(a)); continue; }
                        if (a.ops.size() >= 2 && a.ops.front() == vm::GemvF32 && a.roles.front() == "ffn_gate_inp.weight") {
                            B prep(Kernel::Ds41Aux, l.layer, "mtp_ffn_prep");
                            prep.l = a;
                            prep.l.tag = "mtp_ffn_prep";
                            direct(prep, a, ds::F32);
                        } else if (a.tag == dmtp::kTagFfnM4 || a.tag == dmtp::kTagFfnM6) {
                            // Same Q3/A4 + W4/A4 banks and FP32 accumulation as the VM,
                            // not K7's Q8 activation or FP16-wire epilogue.
                            if (a.ops.size() != 14 || a.ops[0] != vm::GemvQ3Dot8 || a.ops[1] != vm::GemvQ3Dot8 ||
                                a.ops[2] != vm::GemvQ4Dot8 || a.ops[3] != vm::GemvQ4Dot8 ||
                                a.ops[8] != vm::GemvQ3Dot8 || a.ops[9] != vm::GemvQ4Dot8)
                                return fail("DSpark straight requires the Recipe D Q3/W4 fused-HC expert chain");
                            B gu(Kernel::Ds41Aux, l.layer, "mtp_moe_gu"), down(Kernel::Ds41Aux, l.layer, "mtp_moe_down");
                            for (size_t k = 0; k < a.ops.size(); ++k) if (k != 7)
                                append(k < 7 ? gu : down, Opcode(a.ops[k]), a.roles[k], a.io[k]);
                            direct(gu, a, ds::GateUp);
                            direct(down, a, ds::Down);
                        } else return fail("DSpark straight has an unsupported FFN launch");
                    }
                }
                transpose(ffn_start, queries);
                if (v3 && src[wob].ops.back() == vm::GemvQ4Dot8 && ob_idx + 1 < out.size() && out[ob_idx + 1].tag == vmds41::kTagHcPost) {
                    Launch hc = std::move(out[ob_idx + 1]);
                    out.erase(out.begin() + static_cast<std::ptrdiff_t>(ob_idx + 1));
                    auto& oL = out[ob_idx];
                    oL.ops.push_back(vm::GridBarrier);
                    oL.roles.push_back("");
                    oL.io.push_back("");
                    oL.activation_layout.push_back(ActivationLayout::Unknown);
                    oL.ops.insert(oL.ops.end(), hc.ops.begin(), hc.ops.end());
                    oL.roles.insert(oL.roles.end(), hc.roles.begin(), hc.roles.end());
                    oL.io.insert(oL.io.end(), hc.io.begin(), hc.io.end());
                    oL.activation_layout.insert(oL.activation_layout.end(),
                                                hc.activation_layout.begin(), hc.activation_layout.end());
                    oL.attrs["dspark_ob_hcpost_v3"] = 1;
                    oL.attrs.erase("draft_batch");
                }
                i = end;
                continue;
            }
            for (unsigned m = 0; m < M; ++m) {
                for (size_t j = i + 1; j < mk; ++j) {
                    auto a = row(src[j], m);
                    if (m >= queries) {
                        // The fused HC split still writes its three unused outputs.
                        // Give them explicit sink names; keep the incoming pre-mix.
                        for (auto& io : a.io) if (io.rfind("apre_", 0) == 0) {
                            const auto id = std::to_string(m);
                            io = "!apre_" + id + ",!apost_" + id + ",!acomb_" + id + "<amx";
                        }
                        if (j + 1 == mk) {
                            B only_kv(a.kernel, a.layer, a.tag.c_str());
                            for (size_t k = 0; k < a.ops.size(); ++k)
                                if (a.roles[k] == "attn_norm.weight" || a.roles[k] == "attn_kv.weight" ||
                                    a.roles[k] == "attn_kv_norm.weight")
                                    only_kv.phase({{static_cast<Opcode>(a.ops[k]), a.roles[k], a.io[k]}});
                            emit(only_kv, a);
                            continue;
                        }
                    }
                    out.push_back(std::move(a));
                }
                if (m < queries) {
                    B q(Kernel::Mla, l.layer);
                    q.phase({{src[qb].ops.front(), "attn_q_b.weight", "qh_" + std::to_string(m) + "<qq,qs"}});
                    emit(q, l);
                    rope("qh_" + std::to_string(m), m + 1, 1);
                }
                rope("kvn", m + 1, 1);
                B store(Kernel::Ds41KvRing, l.layer, "mtp_block_store");
                store.phase({{vm::PagedKvStore, "", "<kvn"}});
                emit(store, l).attrs["draft_row"] = m;
            }
            for (unsigned m = 0; m < queries; ++m) {
                B att(Kernel::Ds41CsaAttn, l.layer, "mtp_attention");
                att.phase({{vm::LatentAttention, "attn_sinks.weight", "o<qh_" + std::to_string(m)}});
                emit(att, l);
                rope("o", m + 1, -1);
                for (size_t j = qb + 2; j < end; ++j) out.push_back(row(src[j], m));
            }
            i = end;
            continue;
        } else if (l.tag == dmtp::kTagHeadCollapse) {
            if (i + 2 >= src.size() || src[i+1].tag != dmtp::kTagHeadNorm || src[i+2].tag != dmtp::kTagHeadBase)
                return fail("incomplete DSpark shared head");
            if (straight) {
                B h(Kernel::Ds41Aux, l.layer, dmtp::kTagHeadNorm), base(Kernel::Ds41Aux, l.layer, dmtp::kTagHeadBase);
                for (unsigned m = 0; m < outputs; ++m) {
                    const auto s = "_" + std::to_string(m);
                    auto collapse = row(l, m);
                    if (dloop || m12) collapse.io.front().insert(0, 1, '$');
                    out.push_back(std::move(collapse));
                    append(h, vm::RmsF32, "mtp_norm.weight", "dhq" + s + ",dhs" + s + "<" + h_prefix + s);
                    append(base, vm::GemvQ8Dp4a, "/output.weight", logits_prefix + s + "<dhq" + s + ",dhs" + s);
                }
                merge_rows(out.size()-outputs, outputs);
                auto& norm = direct(h, src[i+1], ds::Norm);
                if (m12) norm.attrs["dspark_m12_loop"] = 1;
                direct(base, src[i+2], ds::Dense);
            } else for (unsigned m = 0; m < outputs; ++m) {
                out.push_back(row(l, m));
                B h(Kernel::Ffn, l.layer, dmtp::kTagHeadNorm);
                h.phase({{vm::RmsF32, "mtp_norm.weight", "dhq,dhs<dhead_x_" + std::to_string(m)}});
                emit(h, src[i+1]);
                B base(Kernel::Ffn, l.layer, dmtp::kTagHeadBase);
                base.phase({{vm::GemvQ8Dp4a, "/output.weight", "logits_all_" + std::to_string(m) + "<dhq,dhs"}});
                emit(base, src[i+2]);
            }
            i += 2;
        } else if (l.tag == dmtp::kTagMarkovFull || l.tag == dmtp::kTagMarkovShortlist) {
            const unsigned m = unsigned(l.attrs.at("step"));
            if (straight && v3 && !dloop && !out.empty() && out.back().tag == dmtp::kTagMarkovEmbed &&
                out.back().layer == l.layer && out.back().attrs.count("step") &&
                unsigned(out.back().attrs.at("step")) == m) {
                Launch emb = std::move(out.back());
                out.pop_back();
                auto io = l.io.back() + "_" + std::to_string(m);
                B step(Kernel::Ds41Aux, l.layer, "mtp_markov_step");
                append(step, emb.ops.at(0), emb.roles.at(0), emb.io.at(0));
                append(step, vm::GridBarrier, "", "");
                append(step, l.ops.front(), l.roles.front(), l.io.front());
                append(step, vm::GridBarrier, "", "");
                append(step, l.ops.back(), l.roles.back(), io);
                auto& dst = emit(std::move(step), l);
                dst.tag = "mtp_markov_step";
                dst.attrs["dspark_markov_step"] = 1;
                dst.attrs["dspark_ultra_v3"] = 1;
            } else {
                B bias(Kernel::Attn, l.layer, "mtp_bias");
                bias.phase({{vm::GemvF32, l.roles.front(), dloop ? "$" + l.io.front() : l.io.front()}});
                if (straight) direct(bias, l, ds::F32);
                else emit(bias, l);
                B arg(Kernel::Ds41Aux, l.layer, "mtp_argmax");
                auto io = l.io.back() + "_" + std::to_string(m);
                if (dloop) {
                    io.insert(io.find(',') + 1, 1, '$');
                    io.insert(io.find('<') + 1, 1, '$');
                }
                if (straight && l.attrs.count("dspark_ultra_v2")) {
                    B part(Kernel::Ds41Aux, l.layer, "mtp_argpart");
                    const auto scratch = "argpart_" + std::to_string(m);
                    part.phase({{vm::ReduceArgmax, "", scratch + io.substr(io.find('<'))}});
                    emit(std::move(part), l);
                    io += "," + scratch;
                }
                arg.phase({{vm::ReduceArgmax, "", io}});
                if (dloop) emit(arg, l).attrs["dspark_dloop"] = 1;
                else emit(arg, l);
            }
        } else if (l.tag == dmtp::kTagConfidence) {
            // Make all confidence operands visible to the arena at the earlier use.
            const bool fused = v3 && straight && l.attrs.count("markov_conf");
            if (fused && out.size() < outputs) return fail("missing Markov steps");
            for (unsigned m = 0; m < outputs; ++m) {
                auto id = std::to_string(m);
                B cf(Kernel::Ds41Aux, l.layer, dmtp::kTagConfidence);
                cf.phase({{vm::GemvF32, l.roles.front(), "$confidence" + id + "<" + h_prefix + "_" + id + ",me" + id}});
                if (fused) {
                    auto& step = out[out.size() - outputs + m];
                    if (step.tag != "mtp_markov_step" || step.layer != l.layer || step.attrs.at("step") != m)
                        return fail("misordered Markov confidence step");
                    step.ops.push_back(vm::GemvF32);
                    step.roles.push_back(cf.l.roles.front());
                    step.io.push_back(cf.l.io.front());
                    step.activation_layout.push_back(ActivationLayout::Unknown);
                    step.attrs["markov_conf"] = 1;
                } else emit(cf, l).attrs["draft_row"] = m;
            }
            if (!fused) merge_rows(out.size()-outputs, outputs);
        } else out.push_back(l);
        ++i;
    }
    src.swap(out);
    for (auto& launch : src)
        if (launch.attrs.count("mtp_stage") && !launch.attrs.count("verify_seed")) launch.attrs["draft_only"] = 1;
    if (straightened) {
        std::vector<std::string> conflicts;
        assign_activation_formats(p, &conflicts);
        if (!conflicts.empty()) return fail("DSpark straight activation format conflict");
    }
    return true;
}

TokenPlan lower_ds41(const Ds41Spec& S, Ds41Recipe recipe, uint32_t tp) {
    TokenPlan p;
    p.trunk_ultra = S.toggles.trunk_ultra;
    p.n_layers = S.cfg.n_layers;
    // the plan covers only the selected layers; within_budget() is judged on those
    p.n_layers = static_cast<uint32_t>(S.selection_backbone.size());
    // $premix0: the identity pre-mix one-hot [1, 0, 0, 0] model.py seeds at the start of every block chain (make_identity_pre_mix); the
    // engine uploads it once (16 B), nothing in the plan writes it.
    p.host_writes = {"$hc", "$premix0"};
    const bool dspark_on = S.toggles.dspark && !S.selection_mtp.empty();
    const bool mtp_fast = dspark_on && S.toggles.dspark_fast_draft;
    if (dspark_on) {
        // Trap 5 token-global scratch: the 3 target-layer h.mean(dim=2) taps, the draft id vector, the anchor token.
        p.host_writes.push_back("$main_hidden");
        p.host_writes.push_back("$dspark_did");
        p.host_writes.push_back("$did0");
    }
    // w29 s4b / s3.2 -- TP geometry of the grouped output projection. wo_a is block-diagonal over o_groups = 8 and wq_b / wo_b cut
    // 8192 / 32768 columns: none of them divides by 3 (8 % 3 = 2), and the reference model.py itself cannot run DS41 at TP=3. The
    // standalone wo_a dispatch also takes the GLOBAL group count. The mathematically exact choice that needs no per-rank group
    // attrs is the replicated mixer: every rank runs the whole attention half (no mixer AllReduce), the routed / shared FFN stay
    // sharded. Cost: the mixer weights are read on every rank (wo_a bf16 67 MB/layer, q_b + o_b W4) -- an explicit
    // VEGAJET_REPLICATE_MIXER=0 on an evenly divisible geometry (TP 2 / 4) opts out into sharding. A 3/3/2 asymmetric group split is
    // exact too but needs per-rank wo_a / head ranges in the engine; not taken here.
    p.replicate_mixer = ds41_replicate_mixer(S, tp);
    const bool hc_boundary_v3 = S.toggles.hc_boundary_v3;
    const bool hc_mega_v2 = !hc_boundary_v3 && S.toggles.hc_mega_v2;
    const bool hc_mega = (S.toggles.hc_mega || hc_mega_v2 || hc_boundary_v3) && S.toggles.hc && S.hc == vjhcmega::kHc &&
                         vjhcmega::supports(S.hidden, vjhcmega::kTile, tp, S.hc_iters, 0u);
    std::map<std::string, std::vector<uint32_t>> gaps;
    std::vector<std::string> order;
    const auto need = [&](const std::string& cap, int32_t L) {
        if (!gaps.count(cap)) order.push_back(cap);
        if (L >= 0) gaps[cap].push_back(static_cast<uint32_t>(L));
    };
    int cur_ratio = 1;
    bool cur_mtp = false;
    int cur_mtp_id = -1;
    uint32_t cur_nexp = S.n_experts;  // per-layer kept routed experts (pack bank / router rows)
    // w29 Trap 5 DSpark constants: M = dspark_block_size draft rows (5), M_verify = 1 + dspark_block_size (6).
    const uint32_t mtp_block = S.cfg.dspark_block_size;
    const uint32_t mtp_m_block = mtp_block;           // 5 draft rows per DSpark block
    const uint32_t mtp_m_verify = mtp_block + 1u;     // anchor + drafts = verifier / lm_head width
    const bool mtp_m_ok = mtp_block >= 1u && mtp_block <= dmtp::kLargeMaxM;
    const bool mtp_small = dmtp::small_path(mtp_m_block);  // M<=4 (<=12 KB LDS) vs M=5..6 template
    // VJ_DS41_DSPARK_FAST_DRAFT=1: the draft head is always the balanced 3-way striped 32K FR-Spec shortlist.
    const uint32_t mtp_shortlist_rows = mtp_fast ? dmtp::kShortlistRows : dmtp::env_shortlist_rows();
    // 3-way balanced draft-head stripes (10944/10944/10880 for 32K over TP=3), never a Rank-0 solo head.
    const std::vector<uint32_t> sl_counts = dspark::balanced_rank_counts(mtp_shortlist_rows, std::max(tp, 1u));
    const uint32_t mtp_shortlist_shard = sl_counts.empty() ? 0u : sl_counts[0];
    const uint32_t mtp_vocab_shard = dmtp::first_rank_rows(S.vocab, tp);
    std::vector<int> dspark_targets = S.dspark_target_layer_ids;
    std::sort(dspark_targets.begin(), dspark_targets.end());
    bool mtp_prologue_done = false, mtp_head_done = false;
    if (dspark_on && dspark_targets.empty())
        need("DSpark main tap: config carries no dspark_target_layer_ids", -1);
    const auto push = [&](const B& b) {
        if (S.toggles.trunk_gemv && b.l.ops.empty()) return;  // a trunk-GEMV split can leave an empty bytecode remainder
        for (size_t i = 0; i < b.l.ops.size(); ++i) {
            if (!kernel_runs(b.l.kernel, b.l.ops[i],
                             S.toggles.fuse_attn_chain && b.l.tag == vmds41::kTagAttnChain,
                             (S.toggles.fuse_dual_qkv_rms || S.toggles.fuse_dual_rms_v2) &&
                                 b.l.tag == vmds41::kTagDualQkvRms, b.l.tag.c_str()))
                need(std::string(kernel_name(b.l.kernel)) + " has no VM opcode " + std::to_string(b.l.ops[i]), b.l.layer);
            if (is_gemv_op(b.l.ops[i]) && b.l.roles[i].empty())
                need("a projection without a canonical tensor role (never bound by file order)", b.l.layer);
        }
        p.launches.push_back(b.l);
        Launch& pl = p.launches.back();
        const auto pre_attrs = b.l.attrs;  // custom attrs set on b.l before push (DSpark tags)
        const std::string& t = pl.tag;
        if (t == vmds41::kTagHcSplit) {
            pl.attrs = {{"hc", double(S.hc)}, {"hc_iters", double(S.hc_iters)}, {"hc_eps", double(S.hc_eps)}};
        } else if (t == vmds41::kTagHcPre || t == vmds41::kTagHcPost) {
            pl.attrs = {{"hc", double(S.hc)}, {"dim", double(S.hidden)}};
        } else if (t == vmds41::kTagHcPreFused) {
            pl.attrs = {{"hc", double(S.hc)}, {"hc_iters", double(S.hc_iters)}, {"hc_eps", double(S.hc_eps)},
                        {"dim", double(S.hidden)}, {"norm_eps", S.cfg.norm_eps}};
        } else if (t == vmds41::kTagHcPostArFused) {
            pl.attrs = {{"hc", double(S.hc)}, {"dim", double(S.hidden)}, {"tile_rows", 256.0}};
        } else if (t == vmds41::kTagHcBoundaryFused) {
            pl.attrs = {{"hc", double(S.hc)}, {"hc_iters", double(S.hc_iters)}, {"hc_eps", double(S.hc_eps)},
                        {"dim", double(S.hidden)}, {"norm_eps", S.cfg.norm_eps}, {"tile_rows", 256.0}};
            if (hc_mega) pl.attrs["hc_mega"] = 1.0;
            if (hc_mega && hc_mega_v2) pl.attrs["hc_mega_v2"] = 1.0;
            if (hc_mega && hc_boundary_v3) pl.attrs["hc_boundary_v3"] = 1.0;
        } else if (t == vmds41::kTagHcAttnBoundaryFused) {
            pl.attrs = {{"hc", double(S.hc)}, {"hc_iters", double(S.hc_iters)}, {"hc_eps", double(S.hc_eps)},
                        {"dim", double(S.hidden)}, {"norm_eps", S.cfg.norm_eps}, {"tile_rows", 256.0}, {"k7", 0.0}};
        } else if (t == vmds41::kTagRouter || vmds41::is_fused_router_logits_tag(t)) {
            const uint32_t router_k = cur_mtp ? (S.mtp_top_k ? S.mtp_top_k : S.top_k) : S.top_k;
            pl.attrs = {{"top_k", double(router_k)},
                        {"n_experts", double(cur_nexp)}, {"route_scale", double(S.route_scale)},
                        {"norm_topk_prob", S.norm_topk_prob ? 1.0 : 0.0}};
            if (t != vmds41::kTagRouter) {
                pl.attrs["dim"] = double(S.hidden);
                pl.attrs["n_experts"] = pre_attrs.at("router_rows");
            }
            if (S.toggles.topp > 0.0f) {
                pl.attrs.emplace("top_p", double(S.toggles.topp));
                pl.attrs.emplace("min_k", double(router_k && router_k < 4u ? router_k : 4u));
                pl.attrs.emplace("renorm_after_top_p", 1.0);
            }
            if (cur_mtp) {
                // VEGAJET_DSPARK_MAX_EXPERTS caps only the DSpark mtp.0/1/2 draft router; the backbone keeps its
                // own VEGAJET_DS41_MAX_EXPERTS cap (default 6) byte-for-byte.
                uint32_t cap = S.toggles.dspark_max_experts;
                if (S.toggles.max_experts != 6u && S.toggles.max_experts < cap) cap = S.toggles.max_experts;
                if (cap < router_k) pl.attrs.emplace("max_experts", double(cap));
                if (S.toggles.dspark_max_experts < router_k)
                    pl.attrs.emplace("dspark_max_experts", double(S.toggles.dspark_max_experts));
            } else if (S.toggles.max_experts != 6u) {
                pl.attrs.emplace("max_experts", double(S.toggles.max_experts));
            }
        } else if (t == vmds41::kTagWoA) {
            pl.attrs = {{"groups", double(S.o_groups)}, {"R", double(S.o_lora)},
                        {"dg", double(S.heads * S.head_dim / std::max(S.o_groups, 1u))}};
        } else if (t == vmds41::kTagRouterLogits) {
            pl.attrs = {{"dim", double(S.hidden)}, {"n_experts", double(cur_nexp)}};
        } else if (t == vmds41::kTagFitq || t == vmds41::kTagK7Quant || t == vmds41::kTagK7Gu || t == vmds41::kTagK7Down ||
                   t == vmds41::kTagK7Q2 || t == vmds41::kTagRouterGemv || t == vmds41::kTagRouterFused) {
            const uint32_t l_topk = cur_mtp ? (S.mtp_top_k ? S.mtp_top_k : S.top_k) : S.top_k;
            pl.attrs = {{"dim", double(S.hidden)}, {"top_k", double(l_topk)}, {"n_experts", double(cur_nexp)},
                        {"swiglu_limit", double(S.swiglu_limit)}};
            if (t == vmds41::kTagRouterFused) {
                pl.attrs.insert({{"route_scale", double(S.route_scale)}, {"norm_topk_prob", S.norm_topk_prob ? 1.0 : 0.0}});
                const uint32_t router_k = cur_mtp ? (S.mtp_top_k ? S.mtp_top_k : S.top_k) : S.top_k;
                if (S.toggles.topp > 0.0f) {
                    pl.attrs.emplace("top_p", double(S.toggles.topp));
                    pl.attrs.emplace("min_k", double(router_k && router_k < 4u ? router_k : 4u));
                    pl.attrs.emplace("renorm_after_top_p", 1.0);
                }
                if (cur_mtp) {
                    uint32_t cap = S.toggles.dspark_max_experts;
                    if (S.toggles.max_experts != 6u && S.toggles.max_experts < cap) cap = S.toggles.max_experts;
                    if (cap < router_k) pl.attrs.emplace("max_experts", double(cap));
                } else if (S.toggles.max_experts != 6u) {
                    pl.attrs.emplace("max_experts", double(S.toggles.max_experts));
                }
            }
        } else if (t == vmds41::kTagRingWrite || t == vmds41::kTagRingFuse || t == vmds41::kTagCsaRopeRingFused) {
            pl.attrs = {{"window", double(S.window)}, {"D", double(S.head_dim)}};
        } else if (t == vmds41::kTagCandSelect) {
            pl.attrs = {{"block_size", double(S.cand_block_size)}, {"topk_blocks", double(S.cand_topk_blocks)},
                        {"ratio", double(cur_ratio)}};
        }
        for (const auto& kv : pre_attrs) {
            if (t == vmds41::kTagHcAttnBoundaryFused) pl.attrs[kv.first] = kv.second;
            else pl.attrs.emplace(kv.first, kv.second);
        }
        if (cur_mtp) {
            // Trap 5: carry the M dispatch path (M <= 4 / M = 5..6), LDS budget, shortlist and TP shard geometry.
            pl.attrs["m_block"] = double(mtp_m_block);
            pl.attrs["m_verify"] = double(mtp_m_verify);
            pl.attrs["m_small_max"] = double(dmtp::kSmallMaxM);
            pl.attrs["m_large_max"] = double(dmtp::kLargeMaxM);
            pl.attrs["lds_bytes"] = double(dmtp::lds_bytes(mtp_m_block));
            pl.attrs["lds_small_max"] = double(dmtp::kSmallLdsMax);
            pl.attrs["mtp_path_m6"] = mtp_small ? 0.0 : 1.0;
            pl.attrs["shortlist_rows"] = double(mtp_shortlist_rows);
            pl.attrs["shortlist_shard_rows"] = double(mtp_shortlist_shard);
            pl.attrs["shortlist_all_ranks"] = (mtp_shortlist_rows && tp > 1u) ? 1.0 : 0.0;
            pl.attrs["shortlist_draft_head_only"] = 1.0;
            pl.attrs["vocab"] = double(S.vocab);
            pl.attrs["vocab_shard_rows"] = double(mtp_vocab_shard);
            pl.attrs["tp"] = double(tp);
            pl.attrs["markov_rank"] = double(S.dspark_markov_rank);
            pl.attrs["mtp_k"] = double(S.mtp_top_k ? S.mtp_top_k : S.top_k);
            pl.attrs["mtp_stage"] = double(cur_mtp_id >= 0 ? cur_mtp_id : 0);
            if (S.toggles.dspark_straight || S.toggles.dspark_ultra_draft) pl.attrs["dspark_straight"] = 1;
            if (S.toggles.dspark_ultra_draft) pl.attrs["dspark_ultra_draft"] = 1;
            if (S.toggles.dspark_ultra_v2) pl.attrs["dspark_ultra_v2"] = 1;
            if (S.toggles.dspark_ultra_v3) pl.attrs["dspark_ultra_v3"] = 1;
            if (S.toggles.dspark_markov_conf && pl.tag == dmtp::kTagConfidence &&
                S.dspark_markov_rank == 256 && S.hidden % 256 == 0) pl.attrs["markov_conf"] = 1;
            if (mtp_fast) {
                // Single pre-baked AGENT-fenced AQL replay: lean <=40 VGPR 6-wave W4/Q3 draft kernels, no bytecode
                // fallback inside mtp.0/1/2, zero host waits/roundtrips between stages 0..2, direct_push_3() BAR0 push.
                pl.attrs["fast_draft"] = 1.0;
                pl.attrs["fast_draft_prebaked"] = 1.0;
                pl.attrs["fast_draft_single_replay"] = 1.0;
                pl.attrs["fast_draft_host_waits"] = 0.0;
                pl.attrs["fast_draft_vgpr_max"] = 40.0;
                pl.attrs["fast_draft_waves"] = 6.0;
                pl.attrs["fast_draft_w4q3"] = 1.0;
                pl.attrs["fast_draft_bytecode_fallback"] = 0.0;
                pl.attrs["fast_draft_direct_push_3"] = 1.0;
                pl.attrs["fast_draft_agent_fence_same_gpu"] = 1.0;
                pl.attrs["fast_draft_system_fence_cross_gpu"] = 1.0;
                pl.attrs["fast_draft_sequential_fixup"] = 1.0;
                pl.attrs["shortlist_rank_rows0"] = double(sl_counts.size() > 0 ? sl_counts[0] : 0u);
                pl.attrs["shortlist_rank_rows1"] = double(sl_counts.size() > 1 ? sl_counts[1] : 0u);
                pl.attrs["shortlist_rank_rows2"] = double(sl_counts.size() > 2 ? sl_counts[2] : 0u);
            }
            if (S.toggles.dspark_head_q2 && (t.rfind("mtp_head", 0) == 0 || t.rfind("mtp_markov", 0) == 0)) {
                // Strictly the DSpark draft head launches; the target verify head (layer -1) is never marked.
                pl.attrs["dspark_head_q2"] = 1.0;
                pl.attrs["dspark_head_q2_group"] = double(ds41_dspark_q2::kHeadQ2Group);
                pl.attrs["head_q2"] = 1.0;
                pl.attrs["head_q2_draft_only"] = 1.0;
                pl.attrs["head_q2_vocab"] = double(S.vocab);
            }
            if (S.toggles.dspark_w4_mtp) {
                pl.attrs["dspark_w4_mtp"] = 1.0;
                if (t == dmtp::kTagMainProj) pl.attrs["w4_mtp_main_proj"] = 1.0;
            }
            if (S.toggles.dspark_q2_experts) {
                // Strictly mtp.0/1/2 draft launches: transcode the routed expert banks to Q2 and dispatch the gated
                // 38-VGPR vj_ds41_k7_q2 gate/up path. The target verify head (cur_mtp=false) never carries these attrs.
                pl.attrs["dspark_q2_experts"] = 1.0;
                pl.attrs["dspark_q2_group"] = double(ds41_dspark_q2::kQ2ExpertsGroup);
                pl.attrs["dspark_q2_draft_only"] = 1.0;
                if (t == vmds41::kTagK7Q2) {
                    pl.attrs["hybrid_q2"] = 1.0;
                    pl.attrs["k7_q2_dispatch"] = 1.0;
                    pl.attrs["k7_q2_vgpr_max_38"] = 1.0;
                }
            }
            const uint32_t mtp_router_k = S.mtp_top_k ? S.mtp_top_k : S.top_k;
            uint32_t mtp_cap = S.toggles.dspark_max_experts;
            if (S.toggles.max_experts != 6u && S.toggles.max_experts < mtp_cap) mtp_cap = S.toggles.max_experts;
            if (mtp_cap < mtp_router_k) {
                pl.attrs["dspark_max_experts"] = double(mtp_cap);
                if (t == dmtp::kTagFfnM4 || t == dmtp::kTagFfnM6 || t == vmds41::kTagK7Q2)
                    pl.attrs["max_experts"] = double(mtp_cap);
            }
        }
    };
    // Recipe B: gate / up -> VJ_Q2_DOT8, down -> VJ_Q3_DOT8; Recipe D: all three -> VJ_Q3_DOT8. The verbatim recipe keeps the native FP4 banks, which the VM
    // reads through its 4-bit dot path (VJ_Q4_DOT8).
    const bool d_recipe = recipe == Ds41Recipe::DTrunkW4;
    const Opcode gu = recipe == Ds41Recipe::Verbatim ? vm::GemvQ4Dot8 : (d_recipe ? vm::GemvQ3Dot8 : vm::GemvQ2Dot8);
    const Opcode dn = recipe == Ds41Recipe::Verbatim ? vm::GemvQ4Dot8 : vm::GemvQ3Dot8;
    // trunk GEMV opcode: the W4 trunk is the 4-bit dot path; every other trunk tensor loads as the Q8 dp4a image.
    // VJ_DS41_QKV_W4=1 turns the two FP8 attention trunk projections into VJ_Q4_DOT8 W4A8 images (GemvQ4A8 reads the
    // VJ_Q4_DOT8 nibble plane + FP16 per-32 scales against the existing Q8 activation image). The
    // VJ_DS41_TRUNK_ALL_W4=1 umbrella also covers layers.1.engram.wkv; layer 14's engram_kv and
    // DSpark main_proj retain the standard FP8 -> Q8 path.
    const auto trunk = [&](const std::string& role, int layer = -1, bool mtp = false) {
        static const std::set<std::string> w4 = {"attn_q_b.weight", "attn_o_b.weight", "indexer.attn_q_b.weight",
                                                 "ffn_gate_shexp.weight", "ffn_down_shexp.weight", "ffn_up_shexp.weight"};
        if (S.toggles.qkv_w4 && woa_w4::trunk_w4_role(role.c_str(), layer, mtp, S.toggles.trunk_all_w4))
            return vm::GemvQ4A8;
        if (S.toggles.dspark_w4_mtp && (mtp || cur_mtp) && ds41_dspark_q2::w4_mtp_qkv_role(role.c_str()))
            return vm::GemvQ4A8;
        return (recipe == Ds41Recipe::BTrunkW4 || recipe == Ds41Recipe::DTrunkW4) && w4.count(role) ? vm::GemvQ4Dot8 : vm::GemvQ8Dp4a;
    };

    // VJ_DS41_TRUNK_GEMV=1: one trunk projection as its own vj_ds41_trunk_gemv_b dispatch. The bytecode launch `a` built so far is
    // flushed, the GEMV runs standalone (Ds41OLora carries GemvQ8Dp4a / GemvQ4Dot8; Launch::tag picks the dispatch), and `a` restarts
    // empty on the same layer (values are layer-scoped). Returns false (and does nothing) when the toggle is off.
    const auto trunk_split = [&](B& a, int32_t li, Opcode op, const std::string& role, const std::string& io,
                                 bool fuse_q = false) {
        if (!S.toggles.trunk_gemv) return false;
        push(a);
        B t(Kernel::Ds41OLora, li, vmds41::kTagTrunkGemv);
        t.phase({{op, role, io}});
        if (fuse_q) t.l.attrs["fuse_q"] = 1.0;
        push(t);
        a = B(Kernel::Mla, li);
        return true;
    };

    // FFN input: the router reads the fp32 norm, the experts (Dot8 family) its int4 + {scale, sum} image. The shared expert reads
    // the same image when its trunk format is W4; a Q8 trunk gets its own int8 image (frb, frt). All run in one phase.
    const bool shexp_dot8 = is_dot8_family(trunk("ffn_gate_shexp.weight"));
    const std::string shexp_act = shexp_dot8 ? "frq,frs" : "frb,frt";
    const auto ffn_act = [&](B& f) {
        if (shexp_dot8)
            f.phase({{vm::GemvF32, "ffn_gate_inp.weight", "lg<fr"}, {vm::QuantizeF32, "", "frq,frs<fr"}});
        else
            f.phase({{vm::GemvF32, "ffn_gate_inp.weight", "lg<fr"}, {vm::QuantizeF32, "", "frq,frs<fr"}, {vm::QuantizeF32, "", "frb,frt<fr"}});
    };

    // Which standalone DS41 kernels the checkpoint's shapes fit. A shape no built kernel covers keeps its named gap.
    std::string why_router;
    const Ds41Toggles& T = S.toggles;
    if (T.fitq_raw_down_h128 && (!T.raw_sol_v2 || !T.fitq_gu_fuse || !T.fitq_down_h128 || T.fitq_raw_fuse_bridge ||
        std::none_of(S.layers.begin(), S.layers.end(), [](const auto& l) { return l.fitq_signed && !l.mtp; })))
        need("FITQ RAW_DOWN_H128 requires scalar signed SOL GU and RAW_FUSE_BRIDGE=0", -1);
    const bool fuse_rope_ring = T.fuse_rope_ring;
    const bool rope_fuse = T.rope_fuse || fuse_rope_ring;
    const bool ring_fuse = T.ring_fuse || fuse_rope_ring;
    const bool hc_ok = T.hc && S.hc == 4 && S.hc_iters > 0;
    const bool router_ok = T.router && vmds41::select_router_variant(S.n_experts, S.top_k, nullptr, &why_router) && S.norm_topk_prob;
    // the DSpark MoE is its own 128-routed / top-3 router (model.py get_moe_config), not the backbone's 384 / top-6
    const uint32_t mtp_experts = S.mtp_n_experts ? S.mtp_n_experts : S.n_experts;
    const bool mtp_router_ok = S.mtp_top_k == 0 || vmds41::select_router_variant(mtp_experts, S.mtp_top_k, nullptr, nullptr);
    const bool olora_ok = T.olora && T.aux && S.o_groups > 0 && S.o_lora > 0 && S.heads * S.head_dim % (S.o_groups * 32) == 0;
    // VJ_DS41_WOA_TP3: only on the replicated mixer (the evenly sharded TP 2 / 4 mixer already splits wo_a by group), only for the
    // standalone grouped wo_a, and only when every rank gets a whole 32-unit strip of every group.
    p.shard_attn_tp3 = T.shard_attn_tp3 && tp > 1 && p.replicate_mixer && olora_ok &&
                        S.heads && S.head_dim == 512 && S.rope == 64 && S.window == 128 && S.o_groups && S.o_lora &&
                        shard_attn_tp3::eligible(S.heads, S.head_dim, S.o_groups, S.o_lora, tp);
    if (p.shard_attn_tp3) {
        p.shard_attn_heads = S.heads; p.shard_attn_head_dim = S.head_dim;
        p.shard_attn_groups = S.o_groups; p.shard_attn_R = S.o_lora;
    }
    p.woa_tp3 = T.woa_tp3 && tp > 1 && p.replicate_mixer && olora_ok && !p.shard_attn_tp3 &&
                woa_tp3::eligible(S.o_groups, S.o_lora, tp);
    if (p.woa_tp3) { p.woa_groups = S.o_groups; p.woa_R = S.o_lora; }
    const bool ring_ok = T.kvring && T.aux && S.window > 0 && S.head_dim % 32 == 0;
    const bool cand_ok = T.cand && S.cand_block_size > 0 && S.cand_topk_blocks > 0;
    const bool mega_boundary = hc_mega && (!p.replicate_mixer || p.woa_tp3 || p.shard_attn_tp3);
    const bool hc_fused = (T.hc_fused || T.fuse_boundary || T.fuse_attn_boundary || mega_boundary) && hc_ok;
    // Unlike the backbone, DSpark writes a compact local attention row. Never split an
    // output group: the draft wo_a does not zero or exchange foreign heads.
    const bool shard_draft = dspark_on && T.dspark_shard_attn;
    if (shard_draft && !(p.shard_attn_tp3 && tp == 3 && S.heads == 64 && S.o_groups == 8 &&
                          S.o_lora == 1024 && S.hidden == 5120 && shard_attn_tp3::group_align_24_16_24_on() &&
                          T.dspark_ultra_v3 && T.dspark_ultra_draft && T.woa_w4 && hc_fused &&
                          recipe == Ds41Recipe::DTrunkW4 && mtp_block == 5))
        need("DSpark sharded attention requires Ultra V3 W4, fused HC and aligned TP3 24/16/24", -1);
    // One mHC site's pre half as ONE standalone launch: HcNorm + 24-mix GEMV + Sinkhorn-20 + hc_pre + RMSNorm (+ Q8 image
    // for the attention site, fp32 `fr` for the FFN site where ffn_act() still quantises to the trunk format).
    const auto emit_hc_pre_fused = [&](int32_t layer, bool mtp, bool ffn, const std::string& pre_in, const std::string& carry_pre,
                                       const std::string& fpost_out = "fpost", const std::string& fcomb_out = "fcomb",
                                       const std::string& fr_out = "fr") {
        const std::string hcvar = mtp ? "$mhc" : "$hc";
        const std::string site = ffn ? "ffn" : "attn";
        B hp(Kernel::Ds41Aux, layer, vmds41::kTagHcPreFused);
        if (ffn) {
            hp.phase({{vm::HcNorm, "", "fn<" + hcvar}});
            hp.phase({{vm::GemvF32, "hc_ffn_fn.weight", "fmx<fn"}});
            hp.phase({{vm::HcActScale, "hc_ffn_scale.weight", carry_pre + "," + fpost_out + "," + fcomb_out + "<fmx"}});
            hp.phase({{vm::HcReduce, "", "fc<" + hcvar + "," + (pre_in.empty() ? "apre" : pre_in)}});
            hp.phase({{vm::RmsF32, "ffn_norm.weight", fr_out + "<fc"}});
        } else {
            hp.phase({{vm::HcNorm, "", "an<" + hcvar}});
            hp.phase({{vm::GemvF32, "hc_" + site + "_fn.weight", "amx<an"}});
            hp.phase({{vm::HcActScale, "hc_attn_scale.weight", "apre,apost,acomb<amx"}});
            hp.phase({{vm::HcReduce, "", "ac<" + hcvar + "," + pre_in}});
            hp.phase({{vm::RmsF32, "attn_norm.weight", "arq,ars<ac"}});
        }
        push(hp);
    };
    // One mHC site's post half fused with the TP AllReduce: nominal [ArTile | HcPost] packed into one kernel. The
    // ArTile op stays in the plan so the engine allocates its AllReduce epoch slot and mirrors it into the by-value struct.
    const auto emit_hc_post_fused = [&](int32_t layer, const std::string& hcvar, const std::string& partial,
                                        const std::string& post, const std::string& comb) {
        B hq(Kernel::Ds41Aux, layer, vmds41::kTagHcPostArFused);
        hq.phase({{vm::ArTile, "", partial + "<" + partial}});
        hq.phase({{vm::HcPost, "", hcvar + "<" + partial + "," + post + "," + comb + "," + hcvar}});
        push(hq);
    };
    // VJ_DS41_FUSE_BOUNDARY=1: one launch replaces the Attn hc_post_ar_fused and the immediately following FFN
    // hc_pre_fused. The nominal phases keep the plan's dataflow / roles and share the BAR0 epoch slot of the ArTile.
    const auto emit_hc_boundary_fused = [&](int32_t layer, const std::string& hcvar, const std::string& partial,
                                            const std::string& post, const std::string& comb,
                                            const std::string& attn_pre, const std::string& carry_pre,
                                            const std::string& fpost_out, const std::string& fcomb_out,
                                            const std::string& fr_out) {
        B hb(Kernel::Ds41Aux, layer, vmds41::kTagHcBoundaryFused);
        hb.phase({{vm::ArTile, "", partial + "<" + partial}});
        hb.phase({{vm::HcPost, "", hcvar + "<" + partial + "," + post + "," + comb + "," + hcvar}});
        hb.phase({{vm::HcNorm, "", "fn<" + hcvar}});
        hb.phase({{vm::GemvF32, "hc_ffn_fn.weight", "fmx<fn"}});
        hb.phase({{vm::HcActScale, "hc_ffn_scale.weight", carry_pre + "," + fpost_out + "," + fcomb_out + "<fmx"}});
        hb.phase({{vm::HcReduce, "", "fc<" + hcvar + "," + attn_pre}});
        hb.phase({{vm::RmsF32, "ffn_norm.weight", fr_out + "<fc"}});
        push(hb);
    };
    // VJ_DS41_FUSE_ATTN_BOUNDARY=1: the FFN->Attn boundary launch is owned by the NEXT layer (so its Attn hc_pre
    // outputs and roles resolve on the next layer's value scope and weights) while its k7 down inputs / FFN hc_post
    // coefficients arrive as token-global names produced by the current FFN layer.
    bool attn_pre_pending = false;
    const auto emit_hc_attn_boundary_k7 = [&](int32_t k7_layer, int32_t next_layer, const std::string& fr_in,
                                              const std::string& keq, const std::string& kes, const std::string& kesum,
                                              const std::string& ids, const std::string& wt, const std::string& post,
                                              const std::string& comb, const std::string& pre_in) {
        B hb(Kernel::Ds41Aux, next_layer, vmds41::kTagHcAttnBoundaryFused);
        hb.l.attrs["k7"] = 1.0;
        hb.l.attrs["k7_layer"] = double(k7_layer);
        hb.l.attrs["tile_rows"] = 88.0;
        hb.l.attrs["dim"] = double(S.hidden);
        hb.l.attrs["hc_iters"] = double(S.hc_iters);
        hb.l.attrs["hc_eps"] = S.hc_eps;
        hb.l.attrs["norm_eps"] = S.cfg.norm_eps;
        hb.phase({{vm::ArTile, "", "fo<" + fr_in + "," + keq + "," + kes + "," + kesum + "," + ids + "," + wt}});
        hb.phase({{vm::HcPost, "", "$hc<fo," + post + "," + comb + ",$hc"}});
        hb.phase({{vm::HcNorm, "", "an<$hc"}});
        hb.phase({{vm::GemvF32, "hc_attn_fn.weight", "amx<an"}});
        hb.phase({{vm::HcActScale, "hc_attn_scale.weight", "apre,apost,acomb<amx"}});
        hb.phase({{vm::HcReduce, "", "ac<$hc," + pre_in}});
        hb.phase({{vm::RmsF32, "attn_norm.weight", "arq,ars<ac"}});
        push(hb);
        attn_pre_pending = true;
    };
    const auto emit_hc_attn_boundary_generic = [&](int32_t next_layer, const std::string& partial,
                                                   const std::string& post, const std::string& comb,
                                                   const std::string& pre_in) {
        B hb(Kernel::Ds41Aux, next_layer, vmds41::kTagHcAttnBoundaryFused);
        hb.l.attrs["k7"] = 0.0;
        hb.l.attrs["tile_rows"] = 256.0;
        hb.l.attrs["dim"] = double(S.hidden);
        hb.l.attrs["hc_iters"] = double(S.hc_iters);
        hb.l.attrs["hc_eps"] = S.hc_eps;
        hb.l.attrs["norm_eps"] = S.cfg.norm_eps;
        hb.phase({{vm::ArTile, "", partial + "<" + partial}});
        hb.phase({{vm::HcPost, "", "$hc<" + partial + "," + post + "," + comb + ",$hc"}});
        hb.phase({{vm::HcNorm, "", "an<$hc"}});
        hb.phase({{vm::GemvF32, "hc_attn_fn.weight", "amx<an"}});
        hb.phase({{vm::HcActScale, "hc_attn_scale.weight", "apre,apost,acomb<amx"}});
        hb.phase({{vm::HcReduce, "", "ac<$hc," + pre_in}});
        hb.phase({{vm::RmsF32, "attn_norm.weight", "arq,ars<ac"}});
        push(hb);
        attn_pre_pending = true;
    };

    // mHC pre-mix pipeline (w29 Trap 4a, model.py Block.forward): a block's attention collapses with the PREVIOUS block's ffn_pre
    // (identity one-hot for the first block of a chain), its FFN collapses with THIS block's attn_pre, and the head collapses with
    // the LAST block's ffn_pre. The carried coefficient is token-global ($fpre / $mfpre: the DSpark chain is its own chain).
    bool bb_started = false, mtp_started = false;
    for (size_t lii = 0; lii < S.layers.size(); ++lii) {
        const Ds41LayerSpec& L = S.layers[lii];
        const int32_t li = L.mtp ? static_cast<int32_t>(S.cfg.n_layers) + L.id : L.id;
        cur_ratio = std::max(L.ratio, 1);
        cur_mtp = L.mtp;
        cur_mtp_id = L.mtp ? L.id : -1;
        cur_nexp = layer_kept_experts(S, L);
        bool& started = L.mtp ? mtp_started : bb_started;
        const std::string carry_pre = L.mtp ? "$mfpre" : "$fpre";
        const std::string attn_pre_src = started ? carry_pre : "$premix0";
        const bool attn_pre_done = !L.mtp && attn_pre_pending;
        if (!L.mtp) attn_pre_pending = false;
        const bool next_backbone = lii + 1u < S.layers.size() && !S.layers[lii + 1u].mtp;
        const int32_t next_li = next_backbone ? S.layers[lii + 1u].id : -1;
        const bool k7_layer_pre = T.k7_moe && !L.mtp && d_recipe && shexp_dot8 && tp == 3 && router_ok && hc_ok;
        // Engram changes $hc before attention. This boundary cannot compute the next layer's
        // attention pre-mix / collapse until that update has happened.
        const bool next_engram = next_backbone && S.layers[lii + 1u].engram && S.engram_cols && T.engram;
        // The fused HC dot uses the strided tree (legacy / V2), not HC_PRE_FAST's contiguous partition.
        // Q2 down must not be absorbed by the Q3-only boundary kernel.
        const bool q2_moe = k7_layer_pre && std::find(T.q2_moe_layers.begin(), T.q2_moe_layers.end(), li) != T.q2_moe_layers.end();
        // FITQ uses the K7 dataflow only as a sizing scaffold. Never fold its down into Q3 HC.
        if (L.fitq_format && (!vjpack::manifest::fitq_tile_bytes(L.fitq_format) || !k7_layer_pre ||
                              q2_moe || ds41_hybrid_q2_layer(S, li) || T.dspark_q2_experts))
            need("FITQ requires a TP3 K7 sizing plan without Q2 overrides", li);
        const bool ffn_boundary_to_next = !L.fitq_format && !q2_moe && !L.mtp && next_backbone && !next_engram && T.fuse_attn_boundary &&
                                          hc_fused && tp > 1 && hc_ok && (!T.hc_pre_fast || T.hc_pre_v2);
        const bool k7_global = ffn_boundary_to_next && k7_layer_pre;
        const std::string fr_name = k7_global ? "$fr" : "fr";
        const std::string fpost_name = ffn_boundary_to_next ? "$fpost" : "fpost";
        const std::string fcomb_name = ffn_boundary_to_next ? "$fcomb" : "fcomb";
        const std::string k7_keq = k7_global ? "$keq" : "keq";
        const std::string k7_kes = k7_global ? "$kes" : "kes";
        const std::string k7_kesum = k7_global ? "$kesum" : "kesum";
        const std::string k7_ids = k7_global ? "$ids" : "ids";
        const std::string k7_wt = k7_global ? "$wt" : "wt";
        const std::string nonk7_fo = (ffn_boundary_to_next && !k7_layer_pre) ? "$fo" : "fo";
        started = true;
        const auto have = [&](const char* role) { return L.t.count(role) > 0; };

        // ---- w29 Trap 5: main-hidden tap at the ATTENTION INPUT of layers [37, 38, 39] (model.py Transformer.forward:
        // `if i in target_layer_ids: main_hiddens.append(h.mean(dim=2))`), in ascending layer order, before hc_pre.
        if (dspark_on && !L.mtp) {
            const auto tit = std::find(dspark_targets.begin(), dspark_targets.end(), L.id);
            if (tit != dspark_targets.end()) {
                const uint32_t slot = static_cast<uint32_t>(tit - dspark_targets.begin());
                B tap(Kernel::Ds41Aux, li, dmtp::kTagMainTap);
                tap.phase({{vm::HcReduce, "", "$main_hidden<$hc,$main_hidden"}});  // mean over hc copies (1/hc)
                tap.l.attrs = {{"slot", double(slot)}, {"source_layer", double(L.id)}, {"hc", double(S.hc)},
                               {"mean_over_hc", 1.0}, {"before_attention", 1.0}, {"not_block_output", 1.0}};
                push(tap);
            }
        }

        // ---- w29 Trap 5: the DSpark (mtp.K) block and its shared head are their own chain, NOT the backbone block.
        // model.py facts: no eh_proj; main_x = main_norm(main_proj(cat([h37.mean(2), h38.mean(2), h39.mean(2)])));
        // DSparkAttention is window-only (compress_ratio 0): main_kv from main_x roped at start_pos and written to the
        // ring, block q/kv roped at start_pos+1 .. start_pos+block_size, non-causal block self-attention over
        // [window | block kv], inverse RoPE on the output; MoE 128 experts top-3 + shared expert; then hc_pre -> norm
        // -> shared lm_head base logits -> 5-step Markov head (embed -> head bias -> tropical argmax) -> confidence.
        if (L.mtp) {
            if (shard_draft) p.shard_attn_layers.push_back(static_cast<uint32_t>(li));
            if (!mtp_prologue_done) {  // stage 0: main_proj (15360->5120) + main_norm, and the draft embed seed
                mtp_prologue_done = true;
                B mp(Kernel::Ffn, li, dmtp::kTagMainProj);
                const vm::Opcode mp_op = S.toggles.dspark_w4_mtp ? vm::GemvQ4A8 : trunk("mtp_main_proj.weight", L.id, L.mtp);
                mp.phase({{mp_op, "mtp_main_proj.weight", "mp<$main_hidden"}});
                mp.phase({{vm::RmsF32, "mtp_main_norm.weight", "$dspark_main_x<mp"}});
                mp.l.attrs = {{"in_dim", double(S.hidden * 3)}, {"dim", double(S.hidden)},
                              {"targets", double(dspark_targets.size())}, {"norm_eps", S.cfg.norm_eps},
                              {"concat_ascending", 1.0}, {"h_mean_dim2", 1.0}, {"forbid_eh_proj", 1.0}};
                push(mp);
                B de(Kernel::Ds41Aux, li, dmtp::kTagDraftEmbed);
                de.phase({{vm::DsparkLookup, "/token_embd.weight", "$mhc<$dspark_did"}});
                de.l.attrs = {{"vocab", double(S.vocab)}, {"block_size", double(mtp_block)}, {"noise_token_id", double(S.dspark_noise_token_id)},
                              {"hc_mult", double(S.hc)}, {"slot0", 1.0}, {"noise_slots", double(mtp_block - 1)}};
                push(de);
            }
            {  // prefill (start_pos == 0): only seed this layer's window ring from main_x; hc/attn/ffn are skipped
                B pf(Kernel::Mla, li, dmtp::kTagPrefillSeed);
                pf.phase({{trunk("attn_kv.weight"), "attn_kv.weight", "pkv<$dspark_main_x"}});
                pf.phase({{vm::RmsF32, "attn_kv_norm.weight", "pkvn<pkv"}});
                pf.phase({{vm::QkNormRopeKv, "", "pkvn<pkvn"}});
                pf.phase({{vm::PagedKvStore, "", std::string("$dspark_pf") + std::to_string(L.id) + "<pkvn"}});
                pf.l.attrs = {{"start_pos_zero_only", 1.0}, {"rope_pos_offset", 0.0}, {"skips_hc_ffn", 1.0},
                              {"window", double(S.window)}, {"D", double(S.head_dim)}, {"quant_fp8", 1.0},
                              {"rope_theta", dmtp::kPlainRopeTheta}, {"rope_factor", dmtp::kPlainRopeFactor},
                              {"rope_original_seq_len", dmtp::kPlainRopeOriginalSeqLen}, {"rope_yarn", 0.0}};
                push(pf);
            }
            // ---- DSparkAttention (window-only, no compressor / indexer)
            const char* mtp_attn_tag = mtp_small ? dmtp::kTagAttnM4 : dmtp::kTagAttnM6;
            B a(Kernel::Mla, li);
            if (hc_fused) {
                emit_hc_pre_fused(li, true, false, attn_pre_src, "");
                a = B(Kernel::Mla, li);
            } else {
                a.phase({{vm::HcNorm, "", "an<$mhc"}});
                a.phase({{vm::GemvF32, "hc_attn_fn.weight", "amx<an"}});
                if (hc_ok) {
                    push(a);
                    B hs(Kernel::Ds41Aux, li, vmds41::kTagHcSplit);
                    hs.phase({{vm::HcActScale, "hc_attn_scale.weight", "apre,apost,acomb<amx"}});
                    push(hs);
                    B hp(Kernel::Ds41Aux, li, vmds41::kTagHcPre);
                    hp.phase({{vm::HcReduce, "", "ac<$mhc," + attn_pre_src}});
                    push(hp);
                    a = B(Kernel::Mla, li);
                } else {
                    a.phase({{vm::HcReduce, "hc_attn_scale.weight", "ac<$mhc,amx"}});
                }
                a.phase({{vm::RmsF32, "attn_norm.weight", "arq,ars<ac"}});
            }
            a.phase({{trunk("attn_q_a.weight"), "attn_q_a.weight", "qr<arq,ars"},
                     {trunk("attn_kv.weight"), "attn_kv.weight", "kv<arq,ars"}});
            a.phase({{vm::RmsF32, "attn_q_a_norm.weight", "qn<qr"},
                     {vm::RmsF32, "attn_kv_norm.weight", "kvn<kv"}});
            a.phase({{vm::QuantizeF32, "", "qq,qs<qn"}});
            a.l.tag = mtp_attn_tag;
            a.l.attrs = {{"rope_pos_offset", 1.0}, {"block_rope_positions", double(mtp_block)},
                         {"attn_mask", 1.0}, {"compress_ratio", 0.0}, {"kv_fp8_act_quant", 1.0},
                         {"rope_theta", dmtp::kPlainRopeTheta}, {"rope_factor", dmtp::kPlainRopeFactor},
                         {"rope_original_seq_len", dmtp::kPlainRopeOriginalSeqLen}, {"rope_yarn", 0.0}};
            push(a);
            // main_x -> wkv -> kv_norm -> RoPE @ start_pos -> act_quant -> ring slot start_pos % window
            B mk(Kernel::Mla, li, dmtp::kTagMainKv);
            mk.phase({{trunk("attn_kv.weight"), "attn_kv.weight", "mkv<$dspark_main_x"}});
            mk.phase({{vm::RmsF32, "attn_kv_norm.weight", "mkvn<mkv"}});
            mk.phase({{vm::QkNormRopeKv, "", "mkvn<mkvn"}});
            mk.l.attrs = {{"source_main_x", 1.0}, {"rope_pos_offset", 0.0}, {"quant_fp8", 1.0},
                          {"rope_theta", dmtp::kPlainRopeTheta}, {"rope_factor", dmtp::kPlainRopeFactor},
                          {"rope_yarn", 0.0}};
            push(mk);
            if (ring_fuse) {
                B kr(Kernel::Ds41KvRing, li, vmds41::kTagRingFuse);
                kr.phase({{vm::PagedKvStore, "", "<mkvn"}});
                kr.l.attrs = {{"source_main_x", 1.0}, {"rope_pos_offset", 0.0}, {"slot_mod_window", 1.0},
                              {"window", double(S.window)}, {"D", double(S.head_dim)}};
                push(kr);
            } else {
                B kb(Kernel::Ds41Aux, li, vmds41::kTagBf16);
                kb.phase({{vm::ConvertF32ToF16, "", "mkvb<mkvn"}});
                push(kb);
                B kr(Kernel::Ds41KvRing, li, vmds41::kTagRingWrite);
                kr.phase({{vm::PagedKvStore, "", "<mkvb"}});
                kr.l.attrs = {{"source_main_x", 1.0}, {"rope_pos_offset", 0.0}, {"slot_mod_window", 1.0},
                              {"window", double(S.window)}, {"D", double(S.head_dim)}};
                push(kr);
            }
            a = B(Kernel::Mla, li);
            a.phase({{trunk("attn_q_b.weight"), "attn_q_b.weight", "qh<qq,qs"}});
            a.phase({{vm::QkNormRopeKv, "", "qh<qh"}, {vm::QkNormRopeKv, "", "kvn<kvn"}});
            a.phase({{vm::LatentAttention, "attn_sinks.weight", "o<qh,kvn,mkvn"}});
            a.l.tag = mtp_attn_tag;
            a.l.attrs = {{"block_kv_rows", double(mtp_block)}, {"rope_pos_offset", 1.0},
                         {"non_causal_block_self", 1.0}, {"window_plus_block", 1.0},
                         {"rope_theta", dmtp::kPlainRopeTheta}, {"rope_factor", dmtp::kPlainRopeFactor},
                         {"rope_original_seq_len", dmtp::kPlainRopeOriginalSeqLen}, {"rope_yarn", 0.0}};
            push(a);
            // inverse RoPE on the o tail (model.py apply_rotary_emb(o[..., -rd:], freqs_cis, True))
            B ir(Kernel::Mla, li, dmtp::kTagInvRope);
            ir.phase({{vm::QkNormRopeKv, "", "o<o"}});
            ir.l.attrs = {{"inverse", 1.0}, {"rope_pos_offset", 1.0}, {"rope_dim", double(S.rope)},
                          {"rope_theta", dmtp::kPlainRopeTheta}, {"rope_factor", dmtp::kPlainRopeFactor},
                          {"rope_original_seq_len", dmtp::kPlainRopeOriginalSeqLen}, {"rope_yarn", 0.0}};
            push(ir);
            if (olora_ok) {  // act-quant o, bf16 cast, grouped wo_a, wo_b
                B cv(Kernel::Ds41Aux, li, vmds41::kTagBf16);
                cv.phase({{vm::ConvertF32ToF16, "", "ob<o"}});
                push(cv);
                B wa(Kernel::Ds41OLora, li, vmds41::kTagWoA);
                if (S.toggles.dspark_ultra_draft && (S.toggles.woa_w4 || S.toggles.dspark_w4_mtp))
                    wa.l.attrs["draft_woa_w4"] = 1;
                wa.phase({{vm::GemvQ8Dp4a, "attn_o_a.weight", "oa<ob"}});
                push(wa);
                B wb(Kernel::Mla, li);
                wb.phase({{vm::QuantizeF32, "", "oaq,oas<oa"}});
                wb.phase({{trunk("attn_o_b.weight"), "attn_o_b.weight", "mo<oaq,oas"}});
                const bool ar_here = tp > 1 && (!p.replicate_mixer || shard_draft);
                if (ar_here && !hc_fused) wb.phase({{vm::ArTile, "", "mo<mo"}});
                if (hc_ok) {
                    push(wb);
                    if (ar_here && hc_fused) emit_hc_post_fused(li, "$mhc", "mo", "apost", "acomb");
                    else {
                        B hq(Kernel::Ds41Aux, li, vmds41::kTagHcPost);
                        hq.phase({{vm::HcPost, "", "$mhc<mo,apost,acomb,$mhc"}});
                        push(hq);
                    }
                } else {
                    wb.phase({{vm::HcPost, "", "$mhc<mo,amx,$mhc"}});
                    push(wb);
                }
            } else {
                a = B(Kernel::Mla, li);
                a.phase({{vm::QuantizeF32, "", "oq,os<o"}});
                a.phase({{trunk("attn_o_a.weight"), "attn_o_a.weight", "oa<oq,os"}});
                a.phase({{vm::QuantizeF32, "", "oaq,oas<oa"}});
                a.phase({{trunk("attn_o_b.weight"), "attn_o_b.weight", "mo<oaq,oas"}});
                const bool ar_here = tp > 1 && !p.replicate_mixer;
                if (ar_here && !hc_fused) a.phase({{vm::ArTile, "", "mo<mo"}});
                if (hc_ok) {
                    push(a);
                    if (ar_here && hc_fused) emit_hc_post_fused(li, "$mhc", "mo", "apost", "acomb");
                    else {
                        B hq(Kernel::Ds41Aux, li, vmds41::kTagHcPost);
                        hq.phase({{vm::HcPost, "", "$mhc<mo,apost,acomb,$mhc"}});
                        push(hq);
                    }
                } else {
                    a.phase({{vm::HcPost, "", "$mhc<mo,amx,$mhc"}});
                    push(a);
                }
            }
            // ---- DSpark MoE: 128 routed experts top-3 (sqrtsoftplus) + shared expert, separate M templates
            B f(Kernel::Ffn, li);
            if (hc_fused) {
                emit_hc_pre_fused(li, true, true, "", carry_pre);
                f = B(Kernel::Ffn, li);
            } else {
                f.phase({{vm::HcNorm, "", "fn<$mhc"}});
                f.phase({{vm::GemvF32, "hc_ffn_fn.weight", "fmx<fn"}});
                if (hc_ok) {
                    push(f);
                    B hs(Kernel::Ds41Aux, li, vmds41::kTagHcSplit);
                    hs.phase({{vm::HcActScale, "hc_ffn_scale.weight", carry_pre + ",fpost,fcomb<fmx"}});
                    push(hs);
                    B hp(Kernel::Ds41Aux, li, vmds41::kTagHcPre);
                    hp.phase({{vm::HcReduce, "", "fc<$mhc,apre"}});
                    push(hp);
                    f = B(Kernel::Ffn, li);
                } else {
                    f.phase({{vm::HcReduce, "hc_ffn_scale.weight", "fc<$mhc,fmx"}});
                }
                f.phase({{vm::RmsF32, "ffn_norm.weight", "fr<fc"}});
            }
            ffn_act(f);
            if (router_ok && mtp_router_ok) {
                push(f);
                B rt(Kernel::Ds41Router, li, vmds41::kTagRouter);
                rt.phase({{vm::MoeRouterTopK, "exp_probs_b.bias", "ids,wt<lg"}});
                push(rt);
                f = B(Kernel::Ffn, li);
            } else {
                f.phase({{vm::MoeRouterTopK, "exp_probs_b.bias", "ids,wt<lg"}});
            }
            const bool q2_experts = dspark_on && S.toggles.dspark_q2_experts && recipe == Ds41Recipe::DTrunkW4;
            const Opcode mtp_gu = q2_experts ? vm::GemvQ2Dot8 : gu;
            const Opcode mtp_dn = q2_experts ? vm::GemvQ2Dot8 : dn;
            f.phase({{mtp_gu, "ffn_gate_exps.weight", "eg<frq,frs,ids"},
                     {mtp_gu, "ffn_up_exps.weight", "eu<frq,frs,ids"},
                     {trunk("ffn_gate_shexp.weight"), "ffn_gate_shexp.weight", "sg<" + shexp_act},
                     {trunk("ffn_up_shexp.weight"), "ffn_up_shexp.weight", "su<" + shexp_act}});
            f.phase({{vm::ActMulQ8, "expert_swiglu_limit", "eq,es<eg,eu"}, {vm::ActMulQ8, "expert_swiglu_limit", "sq,ss<sg,su"}});  // DS41 silu(min(g,L))*clamp(u,+-L), L=swiglu_limit (shared expert too)
            f.phase({{mtp_dn, "ffn_down_exps.weight", "ed<eq,es,ids"},
                     {trunk("ffn_down_shexp.weight"), "ffn_down_shexp.weight", "sd<sq,ss"}});
            f.phase({{vm::MoeExpertCombine, "", "cm<ed,wt"}});
            if (hc_fused && tp > 1) {
                f.phase({{vm::ResidualAddF32, "", "fo<cm,sd"}});
            } else {
                if (tp > 1) f.phase({{vm::ArTile, "", "cm,sd<cm,sd"}});
                f.phase({{vm::ResidualAddF32, "", "fo<cm,sd"}});
            }
            // VJ_DS41_DSPARK_Q2_EXPERTS=1 routes the mtp.0/1/2 MoE through the gated vj_ds41_k7_q2 path tag (still the
            // std::vector<...> of the DSpark FFN launch); off keeps the original mtp_ffn_m4/m6 tags byte-for-byte.
            f.l.tag = q2_experts ? vmds41::kTagK7Q2 : (mtp_small ? dmtp::kTagFfnM4 : dmtp::kTagFfnM6);
            f.l.attrs = {{"n_experts", double(mtp_experts)}, {"top_k", double(S.mtp_top_k)},
                         {"swiglu_limit", double(S.swiglu_limit)}, {"route_scale", double(S.route_scale)},
                         {"shared_expert", 1.0}, {"m_dispatch_m6", mtp_small ? 0.0 : 1.0},
                         {"m_block", double(mtp_m_block)}, {"m_verify", double(mtp_m_verify)}};
            if (q2_experts) {
                f.l.attrs["dspark_q2_experts"] = 1.0;
                f.l.attrs["dspark_q2_group"] = double(ds41_dspark_q2::kQ2ExpertsGroup);
                f.l.attrs["dspark_q2_draft_only"] = 1.0;
            }
            if (hc_fused && tp > 1) {
                push(f);
                emit_hc_post_fused(li, "$mhc", "fo", "fpost", "fcomb");
            } else if (hc_ok) {
                push(f);
                B hq(Kernel::Ds41Aux, li, vmds41::kTagHcPost);
                hq.phase({{vm::HcPost, "", "$mhc<fo,fpost,fcomb,$mhc"}});
                push(hq);
            } else {
                f.phase({{vm::HcPost, "", "$mhc<fo,fmx,$mhc"}});
                push(f);
            }
            // ---- DSpark forward_head (emitted once, after the last stage): hc_pre -> mtp_norm -> shared lm_head
            // base logits for all 5 rows -> 5-step autoregressive Markov head -> confidence_head.
            if (L.id == static_cast<int>(S.cfg.n_mtp_layers) - 1 && !mtp_head_done) {
                mtp_head_done = true;
                B hx(Kernel::Ds41Aux, li, dmtp::kTagHeadCollapse);
                hx.phase({{vm::HcReduce, "", "dhead_x<$mhc,$mfpre"}});
                hx.l.attrs = {{"hc", double(S.hc)}, {"dim", double(S.hidden)}, {"premix_last_ffn", 1.0}};
                push(hx);
                B hn(Kernel::Ffn, li, dmtp::kTagHeadNorm);
                hn.phase({{vm::RmsF32, "mtp_norm.weight", "dhead_n<dhead_x"}});
                hn.l.attrs = {{"norm_eps", S.cfg.norm_eps}, {"dim", double(S.hidden)}};
                push(hn);
                B hb(Kernel::Ffn, li, dmtp::kTagHeadBase);
                hb.phase({{vm::GemvQ8Dp4a, "/output.weight", "logits_all<dhead_n"}});
                hb.l.attrs = {{"full_logits", 1.0}, {"rows", double(mtp_block)}, {"vocab", double(S.vocab)},
                              {"tp_vocab_shards", double(tp)}, {"rank0_rows", double(mtp_vocab_shard)}};
                push(hb);
                const char* mk_tag = mtp_shortlist_rows ? dmtp::kTagMarkovShortlist : dmtp::kTagMarkovFull;
                for (uint32_t s = 0; s < mtp_block; ++s) {
                    const std::string sid = std::to_string(s);
                    const std::string me = "me" + sid, mb = "mb" + sid;
                    B me_l(Kernel::Ds41Aux, li, dmtp::kTagMarkovEmbed);
                    me_l.phase({{vm::DsparkLookup, "mtp_markov_embed.weight", me + "<$did" + sid}});
                    me_l.l.attrs = {{"step", double(s)}, {"markov_rank", double(S.dspark_markov_rank)},
                                    {"vocab", double(S.vocab)}};
                    push(me_l);
                    B mh_l(Kernel::Attn, li, mk_tag);
                    mh_l.phase({{vm::GemvF32, "mtp_markov_head.weight", mb + "<" + me}});
                    mh_l.phase({{vm::ReduceArgmax, "", "$did" + std::to_string(s + 1) + "<" + mb + ",logits_all"}});
                    mh_l.l.attrs = {{"step", double(s)}, {"markov_rank", double(S.dspark_markov_rank)},
                                    {"vocab", double(S.vocab)}, {"tp_shards", double(tp)},
                                    {"vocab_shard_rows", double(mtp_vocab_shard)},
                                    {"tropical_argmax_u64", 1.0}, {"bias_before_reduce", 1.0},
                                    {"base_logits_row", double(s)}, {"shortlist_rows", double(mtp_shortlist_rows)},
                                    {"shortlist_shard_rows", double(mtp_shortlist_shard)},
                                    {"gumbel_max_if_temp_gt0", 1.0}};
                    push(mh_l);
                }
                {
                    std::string cf_in = "dhead_x";
                    for (uint32_t s = 0; s < mtp_block; ++s) cf_in += ",me" + std::to_string(s);
                    B cf(Kernel::Ffn, li, dmtp::kTagConfidence);
                    cf.phase({{vm::GemvF32, "mtp_confidence.weight", "!confidence<" + cf_in}});
                    cf.l.attrs = {{"in_dim", double(S.hidden + S.dspark_markov_rank)}, {"out_dim", 1.0},
                                  {"rows", double(mtp_block)}, {"hidden_dim", double(S.hidden)},
                                  {"markov_rank", double(S.dspark_markov_rank)}, {"f32_proj", 1.0},
                                  {"raw_logit", 1.0}};
                    push(cf);
                }
            }
            if (!hc_ok)
                need(T.hc ? "mHC Sinkhorn residual mixing (hc_sinkhorn_iters, hc_mult != 4): vj_ds41_hc is built for hc_mult 4"
                          : "mHC standalone kernels disabled (VJ_DS41_HC=0): the DSpark chain needs the model.py mHC pipeline",
                     li);
            if (!router_ok || !mtp_router_ok)
                need("sqrtsoftplus router: no vj_router_r{R}k{K} variant for this DSpark n_experts / top_k / norm_topk_prob", li);
            if (!T.aux)
                need("f32_to_bf16 casts disabled (VJ_DS41_AUX=0): the DSpark ring write and wo_a read bf16 rows", li);
            if (!olora_ok)
                need("grouped (block-diagonal over o_groups) wo_a projection: shape outside vj_mla_olora (dg % 32)", li);
            if (!ring_ok)
                need("sliding-window KV ring: no window / head_dim % 32 != 0", li);
            if (!mtp_m_ok)
                need("DSpark block M = " + std::to_string(mtp_block) + " outside the two lowered templates (M <= 4 / M = 5..6)", li);
            if (S.toggles.dspark_q2_experts && recipe != Ds41Recipe::DTrunkW4)
                need("VJ_DS41_DSPARK_Q2_EXPERTS=1 requires Recipe D (VJ_Q3_DOT8 routed experts)", li);
            if (S.toggles.dspark_ultra_draft && L.id == 0) {
                if (S.toggles.dspark_head_q2)
                    need("DSpark ultra: VJ_DS41_DSPARK_HEAD_Q2 has no bound proposal GEMV", li);
                if (S.toggles.dspark_q2_experts)
                    need("DSpark ultra: VJ_DS41_DSPARK_Q2_EXPERTS has no straight Q2/A4 expert chain", li);
            }
            if (mtp_fast) {
                if (!d_recipe)
                    need("VJ_DS41_DSPARK_FAST_DRAFT=1 requires Recipe D (Q3 routed + W4 shared experts)", li);
                if (tp != 3u)
                    need("VJ_DS41_DSPARK_FAST_DRAFT=1 requires TP=3 (3-way striped 32K FR-Spec draft head + BAR0 direct_push_3)", li);
                if (mtp_shortlist_rows != dmtp::kShortlistRows)
                    need("VJ_DS41_DSPARK_FAST_DRAFT=1 requires the 32K shortlist draft head", li);
            }
            continue;
        }

        if (L.engram && S.engram_cols && S.toggles.engram) {
            // Opus MLA_VK_SEAM_SPEC s4: the rows are decoded on the host (EngramStreamer two-region read, e4m3 * e8m0 -> bf16) into the
            // token-global $en<L> (n_cols x head_dim fp32), then QuantizeF32 -> wkv GEMV (engram_kv) -> the standalone DS41 engram
            // op (vj_ds41_engram: gate = sigmoid(copysign(sqrt(max|dot|, 1e-6), dot)), $hc += gate * value). The HY4 EngramRows /
            // EngramGate / EngramDelta never appear on a DS41 backbone plan; engram_embed.weight is never uploaded.
            const std::string en = "$en" + std::to_string(L.id);
            p.host_writes.push_back(en);
            const vm::Opcode engram_op = trunk("engram_kv.weight", L.id, L.mtp);
            const auto wi = L.t.find("engram_kv.weight");
            const uint64_t full_rows = uint64_t(S.hc + 1u) * S.hidden;
            const bool shard = T.shard_engram_kv && S.hc == 4 && wi != L.t.end() && wi->second.rows == full_rows &&
                               wi->second.cols == uint64_t(S.engram_cols) * S.engram_head_dim && wi->second.cols &&
                               wi->second.cols <= 8192u && !(wi->second.cols % 32u) &&
                               engram_gather::eligible(full_rows, tp);
            const bool fuse_q = T.zero_vm_blocks && T.trunk_gemv;
            if (fuse_q || shard) {
                // Shard output rows, not K: each output keeps its original dot/reduction order.
                // The nonlinear gate consumes full key and value vectors before attention, so gather them here.
                if (!fuse_q) {
                    B e(Kernel::Engram, li);
                    e.phase({{vm::QuantizeF32, "", "enq,ens<" + en}});
                    push(e);
                }
                B t(Kernel::Ds41OLora, li, vmds41::kTagTrunkGemv);
                t.phase({{engram_op, "engram_kv.weight", std::string(shard ? "ekv_local<" : "ekv<") +
                                                        (fuse_q ? en : "enq,ens")}});
                if (fuse_q) t.l.attrs["fuse_q"] = 1.0;
                if (shard) t.l.attrs["engram_full_rows"] = double(full_rows);
                push(t);
                if (shard) {
                    B g(Kernel::Ds41Aux, li, vmds41::kTagEngramGather);
                    g.phase({{vm::ArTile, "", "ekv<ekv_local"}}); // nominal op for shared BAR0 epoch/fences
                    g.l.attrs["engram_full_rows"] = double(full_rows);
                    push(g);
                }
            } else {
                B e(Kernel::Engram, li);
                e.phase({{vm::QuantizeF32, "", "enq,ens<" + en}});
                if (!trunk_split(e, li, engram_op, "engram_kv.weight", "ekv<enq,ens")) {
                    e.phase({{engram_op, "engram_kv.weight", "ekv<enq,ens"}});
                    push(e);
                }
            }
            B ee(Kernel::Ds41Engram, li, vmds41::kTagEngram);
            ee.phase({{vm::HcPost, "engram_q.weight", "$hc<$hc,ekv"}});  // roles engram_q / engram_k -> qk = q * k fp32 [4][5120]
            ee.l.attrs = {{"hc", double(S.hc)}, {"dim", double(S.hidden)}, {"eps", 1e-20}, {"rows", double(S.engram_cols)},
                          {"row_dim", double(S.engram_head_dim)}};
            push(ee);
        }

        // ---- attention. A kv / index source runs its compressor and indexer in an Index launch between the two halves of the
        // attention (the indexer needs the q-LoRA residual; the index kernel carries GemvQ8Dp4a but not GemvF32, so the
        // BF16 compressor / indexer projections run through their Q8 image).
        const bool pool = L.t.count("attn_comp_kv.weight") > 0;  // this layer owns the compressed-KV cache (kv source)
        const bool side = pool || L.index_source;
        B a(Kernel::Mla, li);
        if (hc_fused) {
            if (!attn_pre_done) emit_hc_pre_fused(li, false, false, attn_pre_src, "");
            a = B(Kernel::Mla, li);
        } else {
            a.phase({{vm::HcNorm, "", "an<$hc"}});
            a.phase({{vm::GemvF32, "hc_attn_fn.weight", "amx<an"}});
            if (hc_ok) {  // mHC: pre / post / comb from the 24 mixes (split + Sinkhorn), then the pre-weighted collapse
                push(a);
                B hs(Kernel::Ds41Aux, li, vmds41::kTagHcSplit);
                hs.phase({{vm::HcActScale, "hc_attn_scale.weight", "apre,apost,acomb<amx"}});
                push(hs);
                B hp(Kernel::Ds41Aux, li, vmds41::kTagHcPre);
                hp.phase({{vm::HcReduce, "", "ac<$hc," + attn_pre_src}});
                push(hp);
                a = B(Kernel::Mla, li);
            } else {
                a.phase({{vm::HcReduce, "hc_attn_scale.weight", "ac<$hc,amx"}});
            }
            if (S.toggles.trunk_gemv && S.toggles.rms_quant) {
                push(a);
                B rn(Kernel::Ds41Rms, li, vmds41::kTagRmsQuant);
                rn.phase({{vm::RmsF32, "attn_norm.weight", "arq,ars<ac"}});
                rn.l.attrs = {{"dim", double(S.hidden)}, {"norm_eps", S.cfg.norm_eps}};
                push(rn);
                a = B(Kernel::Mla, li);
            } else {
                a.phase({{vm::RmsF32, "attn_norm.weight", "arq,ars<ac"}});
            }
        }
        const bool rms_quant = S.toggles.trunk_gemv && S.toggles.rms_quant;
        // VJ_DS41_WOA_TP3 + TRUNK_GEMV: the two attention norms and their QuantizeF32 run as the same
        // standalone vj_ds41_quant_aux rows (Kernel::Ds41Aux, tag rms_quant) so no bytecode vj_vm_mla_block
        // is left on the WOA_TP3 trunk path.
        const bool woa_aux_norms = p.woa_tp3 && S.toggles.trunk_gemv;
        // VJ_DS41_FUSE_QKV=1 (opt-in, requires TRUNK_GEMV=1): wq_a + wkv read the same Q8 activation image, so one
        // vj_ds41_trunk_gemv_dual launch covers both (WGs 0..grid_a-1 -> qr, grid_a..grid_a+grid_b-1 -> kv). The
        // dual kernel also covers the VJ_DS41_QKV_W4=1 / VJ_DS41_TRUNK_ALL_W4=1 W4A8 weight images (same shared int8
        // activation, VJ_Q4_DOT8 nibble planes), so the W4 transcode never unfuses the pair into two launches.
        const vm::Opcode qkv_a_op = trunk("attn_q_a.weight");
        const vm::Opcode qkv_kv_op = trunk("attn_kv.weight");
        const bool qkv_same_q8 = qkv_a_op == vm::GemvQ8Dp4a && qkv_kv_op == vm::GemvQ8Dp4a;
        const bool qkv_same_w4a8 = qkv_a_op == vm::GemvQ4A8 && qkv_kv_op == vm::GemvQ4A8;
        const bool fuse_qkv = S.toggles.trunk_gemv && S.toggles.fuse_qkv && (qkv_same_q8 || qkv_same_w4a8);
        const auto rms_width = [](uint32_t n) { return n && n <= 8192u && (n & 31u) == 0u; };
        const bool fuse_dual_rms = fuse_qkv && rms_quant &&
                                   (S.toggles.fuse_dual_qkv_rms || S.toggles.fuse_dual_rms_v2) &&
                                   rms_width(S.q_lora) && rms_width(S.head_dim);
        const auto append_rms_pair = [&](B& b) {
            b.phase({{vm::RmsF32, "attn_q_a_norm.weight", "qn<qr"},
                     {vm::RmsF32, "attn_kv_norm.weight", "kvn<kv"}});
            b.phase({{vm::QuantizeF32, "", "qq,qs<qn"}});
            b.l.attrs = {{"eps", double(S.cfg.norm_eps)}};
        };
        if (fuse_qkv) {
            push(a);
            B t(fuse_dual_rms ? Kernel::Ds41Rms : Kernel::Ds41OLora, li,
                fuse_dual_rms ? vmds41::kTagDualQkvRms : vmds41::kTagTrunkGemvDual);
            t.phase({{qkv_a_op, "attn_q_a.weight", "qr<arq,ars"},
                     {qkv_kv_op, "attn_kv.weight", "kv<arq,ars"}});
            if (fuse_dual_rms) append_rms_pair(t);
            push(t);
            // Collapse only the adjacent, fully bound attention HC -> dual
            // pair. In particular never cross an Engram update to $hc.
            if (T.raw_sol_v2 && !L.mtp && fuse_dual_rms && qkv_same_w4a8 && T.hc_pre_v2 &&
                S.hidden == 5120 && S.q_lora == 1280 && S.head_dim == 512 && p.launches.size() >= 2) {
                auto& pre = p.launches[p.launches.size()-2];
                const auto& dual = p.launches.back();
                if (pre.layer == li && pre.tag == vmds41::kTagHcPreFused && pre.ops.size() == 9 &&
                    pre.roles.back() == "attn_norm.weight") {
                    pre.kernel = dual.kernel;
                    pre.tag = dual.tag;
                    pre.attrs.insert(dual.attrs.begin(), dual.attrs.end());
                    pre.attrs["sol_dual"] = 1;
                    pre.ops.push_back(vm::GridBarrier);
                    pre.roles.emplace_back(); pre.io.emplace_back();
                    pre.activation_layout.push_back(ActivationLayout::Unknown);
                    pre.ops.insert(pre.ops.end(), dual.ops.begin(), dual.ops.end());
                    pre.roles.insert(pre.roles.end(), dual.roles.begin(), dual.roles.end());
                    pre.io.insert(pre.io.end(), dual.io.begin(), dual.io.end());
                    pre.activation_layout.insert(pre.activation_layout.end(), dual.activation_layout.begin(), dual.activation_layout.end());
                    p.launches.pop_back();
                }
            }
            a = B(Kernel::Mla, li);
        } else if (!(trunk_split(a, li, qkv_a_op, "attn_q_a.weight", "qr<arq,ars") &&
                     trunk_split(a, li, qkv_kv_op, "attn_kv.weight", "kv<arq,ars"))) {
            a.phase({{qkv_a_op, "attn_q_a.weight", "qr<arq,ars"},
                     {qkv_kv_op, "attn_kv.weight", "kv<arq,ars"}});
        }
        // RmsF32 emits fp32 or int8 only; the W4 readers of qq need packed int4 + {scale, sum}, which QuantizeF32 produces.
        // The two tiny independent norms run as one 2-WG vj_ds41_rms_quant_pair launch (block 0 = q_a norm + quant,
        // block 1 = kv norm fp32) instead of two separate 1-WG launches: zero data dependency, two CUs in one launch.
        if (fuse_dual_rms) {
            // Both RMS rows are owned by the dual launch's last-arrival WGs.
        } else if (rms_quant) {
            B rq(Kernel::Ds41Rms, li, vmds41::kTagRmsQuantPair);
            append_rms_pair(rq);
            push(rq);
        } else if (woa_aux_norms) {
            const Kernel rk_kernel = woa_aux_norms ? Kernel::Ds41Aux : Kernel::Ds41Rms;
            B rq(rk_kernel, li, vmds41::kTagRmsQuant);
            rq.phase({{vm::RmsF32, "attn_q_a_norm.weight", "qn<qr"}});
            rq.phase({{vm::QuantizeF32, "", "qq,qs<qn"}});
            rq.l.attrs = {{"eps", double(S.cfg.norm_eps)}};
            push(rq);
            B rk(rk_kernel, li, vmds41::kTagRmsQuant);
            rk.phase({{vm::RmsF32, "attn_kv_norm.weight", "kvn<kv"}});
            rk.l.attrs = {{"eps", double(S.cfg.norm_eps)}};
            push(rk);
        } else {
            a.phase({{vm::RmsF32, "attn_q_a_norm.weight", "qn<qr"}, {vm::RmsF32, "attn_kv_norm.weight", "kvn<kv"}});
            a.phase({{vm::QuantizeF32, "", "qq,qs<qn"}});
        }
        // Opus MLA_VK_SEAM_SPEC s3 (parity CSA): no LatentAttention / KPoolGate / IndexerScore / IndexerTopK / QkNormRopeKv /
        // PagedKvStore on a DS41 backbone layer. Compressor, index key, scoring, selection and attention are standalone
        // dispatches over per-layer state the engine allocates (win[L], cmp[S], ikey[S], pool[S], sel[S], cmask).
        const auto sel_ids = [&](int id) { return std::find(S.selection_backbone.begin(), S.selection_backbone.end(), id) != S.selection_backbone.end(); };
        const auto last_le = [&](const std::vector<int>& v, int id) { int r = -1; for (int x : v) if (x <= id && x > r) r = x; return r; };
        const auto ratio_of = [&](int id) { for (const Ds41LayerSpec& q : S.layers) if (!q.mtp && q.id == id) return q.ratio; return -1; };
        const int kv_src = L.ratio > 0 ? last_le(S.cfg.kv_source_layers, L.id) : -1;
        const int sel_src = L.ratio > 0 ? last_le(S.cfg.index_source_layers, L.id) : -1;
        const bool csa_ok = olora_ok && ring_ok && S.head_dim == 512 && S.rope == 64 && S.heads == 64 && S.window == 128 &&
                            (L.ratio == 0 || (L.ratio <= 16 && kv_src >= 0 && sel_src >= 0 && sel_ids(kv_src) && sel_ids(sel_src) &&
                                              ratio_of(kv_src) == L.ratio && S.idx_heads == 32 && S.idx_dim == 128 && S.idx_topk == 512));
        if (!csa_ok)
            need("DS41 CSA attention: needs head_dim 512 / rope 64 / 64 heads / window 128, the ring + grouped wo_a, and (ratio > 0) a "
                 "kv / index source layer <= this layer inside the selection with the same ratio (A15: sparse --layers slices)", li);
        const bool shard_layer = p.shard_attn_tp3 && csa_ok;
        if (shard_layer) p.shard_attn_layers.push_back(static_cast<uint32_t>(L.id));
        const double r_src = ratio_of(kv_src) > 0 ? double(ratio_of(kv_src)) : double(std::max(L.ratio, 0));
        // VJ_DS41_SHARD_ENGRAM_AND_TAIL=1: fused raw M=1 non-core tail. Shape-gated, backbone-only, and off for
        // DSpark / fast-prefill / verify so the default and non-scalar plans are untouched.
        const bool tail_verify_env = [] {
            const char* v = ds41_verify_setting();
            return v && *v && std::strcmp(v, "0") != 0;
        }();
        const bool tail_geom = csa_ok && !L.mtp && S.heads == 64 && S.head_dim == 512 && S.rope == 64 &&
                               S.idx_heads == 32 && S.idx_dim == 128 && S.idx_topk == 512 && S.q_lora && S.hidden &&
                               (S.q_lora & 31u) == 0u && (S.hidden & 31u) == 0u && S.q_lora <= 8192u && S.hidden <= 8192u &&
                               trunk("indexer.attn_q_b.weight", L.id, L.mtp) == vm::GemvQ4Dot8;
        // The verdict above needs the real q_b opcode; recompute without the placeholder comparison.
        const bool tail_layer = T.tail_fuse && !T.dspark && !tail_verify_env && tail_geom &&
                                !dspark_on && L.index_source;
        const bool tail_proj_ok = tail_layer && trunk("indexer.attn_q_b.weight", L.id, L.mtp) == vm::GemvQ4Dot8;
        const bool tail_pool_ok = !pool || L.t.count("indexer.attn_k.weight") > 0;
        // VJ_DS41_IKEY_MXFP4 applies to dword-aligned packed rows (idx_dim % 128 == 0; DS4.1: 128 -> 68 B rows).
        const bool ikey_mx4 = T.ikey_mx4 && S.idx_dim > 0u && (S.idx_dim % 128u) == 0u;
        const bool tail_use = tail_proj_ok && tail_pool_ok && !ikey_mx4;  // the fused tail writes fp32 ikey rows
        // Independent of the raw replay short-index cut: always maintain both caches.
        const bool kv_comp = T.kv_comp_fuse && pool && !tail_use && csa_ok && !L.mtp && !ikey_mx4 &&
            !tail_verify_env && !dspark_on && T.zero_vm_blocks && T.trunk_gemv &&
            S.hidden == 5120 && L.t.count("indexer.attn_k.weight") &&
            ((L.ratio == 2 && L.t.count("attn_comp_gate.weight")) ||
             (L.ratio == 1 && !L.t.count("attn_comp_gate.weight")));
        const auto csa = [&](Kernel k, const char* tag, const char* role, const std::string& io, std::map<std::string, double> at) {
            B x(k, li, tag);
            x.phase({{vm::ConvertF32ToF16, role, io}});
            x.l.attrs = std::move(at);
            x.l.attrs["ratio"] = double(L.ratio);
            x.l.attrs["kv_src"] = double(kv_src);
            x.l.attrs["sel_src"] = double(sel_src);
            x.l.attrs["src_ratio"] = r_src;
            if (shard_layer && k == Kernel::Ds41CsaAttn) {
                x.l.attrs["shard_attn"] = 1.0;
                x.l.attrs["shard_heads"] = double(S.heads);
            }
            if (shard_layer && tag == vmds41::kTagCsaRope && io.rfind("qh<", 0) == 0)
                x.l.attrs["shard_heads"] = double(S.heads);
            push(x);
        };
        const bool raw_idx_ok = T.raw_idx_fuse && !L.mtp && S.idx_heads > 0u && S.idx_heads <= 32u &&
                                S.idx_dim > 0u && (S.idx_dim & 31u) == 0u && !tail_use &&
                                (!ikey_mx4 || S.idx_dim == 128u);  // the _mx4 twin is specialised to dim 128
        // VJ_DS41_IKEY_MXFP4: ikey rows are written by fp4 row mode 2 (packed) instead of mode 0 (fp32 image);
        // every ikey reader carries the format so the engine binds the matching twin and checks the source layer.
        // The attr exists only when the toggle is on, so default plans are unchanged.
        const double ikey_mode = ikey_mx4 ? 2.0 : 0.0;
        const auto with_ikey_fmt = [&](std::map<std::string, double> at) {
            if (ikey_mx4) at["ikey_fmt"] = 1.0;
            return at;
        };
        const auto emit_idx_score_select = [&]() {
            const bool two_level = cand_ok && S.candidate_source >= 0 && L.id >= S.candidate_source;
            const double sel_flags = !two_level ? 0.0 : (L.id == S.candidate_source ? double(vmds41::kIdxSelBuildMask) : double(vmds41::kIdxSelUseMask));
            if (raw_idx_ok) {
                B x(Kernel::Ds41Csa, li, vmds41::kTagCsaScoreSelect);
                x.phase({{vm::ConvertF32ToF16, "", "<iq,iw"}});
                x.l.attrs = {{"heads", double(S.idx_heads)}, {"dim", double(S.idx_dim)},
                             {"flags", sel_flags}, {"block_size", double(S.cand_block_size)},
                             {"topk_blocks", double(S.cand_topk_blocks)}, {"topk", double(S.idx_topk)},
                             {"fuse_fp4", 1.0}, {"ratio", double(L.ratio)}, {"kv_src", double(kv_src)},
                             {"sel_src", double(sel_src)}, {"src_ratio", r_src}};
                if (ikey_mx4) x.l.attrs["ikey_fmt"] = 1.0;
                push(x);
            } else {
                csa(Kernel::Ds41Csa, vmds41::kTagCsaScore, "", "isc<iqf,iw",
                    with_ikey_fmt({{"heads", double(S.idx_heads)}, {"dim", double(S.idx_dim)}}));
                csa(Kernel::Ds41Csa, vmds41::kTagCsaSelect, "", "<isc",
                    {{"flags", sel_flags}, {"block_size", double(S.cand_block_size)}, {"topk_blocks", double(S.cand_topk_blocks)}, {"topk", double(S.idx_topk)}});
            }
        };
        const double pos_now = 0.0, pos_grp = 2.0;  // Ds41PosPatch kinds: pos, pos + 1 - ratio
        // VJ_DS41_ROPE_FUSE=1 (default off): every independent rope_tail of this layer is queued and emitted as ONE
        // vj_ds41_rope_tail_multi launch after q_b (qh / kvn from the trunk, cln / ikn / iq from the side launches).
        // VJ_DS41_FUSE_ROPE_RING=1 additionally folds the kvn ring write into that same launch
        // (vj_ds41_rope_ring_fused) instead of a separate vj_ds41_ring_fuse launch. The side consumers still run
        // right after the fused launch; the default path below is unchanged.
        struct RopeTask { std::string io; double rows = 0.0, dim = 0.0, pos_kind = 0.0; bool shard_heads = false; };
        std::vector<RopeTask> rope_tasks;
        const auto queue_rope = [&](const std::string& io, double rows, double dim, double pos_kind,
                                    bool shard_heads = false) -> size_t {
            rope_tasks.push_back({io, rows, dim, pos_kind, shard_heads});
            return rope_tasks.size() - 1u;
        };
        const auto add_rope_attrs = [&](Launch& la) {
            la.attrs = {{"ratio", double(L.ratio)}, {"kv_src", double(kv_src)}, {"sel_src", double(sel_src)},
                        {"src_ratio", r_src}, {"ntasks", double(rope_tasks.size())}};
            for (size_t i = 0; i < rope_tasks.size(); ++i) {
                const std::string p = "t" + std::to_string(i) + "_";
                la.attrs[p + "rows"] = rope_tasks[i].rows;
                la.attrs[p + "dim"] = rope_tasks[i].dim;
                la.attrs[p + "pos_kind"] = rope_tasks[i].pos_kind;
                la.attrs[p + "sign"] = 1.0;
                if (rope_tasks[i].shard_heads) la.attrs[p + "shard_heads"] = rope_tasks[i].rows;
            }
        };
        const auto emit_rope_fused = [&]() {
            if (rope_tasks.empty()) return;
            B r(Kernel::Ds41Csa, li, vmds41::kTagCsaRopeFused);
            for (const RopeTask& t : rope_tasks) {  // one phase: the tasks are independent
                r.l.ops.push_back(vm::ConvertF32ToF16);
                r.l.roles.emplace_back();
                r.l.io.push_back(t.io);
                r.l.activation_layout.push_back(ActivationLayout::Unknown);
            }
            add_rope_attrs(r.l);
            push(r);
        };
        const vm::Opcode qb_op = trunk("attn_q_b.weight");
        const bool attn_chain = T.fuse_attn_chain && fuse_rope_ring && csa_ok && T.trunk_gemv &&
                                !dspark_on && qb_op == vm::GemvQ4Dot8;
        const auto emit_rope_ring_fused = [&](size_t ring_task) {
            if (rope_tasks.empty()) return;
            B r(Kernel::Ds41Csa, li, attn_chain ? vmds41::kTagAttnChain : vmds41::kTagCsaRopeRingFused);
            if (attn_chain) r.phase({{qb_op, "attn_q_b.weight", "qh<qq,qs"}});
            for (const RopeTask& t : rope_tasks) {  // phase 1: every independent rope task
                r.l.ops.push_back(vm::ConvertF32ToF16);
                r.l.roles.emplace_back();
                r.l.io.push_back(t.io);
                r.l.activation_layout.push_back(ActivationLayout::Unknown);
            }
            r.phase({{vm::PagedKvStore, "", "<kvn"}});  // phase 2: the ring write consumes the rotated kvn row
            add_rope_attrs(r.l);
            r.l.attrs["window"] = double(S.window);
            r.l.attrs["D"] = double(S.head_dim);
            r.l.attrs["ring_task"] = double(ring_task);
            push(r);
        };
        if (side) {
            push(a);
            if (tail_use) {
                // One fused front launch replaces indexer.attn_q_b + indexer.proj (+ comp_kv + comp_gate on pool layers).
                B tf(Kernel::Ds41OLora, li, vmds41::kTagCsaIndexFront);
                tf.phase({{trunk("indexer.attn_q_b.weight", L.id, L.mtp), "indexer.attn_q_b.weight", "iq<qq,qs"},
                          {vm::GemvQ8Dp4a, "indexer.proj.weight", "iw<arq,ars"}});
                if (pool) {
                    tf.l.ops.push_back(vm::GemvQ8Dp4a);
                    tf.l.roles.push_back("attn_comp_kv.weight");
                    tf.l.io.push_back("cv<arq,ars");
                    tf.l.activation_layout.push_back(ActivationLayout::Unknown);
                    if (L.t.count("attn_comp_gate.weight")) {
                        tf.l.ops.push_back(vm::GemvQ8Dp4a);
                        tf.l.roles.push_back("attn_comp_gate.weight");
                        tf.l.io.push_back("cg<arq,ars");
                        tf.l.activation_layout.push_back(ActivationLayout::Unknown);
                    }
                }
                push(tf);
            } else if (T.zero_vm_blocks && S.toggles.trunk_gemv) {
                // VJ_DS41_ZERO_VM_BLOCKS=1: each compressor / indexer projection runs as a lean standalone
                // vj_ds41_trunk_gemv_b dispatch (<= 40 VGPR), replacing the vj_vm_index_block bytecode launch.
                const auto emit_index_gemv = [&](vm::Opcode op, const char* role, const std::string& io) {
                    B t(Kernel::Ds41OLora, li, vmds41::kTagTrunkGemv);
                    t.phase({{op, role, io}});
                    push(t);
                };
                if (kv_comp) {
                    csa(Kernel::Ds41Csa, "kv_comp_fused", "", "<arq,ars", {{"eps", double(S.cfg.norm_eps)}});
                } else if (pool) {
                    emit_index_gemv(vm::GemvQ8Dp4a, "attn_comp_kv.weight", "cv<arq,ars");
                    if (L.t.count("attn_comp_gate.weight"))
                        emit_index_gemv(vm::GemvQ8Dp4a, "attn_comp_gate.weight", "cg<arq,ars");
                }
                if (L.index_source) {
                    emit_index_gemv(trunk("indexer.attn_q_b.weight"), "indexer.attn_q_b.weight", "iq<qq,qs");
                    emit_index_gemv(vm::GemvQ8Dp4a, "indexer.proj.weight", "iw<arq,ars");
                }
            } else {
                B ix(Kernel::Index, li);
                if (pool) {  // ratio 1 is a plain projection (no gate): the pooled latent is norm(wkv x)
                    if (L.t.count("attn_comp_gate.weight"))
                        ix.phase({{vm::GemvQ8Dp4a, "attn_comp_kv.weight", "cv<arq,ars"},
                                  {vm::GemvQ8Dp4a, "attn_comp_gate.weight", "cg<arq,ars"}});
                    else
                        ix.phase({{vm::GemvQ8Dp4a, "attn_comp_kv.weight", "cv<arq,ars"}});
                }
                if (L.index_source)
                    ix.phase({{trunk("indexer.attn_q_b.weight"), "indexer.attn_q_b.weight", "iq<qq,qs"},
                              {vm::GemvQ8Dp4a, "indexer.proj.weight", "iw<arq,ars"}});
                push(ix);
            }
            if (tail_use) {
                // iq RoPE is queued into the batched rope/ring launch when fused, else emitted explicitly before the tail.
                if (rope_fuse)
                    queue_rope("iq<iq", double(S.idx_heads), double(S.idx_dim), pos_now);
                else
                    csa(Kernel::Ds41Csa, vmds41::kTagCsaRope, "", "iq<iq",
                        {{"rows", double(S.idx_heads)}, {"dim", double(S.idx_dim)}, {"pos_kind", pos_now}, {"sign", 1.0}});
            } else {
            if (pool && !kv_comp) {  // 6: ratio 1 lat = norm(wkv x); ratio r pools value / gate over the group (state pool[S]), lat on completion
                csa(Kernel::Ds41Csa, vmds41::kTagCsaPool, "attn_comp_norm.weight",
                    L.t.count("attn_comp_gate.weight") ? "cln<cv,cg" : "cln<cv", {{"dim", double(S.head_dim)}, {"eps", double(S.cfg.norm_eps)}});
                if (L.t.count("indexer.attn_k.weight")) {  // 7: index key from the UNROTATED latent, rope at pos + 1 - r, E8M0-32 FP4 -> ikey[S][p / r]
                    if (T.zero_vm_blocks && S.toggles.trunk_gemv) {
                        // VJ_DS41_ZERO_VM_BLOCKS=1: [QuantizeF32 | GemvQ8Dp4a | RmsF32] as three lean standalone
                        // dispatches (quant_aux mode 4, trunk_gemv_b Q8, rms_quant mode 2); no vj_vm_index_block.
                        B qf(Kernel::Ds41Aux, li, vmds41::kTagQuantF32);
                        qf.phase({{vm::QuantizeF32, "", "clq,cls<cln"}});
                        push(qf);
                        B t(Kernel::Ds41OLora, li, vmds41::kTagTrunkGemv);
                        t.phase({{vm::GemvQ8Dp4a, "indexer.attn_k.weight", "ik<clq,cls"}});
                        push(t);
                        B rk(Kernel::Ds41Rms, li, vmds41::kTagRmsQuant);
                        rk.phase({{vm::RmsF32, "indexer.k_norm.weight", "ikn<ik"}});
                        rk.l.attrs = {{"eps", double(S.cfg.norm_eps)}};
                        push(rk);
                    } else {
                        B ik(Kernel::Index, li);
                        ik.phase({{vm::QuantizeF32, "", "clq,cls<cln"}});
                        ik.phase({{vm::GemvQ8Dp4a, "indexer.attn_k.weight", "ik<clq,cls"}});
                        ik.phase({{vm::RmsF32, "indexer.k_norm.weight", "ikn<ik"}});
                        push(ik);
                    }
                    if (rope_fuse) queue_rope("ikn<ikn", 1.0, double(S.idx_dim), pos_grp);
                    else {
                        csa(Kernel::Ds41Csa, vmds41::kTagCsaRope, "", "ikn<ikn", {{"rows", 1.0}, {"dim", double(S.idx_dim)}, {"pos_kind", pos_grp}, {"sign", 1.0}});
                        csa(Kernel::Ds41Csa, vmds41::kTagCsaFp4, "", "<ikn", {{"rows", 1.0}, {"dim", double(S.idx_dim)}, {"mode", ikey_mode}, {"dst", 1.0}});  // dst = ikey[L]
                    }
                }
                // 8: compressed row = FP4_E4M3_16(rope(lat, p + 1 - r)) -> cmp[S][p / r]
                if (rope_fuse) queue_rope("cln<cln", 1.0, double(S.head_dim), pos_grp);
                else {
                    csa(Kernel::Ds41Csa, vmds41::kTagCsaRope, "", "cln<cln", {{"rows", 1.0}, {"dim", double(S.head_dim)}, {"pos_kind", pos_grp}, {"sign", 1.0}});
                    csa(Kernel::Ds41Csa, vmds41::kTagCsaFp4, "", "<cln", {{"rows", 1.0}, {"dim", double(S.head_dim)}, {"mode", 1.0}, {"dst", 2.0}});  // dst = cmp[L]
                }
            }
            if (L.index_source) {  // 10: iq = FP4_E8M0_32(rope(wq_b_idx(qq), p)); score over ikey[kv_src]; 11: top-512 ascending, -1 padded -> sel[L]
                if (rope_fuse) queue_rope("iq<iq", double(S.idx_heads), double(S.idx_dim), pos_now);
                else {
                    csa(Kernel::Ds41Csa, vmds41::kTagCsaRope, "", "iq<iq", {{"rows", double(S.idx_heads)}, {"dim", double(S.idx_dim)}, {"pos_kind", pos_now}, {"sign", 1.0}});
                    if (!raw_idx_ok)
                        csa(Kernel::Ds41Csa, vmds41::kTagCsaFp4, "", "iqf<iq", {{"rows", double(S.idx_heads)}, {"dim", double(S.idx_dim)}, {"mode", 0.0}, {"dst", 0.0}});
                    emit_idx_score_select();
                }
            }
            }
            a = B(Kernel::Mla, li);  // values are layer-scoped: qq / qs / kvn carry over to the second half
        }
        if (!attn_chain && !trunk_split(a, li, qb_op, "attn_q_b.weight", "qh<qq,qs"))
            a.phase({{qb_op, "attn_q_b.weight", "qh<qq,qs"}});
        push(a);
        if (rope_fuse) {
            if (!attn_chain) queue_rope("qh<qh", double(S.heads), double(S.head_dim), pos_now, shard_layer);
            const size_t ring_task = queue_rope("kvn<kvn", 1.0, double(S.head_dim), pos_now);
            if (fuse_rope_ring) emit_rope_ring_fused(ring_task);
            else emit_rope_fused();
            // side consumers deferred until every rope output of the layer is ready
            if (!tail_use) {
            if (pool && !kv_comp) {
                if (L.t.count("indexer.attn_k.weight"))
                    csa(Kernel::Ds41Csa, vmds41::kTagCsaFp4, "", "<ikn", {{"rows", 1.0}, {"dim", double(S.idx_dim)}, {"mode", ikey_mode}, {"dst", 1.0}});  // dst = ikey[L]
                csa(Kernel::Ds41Csa, vmds41::kTagCsaFp4, "", "<cln", {{"rows", 1.0}, {"dim", double(S.head_dim)}, {"mode", 1.0}, {"dst", 2.0}});  // dst = cmp[L]
            }
            if (L.index_source) {
                if (!raw_idx_ok)
                    csa(Kernel::Ds41Csa, vmds41::kTagCsaFp4, "", "iqf<iq", {{"rows", double(S.idx_heads)}, {"dim", double(S.idx_dim)}, {"mode", 0.0}, {"dst", 0.0}});
                emit_idx_score_select();
            }
            }
        } else {
            csa(Kernel::Ds41Csa, vmds41::kTagCsaRope, "", "qh<qh", {{"rows", double(S.heads)}, {"dim", double(S.head_dim)}, {"pos_kind", pos_now}, {"sign", 1.0}});
            csa(Kernel::Ds41Csa, vmds41::kTagCsaRope, "", "kvn<kvn", {{"rows", 1.0}, {"dim", double(S.head_dim)}, {"pos_kind", pos_now}, {"sign", 1.0}});
        }
        if (tail_use) {
            // One 64-WG fused tail launch: [pool tail when pool] + fp4(iq) + score + select_fast. Placed after the
            // batched rope launch so `iq` is already rotated; the pool tail rotates cln/ikn on its own.
            const bool tail_has_pool = pool && L.t.count("indexer.attn_k.weight");
            const bool two_level = cand_ok && S.candidate_source >= 0 && L.id >= S.candidate_source;
            const double sel_flags = !two_level ? 0.0 : (L.id == S.candidate_source ? double(vmds41::kIdxSelBuildMask) : double(vmds41::kIdxSelUseMask));
            B tl(Kernel::Ds41Csa, li, vmds41::kTagCsaIndexTail);
            if (tail_has_pool) {
                tl.phase({{vm::ConvertF32ToF16, "attn_comp_norm.weight",
                           L.t.count("attn_comp_gate.weight") ? "cln<cv,cg" : "cln<cv"}});
                tl.phase({{vm::QuantizeF32, "", "clq,cls<cln"}});
                tl.phase({{vm::GemvQ8Dp4a, "indexer.attn_k.weight", "ik<clq,cls"}});
                tl.phase({{vm::RmsF32, "indexer.k_norm.weight", "ikn<ik"}});
            }
            tl.phase({{vm::ConvertF32ToF16, "", "iqf<iq"}});
            tl.phase({{vm::ConvertF32ToF16, "", "isc<iqf,iw"}});
            tl.phase({{vm::ConvertF32ToF16, "", "<isc"}});
            if (tail_has_pool) {
                // Nominal readers of the pool-tail outputs: the fused kernel writes ikey/cmp state rows itself.
                tl.phase({{vm::ConvertF32ToF16, "", "<ikn"}});
                tl.phase({{vm::ConvertF32ToF16, "", "<cln"}});
            }
            tl.l.attrs = {{"ratio", double(L.ratio)}, {"kv_src", double(kv_src)}, {"sel_src", double(sel_src)},
                          {"src_ratio", r_src}, {"has_pool", tail_has_pool ? 1.0 : 0.0},
                          {"has_gate", L.t.count("attn_comp_gate.weight") ? 1.0 : 0.0},
                          {"flags", sel_flags}, {"block_size", double(S.cand_block_size)},
                          {"topk_blocks", double(S.cand_topk_blocks)}, {"topk", double(S.idx_topk)},
                          {"pool_dim", double(S.head_dim)}, {"idx_heads", double(S.idx_heads)},
                          {"idx_dim", double(S.idx_dim)}, {"eps", double(S.cfg.norm_eps)}};
            push(tl);
        }
        // 5: kvn -> bf16 -> the existing ring write into win[L] slot p % 128 (the engine binds the per-layer state, not a private ring).
        // VJ_DS41_FUSE_ROPE_RING=1 already emitted this write inside vj_ds41_rope_ring_fused above.
        if (fuse_rope_ring) {
            // fused into the rope launch above
        } else if (ring_fuse) {
            B kr(Kernel::Ds41KvRing, li, vmds41::kTagRingFuse);
            kr.phase({{vm::PagedKvStore, "", "<kvn"}});
            kr.l.attrs = {{"window", double(S.window)}, {"D", double(S.head_dim)}};
            push(kr);
        } else {
            B kc(Kernel::Ds41Aux, li, vmds41::kTagBf16);
            kc.phase({{vm::ConvertF32ToF16, "", "kvb<kvn"}});
            push(kc);
            B kr(Kernel::Ds41KvRing, li, vmds41::kTagRingWrite);
            kr.phase({{vm::PagedKvStore, "", "<kvb"}});
            push(kr);
        }
        // 16 / 17: attention over window + selected compressed rows (K = V), unscaled sink, BF16 o with the inverse tail RoPE -> ob
        csa(Kernel::Ds41CsaAttn, vmds41::kTagCsaAttn, "attn_sinks.weight", "ob<qh", {{"heads", double(S.heads)}, {"dim", double(S.head_dim)}});
        {
            B wa(Kernel::Ds41OLora, li, vmds41::kTagWoA);
            wa.phase({{vm::GemvQ8Dp4a, "attn_o_a.weight", "oa<ob"}});
            if (shard_layer) wa.l.attrs["shard_attn"] = 1.0;
            push(wa);
            a = B(Kernel::Mla, li);
        }
        // VJ_DS41_FUSE_WO_Q=1: quant in the wo_b prologue. VJ_DS41_ZERO_VM_BLOCKS=1 extends the same lossless fusion
        // to the sharded-attention path (SHARD_ATTN_TP3 displaces woa_tp3), where it removes the last bytecode op.
        const bool fuse_wo_q = (p.woa_tp3 || (T.zero_vm_blocks && p.shard_attn_tp3) ||
                                (T.verify_trunk_mega && shard_layer)) && T.trunk_gemv && T.fuse_wo_q;
        if (fuse_wo_q) {
            // Fused quant prologue of the wo_b trunk GEMV: it reads the fp32 o_a row directly; no standalone quant launch.
        } else if (S.toggles.trunk_gemv && (p.woa_tp3 || T.zero_vm_blocks)) {
            B qa(Kernel::Ds41Aux, li, vmds41::kTagQuantF32);
            qa.phase({{vm::QuantizeF32, "", "oaq,oas<oa"}});
            push(qa);
        } else {
            a.phase({{vm::QuantizeF32, "", "oaq,oas<oa"}});
        }
        // a K-split wo_b (sharded mixer, tp > 1) partial-sums into the AllReduce below: only the replicated / single-rank form is split.
        // VJ_DS41_WOA_TP3 is the same K-strip case over this rank's gathered [rows][strip_cols] image: with TRUNK_GEMV=1 it runs
        // as one standalone vj_ds41_trunk_gemv_b dispatch (cols = groups * R_rank = 2816/2816/2560 at TP 3) and feeds the same AR.
        const std::string wo_io = fuse_wo_q ? "mo<oa" : "mo<oaq,oas";
        if (!(tp <= 1 || p.replicate_mixer) || !trunk_split(a, li, trunk("attn_o_b.weight"), "attn_o_b.weight", wo_io, fuse_wo_q))
            a.phase({{trunk("attn_o_b.weight"), "attn_o_b.weight", wo_io}});
        const bool ar_here = tp > 1 && (!p.replicate_mixer || p.woa_tp3 || shard_layer);
        const bool boundary_here = ar_here && hc_fused && (T.fuse_boundary || mega_boundary);
        if (ar_here && !hc_fused) a.phase({{vm::ArTile, "", "mo<mo"}});
        if (hc_ok) {
            push(a);
            if (boundary_here) emit_hc_boundary_fused(li, "$hc", "mo", "apost", "acomb", "apre", carry_pre,
                                                      fpost_name, fcomb_name, fr_name);
            else if (ar_here && hc_fused) emit_hc_post_fused(li, "$hc", "mo", "apost", "acomb");
            else {
                B hq(Kernel::Ds41Aux, li, vmds41::kTagHcPost);
                hq.phase({{vm::HcPost, "", "$hc<mo,apost,acomb,$hc"}});
                push(hq);
            }
        } else {
            a.phase({{vm::HcPost, "", "$hc<mo,amx,$hc"}});
            push(a);
        }

        // ---- FFN: sqrtsoftplus router, top-k routed experts (Recipe B formats) + shared expert
        B f(Kernel::Ffn, li);
        if (hc_fused) {
            if (!boundary_here) emit_hc_pre_fused(li, false, true, "", carry_pre, fpost_name, fcomb_name, fr_name);
            f = B(Kernel::Ffn, li);
        } else {
            f.phase({{vm::HcNorm, "", "fn<$hc"}});
            f.phase({{vm::GemvF32, "hc_ffn_fn.weight", "fmx<fn"}});
            if (hc_ok) {
                push(f);
                B hs(Kernel::Ds41Aux, li, vmds41::kTagHcSplit);
                hs.phase({{vm::HcActScale, "hc_ffn_scale.weight", carry_pre + ",fpost,fcomb<fmx"}});
                push(hs);
                B hp(Kernel::Ds41Aux, li, vmds41::kTagHcPre);
                hp.phase({{vm::HcReduce, "", "fc<$hc,apre"}});
                push(hp);
                f = B(Kernel::Ffn, li);
            } else {
                f.phase({{vm::HcReduce, "hc_ffn_scale.weight", "fc<$hc,fmx"}});
            }
        }
        // VJ_DS41_K7_MOE=1 (opt-in): the backbone FFN becomes the Opus Spec 1 unified k=7 MoE. It needs everything the three kernels read: the
        // Recipe D Q3 routed experts, the W4 shared expert, the standalone router (ids / wt), standalone mHC and TP=3 (direct_push_3). Any
        // other shape keeps (and reports) a named gap instead of silently running the bytecode MoE under a k7 label.
        const bool k7_layer = k7_layer_pre;
        const bool router_fused = k7_layer && T.router_fused;
        const bool router_gemv = k7_layer && T.router_gemv && !hc_fused && !router_fused;
        if (router_fused) {
            // VJ_DS41_ROUTER_FUSED=1 (opt-in): one single-pass launch computes RmsF32(fc, ffn_norm) -> fr and the
            // router GEMV -> lg plus the sqrtsoftplus/noaux_tc Top-K -> ids, wt (vj_ds41_router_fused.hsaco).
            // When the fused mHC pre/boundary already produced `fr` in this layer, read it in place so the dataflow
            // contract sees the overwrite as ordered (VJ_DS41_FUSE_BOUNDARY / VJ_DS41_HC_FUSED stacks cleanly).
            B rf(Kernel::Ds41K7, li, vmds41::kTagRouterFused);
            // Same value names as the fused mHC pre / k7 launches so the FFN->Attn boundary's token-global
            // $fr / $ids / $wt hand-off composes with ROUTER_FUSED unchanged.
            rf.phase({{vm::GemvF32, "ffn_gate_inp.weight", fr_name + ",lg<fc" + (hc_fused ? "," + fr_name : "")}});
            rf.phase({{vm::MoeRouterTopK, "exp_probs_b.bias", k7_ids + "," + k7_wt + "<lg"}});
            push(rf);
        } else if (router_gemv) {
            // VJ_DS41_ROUTER_GEMV=1 (opt-in): one standalone launch computes RmsF32(fc, ffn_norm) -> fr and the router
            // GEMV(fr, ffn_gate_inp) -> lg (vj_ds41_router_gemv.hsaco); the fkernel keeps no RmsF32/GemvF32 op at all.
            B rg(Kernel::Ds41K7, li, vmds41::kTagRouterGemv);
            rg.phase({{vm::GemvF32, "ffn_gate_inp.weight", "fr,lg<fc"}});
            push(rg);
        } else {
            if (!hc_fused) f.phase({{vm::RmsF32, "ffn_norm.weight", "fr<fc"}});
            if (k7_layer)
                f.phase({{vm::GemvF32, "ffn_gate_inp.weight", "lg<" + fr_name}});  // the router logits only: the k7 launches quantise fr themselves
            else
                ffn_act(f);
        }
        if (router_ok && (!L.mtp || mtp_router_ok)) {  // sqrtsoftplus + noaux_tc bias + norm_topk_prob + route_scale
            const bool raw_logits = T.zero_vm_blocks && !router_gemv && !router_fused &&
                                    f.l.ops.size() == 1u && f.l.ops[0] == vm::GemvF32;
            const auto gate = L.t.find("ffn_gate_inp.weight");
            const uint64_t router_rows = L.packed_router_rows ? L.packed_router_rows :
                                         gate != L.t.end() ? gate->second.rows : S.n_experts;
            // router_super carries max_experts inside its 64-byte Args, so a 1..5 cap keeps
            // the fused Sol/Raw mega chain; router_onepass itself still requires uncapped Top-6.
            const bool max_experts_ok = S.toggles.max_experts == 0u ||
                S.toggles.max_experts >= vjds41onepass::kTopK || T.router_super;
            // Wide Super is a descriptor only, never a standalone 136-row dispatch.
            // Admit it only when the exact adjacent SOL pair below will absorb it.
            const auto enabled = [](const char* key) {
                const char* value = std::getenv(key);
                return value && !std::strcmp(value, "1");
            };
            const bool ragged = router_rows >= 96 && router_rows != 136 && router_rows <= 224 && L.fitq_signed &&
                enabled("VJ_DS41_RAGGED_SOL") && T.raw_sol_v2 && T.raw_mega && T.router_super &&
                T.raw_wob_ar_overlap && tp == 3 && enabled("VJ_DS41_RAW_WOB_MEGA_FUSE") &&
                !enabled("VJ_DS41_RAW_WOB_MEGA_59") && !enabled("VJ_DS41_RAW_WOB_MEGA_T64") &&
                !enabled("VJ_DS41_RAW_WOB_MEGA_160") && !enabled("VJ_DS41_HC_FN_BF16") &&
                (!S.toggles.max_experts || S.toggles.max_experts >= 6) && mega_boundary && fuse_wo_q &&
                !dspark_on && p.launches.size() >= 2 && [&] {
                    const auto& wo = p.launches[p.launches.size() - 2];
                    const auto& hc = p.launches.back();
                    return wo.layer == li && hc.layer == li && wo.tag == vmds41::kTagTrunkGemv &&
                        wo.ops.size() == 1 && wo.ops[0] == vm::GemvQ4Dot8 && wo.roles[0] == "attn_o_b.weight" &&
                        hc.tag == vmds41::kTagHcBoundaryFused;
                }();
            const bool onepass = (T.router_onepass || T.router_super) && raw_logits && !L.mtp && S.top_k == vjds41onepass::kTopK &&
                                 (router_rows == vjds41onepass::kRows || ragged) && S.hidden == vjds41onepass::kDim &&
                                 S.toggles.topp <= 0.0f && max_experts_ok;
            const bool fuse_136_ultra = T.router_136_ultra && raw_logits && !L.mtp && S.top_k == 6u &&
                                        router_rows == 136u && S.hidden && S.hidden <= 5120u && !(S.hidden & 31u) &&
                                        !(S.toggles.topp > 0.0f) && S.toggles.max_experts >= 6u;
            const bool fuse_r3k6 = !fuse_136_ultra && T.fuse_router_logits_r3k6 && raw_logits && !L.mtp && S.top_k == 6u &&
                                  router_rows > 128u && router_rows <= 192u && S.hidden && S.hidden <= 5120u && !(S.hidden & 31u);
            if (onepass || fuse_136_ultra || fuse_r3k6) {
                B r(Kernel::Ds41Router, li, onepass ? (T.router_super ? vmds41::kTagRouterSuper : vmds41::kTagRouterOnepass) :
                    (fuse_136_ultra ? vmds41::kTagRouterLogits136Ultra : vmds41::kTagRouterLogitsR3K6));
                r.phase({{vm::GemvF32, "ffn_gate_inp.weight", "lg<" + fr_name}});
                r.phase({{vm::MoeRouterTopK, "exp_probs_b.bias", k7_ids + "," + k7_wt + "<lg"}});
                r.l.attrs["router_rows"] = double(router_rows);
                push(r);
                // Fold only the validated, adjacent scalar triple. Preserve
                // nominal ops and roles for allocation, AR and epoch binding.
                if (T.raw_mega && onepass && T.router_super && mega_boundary && fuse_wo_q &&
                    !dspark_on && p.launches.size() >= 3) {
                    const size_t i = p.launches.size() - 3;
                    auto& wo = p.launches[i];
                    const auto& hc = p.launches[i+1];
                    const auto& router = p.launches[i+2];
                    if (wo.layer == li && hc.layer == li && wo.tag == vmds41::kTagTrunkGemv &&
                        wo.ops.size() == 1 && wo.ops[0] == vm::GemvQ4Dot8 && wo.roles[0] == "attn_o_b.weight" &&
                        hc.tag == vmds41::kTagHcBoundaryFused && router.tag == vmds41::kTagRouterSuper) {
                        // SOL leaves WO-B as a real ordered packet producing mo.
                        // Only the boundary and router share the resident grid.
                        const size_t dst = i + (T.raw_sol_v2 ? 1 : 0);
                        auto& fused = p.launches[dst];
                        fused.kernel = hc.kernel;
                        fused.tag = hc.tag;
                        for (size_t j = dst + 1; j <= i + 2; ++j) {
                            const auto& part = p.launches[j];
                            fused.ops.push_back(vm::GridBarrier);
                            fused.roles.emplace_back(); fused.io.emplace_back();
                            fused.activation_layout.push_back(ActivationLayout::Unknown);
                            fused.ops.insert(fused.ops.end(), part.ops.begin(), part.ops.end());
                            fused.roles.insert(fused.roles.end(), part.roles.begin(), part.roles.end());
                            fused.io.insert(fused.io.end(), part.io.begin(), part.io.end());
                            fused.activation_layout.insert(fused.activation_layout.end(), part.activation_layout.begin(), part.activation_layout.end());
                            fused.attrs.insert(part.attrs.begin(), part.attrs.end());
                        }
                        fused.attrs["raw_mega"] = fused.attrs["hc_boundary_v3"] = 1.0;
                        if (T.raw_sol_v2) fused.attrs["sol_mega"] = 1.0;
                        if (ragged) fused.attrs["ragged_sol"] = 1.0;
                        fused.attrs["hc_mega_v2"] = 0.0;
                        const char* wob_t64_env = std::getenv("VJ_DS41_RAW_WOB_MEGA_T64");
                        const bool wob_t64 = wob_t64_env && !std::strcmp(wob_t64_env, "1") &&
                                             T.raw_wob_ar_overlap && tp == 3;
                        const char* wob59 = std::getenv("VJ_DS41_RAW_WOB_MEGA_59");
                        const bool use59 = T.raw_wob_ar_overlap && tp == 3 && wob59 && !std::strcmp(wob59, "1");
                        fused.attrs["tile_rows"] = use59 ? 88.0 : (wob_t64 ? 80.0 : 128.0);
                        p.launches.resize(dst + 1);
                    }
                }
            } else if (!router_gemv && !router_fused) {  // router_gemv/router_fused consumed fc into its own launch
                if (raw_logits) {
                    // VJ_DS41_ZERO_VM_BLOCKS=1: the isolated GemvF32 router logits op (fr already produced by the
                    // fused mHC pre/boundary launch) runs as the lean standalone vj_ds41_router_logits kernel.
                    B rl(Kernel::Ds41Router, li, vmds41::kTagRouterLogits);
                    rl.l.ops = f.l.ops; rl.l.roles = f.l.roles; rl.l.io = f.l.io; rl.l.activation_layout = f.l.activation_layout;
                    push(rl);
                } else {
                    push(f);
                }
            }
            if (!router_fused && !onepass && !fuse_r3k6 && !fuse_136_ultra) {
                B rt(Kernel::Ds41Router, li, vmds41::kTagRouter);
                rt.phase({{vm::MoeRouterTopK, "exp_probs_b.bias", k7_ids + "," + k7_wt + "<lg"}});
                push(rt);
            }
            f = B(Kernel::Ffn, li);
        } else {
            f.phase({{vm::MoeRouterTopK, "exp_probs_b.bias", k7_ids + "," + k7_wt + "<lg"}});
        }
        const bool k7_hc_post = k7_layer && T.k7_hc_post && hc_ok && !ffn_boundary_to_next;  // VJ_DS41_K7_HC_POST=1: hc_post fused into k7_down's epilogue
        const bool hybrid_q2 = k7_layer && !q2_moe && ds41_hybrid_q2_layer(S, li);  // VJ_DS41_HYBRID_Q2_LAYERS: routed w1/w3 Q3->Q2 at upload
        if (k7_layer) {
            // Standalone launches replace gate/up GEMVs + SwiGLU + down GEMVs + combine + AllReduce + residual (vj_ds41_k7_moe.hsaco):
            //   k7_quant : fr -> kxq (Q8 codes) / kxs (f32 scale per 32) / kxsum (i32 code sum per 32)
            //   k7_gu    : 6 routed Q3 slots + the shared W4 expert, SwiGLU, Q8 -> keq / kes / kesum [7 slots]
            //   k7_q2    : hybrid layer routing: 6 routed VJ_Q2_DOT8 slots + the shared W4 expert (vj_ds41_k7_q2.hsaco)
            //   k7_down  : routed + shared down, slot combine (0..6), FP16-wire direct_push_3 AllReduce -> fo (the full FFN output)
            // VJ_DS41_K7_FUSE_Q=1 folds k7_quant into k7_gu (in-LDS quantisation of fr) and drops the quant launch: two launches/layer.
            // VJ_DS41_K7_HC_POST=1 adds the nominal HcPost after the ArTile phase: the same kernel updates $hc in place from fo + fpost + fcomb.
            // The weights are not plan operands (five tensors per launch): the engine binds them by role from the layer's records.
            const bool raw = T.raw_650 && S.hidden == 5120 && !hybrid_q2 && !q2_moe && !ffn_boundary_to_next && !dspark_on;
            const bool v2 = (T.k7_v2 || raw || q2_moe) && !hybrid_q2 && !ffn_boundary_to_next;
            const bool v3 = T.k7_v3 && !hybrid_q2 && !ffn_boundary_to_next;
            const bool ultra = T.k7_ultra && !hybrid_q2 && !v3;
            const bool fuse_q = L.fitq_signed || T.k7_fuse_q || ultra || v3 || v2;
            const bool hybrid_fuse_q = hybrid_q2 && fuse_q;
            if (!fuse_q) {
                B kq(Kernel::Ds41K7, li, vmds41::kTagK7Quant);
                kq.phase({{vm::QuantizeF32, "", "kxq,kxs,kxsum<" + fr_name}});
                push(kq);
            }
            if (hybrid_q2 && !hybrid_fuse_q) {
                // Routed Q2 slots read Sub4Activation (packed int4 + float2{scale, scale*sum}) produced by the standalone
                // vj_ds41_quant_aux mode 3; the shared slot 6 still reads the Q8 image from k7_quant.
                B q2f(Kernel::Ds41Aux, li, vmds41::kTagQuantF32);
                q2f.phase({{vm::QuantizeF32, "", "kq2,kq2s<" + fr_name}});
                q2f.l.attrs["sub4"] = 1.0;
                push(q2f);
                if (!p.launches.empty() && p.launches.back().tag == vmds41::kTagQuantF32) {
                    p.launches.back().flags.assign(p.launches.back().ops.size(), 0u);
                    if (!p.launches.back().flags.empty()) p.launches.back().flags[0] |= vm::Sub4Activation;
                }
            }
            B kg(Kernel::Ds41K7, li, hybrid_q2 ? vmds41::kTagK7Q2 : vmds41::kTagK7Gu);
            const std::string k7_gu_out = k7_keq + "," + k7_kes + "," + k7_kesum;
            if (hybrid_q2) {
                kg.l.attrs["hybrid_q2"] = 1.0;
                if (hybrid_fuse_q) kg.l.attrs["fuse_q"] = 1.0;
                kg.phase({{vm::ActMulQ8, "", k7_gu_out + (hybrid_fuse_q ? "<" + fr_name + "," + k7_ids
                                                                            : "<kxq,kxs,kxsum,kq2,kq2s," + k7_ids)}});
            } else if (fuse_q) {
                kg.l.attrs["fuse_q"] = 1.0;
                if (q2_moe) {
                    kg.l.attrs["q2_moe"] = 1.0;
                    if (T.q2_down) kg.l.attrs["q2_down"] = 1.0;
                }
                if (ultra) kg.l.attrs["k7_ultra"] = 1.0;
                if (v3) kg.l.attrs["k7_v3"] = 1.0;
                if (v2) kg.l.attrs["k7_v2"] = 1.0;
                if (raw) kg.l.attrs["raw_650"] = 1.0;
                kg.phase({{vm::ActMulQ8, "", k7_gu_out + "<" + fr_name + "," + k7_ids}});
            } else {
                kg.phase({{vm::ActMulQ8, "", k7_gu_out + "<kxq,kxs,kxsum," + k7_ids}});
            }
            const auto mark_fitq = [&](B& b) {
                if (!L.fitq_format) return;
                b.l.attrs["fitq_format"] = L.fitq_format;
                b.l.attrs["fitq_fwht"] = vjpack::manifest::kFitqFwhtH128;
                if (L.fitq_signed) {
                    b.l.attrs["fitq_signed"] = 1;
                    b.l.attrs["fitq_kept"] = layer_kept_experts(S, L);
                }
            };
            if (L.fitq_signed) {
                // Ordered side effects in the rank's private scratch. Keep fr/ids
                // visible to the token-row rebasing pass; no scratch replication.
                if (T.fitq_gu_fuse) kg.l.attrs["fitq_gu_fuse"] = 1;
                const bool down_h128 = T.fitq_gu_fuse && T.fitq_down_h128;
                if (down_h128) kg.l.attrs["fitq_down_h128"] = 1;
                const bool raw = down_h128 && T.raw_sol_v2 && !L.mtp && !dspark_on &&
                                 !toggle_opt_in(nullptr, "VJ_DS41_FITQ_VERIFY_BATCH");
                const bool fuse_in = raw && T.fitq_raw_fuse_in;
                const bool fuse_bridge = raw && T.fitq_raw_fuse_bridge;
                const bool raw_h128 = raw && T.fitq_raw_down_h128;
                if (T.fitq_raw_down_h128 && (!raw || L.fitq_format != vjpack::manifest::VJ_FMT_FITQ_T3))
                    need("FITQ RAW_DOWN_H128 requires scalar signed T3", li);
                if (raw_h128) kg.l.attrs["fitq_raw_down_h128"] = 1;
                const bool bridge = raw_h128 || fuse_in || fuse_bridge || (raw && toggle_opt_in(nullptr, "VJ_DS41_FITQ_RAW_BRIDGE"));
                if (fuse_in) kg.l.attrs["fitq_raw_fuse_in"] = 1;
                if (fuse_bridge) kg.l.attrs["fitq_raw_fuse_bridge"] = 1;
                if (bridge) kg.l.attrs["fitq_raw_bridge"] = 1;
                for (int stage = 0; stage < 7; ++stage) {
                    if ((fuse_in && stage == 0) || (T.fitq_gu_fuse && stage == 2) || (fuse_bridge && stage == 3) ||
                        (bridge && stage == 4) || (down_h128 && stage == 5)) continue;
                    B op(Kernel::Ds41K7, li, vmds41::kTagFitq);
                    op.l.attrs["fitq_stage"] = fuse_in && stage == 1 ? vmds41::kFitqRawGuStage :
                                               fuse_bridge && stage == 6 ? vmds41::kFitqRawDownStage :
                                               T.fitq_gu_fuse && stage == 1 ? vmds41::kFitqGuStage :
                                               bridge && stage == 3 ? vmds41::kFitqScalarBridgeStage :
                                               raw_h128 && stage == 6 ? vmds41::kFitqRawDownH128Stage :
                                               down_h128 && stage == 6 ? vmds41::kFitqDownH128Stage : stage;
                    mark_fitq(op);
                    const char* deps[] = {"", ",fq0", ",fq0", ",fq1,fq2", ",fq3", ",fq4", down_h128 ? ",fq4" : ",fq5"};
                    op.phase({{vm::ActMulQ8, "", "fq" + std::to_string(bridge && stage == 3 ? 4 : stage) + "<" + fr_name + "," + k7_ids +
                               (fuse_in && stage == 1 ? "" : fuse_bridge && stage == 6 ? ",fq1" :
                                T.fitq_gu_fuse && stage == 3 ? ",fq1" : deps[stage])}});
                    push(op);
                }
                for (auto key : {"k7_ultra", "k7_v2", "k7_v3", "raw_650"}) kg.l.attrs.erase(key);
            }
            mark_fitq(kg);
            push(kg);
            if (ffn_boundary_to_next) {
                emit_hc_attn_boundary_k7(li, next_li, fr_name, k7_keq, k7_kes, k7_kesum, k7_ids, k7_wt,
                                         fpost_name, fcomb_name, carry_pre);
            } else {
                B kd(Kernel::Ds41K7, li, vmds41::kTagK7Down);
                mark_fitq(kd);
                if (q2_moe && T.q2_down) kd.l.attrs["q2_down"] = 1.0;
                // Keep the 59-tile baseline Down. Raw GU does not imply
                // raw Down's three-producer election or extra scratch.
                if (!T.raw_sol_v2 && !L.fitq_signed) {
                    if (ultra) kd.l.attrs["k7_ultra"] = 1.0;
                    if (v3) kd.l.attrs["k7_v3"] = 1.0;
                    if (v2) kd.l.attrs["k7_v2"] = 1.0;
                    if (raw) kd.l.attrs["raw_650"] = 1.0;
                }
                kd.phase({{vm::ArTile, "", "fo<" + fr_name + "," + k7_keq + "," + k7_kes + "," + k7_kesum + "," + k7_ids + "," + k7_wt}});  // reads[0] = fr only types the descriptor (d_model rows); the kernel writes fo
                if (L.fitq_signed) kd.l.io.front() += ",fq6";
                if (k7_hc_post) {
                    kd.l.attrs["k7_hc_post"] = 1.0;
                    kd.phase({{vm::HcPost, "", "$hc<fo," + fpost_name + "," + fcomb_name + ",$hc"}});
                }
                push(kd);
            }
        } else {
        f.phase({{gu, "ffn_gate_exps.weight", "eg<frq,frs,ids"},
                 {gu, "ffn_up_exps.weight", "eu<frq,frs,ids"},
                 {trunk("ffn_gate_shexp.weight"), "ffn_gate_shexp.weight", "sg<" + shexp_act},
                 {trunk("ffn_up_shexp.weight"), "ffn_up_shexp.weight", "su<" + shexp_act}});
        f.phase({{vm::ActMulQ8, "expert_swiglu_limit", "eq,es<eg,eu"}, {vm::ActMulQ8, "expert_swiglu_limit", "sq,ss<sg,su"}});  // DS41 silu(min(g,L))*clamp(u,+-L), L=swiglu_limit (shared expert too)
        f.phase({{dn, "ffn_down_exps.weight", "ed<eq,es,ids"},
                 {trunk("ffn_down_shexp.weight"), "ffn_down_shexp.weight", "sd<sq,ss"}});
        f.phase({{vm::MoeExpertCombine, "", "cm<ed,wt"}});
        if (hc_fused && tp > 1) {
            f.phase({{vm::ResidualAddF32, "", nonk7_fo + "<cm,sd"}});
        } else {
            if (tp > 1) f.phase({{vm::ArTile, "", "cm,sd<cm,sd"}});
            f.phase({{vm::ResidualAddF32, "", "fo<cm,sd"}});
        }
        }
        if (ffn_boundary_to_next && k7_layer) {
            // the k7 boundary launch already carries the FFN hc_post + next Attn hc_pre epilogue
        } else if (hc_fused && tp > 1 && !k7_layer) {
            push(f);
            if (ffn_boundary_to_next)
                emit_hc_attn_boundary_generic(next_li, nonk7_fo, fpost_name, fcomb_name, carry_pre);
            else
                emit_hc_post_fused(li, "$hc", "fo", "fpost", "fcomb");
        } else if (k7_hc_post) {
            // VJ_DS41_K7_HC_POST=1: k7_down already carries the nominal HcPost phase; no standalone vj_ds41_hc_post launch.
        } else if (hc_ok) {
            if (!k7_layer) push(f);
            B hq(Kernel::Ds41Aux, li, vmds41::kTagHcPost);
            hq.phase({{vm::HcPost, "", "$hc<fo,fpost,fcomb,$hc"}});
            push(hq);
        } else {
            f.phase({{vm::HcPost, "", "$hc<fo,fmx,$hc"}});
            push(f);
        }

        // ---- named gaps: a shape the built standalone kernels do not cover (core/vm_layer_program.hpp policy)
        if (!hc_ok)
            need(T.hc ? "mHC Sinkhorn residual mixing (hc_sinkhorn_iters, hc_mult != 4): vj_ds41_hc is built for hc_mult 4"
                      : "mHC standalone kernels disabled (VJ_DS41_HC=0): the in-launch HcReduce/HcPost form is the HY4 math, not model.py's pipeline",
                 li);
        if (!router_ok || (L.mtp && !mtp_router_ok))
            need("sqrtsoftplus router: no vj_router_r{R}k{K} variant for this n_experts / top_k / norm_topk_prob (" + why_router + ")", li);
        if (T.k7_moe && !L.mtp && !k7_layer) {
            std::string why_k7;
            if (!d_recipe) why_k7 += " recipe " + std::string(recipe_name(recipe)) + " is not D (Q3 routed experts);";
            if (!shexp_dot8) why_k7 += " the shared expert is not the W4 (VJ_Q4_DOT8) trunk;";
            if (tp != 3) why_k7 += " tp " + std::to_string(tp) + " != 3 (direct_push_3);";
            if (!router_ok) why_k7 += " no standalone router variant;";
            if (!hc_ok) why_k7 += " mHC is not standalone;";
            need("VJ_DS41_K7_MOE=1: this layer cannot take the k7 MoE launches:" + why_k7, li);
        }
        if (!T.aux)
            need("f32_to_bf16 casts disabled (VJ_DS41_AUX=0): the ring write and wo_a read bf16 rows", li);
        if (!olora_ok)
            need("grouped (block-diagonal over o_groups) wo_a projection: shape outside vj_mla_olora (dg % 32)", li);
        if (!ring_ok)
            need("sliding-window KV ring: no window / head_dim % 32 != 0", li);
        if (!L.mtp && L.index_source && S.candidate_source >= 0 && L.id >= S.candidate_source && !cand_ok)
            need("two-level candidate selection: candidate_topk_blocks / candidate_block_size absent", li);
    }
    cur_mtp = false;  // the target verify head is NOT a DSpark draft launch (no mtp attrs / head_q2 / w4_mtp)
    cur_mtp_id = -1;
    cur_nexp = S.n_experts;
    {  // head: the collapse uses the last FFN's pre-mix (no head-level hc tensors), norm, vocab-sharded head, argmax
        B h(Kernel::Attn, -1);
        if (hc_ok) {  // model.py Transformer.forward: h = layer.hc_pre(h, pre_mix) with the LAST block's ffn_pre
            B hp(Kernel::Ds41Aux, -1, vmds41::kTagHcPre);
            hp.phase({{vm::HcReduce, "", std::string("hcur<$hc,") + (bb_started ? "$fpre" : "$premix0")}});
            push(hp);
        } else {
            h.phase({{vm::HcReduce, "", "hcur<$hc"}});
        }
        const bool screen_head = T.head_q2_screen && hc_ok && S.hidden && (S.hidden % 64u) == 0u && S.hidden <= 5120u;
        const bool fast_head = (T.fast_head || T.zero_vm_blocks) && hc_ok && S.hidden && (S.hidden % 32u) == 0u && S.hidden <= 8192u;
        if (screen_head) {
            // VJ_DS41_HEAD_Q2_SCREEN=1: stage 1 emits the top-256 candidates per position from the sharded
            // VJ_Q2_DOT8 head; stage 2 (the final kTagHead launch) re-scores those 256 rows against the exact
            // VJ_Q4_DOT8/FP16 head and folds the BAR0 tropical argmax. Nominal ops keep dataflow binding intact.
            B hs(Kernel::Ds41Head, -1, vmds41::kTagHeadScreen);
            hs.phase({{vm::RmsF32, "/output_norm.weight", "shq,shs<hcur"}});
            hs.phase({{vm::GemvQ8Dp4a, "/output.weight", "!screenq<shq,shs"}});
            hs.l.attrs = {{"head_q2_screen", 1.0}, {"head_q2_screen_topk", 256.0},
                          {"head_q2_screen_group", 64.0}, {"head_q2_screen_vocab", double(S.vocab)}};
            push(hs);
            B hr(Kernel::Ds41Head, -1, vmds41::kTagHead);
            hr.phase({{vm::RmsF32, "/output_norm.weight", "hq,hs<hcur"}});
            hr.phase({{vm::GemvQ8Dp4a, "/output.weight", "!logits<hq,hs"}});
            hr.phase({{vm::ReduceArgmax, "", "<!logits"}});
            hr.l.attrs = {{"head_q2_screen", 1.0}, {"head_q2_screen_topk", 256.0}};
            push(hr);
        } else if (fast_head) {
            // VJ_DS41_FAST_HEAD=1: one standalone straight LM head launch (vj_ds41_head.hsaco) replaces the
            // bytecode RmsF32 + output.weight W4 GEMV + ReduceArgmax phases; the nominal ops keep dataflow binding.
            B hf(Kernel::Ds41Head, -1, vmds41::kTagHead);
            hf.phase({{vm::RmsF32, "/output_norm.weight", "hq,hs<hcur"}});
            hf.phase({{vm::GemvQ8Dp4a, "/output.weight", "!logits<hq,hs"}});
            hf.phase({{vm::ReduceArgmax, "", "<!logits"}});
            push(hf);
        } else {
            h.phase({{vm::RmsF32, "/output_norm.weight", "hq,hs<hcur"}});
            h.phase({{vm::GemvQ8Dp4a, "/output.weight", "!logits<hq,hs"}});
            h.phase({{vm::ReduceArgmax, "", "<!logits"}});
            push(h);
        }
    }
    // whole on every rank: norms, hc vectors, router, compressor, indexer projections, sinks, the small q / kv down-projections
    for (const char* t : {"attn_norm.weight", "ffn_norm.weight", "attn_q_a.weight", "attn_q_a_norm.weight", "attn_kv.weight",
                          "attn_kv_norm.weight", "attn_sinks.weight", "attn_comp_kv.weight", "attn_comp_gate.weight",
                          "attn_comp_norm.weight", "indexer.attn_q_b.weight", "indexer.attn_k.weight",
                          "indexer.k_norm.weight", "indexer.proj.weight", "ffn_gate_inp.weight", "exp_probs_b.bias",
                          "hc_attn_fn.weight", "hc_ffn_fn.weight", "hc_attn_base.weight", "hc_ffn_base.weight",
                          "hc_attn_scale.weight", "hc_ffn_scale.weight", "engram_embed.weight", "engram_q.weight",
                          "engram_k.weight", "engram_kv.weight"})
        p.replicated_roles.push_back(t);
    if (dspark_on)
        for (const char* role : {"mtp_main_proj.weight", "mtp_main_norm.weight", "mtp_norm.weight",
                                 "mtp_markov_embed.weight", "mtp_markov_head.weight", "mtp_confidence.weight"})
            p.replicated_roles.push_back(role);
    if (p.replicate_mixer)  // the rest of the token mixer, whole on every rank (no mixer AllReduce above)
        for (const char* t : {"attn_q_b.weight", "attn_o_a.weight", "attn_o_b.weight"}) {
            if (p.woa_tp3 && (!std::strcmp(t, "attn_o_a.weight") || !std::strcmp(t, "attn_o_b.weight"))) continue;  // strip-sharded
            if (p.shard_attn_tp3) continue;  // per-layer head/group sharding; unsharded DSpark stays replicated
            p.replicated_roles.push_back(t);
        }
    {
        std::vector<std::string> mixed;
        assign_activation_formats(p, &mixed);
        for (const std::string& v : mixed)
            need("quantised activation '" + v + "' is read by both an int8 (Q8) and an int4 (Dot8) GEMV: needs two producers", -1);
    }
    // VJ_DS41_FAST_PREFILL=1: annotate the launches the DS41 large-M prefill suite can replace. Pure metadata
    // (default off -> no attr is added); the M = 1 token path ignores the attrs, so decode is untouched.
    if (S.toggles.fast_prefill) {
        p.fast_prefill = true;
        uint32_t moe_inter = 0, moe_drows = 0;
        for (const Ds41LayerSpec& L : S.layers) {
            if (L.mtp || !L.expert[0].rows || !L.expert[1].rows) continue;
            moe_inter = static_cast<uint32_t>(L.expert[0].rows);   // gate/up rows per expert
            moe_drows = static_cast<uint32_t>(L.expert[1].rows);   // down output rows
            break;
        }
        const bool moe_q3_ok = recipe == Ds41Recipe::DTrunkW4 && moe_inter && moe_drows && S.hidden &&
                               (S.hidden % 256u) == 0u && (moe_inter % 128u) == 0u && (moe_drows % 64u) == 0u &&
                               S.hidden <= 16384u && moe_inter <= 16384u && moe_drows <= 16384u &&
                               S.top_k >= 2u && S.top_k <= 8u && S.n_experts >= 1u && S.n_experts <= 1023u &&
                               S.swiglu_limit > 0.0f;
        const bool mla_ok = S.heads >= 1u && S.heads <= 64u && S.head_dim == 512u && S.rope == 64u &&
                            S.window == 128u && S.idx_topk <= 512u;
        std::map<int32_t, uint32_t> kept_by_global;
        for (const Ds41LayerSpec& L : S.layers)
            kept_by_global[L.mtp ? static_cast<int32_t>(S.cfg.n_layers) + L.id : L.id] = layer_kept_experts(S, L);
        for (Launch& l : p.launches) {
            bool has_q8 = false;
            for (size_t k = 0; k < l.ops.size(); ++k) {
                if (l.ops[k] == vm::GemvQ8Dp4a && k < l.flags.size() && (l.flags[k] & vm::ExpertIndexed)) continue;
                if (l.ops[k] == vm::GemvQ8Dp4a) has_q8 = true;
            }
            if (has_q8) l.attrs["fast_prefill_q8"] = 1.0;
            if (l.kernel == Kernel::Ds41CsaAttn && l.tag == vmds41::kTagCsaAttn && mla_ok) {
                l.attrs["fast_prefill_mla"] = 1.0;
                l.attrs["prefill_heads"] = double(S.heads);
                l.attrs["prefill_window"] = double(S.window);
                l.attrs["prefill_nsel"] = double(S.idx_topk);
            }
            // Draft FFNs run only in the scalar seed chain, never in grouped prefill.
            if (l.kernel == Kernel::Ffn && moe_q3_ok && !l.attrs.count("mtp_stage")) {
                bool has_moe = false;
                for (vm::Opcode o : l.ops)
                    if (o == vm::GemvQ3Dot8 || o == vm::GemvQ2Dot8 || o == vm::GemvQ4Dot8) has_moe = true;
                if (has_moe) {
                    l.attrs["fast_prefill_moe_q3"] = 1.0;
                    l.attrs["moe_dim"] = double(S.hidden);
                    l.attrs["moe_inter"] = double(moe_inter);
                    l.attrs["moe_drows"] = double(moe_drows);
                    const auto kit = kept_by_global.find(l.layer);
                    l.attrs["moe_experts"] = double(kit != kept_by_global.end() ? kit->second : S.n_experts);
                    l.attrs["moe_top_k"] = double(S.top_k);
                    l.attrs["moe_swiglu_limit"] = double(S.swiglu_limit);
                }
            }
        }
    }
    for (const auto& c : order) p.missing.push_back({c, gaps[c]});
    return p;
}

namespace {
std::string trunk_opcode_name(vm::Opcode o) {
    switch (o) {
        case vm::GemvQ4A8: return "W4A8";
        case vm::GemvQ4Dot8: return "W4A4";
        case vm::GemvQ8Dp4a: return "Q8";
        default: return "op" + std::to_string(static_cast<uint32_t>(o));
    }
}
uint64_t trunk_weight_image_bytes(vm::Opcode o, uint64_t rows, uint64_t cols) {
    if (!rows || !cols || (cols & 31u)) return 0;
    if (o == vm::GemvQ4A8 || o == vm::GemvQ4Dot8) return woa_w4::image_bytes(1, rows, cols);
    if (o == vm::GemvQ8Dp4a) return rows * cols + rows * (cols / 32u) * 2u;
    return 0;
}
}  // namespace

TrunkAudit audit_trunk_gemv_b(const Ds41Spec& spec, const TokenPlan& plan, Ds41Recipe, uint32_t tp) {
    TrunkAudit a;
    a.tp = tp;
    std::map<std::string, size_t> role_at;
    for (const Launch& l : plan.launches) {
        const bool fused_front = l.tag == vmds41::kTagCsaIndexFront;
        const bool fused_tail = l.tag == vmds41::kTagCsaIndexTail;
        if (l.tag != vmds41::kTagTrunkGemv && l.tag != vmds41::kTagAttnChain && !fused_front && !fused_tail) continue;
        for (size_t k = 0; k < l.ops.size(); ++k) {
            if (l.ops[k] == vm::GridBarrier || (l.tag == vmds41::kTagAttnChain && k != 0)) continue;
            if (fused_front || fused_tail) {
                if (l.ops[k] != vm::GemvQ8Dp4a && l.ops[k] != vm::GemvQ4Dot8 && l.ops[k] != vm::GemvQ4A8) continue;
            }
            TrunkAuditCall c;
            c.layer = l.layer;
            c.role = k < l.roles.size() ? l.roles[k] : std::string();
            c.opcode = trunk_opcode_name(l.ops[k]);
            const Ds41LayerSpec* L = nullptr;
            for (const Ds41LayerSpec& x : spec.layers)
                if ((x.mtp ? static_cast<int32_t>(spec.cfg.n_layers) + x.id : x.id) == l.layer) { L = &x; break; }
            if (L) {
                c.mtp = L->mtp;
                const auto it = L->t.find(c.role);
                if (it != L->t.end()) { c.rows = it->second.rows; c.cols = it->second.cols; }
            } else if (l.layer >= static_cast<int32_t>(spec.cfg.n_layers)) {
                c.mtp = true;
            }
            const bool sh_engram = l.attrs.count("engram_full_rows") != 0;
            if (sh_engram) c.rows = engram_gather::stride(static_cast<uint32_t>(c.rows));
            c.bytes = trunk_weight_image_bytes(l.ops[k], c.rows, c.cols);
            if (l.ops[k] == vm::GemvQ4A8 && c.rows && c.cols && !(c.cols & 31u))
                c.freed_bytes = c.rows * (c.cols / 2u);  // Q8 image -> VJ_Q4_DOT8 image
            const bool sh_layer = plan.shard_attn_tp3 && plan.is_shard_attn_layer(l.layer) &&
                                  (c.role == "attn_q_b.weight" || c.role == "attn_o_b.weight" || c.role == "attn_o_a.weight");
            c.replicated = !sh_layer && !sh_engram &&
                           std::find(plan.replicated_roles.begin(), plan.replicated_roles.end(), c.role) !=
                           plan.replicated_roles.end();
            ++a.total_calls;
            if (c.replicated) ++a.replicated_calls;
            a.total_bytes += c.bytes;
            a.total_freed += c.freed_bytes;
            if (c.role == "attn_q_b.weight") a.wq_b_bytes += c.bytes;
            const std::string key = c.role + "|" + c.opcode;
            auto it = role_at.find(key);
            if (it == role_at.end()) {
                TrunkAuditRole r;
                r.role = c.role; r.opcode = c.opcode; r.replicated = c.replicated; r.layers.push_back(c.layer);
                r.bytes_each = c.bytes; r.total_bytes = c.bytes; r.total_freed = c.freed_bytes; r.calls = 1;
                role_at[key] = a.roles.size();
                a.roles.push_back(std::move(r));
            } else {
                TrunkAuditRole& r = a.roles[it->second];
                ++r.calls;
                r.layers.push_back(c.layer);
                r.replicated = r.replicated && c.replicated;
                r.total_bytes += c.bytes;
                r.total_freed += c.freed_bytes;
                if (r.bytes_each != c.bytes) r.bytes_each = 0;
            }
            a.calls.push_back(std::move(c));
        }
    }
    std::ostringstream o;
    o << "trunk_audit: tp=" << a.tp << " calls=" << a.total_calls << " replicated=" << a.replicated_calls << "/"
      << a.total_calls << " bytes/rank=" << a.total_bytes << " freed=" << a.total_freed << " B wq_b=" << a.wq_b_bytes
      << " B;";
    for (const TrunkAuditRole& r : a.roles) {
        o << " " << r.role << "(" << r.opcode << ") " << r.calls << "x" << r.bytes_each << "B "
          << (r.replicated ? "replicated" : "SHARDED");
        if (r.layers.size() <= 4u) {
            o << "[L";
            for (size_t i = 0; i < r.layers.size(); ++i) o << (i ? "," : "") << r.layers[i];
            o << "]";
        }
        o << ";";
    }
    a.text = o.str();
    return a;
}

}  // namespace vegajet::vmplan
