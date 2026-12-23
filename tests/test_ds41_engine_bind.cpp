// SPDX-License-Identifier: AGPL-3.0-only
// Bind test of the DS41 CSA / Engram standalone dispatches on the host-memory MockBackend (no device, no gpuq): the engine binds every
// launch of a real pack's plan (weights not uploaded), then the by-value kernarg images are read back and checked against the
// Opus MLA_VK_SEAM_SPEC s5 gate 1: every address in MlaLatentArgs is non-zero, `win` equals the ring-write destination, `cmp` / `sel`
// equal the source layer's buffers, and the position patches are registered. Then two --sweep style generations run over poisoned
// sequence state: each must start from all-zero CSA state, a zeroed value arena and the [1, 0, 0, 0] identity pre-mix. Skips (77) when the pack is absent.
#include "core/ds41_bringup.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_engine.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "ops/kernels/vj_ds41_hc_mega.hpp"
#include "ops/kernels/vj_ds41_hc_mega_v2.hpp"
#include "ops/kernels/vj_mla_attn_abi.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <set>
#include <string>

using namespace vegajet;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

// Runs no model: DS41 position words are patched in the host kernargs only (what a direct launch reads on KFD), which MockBackend's own
// submit refuses. The hook sees the device memory exactly as the first launch of a token would.
struct SweepBackend : vmengine::MockBackend {
    SweepBackend() : MockBackend(3, 32ull << 30, [](const std::vector<int32_t>&) { return 0; }) {}
    std::function<void()> on_submit;
    size_t batch_dispatches = 0;
    bool supports_batch_dispatch() const override { return true; }
    bool computes() const override {
        const char* e = std::getenv("VJ_DS41_BIND_COMPUTES");
        return e && *e && std::strcmp(e, "0") != 0;
    }
    bool submit_batch_dispatches(uint32_t, const std::vector<vmengine::BatchDispatch>& ds, std::string*) override {
        batch_dispatches += ds.size();
        return true;
    }
    bool submit_token(uint32_t, const std::vector<kfd::TokenLaunch>&, const std::vector<uint8_t>&, std::string*) override {
        if (on_submit) on_submit();
        return true;
    }
    bool wait(uint32_t, std::string*) override { return true; }
};

int main(int argc, char** argv) {
    const char* env = std::getenv("VJ_DS41_PACK");
    const std::string pack = argc > 1 && argv[1][0] ? argv[1] : (env ? env : "");
    if (pack.empty() || !bringup::is_pack_dir(pack)) {
        std::printf("test_ds41_engine_bind: pack '%s' absent, skipped\n", pack.c_str());
        return 77;
    }
    // HARD REFUSAL: this test builds a MockBackend whose "device" memory is host RAM and uploads every weight into it. The 40-layer Recipe D pack
    // is 88 GB: on this 62 GB machine that is an OOM. There is no override. Use test_ds41_40l_vram_fit (no upload, sizing only) for the 40L pack.
    {
        constexpr uint64_t kMaxPackBytes = 12ull << 30;  // 12 GiB
        uint64_t pack_bytes = 0;
        std::error_code ec;
        for (const auto& de : std::filesystem::directory_iterator(pack, ec)) {
            std::error_code fe;
            if (de.is_regular_file(fe) && !fe) {
                const uint64_t sz = de.file_size(fe);
                if (!fe) pack_bytes += sz;
            }
        }
        if (ec) {
            std::printf("test_ds41_engine_bind: REFUSED: cannot size pack '%s' (%s); will not risk a full MockBackend weight upload\n", pack.c_str(), ec.message().c_str());
            return 2;
        }
        if (pack_bytes > kMaxPackBytes) {
            std::printf("test_ds41_engine_bind: REFUSED: pack '%s' is %.1f GiB > 12 GiB. This test uploads every weight into host-RAM MockBackend memory "
                        "(88 GB for the 40-layer pack = OOM). Run test_ds41_40l_vram_fit for the 40-layer pack instead.\n", pack.c_str(), double(pack_bytes) / double(1ull << 30));
            return 2;
        }
        std::printf("pack size %.2f GiB (<= 12 GiB: MockBackend upload allowed)\n", double(pack_bytes) / double(1ull << 30));
    }
    ::setenv("VJ_DS41_DSPARK", "0", 1);
    bringup::Options bo;
    bo.tp = 3;
    bo.layers = "all";
    bo.mtp = "none";
    bringup::Result r;
    std::string err;
    if (!bringup::open_and_plan(pack, bo, &r, &err) || !r.ok()) {
        std::printf("open_and_plan: %s\n", err.c_str());
        for (const auto& g : r.plan.missing) std::printf("  gap: %s\n", g.capability.c_str());
        for (const auto& e : r.wc.errors) std::printf("  err: %s\n", e.c_str());
        return 1;
    }
    std::vector<bringup::SourceTensor> overrides;
    CHECK(bringup::resolve_source_overrides(r, &overrides, &err));
    auto ex = bringup::build_executor(r, overrides, &err);
    if (!ex) { std::printf("build_executor: %s\n", err.c_str()); return 1; }
    const bool has_engram = std::any_of(r.plan.launches.begin(), r.plan.launches.end(), [](const vmplan::Launch& l) { return l.kernel == vmplan::Kernel::Ds41Engram; });
    if (std::getenv("VJ_BIND_DUMP"))
        for (size_t i = 0; i < r.plan.launches.size(); ++i) {
            const auto& l = r.plan.launches[i];
            if (l.layer != 0) continue;
            std::printf("L%zu %s tag=%s:", i, vmplan::kernel_name(l.kernel), l.tag.c_str());
            for (size_t k = 0; k < l.ops.size(); ++k) std::printf(" [%u '%s' '%s']", unsigned(l.ops[k]), l.roles[k].c_str(), l.io[k].c_str());
            std::printf("\n");
        }
    std::printf("plan: %zu launches, engram launches: %d\n", r.plan.launches.size(), int(has_engram));
    // Activation formats: a Dot8-family GEMV reads packed int4 + {scale, sum}, which only a producer flagged Sub4Activation emits (RmsF32
    // has no such mode); GemvQ8Dp4a reads int8 + scale. A mismatch binds cleanly and computes garbage, so it is checked on the plan.
    {
        const auto names = [](std::string l) {
            std::vector<std::string> v;
            for (size_t b = 0, e; b <= l.size(); b = e + 1) { e = std::min(l.find(',', b), l.size()); if (e > b) v.push_back(l.substr(b, e - b)); }
            return v;
        };
        std::map<std::string, std::pair<vm::Opcode, bool>> producer;  // value of the current layer -> (op, writes int4)
        int32_t layer = INT32_MIN;
        uint32_t checked = 0;
        for (const auto& l : r.plan.launches) {
            if (l.layer != layer) { producer.clear(); layer = l.layer; }
            for (size_t k = 0; k < l.ops.size() && k < l.io.size(); ++k) {
                const size_t lt = l.io[k].find('<');
                if (lt == std::string::npos) continue;
                const bool dot8 = l.ops[k] == vm::GemvQ4Dot8 || l.ops[k] == vm::GemvQ3Dot8 || l.ops[k] == vm::GemvQ2Dot8;
                const auto rd = names(l.io[k].substr(lt + 1));
                if ((dot8 || l.ops[k] == vm::GemvQ8Dp4a) && !rd.empty() && producer.count(rd[0])) {
                    ++checked;
                    if (producer[rd[0]].second != dot8) {
                        std::printf("FAIL layer %d: '%s' (op %u) reads %s, which op %u writes as %s\n", l.layer, l.roles[k].c_str(), unsigned(l.ops[k]),
                                    rd[0].c_str(), unsigned(producer[rd[0]].first), dot8 ? "int8" : "int4"); ++fails;
                    }
                }
                for (const auto& w : names(l.io[k].substr(0, lt))) producer[w] = {l.ops[k], k < l.flags.size() && (l.flags[k] & vm::Sub4Activation)};
            }
        }
        std::printf("activation formats: %u GEMV reads checked\n", checked);
        CHECK(checked > 0);
    }
    namespace ve = vegajet::vmengine;
    auto be = std::make_shared<SweepBackend>();
    ve::Options vo;
    vo.tp = 3; vo.dp = 1; vo.ctx = 256; vo.max_batch_slots = 1;
    vo.upload_weights = true;  // the RMSNorm-absorption pass (HcNorm folded into hc_*_fn) only runs with uploads
    vo.plan_override = std::make_shared<const vmplan::TokenPlan>(r.plan);
    vo.tokenize = [](const serve::GenerateRequest&) { return std::vector<int32_t>{1, 2, 3}; };
    vo.detokenize = [](int32_t) { return std::string(); };
    if (has_engram) {  // the Engram host reader needs the real shards; the bind itself is what is under test here
        std::printf("engram plan: bind is checked with VJ_DS41_ENGRAM sources only when the shards are readable\n");
        vo.ds41_engram_sources = r.engram_sources;
        vo.ds41_engram_tables = r.engram_tables_path;
    }
    std::string why;
    auto engine = ve::VmEngine::create(*ex, be, vo, &why);
    if (!engine) {
        std::printf("FAIL VmEngine::create: %s\n", why.c_str());
        return 1;
    }
    const auto& st = engine->replicas()[0]->st;
    CHECK(st.size() == 3);
    {
        const char* fpf = std::getenv("VJ_DS41_FAST_PREFILL");
        const bool want = fpf && *fpf && std::strcmp(fpf, "0") != 0 && std::strcmp(fpf, "off") != 0 &&
                          std::strcmp(fpf, "false") != 0 && std::strcmp(fpf, "no") != 0;
        const char* ce = std::getenv("VJ_DS41_BIND_COMPUTES");
        const bool bind_computes = ce && *ce && std::strcmp(ce, "0") != 0;
        if (want) CHECK(st[0].fast_desc_va != 0 && !st[0].fast_kernels.empty());
        // The default MockBackend is bookkeeping-only (computes() == false), so the compute-gated
        // batch eligibility (and the M=1 serial path) stays off there; exercise it when the test
        // switches the backend to computes() == true.
        if (!want || bind_computes) CHECK(st[0].ds41_prefill == want);
        if (want && bind_computes) {
            CHECK(st[0].batch_eligible && st[0].batch_M >= 2u && st[0].batch_M <= 64u);
            CHECK(st[0].ds41_moe_csr_va && st[0].ds41_moe_act_va && st[0].ds41_moe_prep_va);
        }
        if (std::getenv("VJ_DS41_BIND_SETUP_ONLY"))
            return fails ? 1 : 0;
    }
    const char* hcpe = std::getenv("VJ_DS41_K7_HC_POST");
    const bool k7_hc_post_on = hcpe && *hcpe &&
                               (!std::strcmp(hcpe, "1") || !std::strcmp(hcpe, "on") || !std::strcmp(hcpe, "true") || !std::strcmp(hcpe, "yes"));
    uint32_t n_attn = 0, n_ring = 0, n_ring_fuse = 0, n_patch_csa = 0, n_woa_fp8 = 0, n_woa_w4 = 0, n_woa_bf16 = 0, n_k7_quant = 0, n_k7_gu = 0, n_k7_gu_fused = 0, n_k7_down = 0, n_rg = 0;
    uint32_t n_woa_strip = 0, n_woa_37v = 0, n_trunk_wob = 0, n_trunk_fused = 0;
    std::map<uint32_t, std::set<uint32_t>> woa_R_seen;
    uint32_t n_rope = 0, n_rope_multi = 0, n_rope_ring_fused = 0;
    uint32_t n_trunk = 0, n_trunk_sk = 0, n_trunk_dual = 0, n_trunk_dual_w4 = 0, n_head = 0;
    uint32_t n_rms = 0, n_rms_pair = 0, n_rms_mode[3] = {0, 0, 0};
    std::map<int32_t, vjds41spec::K7QuantArgs> k7q;
    std::map<int32_t, vjds41spec::K7GuArgs> k7g;
    std::map<int32_t, vjds41spec::K7GuFusedArgs> k7gf;
    std::map<int32_t, vjds41spec::K7DownArgs> k7d;
    std::map<int32_t, vjds41spec::RouterGemvArgs> rgv;
    std::map<int32_t, vjds41spec::RouterFusedArgs> rfv;
    uint32_t n_rf = 0;
    uint32_t n_hc_pre_fused = 0, n_hc_post_ar_fused = 0, n_hc_boundary = 0;
    const char* skv_env = std::getenv("VJ_DS41_CSA_SPLITKV");
    const bool csa_splitkv = skv_env && *skv_env && std::strcmp(skv_env, "0") != 0 && std::strcmp(skv_env, "off") != 0 &&
                             std::strcmp(skv_env, "false") != 0 && std::strcmp(skv_env, "no") != 0;
    const char* tp3e_scan = std::getenv("VJ_DS41_WOA_TP3");
    const bool tp3_scan = tp3e_scan && std::string(tp3e_scan) == "1";
    const char* minimaxe = std::getenv("VJ_DS41_MINIMAX_TP3");
    const bool minimax_tp3 = minimaxe && std::string(minimaxe) == "1";
    for (size_t t = 0; t < st.size(); ++t) {
        const auto& rs = st[t];
        CHECK(rs.standalone_args != nullptr);
        if (csa_splitkv) {
            CHECK(rs.csa_splitkv_ws != 0);
            bool bar_region = false;
            for (const auto& g : rs.seq_regions)
                if (g.first == rs.csa_splitkv_ws + vjmla_abi::kSplitDataBytes && g.second == vjmla_abi::kSplitBarBytes) bar_region = true;
            CHECK(bar_region);
        } else {
            CHECK(rs.csa_splitkv_ws == 0);
        }
        std::map<int32_t, uint64_t> ring_dst, attn_cmp, attn_sel;
        std::map<int32_t, uint64_t> src_cmp;
        for (size_t i = 0; i < rs.standalone.size(); ++i) {
            const auto& d = rs.standalone[i];
            const auto& args = (*rs.standalone_args)[i];
            const std::string sym = d.symbol;
            if (sym == "vj_ds41_router_fused") {
                // VJ_DS41_ROUTER_FUSED=1: single-pass norm + GEMV + Top-6 (one launch per k7 layer).
                CHECK(args.size() == sizeof(vjds41spec::RouterFusedArgs));
                vjds41spec::RouterFusedArgs rf{};
                std::memcpy(&rf, args.data(), sizeof rf);
                CHECK(rf.x && rf.gamma && rf.w && rf.bias && rf.fr && rf.lg && rf.ids && rf.wt && rf.count && rf.status);
                CHECK(rf.dim >= 64 && rf.dim <= 5120 && (rf.dim & 31u) == 0 && rf.rows >= 1 && rf.rows <= 384);
                CHECK(rf.top_k >= 1 && rf.top_k <= 6 && rf.top_k <= rf.rows && rf.slot_stride == rf.top_k && rf.w_fmt <= 1);
                CHECK(rf.x != rf.fr && rf.x != rf.lg && rf.fr != rf.lg && rf.ids != rf.wt && rf.count != 0);
                rfv[d.layer] = rf; ++n_rf;
            } else if (sym == "vj_ds41_router_logits") {
                // VJ_DS41_ZERO_VM_BLOCKS=1: raw FFN router logits (fr -> lg), exact VM GemvF32 order.
                CHECK(args.size() == sizeof(vjds41spec::RouterLogitsArgs) && d.object == "vj_ds41_router_gemv.hsaco");
                vjds41spec::RouterLogitsArgs rl{};
                std::memcpy(&rl, args.data(), sizeof rl);
                CHECK(rl.x && rl.w && rl.y && rl.status);
                CHECK(rl.dim >= 64 && rl.dim <= 5120 && (rl.dim & 31u) == 0 && rl.rows >= 1 && rl.rows <= 1024 && rl.w_fmt <= 1);
            } else if (sym == "vj_ds41_router_gemv") {
                // VJ_DS41_ROUTER_GEMV=1: fused ffn_norm RMS + router GEMV (one launch per k7 layer; fr feeds k7_quant).
                CHECK(args.size() == sizeof(vjds41spec::RouterGemvArgs));
                vjds41spec::RouterGemvArgs rg{};
                std::memcpy(&rg, args.data(), sizeof rg);
                CHECK(rg.x && rg.gamma && rg.w && rg.fr && rg.lg && rg.status);
                CHECK(rg.dim >= 64 && rg.dim <= 5120 && (rg.dim & 31u) == 0 && rg.rows >= 1 && rg.rows <= 1024 && rg.w_fmt <= 1);
                CHECK(rg.x != rg.fr && rg.x != rg.lg && rg.fr != rg.lg && rg.gamma != rg.x && rg.gamma != rg.w);
                rgv[d.layer] = rg; ++n_rg;
            } else if (sym == "vj_ds41_k7_quant" || sym == "vj_ds41_k7_gu" || sym == "vj_ds41_k7_gu_fused" || sym == "vj_ds41_k7_down") {
                // VJ_DS41_K7_MOE=1: every address of the k7 launches is bound and they agree operand for operand
                const int32_t ly = d.layer;
                if (sym == "vj_ds41_k7_quant") {
                    CHECK(args.size() == sizeof(vjds41spec::K7QuantArgs));
                    vjds41spec::K7QuantArgs q{};
                    std::memcpy(&q, args.data(), sizeof q);
                    CHECK(q.x && q.xq && q.xs && q.xsum && q.status && q.dim >= 64 && q.dim <= 5120);
                    k7q[ly] = q; ++n_k7_quant;
                } else if (sym == "vj_ds41_k7_gu_fused") {
                    CHECK(args.size() == sizeof(vjds41spec::K7GuFusedArgs));
                    vjds41spec::K7GuFusedArgs g{};
                    std::memcpy(&g, args.data(), sizeof g);
                    CHECK(g.gate_img && g.up_img && g.sh_gate_img && g.sh_up_img && g.expert_stride && g.x && g.idx && g.eaq && g.eas && g.easum && g.status);
                    CHECK(g.expert_stride == uint64_t(g.inter) * g.q3_stride && g.swiglu_limit > 0.0f && g.experts >= 1);
                    CHECK(g.q3_stride == g.dim / 32 * 12 + g.dim / 64 * 4 && g.w4_stride == g.dim / 2 + g.dim / 32 * 2);
                    k7gf[ly] = g; ++n_k7_gu_fused;
                } else if (sym == "vj_ds41_k7_gu") {
                    CHECK(args.size() == sizeof(vjds41spec::K7GuArgs));
                    vjds41spec::K7GuArgs g{};
                    std::memcpy(&g, args.data(), sizeof g);
                    CHECK(g.gate_img && g.up_img && g.sh_gate_img && g.sh_up_img && g.expert_stride && g.xq && g.xs && g.xsum && g.idx && g.eaq && g.eas && g.easum && g.status);
                    CHECK(g.expert_stride == uint64_t(g.inter) * g.q3_stride && g.swiglu_limit > 0.0f && g.experts >= 1);
                    CHECK(g.q3_stride == g.dim / 32 * 12 + g.dim / 64 * 4 && g.w4_stride == g.dim / 2 + g.dim / 32 * 2);
                    k7g[ly] = g; ++n_k7_gu;
                } else {
                    CHECK(args.size() == sizeof(vjds41spec::K7DownArgs));
                    vjds41spec::K7DownArgs dn{};
                    std::memcpy(&dn, args.data(), sizeof dn);
                    CHECK(dn.down_img && dn.sh_down_img && dn.expert_stride && dn.eaq && dn.eas && dn.easum && dn.idx && dn.w && dn.status);
                    CHECK(dn.ar.n == 3 && dn.ar.tile_rows == 88 && (dn.ar.reserved[0] & 1u) && dn.ar.out && dn.ar.rx && dn.ar.flag && dn.ar.epoch >= 1);
                    CHECK(dn.ar.me == t && dn.ar.peer_rx[t] == dn.ar.rx && dn.ar.peer_flag[t] == dn.ar.flag);
                    CHECK((dn.ar.rows + 87) / 88 <= 64 && (dn.ar.rows & 1u) == 0);
                    if (k7_hc_post_on) {
                        CHECK(dn.hc && dn.post && dn.comb);
                        CHECK(dn.hc != dn.ar.out && dn.hc != dn.ar.rx && dn.ar.out != dn.post && dn.post != dn.comb);
                    } else {
                        CHECK(!dn.hc && !dn.post && !dn.comb);
                    }
                    k7d[ly] = dn; ++n_k7_down;
                    // the epoch word is patched per token inside the by-value struct: registered at ArTileDesc::epoch's offset, in this very args image
                    bool reg = false;
                    for (const auto& e : rs.ar_epoch_mirror_host)
                        reg |= e.first == i && e.second == uint32_t(offsetof(vjds41spec::K7DownArgs, ar) + offsetof(vegajet::vmar::ArTileDesc, epoch));
                    CHECK(reg);
                }
            } else if (sym == "_ZN7vjdelta20olora_wo_a_w4_kernelEPKtPKhPvjjjjjj") {
                uint64_t wva = 0; std::memcpy(&wva, args.data() + 8, 8);
                CHECK(wva != 0 && args.size() == 48);
                ++n_woa_w4;
                uint32_t woa_R = 0; std::memcpy(&woa_R, args.data() + 28, 4);
                const char* tp3e = std::getenv("VJ_DS41_WOA_TP3");
                if (tp3e && std::string(tp3e) == "1") {
                    const uint32_t want = t == 2 ? 320u : 352u;
                    CHECK(woa_R == want || woa_R == 1024u);
                    if (woa_R == want) ++n_woa_strip;
                    woa_R_seen[t].insert(woa_R);
                } else {
                    CHECK(woa_R == 1024u);
                }
            } else if (sym.rfind("_ZN7vjdelta21olora_wo_a_fp8_kernelILi", 0) == 0 ||
                       sym == "_ZN7vjdelta25olora_wo_a_fp8_37v_kernelEPKtPKhPvjjjjjj") {
                // native FP8 wo_a (VJ_DS41_WOA_FP8, default): the weight pointer is bound and the bf16 kernel is not used.
                // VJ_DS41_WOA_37V=1 opts MT=1 into the 37V persistent-row 240-WG kernel symbol (same 48 B kernarg).
                uint64_t wva = 0; std::memcpy(&wva, args.data() + 8, 8);
                CHECK(wva != 0 && args.size() == 48);
                ++n_woa_fp8;
                if (sym == "_ZN7vjdelta25olora_wo_a_fp8_37v_kernelEPKtPKhPvjjjjjj") ++n_woa_37v;
                // VJ_DS41_WOA_TP3=1: this rank's R strip (352 / 352 / 320 of 1024 rows per group); every other case keeps the whole R
                uint32_t woa_R = 0; std::memcpy(&woa_R, args.data() + 28, 4);
                const char* tp3e = std::getenv("VJ_DS41_WOA_TP3");
                if (tp3e && std::string(tp3e) == "1") {
                    const uint32_t want = minimax_tp3 ? (t == 1 ? 320u : 352u) : (t == 2 ? 320u : 352u);
                    CHECK(woa_R == want || woa_R == 1024u);  // 1024: a rank-0-only DSpark (MTP) layer, kept whole
                    if (woa_R == want) ++n_woa_strip;
                    woa_R_seen[t].insert(woa_R);
                } else {
                    CHECK(woa_R == 1024u);
                }
            } else if (sym.rfind("_ZN7vjdelta17olora_wo_a_kernelILi", 0) == 0) {
                ++n_woa_bf16;
            } else if (sym == "vj_ds41_trunk_gemv_b") {
                // VJ_DS41_TRUNK_GEMV=1: 64 B TrunkGemvBArgs, every plane bound, cols % 32 == 0 <= 8192, format 0 (W4A4), 1 (Q8) or 2 (W4A8)
                CHECK(args.size() == 64 && d.object == "vj_ds41_trunk_gemv_b.hsaco");
                uint64_t pl[5]; std::memcpy(pl, args.data(), sizeof pl);
                uint32_t rows = 0, cols = 0, fmt = 9, flags = 9;
                std::memcpy(&rows, args.data() + 40, 4); std::memcpy(&cols, args.data() + 44, 4);
                std::memcpy(&fmt, args.data() + 48, 4); std::memcpy(&flags, args.data() + 52, 4);
                const bool trunk_fused = flags == vmds41::kTrunkFuseQ;
                CHECK(pl[0] && pl[1] && pl[2] && pl[4] && (trunk_fused || pl[3] != 0));
                CHECK(rows > 0 && cols > 0 && cols % 32 == 0 && cols <= 8192 && fmt <= 2 && (flags == 0 || trunk_fused));
                CHECK(d.grid_x == 256u * std::min<uint32_t>((rows + 7) / 8, 360u));
                if (trunk_fused) ++n_trunk_fused;
                if (tp3_scan && rows == 5120u) {  // VJ_DS41_WOA_TP3 K-strip wo_b: 2816/2816/2560 (equal) or 2816/2560/2816 (minimax)
                    CHECK(cols == (minimax_tp3 ? (t == 1 ? 2560u : 2816u) : (t == 2 ? 2560u : 2816u)));
                    ++n_trunk_wob;
                }
                ++n_trunk;
            } else if (sym == "vj_ds41_trunk_gemv_sk") {
                // Dual Split-K narrow trunk GEMV: 80 B TrunkGemvSplitArgs, chunk partials + self-resetting counters.
                CHECK(args.size() == 80 && d.object == "vj_ds41_trunk_gemv_b.hsaco");
                uint64_t pl[5] = {}, part = 0, cnt = 0;
                std::memcpy(pl, args.data(), sizeof pl);
                uint32_t rows = 0, cols = 0, fmt = 9, flags = 9, sk = 0, chunks = 0;
                std::memcpy(&rows, args.data() + 40, 4); std::memcpy(&cols, args.data() + 44, 4);
                std::memcpy(&fmt, args.data() + 48, 4); std::memcpy(&flags, args.data() + 52, 4);
                std::memcpy(&part, args.data() + 56, 8); std::memcpy(&cnt, args.data() + 64, 8);
                std::memcpy(&sk, args.data() + 72, 4); std::memcpy(&chunks, args.data() + 76, 4);
                CHECK(pl[0] && pl[1] && pl[2] && pl[3] && pl[4] && part && cnt && fmt <= 2 && flags == 0);
                const auto plan = vmds41::plan_trunk_splitk(rows, cols);
                CHECK(plan.engaged && sk == plan.split_k && chunks == plan.chunks &&
                      d.grid_x == 256u * std::min<uint32_t>(plan.total_wgs, 360u));
                ++n_trunk_sk;
            } else if (sym == "vj_ds41_trunk_gemv_dual") {
                // VJ_DS41_FUSE_QKV=1: 96 B TrunkGemvDualArgs (wq_a + wkv), one shared int8 activation image, grid = a + b WGs.
                // flags 0 = Q8 weight planes, kTrunkW4A8 = VJ_Q4_DOT8 W4A8 weight planes (VJ_DS41_QKV_W4 / TRUNK_ALL_W4).
                CHECK(args.size() == 96 && d.object == "vj_ds41_trunk_gemv_b.hsaco");
                uint64_t pl[8]; std::memcpy(pl, args.data(), sizeof pl);
                uint32_t rows_a = 0, rows_b = 0, cols = 0, grid_a = 0, grid_b = 0, flags = 9;
                std::memcpy(&rows_a, args.data() + 64, 4); std::memcpy(&rows_b, args.data() + 68, 4);
                std::memcpy(&cols, args.data() + 72, 4); std::memcpy(&grid_a, args.data() + 76, 4);
                std::memcpy(&grid_b, args.data() + 80, 4); std::memcpy(&flags, args.data() + 84, 4);
                for (uint32_t q = 0; q < 8u; ++q) CHECK(pl[q] != 0);
                CHECK(rows_a > 0 && rows_b > 0 && cols > 0 && cols % 32 == 0 && cols <= 8192 &&
                      (flags == 0u || flags == vmds41::kTrunkW4A8));
                CHECK(grid_a == std::min<uint32_t>((rows_a + 7) / 8, 360u) &&
                      grid_b == std::min<uint32_t>((rows_b + 7) / 8, 360u));
                CHECK(d.grid_x == 256u * (grid_a + grid_b));
                if (flags == vmds41::kTrunkW4A8) ++n_trunk_dual_w4;
                ++n_trunk_dual;
            } else if (sym == "vj_ds41_head") {
                // VJ_DS41_FAST_HEAD=1: one standalone straight LM head per rank (RmsF32 + W4 GEMV + BAR0 tropical argmax).
                CHECK(args.size() == sizeof(vjds41spec::HeadArgs) && d.object == "vj_ds41_head.hsaco");
                vjds41spec::HeadArgs ha{};
                std::memcpy(&ha, args.data(), sizeof ha);
                CHECK(ha.x && ha.w && ha.ws && ha.part && ha.out_next && ha.status && ha.bar);
                CHECK(ha.dim == 5120 && ha.rows > 0 && ha.row0 + ha.rows <= r.spec.vocab && ha.tp_n == 3 && ha.me == t);
                CHECK(ha.epoch >= 1 && ha.eps > 0.0f);
                for (uint32_t c = 0; c < 3u; ++c) CHECK(ha.peer_pair[c] != 0 && ha.peer_flag[c] != 0);
                CHECK(ha.peer_pair[t] == rs.argmax_pair_va && ha.peer_flag[t] == rs.argmax_flag_va);
                CHECK(rs.has_device_argmax && rs.has_device_tropical_argmax);
                CHECK(ha.row0 == rs.head_row0);
                ++n_head;
            } else if (sym == "vj_ds41_rms_quant") {
                // VJ_DS41_RMS_QUANT=1: one 256-thread WG (grid_x=256), 64 B RmsQuantArgs, bound x/w and mode-specific outputs
                CHECK(args.size() == sizeof(vjds41spec::RmsQuantArgs) && d.object == "vj_ds41_rms_quant.hsaco");
                CHECK(d.wg_x == 256 && d.grid_x == 256 && d.grid_y == 1);
                vjds41spec::RmsQuantArgs q{};
                std::memcpy(&q, args.data(), sizeof q);
                CHECK(q.x && q.w && q.cols && q.cols % 32 == 0 && q.cols <= 8192 && q.mode <= 2);
                CHECK(q.eps > 0.0f && q.eps <= 1e-6f);
                CHECK(q.mode == 0 ? (q.out && q.q && q.sc) : q.mode == 1 ? (q.q && q.sc) : (q.out != 0));
                ++n_rms; ++n_rms_mode[q.mode];
            } else if (sym == "vj_ds41_rms_quant_pair" || sym == "vj_ds41_rms_quant_pair_fast") {
                // 2-WG fused pair: block 0 = attn_q_a_norm (1280, mode 0/1) + quant, block 1 = attn_kv_norm (512, mode 2)
                const bool fast = sym == "vj_ds41_rms_quant_pair_fast";
                CHECK(args.size() == sizeof(vjds41spec::RmsQuantPairArgs) &&
                      d.object == (fast ? "vj_ds41_rms_quant_fast.hsaco" : "vj_ds41_rms_quant.hsaco"));
                CHECK(d.wg_x == (fast ? 512u : 256u) && d.grid_x == 2u * d.wg_x && d.grid_y == 1);
                vjds41spec::RmsQuantPairArgs pr{};
                std::memcpy(&pr, args.data(), sizeof pr);
                CHECK(pr.q.x && pr.q.w && pr.q.out && pr.q.q && pr.q.sc && pr.q.cols == 1280 && pr.q.mode <= 1);
                CHECK(pr.q.cols % 32 == 0 && pr.q.cols <= 8192 && pr.q.eps > 0.0f && pr.q.eps <= 1e-6f);
                CHECK(pr.kv.x && pr.kv.w && pr.kv.out && pr.kv.cols == 512 && pr.kv.mode == 2);
                CHECK(pr.kv.cols % 32 == 0 && pr.kv.cols <= 8192 && pr.kv.eps == pr.q.eps);
                CHECK(pr.q.x != pr.kv.x && pr.q.w != pr.kv.w && pr.q.out != pr.kv.out);
                ++n_rms_pair;
            } else if (sym == "_ZN7vjdelta24window_ring_write_kernelEPKtPhjjjjj") {
                CHECK(args.size() == 36 && d.object == "vj_mla_kv_ring.hsaco");
                uint64_t src = 0, dst = 0; std::memcpy(&src, args.data() + 0, 8); std::memcpy(&dst, args.data() + 8, 8);
                uint32_t m = 0, D = 0, ring_slots = 0, fmt = 9;
                std::memcpy(&m, args.data() + 16, 4); std::memcpy(&D, args.data() + 20, 4);
                std::memcpy(&ring_slots, args.data() + 28, 4); std::memcpy(&fmt, args.data() + 32, 4);
                CHECK(src != 0 && dst != 0 && m == 1 && D == 512 && ring_slots == 128 && fmt == vmds41::kFmtFp8E4m3);
                ring_dst[d.layer] = dst;
                ++n_ring;
            } else if (sym == "vj_ds41_ring_fuse") {
                // VJ_DS41_RING_FUSE=1: fps32 row + ring write in one 36 B kernarg launch, same position patch.
                CHECK(args.size() == 36 && d.object == "vj_mla_kv_ring.hsaco");
                uint64_t src = 0, dst = 0; std::memcpy(&src, args.data() + 0, 8); std::memcpy(&dst, args.data() + 8, 8);
                uint32_t m = 0, D = 0, ring_slots = 0, fmt = 9;
                std::memcpy(&m, args.data() + 16, 4); std::memcpy(&D, args.data() + 20, 4);
                std::memcpy(&ring_slots, args.data() + 28, 4); std::memcpy(&fmt, args.data() + 32, 4);
                CHECK(src != 0 && dst != 0 && m == 1 && D == 512 && ring_slots == 128 && fmt == vmds41::kFmtFp8E4m3);
                ring_dst[d.layer] = dst;
                ++n_ring_fuse;
                ++n_ring;
            } else if (sym == "vj_ds41_hc_pre_fused" || sym == "vj_ds41_hc_pre_fast") {
                const bool fast = sym == "vj_ds41_hc_pre_fast";
                CHECK(args.size() == (fast ? 152u : 144u) &&
                      d.object == (fast ? "vj_ds41_hc_pre_fast.hsaco" : "vj_ds41_hc_pre_fused.hsaco"));
                uint64_t x = 0, hc_fn = 0, pre = 0;
                std::memcpy(&x, args.data() + 0, 8); std::memcpy(&hc_fn, args.data() + 8, 8); std::memcpy(&pre, args.data() + 48, 8);
                CHECK(x != 0 && hc_fn != 0 && pre != 0);
                if (fast) {
                    uint64_t scratch = 0;
                    std::memcpy(&scratch, args.data() + 120, 8);
                    CHECK(scratch != 0 && d.wg_x == 256 && d.grid_x == 193u * 256u);
                }
                ++n_hc_pre_fused;
            } else if (sym == "vj_ds41_hc_post_ar_fused") {
                CHECK(args.size() == 168 && d.object == "vj_ds41_hc_post_ar_fused.hsaco");
                uint64_t partial = 0, rx = 0, flag = 0, res = 0;
                std::memcpy(&partial, args.data() + 0, 8); std::memcpy(&rx, args.data() + 8, 8);
                std::memcpy(&flag, args.data() + 40, 8); std::memcpy(&res, args.data() + 96, 8);
                uint32_t ep = 0, nr = 0, me = 0; std::memcpy(&ep, args.data() + 160, 4);
                std::memcpy(&me, args.data() + 144, 4); std::memcpy(&nr, args.data() + 148, 4);
                CHECK(partial != 0 && rx != 0 && flag != 0 && res != 0 && ep != 0 && nr == 3 && me < 3);
                ++n_hc_post_ar_fused;
            } else if (sym == "vj_ds41_hc_boundary_fused" || sym == "vj_ds41_hc_boundary_mega" ||
                       sym == vmds41::kHcMegaV2Symbol) {
                const uint32_t blocks = sym == vmds41::kHcMegaV2Symbol
                                            ? vjhcmegav2::kBlocks
                                            : (sym == "vj_ds41_hc_boundary_mega" ? vjhcmega::kBlocks : 25u);
                CHECK(args.size() == sizeof(vjds41spec::HcBoundaryArgs) && d.object == sym + ".hsaco");
                CHECK(d.wg_x == 256 && d.grid_x == blocks * 256u && d.grid_y == 1);
                vjds41spec::HcBoundaryArgs ba{};
                std::memcpy(&ba, args.data(), sizeof ba);
                CHECK(ba.partial && ba.rx && ba.flag && ba.ar_post && ba.ar_comb && ba.hc && ba.scratch && ba.status);
                CHECK(ba.hc_fn && ba.hc_scale && ba.hc_base && ba.pre_in && ba.pre_out && ba.post_out && ba.comb_out && ba.y);
                CHECK(ba.dim == 5120 && ba.tile_rows == 256 && ba.iters == 20 && ba.nranks == 3 && ba.me < 3);
                CHECK(ba.epoch >= 1 && (ba.flags & vjds41spec::kHcBoundaryOutF32) != 0u && ba.hc_eps == 1e-6f && ba.norm_eps == 1e-20f);
                for (uint32_t c = 0; c < 3u; ++c) CHECK(ba.peer_rx[c] != 0 && ba.peer_flag[c] != 0);
                bool reg = false;
                for (const auto& e : rs.ar_epoch_mirror_host)
                    reg |= e.first == i && e.second == uint32_t(offsetof(vjds41spec::HcBoundaryArgs, epoch));
                CHECK(reg);
                ++n_hc_boundary;
            } else if (sym == "vj_ds41_rope_tail") {
                CHECK(d.object == "vj_ds41_csa.hsaco" && args.size() == 36);
                ++n_rope;
            } else if (sym == "vj_ds41_rope_tail_multi") {
                CHECK(d.object == "vj_ds41_csa.hsaco" && args.size() == sizeof(vjds41spec::RopeMultiArgs));
                vjds41spec::RopeMultiArgs rm{}; std::memcpy(&rm, args.data(), sizeof rm);
                CHECK(rm.n >= 1 && rm.n <= vjds41spec::kRopeMultiMax);
                for (uint32_t ti = 0; ti < rm.n; ++ti) CHECK(rm.x[ti] && rm.table[ti] && rm.rows[ti] && rm.dim[ti] >= 64 && (rm.dim[ti] & 1u) == 0 && (rm.sign[ti] == 1 || rm.sign[ti] == -1));
                ++n_rope_multi;
            } else if (sym == "vj_ds41_rope_ring_fused") {
                CHECK(d.object == "vj_ds41_csa.hsaco" && args.size() == sizeof(vjds41spec::RopeRingFusedArgs));
                vjds41spec::RopeRingFusedArgs rr{}; std::memcpy(&rr, args.data(), sizeof rr);
                CHECK(rr.rope.n >= 1 && rr.rope.n <= vjds41spec::kRopeMultiMax);
                CHECK(rr.ring_task < rr.rope.n && rr.m == 1 && rr.D == 512 && rr.ring_slots == 128 &&
                      rr.fmt == vmds41::kFmtFp8E4m3 && rr.ring_dst != 0);
                for (uint32_t ti = 0; ti < rr.rope.n; ++ti)
                    CHECK(rr.rope.x[ti] && rr.rope.table[ti] && rr.rope.rows[ti] && rr.rope.dim[ti] >= 64 &&
                          (rr.rope.dim[ti] & 1u) == 0 && (rr.rope.sign[ti] == 1 || rr.rope.sign[ti] == -1));
                CHECK(rr.rope.x[rr.ring_task] != 0 && rr.rope.dim[rr.ring_task] == rr.D);
                ring_dst[d.layer] = rr.ring_dst;
                ++n_rope_ring_fused;
                ++n_ring;
            } else if (sym == "vj_ds41_csa_attn") {
                CHECK(args.size() == sizeof(vjds41spec::MlaLatentArgs));
                vjds41spec::MlaLatentArgs m{};
                std::memcpy(&m, args.data(), sizeof m);
                CHECK(m.qh && m.win && m.cmp && m.sel && m.sink && m.rope && m.oq && m.status);  // spec s5 gate 1: no zero address
                CHECK(m.flags == 1u && m.heads == 64 && m.lat == 512 && m.rope_dim == 64 && m.window == 128 && m.win_stride == 528 && m.cmp_stride == 288);
                CHECK(m.src_layer <= static_cast<uint32_t>(d.layer));
                if (csa_splitkv) {
                    CHECK(m.os == rs.csa_splitkv_ws);
                    CHECK(d.grid_x == 256u * 64u * 4u);
                } else {
                    CHECK(m.os == 0);
                    CHECK(d.grid_x == 256u * 64u);
                }
                attn_cmp[d.layer] = m.cmp; attn_sel[d.layer] = m.sel;
                if (ring_dst.count(d.layer)) CHECK(m.win == ring_dst[d.layer]);  // A1: attention reads the ring the write fills
                else { std::printf("FAIL layer %d: csa_attn before its ring write\n", d.layer); ++fails; }
                ++n_attn;
            }
        }
        for (const auto& [ly, g] : k7g) {  // dataflow: quant -> gu -> down agree on the shared values; down's id / weight inputs are the router's
            CHECK(k7q.count(ly) && k7d.count(ly));
            if (!k7q.count(ly) || !k7d.count(ly)) continue;
            const auto& q = k7q[ly]; const auto& dn = k7d[ly];
            CHECK(g.xq == q.xq && g.xs == q.xs && g.xsum == q.xsum && g.dim == q.dim);
            CHECK(g.eaq == dn.eaq && g.eas == dn.eas && g.easum == dn.easum && g.idx == dn.idx && g.inter == dn.inter && g.experts == dn.experts);
            CHECK(dn.ar.rows == g.dim && dn.q3_stride == g.inter / 32 * 12 + g.inter / 64 * 4 && dn.w4_stride == g.inter / 2 + g.inter / 32 * 2);
            CHECK(dn.ar.out != 0 && dn.ar.out != q.x);  // fo is its own value, not the norm it was typed from
        }
        for (const auto& [ly, g] : k7gf) {  // fused gu: no quant launch; gu's output feeds down and it reads fr directly
            CHECK(!k7q.count(ly) && k7d.count(ly));
            if (!k7d.count(ly)) continue;
            const auto& dn = k7d[ly];
            CHECK(g.eaq == dn.eaq && g.eas == dn.eas && g.easum == dn.easum && g.idx == dn.idx && g.inter == dn.inter && g.experts == dn.experts);
            CHECK(dn.ar.rows == g.dim && dn.q3_stride == g.inter / 32 * 12 + g.inter / 64 * 4 && dn.w4_stride == g.inter / 2 + g.inter / 32 * 2);
            CHECK(dn.ar.out != 0 && dn.ar.out != g.x);
        }
        for (const auto& [ly, g] : k7g) {  // router_gemv -> k7_quant dataflow: fr is exactly the quant producer's input
            if (!rgv.count(ly)) continue;
            const auto& rg = rgv[ly];
            CHECK(k7q.count(ly) && rg.dim == k7q[ly].dim && rg.fr == k7q[ly].x);
            CHECK(rg.gamma != rg.fr && rg.w != rg.fr);
        }
        for (const auto& [ly, g] : k7gf) {  // router_gemv -> fused gu dataflow: fr is exactly the fused gu input
            if (!rgv.count(ly)) continue;
            const auto& rg = rgv[ly];
            CHECK(rg.dim == g.dim && rg.fr == g.x);
            CHECK(rg.gamma != rg.fr && rg.w != rg.fr);
        }
        for (const auto& [ly, q] : k7q) {  // router_fused -> k7_quant dataflow: fr is exactly the quant producer's input
            if (!rfv.count(ly)) continue;
            const auto& rf = rfv[ly];
            CHECK(rf.dim == q.dim && rf.fr == q.x);
            CHECK(rf.gamma != rf.fr && rf.w != rf.fr && rf.count != 0);
        }
        for (const auto& [ly, g] : k7gf) {  // router_fused -> fused gu dataflow: fr is exactly the fused gu input
            if (!rfv.count(ly)) continue;
            const auto& rf = rfv[ly];
            CHECK(rf.dim == g.dim && rf.fr == g.x);
            CHECK(rf.gamma != rf.fr && rf.w != rf.fr && rf.count != 0);
        }
        k7q.clear(); k7g.clear(); k7gf.clear(); k7d.clear(); rgv.clear(); rfv.clear();
        for (const auto& pp : rs.pos_patches) {
            CHECK(pp.kind <= 3 && pp.arg < rs.standalone_args->size());
            if (pp.kind >= 2) ++n_patch_csa;
        }
        CHECK(rs.csa_status_va != 0);
    }
    {
        const char* woa = std::getenv("VJ_DS41_WOA_FP8");
        const bool fp8 = !woa || std::string(woa) != "0";
        const char* w4e = std::getenv("VJ_DS41_WOA_W4");
        const char* allw4e = std::getenv("VJ_DS41_TRUNK_ALL_W4");
        const bool w4 = (w4e && *w4e && std::strcmp(w4e, "0") != 0 && std::strcmp(w4e, "off") != 0 &&
                         std::strcmp(w4e, "false") != 0 && std::strcmp(w4e, "no") != 0) ||
                        (allw4e && *allw4e && std::strcmp(allw4e, "0") != 0 && std::strcmp(allw4e, "off") != 0 &&
                         std::strcmp(allw4e, "false") != 0 && std::strcmp(allw4e, "no") != 0);
        std::printf("wo_a dispatches: native fp8 %u (37v %u), w4 %u, bf16 %u\n", n_woa_fp8, n_woa_37v, n_woa_w4, n_woa_bf16);
        if (w4) CHECK(fp8 && n_woa_w4 > 0 && n_woa_fp8 == 0 && n_woa_bf16 == 0);
        else CHECK(fp8 ? (n_woa_fp8 > 0 && n_woa_bf16 == 0) : (n_woa_fp8 == 0 && n_woa_bf16 > 0));
        if (const char* e37 = std::getenv("VJ_DS41_WOA_37V"); e37 && *e37 && std::string(e37) != "0" &&
            std::string(e37) != "off" && std::string(e37) != "false" && std::string(e37) != "no")
            CHECK(n_woa_37v > 0);
        if (tp3_scan) CHECK(n_trunk_wob > 0);
        const char* tp3e = std::getenv("VJ_DS41_WOA_TP3");
        const bool tp3 = tp3e && std::string(tp3e) == "1";
        const uint32_t plan_artile_mo = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(), [](const vmplan::Launch& l) {
            for (size_t k = 0; k < l.ops.size(); ++k)
                if (l.ops[k] == vm::ArTile && k < l.io.size() && l.io[k] == "mo<mo") return true;
            return false;
        }));
        std::printf("VJ_DS41_WOA_TP3=%d: plan.woa_tp3 %d, wo_a strip dispatches %u, mixer ArTile launches %u\n", tp3 ? 1 : 0, r.plan.woa_tp3 ? 1 : 0, n_woa_strip, plan_artile_mo);
        for (const auto& [rk, set] : woa_R_seen) { std::printf("  rank %u wo_a R values:", rk); for (uint32_t v : set) std::printf(" %u", v); std::printf("\n"); }
        CHECK(tp3 ? (r.plan.woa_tp3 && n_woa_strip > 0 && plan_artile_mo > 0) : (!r.plan.woa_tp3 && n_woa_strip == 0 && plan_artile_mo == 0));
    }
    {
        const char* k7e = std::getenv("VJ_DS41_K7_MOE");
        const bool k7 = k7e && *k7e && std::string(k7e) != "0";
        const char* fqe = std::getenv("VJ_DS41_K7_FUSE_Q");
        const bool fuse_q = fqe && *fqe && (!std::strcmp(fqe, "1") || !std::strcmp(fqe, "on") || !std::strcmp(fqe, "true") || !std::strcmp(fqe, "yes"));
        const uint32_t plan_k7 = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(), [](const vmplan::Launch& l) { return l.kernel == vmplan::Kernel::Ds41K7 && l.tag == vmds41::kTagK7Gu; }));
        const uint32_t plan_k7_fused = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(), [](const vmplan::Launch& l) {
            const auto it = l.attrs.find("fuse_q");
            return l.kernel == vmplan::Kernel::Ds41K7 && l.tag == vmds41::kTagK7Gu && it != l.attrs.end() && it->second > 0.5;
        }));
        const uint32_t plan_k7_hc_post = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(), [](const vmplan::Launch& l) {
            const auto it = l.attrs.find("k7_hc_post");
            return l.kernel == vmplan::Kernel::Ds41K7 && l.tag == vmds41::kTagK7Down && it != l.attrs.end() && it->second > 0.5;
        }));
        std::printf("k7 dispatches (rank-summed): quant %u, gu %u, gu_fused %u, down %u; plan k7 layers %u (fused %u), fused hc_post %u (toggle %s)\n",
                    n_k7_quant, n_k7_gu, n_k7_gu_fused, n_k7_down, plan_k7, plan_k7_fused, plan_k7_hc_post, k7_hc_post_on ? "on" : "off");
        if (k7) {
            CHECK(plan_k7 >= 1u);
            CHECK(plan_k7 == plan_k7_fused || (!fuse_q && plan_k7_fused == 0u));
            if (fuse_q) {
                CHECK(plan_k7_fused == plan_k7 && n_k7_quant == 0u && n_k7_gu == 0u &&
                      n_k7_gu_fused == 3u * plan_k7 && n_k7_down == 3u * plan_k7);
            } else {
                CHECK(plan_k7_fused == 0u && n_k7_quant == 3u * plan_k7 && n_k7_gu == 3u * plan_k7 &&
                      n_k7_gu_fused == 0u && n_k7_down == 3u * plan_k7);
            }
            if (k7_hc_post_on) CHECK(plan_k7_hc_post == plan_k7);
            else CHECK(plan_k7_hc_post == 0u);
            CHECK(r.ok());  // no named gap is left for VJ_DS41_K7_MOE=1
        } else {
            CHECK(plan_k7 == 0u && plan_k7_fused == 0u && plan_k7_hc_post == 0u && n_k7_quant == 0u && n_k7_gu == 0u &&
                  n_k7_gu_fused == 0u && n_k7_down == 0u);  // default 0: the k7 kernels do not appear at all
        }
        const char* rge = std::getenv("VJ_DS41_ROUTER_GEMV");
        const bool rg_on = rge && *rge && std::string(rge) != "0";
        const char* rfe = std::getenv("VJ_DS41_ROUTER_FUSED");
        const bool rf_on = rfe && *rfe && (!std::strcmp(rfe, "1") || !std::strcmp(rfe, "on") || !std::strcmp(rfe, "true") || !std::strcmp(rfe, "yes"));
        const uint32_t plan_rf = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(), [](const vmplan::Launch& l) {
            return l.kernel == vmplan::Kernel::Ds41K7 && l.tag == vmds41::kTagRouterFused;
        }));
        const uint32_t plan_rg = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(), [](const vmplan::Launch& l) {
            return l.kernel == vmplan::Kernel::Ds41K7 && l.tag == vmds41::kTagRouterGemv;
        }));
        std::printf("router_gemv dispatches: rank-summed %u; plan %u (env %d); router_fused %u / plan %u (env %d)\n",
                    n_rg, plan_rg, int(rg_on), n_rf, plan_rf, int(rf_on));
        if (k7 && rf_on) {
            CHECK(plan_rf == plan_k7 && plan_rg == 0u && n_rg == 0u);
            CHECK(n_rf == 3u * plan_rf);
            CHECK(r.ok());
        } else if (k7 && rg_on) {
            CHECK(plan_rf == 0u && n_rf == 0u);
            CHECK(plan_rg == plan_k7);
            CHECK(n_rg == 3u * plan_rg);
            CHECK(r.ok());
        } else {
            CHECK(plan_rf == 0u && n_rf == 0u);
            CHECK(plan_rg == 0u && n_rg == 0u);
        }
    }
    {
        const char* tg = std::getenv("VJ_DS41_TRUNK_GEMV");
        const bool on = tg && *tg && std::string(tg) != "0" && std::string(tg) != "off" && std::string(tg) != "false" && std::string(tg) != "no";
        const char* fq = std::getenv("VJ_DS41_FUSE_QKV");
        const bool fuse_qkv = fq && *fq && std::string(fq) != "0" && std::string(fq) != "off" && std::string(fq) != "false" && std::string(fq) != "no";
        const uint32_t plan_trunk_dual = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(),
            [](const vmplan::Launch& l) { return l.tag == vmds41::kTagTrunkGemvDual; }));
        const char* w4q = std::getenv("VJ_DS41_QKV_W4");
        const char* allw4 = std::getenv("VJ_DS41_TRUNK_ALL_W4");
        const auto truthy = [](const char* v) {
            if (!v || !*v) return false;
            const std::string t(v);
            return t != "0" && t != "off" && t != "false" && t != "no";
        };
        const bool qkv_w4 = truthy(w4q) || truthy(allw4);
        const char* fwq = std::getenv("VJ_DS41_FUSE_WO_Q");
        const bool fuse_wo_q = fwq && *fwq && (!std::strcmp(fwq, "1") || !std::strcmp(fwq, "on") || !std::strcmp(fwq, "true") || !std::strcmp(fwq, "yes"));
        const bool expect_fused_wo = on && tp3_scan && fuse_wo_q && r.plan.woa_tp3;
        std::printf("trunk gemv dispatches (VJ_DS41_TRUNK_GEMV=%s, FUSE_QKV=%s): %u, dual %u (w4 %u) / plan %u (wo_b K-strip %u, fused wo_q %u)\n",
                    on ? "1" : "0", fuse_qkv ? "1" : "0", n_trunk, n_trunk_dual, n_trunk_dual_w4, plan_trunk_dual,
                    n_trunk_wob, n_trunk_fused);
        CHECK(on ? (n_trunk + n_trunk_sk) > 0 : (n_trunk == 0 && n_trunk_sk == 0));
        if (on && fuse_qkv) CHECK(plan_trunk_dual > 0 && n_trunk_dual == 3u * plan_trunk_dual);
        else CHECK(plan_trunk_dual == 0 && n_trunk_dual == 0);
        if (on && fuse_qkv && qkv_w4) CHECK(n_trunk_dual_w4 > 0);
        else if (!on || !fuse_qkv) CHECK(n_trunk_dual_w4 == 0);
        CHECK(expect_fused_wo ? n_trunk_fused > 0 : n_trunk_fused == 0);
        if (expect_fused_wo) {
            const uint32_t plan_quant_f32 = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(), [](const vmplan::Launch& l) { return l.tag == vmds41::kTagQuantF32; }));
            CHECK(plan_quant_f32 == 0u);
        }
    }
    {
        const char* fh = std::getenv("VJ_DS41_FAST_HEAD");
        const bool on = fh && *fh && std::string(fh) != "0" && std::string(fh) != "off" && std::string(fh) != "false" && std::string(fh) != "no";
        const uint32_t plan_head = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(),
            [](const vmplan::Launch& l) { return l.kernel == vmplan::Kernel::Ds41Head && l.tag == vmds41::kTagHead; }));
        std::printf("fast head dispatches (VJ_DS41_FAST_HEAD=%s): rank-summed %u; plan %u\n", on ? "1" : "0", n_head, plan_head);
        CHECK(on ? (plan_head == 1u && n_head == 3u) : (plan_head == 0u && n_head == 0u));
        CHECK(r.ok());
    }
    std::printf("rank-summed: csa_attn %u, ring writes %u, group-position patches %u\n", n_attn, n_ring, n_patch_csa);
    {
        const uint32_t plan_pre_fused = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(),
            [](const vmplan::Launch& l) { return l.tag == vmds41::kTagHcPreFused; }));
        const uint32_t plan_post_fused = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(),
            [](const vmplan::Launch& l) { return l.tag == vmds41::kTagHcPostArFused; }));
        const char* f = std::getenv("VJ_DS41_HC_FUSED");
        const char* fb = std::getenv("VJ_DS41_FUSE_BOUNDARY");
        const bool mega = std::any_of(r.plan.launches.begin(), r.plan.launches.end(),
                                      [](const vmplan::Launch& l) { return l.attrs.count("hc_mega") != 0u; });
        const bool fuse_boundary = mega || (fb && std::string(fb) != "0" && std::string(fb) != "off" && std::string(fb) != "false" && std::string(fb) != "no");
        const bool fused = fuse_boundary || (f && std::string(f) != "0" && std::string(f) != "off" && std::string(f) != "false" && std::string(f) != "no");
        const uint32_t plan_boundary = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(),
            [](const vmplan::Launch& l) { return l.tag == vmds41::kTagHcBoundaryFused; }));
        const bool k7_any = std::any_of(r.plan.launches.begin(), r.plan.launches.end(),
                                        [](const vmplan::Launch& l) { return l.kernel == vmplan::Kernel::Ds41K7 && l.tag == vmds41::kTagK7Gu; });
        std::printf("fused mHC dispatches: hc_pre_fused %u, hc_post_ar_fused %u, boundary_fused %u (plan %u / %u / %u, toggle %s, k7 %d, k7_hc_post %d)\n",
                    n_hc_pre_fused, n_hc_post_ar_fused, n_hc_boundary, plan_pre_fused, plan_post_fused, plan_boundary,
                    fused ? "on" : "off", int(k7_any), int(k7_hc_post_on));
        if (fused) {
            CHECK(plan_pre_fused > 0 && n_hc_pre_fused == 3u * plan_pre_fused && n_hc_post_ar_fused == 3u * plan_post_fused);
            CHECK(n_hc_boundary == 3u * plan_boundary);
            if (fuse_boundary && !k7_any && r.plan.woa_tp3) CHECK(plan_boundary > 0u);
            if (!fuse_boundary) CHECK(plan_boundary == 0u && n_hc_boundary == 0u);
            if (!k7_any) CHECK(plan_post_fused > 0);
            // twin2 has only k7 layers: with K7_HC_POST=1 every FFN hc_post lives inside k7_down, none as AR-fused.
            if (k7_any && k7_hc_post_on) CHECK(plan_post_fused == 0u);
        } else {
            CHECK(plan_pre_fused == 0 && plan_post_fused == 0 && plan_boundary == 0 && n_hc_pre_fused == 0 &&
                  n_hc_post_ar_fused == 0 && n_hc_boundary == 0);
        }
    }
    std::printf("rank-summed: csa_attn %u, ring writes %u, group-position patches %u; csa_splitkv=%d ws=%llu B\n", n_attn, n_ring, n_patch_csa,
                int(csa_splitkv), (unsigned long long)st[0].csa_splitkv_ws);
    const uint32_t plan_attn = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(), [](const vmplan::Launch& l) { return l.kernel == vmplan::Kernel::Ds41CsaAttn; }));
    {
        const char* rf = std::getenv("VJ_DS41_RING_FUSE");
        const bool ring_fused_env = rf && *rf && std::string(rf) != "0" && std::string(rf) != "off" && std::string(rf) != "false" && std::string(rf) != "no";
        const char* frr = std::getenv("VJ_DS41_FUSE_ROPE_RING");
        const bool rope_ring_fused_env = frr && *frr && std::string(frr) != "0" && std::string(frr) != "off" &&
                                         std::string(frr) != "false" && std::string(frr) != "no";
        const bool fused = ring_fused_env || rope_ring_fused_env;
        const uint32_t plan_ring_fuse = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(), [](const vmplan::Launch& l) { return l.tag == vmds41::kTagRingFuse; }));
        const uint32_t plan_rope_ring_fused = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(), [](const vmplan::Launch& l) { return l.tag == vmds41::kTagCsaRopeRingFused; }));
        const uint32_t plan_ring_write = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(), [](const vmplan::Launch& l) { return l.tag == vmds41::kTagRingWrite; }));
        std::printf("ring fuse dispatches: ring_fuse %u, rope_ring_fused %u, ring_write %u (plan %u / %u / %u, toggle %s)\n",
                    n_ring_fuse, n_rope_ring_fused, n_ring - n_ring_fuse - n_rope_ring_fused,
                    plan_ring_fuse, plan_rope_ring_fused, plan_ring_write, fused ? "on" : "off");
        if (rope_ring_fused_env) {
            CHECK(plan_rope_ring_fused == plan_attn && plan_ring_write == 0 && plan_ring_fuse == 0 &&
                  n_rope_ring_fused == 3u * plan_rope_ring_fused && n_ring == 3u * plan_rope_ring_fused);
            for (size_t t = 0; t < st.size(); ++t)
                CHECK(std::any_of(st[t].pos_patches.begin(), st[t].pos_patches.end(), [](const auto& pp) { return pp.kind == 0u; }));
        } else if (fused) {
            CHECK(plan_ring_fuse > 0 && plan_ring_write == 0 && plan_ring_fuse == plan_attn &&
                  n_ring_fuse == 3u * plan_ring_fuse && n_ring == 3u * plan_ring_fuse);
            // fused ring carries the same position patch as the old ring write (kind 0)
            for (size_t t = 0; t < st.size(); ++t)
                CHECK(std::any_of(st[t].pos_patches.begin(), st[t].pos_patches.end(), [](const auto& pp) { return pp.kind == 0u; }));
        } else {
            CHECK(plan_ring_fuse == 0 && plan_rope_ring_fused == 0 && plan_ring_write == plan_attn &&
                  n_ring_fuse == 0 && n_rope_ring_fused == 0 && n_ring == 3u * plan_ring_write);
        }
    }
    {
        const char* tg = std::getenv("VJ_DS41_TRUNK_GEMV");
        const bool trunk_on = tg && *tg && std::string(tg) != "0" && std::string(tg) != "off" && std::string(tg) != "false" && std::string(tg) != "no";
        const char* rq = std::getenv("VJ_DS41_RMS_QUANT");
        const bool rq_env = rq && *rq && std::string(rq) != "0" && std::string(rq) != "off" && std::string(rq) != "false" && std::string(rq) != "no";
        const uint32_t plan_rms = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(), [](const vmplan::Launch& l) { return l.kernel == vmplan::Kernel::Ds41Rms; }));
        const uint32_t plan_rms_pair = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(), [](const vmplan::Launch& l) { return l.kernel == vmplan::Kernel::Ds41Rms && l.tag == vmds41::kTagRmsQuantPair; }));
        const uint32_t plan_rms_single = plan_rms - plan_rms_pair;
        const uint32_t plan_mla = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(), [](const vmplan::Launch& l) { return l.kernel == vmplan::Kernel::Mla; }));
        const uint32_t plan_hc_pre_fused = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(), [](const vmplan::Launch& l) { return l.tag == vmds41::kTagHcPreFused; }));
        const bool hc_fused_plan = plan_hc_pre_fused > 0;
        uint32_t base_mla = 0;
        vmplan::Ds41Spec base_spec = r.spec;
        base_spec.toggles.rms_quant = false;
        const vmplan::TokenPlan base = vmplan::lower_ds41(base_spec, r.recipe, 3);
        for (const auto& l : base.launches) if (l.kernel == vmplan::Kernel::Mla) ++base_mla;
        std::printf("rms quant dispatches: plan Ds41Rms %u (pair %u, single %u), rank-summed single %u (mode0 %u, mode1 %u, mode2 %u) pair %u; Mla plan baseline %u -> %u\n",
                    plan_rms, plan_rms_pair, plan_rms_single, n_rms, n_rms_mode[0], n_rms_mode[1], n_rms_mode[2], n_rms_pair, base_mla, plan_mla);
        if (trunk_on && rq_env) {
            // 2-WG pair (attn_q_a_norm 1280 mode 0/1 + attn_kv_norm 512 mode 2) once per attention layer; attn_norm stays
            // a single launch only on the non-HC_FUSED path (the fused pre kernel owns it under HC_FUSED=1).
            CHECK(plan_rms_pair == plan_attn);
            CHECK(n_rms_pair == 3u * plan_rms_pair);           // identical on every rank
            if (hc_fused_plan) CHECK(plan_rms_single == 0u && n_rms == 0u);
            else {
                CHECK(plan_rms_single == plan_attn);
                CHECK(n_rms == 3u * plan_rms_single);
                CHECK(n_rms_mode[1] == n_rms);                  // the single launch is the Q8_1 attn_norm (out = 0)
            }
            CHECK(base_mla == plan_mla + (hc_fused_plan ? 1u : 2u) * plan_attn);  // tiny RMS launches left Kernel::Mla
            CHECK(base_mla > plan_mla);
        } else {
            CHECK(plan_rms == 0u && n_rms == 0u && n_rms_pair == 0u);  // gated behind BOTH toggles
        }
    }
    std::printf("rank-summed: csa_attn %u, ring writes %u, group-position patches %u\n", n_attn, n_ring, n_patch_csa);
    CHECK(plan_attn >= 2u && n_attn == 3u * plan_attn && n_ring == 3u * plan_attn);  // one of each per layer (twin2: 2) on each of 3 ranks
    {
        const uint32_t plan_rope = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(), [](const vmplan::Launch& l) { return l.tag == vmds41::kTagCsaRope; }));
        const uint32_t plan_rope_multi = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(), [](const vmplan::Launch& l) { return l.tag == vmds41::kTagCsaRopeFused; }));
        const uint32_t plan_rope_ring_fused = uint32_t(std::count_if(r.plan.launches.begin(), r.plan.launches.end(), [](const vmplan::Launch& l) { return l.tag == vmds41::kTagCsaRopeRingFused; }));
        const char* rf = std::getenv("VJ_DS41_ROPE_FUSE");
        const bool rope_fused_env = rf && *rf && std::string(rf) != "0" && std::string(rf) != "off" && std::string(rf) != "false" && std::string(rf) != "no";
        const char* frr = std::getenv("VJ_DS41_FUSE_ROPE_RING");
        const bool rope_ring_fused_env = frr && *frr && std::string(frr) != "0" && std::string(frr) != "off" &&
                                         std::string(frr) != "false" && std::string(frr) != "no";
        const bool fused = rope_fused_env || rope_ring_fused_env;
        std::printf("rope_tail dispatches (VJ_DS41_ROPE_FUSE=%s, FUSE_ROPE_RING=%s): single %u, multi %u, fused %u (plan %u / %u / %u)\n",
                    rope_fused_env ? "1" : "0", rope_ring_fused_env ? "1" : "0", n_rope, n_rope_multi,
                    n_rope_ring_fused, plan_rope, plan_rope_multi, plan_rope_ring_fused);
        if (rope_ring_fused_env) {
            CHECK(plan_rope == 0u && n_rope == 0u && plan_rope_multi == 0u && n_rope_multi == 0u);
            CHECK(plan_rope_ring_fused == plan_attn && n_rope_ring_fused == 3u * plan_rope_ring_fused);
        } else if (fused) {
            CHECK(plan_rope == 0u && n_rope == 0u);
            CHECK(plan_rope_multi == plan_attn && n_rope_multi == 3u * plan_rope_multi);  // one fused launch per layer
        } else {
            CHECK(plan_rope_multi == 0u && n_rope_multi == 0u && plan_rope_ring_fused == 0u && n_rope_ring_fused == 0u);
            CHECK(plan_rope >= 2u * plan_attn && plan_rope <= 5u * plan_attn && n_rope == 3u * plan_rope);
        }
    }
    CHECK(n_patch_csa >= 3u);                       // the ratio-2 source layer rotates / writes at pos + 1 - r
    // Sweep reset. Every byte a token can leave behind is poisoned before each of two generations; what the first submit sees must not
    // depend on it. The persistent CSA buffers are taken from the bound kernargs, not from seq_regions, so a forgotten one is caught.
    {
        auto& mock = be->state();
        std::vector<std::vector<std::pair<uint64_t, uint64_t>>> regions(st.size());
        for (size_t t = 0; t < st.size(); ++t) {
            const auto& rs = st[t];
            regions[t] = rs.seq_regions;
            CHECK(rs.values && rs.values_bytes && rs.premix0_va);
            regions[t].push_back({rs.values, rs.values_bytes});
            std::set<uint64_t> persistent;
            for (size_t i = 0; i < rs.standalone.size(); ++i) {
                const auto& args = (*rs.standalone_args)[i];
                if (rs.standalone[i].symbol == "vj_ds41_csa_attn") {
                    vjds41spec::MlaLatentArgs m{};
                    std::memcpy(&m, args.data(), sizeof m);
                    persistent.insert(m.win);
                    if (m.n_sel) { persistent.insert(m.cmp); persistent.insert(m.sel); }
                } else if (rs.standalone[i].symbol == "vj_ds41_pool") {
                    uint64_t pool = 0; std::memcpy(&pool, args.data() + 24, 8);
                    if (pool) persistent.insert(pool);
                }
            }
            for (const auto& pp : rs.pos_patches)
                if (pp.kind == 3) persistent.insert(pp.base);  // cmp / ikey rows advance from here
            for (uint64_t va : persistent)
                if (std::none_of(rs.seq_regions.begin(), rs.seq_regions.end(), [&](const auto& g) { return g.first == va; })) {
                    std::printf("FAIL rank %zu: persistent CSA buffer 0x%llx is not a sequence region\n", t, (unsigned long long)va); ++fails;
                }
            std::printf("rank %zu: %zu persistent CSA buffers, %zu sequence regions\n", t, persistent.size(), rs.seq_regions.size());
            CHECK(persistent.size() >= 6);  // 2 rings + cmp + ikey + pool + sel of the source layer
        }
        const auto poison = [&](uint8_t byte) {
            for (size_t t = 0; t < st.size(); ++t)
                for (const auto& [va, bytes] : regions[t]) {  // one mock entry per region: a stale sub-entry would hide a missing write
                    auto& mem = mock[t].mem;
                    mem.erase(mem.lower_bound(va), mem.lower_bound(va + bytes));
                    mem[va].assign(bytes, byte);
                }
        };
        std::vector<std::vector<uint8_t>> image;
        bool armed = false;  // one snapshot per sweep, taken at the first rank's submit
        be->on_submit = [&] {
            if (!armed) return;
            armed = false;
            for (size_t t = 0; t < st.size(); ++t) {
                float pm[4] = {};
                CHECK(be->read(uint32_t(t), st[t].premix0_va, pm, sizeof pm));
                if (!(pm[0] == 1.0f && pm[1] == 0.0f && pm[2] == 0.0f && pm[3] == 0.0f)) {
                    std::printf("FAIL rank %zu: $premix0 is [%g %g %g %g] at the first token\n", t, pm[0], pm[1], pm[2], pm[3]); ++fails;
                }
                std::vector<uint8_t> all;
                for (const auto& [va, bytes] : regions[t]) {
                    std::vector<uint8_t> b(bytes);
                    CHECK(be->read(uint32_t(t), va, b.data(), b.size()));
                    all.insert(all.end(), b.begin(), b.end());
                }
                image.push_back(std::move(all));
            }
        };
        serve::GenerateRequest rq;
        rq.prompt = "x"; rq.raw_prompt = true; rq.max_tokens = 2;
        for (uint8_t byte : {uint8_t(0xA5), uint8_t(0x5A)}) {
            poison(byte);
            armed = true;
            const auto res = engine->generate(rq, [](std::string_view) { return serve::SinkResult(true); });
            if (res.finish == serve::FinishReason::Error) { std::printf("FAIL sweep: %s\n", res.error.c_str()); ++fails; }
        }
        be->on_submit = nullptr;
        CHECK(image.size() == 2 * st.size());
        for (size_t t = 0; image.size() == 2 * st.size() && t < st.size(); ++t) CHECK(image[t] == image[st.size() + t]);
        std::printf("sweep reset: %zu snapshots, engine resets %llu\n", image.size(), (unsigned long long)engine->sequence_resets());
    }
    if (fails) { std::printf("test_ds41_engine_bind: %d FAILED\n", fails); return 1; }
    std::printf("test_ds41_engine_bind: PASS\n");
    return 0;
}
