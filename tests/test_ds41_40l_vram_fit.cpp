// SPDX-License-Identifier: AGPL-3.0-only
// Offline 40-layer VRAM-budget proof (no device, no gpuq, no weight upload). It runs VmEngine::create -> setup_replica on the
// host-memory MockBackend with upload_weights = false, so the exact per-rank weight allocation (shard split, tiers, kAlign
// padding, hot cluster), the value arena, the AllReduce buffers and the CSA window / pool state are carved out of an arena of
// the production size, but nothing is read from the pack payload. The pack comes from argv[1] / VJ_DS41_PACK (no path is built in).
//   usage: test_ds41_40l_vram_fit [pack_dir] [arena_gib] [ctx]  (arena: VJ_FIT_ARENA_GIB, default 30.2 = the certified ceiling, never 30.8; the stock KFD arena is 30.5; ctx: VJ_FIT_CTX, 256)
//   VJ_FIT_M12=1 checks the promoted 12-row verifier against a 30.2 GiB ceiling (arena defaults to 30.5 GiB unless explicitly set).
//   VJ_FIT_DSPARK=1 adds the 3 DSpark (MTP) blocks to the sized executor (their still-unwired interpreter launches are
//   filtered from the plan; the weight and layer-state allocation is exact). VJ_FIT_MATRIX=1 prints the ctx x DSPARK budget
//   table in a roomy arena instead of running the single-config PASS proof (VJ_FIT_CTXS="512,2048" selects the columns).
//   VJ_FIT_B2=1 prints/proves the B2 combined budget ({fp32,MXFP4} ikey x {Q3,Q2 g64} DSpark experts, full DSpark plan).
//   VJ_FIT_IKEY=1 proves the opt-in MXFP4 indexer keys (VJ_DS41_IKEY_MXFP4): fp32 vs MXFP4 ikey at ctx 1M (VJ_FIT_CTX),
//   VEGAJET_DS41_VERIFY=VJ_FIT_VERIFY (default 6), promoted defaults; exact per-rank arena delta == ikey region delta, <= 30.2 GiB.
// It measures the pack twice: wo_a as the legacy bf16 image (VJ_DS41_WOA_FP8=0, a reproduction of the overflow, in an arena big
// enough to hold it) and as native FP8 + UE8M0 (the default). PASS needs the native-FP8 run to fit every rank in the arena
// with VJ_FIT_MIN_FREE_MIB (default 200) to spare, and the bf16 run to overflow the stock 30.5 GiB arena (the failed attach).
// The default test arena is 30.2 GiB (the certified per-rank ceiling; live runs must not attach with 30.8); the verdict against the
// stock 30.5 GiB arena is printed, not asserted.
// Skips (77) when the pack is absent.
#include "core/ds41_bringup.hpp"
#include "core/ds41_defaults.hpp"
#include "ops/kernels/vj_ds41_verify_sol_v2.hpp"
#include "core/vm_engine.hpp"
#include "core/vm_weight_upload.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

using namespace vegajet;
namespace ve = vegajet::vmengine;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {
constexpr double kGiB = 1073741824.0;

struct RankUse { double weights = 0, values = 0, other = 0, used = 0, cap = 0, woa = 0, mtp = 0, alias_saved = 0;
                 uint64_t scratch_alias_saved_bytes = 0, used_bytes = 0, verify_scratch = 0;
                 uint32_t verify_rows = 0, prefill_rows = 0;
                 uint64_t mtp_extra_bytes = 0;
                 uint64_t gate_bytes = 0, batch_bytes = 0;
                 uint64_t kv_bytes[4] = {0, 0, 0, 0};  // prefix12g::RegionKind window / cmp / ikey / pool
                 uint32_t ikey_regions = 0, ikey_stride = 0;
                 uint64_t ikey_rows = 0;
                 uint64_t weight_bytes = 0, mtp_routed_bytes = 0, backbone_routed_bytes = 0, blk2_routed_bytes = 0;
                 uint32_t mtp_routed_tensors = 0;
                 bool weight_bytes_eq(const RankUse& o) const { return weights == o.weights && values == o.values; }
                 std::map<std::string, double> groups, mtp_groups; };
struct Measure { bool created = false; std::string why; std::vector<RankUse> rank; };

// Sizing backend that also answers computes()/supports_batch_dispatch() true, so setup_replica takes the
// batched prefill/verify allocation paths (still no kernel execution, no weight upload, no device).
struct SizeBatchBackend : ve::MockBackend {
    using MockBackend::MockBackend;
    bool computes() const override { return true; }
    bool supports_batch_dispatch() const override { return true; }
    uint32_t compute_units(uint32_t) const override { return 60; }
    // KFD provides these banks outside the arena. No CPU access is made to them.
    bool peer_buffers(uint32_t rank, uint64_t rx_bytes, uint64_t, uint64_t* rx, uint64_t* flag) override {
        *rx = 0x400000000000ull + (uint64_t(rank) << 32);
        *flag = *rx + rx_bytes;
        return true;
    }
};

Measure measure(const std::string& pack, bool woa_fp8, uint64_t arena_bytes, uint32_t tp, uint32_t ctx, bool dspark = false,
                bool compute = false) {
    Measure m;
    ::setenv("VJ_DS41_WOA_FP8", woa_fp8 ? "1" : "0", 1);
    // VJ_DS41_WOA_TP3 and VJ_DS41_SHARD_ATTN_TP3 need the native-FP8 / sharded attention geometry: the legacy bf16
    // reproduction leg always runs the replicated baseline. Save/restore per call so the sharded and baseline legs can
    // be measured side by side in one process.
    const auto save_env = [](const char* k) {
        const char* v = std::getenv(k);
        return std::pair<bool, std::string>{v != nullptr, v ? std::string(v) : std::string()};
    };
    const auto restore_env = [](const char* k, const std::pair<bool, std::string>& s) {
        if (s.first) ::setenv(k, s.second.c_str(), 1);
        else ::unsetenv(k);
    };
    const auto tp3_saved = save_env("VJ_DS41_WOA_TP3");
    const auto shard_saved = save_env("VJ_DS41_SHARD_ATTN_TP3");
    if (!woa_fp8) {
        ::unsetenv("VJ_DS41_WOA_TP3");
        ::unsetenv("VJ_DS41_SHARD_ATTN_TP3");
    }
    ::setenv("VJ_DS41_DSPARK", dspark ? "1" : "0", 1);
    bringup::Options bo;
    bo.tp = tp;
    bo.layers = "all";
    bo.mtp = dspark ? "all" : "none";
    bo.sizing_only = dspark;  // the 40L pack's pruned MTP bank is non-contiguous; sized here, never uploaded/run
    struct EnvRestore {
        const char* k; std::pair<bool, std::string> s;
        ~EnvRestore() { if (s.first) ::setenv(k, s.second.c_str(), 1); else ::unsetenv(k); }
    } tp3_guard{"VJ_DS41_WOA_TP3", tp3_saved}, shard_guard{"VJ_DS41_SHARD_ATTN_TP3", shard_saved};
    bringup::Result r;
    std::string err;
    if (!bringup::open_and_plan(pack, bo, &r, &err) || !r.ok()) { m.why = "open_and_plan: " + err; return m; }
    std::vector<bringup::SourceTensor> overrides;
    if (!bringup::resolve_source_overrides(r, &overrides, &err)) { m.why = "resolve_source_overrides: " + err; return m; }
    auto ex = bringup::build_executor(r, overrides, &err);
    if (!ex) { m.why = "build_executor: " + err; return m; }
    std::shared_ptr<ve::MockBackend> be;
    if (compute) be = std::make_shared<SizeBatchBackend>(tp, arena_bytes, [](const std::vector<int32_t>&) { return 0; });
    else be = std::make_shared<ve::MockBackend>(tp, arena_bytes, [](const std::vector<int32_t>&) { return 0; });
    ve::Options vo;
    vo.tp = tp; vo.dp = 1; vo.ctx = ctx; vo.max_batch_slots = 1;
    vo.upload_weights = false;  // sizes only: the allocation math of setup_replica, not the 88 GB upload
    vmplan::TokenPlan sized_plan = r.plan;
    // VJ_FIT_KEEP_MTP=1 keeps the DSpark launches in the sized plan (needed for plan-attr-driven weight formats such as
    // VJ_DS41_DSPARK_Q2_EXPERTS=1, whose Q3 -> Q2 selection reads the dspark_q2_experts attr off the mtp launches).
    const char* keep_mtp = std::getenv("VJ_FIT_KEEP_MTP");
    if (dspark && !(keep_mtp && std::string(keep_mtp) == "1"))  // MTP interpreter launches are not wired yet; weight + layer-state allocation is unchanged by the filter
        sized_plan.launches.erase(std::remove_if(sized_plan.launches.begin(), sized_plan.launches.end(),
            [](const vmplan::Launch& l) { return l.tag.rfind("mtp_", 0) == 0 || l.layer >= 40; }), sized_plan.launches.end());
    vo.plan_override = std::make_shared<const vmplan::TokenPlan>(sized_plan);
    vo.tokenize = [](const serve::GenerateRequest&) { return std::vector<int32_t>{1, 2, 3}; };
    vo.detokenize = [](int32_t) { return std::string(); };
    auto engine = ve::VmEngine::create(*ex, be, vo, &m.why);
    if (!engine) return m;
    m.created = true;
    const auto& st = engine->replicas()[0]->st;
    for (uint32_t t = 0; t < st.size(); ++t) {
        RankUse u;
        u.weights = double(st[t].weight_bytes) / kGiB;
        u.values = double(st[t].values_bytes) / kGiB;
        u.used_bytes = be->arena(t).used();
        u.used = double(u.used_bytes) / kGiB;
        u.verify_rows = st[t].ds41_verify ? st[t].hybrid_verify_rows : 0;
        u.prefill_rows = st[t].ds41_prefill ? st[t].ds41_prefill_max_M : 0;
        u.verify_scratch = st[t].ds41_verify_v3_scratch_bytes;
        u.batch_bytes = st[t].batch_M * std::max(st[t].values_bytes, st[t].ds41_verify_layout.bytes_per_token);
        if (u.verify_rows == 12) {
            CHECK(st[t].scratch_alias && st[t].batch_M >= 12);
            CHECK(st[t].ds41_verify_boundary_rx && st[t].ds41_verify_split_scratch);
            CHECK(st[t].ds41_verify_onepass_count && st[t].ds41_verify_arrivals);
            CHECK(st[t].ds41_verify_v3_scratch && st[t].ds41_head_batch_activation);
        }
        u.cap = double(be->arena(t).capacity()) / kGiB;
        u.scratch_alias_saved_bytes = st[t].scratch_alias_saved_bytes;
        u.alias_saved = double(st[t].scratch_alias_saved_bytes) / kGiB;
        u.other = u.used - u.weights - u.values;
        for (const auto& reg : st[t].prefix_kv_regions) {
            if (reg.kind < 4) u.kv_bytes[reg.kind] += reg.bytes;
            if (reg.kind == 2) {
                ++u.ikey_regions;
                u.ikey_stride = reg.row_stride;
                u.ikey_rows += reg.row_stride ? reg.bytes / reg.row_stride : 0;
            }
        }
        for (const auto& w : st[t].weights) {
            if (w.name.size() > 15 && w.name.compare(w.name.size() - 15, 15, "attn_o_a.weight") == 0) u.woa += double(w.bytes) / kGiB;
            const auto has = [&](const char* s) { return w.name.find(s) != std::string::npos; };
            const char* g = has("_exps") ? "routed experts" : has("attn_o_a") ? "wo_a" : (has("attn_q_b") || has("attn_output") || has("attn_o_b")) ? "wq_b+wo_b"
                            : has("shexp") ? "shared experts" : has("engram") ? "engram" : (w.name == "output.weight" || w.name == "token_embd.weight") ? "head/embd"
                            : (has("attn_q_a") || has("attn_kv") || has("attn_k.") || has("attn_wkv")) ? "wq_a+wkv" : has("hc_") ? "hc" : "other";
            u.groups[g] += double(w.bytes) / kGiB;
            u.weight_bytes += w.bytes;
            if (w.layer >= 0 && w.layer < 40 && w.name == "blk." + std::to_string(w.layer) + ".ffn_gate_inp.weight")
                u.gate_bytes += w.bytes;
            if (has("_exps")) {
                if (w.layer >= 40) {
                    u.mtp_routed_bytes += w.bytes;
                    ++u.mtp_routed_tensors;
                    // Sizing skips the uploader. Inspect its actual copy request, not just arena.used().
                    if (w.row_il_extra) u.mtp_extra_bytes += w.bytes;
                }
                else u.backbone_routed_bytes += w.bytes;
                if (w.layer == 2) u.blk2_routed_bytes += w.bytes;
            }
            if (w.layer >= 40) { u.mtp += double(w.bytes) / kGiB; u.mtp_groups[g] += double(w.bytes) / kGiB; }
        }
        m.rank.push_back(u);
    }
    return m;
}

void print(const char* tag, const Measure& m) {
    std::printf("[%s] %s%s\n", tag, m.created ? "arena carved" : "FAILED: ", m.created ? "" : m.why.c_str());
    for (size_t t = 0; t < m.rank.size(); ++t) {
        const RankUse& u = m.rank[t];
        std::printf("[%s] rank %zu: weights %.3f GiB (wo_a %.3f) + value arena %.3f GiB + KV/state/workspace %.3f GiB = %.3f GiB used of %.3f GiB arena, free %.1f MiB\n",
                    tag, t, u.weights, u.woa, u.values, u.other, u.used, u.cap, (u.cap - u.used) * 1024.0);
        if (t == 0) {
            std::printf("[%s] rank 0 groups (GiB):", tag); for (const auto& g : u.groups) std::printf(" %s %.3f;", g.first.c_str(), g.second); std::printf("\n");
            if (u.mtp > 0.0) {
                std::printf("[%s] rank 0 MTP groups (GiB, %.3f total):", tag, u.mtp);
                for (const auto& g : u.mtp_groups) std::printf(" %s %.3f;", g.first.c_str(), g.second);
                std::printf("\n");
            }
        }
    }
}
}  // namespace

// VJ_DS41_SHARD_ATTN_TP3=1 regression on the 40L Recipe D geometry (sizes only + host image geometry; no device):
//   * blk.2.indexer.attn_q_b.weight is NOT mis-classified as the main attention blk.2.attn_q_b.weight: every rank keeps
//     all 4096 x 1280 indexer rows ([0, 4096)) and the exact image_experts geometry succeeds (no "unsupported expert row
//     geometry" at upload);
//   * main blk.2.attn_q_b.weight (32768 x 1280) has the uneven 64-head TP=3 split 22/21/21 -> rows 11264/10752/10752
//     at row0 0/11264/22016, and every rank's slice builds cleanly in WeightStreamer::image_experts.
bool shard_attn_geometry(const std::string& pack) {
    const int before = fails;
    struct Saved { const char* k; std::string v; bool set; };
    const char* keys[] = {"VJ_DS41_SHARD_ATTN_TP3", "VJ_DS41_WOA_TP3", "VJ_DS41_TRUNK_GEMV", "VJ_DS41_WOA_FP8",
                          "VJ_DS41_DSPARK"};
    std::vector<Saved> saved;
    for (const char* k : keys) {
        const char* v = std::getenv(k);
        saved.push_back({k, v ? v : "", v != nullptr});
    }
    struct Restore {
        std::vector<Saved> s;
        ~Restore() { for (const auto& x : s) { if (x.set) ::setenv(x.k, x.v.c_str(), 1); else ::unsetenv(x.k); } }
    } restore{saved};
    ::setenv("VJ_DS41_SHARD_ATTN_TP3", "1", 1);
    ::setenv("VJ_DS41_WOA_TP3", "1", 1);
    ::setenv("VJ_DS41_TRUNK_GEMV", "0", 1);  // sizing-only engine has no uploaded trunk image to bind
    ::setenv("VJ_DS41_WOA_FP8", "1", 1);
    ::setenv("VJ_DS41_DSPARK", "0", 1);

    bringup::Options bo;
    bo.tp = 3; bo.layers = "all"; bo.mtp = "none";
    bringup::Result r;
    std::string err;
    if (!bringup::open_and_plan(pack, bo, &r, &err) || !r.ok()) {
        std::printf("FAIL shard geometry: open_and_plan: %s\n", err.c_str());
        ++fails;
        return false;
    }
    std::vector<bringup::SourceTensor> overrides;
    if (!bringup::resolve_source_overrides(r, &overrides, &err)) {
        std::printf("FAIL shard geometry: resolve_source_overrides: %s\n", err.c_str());
        ++fails;
        return false;
    }
    auto ex = bringup::build_executor(r, overrides, &err);
    if (!ex) { std::printf("FAIL shard geometry: build_executor: %s\n", err.c_str()); ++fails; return false; }
    const uint32_t tp = 3;
    auto be = std::make_shared<ve::MockBackend>(tp, 36ull << 30, [](const std::vector<int32_t>&) { return 0; });
    ve::Options vo;
    vo.tp = tp; vo.dp = 1; vo.ctx = 256; vo.max_batch_slots = 1;
    vo.upload_weights = false;  // geometry proof only: no 88 GiB upload
    vo.plan_override = std::make_shared<const vmplan::TokenPlan>(r.plan);
    vo.tokenize = [](const serve::GenerateRequest&) { return std::vector<int32_t>{1, 2, 3}; };
    vo.detokenize = [](int32_t) { return std::string(); };
    std::string why;
    auto engine = ve::VmEngine::create(*ex, be, vo, &why);
    if (!engine) { std::printf("FAIL shard geometry: VmEngine::create: %s\n", why.c_str()); ++fails; return false; }
    const auto& st = engine->replicas()[0]->st;
    CHECK(st.size() == tp);

    struct Expect {
        const char* name;
        uint64_t per;  // rows per expert slab (the tensor's output rows)
        uint64_t cols;
        uint64_t row0[3], rows[3], sum_rows;
    };
    const Expect wants[] = {
        // indexer: replicated whole on all 3 ranks (3 x 4096 rows); main attn_q_b: 22/21/21 heads sum to 32768 rows.
        {"blk.2.indexer.attn_q_b.weight", 4096, 1280, {0, 0, 0}, {4096, 4096, 4096}, 3ull * 4096},
        {"blk.2.attn_q_b.weight", 32768, 1280, {0, 22ull * 512, 43ull * 512}, {22ull * 512, 21ull * 512, 21ull * 512}, 32768},
    };
    vmengine::WeightStreamer ws;
    CHECK(ws.open(pack, &err) && ws.pack_mode());
    for (const Expect& w : wants) {
        uint64_t total = 0;
        for (uint32_t t = 0; t < tp; ++t) {
            const ve::WeightRec* rec = nullptr;
            for (const auto& wr : st[t].weights)
                if (wr.name == w.name) { rec = &wr; break; }
            CHECK(rec != nullptr);
            if (!rec) continue;
            if (rec->rows != w.rows[t] || rec->row0 != w.row0[t] || rec->full_cols != w.cols)
                std::printf("shard geometry mismatch %s rank %u: rows %llu row0 %llu cols %llu experts %u (want rows %llu row0 %llu cols %llu)\n",
                            w.name, t, (unsigned long long)rec->rows, (unsigned long long)rec->row0,
                            (unsigned long long)rec->full_cols, rec->experts,
                            (unsigned long long)w.rows[t], (unsigned long long)w.row0[t], (unsigned long long)w.cols);
            CHECK(rec->rows == w.rows[t] && rec->row0 == w.row0[t] && rec->full_cols == w.cols);
            CHECK(rec->experts == 1);
            CHECK(rec->row0 + rec->rows <= w.per);  // the geometry image_experts requires: r1 <= per
            total += rec->rows;
            // Exercise the exact host image builder with this rank's split; pre-fix the indexer received the main
            // attn_q_b head rows (11264 > per 2048) and failed with "unsupported expert row geometry".
            quant::NativeFormat fmt = ex->formats().dense, pf;
            if (ws.pack_mode() && ws.pack_converted(w.name) && ws.pack_format(w.name, &pf)) fmt = pf;
            vmengine::TensorImage img;
            std::string iw;
            const bool ok = ws.image_experts(w.name, fmt, rec->experts, w.per, rec->row0, rec->row0 + rec->rows,
                                             &img, &iw, 0);
            if (!ok) std::printf("FAIL shard geometry: %s rank %u image_experts: %s\n", w.name, t, iw.c_str());
            CHECK(ok);
            CHECK(!img.bytes.empty());
        }
        CHECK(total == w.sum_rows);
    }
    CHECK(fails == before);
    return fails == before;
}

// VJ_DS41_SCRATCH_ALIAS=1 verification: exact per-rank VRAM peak across M=4, M=6 and ctx=512..2048 on
// the 40L Recipe D + DSpark sizing plan. Each row sizes the compute-capable batched path twice (alias off / on)
// and proves the alias never grows the peak and actually removes bytes on every rank.
bool scratch_matrix(const std::string& pack) {
    const uint32_t tp = 3;
    const uint64_t cap = 34ull << 30;  // roomy sizing arena: report exact used bytes, not an overflow
    struct Saved { const char* k; std::string v; bool set; };
    const char* keys[] = {"VJ_DS41_SCRATCH_ALIAS", "VJ_DS41_DSPARK", "VJ_DS41_FAST_PREFILL", "VJ_DS41_PREFILL_M",
                          "VEGAJET_DS41_VERIFY", "VJ_DS41_CSA_SPLITKV", "VJ_DS41_K7_MOE", "VJ_DS41_WOA_TP3",
                          "VJ_DS41_HC_FUSED"};
    std::vector<Saved> saved;
    for (const char* k : keys) {
        const char* v = std::getenv(k);
        saved.push_back({k, v ? v : "", v != nullptr});
    }
    auto restore = [&]() {
        for (const auto& s : saved) {
            if (s.set) ::setenv(s.k, s.v.c_str(), 1);
            else ::unsetenv(s.k);
        }
    };
    ::setenv("VJ_DS41_DSPARK", "1", 1);
    ::setenv("VJ_DS41_CSA_SPLITKV", "1", 1);
    ::setenv("VJ_DS41_K7_MOE", "1", 1);
    ::setenv("VJ_DS41_HC_FUSED", "1", 1);
    bool ok = true;
    for (uint32_t ctx : {512u, 1024u, 2048u}) {
        for (uint32_t M : {4u, 6u}) {
            for (int verify = 1; verify >= 0; --verify) {
                ::setenv("VJ_DS41_FAST_PREFILL", "1", 1);
                if (verify) {
                    ::setenv("VJ_DS41_WOA_TP3", "1", 1);
                    char b[16]; std::snprintf(b, sizeof b, "%u", M);
                    ::setenv("VEGAJET_DS41_VERIFY", b, 1);
                    ::unsetenv("VJ_DS41_PREFILL_M");
                } else {
                    ::setenv("VJ_DS41_WOA_TP3", "1", 1);
                    ::unsetenv("VEGAJET_DS41_VERIFY");
                    char b[16]; std::snprintf(b, sizeof b, "%u", M);
                    ::setenv("VJ_DS41_PREFILL_M", b, 1);
                }
                ::unsetenv("VJ_DS41_SCRATCH_ALIAS");
                const Measure off = measure(pack, true, cap, tp, ctx, true, true);
                ::setenv("VJ_DS41_SCRATCH_ALIAS", "1", 1);
                const Measure on = measure(pack, true, cap, tp, ctx, true, true);
                if (!off.created || !on.created) {
                    std::printf("FIT scratch %s M=%u ctx=%u FAILED: off=%s on=%s\n", verify ? "verify" : "prefill", M, ctx,
                                off.created ? "ok" : off.why.c_str(), on.created ? "ok" : on.why.c_str());
                    ok = false;
                    continue;
                }
                double worst_off = 0, worst_on = 0, saved_mib = 0;
                for (size_t t = 0; t < off.rank.size(); ++t) {
                    worst_off = std::max(worst_off, off.rank[t].used);
                    worst_on = std::max(worst_on, on.rank[t].used);
                    saved_mib = std::max(saved_mib, on.rank[t].alias_saved * 1024.0);
                    if (on.rank[t].used > off.rank[t].used + 1e-9) {
                        std::printf("FAIL scratch %s M=%u ctx=%u rank %zu grew: %.6f -> %.6f GiB\n",
                                    verify ? "verify" : "prefill", M, ctx, t, off.rank[t].used, on.rank[t].used);
                        ++fails;
                    }
                    if (on.rank[t].scratch_alias_saved_bytes == 0) {
                        std::printf("FAIL scratch %s M=%u ctx=%u rank %zu reports zero alias saving\n",
                                    verify ? "verify" : "prefill", M, ctx, t);
                        ++fails;
                    }
                }
                std::printf("FIT scratch %s M=%u ctx=%u peak_off=%.6f peak_on=%.6f saved=%.3f MiB/rank",
                            verify ? "verify" : "prefill", M, ctx, worst_off, worst_on, saved_mib);
                for (size_t t = 0; t < on.rank.size(); ++t)
                    std::printf(" r%zu=%.6f", t, on.rank[t].used);
                std::printf("\n");
                if (worst_on > worst_off + 1e-9 || saved_mib <= 0.0) ok = false;
            }
        }
    }
    restore();
    return ok;
}

int main(int argc, char** argv) {
    const char* env = std::getenv("VJ_DS41_PACK");
    const std::string pack = argc > 1 && argv[1][0] ? argv[1] : (env ? env : "");
    if (pack.empty() || !bringup::is_pack_dir(pack)) {
        std::printf("test_ds41_40l_vram_fit: pack '%s' absent, skipped\n", pack.c_str());
        return 77;
    }
    double arena_gib = 30.2;  // certified ceiling (<= 30.2 GiB per rank); 30.8 is never a default
    if (argc > 2 && argv[2][0]) arena_gib = std::atof(argv[2]);
    else if (const char* a = std::getenv("VJ_FIT_ARENA_GIB")) arena_gib = std::atof(a);
    double min_free_mib = 200.0;
    if (const char* f = std::getenv("VJ_FIT_MIN_FREE_MIB")) min_free_mib = std::atof(f);
    uint32_t ctx = 256;
    if (argc > 3 && argv[3][0]) ctx = static_cast<uint32_t>(std::atoi(argv[3]));
    else if (const char* c = std::getenv("VJ_FIT_CTX")) ctx = static_cast<uint32_t>(std::atoi(c));
    const uint32_t tp = 3;
    const uint64_t cap = static_cast<uint64_t>(arena_gib * kGiB);
    bool dspark = false;
    if (const char* d = std::getenv("VJ_FIT_DSPARK")) dspark = d[0] != '\0' && std::string(d) != "0";
    if (std::getenv("VJ_FIT_CONE_1M")) {
        for (auto k : {"VJ_FIT_KEEP_MTP", "VJ_DS41_DSPARK", "VJ_DS41_IKEY_MXFP4", "VEGAJET_GENESIS_BF16_ROUTER",
                       "VJ_DS41_COMPACT_VERIFY_ARENA", "VJ_DS41_TIGHT_ROUTER", "VJ_DS41_FAST_PREFILL", "VJ_DS41_PREFILL_CED_CONE"})
            ::setenv(k, "1", 1);
        ::setenv("VEGAJET_DS41_VERIFY", "12", 1);
        ::setenv("VEGAJET_PREFIX_CACHE_SPILL", "0", 1);
        ::setenv("VJ_DS41_DSPARK_Q2_EXPERTS", "0", 1);
        vegajet::apply_ds41_promoted_defaults();
        constexpr uint64_t ceiling = uint64_t(30.2 * kGiB);
        auto m = measure(pack, true, ceiling, tp, 1u << 20, true, true);
        print("cone-1M", m);
        CHECK(m.created && m.rank.size() == tp);
        for (const auto& u : m.rank) {
            std::printf("cone-1M verify=%u prefill=%u MTP=%llu extra=%llu used=%llu\n", u.verify_rows, u.prefill_rows,
                        (unsigned long long)u.mtp_routed_bytes, (unsigned long long)u.mtp_extra_bytes, (unsigned long long)u.used_bytes);
            CHECK(u.verify_rows == 12 && u.prefill_rows >= 2);
            CHECK(u.mtp_routed_tensors == 9 && u.mtp_routed_bytes && !u.mtp_extra_bytes);
            CHECK(u.used_bytes <= ceiling);
        }
        return fails ? 1 : 0;
    }
    // VJ_FIT_COMPACT=1: full Q3 DSpark, promoted verify, MXFP4 keys. A roomy mock measures
    // deltas, not admission. Never credit a narrower verifier or a changed expert/KV bank.
    if (const char* c = std::getenv("VJ_FIT_COMPACT"); c && std::string(c) == "1") {
        const char* vm = std::getenv("VJ_FIT_VERIFY");
        const unsigned rows = vm ? unsigned(std::atoi(vm)) : 6u;
        ::setenv("VEGAJET_DS41_VERIFY", std::to_string(rows).c_str(), 1);
        for (auto k : {"VJ_FIT_KEEP_MTP", "VJ_DS41_DSPARK", "VJ_DS41_IKEY_MXFP4", "VEGAJET_GENESIS_BF16_ROUTER"})
            ::setenv(k, "1", 1);
        ::setenv("VJ_DS41_DSPARK_Q2_EXPERTS", "0", 1);
        vegajet::apply_ds41_promoted_defaults();
        Measure base;
        for (unsigned flags = 0; flags < 4; ++flags) {
            ::setenv("VJ_DS41_COMPACT_VERIFY_ARENA", flags & 1 ? "1" : "0", 1);
            ::setenv("VJ_DS41_TIGHT_ROUTER", flags & 2 ? "1" : "0", 1);
            auto m = measure(pack, true, 36ull << 30, tp, ctx, true, true);
            if (!m.created || m.rank.size() != tp) { std::printf("FAIL compact: %s\n", m.why.c_str()); return 1; }
            if (!flags) base = m;
            for (unsigned t = 0; t < tp; ++t) {
                const auto& a = base.rank[t]; const auto& b = m.rank[t];
                CHECK(b.verify_rows == rows && b.ikey_stride == 68 && b.mtp_routed_tensors == 9);
                CHECK(b.mtp_routed_bytes == a.mtp_routed_bytes && b.backbone_routed_bytes == a.backbone_routed_bytes);
                CHECK(b.values == a.values && b.verify_scratch == a.verify_scratch);
                for (int i = 0; i < 4; ++i) CHECK(a.kv_bytes[i] == b.kv_bytes[i]);
                CHECK(b.gate_bytes && a.gate_bytes == b.gate_bytes * (flags & 2 ? 2 : 1));
                CHECK(a.weight_bytes - a.gate_bytes == b.weight_bytes - b.gate_bytes);
                CHECK(flags & 1 ? b.batch_bytes < a.batch_bytes : b.batch_bytes == a.batch_bytes);
                const auto saved = (long long)a.used_bytes - (long long)b.used_bytes;
                const auto payload = (long long)(a.gate_bytes - b.gate_bytes + a.batch_bytes - b.batch_bytes);
                CHECK(!flags || saved > 0);
                CHECK(std::llabs(saved - payload) < 1024 * 1024); // tier placement/alignment
                std::printf("compact flags=%u ctx=%u M=%u rank=%u used=%llu gate=%llu batch=%llu saved=%lld padding_delta=%lld\n",
                    flags, ctx, b.verify_rows, t, (unsigned long long)b.used_bytes, (unsigned long long)b.gate_bytes,
                    (unsigned long long)b.batch_bytes, saved, saved - payload);
            }
        }
        std::puts(fails ? "test_ds41_40l_vram_fit COMPACT FAIL" : "test_ds41_40l_vram_fit COMPACT PASS");
        return fails ? 1 : 0;
    }
    // Metadata-only M12 proof. Never count a silently disabled verifier as a fit.
    if (const char* burst = std::getenv("VJ_FIT_M12"); burst && std::string(burst) == "1") {
        for (auto k : {"VJ_DS41_SCRATCH_ALIAS", "VJ_DS41_CSA_SPLITKV", "VJ_DS41_K7_MOE", "VJ_DS41_WOA_TP3",
                       "VJ_DS41_SHARD_ATTN_TP3", "VJ_DS41_HC_FUSED", "VJ_DS41_VERIFY_SOL_V2", "VJ_DS41_VERIFY_GU_COMPACT",
                       "VJ_DS41_VERIFY_BATCH_ATTN", "VJ_DS41_VERIFY_BATCH_ATTN_LONG", "VJ_DS41_VERIFY_HEAD_BATCH"})
            ::setenv(k, "1", 1);
        ::setenv("VEGAJET_DS41_VERIFY", "12", 1);
        vegajet::apply_ds41_promoted_defaults();
        const bool explicit_cap = (argc > 2 && argv[2][0]) || std::getenv("VJ_FIT_ARENA_GIB");
        const uint64_t m12_cap = explicit_cap ? cap : uint64_t(30.5 * kGiB);
        std::printf("M12 arena_bytes=%llu dspark=%d\n", (unsigned long long)m12_cap, int(dspark));
        auto m = measure(pack, true, m12_cap, tp, ctx, dspark, true);
        print("M12", m);
        CHECK(m.created && m.rank.size() == tp);
        for (unsigned r = 0; r < m.rank.size(); ++r) {
            auto& u = m.rank[r];
            std::printf("M12 ctx=%u rank=%u rows=%u used=%llu B scratch=%llu B alias_saved=%llu B\n", ctx, r, u.verify_rows,
                        (unsigned long long)u.used_bytes, (unsigned long long)u.verify_scratch,
                        (unsigned long long)u.scratch_alias_saved_bytes);
            // The default M=12 suffix arena must fit the certified 30.2 GiB ceiling at every ctx. It is
            // auto-capped to the largest width whose workspace + 128 MiB headroom fits at large contexts
            // (ctx=64K keeps M=12; ctx=1M caps to M>=2 rather than overflowing or disarming verify).
            CHECK(u.verify_rows >= 2 && u.verify_rows <= 12);
            if (ctx <= 65536) CHECK(u.verify_rows == 12);
            CHECK(u.verify_scratch >= vjsol::down_bytes(u.verify_rows));
            CHECK(u.used <= 30.2);
        }
        return fails ? 1 : 0;
    }
    // VJ_FIT_IKEY=1: Stage 3 B2 proof of the opt-in MXFP4 indexer keys (VJ_DS41_IKEY_MXFP4=1). Promoted production
    // defaults, VEGAJET_DS41_VERIFY=<VJ_FIT_VERIFY, default 6>, ctx (default 1M), DSpark per VJ_FIT_DSPARK: create the
    // engine twice (fp32 ikey vs MXFP4 ikey) in a roomy arena and report the exact per-rank arena delta. PASS needs the
    // arena delta to equal the ikey region delta byte-for-byte, the MXFP4 row stride to be 68 B (idx_dim 128), every
    // other KV region unchanged, and the MXFP4 run to fit the certified 30.2 GiB ceiling.
    if (const char* ik = std::getenv("VJ_FIT_IKEY"); ik && std::string(ik) == "1") {
        const char* vm = std::getenv("VJ_FIT_VERIFY");
        ::setenv("VEGAJET_DS41_VERIFY", vm && *vm ? vm : "6", 1);
        vegajet::apply_ds41_promoted_defaults();
        const uint32_t ictx = (argc > 3 && argv[3][0]) || std::getenv("VJ_FIT_CTX") ? ctx : 1048576u;
        const uint64_t roomy = uint64_t(36.0 * kGiB);
        ::setenv("VJ_DS41_IKEY_MXFP4", "0", 1);
        const Measure off = measure(pack, true, roomy, tp, ictx, dspark, true);
        ::setenv("VJ_DS41_IKEY_MXFP4", "1", 1);
        const Measure on = measure(pack, true, roomy, tp, ictx, dspark, true);
        ::unsetenv("VJ_DS41_IKEY_MXFP4");
        if (!off.created) std::printf("FAIL ikey off: %s\n", off.why.c_str());
        if (!on.created) std::printf("FAIL ikey on: %s\n", on.why.c_str());
        CHECK(off.created && on.created && off.rank.size() == tp && on.rank.size() == tp);
        if (off.created && on.created && off.rank.size() == on.rank.size()) {
            for (size_t t = 0; t < on.rank.size(); ++t) {
                const RankUse& a = off.rank[t];
                const RankUse& b = on.rank[t];
                const long long saved = (long long)a.used_bytes - (long long)b.used_bytes;
                const long long ikey_saved = (long long)a.kv_bytes[2] - (long long)b.kv_bytes[2];
                std::printf("IKEY ctx=%u verify=%s dspark=%d rank=%zu rows=%u/%u regions=%u/%u stride=%u->%u ikey=%llu->%llu B "
                            "window=%llu cmp=%llu pool=%llu used=%llu->%llu B (%.4f -> %.4f GiB) saved=%lld B = %.4f GiB "
                            "headroom30.2=%+.1f MiB\n",
                            ictx, std::getenv("VEGAJET_DS41_VERIFY"), int(dspark), t, a.verify_rows, b.verify_rows,
                            a.ikey_regions, b.ikey_regions, a.ikey_stride, b.ikey_stride,
                            (unsigned long long)a.kv_bytes[2], (unsigned long long)b.kv_bytes[2],
                            (unsigned long long)b.kv_bytes[0], (unsigned long long)b.kv_bytes[1],
                            (unsigned long long)b.kv_bytes[3], (unsigned long long)a.used_bytes,
                            (unsigned long long)b.used_bytes, a.used, b.used, saved, double(saved) / kGiB,
                            (30.2 - b.used) * 1024.0);
                CHECK(a.ikey_regions > 0 && a.ikey_regions == b.ikey_regions);
                CHECK(a.ikey_stride == 512u && b.ikey_stride == 68u);
                CHECK(a.ikey_rows == b.ikey_rows);
                CHECK(b.kv_bytes[2] * 512u == a.kv_bytes[2] * 68u);
                CHECK(a.kv_bytes[0] == b.kv_bytes[0] && a.kv_bytes[1] == b.kv_bytes[1] && a.kv_bytes[3] == b.kv_bytes[3]);
                CHECK(a.weight_bytes_eq(b));
                // Every saved byte is an ikey byte, up to the arena's per-allocation alignment of the 2 x regions.
                CHECK(saved >= ikey_saved && saved - ikey_saved <= (long long)a.ikey_regions * 2 * 65536);
                CHECK(a.verify_rows == b.verify_rows);
                CHECK(b.used <= 30.2);
            }
        }
        std::printf(fails ? "test_ds41_40l_vram_fit IKEY FAIL\n" : "test_ds41_40l_vram_fit IKEY PASS\n");
        return fails ? 1 : 0;
    }
    // VJ_FIT_B2=1: Stage 3 Amendment B2 combined budget (sizes only, no device). Full DSpark plan (mtp launches kept, so
    // the plan-driven VJ_DS41_DSPARK_Q2_EXPERTS Q3 -> Q2 selection is sized), promoted defaults, VEGAJET_DS41_VERIFY=6
    // (VJ_FIT_VERIFY), ctx 1M (VJ_FIT_CTX), DSpark bank from the pack or VEGAJET_MTP_OVERLAY. Four legs:
    // {fp32, MXFP4} ikey x {Q3, Q2 g64} draft-only DSpark experts. Reports exact per-rank bytes and, for the freed
    // bytes, how many extra Q3 g64 routed experts (15,482,928 B each) fit under the certified 30.2 GiB ceiling.
    if (const char* b2 = std::getenv("VJ_FIT_B2"); b2 && std::string(b2) == "1") {
        const char* vm = std::getenv("VJ_FIT_VERIFY");
        ::setenv("VEGAJET_DS41_VERIFY", vm && *vm ? vm : "6", 1);
        ::setenv("VJ_FIT_KEEP_MTP", "1", 1);
        vegajet::apply_ds41_promoted_defaults();
        const uint32_t bctx = (argc > 3 && argv[3][0]) || std::getenv("VJ_FIT_CTX") ? ctx : 1048576u;
        const uint64_t roomy = uint64_t(36.0 * kGiB), ceiling = uint64_t(30.2 * kGiB);
        constexpr uint64_t kQ3Expert = 15482928ull;  // 3 x 5,160,976 B VJ_Q3_DOT8 g64 (2304 x 5120)
        constexpr uint64_t kQ2Expert = 3ull * 3686416ull;
        struct Leg { const char* name; bool mx4, q2; Measure m; };
        Leg legs[4] = {{"fp32-ikey+Q3-dspark", false, false, {}}, {"mx4-ikey+Q3-dspark", true, false, {}},
                       {"fp32-ikey+Q2-dspark", false, true, {}}, {"mx4-ikey+Q2-dspark", true, true, {}}};
        for (Leg& g : legs) {
            ::setenv("VJ_DS41_IKEY_MXFP4", g.mx4 ? "1" : "0", 1);
            ::setenv("VJ_DS41_DSPARK_Q2_EXPERTS", g.q2 ? "1" : "0", 1);
            g.m = measure(pack, true, roomy, tp, bctx, true, true);
            if (!g.m.created) std::printf("FAIL %s: %s\n", g.name, g.m.why.c_str());
            CHECK(g.m.created && g.m.rank.size() == tp);
        }
        ::unsetenv("VJ_DS41_IKEY_MXFP4");
        ::unsetenv("VJ_DS41_DSPARK_Q2_EXPERTS");
        const char* ov = std::getenv("VEGAJET_MTP_OVERLAY");
        std::printf("B2 ctx=%u verify=%s overlay=%s\n", bctx, std::getenv("VEGAJET_DS41_VERIFY"), ov && *ov ? ov : "(pack bank)");
        bool all = true;
        for (const Leg& g : legs) all = all && g.m.created && g.m.rank.size() == tp;
        if (all) {
            for (const Leg& g : legs)
                for (uint32_t t = 0; t < tp; ++t) {
                    const RankUse& u = g.m.rank[t];
                    std::printf("B2 %-20s rank=%u rows=%u used=%llu B (%.4f GiB) weights=%llu B mtp_routed=%llu B (%u tensors) "
                                "backbone_routed=%llu B blk2_routed=%llu B ikey=%llu B kv_cmp=%llu B headroom30.2=%+.1f MiB\n",
                                g.name, t, u.verify_rows, (unsigned long long)u.used_bytes, u.used,
                                (unsigned long long)u.weight_bytes, (unsigned long long)u.mtp_routed_bytes, u.mtp_routed_tensors,
                                (unsigned long long)u.backbone_routed_bytes, (unsigned long long)u.blk2_routed_bytes,
                                (unsigned long long)u.kv_bytes[2], (unsigned long long)u.kv_bytes[1],
                                (30.2 - u.used) * 1024.0);
                }
            for (const Leg& g : {legs[0], legs[3]}) {
                std::printf("B2 %-20s rank0 mtp groups (%.4f GiB):", g.name, g.m.rank[0].mtp);
                for (const auto& kv : g.m.rank[0].mtp_groups) std::printf(" %s %.4f;", kv.first.c_str(), kv.second);
                std::printf("\n");
            }
            for (uint32_t t = 0; t < tp; ++t) {
                const RankUse& a = legs[0].m.rank[t];
                const RankUse& q2 = legs[2].m.rank[t];
                const RankUse& z = legs[3].m.rank[t];
                const long long q2_saved = (long long)a.used_bytes - (long long)q2.used_bytes;
                const long long mtp_saved = (long long)a.mtp_routed_bytes - (long long)q2.mtp_routed_bytes;
                const long long both = (long long)a.used_bytes - (long long)z.used_bytes;
                const long long room = (long long)ceiling - (long long)z.used_bytes;
                // Every rank holds 1/TP of each routed expert (row split), so one more Q3 g64 expert in one layer costs
                // exactly the measured per-rank share; layer 2 stores 136 experts, so its routed bytes / 136 is that share.
                const double per_expert_rank = double(a.blk2_routed_bytes) / 136.0;
                const double ideal_q2_ratio = double(kQ2Expert) / double(kQ3Expert);
                std::printf("B2 rank=%u q2_dspark_saved=%lld B (%.4f GiB; mtp routed %lld B, ideal %.0f B) ikey+q2_saved=%lld B "
                            "(%.4f GiB) final=%.4f GiB room_to_30.2=%lld B (%.4f GiB) per_expert_rank=%.0f B -> +%lld Q3g64 experts "
                            "(%.2f per layer x 40)\n",
                            t, q2_saved, double(q2_saved) / kGiB, mtp_saved,
                            double(a.mtp_routed_bytes) * (1.0 - ideal_q2_ratio), both, double(both) / kGiB, z.used, room,
                            double(room) / kGiB, per_expert_rank, room > 0 ? (long long)(double(room) / per_expert_rank) : 0ll,
                            double(room) / per_expert_rank / 40.0);
                // Q2 only touches the draft routed experts (backbone bytes identical); the arena saving is that weight
                // saving up to per-shard guard/alignment slack, and the bank shrinks by the Q2/Q3 byte ratio within slack.
                CHECK(mtp_saved > 0 && std::llabs(q2_saved - mtp_saved) <= 64 * 1024);
                CHECK(std::fabs(double(mtp_saved) - double(a.mtp_routed_bytes) * (1.0 - ideal_q2_ratio)) <=
                      double(a.mtp_routed_tensors) * 4096.0);
                CHECK(a.backbone_routed_bytes == q2.backbone_routed_bytes && a.weight_bytes - q2.weight_bytes == uint64_t(mtp_saved));
                CHECK(z.used <= 30.2);
            }
        }
        std::printf(fails ? "test_ds41_40l_vram_fit B2 FAIL\n" : "test_ds41_40l_vram_fit B2 PASS\n");
        return fails ? 1 : 0;
    }
    if (std::getenv("VJ_FIT_MATRIX")) {  // context x DSPARK budget table: create in a roomy arena, report the exact used bytes
        const char* cl = std::getenv("VJ_FIT_CTXS");
        const std::string list = cl && *cl ? cl : "512,2048";
        std::size_t at = 0;
        bool bad = false;
        while (at <= list.size()) {
            const std::size_t comma = list.find(',', at);
            const std::string tok = list.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
            const uint32_t c = tok.empty() ? 0u : static_cast<uint32_t>(std::atoi(tok.c_str()));
            if (c) {
                for (int ds = 0; ds <= 1; ++ds) {
                    const Measure m = measure(pack, true, 36ull << 30, tp, c, ds != 0);
                    if (!m.created) {
                        std::printf("FIT ctx=%u dspark=%d FAILED: %s\n", c, ds, m.why.c_str());
                        bad = true;
                        continue;
                    }
                    double worst = 0, wts = 0, vals = 0, st = 0, mtp = 0;
                    for (const RankUse& u : m.rank)
                        if (u.used > worst) { worst = u.used; wts = u.weights; vals = u.values; st = u.other; mtp = u.mtp; }
                    std::printf("FIT ctx=%u dspark=%d weights=%.4f values=%.4f state=%.4f used=%.4f mtp=%.4f "
                                "headroom30.5=%+.1fMiB headroom30.8=%+.1fMiB headroom30.9=%+.1fMiB\n",
                                c, ds, wts, vals, st, worst, mtp, (30.5 - worst) * 1024.0, (30.8 - worst) * 1024.0,
                                (30.9 - worst) * 1024.0);
                }
            }
            if (comma == std::string::npos) break;
            at = comma + 1;
        }
        return bad ? 1 : 0;
    }
    std::printf("test_ds41_40l_vram_fit: tp %u ctx %u dspark %d arena %.2f GiB, min free %.0f MiB\n", tp, ctx, int(dspark), arena_gib, min_free_mib);

    // legacy bf16 wo_a, measured in a roomy arena (60 GiB) so the overflow is a number, not an allocation failure
    const Measure legacy = measure(pack, false, 60ull << 30, tp, ctx, dspark);
    print("bf16 wo_a", legacy);
    const Measure native_big = measure(pack, true, 60ull << 30, tp, ctx, dspark);
    print("fp8  wo_a (60 GiB arena, sizes)", native_big);
    const Measure native = measure(pack, true, cap, tp, ctx, dspark);  // the real proof: create() in an arena of the production size
    print("fp8  wo_a", native);
    // VJ_DS41_SHARD_ATTN_TP3=1: measure the same native leg with the toggle forced off to report the extra per-rank VRAM freed.
    const char* shard_env = std::getenv("VJ_DS41_SHARD_ATTN_TP3");
    const bool shard_on = shard_env && *shard_env && std::string(shard_env) != "0" && std::string(shard_env) != "off" &&
                          std::string(shard_env) != "false" && std::string(shard_env) != "no";
    Measure native_base;
    if (shard_on) {
        ::setenv("VJ_DS41_SHARD_ATTN_TP3", "0", 1);
        native_base = measure(pack, true, cap, tp, ctx, dspark);
        ::setenv("VJ_DS41_SHARD_ATTN_TP3", shard_env, 1);
        print("fp8  wo_a baseline (shard off)", native_base);
        CHECK(native_base.created);
        if (native.created && native_base.created && native.rank.size() == native_base.rank.size()) {
            for (size_t t = 0; t < native.rank.size(); ++t) {
                const double freed_mib = (native_base.rank[t].used - native.rank[t].used) * 1024.0;
                std::printf("shard_attn_tp3 rank %zu: extra freed %.1f MiB (baseline %.3f GiB -> sharded %.3f GiB)\n",
                            t, freed_mib, native_base.rank[t].used, native.rank[t].used);
                CHECK(freed_mib >= 550.0);  // wq_b head shard alone saves ~600 MiB/rank; wo_a/wo_b group blocks add more
            }
        }
    }
    CHECK(native_big.created);

    CHECK(legacy.created);
    if (legacy.created) {
        double worst = 0;
        for (const RankUse& u : legacy.rank) worst = std::max(worst, u.used);
        std::printf("legacy bf16 wo_a: worst rank %.3f GiB -> %s the stock 30.50 GiB arena\n", worst, worst > 30.5 ? "OVERFLOWS" : "fits");
        CHECK(worst > 30.5);  // the reproduction of the failed 40L attach (ctx-independent: weights alone are 31.7 GiB)
    }
    if (native_big.created) {
        double worst = 0;
        for (const RankUse& u : native_big.rank) worst = std::max(worst, u.used);
        std::printf("native fp8 wo_a: worst rank %.3f GiB -> stock 30.50 GiB arena %s (%+.1f MiB), min arena for %.0f MiB free = %.2f GiB\n", worst,
                    worst <= 30.5 ? "fits" : "OVERFLOWS", (30.5 - worst) * 1024.0, min_free_mib, worst + min_free_mib / 1024.0);
    }
    CHECK(native.created);
    if (native.created && legacy.created && native.rank.size() == legacy.rank.size()) {
        for (size_t t = 0; t < native.rank.size(); ++t) {
            const RankUse& n = native.rank[t];
            const double saved = legacy.rank[t].used - n.used;
            std::printf("rank %zu: wo_a %.3f -> %.3f GiB, total saved %.3f GiB, free in arena %.1f MiB\n", t, legacy.rank[t].woa, n.woa, saved,
                        (n.cap - n.used) * 1024.0);
            CHECK(n.used <= n.cap);                                  // 0 arena overflow
            CHECK((n.cap - n.used) * 1024.0 >= min_free_mib);        // headroom
            CHECK(n.woa > 0 && n.woa < 0.55 * legacy.rank[t].woa);   // native FP8 is half the bf16 image (+ the 32x32 grid)
            CHECK(saved > 0.9 * (legacy.rank[t].woa - n.woa));       // and the whole saving shows up in the arena
        }
    }
    if (!shard_attn_geometry(pack)) ++fails;
    if (!scratch_matrix(pack)) ++fails;
    std::printf(fails ? "test_ds41_40l_vram_fit FAIL\n" : "test_ds41_40l_vram_fit PASS\n");
    return fails ? 1 : 0;
}
