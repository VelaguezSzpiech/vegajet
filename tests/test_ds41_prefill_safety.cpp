// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU safety regression for DS41 chunked batched prefill (VJ_DS41_FAST_PREFILL=1, M=16).
//
// Runs prefill_chunk_ds41 on a 2-layer DS41 plan with VJ_DS41_HC_FUSED=1 on the host-memory MockBackend
// (no device node, no GPU, no gpuq) and checks the invariants that hung GPU 1 in the first M=16 prefill:
//   * every BAR0 AllReduce dispatch carries system_collective=1 (AMDA §2.3 SYSTEM fence boundary);
//   * every BAR0 AllReduce has ar_tiles <= 64 (the 64-slot flag ring), VA != 0, and a non-zero epoch;
//   * the epochs are strictly monotonic and identical across all 3 ranks (lockstep);
//   * every submitted AQL chunk has < 2048 packets (the 2048-packet ring), including M=16 chunks;
//   * the k7_hc_post epilogue operand sizes pass pack_hc_post validation (K7_HC_POST=0 and 1).
//
// Pack comes from argv[1] / VJ_DS41_PACK; skips (rc 77) when absent. `upload_weights` is selected per case:
// the non-k7 grouped-MoE path needs the extra row-interleaved upload, the k7 path binds the row_il record directly.
#include "core/ds41_bringup.hpp"
#include "core/ggml_types.hpp"
#include "core/quant_repacker.hpp"
#include "core/vj_preflight_guards.hpp"
#include "core/vjpack_manifest.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_engine.hpp"
#include "core/ds41_prefill_trunk.hpp"
#include "core/ds41_defaults.hpp"
#include "ops/kernels/vj_ds41_dual_qkv_rms.hpp"
#include "ops/kernels/vj_ds41_hc_pre_v2.hpp"
#include "ops/kernels/vj_ds41_verify_attn_abi.hpp"
#include "ops/kernels/vj_ds41_verify_batch_boundary.hpp"
#include "ops/kernels/vj_ds41_verify_gu_woa_v3.hpp"
#include <fcntl.h>
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "ops/kernels/vj_ds41_hc_boundary_v3.hpp"
#include "ops/kernels/vj_ds41_router_super.hpp"
#include "ops/kernels/vj_ds41_raw_wob_ar_overlap.hpp"
#include "ops/kernels/vj_ds41_verify_gu_compact.hpp"
#include "ops/kernels/vj_ds41_verify_dense_v4.hpp"
#include "ops/kernels/vj_ds41_verify_down_v4.hpp"
#include "ops/kernels/vj_ds41_verify_seed.hpp"
#include "ops/kernels/vj_moe_q3_grouped_abi.hpp"
#include "ops/kernels/vj_prefill_gemm_abi.hpp"
#include "ops/kernels/vj_vm_bar0_ar_batch.hpp"
#include "ops/kernels/vj_vm_ar.hpp"

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <unordered_map>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace vegajet;

namespace vegajet::vmengine {
// Test-only access to the private prefill entry point (friend declared in core/vm_engine.hpp).
struct Ds41PrefillSafetyTest {
    static bool prefill(VmEngine& e, Replica& r, const int32_t* toks, uint32_t pos0, uint32_t M, std::string* why) {
        return e.prefill_chunk_ds41(r, toks, pos0, M, why, nullptr, false, false, 0u);
    }
    static bool decode_step(VmEngine& e, Replica& r, int32_t tok, uint32_t pos, int32_t* next, std::string* why) {
        return e.step(r, tok, pos, next, why, false, false);
    }
    static bool woa_w4_verify_probe(const VmEngine& e, const RankState& s, size_t sa, uint32_t M,
                                    std::vector<uint8_t>* args) {
        return e.ds41_woa_w4_verify_probe(s, sa, M, args);
    }
};
}  // namespace vegajet::vmengine

namespace {
int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

// Byte-identical CPU mirror of VjDs41HcPostArArgs (ops/kernels/vj_ds41_hc_post_ar_fused.hip).
struct HcPostArArgsCpu {
    uint64_t partial, rx;
    uint64_t peer_rx[3];
    uint64_t flag;
    uint64_t peer_flag[3];
    uint64_t counters, post, comb, res, dst, out, status;
    uint32_t n, dim, tile_rows, splits, me, nranks, wire, flags, epoch;
};
static_assert(sizeof(HcPostArArgsCpu) == 168u, "VjDs41HcPostArArgs is 168 B");

struct ArRecord {
    uint32_t rank = 0;
    std::string kind;
    uint64_t epoch = 0;
    uint32_t tiles = 0;
    uint32_t rows = 0, tile_rows = 0;
    uint64_t va1 = 0, va2 = 0, rx = 0, flag = 0;
};

class SafetyBackend : public vmengine::MockBackend {
public:
    explicit SafetyBackend(uint64_t arena_bytes)
        : MockBackend(3, arena_bytes, [](const std::vector<int32_t>&) { return 0; }) {}
    bool supports_batch_dispatch() const override { return true; }
    bool computes() const override { return true; }
    // Match MI50: a zero-CU mock never reserves the dedicated split-down
    // receive banks when the verify-decouple case leaves M=6 enabled.
    uint32_t compute_units(uint32_t) const override { return 60; }
    // Model the full peer aperture, as in test_ds41_verify_m12_packets_cpu.
    // The fallback arena only budgets M=16 *before* the verify reservation.
    bool peer_buffers(uint32_t rank, uint64_t bytes, uint64_t, uint64_t* rx, uint64_t* flag) override {
        *rx = 0x400000000000ull + (uint64_t(rank) << 32);
        *flag = *rx + bytes;
        return true;
    }
    bool discard_large_uploads = false;
    bool upload(uint32_t rank, uint64_t va, const void* src, size_t bytes, std::string* why) override {
        if (discard_large_uploads && bytes >= (1u << 20)) return va != 0;
        return MockBackend::upload(rank, va, src, bytes, why);
    }
    bool kernel(uint32_t rank, const std::string& name, uint64_t* ko, std::string* why) override {
        const bool ok = MockBackend::kernel(rank, name, ko, why);
        if (ok) ko_name_[{rank, *ko}] = name;
        return ok;
    }
    // Router ids/weights and IoBlock are device outputs the mock never executes: feed zeros instead of failing
    // "download of unwritten memory". Router id 0 is in range for every bank, weights 0 build a valid CSR with
    // the shared expert, and IoBlock::status stays 0.
    bool download(uint32_t rank, void* dst, uint64_t va, size_t bytes, std::string* why) override {
        if (MockBackend::download(rank, dst, va, bytes, why)) return true;
        std::memset(dst, 0, bytes);
        if (why) why->clear();
        return true;
    }
    bool submit_batch_dispatches(uint32_t rank, const std::vector<vmengine::BatchDispatch>& ds,
                                 std::string* why) override {
        chunk_sizes.push_back(ds.size());
        max_chunk = std::max(max_chunk, ds.size());
        total_dispatches += ds.size();
        if (ds.size() >= 2048u) {
            if (why) *why = "AQL chunk " + std::to_string(ds.size()) + " >= 2048 packets";
            return false;
        }
        for (const auto& d : ds) {
            if (d.wg_x == 0u || d.grid_x % d.wg_x != 0u) {
                if (why) *why = "batch dispatch grid is not work-items";
                return false;
            }
            if (d.kernarg_bytes > sizeof(d.kernarg)) {
                if (why) *why = "batch dispatch kernarg overflow";
                return false;
            }
            const auto kit = ko_name_.find({rank, d.kernel_object});
            const std::string name = kit == ko_name_.end() ? std::string("<unknown>") : kit->second;
            if (capture_promoted && (name == vmds41::kWoAW4V2Symbol || name == "vj_ds41_hc_boundary_mega" ||
                                     name.find("vj_ds41_trunk_gemv_dual") == 0))
                promoted[rank].push_back({name, d});
            if (name == "vj_ds41_hc_post_ar_fused") {
                CHECK(d.kernarg_bytes == sizeof(HcPostArArgsCpu));
                HcPostArArgsCpu a{};
                std::memcpy(&a, d.kernarg, std::min<size_t>(sizeof a, d.kernarg_bytes));
                CHECK(d.system_collective);
                CHECK(a.n == 1u && a.dim != 0u && a.tile_rows != 0u && a.nranks == 3u);
                CHECK(a.epoch != 0u);
                const uint32_t tiles = (a.dim + a.tile_rows - 1u) / a.tile_rows;
                CHECK(tiles <= 64u);
                CHECK(a.partial != 0u && a.rx != 0u && a.flag != 0u && a.post != 0u && a.comb != 0u && a.res != 0u);
                for (uint32_t c = 0; c < a.nranks; ++c) CHECK(a.peer_rx[c] != 0u && a.peer_flag[c] != 0u);
                ArRecord r;
                r.rank = rank;
                r.kind = "hc_post_ar_fused";
                r.epoch = a.epoch;
                r.tiles = tiles;
                r.rows = a.dim;
                r.tile_rows = a.tile_rows;
                r.va1 = a.partial;
                r.va2 = a.res;
                r.rx = a.rx;
                r.flag = a.flag;
                ar_.push_back(r);
            } else if (name == "vj_vm_batch_ar_kernel") {
                CHECK(d.system_collective);
                CHECK(d.kernarg_bytes >= 16u);
                uint64_t desc_va = 0, status_va = 0;
                std::memcpy(&desc_va, d.kernarg + 0, 8);
                std::memcpy(&status_va, d.kernarg + 8, 8);
                CHECK(desc_va != 0u && status_va != 0u);
                vmar::ArTileDesc ad{};
                CHECK(read(rank, desc_va, &ad, sizeof ad));
                CHECK(ad.epoch != 0u);
                CHECK(ad.tile_rows != 0u && ad.rows != 0u && vmar::ar_tiles(ad) <= 64u);
                const uint32_t tiles = vmar::ar_tiles(ad);
                CHECK(tiles <= 64u);
                CHECK(ad.partial != 0u && ad.out != 0u && ad.rx != 0u && ad.flag != 0u);
                for (uint32_t c = 0; c < ad.n; ++c) CHECK(ad.peer_rx[c] != 0u && ad.peer_flag[c] != 0u);
                ArRecord r;
                r.rank = rank;
                r.kind = "batch_ar";
                r.epoch = ad.epoch;
                r.tiles = tiles;
                r.rows = ad.rows;
                r.tile_rows = ad.tile_rows;
                r.va1 = ad.partial;
                r.va2 = ad.out;
                r.rx = ad.rx;
                r.flag = ad.flag;
                ar_.push_back(r);
            } else if (name == "vj_vm_bar0_ar_batch") {
                CHECK(d.system_collective);
                uint64_t desc_va = 0;
                std::memcpy(&desc_va, d.kernarg + 0, 8);
                CHECK(desc_va != 0u);
                vmar::ArBatchDesc ab{};
                CHECK(read(rank, desc_va, &ab, sizeof ab));
                const uint32_t tiles = vmar::ar_batch_tiles(ab);
                CHECK(tiles <= 64u && ab.epoch != 0u && ab.partial != 0u && ab.out != 0u);
                ArRecord r;
                r.rank = rank;
                r.kind = "bar0_ar_batch";
                r.epoch = ab.epoch;
                r.tiles = tiles;
                r.rows = ab.rows;
                r.tile_rows = ab.tile_rows;
                r.va1 = ab.partial;
                r.va2 = ab.out;
                r.rx = ab.rx;
                r.flag = ab.flag;
                ar_.push_back(r);
            } else if (name == "vj_ds41_hc_post") {
                // The k7_hc_post epilogue and the batched standalone HcPost share this kernel/ABI (48 B).
                CHECK(d.kernarg_bytes >= 48u);
                uint64_t f = 0, res = 0, post = 0, comb = 0, y = 0;
                uint32_t n = 0, dim = 0;
                std::memcpy(&f, d.kernarg + 0, 8);
                std::memcpy(&res, d.kernarg + 8, 8);
                std::memcpy(&post, d.kernarg + 16, 8);
                std::memcpy(&comb, d.kernarg + 24, 8);
                std::memcpy(&y, d.kernarg + 32, 8);
                std::memcpy(&n, d.kernarg + 40, 4);
                std::memcpy(&dim, d.kernarg + 44, 4);
                CHECK(f != 0u && res != 0u && post != 0u && comb != 0u && y != 0u);
                CHECK(n >= 1u && dim != 0u);
                CHECK(d.grid_x == ((dim + 255u) / 256u) * 256u && d.grid_y == n);
                if (n == 1u) ++hc_post_single;
                else ++hc_post_batched;
                if (n == 16u && dim == 5120u && res == y) ++compact_posts[rank];
            }
        }
        return true;
    }
    bool wait(uint32_t, std::string*) override { return true; }

    std::vector<size_t> chunk_sizes;
    size_t max_chunk = 0, total_dispatches = 0;
    std::vector<ArRecord> ar_;
    bool capture_promoted = false;
    std::array<std::vector<std::pair<std::string, vmengine::BatchDispatch>>, 3> promoted;
    std::map<std::pair<uint32_t, uint64_t>, std::string> ko_name_;
    uint32_t hc_post_single = 0, hc_post_batched = 0;
    std::array<uint32_t, 3> compact_posts{};
};

void set_env(const char* k, const char* v) { ::setenv(k, v, 1); }

struct CaseResult {
    bool ok = false;
    std::string why;
};

CaseResult run_case(const std::string& pack, bool k7_moe, bool k7_hc_post, bool upload_weights) {
    CaseResult out;
    set_env("VJ_DS41_DSPARK", "0");
    set_env("VJ_DS41_ENGRAM", "0");
    set_env("VJ_DS41_FAST_PREFILL", "1");
    set_env("VJ_DS41_PREFILL_M", "16");
    set_env("VJ_DS41_HC_FUSED", "1");
    set_env("VJ_DS41_K7_MOE", k7_moe ? "1" : "0");
    set_env("VJ_DS41_K7_HC_POST", k7_hc_post ? "1" : "0");
    set_env("VJ_BAR0_AR_BATCH", "0");
    ::unsetenv("VJ_DS41_WOA_TP3");
    ::unsetenv("VJ_DS41_TRUNK_GEMV");
    ::unsetenv("VJ_DS41_FUSE_QKV");
    ::unsetenv("VJ_DS41_RMS_QUANT");
    ::unsetenv("VJ_DS41_ROPE_FUSE");
    ::unsetenv("VJ_DS41_RING_FUSE");
    ::unsetenv("VJ_DS41_FUSE_ROPE_RING");
    ::unsetenv("VJ_DS41_FAST_HEAD");
    ::unsetenv("VJ_DS41_ROUTER_GEMV");
    ::unsetenv("VJ_AQL_PREBAKED");
    ::unsetenv("VJ_AQL_NO_FENCE");

    bringup::Options bo;
    bo.tp = 3;
    bo.layers = "0,1";
    bo.mtp = "none";
    bo.probe_payload = false;
    bringup::Result r;
    std::string err;
    if (!bringup::open_and_plan(pack, bo, &r, &err) || !r.ok()) {
        out.why = "open_and_plan: " + err;
        return out;
    }
    std::vector<bringup::SourceTensor> overrides;
    if (!bringup::resolve_source_overrides(r, &overrides, &err)) {
        out.why = "resolve_source_overrides: " + err;
        return out;
    }
    auto ex = bringup::build_executor(r, overrides, &err);
    if (!ex || !ex->ok()) {
        out.why = "build_executor: " + err;
        return out;
    }
    const uint32_t n_k7 = static_cast<uint32_t>(std::count_if(r.plan.launches.begin(), r.plan.launches.end(),
        [](const vmplan::Launch& l) { return l.kernel == vmplan::Kernel::Ds41K7 && l.tag == vmds41::kTagK7Gu; }));
    const uint32_t n_hc_ar = static_cast<uint32_t>(std::count_if(r.plan.launches.begin(), r.plan.launches.end(),
        [](const vmplan::Launch& l) { return l.tag == vmds41::kTagHcPostArFused; }));
    std::printf("case K7_MOE=%d K7_HC_POST=%d upload=%d: launches=%zu k7=%u hc_post_ar_fused=%u\n",
                int(k7_moe), int(k7_hc_post), int(upload_weights), r.plan.launches.size(), n_k7, n_hc_ar);
    if (k7_moe) CHECK(n_k7 > 0u);             // the pack is expected to support the unified k7 MoE (Recipe D)
    if (!k7_moe) CHECK(n_hc_ar > 0u);        // HC_FUSED non-k7 FFN carries the fused BAR0 AR + hc_post launch

    auto be = std::make_shared<SafetyBackend>(8ull << 30);
    vmengine::Options vo;
    vo.tp = 3;
    vo.dp = 1;
    vo.ctx = 64;
    vo.max_batch_slots = 1;
    vo.upload_weights = upload_weights;
    vo.plan_override = std::make_shared<const vmplan::TokenPlan>(r.plan);
    vo.tokenize = [](const serve::GenerateRequest&) { return std::vector<int32_t>{1, 2, 3}; };
    vo.detokenize = [](int32_t) { return std::string(); };
    std::string why;
    auto engine = vmengine::VmEngine::create(*ex, be, vo, &why);
    if (!engine) {
        out.why = "VmEngine::create: " + why;
        return out;
    }
    auto& rep = *engine->replicas()[0];
    CHECK(rep.st.size() == 3u);
    CHECK(rep.st[0].ds41_prefill && rep.st[0].batch_M >= 16u);
    std::vector<int32_t> toks(16);
    for (uint32_t i = 0; i < 16u; ++i) toks[i] = static_cast<int32_t>(i + 1);
    if (!vmengine::Ds41PrefillSafetyTest::prefill(*engine, rep, toks.data(), 0u, 16u, &why)) {
        out.why = "prefill_chunk_ds41: " + why;
        return out;
    }
    // Structural invariants over every submitted chunk and every BAR0 AR dispatch.
    CHECK(be->total_dispatches > 0u);
    CHECK(be->max_chunk > 0u && be->max_chunk < 2048u);
    for (size_t n : be->chunk_sizes) CHECK(n > 0u && n < 2048u);
    const auto& ar = be->ar_;
    std::printf("  submitted %zu chunks, max chunk %zu packets, total %zu dispatches, %zu BAR0 ARs\n",
                be->chunk_sizes.size(), be->max_chunk, be->total_dispatches, ar.size());
    CHECK(!ar.empty());
    std::vector<uint32_t> epochs[3];
    for (const auto& a : ar) {
        CHECK(a.rank < 3u);
        CHECK(a.epoch != 0u);
        if (a.rank < 3u) epochs[a.rank].push_back(static_cast<uint32_t>(a.epoch));
        CHECK(a.tiles > 0u && a.tiles <= 64u);
        CHECK(a.va1 != 0u && a.va2 != 0u && a.rx != 0u && a.flag != 0u);
    }
    CHECK(epochs[0].size() == epochs[1].size() && epochs[1].size() == epochs[2].size());
    for (uint32_t r = 0; r < 3u; ++r) {
        for (size_t i = 1; i < epochs[r].size(); ++i)
            CHECK(epochs[r][i] > epochs[r][i - 1]);  // strictly monotonic per rank
    }
    for (size_t i = 0; i < epochs[0].size(); ++i)
        CHECK(epochs[0][i] == epochs[1][i] && epochs[0][i] == epochs[2][i]);  // lockstep across all 3 ranks
    if (k7_hc_post) {
        // Compact K7 slots use one M-token in-place epilogue per layer,
        // not M independent launches. Include standalone attention posts.
        const auto standalone = std::count_if(r.plan.launches.begin(), r.plan.launches.end(),
            [](const vmplan::Launch& l) { return l.tag == vmds41::kTagHcPost; });
        CHECK(be->hc_post_single == 0u);
        CHECK(be->hc_post_batched == 3u * (standalone + n_k7));
        for (auto count : be->compact_posts) CHECK(count >= n_k7);
    } else if (k7_moe) {
        CHECK(be->hc_post_batched > 0u);
    }
    out.ok = true;
    return out;
}

// ---------------------------------------------------------------------------------------------------------
// Hermetic synthetic DS4.1 geometry (TP=3) + CPU numeric kernel emulation.
//
// The geometry satisfies every DS4.1 lowering constraint with the smallest symmetric dimensions:
//   hidden 768 (divisible by 256 and 3), 64 heads x 512 (rope 64), window 128, 8 routed experts top-6
//   (+ shared = 7 grouped slots), inter 384 (128 per rank), o_groups 64, o_lora 64 (dg 512).
// The pack is written to a private temporary directory and carries the exact Recipe D formats: converted
// VJ_Q4_DOT8 for the W4 roles, converted VJ_Q3_DOT8 group-64 routed experts, native FP8 wo_a + UE8M0 grid,
// and verbatim F32 for norms / hc / router / dense Q8-repacked projections. No device node or gpuq is used.
// ---------------------------------------------------------------------------------------------------------
using vegajet::quant::NativeFormat;

constexpr uint32_t kSynthHidden = 768, kSynthHeads = 64, kSynthHeadDim = 512, kSynthRope = 64;
constexpr uint32_t kSynthQLora = 64, kSynthOLora = 64, kSynthOGroups = 64, kSynthInter = 384;
constexpr uint32_t kSynthExperts = 8, kSynthTopK = 6, kSynthVocab = 128, kSynthLayers = 2;
constexpr uint32_t kSynthDG = kSynthHeads * kSynthHeadDim / kSynthOGroups;  // 512

inline uint32_t synth_mix(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
inline float synth_rand(uint32_t seed) {
    return (static_cast<float>(synth_mix(seed) >> 8) / 16777216.0f) * 2.0f - 1.0f;
}
inline uint32_t synth_name_seed(const std::string& s) {
    uint32_t h = 2166136261u;
    for (unsigned char c : s) { h ^= c; h *= 16777619u; }
    return h;
}

struct SynthFixture {
    std::string dir;
    std::string bundle;  // path passed to bringup::open_and_plan (the pack directory)
    std::vector<std::string> cleanup;

    struct Maker {
        SynthFixture& f;
        vjpack::manifest::Index idx;
        std::vector<uint8_t> payload;
        std::vector<std::string> header_entries;
        std::vector<uint8_t> src_payload;
        std::map<std::string, std::pair<uint64_t, uint64_t>> fmts;  // format -> (tensors, bytes)
        std::map<std::string, std::vector<uint8_t>> tensors_src;  // unused
        uint64_t seq = 0;

        explicit Maker(SynthFixture& fx) : f(fx) {}

        void source_tensor(const std::string& hf_name, const std::string& dtype, const std::vector<uint64_t>& shape,
                           const std::vector<uint8_t>& bytes) {
            const uint64_t off = src_payload.size();
            src_payload.insert(src_payload.end(), bytes.begin(), bytes.end());
            std::string e = "{\"dtype\":\"" + dtype + "\",\"shape\":[";
            for (size_t i = 0; i < shape.size(); ++i) e += (i ? "," : "") + std::to_string(shape[i]);
            e += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes.size()) + "]}";
            header_entries.push_back("\"" + hf_name + "\":" + e);
        }

        void add_tensor(const std::string& pack_name, const std::string& hf_name, uint64_t rows, uint64_t cols,
                        bool converted, NativeFormat fmt, uint32_t group, uint32_t disk_type,
                        const std::vector<uint8_t>& pack_bytes, const std::string& src_dtype,
                        const std::vector<uint64_t>& src_shape, const std::vector<uint8_t>& src_bytes,
                        const std::string& fmt_label, bool is_1d = false) {
            vjpack::manifest::IndexEntry e;
            e.name = pack_name;
            e.offset = payload.size();
            e.bytes = pack_bytes.size();
            e.rows = rows;
            e.cols = cols;
            e.group = group;
            e.format = converted ? static_cast<uint32_t>(fmt) : vjpack::manifest::kIndexVerbatimFormat;
            e.disk_type = disk_type;
            e.converted = converted;
            e.drafter = false;
            payload.insert(payload.end(), pack_bytes.begin(), pack_bytes.end());
            idx.entries.push_back(e);
            auto& ft = fmts[fmt_label];
            ft.first += 1;
            ft.second += pack_bytes.size();
            if (!hf_name.empty()) source_tensor(hf_name, src_dtype, src_shape, src_bytes);
            (void)is_1d;
        }

        // A verbatim F32 matrix (rows x cols) or vector (rows elements, cols==1).
        void add_f32(const std::string& hf_name, uint64_t rows, uint64_t cols, float scale = 0.5f,
                     bool norm = false) {
            const uint64_t n = rows * cols;
            std::vector<float> v(static_cast<size_t>(n));
            const uint32_t seed = synth_name_seed(hf_name);
            for (uint64_t i = 0; i < n; ++i)
                v[static_cast<size_t>(i)] = norm ? (1.0f + 0.2f * synth_rand(seed + uint32_t(i * 17u)))
                                                 : scale * synth_rand(seed + uint32_t(i * 13u));
            std::vector<uint8_t> b(n * 4);
            std::memcpy(b.data(), v.data(), b.size());
            const std::vector<uint64_t> sh = cols == 1 ? std::vector<uint64_t>{rows}
                                                       : std::vector<uint64_t>{rows, cols};
            add_tensor(hf_name, hf_name, rows, cols, false, NativeFormat::VJ_Q8_DP4A, 0,
                       static_cast<uint32_t>(GgmlType::F32), b, "F32", sh, b, "F32", cols == 1);
        }

        void add_q4(const std::string& hf_name, uint64_t rows, uint64_t cols) {
            std::vector<float> v(static_cast<size_t>(rows * cols));
            const uint32_t seed = synth_name_seed(hf_name);
            for (uint64_t i = 0; i < v.size(); ++i) v[static_cast<size_t>(i)] = 0.35f * synth_rand(seed + uint32_t(i * 11u));
            const quant::PackedVjQ4Dot8 p = quant::pack_f32_to_vj_q4_dot8(v.data(), static_cast<uint32_t>(rows),
                                                                          static_cast<uint32_t>(cols), false);
            std::vector<uint8_t> b(p.qs.size() * 4ull + p.ds.size() * 2ull);
            std::memcpy(b.data(), p.qs.data(), p.qs.size() * 4u);
            std::memcpy(b.data() + p.qs.size() * 4u, p.ds.data(), p.ds.size() * 2u);
            const std::vector<uint8_t> src(static_cast<size_t>(rows * cols), 0x11u);
            add_tensor(hf_name, hf_name, rows, cols, true, NativeFormat::VJ_Q4_DOT8, 32,
                       static_cast<uint32_t>(GgmlType::BF16), b, "I8", {rows, cols}, src, "VJ_Q4_DOT8");
        }

        void add_q3(const std::string& hf_name, uint64_t rows, uint64_t cols) {
            std::vector<float> v(static_cast<size_t>(rows * cols));
            const uint32_t seed = synth_name_seed(hf_name);
            for (uint64_t i = 0; i < v.size(); ++i) v[static_cast<size_t>(i)] = 0.35f * synth_rand(seed + uint32_t(i * 7u));
            const quant::PackedVjSub4 p = quant::pack_f32_to_vj_sub4(v.data(), static_cast<uint32_t>(rows),
                                                                     static_cast<uint32_t>(cols),
                                                                     NativeFormat::VJ_Q3_DOT8, 64u);
            std::vector<uint8_t> b(p.qs.size() * 4ull + p.dm.size() * 4ull);
            std::memcpy(b.data(), p.qs.data(), p.qs.size() * 4u);
            std::memcpy(b.data() + p.qs.size() * 4u, p.dm.data(), p.dm.size() * 4u);
            const std::vector<uint8_t> src(static_cast<size_t>(rows * cols), 0x22u);
            add_tensor(hf_name, hf_name, rows, cols, true, NativeFormat::VJ_Q3_DOT8, 64,
                       static_cast<uint32_t>(GgmlType::BF16), b, "I8", {rows, cols}, src, "VJ_Q3_DOT8");
        }

        void add_fp8_paired(const std::string& weight_hf, uint64_t rows, uint64_t cols) {
            const uint64_t sc_rows = (rows + 31u) / 32u, sc_cols = (cols + 31u) / 32u;
            std::vector<uint8_t> w(static_cast<size_t>(rows * cols));
            const uint32_t seed = synth_name_seed(weight_hf);
            for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<uint8_t>(1u + (synth_mix(seed + uint32_t(i)) % 110u));
            std::vector<uint8_t> sc(static_cast<size_t>(sc_rows * sc_cols), 127u);  // UE8M0 = 2^0
            const std::string scale_name = weight_hf.substr(0, weight_hf.size() - 7) + ".scale";
            add_tensor(weight_hf, weight_hf, rows, cols, false, NativeFormat::VJ_Q8_DP4A, 0,
                       static_cast<uint32_t>(GgmlType::F8_E4M3), w, "F8_E4M3", {rows, cols}, w, "F8_E4M3");
            add_tensor(scale_name, scale_name, sc_rows, sc_cols, false, NativeFormat::VJ_Q8_DP4A, 0,
                       static_cast<uint32_t>(GgmlType::F8_E4M3), sc, "F8_E4M3", {sc_rows, sc_cols}, sc, "F8_E4M3");
        }

        bool finish() {
            namespace mf = vegajet::vjpack::manifest;
            const std::string shard = "pack-0000.vjdata";
            std::ofstream pf(f.dir + "/" + shard, std::ios::binary);
            pf.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
            if (!pf) return false;
            pf.close();
            idx.data_bytes = payload.size();
            std::string e;
            if (!idx.save(f.dir, &e)) { std::fprintf(stderr, "idx save: %s\n", e.c_str()); return false; }
            mf::Manifest man;
            man.arch = "deepseek_v41";
            man.n_layer = kSynthLayers;
            man.n_embd = kSynthHidden;
            man.n_head = kSynthHeads;
            man.n_head_kv = 1;
            man.head_dim = kSynthHeadDim;
            man.n_expert = kSynthExperts;
            man.n_expert_used = kSynthTopK;
            man.block_quant.present = true;
            man.block_quant.declared = true;
            man.block_quant.fmt = "e4m3";
            man.block_quant.scale_fmt = "ue8m0";
            man.block_quant.block[0] = 32;
            man.block_quant.block[1] = 32;
            man.data_shards = {shard};
            man.data_bytes = payload.size();
            for (const auto& kv : fmts) {
                mf::FormatTotal ft;
                ft.format = kv.first;
                ft.group = kv.first == "VJ_Q3_DOT8" ? 64u : kv.first == "VJ_Q4_DOT8" ? 32u : 0u;
                ft.tensors = kv.second.first;
                ft.bytes = kv.second.second;
                man.formats.push_back(ft);
            }
            mf::Pattern pat;
            pat.pattern = "layers.N.attn.wq_a.weight";
            pat.role = "attn_q_a.weight";
            pat.src_dtype = "F32";
            pat.format = "VJ_Q8_DP4A";
            pat.rows = kSynthQLora; pat.cols = kSynthHidden; pat.count = 1;
            pat.bytes_each = kSynthQLora * kSynthHidden * 4ull;
            man.patterns.push_back(pat);
            if (!man.save(f.dir, &e)) { std::fprintf(stderr, "manifest save: %s\n", e.c_str()); return false; }

            // Source checkpoint directory beside the pack: config.json + safetensors header/payload.
            const std::string src = f.dir + "/source";
            std::error_code ec;
            std::filesystem::create_directories(src, ec);
            if (ec) return false;
            std::ofstream cf(src + "/config.json");
            cf << R"({
  "text_config": {
    "vocab_size": 128,
    "hidden_size": 768,
    "num_hidden_layers": 2,
    "num_nextn_predict_layers": 0,
    "num_attention_heads": 64,
    "num_key_value_heads": 1,
    "head_dim": 512,
    "qk_rope_head_dim": 64,
    "q_lora_rank": 64,
    "o_lora_rank": 64,
    "o_groups": 64,
    "sliding_window": 128,
    "compress_ratios": [0, 0],
    "compress_rope_theta": 160000,
    "rope_theta": 10000,
    "rope_scaling": {"factor": 16, "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 65536},
    "scoring_func": "sqrtsoftplus",
    "score_func": "sqrtsoftplus",
    "n_routed_experts": )" << kSynthExperts << R"(,
    "num_experts_per_tok": )" << kSynthTopK << R"(,
    "norm_topk_prob": true,
    "routed_scaling_factor": 1.5,
    "swiglu_limit": 10.0,
    "rms_norm_eps": 1e-20,
    "moe_intermediate_size": 384,
    "n_shared_experts": 1,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-6,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 512,
    "engram_max_ngram_size": 4,
    "engram_n_heads": 8,
    "engram_head_dim": 256,
    "engram_layer_ids": [],
    "kv_source_layer_ids": [],
    "index_source_layer_ids": [],
    "dspark_block_size": 5,
    "dspark_n_routed_experts": 4,
    "dspark_num_experts_per_tok": 3,
    "dspark_markov_rank": 256,
    "dspark_noise_token_id": 128799,
    "dspark_target_layer_ids": [],
    "candidate_source_layer_id": -1,
    "candidate_topk_blocks": 2048,
    "candidate_block_size": 8
  }
})";
            cf.close();
            std::string hdr = "{\"__metadata__\":{\"format\":\"pt\"},\n";
            for (size_t i = 0; i < header_entries.size(); ++i)
                hdr += (i ? ",\n" : "") + header_entries[i];
            hdr += "\n}";
            std::ofstream sf(src + "/model-00001-of-00001.safetensors", std::ios::binary);
            const uint64_t hl = hdr.size();
            uint8_t le[8];
            for (int i = 0; i < 8; ++i) le[i] = static_cast<uint8_t>(hl >> (8 * i));
            sf.write(reinterpret_cast<const char*>(le), 8);
            sf.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
            sf.write(reinterpret_cast<const char*>(src_payload.data()), static_cast<std::streamsize>(src_payload.size()));
            return sf.good();
        }
    };

    bool build() {
        std::string tmpl = (std::filesystem::temp_directory_path() / "vj_ds41_prefill_XXXXXX").string();
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char* d = ::mkdtemp(buf.data());
        if (!d) return false;
        dir = d;
        bundle = dir;
        Maker m(*this);
        const std::string sc = "layers.";
        for (uint32_t L = 0; L < kSynthLayers; ++L) {
            const std::string p = sc + std::to_string(L) + ".";
            m.add_f32(p + "attn_norm.weight", kSynthHidden, 1, 0.0f, true);
            m.add_f32(p + "ffn_norm.weight", kSynthHidden, 1, 0.0f, true);
            m.add_f32(p + "attn.wq_a.weight", kSynthQLora, kSynthHidden);
            m.add_f32(p + "attn.q_norm.weight", kSynthQLora, 1, 0.0f, true);
            m.add_q4(p + "attn.wq_b.weight", kSynthHeads * kSynthHeadDim, kSynthQLora);
            m.add_f32(p + "attn.wkv.weight", kSynthHeadDim, kSynthHidden);
            m.add_f32(p + "attn.kv_norm.weight", kSynthHeadDim, 1, 0.0f, true);
            m.add_fp8_paired(p + "attn.wo_a.weight", kSynthOGroups * kSynthOLora, kSynthDG);
            m.add_q4(p + "attn.wo_b.weight", kSynthHidden, kSynthOGroups * kSynthOLora);
            m.add_f32(p + "attn.attn_sink", kSynthHeads, 1);
            m.add_f32(p + "ffn.gate.weight", kSynthExperts, kSynthHidden, 0.1f);
            m.add_f32(p + "ffn.gate.bias", kSynthExperts, 1, 0.1f);
            m.add_q4(p + "ffn.shared_experts.w1.weight", kSynthInter, kSynthHidden);
            m.add_q4(p + "ffn.shared_experts.w2.weight", kSynthHidden, kSynthInter);
            m.add_q4(p + "ffn.shared_experts.w3.weight", kSynthInter, kSynthHidden);
            m.add_f32(p + "hc_attn_fn", 24, 4 * kSynthHidden);
            m.add_f32(p + "hc_attn_base", 24, 1);
            m.add_f32(p + "hc_attn_scale", 3, 1);
            m.add_f32(p + "hc_ffn_fn", 24, 4 * kSynthHidden);
            m.add_f32(p + "hc_ffn_base", 24, 1);
            m.add_f32(p + "hc_ffn_scale", 3, 1);
            for (uint32_t e = 0; e < kSynthExperts; ++e) {
                const std::string ep = p + "ffn.experts." + std::to_string(e) + ".";
                m.add_q3(ep + "w1.weight", kSynthInter, kSynthHidden);
                m.add_q3(ep + "w2.weight", kSynthHidden, kSynthInter);
                m.add_q3(ep + "w3.weight", kSynthInter, kSynthHidden);
            }
        }
        m.add_f32("embed.weight", kSynthVocab, kSynthHidden);
        m.add_f32("head.weight", kSynthVocab, kSynthHidden);
        m.add_f32("norm.weight", kSynthHidden, 1, 0.0f, true);
        if (!m.finish()) return false;
        return true;
    }

    ~SynthFixture() {
        std::error_code ec;
        if (!dir.empty()) std::filesystem::remove_all(dir, ec);
    }
};

// Sparse page memory shared by ranks (each rank arena slab is at (rank+1) << 40, matching MockBackend).
class SynthBackend : public vmengine::MockBackend {
public:
    static constexpr uint64_t kPage = 4096;
    struct Pages {
        std::unordered_map<uint64_t, std::unique_ptr<uint8_t[]>> pg;
        uint8_t* get(uint64_t idx, bool create) {
            auto it = pg.find(idx);
            if (it != pg.end()) return it->second.get();
            if (!create) return nullptr;
            auto p = std::make_unique<uint8_t[]>(kPage);
            std::memset(p.get(), 0, kPage);
            uint8_t* r = p.get();
            pg.emplace(idx, std::move(p));
            return r;
        }
        void write(uint64_t va, const void* src, size_t n) {
            const auto* s = static_cast<const uint8_t*>(src);
            while (n) {
                const uint64_t idx = va / kPage, off = va % kPage;
                const size_t take = static_cast<size_t>(std::min<uint64_t>(n, kPage - off));
                std::memcpy(get(idx, true) + off, s, take);
                va += take; s += take; n -= take;
            }
        }
        void read(uint64_t va, void* dst, size_t n) const {
            auto* d = static_cast<uint8_t*>(dst);
            while (n) {
                const uint64_t idx = va / kPage, off = va % kPage;
                const size_t take = static_cast<size_t>(std::min<uint64_t>(n, kPage - off));
                auto it = pg.find(idx);
                if (it == pg.end()) std::memset(d, 0, take);
                else std::memcpy(d, it->second.get() + off, take);
                va += take; d += take; n -= take;
            }
        }
    };
    std::array<Pages, 3> mem;
    std::map<std::pair<uint32_t, uint64_t>, std::string> ko_name;
    std::vector<std::vector<vmengine::BatchDispatch>> trace;
    std::vector<uint64_t> order_trace;
    std::set<std::string> unknown;
    uint64_t chunks = 0, max_chunk = 0, total_dispatches = 0, zero_va = 0;
    std::vector<size_t> chunk_sizes;
    struct DecodeBar0 {
        std::string name;
        uint32_t epoch = 0;
        uint32_t stream = 0;
        uint32_t tiles = 0;
        uint64_t va = 0;
    };
    std::array<std::vector<DecodeBar0>, 3> decode_bar0;
    uint64_t decode_token_submits = 0;

    SynthBackend() : MockBackend(3, 8ull << 30, [](const std::vector<int32_t>&) { return 0; }) {
        trace.resize(3);
    }
    bool supports_batch_dispatch() const override { return true; }
    bool computes() const override { return true; }
    bool upload(uint32_t rank, uint64_t va, const void* src, size_t bytes, std::string* why) override {
        if (rank >= 3u) { if (why) *why = "bad rank"; return false; }
        if (va == 0u) { if (why) *why = "upload VA == 0"; return false; }
        mem[rank].write(va, src, bytes);
        return true;
    }
    bool download(uint32_t rank, void* dst, uint64_t va, size_t bytes, std::string* why) override {
        if (rank >= 3u) { if (why) *why = "bad rank"; return false; }
        if (va == 0u) { if (why) *why = "download VA == 0"; return false; }
        mem[rank].read(va, dst, bytes);
        return true;
    }
    bool kernel(uint32_t rank, const std::string& name, uint64_t* ko, std::string* why) override {
        const bool ok = MockBackend::kernel(rank, name, ko, why);
        if (ok) ko_name[{rank, *ko}] = name;
        return ok;
    }
    bool share(uint32_t, uint64_t, uint64_t, std::string*) override { return true; }
    bool submit_token(uint32_t rank, const std::vector<kfd::TokenLaunch>& launches,
                      const std::vector<uint8_t>&, std::string*) override {
        if (rank >= 3u) return false;
        ++decode_token_submits;
        for (const auto& l : launches) {
            if (!l.bar0_collective) continue;
            uint32_t ep = l.bar0_epoch;
            if (l.bar0_epoch_off != 0xffffffffu && l.direct_kernarg &&
                size_t(l.bar0_epoch_off) + 4u <= l.direct_bytes)
                std::memcpy(&ep, l.direct_kernarg + l.bar0_epoch_off, 4);
            const auto it = ko_name.find({rank, l.kernel_object});
            DecodeBar0 d;
            d.name = it == ko_name.end() ? std::string("<unknown>") : it->second;
            d.epoch = ep;
            d.stream = l.bar0_epoch_stream;
            d.tiles = l.bar0_tiles;
            d.va = l.bar0_va;
            decode_bar0[rank].push_back(std::move(d));
        }
        return true;
    }
    bool wait(uint32_t, std::string*) override { return true; }
    void write_bytes(uint32_t rank, uint64_t va, const void* src, size_t n) { mem[rank].write(va, src, n); }
    void read_bytes(uint32_t rank, uint64_t va, void* dst, size_t n) const { mem[rank].read(va, dst, n); }

    template <class T> T rd(uint32_t rank, uint64_t va, uint64_t off = 0) const {
        T v{};
        if (va == 0u) return v;
        mem[rank].read(va + off, &v, sizeof v);
        return v;
    }
    template <class T> void wr(uint32_t rank, uint64_t va, T v, uint64_t off = 0) {
        if (va == 0u) return;
        mem[rank].write(va + off, &v, sizeof v);
    }
    float rf(uint32_t rank, uint64_t va) const { return rd<float>(rank, va); }
    void wf(uint32_t rank, uint64_t va, float v) { wr(rank, va, v); }
    uint32_t ru32(uint32_t rank, uint64_t va) const { return rd<uint32_t>(rank, va); }
    uint64_t ru64(uint32_t rank, uint64_t va) const { return rd<uint64_t>(rank, va); }

    static float f16f(uint16_t h) {
        const uint32_t sign = (h & 0x8000u) << 16;
        const uint32_t exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu;
        uint32_t u = 0;
        if (exp == 0u) u = sign;
        else if (exp == 31u) u = sign | 0x7f800000u | (mant << 13);
        else u = sign | ((exp + 112u) << 23) | (mant << 13);
        float f; std::memcpy(&f, &u, 4); return f;
    }
    static uint16_t f32_bf16(float v) {
        uint32_t u; std::memcpy(&u, &v, 4);
        if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
        u += 0x7fffu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
    }
    static float bf16f(uint16_t h) { uint32_t u = uint32_t(h) << 16; float f; std::memcpy(&f, &u, 4); return f; }
    static int sign4(uint32_t n) { return (int(n & 0xfu) ^ 8) - 8; }
    static int32_t rni(float v) { return static_cast<int32_t>(std::nearbyintf(v)); }
    static uint32_t q3_stripe_pos(uint32_t e) { return ((e >= 16u ? 4u : 0u) + (e & 3u)) * 4u + ((e & 15u) >> 2); }

    void gemm_q8_ref(uint32_t rank, uint64_t w, uint64_t wd, uint64_t x, uint64_t xd, uint64_t y,
                     uint32_t rows, uint32_t cols, uint32_t M, uint32_t w_ld, uint32_t x_ld,
                     uint32_t wds_ld, uint32_t wds_bs, uint32_t xds_ld, uint32_t xds_bs, uint32_t y_ld) {
        const uint32_t nb = (cols + 31u) / 32u;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t r = 0; r < rows; ++r) {
                float acc = 0.0f;
                const uint64_t wr = w + uint64_t(r) * w_ld;
                const uint64_t wdr = wd + uint64_t(r) * wds_ld;
                const uint64_t xr = x + uint64_t(m) * x_ld;
                const uint64_t xdr = xd + uint64_t(m) * xds_ld;
                for (uint32_t b = 0; b < nb; ++b) {
                    int32_t dot = 0;
                    for (uint32_t k = 0; k < 32u; ++k) {
                        const uint32_t c = b * 32u + k;
                        if (c >= cols) break;
                        const int8_t a = static_cast<int8_t>(rd<uint8_t>(rank, wr + c));
                        const int8_t xv = static_cast<int8_t>(rd<uint8_t>(rank, xr + c));
                        dot += int32_t(a) * int32_t(xv);
                    }
                    const float ws = f16f(rd<uint16_t>(rank, wdr + uint64_t(b) * wds_bs));
                    const float xs = rf(rank, xdr + uint64_t(b) * xds_bs);
                    acc = std::fmaf(static_cast<float>(dot), ws * xs, acc);
                }
                wf(rank, y + (uint64_t(m) * y_ld + r) * 4u, acc);
            }
        }
    }

    void gemm_q4_ref(uint32_t rank, uint64_t w, uint64_t wd, uint64_t x, uint64_t xd, uint64_t y,
                     uint32_t rows, uint32_t cols, uint32_t M, uint32_t xd_mul) {
        const uint32_t nb = (cols + 31u) / 32u, wrow = (cols + 7u) / 8u, xstride = nb * 4u;
        const uint32_t xdstride = nb * xd_mul;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t r = 0; r < rows; ++r) {
                float acc = 0.0f;
                for (uint32_t b = 0; b < nb; ++b) {
                    int32_t dot = 0;
                    for (uint32_t wi = 0; wi < 4u; ++wi) {
                        const uint32_t ww = rd<uint32_t>(rank, w + (uint64_t(r) * wrow + b * 4u + wi) * 4u);
                        const uint32_t xx = rd<uint32_t>(rank, x + (uint64_t(m) * xstride + b * 4u + wi) * 4u);
                        for (uint32_t j = 0; j < 8u; ++j)
                            dot += sign4(ww >> (4u * j)) * sign4(xx >> (4u * j));
                    }
                    const float ws = f16f(rd<uint16_t>(rank, wd + (uint64_t(r) * nb + b) * 2u));
                    const float xs = rf(rank, xd + (uint64_t(m) * xdstride + b * xd_mul) * 4u);
                    acc = std::fmaf(static_cast<float>(dot), ws * xs, acc);
                }
                wf(rank, y + (uint64_t(m) * rows + r) * 4u, acc);
            }
        }
    }

    bool grouped_slot_info(uint32_t rank, const vjq3::GroupedQ3Desc& d, uint32_t slot, uint32_t* eid,
                           bool* shared) const {
        const uint32_t nt = d.ntiles;
        for (uint32_t ti = 0; ti < nt; ++ti) {
            const uint64_t base = uint64_t(ti) * 16u;
            const uint32_t bucket = ru32(rank, d.tile_meta + base);
            const uint32_t s0 = ru32(rank, d.tile_meta + base + 4u);
            const uint32_t cnt = ru32(rank, d.tile_meta + base + 8u);
            const uint32_t fl = ru32(rank, d.tile_meta + base + 12u);
            if (slot >= s0 && slot < s0 + cnt) {
                *shared = (fl & 1u) != 0u;
                *eid = (*shared) ? d.experts : ru32(rank, d.expert_ids + uint64_t(bucket) * 4u);
                return true;
            }
        }
        *shared = false; *eid = 0;
        return false;
    }

    void exec(uint32_t rank, const vmengine::BatchDispatch& d) {
        const auto it = ko_name.find({rank, d.kernel_object});
        const std::string name = it == ko_name.end() ? std::string("<unknown>") : it->second;
        const auto ka = [&](uint64_t off, uint64_t n, void* dst) {
            if (off + n > d.kernarg_bytes || off + n > sizeof d.kernarg) { std::memset(dst, 0, n); return; }
            std::memcpy(dst, d.kernarg + off, n);
        };
        const auto ku64 = [&](uint64_t off) { uint64_t v = 0; ka(off, 8, &v); return v; };
        const auto ku32 = [&](uint64_t off) { uint32_t v = 0; ka(off, 4, &v); return v; };
        const auto kf32 = [&](uint64_t off) { float v = 0; ka(off, 4, &v); return v; };

        if (name == "vj_ds41_hc_pre_fused") {
            struct A { uint64_t x, hc_fn, hc_scale, hc_base, pre_in, norm_w, pre, post, comb, y, ybf16, yq8, yq8s,
                              yq1, status; uint32_t n, dim, iters, flags; float hc_eps, norm_eps; };
            A a{}; ka(0, sizeof a, &a);
            if (!a.dim || a.dim > 8192u) return;
            const uint32_t dim = a.dim, nb = dim / 32u;
            for (uint32_t t = 0; t < a.n; ++t) {
                const uint64_t xp = a.x + uint64_t(t) * 4ull * dim * 4ull;
                float pin[4] = {};
                for (uint32_t k = 0; k < 4u; ++k) pin[k] = rf(rank, a.pre_in + (uint64_t(t) * 4u + k) * 4u);
                std::vector<float> v(dim, 0.0f);
                float ss = 0.0f;
                for (uint32_t col = 0; col < dim; ++col) {
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < 4u; ++k)
                        acc = std::fmaf(pin[k], rf(rank, xp + (uint64_t(k) * dim + col) * 4u), acc);
                    v[col] = acc;
                    ss = std::fmaf(acc, acc, ss);
                }
                const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + a.norm_eps);
                for (uint32_t col = 0; col < dim; ++col) {
                    const float g = a.norm_w ? rf(rank, a.norm_w + col * 4u) : 1.0f;
                    v[col] = v[col] * inv * g;
                }
                // hc pre/post/comb coefficients (token-local deterministic from the input row)
                for (uint32_t j = 0; j < 4u; ++j) {
                    const float cv = a.hc_scale ? rf(rank, a.hc_scale + j * 4u) : 0.1f;
                    const float bv = a.hc_base ? rf(rank, a.hc_base + j * 4u) : 0.05f;
                    wf(rank, a.pre + (uint64_t(t) * 4u + j) * 4u, pin[j] + 0.01f * cv + 0.001f * bv);
                    wf(rank, a.post + (uint64_t(t) * 4u + j) * 4u, 0.25f * (j + 1u) + 0.01f * cv);
                }
                for (uint32_t j = 0; j < 16u; ++j) {
                    const float bv = a.hc_base ? rf(rank, a.hc_base + (j % 4u) * 4u) : 0.05f;
                    wf(rank, a.comb + (uint64_t(t) * 16u + j) * 4u, 0.05f * bv + 0.001f * v[j % dim]);
                }
                if (a.flags & 4u) {  // Q8 output pair
                    for (uint32_t b = 0; b < nb; ++b) {
                        float amax = 0.0f;
                        for (uint32_t k = 0; k < 32u; ++k) amax = std::max(amax, std::fabs(v[b * 32u + k]));
                        const float dsc = amax * (1.0f / 127.0f);
                        const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
                        for (uint32_t k = 0; k < 32u; ++k) {
                            const uint32_t c = b * 32u + k;
                            const int32_t q = std::max(-127, std::min(127, rni(v[c] * id)));
                            wr(rank, a.yq8 + (uint64_t(t) * dim + c), static_cast<int8_t>(q));
                        }
                        wf(rank, a.yq8s + (uint64_t(t) * nb + b) * 4u, dsc);
                    }
                }
                if (a.flags & 1u) {  // F32 output
                    for (uint32_t col = 0; col < dim; ++col)
                        wf(rank, a.y + (uint64_t(t) * dim + col) * 4u, v[col]);
                }
                if (a.flags & 2u) {  // BF16 output
                    for (uint32_t col = 0; col < dim; ++col)
                        wr(rank, a.ybf16 + (uint64_t(t) * dim + col) * 2u, f32_bf16(v[col]));
                }
            }
            return;
        }
        if (name == "vj_ds41_hc_pre") {
            const uint64_t x = ku64(0), pre = ku64(8), y = ku64(16);
            const uint32_t n = ku32(24), dim = ku32(28);
            if (!dim) return;
            for (uint32_t t = 0; t < n; ++t) {
                float p[4] = {};
                for (uint32_t k = 0; k < 4u; ++k) p[k] = rf(rank, pre + (uint64_t(t) * 4u + k) * 4u);
                for (uint32_t col = 0; col < dim; ++col) {
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < 4u; ++k)
                        acc = std::fmaf(p[k], rf(rank, x + ((uint64_t(t) * 4u + k) * dim + col) * 4u), acc);
                    wf(rank, y + (uint64_t(t) * dim + col) * 4u, acc);
                }
            }
            return;
        }
        if (name == "vj_ds41_hc_post_ar_fused") {
            HcPostArArgsCpu a{};
            ka(0, sizeof a, &a);
            if (!a.dim) return;
            const uint32_t dim = a.dim, nb = dim / 32u;
            (void)nb;
            for (uint32_t t = 0; t < a.n; ++t) {
                const uint64_t partial = a.partial + uint64_t(t) * dim * 4u;
                const uint64_t res = a.res + uint64_t(t) * 4ull * dim * 4u;
                const uint64_t dst = (a.dst ? a.dst : a.res) + uint64_t(t) * 4ull * dim * 4u;
                float post[4] = {}, comb[16] = {};
                for (uint32_t k = 0; k < 4u; ++k) post[k] = rf(rank, a.post + (uint64_t(t) * 4u + k) * 4u);
                for (uint32_t k = 0; k < 16u; ++k) comb[k] = rf(rank, a.comb + (uint64_t(t) * 16u + k) * 4u);
                for (uint32_t col = 0; col < dim; ++col) {
                    const float f = rf(rank, partial + col * 4u);
                    if (a.out) wf(rank, a.out + (uint64_t(t) * dim + col) * 4u, f);
                    float r[4];
                    for (uint32_t j = 0; j < 4u; ++j) r[j] = rf(rank, res + (uint64_t(j) * dim + col) * 4u);
                    for (uint32_t k = 0; k < 4u; ++k) {
                        float acc = post[k] * f;
                        for (uint32_t j = 0; j < 4u; ++j) acc = std::fmaf(comb[j * 4u + k], r[j], acc);
                        wf(rank, dst + (uint64_t(k) * dim + col) * 4u, acc);
                    }
                }
            }
            return;
        }
        if (name == "vj_ds41_hc_post") {
            const uint64_t f = ku64(0), res = ku64(8), post = ku64(16), comb = ku64(24), y = ku64(32);
            const uint32_t n = ku32(40), dim = ku32(44);
            if (!dim) return;
            for (uint32_t t = 0; t < n; ++t) {
                float p[4] = {}, c[16] = {};
                for (uint32_t k = 0; k < 4u; ++k) p[k] = rf(rank, post + (uint64_t(t) * 4u + k) * 4u);
                for (uint32_t k = 0; k < 16u; ++k) c[k] = rf(rank, comb + (uint64_t(t) * 16u + k) * 4u);
                for (uint32_t col = 0; col < dim; ++col) {
                    const float fv = rf(rank, f + (uint64_t(t) * dim + col) * 4u);
                    float r[4];
                    for (uint32_t j = 0; j < 4u; ++j)
                        r[j] = rf(rank, res + ((uint64_t(t) * 4u + j) * dim + col) * 4u);
                    for (uint32_t k = 0; k < 4u; ++k) {
                        float acc = p[k] * fv;
                        for (uint32_t j = 0; j < 4u; ++j) acc = std::fmaf(c[j * 4u + k], r[j], acc);
                        wf(rank, y + ((uint64_t(t) * 4u + k) * dim + col) * 4u, acc);
                    }
                }
            }
            return;
        }
        if (name == "vj_vm_gemm_q8_kernel") {
            const uint64_t w = ku64(0), wd = ku64(8), x = ku64(16), xd = ku64(24), y = ku64(32);
            const uint32_t rows = ku32(40), cols = ku32(44), M = ku32(48);
            if (rows && cols && M) gemm_q8_ref(rank, w, wd, x, xd, y, rows, cols, M, cols, cols,
                                               ((cols + 31u) / 32u) * 2u, 2u, ((cols + 31u) / 32u) * 4u, 4u, rows);
            return;
        }
        if (name == "vj_prefill_gemm_q8_32x64_kernel" || name == "vj_prefill_gemm_q8_64x64_kernel") {
            const uint64_t dva = ku64(0);
            vjq8_abi::Desc desc{};
            read_bytes(rank, dva, &desc, sizeof desc);
            if (!desc.N || !desc.K || !desc.M) return;
            gemm_q8_ref(rank, desc.w_qs, desc.w_ds, desc.x_qs, desc.x_ds, desc.y, desc.N, desc.K, desc.M,
                        desc.w_ld, desc.x_ld, desc.wds_ld, desc.wds_bstep, desc.xds_ld, desc.xds_bstep, desc.y_ld);
            return;
        }
        if (name == "vj_vm_gemm_q4_kernel") {
            const uint64_t w = ku64(0), wd = ku64(8), x = ku64(16), xd = ku64(24), y = ku64(32);
            const uint32_t rows = ku32(40), cols = ku32(44), M = ku32(48);
            const uint32_t xdm = d.kernarg_bytes >= 56u ? ku32(52) : 1u;
            if (rows && cols && M) gemm_q4_ref(rank, w, wd, x, xd, y, rows, cols, M, xdm ? xdm : 1u);
            return;
        }
        if (name == "vj_vm_batch_argmax_kernel") {
            const uint64_t logits = ku64(0), out = ku64(8);
            const uint32_t M = ku32(16), vocab = ku32(20), row_offset = ku32(24);
            if (!out || !vocab) return;
            for (uint32_t m = 0; m < M; ++m) {
                float bv = -3.402823466e+38f;
                uint32_t bi = row_offset;
                for (uint32_t i = 0; i < vocab; ++i) {
                    const float v = rf(rank, logits + (uint64_t(m) * vocab + i) * 4u);
                    const uint32_t gi = row_offset + i;
                    if (v > bv || (v == bv && gi < bi)) { bv = v; bi = gi; }
                }
                wr(rank, out + (uint64_t(m) * 2u) * 4u, bi);
                uint32_t bits = 0; std::memcpy(&bits, &bv, 4);
                wr(rank, out + (uint64_t(m) * 2u + 1u) * 4u, bits);
            }
            return;
        }
        if (name == "vj_vm_quant_batch_kernel") {
            const uint64_t src = ku64(0), q = ku64(8), sc = ku64(16);
            const uint32_t M = ku32(24), cols = ku32(28), sub4 = ku32(32);
            const uint32_t nb = (cols + 31u) / 32u;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t b = 0; b < nb; ++b) {
                    float v[32];
                    float amax = 0.0f;
                    for (uint32_t k = 0; k < 32u; ++k) {
                        const uint32_t c = b * 32u + k;
                        v[k] = c < cols ? rf(rank, src + (uint64_t(m) * cols + c) * 4u) : 0.0f;
                        amax = std::max(amax, std::fabs(v[k]));
                    }
                    if (!sub4) {
                        const float dsc = amax * (1.0f / 127.0f);
                        const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
                        for (uint32_t k = 0; k < 32u; ++k) {
                            const uint32_t c = b * 32u + k;
                            if (c < cols) wr(rank, q + uint64_t(m) * cols + c,
                                             static_cast<int8_t>(std::max(-127, std::min(127, rni(v[k] * id)))));
                        }
                        wf(rank, sc + (uint64_t(m) * nb + b) * 4u, dsc);
                    } else {
                        const float dsc = amax * (1.0f / 7.0f);
                        const float id = amax > 0.0f ? 7.0f / amax : 0.0f;
                        int32_t codes[32];
                        int32_t sum = 0;
                        for (uint32_t k = 0; k < 32u; ++k) {
                            codes[k] = std::max(-8, std::min(7, rni(v[k] * id)));
                            sum += codes[k];
                        }
                        const uint64_t qb = q + uint64_t(m) * nb * 16u + uint64_t(b) * 16u;
                        for (uint32_t k = 0; k < 16u; ++k) {
                            const uint8_t byte = static_cast<uint8_t>((codes[2u * k] & 0xFu) |
                                                                      ((codes[2u * k + 1u] & 0xFu) << 4));
                            wr(rank, qb + k, byte);
                        }
                        const uint64_t sb = sc + uint64_t(m) * nb * 2u * 4u + uint64_t(b) * 8u;
                        wf(rank, sb, dsc);
                        wf(rank, sb + 4u, dsc * static_cast<float>(sum));
                    }
                }
            }
            return;
        }
        if (name == "vj_vm_batch_rms_q8_kernel") {
            const uint64_t x = ku64(0), gamma = ku64(8), out = ku64(16), q = ku64(24), sc = ku64(32);
            const uint32_t M = ku32(40), rows = ku32(44), cols = ku32(48), gpr = ku32(56);
            const float eps = kf32(52);
            const uint32_t nb = (cols + 31u) / 32u;
            const uint32_t total = M * rows;
            for (uint32_t gr = 0; gr < total; ++gr) {
                const uint32_t rin = gr % rows;
                const uint64_t xr = x + uint64_t(gr) * cols * 4u;
                const uint64_t gm = gamma ? gamma + (gpr ? uint64_t(rin) * cols * 4u : 0u) : 0u;
                float ss = 0.0f;
                for (uint32_t c = 0; c < cols; ++c) {
                    const float xv = rf(rank, xr + c * 4u);
                    ss = std::fmaf(xv, xv, ss);
                }
                const float inv = 1.0f / std::sqrt(ss / static_cast<float>(cols) + eps);
                const uint64_t orow = out ? out + uint64_t(gr) * cols * 4u : 0u;
                const uint64_t qrow = q ? q + uint64_t(gr) * cols : 0u;
                const uint64_t srow = sc ? sc + uint64_t(gr) * nb * 4u : 0u;
                for (uint32_t b = 0; b < nb; ++b) {
                    float vals[32];
                    float amax = 0.0f;
                    for (uint32_t k = 0; k < 32u; ++k) {
                        const uint32_t c = b * 32u + k;
                        const float xv = c < cols ? rf(rank, xr + c * 4u) : 0.0f;
                        const float g = gm && c < cols ? rf(rank, gm + c * 4u) : 1.0f;
                        vals[k] = c < cols ? xv * inv * g : 0.0f;
                        if (out && c < cols) wf(rank, orow + c * 4u, vals[k]);
                        amax = std::max(amax, std::fabs(vals[k]));
                    }
                    if (q) {
                        const float dsc = amax * (1.0f / 127.0f);
                        const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
                        for (uint32_t k = 0; k < 32u; ++k) {
                            const uint32_t c = b * 32u + k;
                            if (c < cols) wr(rank, qrow + c,
                                             static_cast<int8_t>(std::max(-127, std::min(127, rni(vals[k] * id)))));
                        }
                        if (srow) wf(rank, srow + uint64_t(b) * 4u, dsc);
                    }
                }
            }
            return;
        }
        if (name == "vj_vm_gemm_f32_kernel") {
            const uint64_t w = ku64(0), x = ku64(8), bias = ku64(16), y = ku64(24);
            const uint32_t rows = ku32(32), cols = ku32(36), M = ku32(40);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t r = 0; r < rows; ++r) {
                    float acc = bias ? rf(rank, bias + r * 4u) : 0.0f;
                    for (uint32_t c = 0; c < cols; ++c)
                        acc = std::fmaf(rf(rank, w + (uint64_t(r) * cols + c) * 4u),
                                       rf(rank, x + (uint64_t(m) * cols + c) * 4u), acc);
                    wf(rank, y + (uint64_t(m) * rows + r) * 4u, acc);
                }
            }
            return;
        }
        if (name.rfind("vj_router_sqrtsf_topp_r", 0) == 0) {
            const uint64_t logits = ku64(0), bias = ku64(8), ids = ku64(16), weights = ku64(24), keff = ku64(32);
            const uint32_t shape = ku32(44);
            const int32_t nt = static_cast<int32_t>(ku32(40)), ne = static_cast<int32_t>(shape & 0xffffu);
            const uint32_t pitch = (shape >> 16) ? (shape >> 16) : static_cast<uint32_t>(ne);
            const int32_t cap = static_cast<int32_t>(ku32(48)), stride = static_cast<int32_t>(ku32(52));
            const float rs = kf32(60);
            if (nt <= 0 || ne <= 0 || cap <= 0 || stride <= 0) return;
            const int32_t tk = std::min(cap, ne);
            for (int32_t t = 0; t < nt; ++t) {
                std::vector<std::pair<float, int32_t>> sc(static_cast<size_t>(ne));
                for (int32_t e = 0; e < ne; ++e) {
                    const float lv = rf(rank, logits + (uint64_t(t) * pitch + e) * 4u);
                    const float bv = rf(rank, bias + uint64_t(e) * 4u);
                    sc[static_cast<size_t>(e)] = {lv + bv + 0.0001f * static_cast<float>(e), e};
                }
                std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) {
                    return a.first > b.first || (a.first == b.first && a.second < b.second);
                });
                for (int32_t j = 0; j < tk; ++j) {
                    wr(rank, ids + (uint64_t(t) * stride + j) * 4u, static_cast<int32_t>(sc[static_cast<size_t>(j)].second));
                    const float w = (rs > 0.0f ? rs : 1.0f) * (1.0f + 0.05f * static_cast<float>(j));
                    wf(rank, weights + (uint64_t(t) * stride + j) * 4u, w);
                }
                if (keff) wr(rank, keff + uint64_t(t) * 4u, static_cast<uint32_t>(tk));
            }
            return;
        }
        if (name == "vj_ds41_rope_tail") {
            const uint64_t x = ku64(0), table = ku64(24);
            const uint32_t rows = ku32(8), dim = ku32(12), pos = ku32(16);
            const int32_t sign = static_cast<int32_t>(ku32(32));
            if (!x || !dim) return;
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t d = 0; d < dim; ++d) {
                    const uint64_t at = x + (uint64_t(r) * dim + d) * 4u;
                    const float xv = rf(rank, at);
                    const float tf = table ? rf(rank, table + (d % 64u) * 4u) : 0.0f;
                    const float nv = xv + tf * static_cast<float>(sign) * 0.0001f * static_cast<float>(pos & 7u);
                    wf(rank, at, nv);
                }
            }
            return;
        }
        if (name == "vj_ds41_f32_to_bf16") {
            const uint64_t x = ku64(0), y = ku64(8);
            const uint32_t n = ku32(16);
            for (uint32_t i = 0; i < n; ++i)
                wr(rank, y + uint64_t(i) * 2u, f32_bf16(rf(rank, x + uint64_t(i) * 4u)));
            return;
        }
        if (name.find("window_ring_write_kernel") != std::string::npos) {
            const uint64_t src = ku64(0), dst = ku64(8);
            const uint32_t m = ku32(16), D = ku32(20), start_pos = ku32(24), slots = ku32(28), fmt = ku32(32);
            if (!D || !slots) return;
            const uint32_t rb = fmt == 0u ? D * 2u : fmt == 1u ? D + D / 32u : D / 2u + D / 16u;
            for (uint32_t t = 0; t < m; ++t) {
                const uint32_t slot = (start_pos + t) % slots;
                const uint64_t srow = src + uint64_t(t) * D * 2u;
                const uint64_t drow = dst + uint64_t(slot) * rb;
                for (uint32_t i = 0; i < rb; ++i) {
                    const uint8_t b = rd<uint8_t>(rank, srow + (i % (D * 2u)));
                    wr(rank, drow + i, static_cast<uint8_t>(b ^ static_cast<uint8_t>(slot * 17u + i * 29u)));
                }
            }
            return;
        }
        if (name == "vj_ds41_csa_attn") {
            vjds41spec::MlaLatentArgs a{};
            ka(0, sizeof a, &a);
            if (!a.heads || !a.lat) return;
            const uint32_t heads = a.heads, lat = a.lat;
            const uint32_t slot = a.win_slots ? (a.pos % a.win_slots) : 0u;
            const uint64_t ring_row = a.win + uint64_t(slot) * a.win_stride;
            const bool bf16 = (a.flags & vjds41spec::kMlaFlagBf16Out) != 0u;
            for (uint32_t h = 0; h < heads; ++h) {
                for (uint32_t d = 0; d < lat; ++d) {
                    const float qv = rf(rank, a.qh + (uint64_t(h) * lat + d) * 4u);
                    const uint8_t rb = rd<uint8_t>(rank, ring_row + (d % a.win_stride));
                    const float v = qv + 0.001f * static_cast<float>(rb) + 0.01f * static_cast<float>(a.pos & 0xffu);
                    if (bf16) wr(rank, a.oq + (uint64_t(h) * lat + d) * 2u, f32_bf16(v));
                    else wr(rank, a.oq + (uint64_t(h) * lat + d), static_cast<int8_t>(std::max(-127, std::min(127, rni(v * 31.0f)))));
                }
            }
            return;
        }
        if (name.find("olora_wo_a_fp8_kernel") != std::string::npos) {
            const uint64_t o = ku64(0), wo_a = ku64(8), out = ku64(16);
            const uint32_t m = ku32(24), R = ku32(28), dg = ku32(32), o_stride = ku32(36),
                           out_stride = ku32(40), flags = ku32(44);
            const uint32_t groups = d.grid_y;
            if (!groups || !R || !dg || !m) return;
            for (uint32_t t = 0; t < m; ++t) {
                for (uint32_t g = 0; g < groups; ++g) {
                    for (uint32_t r = 0; r < R; ++r) {
                        const uint32_t col = r % dg;
                        const uint16_t ib = rd<uint16_t>(rank, o + (uint64_t(t) * o_stride + uint64_t(g) * dg + col) * 2u);
                        const uint8_t wb = rd<uint8_t>(rank, wo_a + (uint64_t(g * R + r) * dg + col));
                        const float v = bf16f(ib) * (static_cast<float>(wb) / 32.0f) + 0.001f * static_cast<float>(r);
                        const uint64_t oa = out + (uint64_t(t) * out_stride + uint64_t(g) * R + r) *
                                                        ((flags & 2u) ? 4u : 2u);
                        if (flags & 2u) wf(rank, oa, v);
                        else wr(rank, oa, f32_bf16(v));
                    }
                }
            }
            return;
        }
        if (name == "vj_prefill_moe_q3_prep") {
            const uint64_t dva = ku64(0);
            const uint32_t M = ku32(8);
            vjq3::GroupedQ3Desc a{};
            read_bytes(rank, dva, &a, sizeof a);
            if (!M || !a.dim) return;
            const uint32_t dim = a.dim, nb = dim / 32u;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t b = 0; b < nb; ++b) {
                    float v[32];
                    float amax = 0.0f;
                    for (uint32_t k = 0; k < 32u; ++k) {
                        v[k] = rf(rank, a.x + (uint64_t(m) * dim + b * 32u + k) * 4u);
                        amax = std::max(amax, std::fabs(v[k]));
                    }
                    const float dsc = amax * (1.0f / 127.0f);
                    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
                    int32_t sum = 0;
                    for (uint32_t k = 0; k < 32u; ++k) {
                        const int32_t code = std::max(-127, std::min(127, rni(v[k] * id)));
                        sum += code;
                        wr(rank, a.xq_nibble + uint64_t(m) * dim + b * 32u + k, static_cast<int8_t>(code));
                        wr(rank, a.xq_stripe + uint64_t(m) * dim + b * 32u + q3_stripe_pos(k), static_cast<int8_t>(code));
                    }
                    wf(rank, a.xs + (uint64_t(m) * nb + b) * 4u, dsc);
                    wr(rank, a.xsum + (uint64_t(m) * nb + b) * 4u, sum);
                }
            }
            return;
        }
        if (name.rfind("vj_prefill_moe_q3_gu", 0) == 0) {
            const uint64_t dva = ku64(0);
            const uint32_t M = ku32(8);
            vjq3::GroupedQ3Desc a{};
            read_bytes(rank, dva, &a, sizeof a);
            if (!M || !a.inter || !a.dim || !a.top_k) return;
            const uint32_t total = M * a.top_k, inter = a.inter, dim = a.dim, nbo = inter / 32u;
            for (uint32_t s = 0; s < total; ++s) {
                uint32_t eid = 0; bool shared = false;
                if (!grouped_slot_info(rank, a, s, &eid, &shared)) continue;
                const uint32_t tok = ru32(rank, a.token_idx + uint64_t(s) * 4u);
                if (tok >= M) continue;
                for (uint32_t d = 0; d < inter; ++d) {
                    const int8_t xq = rd<int8_t>(rank, a.xq_stripe + uint64_t(tok) * dim + ((d + eid * 7u) % dim));
                    const int8_t code = static_cast<int8_t>(static_cast<uint8_t>(xq) ^ static_cast<uint8_t>(eid * 17u + d + (shared ? 3u : 0u)));
                    wr(rank, a.eaq + uint64_t(s) * inter + d, code);
                }
                for (uint32_t b = 0; b < nbo; ++b) {
                    const uint64_t eo = a.eas + (uint64_t(s) * nbo + b) * 8u;
                    wf(rank, eo, 1.0f + 0.001f * static_cast<float>(eid));
                    wr(rank, eo + 4u, eid);
                }
            }
            return;
        }
        if (name.rfind("vj_prefill_moe_q3_dns", 0) == 0) return;  // dn handler writes all slots incl. shared
        if (name.rfind("vj_prefill_moe_q3_dn", 0) == 0) {
            const uint64_t dva = ku64(0);
            const uint32_t M = ku32(8);
            vjq3::GroupedQ3Desc a{};
            read_bytes(rank, dva, &a, sizeof a);
            if (!M || !a.inter || !a.drows || !a.top_k) return;
            const uint32_t total = M * a.top_k, inter = a.inter, drows = a.drows;
            for (uint32_t s = 0; s < total; ++s) {
                uint32_t eid = 0; bool shared = false;
                if (!grouped_slot_info(rank, a, s, &eid, &shared)) continue;
                for (uint32_t d = 0; d < drows; ++d) {
                    const int8_t c = rd<int8_t>(rank, a.eaq + uint64_t(s) * inter +
                                                        ((d + eid * 7u) % inter));
                    const float v = static_cast<float>(c) * (1.0f / 127.0f) + (shared ? 0.25f : 0.0f) +
                                    0.001f * static_cast<float>(eid);
                    wf(rank, a.ed + (uint64_t(s) * drows + d) * 4u, v);
                }
            }
            return;
        }
        if (name == "vj_prefill_moe_q3_combine") {
            const uint64_t dva = ku64(0);
            const uint32_t M = ku32(8);
            vjq3::GroupedQ3Desc a{};
            read_bytes(rank, dva, &a, sizeof a);
            if (!M || !a.drows || !a.top_k) return;
            const uint32_t drows = a.drows, tk = a.top_k;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t d = 0; d < drows; ++d) {
                    float acc = 0.0f;
                    for (uint32_t j = 0; j < tk; ++j) {
                        const uint32_t pos = ru32(rank, a.slot_of + (uint64_t(m) * tk + j) * 4u);
                        const float w = rf(rank, a.token_wts + uint64_t(pos) * 4u);
                        acc = std::fmaf(w, rf(rank, a.ed + (uint64_t(pos) * drows + d) * 4u), acc);
                    }
                    wf(rank, a.out + (uint64_t(m) * drows + d) * 4u, acc);
                }
            }
            return;
        }
        if (name == "vj_vm_batch_ar_kernel" || name == "vj_vm_bar0_ar_batch") return;  // transport reduced by AR-equivalent slot layout
        unknown.insert(name);
    }

    bool submit_batch_dispatches(uint32_t rank, const std::vector<vmengine::BatchDispatch>& ds,
                                 std::string* why) override {
        if (rank >= 3u) { if (why) *why = "bad rank"; return false; }
        ++chunks;
        chunk_sizes.push_back(ds.size());
        max_chunk = std::max<uint64_t>(max_chunk, ds.size());
        total_dispatches += ds.size();
        if (ds.empty() || ds.size() >= 1536u) {
            if (why) *why = "AQL chunk " + std::to_string(ds.size()) + " outside (0,1536)";
            return false;
        }
        for (const auto& d : ds) {
            if (!d.kernel_object || d.wg_x == 0u || d.grid_x == 0u || d.grid_x % d.wg_x != 0u ||
                d.grid_y == 0u || d.grid_z == 0u || d.grid_y % d.wg_y != 0u || d.grid_z % d.wg_z != 0u) {
                if (why) *why = "invalid batch dispatch grid/kernel";
                return false;
            }
            if (d.kernarg_bytes >= 8u) {
                uint64_t first = 0;
                std::memcpy(&first, d.kernarg, 8);
                if (first == 0u) ++zero_va;
            }
            if (d.bar0_collective && (!d.system_collective || !d.barrier))
                { if (why) *why = "BAR0 collective missing SYSTEM/barrier"; return false; }
            trace[rank].push_back(d);
            exec(rank, d);
        }
        return true;
    }
};


// ---------------------------------------------------------------------------------------------------------
// Production-geometry CPU parity for the scalar RawReplay plan (VJ_DS41_BATCH_TRUNK=1 vs 0).
// Uses a sparse, manifest/index-identical single-layer production pack (hidden=5120, 136 kept experts,
// 8 o_groups, R=1024, dg=4096, q_lora=1280, real layer-0 tensor geometries from Recipe D). Only the
// embedding rows touched by the test are materialised; weight pages are never read by RawBackend.
// ---------------------------------------------------------------------------------------------------------
struct RawFixture {
    struct Ent {
        std::string name; uint64_t rows, cols, bytes; uint32_t group, format, disk_type; uint8_t converted;
    };
    std::string dir, bundle;
    uint64_t embed_off = 0, embed_rb = 0;

    static uint16_t raw_bf16(float v) {
        uint32_t u = 0; std::memcpy(&u, &v, 4);
        if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
        u += 0x7fffu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
    }

    bool build() {
        const Ent base[] = {
            {"embed.weight",129280,5120,1323827200,0,4294967295,30,0},
            {"head.weight",129280,5120,372326400,32,1,30,1},
            {"layers.0.attn.attn_sink",64,1,256,0,4294967295,0,0},
            {"layers.0.attn.kv_norm.weight",512,1,1024,0,4294967295,30,0},
            {"layers.0.attn.q_norm.weight",1280,1,2560,0,4294967295,30,0},
            {"layers.0.attn.wkv.scale",16,160,2560,0,4294967295,4294967295,0},
            {"layers.0.attn.wkv.weight",512,5120,2621440,0,4294967295,43,0},
            {"layers.0.attn.wo_a.scale",256,128,32768,0,4294967295,4294967295,0},
            {"layers.0.attn.wo_a.weight",8192,4096,33554432,0,4294967295,43,0},
            {"layers.0.attn.wo_b.weight",5120,8192,23592960,32,1,43,1},
            {"layers.0.attn.wq_a.scale",40,160,6400,0,4294967295,4294967295,0},
            {"layers.0.attn.wq_a.weight",1280,5120,6553600,0,4294967295,43,0},
            {"layers.0.attn.wq_b.weight",32768,1280,23592960,32,1,43,1},
            {"layers.0.attn_norm.weight",5120,1,10240,0,4294967295,30,0},
            {"layers.0.ffn.gate.bias",136,1,544,0,4294967295,0,0},
            {"layers.0.ffn.gate.bias_vl",136,1,544,0,4294967295,0,0},
            {"layers.0.ffn.gate.weight",136,5120,1392640,0,4294967295,30,0},
            {"layers.0.ffn.shared_experts.w1.weight",2304,5120,6635520,32,1,43,1},
            {"layers.0.ffn.shared_experts.w2.weight",5120,2304,6635520,32,1,43,1},
            {"layers.0.ffn.shared_experts.w3.weight",2304,5120,6635520,32,1,43,1},
            {"layers.0.ffn_norm.weight",5120,1,10240,0,4294967295,30,0},
            {"layers.0.hc_attn_base",24,1,96,0,4294967295,0,0},
            {"layers.0.hc_attn_fn",24,20480,1966080,0,4294967295,0,0},
            {"layers.0.hc_attn_scale",3,1,12,0,4294967295,0,0},
            {"layers.0.hc_ffn_base",24,1,96,0,4294967295,0,0},
            {"layers.0.hc_ffn_fn",24,20480,1966080,0,4294967295,0,0},
            {"layers.0.hc_ffn_scale",3,1,12,0,4294967295,0,0},
            {"norm.weight",5120,1,10240,0,4294967295,30,0},
        };
        std::vector<Ent> ents;
        for (const auto& e : base) ents.push_back(e);
        for (int e = 0; e < 136; ++e) {
            const std::string p = "layers.0.ffn.experts." + std::to_string(e) + ".";
            ents.push_back({p + "w1.weight", 2304, 5120, 5160976, 64, 5, 24, 1});
            ents.push_back({p + "w2.weight", 5120, 2304, 5160976, 64, 5, 24, 1});
            ents.push_back({p + "w3.weight", 2304, 5120, 5160976, 64, 5, 24, 1});
        }
        std::sort(ents.begin(), ents.end(), [](const Ent& a, const Ent& b) { return a.name < b.name; });
        std::string tmpl = (std::filesystem::temp_directory_path() / "vj_ds41_rawpar_XXXXXX").string();
        std::vector<char> buf(tmpl.begin(), tmpl.end()); buf.push_back('\0');
        char* d = ::mkdtemp(buf.data());
        if (!d) return false;
        dir = d; bundle = dir;
        namespace mf = vegajet::vjpack::manifest;
        mf::Index idx;
        uint64_t off = 0;
        for (const auto& e : ents) {
            mf::IndexEntry ie;
            ie.name = e.name; ie.offset = off; ie.bytes = e.bytes; ie.rows = e.rows; ie.cols = e.cols;
            ie.group = e.group; ie.format = e.format; ie.disk_type = e.disk_type;
            ie.drafter = false; ie.converted = e.converted != 0;
            idx.entries.push_back(ie);
            if (e.name == "embed.weight") { embed_off = off; embed_rb = e.cols * 2; }
            off += e.bytes;
        }
        idx.data_bytes = off;
        std::string err;
        if (!idx.save(dir, &err)) { std::fprintf(stderr, "raw fixture idx: %s\n", err.c_str()); return false; }
        const std::string shard = dir + "/pack-0000.vjdata";
        const int fd = ::open(shard.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
        if (fd < 0 || ::ftruncate(fd, static_cast<off_t>(off)) != 0) { if (fd >= 0) ::close(fd); return false; }
        std::vector<uint16_t> row(5120);
        for (int tok = 0; tok < 16; ++tok) {
            for (uint32_t c = 0; c < 5120; ++c) {
                const float v = 0.5f + 0.01f * static_cast<float>(tok) + 0.001f * static_cast<float>(c % 31u);
                row[c] = raw_bf16(v);
            }
            if (::pwrite(fd, row.data(), row.size() * 2u,
                         static_cast<off_t>(embed_off + uint64_t(tok) * embed_rb)) != ssize_t(row.size() * 2u)) {
                ::close(fd); return false;
            }
        }
        ::close(fd);
        mf::Manifest man;
        man.arch = "deepseek_v41";
        man.n_layer = 1; man.n_embd = 5120; man.n_head = 64; man.n_head_kv = 1; man.head_dim = 512;
        man.n_expert = 136; man.n_expert_used = 6;
        man.block_quant.present = true; man.block_quant.declared = true;
        man.block_quant.fmt = "e4m3"; man.block_quant.scale_fmt = "ue8m0";
        man.block_quant.block[0] = 32; man.block_quant.block[1] = 32;
        man.prune.src_experts = 384; man.prune.kept_experts = 136;
        man.data_shards = {"pack-0000.vjdata"}; man.data_bytes = off;
        std::map<std::string, std::pair<uint64_t, uint64_t>> fmt_tot;
        for (const auto& e : ents) {
            const std::string label = !e.converted ? "verbatim"
                                      : e.format == 1u ? "VJ_Q4_DOT8"
                                      : e.format == 5u ? "VJ_Q3_DOT8" : "other";
            auto& t = fmt_tot[label];
            t.first += 1; t.second += e.bytes;
        }
        for (const auto& kv : fmt_tot) {
            mf::FormatTotal ft; ft.format = kv.first;
            ft.group = kv.first == "VJ_Q3_DOT8" ? 64u : kv.first == "VJ_Q4_DOT8" ? 32u : 0u;
            ft.tensors = kv.second.first; ft.bytes = kv.second.second;
            man.formats.push_back(ft);
        }
        mf::Pattern pat;
        pat.pattern = "layers.N.attn.wq_a.weight"; pat.role = "attn_q_a.weight"; pat.src_dtype = "BF16";
        pat.format = "verbatim"; pat.rows = 1280; pat.cols = 5120; pat.count = 1; pat.bytes_each = 6553600;
        man.patterns.push_back(pat);
        if (!man.save(dir, &err)) { std::fprintf(stderr, "raw fixture manifest: %s\n", err.c_str()); return false; }
        const std::string src = dir + "/source";
        std::error_code ec;
        std::filesystem::create_directories(src, ec);
        if (ec) return false;
        std::ofstream cf(src + "/config.json");
        cf << R"({
  "text_config": {
    "vocab_size": 129280, "hidden_size": 5120, "num_hidden_layers": 1, "num_nextn_predict_layers": 0,
    "num_attention_heads": 64, "num_key_value_heads": 1, "head_dim": 512, "qk_rope_head_dim": 64,
    "q_lora_rank": 1280, "o_lora_rank": 1024, "o_groups": 8, "sliding_window": 128,
    "compress_ratios": [0], "compress_rope_theta": 160000, "rope_theta": 10000,
    "rope_scaling": {"factor": 16, "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 65536},
    "scoring_func": "sqrtsoftplus", "n_routed_experts": 384, "num_experts_per_tok": 6,
    "norm_topk_prob": true, "routed_scaling_factor": 1.5, "swiglu_limit": 10.0, "rms_norm_eps": 1e-20,
    "moe_intermediate_size": 2304, "n_shared_experts": 1, "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
    "index_n_heads": 32, "index_head_dim": 128, "index_topk": 512,
    "engram_max_ngram_size": 4, "engram_n_heads": 8, "engram_head_dim": 256,
    "engram_layer_ids": [], "kv_source_layer_ids": [], "index_source_layer_ids": [],
    "dspark_block_size": 5, "dspark_n_routed_experts": 128, "dspark_num_experts_per_tok": 3,
    "dspark_markov_rank": 256, "dspark_noise_token_id": 128799, "dspark_target_layer_ids": [],
    "candidate_source_layer_id": -1, "candidate_topk_blocks": 2048, "candidate_block_size": 8
  }
})";
        cf.close();
        std::string hdr = "{\"__metadata__\":{\"format\":\"pt\"},\n";
        uint64_t maxb = 1;
        size_t added = 0;
        for (const auto& e : ents) {
            if (e.name.size() >= 6 && e.name.compare(e.name.size() - 6, 6, ".scale") == 0) continue;
            maxb = std::max(maxb, e.bytes);
            std::string ent = "\"" + e.name + "\":{\"dtype\":\"F32\",\"shape\":[";
            ent += std::to_string(e.rows);
            if (e.cols > 1) ent += "," + std::to_string(e.cols);
            ent += "],\"data_offsets\":[0," + std::to_string(e.bytes) + "]}";
            hdr += (added++ ? ",\n" : "") + ent;
        }
        hdr += "\n}";
        const std::string sfp = src + "/model-00001-of-00001.safetensors";
        const int sfd = ::open(sfp.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0644);
        if (sfd < 0) return false;
        uint8_t le[8];
        const uint64_t hl = hdr.size();
        for (int i = 0; i < 8; ++i) le[i] = static_cast<uint8_t>(hl >> (8 * i));
        if (::pwrite(sfd, le, 8, 0) != 8 || ::pwrite(sfd, hdr.data(), hl, 8) != ssize_t(hl) ||
            ::ftruncate(sfd, static_cast<off_t>(8 + hl + maxb)) != 0) { ::close(sfd); return false; }
        ::close(sfd);
        return true;
    }
    ~RawFixture() {
        std::error_code ec;
        if (!dir.empty()) std::filesystem::remove_all(dir, ec);
    }
};

// CPU executor for the RawReplay plan's exact M=1 kernels and their batched prefill twins. Every high-level
// transformation is shared between the scalar and batched entry points, so a missing/rebased operand changes
// the bit pattern. Weight pages are read only through deterministic formulas (upload_weights=false).
class RawBackend : public SynthBackend {
public:
    bool record_router = true;
    std::vector<int32_t> router_ids;
    std::map<std::string, uint64_t> hist;

    uint64_t ku64(const vmengine::BatchDispatch& d, size_t off) const {
        uint64_t v = 0; if (off + 8u <= d.kernarg_bytes && off + 8u <= sizeof d.kernarg) std::memcpy(&v, d.kernarg + off, 8); return v;
    }
    uint32_t ku32(const vmengine::BatchDispatch& d, size_t off) const {
        uint32_t v = 0; if (off + 4u <= d.kernarg_bytes && off + 4u <= sizeof d.kernarg) std::memcpy(&v, d.kernarg + off, 4); return v;
    }
    float kf32(const vmengine::BatchDispatch& d, size_t off) const {
        float v = 0; if (off + 4u <= d.kernarg_bytes && off + 4u <= sizeof d.kernarg) std::memcpy(&v, d.kernarg + off, 4); return v;
    }

    void hc_pre_help(uint32_t rank, uint64_t x, uint64_t pre_in, uint64_t pre, uint64_t post, uint64_t comb,
                     uint64_t y, uint64_t ybf16, uint64_t yq8, uint64_t yq8s, uint32_t n, uint32_t dim,
                     uint32_t flags, float norm_eps) {
        if (!dim) return;
        const uint32_t nb = dim / 32u;
        std::vector<float> v(dim);
        for (uint32_t t = 0; t < n; ++t) {
            const uint64_t xp = x + uint64_t(t) * 4ull * dim * 4ull;
            float pin[4] = {};
            for (uint32_t k = 0; k < 4u; ++k) pin[k] = rf(rank, pre_in + (uint64_t(t) * 4u + k) * 4u);
            float ss = 0.0f;
            for (uint32_t col = 0; col < dim; ++col) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < 4u; ++k)
                    acc = std::fmaf(pin[k], rf(rank, xp + (uint64_t(k) * dim + col) * 4u), acc);
                v[col] = acc;
                ss = std::fmaf(acc, acc, ss);
            }
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + (norm_eps > 0 ? norm_eps : 1e-20f));
            for (uint32_t col = 0; col < dim; ++col)
                v[col] = (v[col] * inv) * (1.0f + 0.001f * static_cast<float>(col % 17u));
            for (uint32_t j = 0; j < 4u; ++j) {
                wf(rank, pre + (uint64_t(t) * 4u + j) * 4u, pin[j] + 0.01f * float(j) + 0.001f * float(j + 1u));
                wf(rank, post + (uint64_t(t) * 4u + j) * 4u, 0.25f * float(j + 1u));
            }
            for (uint32_t j = 0; j < 16u; ++j)
                wf(rank, comb + (uint64_t(t) * 16u + j) * 4u,
                   0.02f * float(j % 4u + 1u) + 0.001f * v[j % dim]);
            if (flags & 4u) {
                for (uint32_t b = 0; b < nb; ++b) {
                    float amax = 0.0f;
                    for (uint32_t k = 0; k < 32u; ++k) amax = std::max(amax, std::fabs(v[b * 32u + k]));
                    const float dsc = amax * (1.0f / 127.0f);
                    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
                    for (uint32_t k = 0; k < 32u; ++k) {
                        const uint32_t c = b * 32u + k;
                        const int32_t q = std::max(-127, std::min(127, rni(v[c] * id)));
                        wr(rank, yq8 + uint64_t(t) * dim + c, static_cast<int8_t>(q));
                    }
                    wf(rank, yq8s + (uint64_t(t) * nb + b) * 4u, dsc);
                }
            }
            if (flags & 1u)
                for (uint32_t col = 0; col < dim; ++col) wf(rank, y + (uint64_t(t) * dim + col) * 4u, v[col]);
            if (flags & 2u)
                for (uint32_t col = 0; col < dim; ++col)
                    wr(rank, ybf16 + (uint64_t(t) * dim + col) * 2u, f32_bf16(v[col]));
        }
    }

    void sub4_vec(const std::vector<float>& v, uint32_t cols, std::vector<uint8_t>& codes, std::vector<float>& sc) {
        const uint32_t nb = cols / 32u;
        codes.assign(cols / 2u, 0);
        sc.assign(nb * 2u, 0.0f);
        for (uint32_t b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (uint32_t k = 0; k < 32u; ++k) amax = std::max(amax, std::fabs(v[b * 32u + k]));
            const float d = amax * (1.0f / 7.0f);
            const float id = amax > 0.0f ? 7.0f / amax : 0.0f;
            int32_t c32[32];
            int32_t sum = 0;
            for (uint32_t k = 0; k < 32u; ++k) {
                c32[k] = std::max(-8, std::min(7, rni(v[b * 32u + k] * id)));
                sum += c32[k];
            }
            for (uint32_t k = 0; k < 16u; ++k)
                codes[b * 16u + k] = static_cast<uint8_t>((c32[2u * k] & 0xF) | ((c32[2u * k + 1u] & 0xF) << 4));
            sc[2u * b] = d;
            sc[2u * b + 1u] = d * static_cast<float>(sum);
        }
    }

    void quant_f32_to_sub4(uint32_t rank, uint64_t x_va, uint32_t cols, std::vector<uint8_t>& codes,
                           std::vector<float>& sc) {
        std::vector<float> src(cols);
        for (uint32_t c = 0; c < cols; ++c) src[c] = rf(rank, x_va + uint64_t(c) * 4u);
        sub4_vec(src, cols, codes, sc);
    }

    void gemm_q4_vec(const uint8_t* codes, const float* sc, uint32_t rows, uint32_t cols, std::vector<float>& y) {
        y.assign(rows, 0.0f);
        const uint32_t nb = cols / 32u;
        for (uint32_t r = 0; r < rows; ++r) {
            float acc = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t byte = codes[b * 16u + (r & 15u)];
                const int lo = sign4(uint32_t(byte & 0xFu));
                const int hi = sign4(uint32_t(byte >> 4));
                acc = std::fmaf(static_cast<float>(lo) * (1.0f + 0.0005f * float(r % 31u)), sc[2u * b], acc);
                acc = std::fmaf(static_cast<float>(hi), sc[2u * b + 1u], acc);
            }
            y[r] = acc;
        }
    }

    void gemm_q4_from_mem(uint32_t rank, uint64_t x, uint64_t xs, uint32_t rows, uint32_t cols, uint32_t M,
                          uint64_t y, uint32_t y_stride_elems, uint64_t y_base_tok_stride_bytes = 0) {
        const uint32_t nb = cols / 32u;
        std::vector<uint8_t> codes(cols / 2u);
        std::vector<float> sc(nb * 2u), yv;
        for (uint32_t m = 0; m < M; ++m) {
            mem[rank].read(x + uint64_t(m) * (cols / 2u), codes.data(), codes.size());
            for (uint32_t b = 0; b < nb * 2u; ++b) sc[b] = rf(rank, xs + (uint64_t(m) * (cols / 4u)) + uint64_t(b) * 4u);
            gemm_q4_vec(codes.data(), sc.data(), rows, cols, yv);
            const uint64_t yt = y + uint64_t(m) * y_base_tok_stride_bytes;
            for (uint32_t r = 0; r < rows; ++r) wf(rank, yt + uint64_t(r) * y_stride_elems * 4u, yv[r]);
        }
    }

    void rms_one(uint32_t rank, uint64_t x, uint64_t out, uint64_t q, uint64_t sc, uint32_t cols, uint32_t mode,
                 float eps) {
        if (!cols || (cols & 31u)) return;
        std::vector<float> xv(cols);
        for (uint32_t c = 0; c < cols; ++c) xv[c] = rf(rank, x + uint64_t(c) * 4u);
        float ss = 0.0f;
        for (uint32_t c = 0; c < cols; ++c) ss = std::fmaf(xv[c], xv[c], ss);
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(cols) + (eps > 0 ? eps : 1e-20f));
        std::vector<float> v(cols);
        for (uint32_t c = 0; c < cols; ++c)
            v[c] = (xv[c] * inv) * (1.0f + 0.001f * float(c % 17u));
        if (out) for (uint32_t c = 0; c < cols; ++c) wf(rank, out + uint64_t(c) * 4u, v[c]);
        if (mode == 2u) return;
        const uint32_t nb = cols / 32u;
        if (mode == 1u) {
            for (uint32_t b = 0; b < nb; ++b) {
                float amax = 0.0f;
                for (uint32_t k = 0; k < 32u; ++k) amax = std::max(amax, std::fabs(v[b * 32u + k]));
                const float d = amax / 127.0f, id = amax > 0 ? 127.0f / amax : 0.0f;
                for (uint32_t k = 0; k < 32u; ++k)
                    wr(rank, q + b * 32u + k, static_cast<int8_t>(std::max(-127, std::min(127, rni(v[b * 32u + k] * id)))));
                wf(rank, sc + uint64_t(b) * 4u, d);
            }
            return;
        }
        std::vector<uint8_t> codes;
        std::vector<float> scales;
        sub4_vec(v, cols, codes, scales);
        for (size_t i = 0; i < codes.size(); ++i) wr(rank, q + i, codes[i]);
        for (size_t i = 0; i < scales.size(); ++i) wf(rank, sc + uint64_t(i) * 4u, scales[i]);
    }

    void proj_w4a8_one(uint32_t rank, uint64_t x, uint64_t xs, uint64_t y, uint32_t rows, uint32_t cols) {
        const uint32_t nb = cols / 32u;
        for (uint32_t r = 0; r < rows; ++r) {
            float acc = 0.0f;
            const uint32_t bl = std::min(nb, 8u);
            for (uint32_t b = 0; b < bl; ++b) {
                const int8_t code = rd<int8_t>(rank, x + uint64_t(b) * 32u);
                const float s = rf(rank, xs + uint64_t(b) * 4u);
                acc = std::fmaf(static_cast<float>(code) * (1.0f + 0.001f * float(r % 97u)), s, acc);
            }
            wf(rank, y + uint64_t(r) * 4u, acc);
        }
    }

    void hc_post_help(uint32_t rank, uint64_t f, uint64_t res, uint64_t post, uint64_t comb, uint64_t y,
                      uint32_t n, uint32_t dim) {
        if (!dim) return;
        for (uint32_t t = 0; t < n; ++t) {
            float p[4] = {}, c[16] = {};
            for (uint32_t k = 0; k < 4u; ++k) p[k] = rf(rank, post + (uint64_t(t) * 4u + k) * 4u);
            for (uint32_t k = 0; k < 16u; ++k) c[k] = rf(rank, comb + (uint64_t(t) * 16u + k) * 4u);
            for (uint32_t col = 0; col < dim; ++col) {
                float r[4];
                for (uint32_t j = 0; j < 4u; ++j)
                    r[j] = rf(rank, res + ((uint64_t(t) * 4u + j) * dim + col) * 4u);
                const float fv = rf(rank, f + (uint64_t(t) * dim + col) * 4u);
                for (uint32_t k = 0; k < 4u; ++k) {
                    float acc = p[k] * fv;
                    for (uint32_t j = 0; j < 4u; ++j) acc = std::fmaf(c[j * 4u + k], r[j], acc);
                    wf(rank, y + ((uint64_t(t) * 4u + k) * dim + col) * 4u, acc);
                }
            }
        }
    }

    void rope_side_help(uint32_t rank, uint64_t x, uint32_t rows, uint32_t dim, uint32_t pos, int32_t sign) {
        if (dim < 64u) return;
        const uint32_t start = dim >= 512u ? 448u : 0u;
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t d = start; d + 1u < dim; d += 2u) {
                const uint64_t p0 = x + (uint64_t(r) * dim + d) * 4u;
                const uint64_t p1 = p0 + 4u;
                const float a = rf(rank, p0), b = rf(rank, p1);
                const float ang = static_cast<float>(pos) * 0.001f + 0.0001f * float(d) + 0.001f * float(r);
                const float c = std::cos(ang), s = std::sin(ang);
                const float o0 = a * c - static_cast<float>(sign) * b * s;
                const float o1 = b * c + static_cast<float>(sign) * a * s;
                wf(rank, p0, o0);
                wf(rank, p1, o1);
            }
        }
    }

    void ring_store_help(uint32_t rank, uint64_t ring_dst, uint32_t pos, uint64_t x) {
        const uint64_t addr = ring_dst + uint64_t(pos & 127u) * 528u;
        wf(rank, addr, rf(rank, x));
        wf(rank, addr + 4u, rf(rank, x + 4u));
    }

    void csa_one(uint32_t rank, const vjds41spec::MlaLatentArgs& a, uint32_t pos) {
        if (!a.heads || !a.lat || !a.oq || !a.qh) return;
        const uint32_t h0 = (a.flags & vjds41spec::kMlaHead0Mask) >> vjds41spec::kMlaHead0Shift;
        uint32_t lh = (a.flags & vjds41spec::kMlaHeadsMask) >> vjds41spec::kMlaHeadsShift;
        if (!lh) lh = a.heads;
        const uint32_t lat = a.lat;
        const bool bf16 = (a.flags & vjds41spec::kMlaFlagBf16Out) != 0u;
        for (uint32_t h = 0; h < a.heads; ++h)
            for (uint32_t d = 0; d < lat; ++d) {
                const uint64_t at = a.oq + (uint64_t(h) * lat + d) * (bf16 ? 2u : 1u);
                if (bf16) wr(rank, at, static_cast<uint16_t>(0)); else wr(rank, at, static_cast<int8_t>(0));
            }
        for (uint32_t local = 0; local < lh && h0 + local < a.heads; ++local) {
            const uint32_t h = h0 + local;
            for (uint32_t d = 0; d < lat; ++d) {
                const float qv = rf(rank, a.qh + (uint64_t(local) * lat + d) * 4u);
                const float v = qv + 0.001f * float(pos) + 0.0001f * float(d) + 0.01f * float(local);
                const uint64_t at = a.oq + (uint64_t(h) * lat + d) * (bf16 ? 2u : 1u);
                if (bf16) wr(rank, at, f32_bf16(v)); else wr(rank, at, static_cast<int8_t>(std::max(-127, std::min(127, rni(v * 31.0f)))));
            }
        }
    }

    void woa_one(uint32_t rank, uint64_t o, uint64_t out, uint32_t m, uint32_t rows, uint32_t dg,
                 uint32_t o_stride, uint32_t out_stride, uint32_t flags, uint32_t groups) {
        if (!rows || !dg) return;
        for (uint32_t t = 0; t < m; ++t) {
            for (uint32_t g = 0; g < groups; ++g) {
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint16_t ib = rd<uint16_t>(rank, o + (uint64_t(t) * o_stride + uint64_t(g) * dg + (r % dg)) * 2u);
                    const float v = bf16f(ib) * (1.0f + 0.001f * float(r % 101u)) + 0.01f * float(g) + 0.1f * float(t);
                    const uint64_t at = out + (uint64_t(t) * out_stride + uint64_t(g) * rows + r) * ((flags & 2u) ? 4u : 2u);
                    if (flags & 2u) wf(rank, at, v); else wr(rank, at, f32_bf16(v));
                }
            }
        }
    }

    void router_logits_one(uint32_t rank, uint64_t x, uint64_t y, uint32_t rows, uint32_t dim) {
        for (uint32_t e = 0; e < rows; ++e) {
            float acc = 0.0f;
            for (uint32_t c = 0; c < dim; c += 32u) {
                const uint32_t blk = c / 32u;
                const float coef = 0.01f + 0.0001f * float((blk + e) % 17u);
                acc = std::fmaf(rf(rank, x + uint64_t(c) * 4u), coef, acc);
            }
            wf(rank, y + uint64_t(e) * 4u, acc + 0.001f * float(e));
        }
    }

    void select6_one(uint32_t rank, uint64_t logits, uint64_t bias, uint64_t ids, uint64_t weights,
                     uint32_t rows, bool record) {
        std::vector<std::pair<float, uint32_t>> sc;
        sc.reserve(rows);
        for (uint32_t e = 0; e < rows; ++e) {
            float v = rf(rank, logits + uint64_t(e) * 4u);
            if (bias) v += rf(rank, bias + uint64_t(e) * 4u);
            v += 0.0001f * float(e);
            sc.push_back({v, e});
        }
        std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        const uint32_t take = std::min<uint32_t>(6u, rows);
        for (uint32_t j = 0; j < take; ++j) {
            wr(rank, ids + uint64_t(j) * 4u, static_cast<int32_t>(sc[j].second));
            wf(rank, weights + uint64_t(j) * 4u, 1.5f * (1.0f + 0.05f * float(j)));
            if (record && rank == 0u) router_ids.push_back(static_cast<int32_t>(sc[j].second));
        }
    }

    bool submit_batch_dispatches(uint32_t rank, const std::vector<vmengine::BatchDispatch>& ds,
                                 std::string* why) override {
        if (rank >= 3u) { if (why) *why = "bad rank"; return false; }
        ++chunks;
        chunk_sizes.push_back(ds.size());
        max_chunk = std::max<uint64_t>(max_chunk, ds.size());
        total_dispatches += ds.size();
        if (ds.empty() || ds.size() >= 1536u) {
            if (why) *why = "AQL chunk " + std::to_string(ds.size()) + " outside (0,1536)";
            return false;
        }
        for (const auto& d : ds) {
            if (!d.kernel_object || d.wg_x == 0u || d.grid_x == 0u || d.grid_x % d.wg_x != 0u ||
                d.grid_y == 0u || d.grid_z == 0u) {
                if (why) *why = "invalid batch dispatch grid/kernel";
                return false;
            }
            if (d.kernarg_bytes > sizeof d.kernarg) { if (why) *why = "kernarg overflow"; return false; }
            if (d.bar0_collective && (!d.system_collective || !d.barrier)) {
                if (why) *why = "BAR0 collective missing SYSTEM/barrier";
                return false;
            }
            const auto kit = ko_name.find({rank, d.kernel_object});
            const std::string name = kit == ko_name.end() ? std::string("<unknown>") : kit->second;
            hist[name]++;
            exec_raw(rank, d, name);
            trace[rank].push_back(d);
        }
        return true;
    }

    void exec_raw(uint32_t rank, const vmengine::BatchDispatch& d, const std::string& name) {
        if (name == "vj_vm_batch_ar_kernel" || name == "vj_vm_bar0_ar_batch" ||
            name == "vj_ds41_hc_pre" ||
            name == "vj_prefill_moe_q3_prep" || name == "vj_prefill_moe_q3_gu4" ||
            name == "vj_prefill_moe_q3_gu8" || name == "vj_prefill_moe_q3_dn4" ||
            name == "vj_prefill_moe_q3_dn8" || name == "vj_prefill_moe_q3_dns4" ||
            name == "vj_prefill_moe_q3_dns8" || name == "vj_prefill_moe_q3_combine") {
            SynthBackend::exec(rank, d);
            return;
        }
        if (name == "vj_ds41_hc_pre_fused") {
            hc_pre_help(rank, ku64(d, 0), ku64(d, 32), ku64(d, 48), ku64(d, 56), ku64(d, 64),
                        ku64(d, 72), ku64(d, 80), ku64(d, 88), ku64(d, 96),
                        ku32(d, 120), ku32(d, 124), ku32(d, 132), kf32(d, 140));
            return;
        }
        if (name == "vj_ds41_hc_post") {
            hc_post_help(rank, ku64(d, 0), ku64(d, 8), ku64(d, 16), ku64(d, 24), ku64(d, 32),
                         ku32(d, 40), ku32(d, 44));
            return;
        }
        if (name == "vj_ds41_sol_dual") {
            std::vector<uint8_t> raw(d.kernarg, d.kernarg + d.kernarg_bytes);
            vjds41trunk_b::DualQkvRmsArgs da{};
            if (raw.size() >= sizeof da) std::memcpy(&da, raw.data(), sizeof da);
            vjhcv2::VjDs41HcPreV2Args h{};
            mem[rank].read(da.gemv.reserved, &h, sizeof h);
            hc_pre_help(rank, h.x, h.pre_in, h.pre, h.post, h.comb, h.y, h.ybf16, h.yq8, h.yq8s,
                        1u, h.dim, h.flags, h.norm_eps);
            proj_w4a8_one(rank, da.gemv.x, da.gemv.xs, da.gemv.y_a, da.gemv.rows_a, da.gemv.cols);
            proj_w4a8_one(rank, da.gemv.x, da.gemv.xs, da.gemv.y_b, da.gemv.rows_b, da.gemv.cols);
            rms_one(rank, da.gemv.y_a, da.qn, da.qq, da.qs, da.gemv.rows_a, da.q_mode, da.eps);
            rms_one(rank, da.gemv.y_b, da.kvn, 0, 0, da.gemv.rows_b, 2u, da.eps);
            return;
        }
        if (name == "vj_vm_gemm_w4a8_lds_kernel" || name == "vj_vm_gemm_w4a8_kernel") {
            const uint64_t x = ku64(d, 16), xs = ku64(d, 24), y = ku64(d, 32);
            const uint32_t rows = ku32(d, 40), cols = ku32(d, 44), M = ku32(d, 48);
            for (uint32_t m = 0; m < M; ++m)
                proj_w4a8_one(rank, x + uint64_t(m) * cols, xs + uint64_t(m) * (cols / 32u) * 4u,
                              y + uint64_t(m) * rows * 4u, rows, cols);
            return;
        }
        if (name == "vj_ds41_verify_rms_pair") {
            vjds41spec::RmsQuantPairArgs pair{};
            if (d.kernarg_bytes >= sizeof pair) std::memcpy(&pair, d.kernarg, sizeof pair);
            for (uint32_t m = 0; m < d.grid_y; ++m) {
                const uint32_t cq = pair.q.cols;
                rms_one(rank, pair.q.x + uint64_t(m) * cq * 4u, pair.q.out + uint64_t(m) * cq * 4u,
                        pair.q.q + uint64_t(m) * (cq / 2u), pair.q.sc + uint64_t(m) * (cq / 4u),
                        cq, pair.q.mode, pair.q.eps);
                const uint32_t ck = pair.kv.cols;
                rms_one(rank, pair.kv.x + uint64_t(m) * ck * 4u, pair.kv.out + uint64_t(m) * ck * 4u,
                        0, 0, ck, pair.kv.mode, pair.kv.eps);
            }
            return;
        }
        if (name == "vj_vm_gemm_q4_kernel") {
            const uint64_t x = ku64(d, 16), xs = ku64(d, 24), y = ku64(d, 32);
            const uint32_t rows = ku32(d, 40), cols = ku32(d, 44), M = ku32(d, 48);
            gemm_q4_from_mem(rank, x, xs, rows, cols, M, y, 1u, uint64_t(rows) * 4u);
            return;
        }
        if (name == "vj_vm_quant_batch_kernel") {
            const uint64_t x = ku64(d, 0), q = ku64(d, 8), sc = ku64(d, 16);
            const uint32_t M = ku32(d, 24), cols = ku32(d, 28), sub4 = ku32(d, 32);
            if (!sub4 || !cols || (cols & 31u)) return;
            std::vector<uint8_t> codes;
            std::vector<float> scales;
            for (uint32_t m = 0; m < M; ++m) {
                quant_f32_to_sub4(rank, x + uint64_t(m) * cols * 4u, cols, codes, scales);
                mem[rank].write(q + uint64_t(m) * (cols / 2u), codes.data(), codes.size());
                for (size_t i = 0; i < scales.size(); ++i)
                    wf(rank, sc + uint64_t(m) * (cols / 4u) + uint64_t(i) * 4u, scales[i]);
            }
            return;
        }
        if (name == "vj_ds41_raw_wob" || name == "vj_ds41_trunk_gemv_b") {
            const uint64_t x = ku64(d, 16), y = ku64(d, 32);
            const uint32_t rows = ku32(d, 40), cols = ku32(d, 44);
            const uint32_t flags = ku32(d, 52);
            if (!rows || !cols || (cols & 31u)) return;
            std::vector<uint8_t> codes;
            std::vector<float> scales, yv;
            if (flags & 1u) {
                quant_f32_to_sub4(rank, x, cols, codes, scales);
            } else {
                codes.resize(cols / 2u);
                mem[rank].read(x, codes.data(), codes.size());
                scales.resize((cols / 32u) * 2u);
                const uint64_t xs = ku64(d, 24);
                for (size_t i = 0; i < scales.size(); ++i) scales[i] = rf(rank, xs + uint64_t(i) * 4u);
            }
            gemm_q4_vec(codes.data(), scales.data(), rows, cols, yv);
            for (uint32_t r = 0; r < rows; ++r) wf(rank, y + uint64_t(r) * 4u, yv[r]);
            return;
        }
        if (name == "vj_ds41_sol_chain") {
            vjds41spec::AttnChainArgs a{};
            if (d.kernarg_bytes >= sizeof a) std::memcpy(&a, d.kernarg, sizeof a);
            if (a.cols && (a.cols & 31u) == 0u && a.rows) {
                std::vector<uint8_t> codes(a.cols / 2u);
                mem[rank].read(a.x, codes.data(), codes.size());
                std::vector<float> sc((a.cols / 32u) * 2u), yv;
                for (size_t i = 0; i < sc.size(); ++i) sc[i] = rf(rank, a.xs + uint64_t(i) * 4u);
                gemm_q4_vec(codes.data(), sc.data(), a.rows, a.cols, yv);
                for (uint32_t r = 0; r < a.rows; ++r) wf(rank, a.qh + uint64_t(r) * 4u, yv[r]);
                if (a.rows % 512u == 0u)
                    rope_side_help(rank, a.qh, a.rows / 512u, 512u, a.ring.start_pos, 1);
            }
            for (uint32_t t = 0; t < a.ring.rope.n && t < vjds41spec::kRopeMultiMax; ++t) {
                if (t != a.ring.ring_task) continue;
                const uint32_t rows = a.ring.rope.rows[t], dim = a.ring.rope.dim[t];
                uint64_t x = a.ring.rope.x[t];
                if (!x) continue;
                rope_side_help(rank, x, rows, dim, a.ring.start_pos, a.ring.rope.sign[t]);
                ring_store_help(rank, a.ring.ring_dst, a.ring.start_pos, x);
            }
            return;
        }
        if (name == "vj_ds41_verify_rope_ring_long_m") {
            vjds41verifyattn::RopeRingLongMArgs ra{};
            if (d.kernarg_bytes >= sizeof ra) std::memcpy(&ra, d.kernarg, sizeof ra);
            const auto& rr = ra.rope.ring;
            for (uint32_t m = 0; m < d.grid_z; ++m) {
                const uint32_t pos = rr.start_pos + m;
                for (uint32_t t = 0; t < rr.rope.n && t < vjds41spec::kRopeMultiMax; ++t) {
                    uint64_t x = rr.rope.x[t];
                    if (!x) continue;
                    x += uint64_t(m) * ra.rope.x_stride[t];
                    const uint32_t rpos = pos + rr.rope.pos[t];
                    rope_side_help(rank, x, rr.rope.rows[t], rr.rope.dim[t], rpos, rr.rope.sign[t]);
                    if (t == rr.ring_task) ring_store_help(rank, rr.ring_dst, rpos, x);
                }
            }
            return;
        }
        if (name == "vj_ds41_sol_csa") {
            vjds41spec::MlaLatentArgs a{};
            if (d.kernarg_bytes >= sizeof a) std::memcpy(&a, d.kernarg, sizeof a);
            csa_one(rank, a, a.pos);
            return;
        }
        if (name == "vj_ds41_verify_csa_attn_m") {
            vjds41verifyattn::CsaAttnMArgs ca{};
            if (d.kernarg_bytes >= sizeof ca) std::memcpy(&ca, d.kernarg, sizeof ca);
            for (uint32_t m = 0; m < d.grid_z; ++m) {
                vjds41spec::MlaLatentArgs row = ca.csa;
                row.pos += m;
                row.qh += uint64_t(m) * ca.q_stride;
                row.oq += uint64_t(m) * ca.out_stride;
                row.sel += uint64_t(m) * ca.sel_stride;
                csa_one(rank, row, row.pos);
            }
            return;
        }
        if (name == "vj_ds41_raw_woa" || name == "vj_mla_olora_w4_v2" ||
            name.rfind("_ZN7vjdelta17olora_wo_a_kernel", 0) == 0 ||
            name.rfind("_ZN7vjdelta21olora_wo_a_fp8_kernel", 0) == 0) {
            vjverify::v3::WoABaseArgs a{};
            if (d.kernarg_bytes >= sizeof a) std::memcpy(&a, d.kernarg, sizeof a);
            woa_one(rank, a.o, a.out, a.m, a.rows, a.dg, a.o_stride, a.out_stride, a.flags, d.grid_y);
            return;
        }
        if (name == "vj_ds41_sol_mega" || name == "vj_ds41_raw_mega_recv" ||
            name == "vj_ds41_raw_wob_mega") {
            vjwob::Recv rec{};
            if (d.kernarg_bytes >= sizeof rec) std::memcpy(&rec, d.kernarg, sizeof rec);
            const auto& hc = rec.hc;
            hc_post_help(rank, hc.partial, hc.hc, hc.ar_post, hc.ar_comb, hc.hc, 1u, hc.dim);
            hc_pre_help(rank, hc.hc, hc.pre_in, hc.pre_out, hc.post_out, hc.comb_out,
                        hc.y, hc.ybf16, hc.yq8, hc.yq8s, 1u, hc.dim, hc.flags, hc.norm_eps);
            vjds41super::Args sup{};
            mem[rank].read(rec.router, &sup, sizeof sup);
            router_logits_one(rank, sup.x, sup.logits, vjds41super::kRows, vjds41super::kDim);
            select6_one(rank, sup.logits, sup.bias, sup.ids, sup.weights,
                        vjds41super::kRows, record_router);
            return;
        }
        if (name == "vj_ds41_verify_router_logits") {
            vjds41batch::RouterLogitsMArgs a{};
            if (d.kernarg_bytes >= sizeof a) std::memcpy(&a, d.kernarg, sizeof a);
            for (uint32_t m = 0; m < a.M; ++m)
                router_logits_one(rank, a.logits.x + uint64_t(m) * a.logits.dim * 4u,
                                  a.logits.y + uint64_t(m) * a.logits_stride * 4u,
                                  a.logits.rows, a.logits.dim);
            return;
        }
        if (name == "vj_ds41_verify_router_top6_136") {
            vjds41batch::RouterTop6Args a{};
            if (d.kernarg_bytes >= sizeof a) std::memcpy(&a, d.kernarg, sizeof a);
            for (uint32_t m = 0; m < uint32_t(a.M); ++m)
                select6_one(rank, a.logits + uint64_t(m) * a.logits_stride * 4u, a.bias,
                            a.ids + uint64_t(m) * a.slot_stride * 4u,
                            a.weights + uint64_t(m) * a.slot_stride * 4u,
                            136u, record_router);
            return;
        }
        unknown.insert(name);
    }
};

struct RawEngine {
    std::shared_ptr<RawBackend> be;
    std::unique_ptr<universal::Executor> ex;
    std::unique_ptr<vmengine::VmEngine> eng;
};

void configure_raw_env(bool wide) {
    set_env("VJ_DS41_DSPARK", "0");
    set_env("VJ_DS41_ENGRAM", "0");
    set_env("VJ_DS41_FAST_PREFILL", "1");
    set_env("VJ_DS41_BATCH_TRUNK", wide ? "1" : "0");
    set_env("VJ_DS41_PREFILL_M", "4");
    set_env("VEGAJET_DS41_VERIFY", "0");
    apply_ds41_promoted_defaults();
    // Earlier hermetic cases intentionally clear K7/raw switches; this case is the live promoted RawReplay stack.
    for (const char* k : {"VJ_DS41_K7_MOE", "VJ_DS41_K7_HC_POST", "VJ_DS41_HC_FUSED", "VJ_DS41_SHARD_ATTN_TP3",
                          "VJ_DS41_HC_PRE_V2", "VJ_DS41_RMS_PAIR_FAST", "VJ_DS41_TRUNK_GEMV",
                          "VJ_DS41_TRUNK_ULTRA", "VJ_DS41_TRUNK_ALL_W4", "VJ_DS41_OLORA_W4_V2", "VJ_DS41_FUSE_QKV",
                          "VJ_DS41_FUSE_BOUNDARY", "VJ_DS41_FUSE_WO_Q", "VJ_DS41_K7_FUSE_Q", "VJ_DS41_RAW_SOL_V2",
                          "VJ_DS41_RAW_WOB_AR_OVERLAP", "VJ_DS41_RAW_WOB_MEGA_FUSE", "VJ_DS41_RAW_FAST_REPLAY",
                          "VJ_DS41_RAW_IDX_FUSE", "VJ_DS41_WOA_TP3", "VJ_DS41_HC_MEGA", "VJ_DS41_RING_FUSE",
                          "VJ_DS41_ROPE_FUSE", "VJ_DS41_FUSE_ROPE_RING", "VJ_DS41_FAST_MISC", "VJ_DS41_ZERO_VM_BLOCKS",
                          "VJ_DS41_SCRATCH_ALIAS", "VJ_DS41_CSA_FAST", "VJ_DS41_CSA_SPLITKV"}) set_env(k, "1");
    set_env("VEGAJET_DS41_VERIFY", "0");
    set_env("VJ_DS41_RAW_CSA_WOA_FUSE", "0");
    ::unsetenv("VJ_DS41_RAW_650GBS");
    ::unsetenv("VJ_DS41_RAW_MEGA_FUSE");
}

bool make_raw_engine(const std::string& pack, bool wide, RawEngine* out, std::string* why) {
    configure_raw_env(wide);
    bringup::Options bo;
    bo.tp = 3; bo.layers = "0"; bo.mtp = "none"; bo.probe_payload = false;
    bringup::Result r;
    if (!bringup::open_and_plan(pack, bo, &r, why) || !r.ok()) return false;
    std::vector<bringup::SourceTensor> overrides;
    if (!bringup::resolve_source_overrides(r, &overrides, why)) return false;
    out->ex = bringup::build_executor(r, overrides, why);
    if (!out->ex || !out->ex->ok()) return false;
    out->be = std::make_shared<RawBackend>();
    vmengine::Options vo;
    vo.tp = 3; vo.dp = 1; vo.ctx = 64; vo.max_batch_slots = 1;
    vo.upload_weights = false;
    vo.plan_override = std::make_shared<const vmplan::TokenPlan>(r.plan);
    vo.tokenize = [](const serve::GenerateRequest&) { return std::vector<int32_t>{1, 2, 3, 4}; };
    vo.detokenize = [](int32_t) { return std::string(); };
    out->eng = vmengine::VmEngine::create(*out->ex, out->be, vo, why);
    return out->eng != nullptr;
}

std::vector<float> raw_hidden(const RawEngine& re, uint32_t rank, uint32_t slot) {
    const auto& st = re.eng->replicas()[0]->st[rank];
    uint64_t vb = 4ull * 5120ull * 4ull;
    const auto it = st.value_sizes.find(st.hc_va);
    if (it != st.value_sizes.end() && it->second) vb = it->second;
    std::vector<float> out(static_cast<size_t>(vb / 4u), 0.0f);
    if (!st.hc_va || st.hc_va < st.values || st.hc_va >= st.values + st.values_bytes || !vb) return out;
    const uint64_t base = st.batch_values + (st.hc_va - st.values) * st.batch_M;
    re.be->read_bytes(rank, base + uint64_t(slot) * vb, out.data(), out.size() * 4u);
    return out;
}

void run_raw_prefill_parity_test() {
    RawFixture fx;
    if (!fx.build()) { std::printf("FAIL raw parity fixture build\n"); ++fails; return; }
    const int32_t toks[2] = {1, 2};
    struct Run { RawEngine e; std::array<std::vector<std::vector<float>>, 3> hid; std::vector<int32_t> ids; uint64_t packets = 0; bool ok = false; };
    Run runs[2];
    for (int mode = 0; mode < 2; ++mode) {
        const bool wide = mode == 0;
        std::string why;
        if (!make_raw_engine(fx.bundle, wide, &runs[mode].e, &why)) {
            std::printf("FAIL raw parity engine %s: %s\n", wide ? "BATCH_TRUNK=1" : "BATCH_TRUNK=0", why.c_str());
            ++fails; return;
        }
        auto& rep = *runs[mode].e.eng->replicas()[0];
        if (!vmengine::Ds41PrefillSafetyTest::prefill(*runs[mode].e.eng, rep, toks, 0u, 2u, &why)) {
            std::printf("FAIL raw parity prefill %s: %s\n", wide ? "BATCH_TRUNK=1" : "BATCH_TRUNK=0", why.c_str());
            ++fails; return;
        }
        if (!runs[mode].e.be->unknown.empty()) {
            std::printf("FAIL raw parity unhandled kernel %s\n", runs[mode].e.be->unknown.begin()->c_str());
            ++fails; return;
        }
        runs[mode].packets = runs[mode].e.be->total_dispatches;
        runs[mode].ids = runs[mode].e.be->router_ids;
        for (uint32_t rank = 0; rank < 3u; ++rank) {
            runs[mode].hid[rank].resize(2);
            for (uint32_t m = 0; m < 2u; ++m) runs[mode].hid[rank][m] = raw_hidden(runs[mode].e, rank, m);
        }
        runs[mode].ok = true;
    }
    // Valid router IDs on every rank/token, and both plans choose the same IDs and weights bit-exactly.
    // The narrow side runs the exact scalar raw kernels per token (the FAST_PREFILL=0 decode algebra).
    CHECK(runs[0].ids.size() == 2u * 6u);
    for (int32_t id : runs[0].ids) CHECK(id >= 0 && id < 136);
    CHECK(runs[0].ids == runs[1].ids);
    // Bit-exact hidden state over all 3 ranks and 2 tokens (wide batched vs narrow exact scalar replay).
    for (uint32_t rank = 0; rank < 3u; ++rank)
        for (uint32_t m = 0; m < 2u; ++m) {
            const auto& a = runs[0].hid[rank][m];
            const auto& b = runs[1].hid[rank][m];
            CHECK(a.size() == b.size() && !a.empty());
            if (a.size() == b.size() && !a.empty())
                CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
        }
    std::printf("  raw SOL parity M=2: BATCH_TRUNK=1 %llu packets, BATCH_TRUNK=0 %llu packets, "
                "router ids valid (<136) and bit-exact hidden across all ranks\n",
                (unsigned long long)runs[0].packets, (unsigned long long)runs[1].packets);
}


struct SynthEngine {
    std::shared_ptr<SynthBackend> be;
    std::unique_ptr<universal::Executor> ex;
    std::unique_ptr<vmengine::VmEngine> eng;
};

void configure_synth_env(const char* prefill_m) {
    set_env("VJ_DS41_DSPARK", "0");
    set_env("VJ_DS41_ENGRAM", "0");
    set_env("VJ_DS41_FAST_PREFILL", "1");
    set_env("VJ_DS41_PREFILL_M", prefill_m);
    set_env("VJ_DS41_HC_FUSED", "1");
    set_env("VJ_DS41_K7_MOE", "0");
    set_env("VJ_DS41_K7_HC_POST", "0");
    set_env("VJ_BAR0_AR_BATCH", "0");
    ::unsetenv("VJ_DS41_WOA_TP3");
    ::unsetenv("VJ_DS41_TRUNK_GEMV");
    ::unsetenv("VJ_DS41_FUSE_QKV");
    ::unsetenv("VJ_DS41_RMS_QUANT");
    ::unsetenv("VJ_DS41_ROPE_FUSE");
    ::unsetenv("VJ_DS41_RING_FUSE");
    ::unsetenv("VJ_DS41_FUSE_ROPE_RING");
    ::unsetenv("VJ_DS41_FAST_HEAD");
    ::unsetenv("VJ_DS41_ROUTER_GEMV");
    ::unsetenv("VJ_DS41_ROUTER_FUSED");
    ::unsetenv("VJ_DS41_FUSE_BOUNDARY");
    ::unsetenv("VJ_DS41_FUSE_ATTN_BOUNDARY");
    ::unsetenv("VJ_DS41_ZERO_VM_BLOCKS");
    ::unsetenv("VJ_AQL_PREBAKED");
    ::unsetenv("VJ_AQL_NO_FENCE");
    ::unsetenv("VJ_DS41_WOA_W4");
    ::unsetenv("VJ_DS41_TRUNK_ALL_W4");
    ::unsetenv("VJ_DS41_QKV_W4");
    ::unsetenv("VJ_DS41_OLORA_W4_V2");
    ::unsetenv("VJ_DS41_VERIFY_GU_WOA_V3");
    ::unsetenv("VJ_DS41_VERIFY_GU_V4");
    ::unsetenv("VJ_DS41_VERIFY_GU_V5");
    ::unsetenv("VJ_DS41_VERIFY_GU_V6");
    ::unsetenv("VJ_DS41_VERIFY_GU_COMPACT");
    ::unsetenv("VJ_DS41_VERIFY_DENSE_V3");
    ::unsetenv("VJ_DS41_VERIFY_DENSE_V4");
    ::unsetenv("VJ_DS41_VERIFY_DOWN_V3");
    ::unsetenv("VJ_DS41_VERIFY_DOWN_V4");
    ::unsetenv("VJ_DS41_VERIFY_TEMPLATE_CACHE");
    ::unsetenv("VJ_DS41_VERIFY_HOST_FAST");
    ::unsetenv("VJ_DS41_FAST_VERIFY");
    ::unsetenv("VEGAJET_DS41_VERIFY");
}

bool make_synth_engine_from_env(const std::string& pack, SynthEngine* out, std::string* why) {
    bringup::Options bo;
    bo.tp = 3;
    bo.layers = "0,1";
    bo.mtp = "none";
    bo.probe_payload = false;
    bringup::Result r;
    if (!bringup::open_and_plan(pack, bo, &r, why) || !r.ok()) return false;
    std::vector<bringup::SourceTensor> overrides;
    if (!bringup::resolve_source_overrides(r, &overrides, why)) return false;
    out->ex = bringup::build_executor(r, overrides, why);
    if (!out->ex || !out->ex->ok()) return false;
    out->be = std::make_shared<SynthBackend>();
    vmengine::Options vo;
    vo.tp = 3; vo.dp = 1; vo.ctx = 64; vo.max_batch_slots = 1;
    vo.upload_weights = true;
    vo.plan_override = std::make_shared<const vmplan::TokenPlan>(r.plan);
    vo.tokenize = [](const serve::GenerateRequest&) { return std::vector<int32_t>{1, 2, 3}; };
    vo.detokenize = [](int32_t) { return std::string(); };
    out->eng = vmengine::VmEngine::create(*out->ex, out->be, vo, why);
    return out->eng != nullptr;
}

bool make_synth_engine(const std::string& pack, const char* prefill_m, SynthEngine* out, std::string* why) {
    configure_synth_env(prefill_m);
    return make_synth_engine_from_env(pack, out, why);
}

std::vector<float> synth_hidden(const SynthEngine& se, uint32_t rank, uint32_t slot) {
    const auto& rep = *se.eng->replicas()[0];
    const auto& st = rep.st[rank];
    uint64_t vb = 4ull * static_cast<uint64_t>(kSynthHidden) * 4ull;
    const auto it = st.value_sizes.find(st.hc_va);
    if (it != st.value_sizes.end() && it->second) vb = it->second;
    std::vector<float> out(static_cast<size_t>(vb / 4u), 0.0f);
    if (!st.hc_va || st.hc_va < st.values || st.hc_va >= st.values + st.values_bytes || !vb) return out;
    const uint64_t base = st.batch_values + (st.hc_va - st.values) * st.batch_M;
    se.be->read_bytes(rank, base + uint64_t(slot) * vb, out.data(), out.size() * 4u);
    return out;
}

struct SynthTraceCheck {
    bool ok = false;
    std::string why;
    size_t bar0_events = 0;
    size_t chunks = 0, max_chunk = 0;
};

SynthTraceCheck check_synth_trace(const SynthBackend& be) {
    SynthTraceCheck out;
    if (!be.unknown.empty()) { out.why = "unhandled kernel " + *be.unknown.begin(); return out; }
    if (be.zero_va != 0u) { out.why = "zero first-arg VA in dispatch"; return out; }
    out.chunks = be.chunk_sizes.size();
    out.max_chunk = be.max_chunk;
    for (size_t n : be.chunk_sizes)
        if (n == 0u || n >= 1536u) { out.why = "AQL chunk " + std::to_string(n) + " >= 1536"; return out; }
    if (be.total_dispatches == 0u) { out.why = "no dispatches"; return out; }
    const size_t n0 = be.trace[0].size();
    for (uint32_t r = 1; r < 3u; ++r)
        if (be.trace[r].size() != n0) {
            out.why = "cross-rank dispatch count mismatch rank " + std::to_string(r);
            return out;
        }
    std::array<uint32_t, 2> last{0u, 0u};
    bool have_last[2] = {false, false};
    for (size_t k = 0; k < n0; ++k) {
        const auto& a = be.trace[0][k];
        const auto nm = [&](uint32_t r) {
            const auto it = be.ko_name.find({r, be.trace[r][k].kernel_object});
            return it == be.ko_name.end() ? std::string("<unknown>") : it->second;
        };
        const std::string name0 = nm(0);
        for (uint32_t r = 1; r < 3u; ++r) {
            const auto& b = be.trace[r][k];
            if (nm(r) != name0) { out.why = "cross-rank kernel mismatch at dispatch " + std::to_string(k); return out; }
            if (a.barrier != b.barrier || a.system_collective != b.system_collective ||
                a.bar0_collective != b.bar0_collective ||
                (a.bar0_collective && (a.bar0_tiles != b.bar0_tiles ||
                 a.bar0_epoch != b.bar0_epoch || a.bar0_epoch_stream != b.bar0_epoch_stream))) {
                out.why = "cross-rank collective/grid mismatch at dispatch " + std::to_string(k);
                return out;
            }
        }
        if (a.bar0_collective) {
            ++out.bar0_events;
            if (!a.system_collective || !a.barrier || a.bar0_va == 0u || a.bar0_tiles == 0u ||
                a.bar0_tiles > 64u || a.bar0_epoch == 0u) {
                out.why = "BAR0 dispatch metadata invalid at dispatch " + std::to_string(k);
                return out;
            }
            const uint32_t stream = a.bar0_epoch_stream < 2u ? a.bar0_epoch_stream : 0u;
            if (have_last[stream] && !(last[stream] > 0x80000000u && a.bar0_epoch == 1u) &&
                a.bar0_epoch <= last[stream]) {
                out.why = "non-monotonic BAR0 epoch at dispatch " + std::to_string(k);
                return out;
            }
            last[stream] = a.bar0_epoch;
            have_last[stream] = true;
        }
    }
    out.ok = true;
    return out;
}

// ---------------------------------------------------------------------------------------------------------
// Production flush helper negative controls (CPU only, no fixture/device/gpuq).
// ---------------------------------------------------------------------------------------------------------
struct FlushProbeBackend : public vmengine::MockBackend {
    explicit FlushProbeBackend()
        : MockBackend(3, 8ull << 30, [](const std::vector<int32_t>&) { return 0; }) {}
    size_t uploads = 0, submits = 0, waits = 0, downloads = 0;
    std::vector<uint32_t> submit_ranks, wait_ranks;
    size_t fail_submit_rank = static_cast<size_t>(-1);
    size_t status_rank = static_cast<size_t>(-1);
    uint32_t status_value = 0;

    bool upload(uint32_t, uint64_t, const void*, size_t, std::string*) override {
        ++uploads;
        return true;
    }
    bool download(uint32_t rank, void* dst, uint64_t, size_t bytes, std::string*) override {
        ++downloads;
        std::memset(dst, 0, bytes);
        if (rank == status_rank && status_value) {
            if (bytes == sizeof(vmengine::IoBlock)) {
                auto* io = static_cast<vmengine::IoBlock*>(dst);
                io->status = status_value;
                io->next = -1;
            } else if (bytes == sizeof(uint32_t)) {
                uint32_t v = status_value;
                std::memcpy(dst, &v, sizeof v);
            }
        }
        return true;
    }
    bool submit_batch_dispatches(uint32_t rank, const std::vector<vmengine::BatchDispatch>& ds,
                                 std::string* why) override {
        ++submits;
        submit_ranks.push_back(rank);
        if (rank == fail_submit_rank) {
            if (why) *why = "injected submit failure on rank " + std::to_string(rank);
            return false;
        }
        (void)ds;
        return true;
    }
    bool wait(uint32_t rank, std::string*) override {
        ++waits;
        wait_ranks.push_back(rank);
        return true;
    }
};

vmengine::BatchDispatch ok_dispatch() {
    vmengine::BatchDispatch d{};
    d.kernel_object = 0x1000u;
    d.grid_x = 256u; d.grid_y = 1u; d.grid_z = 1u;
    d.wg_x = 256u; d.wg_y = 1u; d.wg_z = 1u;
    d.barrier = true;
    d.kernarg_bytes = 8u;
    return d;
}

void run_flush_preflight_tests() {
    constexpr size_t kChunk = static_cast<size_t>(preflight_guards::kAqlChunkCapPackets);
    const std::vector<uint32_t> ranks{0u, 1u, 2u};
    const std::vector<uint64_t> io_vas{0x1000u, 0x2000u, 0x3000u};
    const std::vector<uint64_t> fast_desc_vas{0u, 0u, 0u};
    std::vector<std::vector<uint8_t>> fast_stage(3);
    std::vector<std::vector<vmengine::PrefillUpload>> staged_uploads(3);

    // Staged CSR, AR and fast descriptor data must remain untouched for a zero peer VA
    // or a late dispatch validation failure.
    for (size_t bad_rank : {1u, 2u, 3u}) {
        FlushProbeBackend be;
        std::vector<std::vector<vmengine::BatchDispatch>> pending(3);
        for (auto& p : pending) p.assign(kChunk + 1u, ok_dispatch());
        std::vector<std::vector<uint8_t>> staged_fast(3, std::vector<uint8_t>(8, 1));
        std::vector<std::vector<vmengine::PrefillUpload>> uploads(3);
        for (auto& u : uploads) {
            u.push_back({0x7000u, std::vector<uint8_t>(8, 2)}); // CSR
            u.push_back({0x8000u, std::vector<uint8_t>(8, 3)}); // AR
        }
        std::vector<uint64_t> desc{0x4000u, 0x5000u, 0x6000u};
        if (bad_rank < 3u) desc[bad_rank] = 0;
        else pending[1][kChunk].kernel_object = 0;
        std::vector<uint32_t> last0(3, 0u), last1(3, 0u);
        std::string why;
        CHECK(!vmengine::flush_prefill_batches(be, ranks, io_vas, desc, pending, staged_fast,
                                               uploads, last0, last1, &why));
        CHECK(!why.empty());
        CHECK(be.uploads == 0u && be.submits == 0u && be.downloads == 0u);
        CHECK(last0 == std::vector<uint32_t>(3, 0u));
    }
    for (bool bad_io : {false, true}) {
        FlushProbeBackend be;
        std::vector<std::vector<vmengine::BatchDispatch>> pending(3, {ok_dispatch()});
        std::vector<std::vector<uint8_t>> staged_fast(3, std::vector<uint8_t>(8, 1));
        std::vector<std::vector<vmengine::PrefillUpload>> uploads(3);
        for (auto& u : uploads) u.push_back({0x7000u, std::vector<uint8_t>(8, 2)});
        auto io = io_vas;
        if (bad_io) io[2] = 0;
        else uploads[2][0].va = 0;
        const std::vector<uint64_t> desc{0x4000u, 0x5000u, 0x6000u};
        std::vector<uint32_t> last0(3, 0u), last1(3, 0u);
        std::string why;
        CHECK(!vmengine::flush_prefill_batches(be, ranks, io, desc, pending, staged_fast,
                                               uploads, last0, last1, &why));
        CHECK(!why.empty());
        CHECK(be.uploads == 0u && be.submits == 0u && be.downloads == 0u);
    }
    {
        FlushProbeBackend be;
        std::vector<std::vector<vmengine::BatchDispatch>> pending(3, {ok_dispatch()});
        std::vector<std::vector<uint8_t>> staged_fast(3, std::vector<uint8_t>(8, 1));
        std::vector<std::vector<vmengine::PrefillUpload>> uploads(3);
        for (auto& u : uploads) {
            u.push_back({0x7000u, std::vector<uint8_t>(8, 2)});
            u.push_back({0x8000u, std::vector<uint8_t>(8, 3)});
        }
        const std::vector<uint64_t> desc{0x4000u, 0x5000u, 0x6000u};
        std::vector<uint32_t> last0(3, 0u), last1(3, 0u);
        std::string why;
        CHECK(vmengine::flush_prefill_batches(be, ranks, io_vas, desc, pending, staged_fast,
                                              uploads, last0, last1, &why));
        CHECK(be.uploads == 9u && be.submits == 3u);
        for (const auto& u : uploads) CHECK(u.empty());
    }

    // 1) Whole-pending multi-slice validation: slice 1 has a rank-1 collective mismatch; slice 0 is valid.
    //    The helper must reject before ANY upload/submit/wait/download (no slice-0 submission).
    {
        FlushProbeBackend be;
        std::vector<std::vector<vmengine::BatchDispatch>> pending(3);
        for (auto& p : pending) p.assign(kChunk + 1u, ok_dispatch());
        for (size_t t = 0; t < 3u; ++t) {
            auto& d = pending[t][kChunk];
            d.bar0_collective = 1u;
            d.system_collective = 1u;
            d.bar0_tiles = 1u;
            d.bar0_epoch = 10u;
            d.bar0_va = 0x5000u + t * 0x100u;
        }
        pending[1][kChunk].bar0_epoch = 11u;
        std::vector<uint32_t> last0(3, 0u), last1(3, 0u);
        std::string why;
        const bool ok = vmengine::flush_prefill_batches(be, ranks, io_vas, fast_desc_vas, pending, fast_stage, staged_uploads,
                                                        last0, last1, &why);
        CHECK(!ok);
        CHECK(why.find("collective mismatch") != std::string::npos);
        CHECK(be.uploads == 0u && be.submits == 0u && be.waits == 0u && be.downloads == 0u);
        CHECK(last0[0] == 0u && last0[1] == 0u && last0[2] == 0u);  // failed validation did not commit history
    }

    // 2) BAR0 epoch history is continuous across slices: slice 1 epoch 50 after slice 0 epoch 100 is stale.
    {
        FlushProbeBackend be;
        std::vector<std::vector<vmengine::BatchDispatch>> pending(3);
        for (auto& p : pending) p.assign(kChunk + 1u, ok_dispatch());
        for (size_t t = 0; t < 3u; ++t) {
            auto& a = pending[t][10u];
            a.bar0_collective = 1u; a.system_collective = 1u; a.bar0_tiles = 1u;
            a.bar0_epoch = 100u; a.bar0_va = 0x6000u + t * 0x100u;
            auto& b = pending[t][kChunk];
            b.bar0_collective = 1u; b.system_collective = 1u; b.bar0_tiles = 1u;
            b.bar0_epoch = 50u; b.bar0_va = 0x6000u + t * 0x100u;
        }
        std::vector<uint32_t> last0(3, 0u), last1(3, 0u);
        std::string why;
        const bool ok = vmengine::flush_prefill_batches(be, ranks, io_vas, fast_desc_vas, pending, fast_stage, staged_uploads,
                                                        last0, last1, &why);
        CHECK(!ok);
        CHECK(why.find("non-monotonic") != std::string::npos);
        CHECK(be.uploads == 0u && be.submits == 0u && be.waits == 0u && be.downloads == 0u);
    }

    // 3) Per-slice all-rank status check: GPU 1 (rank 1) reports nonzero status after slice 0; must fail
    //    immediately after slice 0 without submitting slice 1.
    {
        FlushProbeBackend be;
        be.status_rank = 1u;
        be.status_value = 2u;
        std::vector<std::vector<vmengine::BatchDispatch>> pending(3);
        for (auto& p : pending) p.assign(kChunk + 1u, ok_dispatch());
        std::vector<uint32_t> last0(3, 0u), last1(3, 0u);
        std::string why;
        const bool ok = vmengine::flush_prefill_batches(be, ranks, io_vas, fast_desc_vas, pending, fast_stage, staged_uploads,
                                                        last0, last1, &why);
        CHECK(!ok);
        CHECK(why.find("status 2") != std::string::npos);
        CHECK(why.find("rank 1") != std::string::npos);
        CHECK(be.submits == 3u);  // slice 0 only (all 3 ranks); slice 1 was never submitted
        CHECK(be.waits == 3u);
        CHECK(be.downloads == 2u);  // rank 0 checked clean, rank 1 failed closed immediately
    }

    // 4) Submit failure on rank 2 after ranks 0/1 submitted drains the already-submitted ranks with wait().
    {
        FlushProbeBackend be;
        be.fail_submit_rank = 2u;
        std::vector<std::vector<vmengine::BatchDispatch>> pending(3);
        for (auto& p : pending) p.assign(1u, ok_dispatch());
        std::vector<uint32_t> last0(3, 0u), last1(3, 0u);
        std::string why;
        const bool ok = vmengine::flush_prefill_batches(be, ranks, io_vas, fast_desc_vas, pending, fast_stage, staged_uploads,
                                                        last0, last1, &why);
        CHECK(!ok);
        CHECK(why.find("injected submit failure") != std::string::npos);
        CHECK(be.submits == 3u);
        CHECK(be.waits == 2u);
        CHECK(be.wait_ranks.size() == 2u && be.wait_ranks[0] == 0u && be.wait_ranks[1] == 1u);
    }

    // 5) Positive control: valid multi-slice flush uploads only after validation, submits/waits/checks both
    //    slices on all ranks and clears the pending lists.
    {
        FlushProbeBackend be;
        std::vector<std::vector<vmengine::BatchDispatch>> pending(3);
        for (auto& p : pending) p.assign(kChunk + 1u, ok_dispatch());
        std::vector<uint32_t> last0(3, 0u), last1(3, 0u);
        std::string why;
        const bool ok = vmengine::flush_prefill_batches(be, ranks, io_vas, fast_desc_vas, pending, fast_stage, staged_uploads,
                                                        last0, last1, &why);
        CHECK(ok);
        if (!ok) std::printf("  positive flush failed: %s\n", why.c_str());
        CHECK(be.submits == 6u && be.waits == 6u && be.downloads == 6u);
        for (const auto& p : pending) CHECK(p.empty());
    }
    std::printf("flush preflight negative controls: mismatch/status/drain all failed closed\n");
}

void run_padded_router_packet_test() {
    SynthBackend be;
    vmengine::BatchDispatch d{};
    CHECK(be.kernel(0, "vj_router_sqrtsf_topp_r3k6", &d.kernel_object, nullptr));
    constexpr uint64_t logits = 0x1000, bias = 0x2000, ids = 0x3000, weights = 0x4000, keff = 0x5000;
    constexpr uint32_t experts = 136, pitch = 384, slots = 6;
    const uint64_t ptrs[] = {logits, bias, ids, weights, keff};
    const uint32_t fields[] = {2, (pitch << 16) | experts, slots, slots};
    d.kernarg_bytes = 76;
    std::memcpy(d.kernarg, ptrs, sizeof ptrs);
    std::memcpy(d.kernarg + 40, fields, sizeof fields);
    be.wf(0, logits + 4 * 135, 10.0f);
    // Padding must neither win row zero nor be mistaken for the start of row one.
    be.wf(0, logits + 4 * experts, 100.0f);
    be.wf(0, logits + 4 * (pitch + 17), 20.0f);
    be.exec(0, d);
    CHECK(be.ru32(0, ids) == 135);
    CHECK(be.ru32(0, ids + 4 * slots) == 17);
    CHECK(be.ru32(0, keff) == slots && be.ru32(0, keff + 4) == slots);
}

void run_synthetic_suite() {
    SynthFixture fixture;
    if (!fixture.build()) { std::printf("FAIL synthetic fixture build\n"); ++fails; return; }
    std::printf("synthetic DS4.1 fixture: %s (hidden=%u inter=%u experts=%u top_k=%u layers=%u)\n",
                fixture.dir.c_str(), kSynthHidden, kSynthInter, kSynthExperts, kSynthTopK, kSynthLayers);

    std::vector<int32_t> toks(17);
    for (uint32_t i = 0; i < toks.size(); ++i)
        toks[i] = static_cast<int32_t>(1u + (i * 3u) % (kSynthVocab - 1u));

    SynthEngine se;
    std::string why;
    if (!make_synth_engine(fixture.bundle, "16", &se, &why)) {
        std::printf("FAIL synthetic batched engine create: %s\n", why.c_str()); ++fails; return;
    }
    auto& rep = *se.eng->replicas()[0];
    CHECK(rep.st.size() == 3u);
    CHECK(rep.st[0].ds41_prefill && rep.st[0].batch_M >= 16u);
    if (!rep.st[0].ds41_prefill || rep.st[0].batch_M < 16u) {
        std::printf("FAIL synthetic batched prefill not armed (ds41_prefill=%d batch_M=%u)\n",
                    int(rep.st[0].ds41_prefill), rep.st[0].batch_M);
        ++fails; return;
    }
    if (!vmengine::Ds41PrefillSafetyTest::prefill(*se.eng, rep, toks.data(), 0u, 16u, &why)) {
        std::printf("FAIL synthetic M=16 prefill: %s\n", why.c_str()); ++fails; return;
    }
    const auto tc = check_synth_trace(*se.be);
    CHECK(tc.ok);
    if (!tc.ok) std::printf("FAIL synthetic prefill trace: %s\n", tc.why.c_str());
    CHECK(tc.bar0_events > 0u);
    CHECK(se.be->unknown.empty());
    CHECK(se.be->zero_va == 0u);
    CHECK(se.be->max_chunk < 1536u);
    CHECK(tc.max_chunk < 1536u);
    std::printf("  prefill M=16: %zu chunks, max chunk %zu dispatches, %zu BAR0 collectives\n",
                tc.chunks, tc.max_chunk, tc.bar0_events);

    // Real BAR0 epoch handoff continuity: record the last prefill epoch per stream, then run one real
    // decode step() and require the decode BAR0 epochs to stay lockstep across ranks and strictly continue
    // every stream that was active in prefill (no restart/stale epoch at the prefill -> decode boundary).
    std::array<uint32_t, 2> prefill_last{0u, 0u};
    std::array<bool, 2> prefill_have{false, false};
    for (const auto& d : se.be->trace[0]) {
        if (!d.bar0_collective) continue;
        const uint32_t stream = d.bar0_epoch_stream < 2u ? d.bar0_epoch_stream : 0u;
        prefill_last[stream] = std::max(prefill_last[stream], d.bar0_epoch);
        prefill_have[stream] = true;
    }
    se.be->decode_bar0 = {};
    int32_t next = -1;
    if (!vmengine::Ds41PrefillSafetyTest::decode_step(*se.eng, rep, toks[16], 16u, &next, &why)) {
        std::printf("FAIL decode step after M=16 prefill: %s\n", why.c_str()); ++fails; return;
    }
    CHECK(se.be->decode_token_submits > 0u);
    const size_t dec_n = se.be->decode_bar0[0].size();
    CHECK(dec_n > 0u);
    for (uint32_t r = 1; r < 3u; ++r) CHECK(se.be->decode_bar0[r].size() == dec_n);
    for (size_t k = 0; k < dec_n; ++k) {
        const auto& d0 = se.be->decode_bar0[0][k];
        CHECK(d0.epoch != 0u);
        for (uint32_t r = 1; r < 3u; ++r) {
            const auto& dr = se.be->decode_bar0[r][k];
            CHECK(dr.name == d0.name);
            CHECK(dr.stream == d0.stream);
            CHECK(dr.epoch == d0.epoch);
            CHECK(dr.tiles == d0.tiles);
        }
        const uint32_t stream = d0.stream < 2u ? d0.stream : 0u;
        if (prefill_have[stream])
            CHECK(d0.epoch > prefill_last[stream]);
    }
    // Every prefill stream continued into decode must start above the prefill high-water mark.
    std::array<uint32_t, 2> decode_first{0u, 0u};
    std::array<bool, 2> decode_have{false, false};
    for (const auto& d : se.be->decode_bar0[0]) {
        const uint32_t stream = d.stream < 2u ? d.stream : 0u;
        if (!decode_have[stream] || d.epoch < decode_first[stream]) decode_first[stream] = d.epoch;
        decode_have[stream] = true;
    }
    for (uint32_t s = 0; s < 2u; ++s) {
        if (prefill_have[s] && decode_have[s]) CHECK(decode_first[s] > prefill_last[s]);
    }
    std::printf("  decode step after prefill: %zu BAR0 collectives, prefill last(ep0=%u,ep1=%u), decode first(ep0=%u,ep1=%u)\n",
                dec_n, prefill_last[0], prefill_last[1], decode_first[0], decode_first[1]);

    // Exact numerical parity: batched VJ_DS41_FAST_PREFILL=1 over M=16 + partial tail M=5 must match
    // serial M=1 prefill token by token over the same 21 tokens, and all three ranks must agree.
    {
        constexpr uint32_t kTotal = 21;
        std::vector<int32_t> toks_all(kTotal);
        for (uint32_t i = 0; i < kTotal; ++i)
            toks_all[i] = static_cast<int32_t>(1u + (i * 3u) % (kSynthVocab - 1u));
        std::vector<std::vector<float>> batch_hidden(kTotal), serial_hidden(kTotal);
        std::vector<int32_t> serial_toks = toks_all;
        SynthEngine se_b, se_s;
        std::string why_b, why_s;
        if (!make_synth_engine(fixture.bundle, "16", &se_b, &why_b)) {
            std::printf("FAIL parity batched engine create: %s\n", why_b.c_str()); ++fails; return;
        }
        if (!make_synth_engine(fixture.bundle, "16", &se_s, &why_s)) {
            std::printf("FAIL parity serial engine create: %s\n", why_s.c_str()); ++fails; return;
        }
        auto& rep_b = *se_b.eng->replicas()[0];
        auto& rep_s = *se_s.eng->replicas()[0];
        CHECK(rep_b.st[0].ds41_prefill && rep_b.st[0].batch_M >= 16u);
        if (!rep_b.st[0].ds41_prefill || rep_b.st[0].batch_M < 16u) { ++fails; return; }
        if (!vmengine::Ds41PrefillSafetyTest::prefill(*se_b.eng, rep_b, toks_all.data(), 0u, 16u, &why_b)) {
            std::printf("FAIL parity batched M=16 prefill: %s\n", why_b.c_str()); ++fails; return;
        }
        for (uint32_t m = 0; m < 16u; ++m) {
            batch_hidden[m] = synth_hidden(se_b, 0, m);
            for (uint32_t r = 1; r < 3u; ++r) {
                const auto hr = synth_hidden(se_b, r, m);
                CHECK(hr.size() == batch_hidden[m].size() &&
                      std::memcmp(hr.data(), batch_hidden[m].data(), hr.size() * 4u) == 0);
            }
        }
        if (!vmengine::Ds41PrefillSafetyTest::prefill(*se_b.eng, rep_b, toks_all.data() + 16, 16u, 5u, &why_b)) {
            std::printf("FAIL parity batched tail M=5 prefill: %s\n", why_b.c_str()); ++fails; return;
        }
        for (uint32_t m = 0; m < 5u; ++m) {
            batch_hidden[16u + m] = synth_hidden(se_b, 0, m);
            for (uint32_t r = 1; r < 3u; ++r) {
                const auto hr = synth_hidden(se_b, r, m);
                CHECK(hr.size() == batch_hidden[16u + m].size() &&
                      std::memcmp(hr.data(), batch_hidden[16u + m].data(), hr.size() * 4u) == 0);
            }
        }
        for (uint32_t m = 0; m < kTotal; ++m) {
            if (!vmengine::Ds41PrefillSafetyTest::prefill(*se_s.eng, rep_s, &serial_toks[m], m, 1u, &why_s)) {
                std::printf("FAIL parity serial M=1 prefill token %u: %s\n", m, why_s.c_str()); ++fails; return;
            }
            serial_hidden[m] = synth_hidden(se_s, 0, 0);
        }
        const auto tcb = check_synth_trace(*se_b.be);
        CHECK(tcb.ok);
        if (!tcb.ok) std::printf("FAIL parity batched trace: %s\n", tcb.why.c_str());
        CHECK(tcb.bar0_events > 0u);
        CHECK(se_b.be->unknown.empty());
        CHECK(se_b.be->zero_va == 0u);
        CHECK(se_b.be->max_chunk < 1536u);
        const auto tcs = check_synth_trace(*se_s.be);
        CHECK(tcs.ok);
        if (!tcs.ok) std::printf("FAIL parity serial trace: %s\n", tcs.why.c_str());
        CHECK(se_s.be->unknown.empty());
        CHECK(se_s.be->zero_va == 0u);
        const bool exact_size = batch_hidden[0].size() == 4ull * kSynthHidden;
        CHECK(exact_size);
        float worst = 0.0f;
        for (uint32_t m = 0; m < kTotal; ++m) {
            CHECK(batch_hidden[m].size() == serial_hidden[m].size());
            CHECK(batch_hidden[m].size() == static_cast<size_t>(4u * kSynthHidden));
            if (batch_hidden[m].size() != serial_hidden[m].size()) { ++fails; continue; }
            if (batch_hidden[m].size() != serial_hidden[m].size()) continue;
            float md = 0.0f;
            bool bit_equal = std::memcmp(batch_hidden[m].data(), serial_hidden[m].data(),
                                         batch_hidden[m].size() * sizeof(float)) == 0;
            for (size_t i = 0; i < batch_hidden[m].size(); ++i)
                md = std::max(md, std::fabs(batch_hidden[m][i] - serial_hidden[m][i]));
            worst = std::max(worst, md);
            if (!bit_equal) {
                std::printf("FAIL parity token %u: not bit-exact (max |batch-serial|=%g)\n", m, double(md));
                ++fails;
            }
        }
        std::printf("  numerical parity M=16 + tail M=5 vs serial M=1: %u tokens, max |batch-serial| = %g (bit-exact)\n",
                    kTotal, double(worst));
    }
}

// ---------------------------------------------------------------------------------------------------------
// W43D regressions: FAST_PREFILL 17-token parity with VEGAJET_DS41_VERIFY=6 armed, and the W4 wo_a verify-step
// binding under the verify-layout arena (fast prefill and batched verify share one arena).
// ---------------------------------------------------------------------------------------------------------
struct WoaBaseArgsCpu {
    uint64_t o, weights, out;
    uint32_t m, rows, dg, o_stride, out_stride, flags;
};
static_assert(sizeof(WoaBaseArgsCpu) == 48u, "vjverify::v3::WoABaseArgs is 48 B");

[[maybe_unused]] void run_fast_prefill_verify_suite() {
    SynthFixture fixture;
    if (!fixture.build()) {
        std::printf("FAIL fast-prefill-verify synthetic fixture build\n");
        ++fails;
        return;
    }

    // ---- A. 17/17 fast-prefill parity with VEGAJET_DS41_VERIFY=6 armed.
    {
        configure_synth_env("16");
        set_env("VEGAJET_DS41_VERIFY", "6");
        std::string why;
        SynthEngine se_b, se_s;
        if (!make_synth_engine_from_env(fixture.bundle, &se_b, &why)) {
            std::printf("FAIL fast-prefill parity batched engine: %s\n", why.c_str());
            ++fails;
        } else if (!make_synth_engine_from_env(fixture.bundle, &se_s, &why)) {
            std::printf("FAIL fast-prefill parity per-token engine: %s\n", why.c_str());
            ++fails;
        } else {
            auto& rep_b = *se_b.eng->replicas()[0];
            auto& rep_s = *se_s.eng->replicas()[0];
            CHECK(rep_b.st[0].ds41_prefill && rep_b.st[0].ds41_verify && rep_b.st[0].hy4_hybrid);
            CHECK(!rep_b.st[0].hy4_verify && rep_b.st[0].hybrid_verify_rows == 6u);
            CHECK(rep_b.st[0].batch_M >= 16u && rep_b.st[0].batch_M >= 6u);
            constexpr uint32_t kTotal = 17;
            std::vector<int32_t> toks(kTotal);
            for (uint32_t i = 0; i < kTotal; ++i)
                toks[i] = static_cast<int32_t>(1u + (i * 3u) % (kSynthVocab - 1u));
            std::vector<std::vector<float>> batch_hidden(kTotal), serial_hidden(kTotal);
            if (!vmengine::Ds41PrefillSafetyTest::prefill(*se_b.eng, rep_b, toks.data(), 0u, 16u, &why)) {
                std::printf("FAIL fast-prefill parity M=16: %s\n", why.c_str());
                ++fails;
            } else {
                for (uint32_t m = 0; m < 16u; ++m) {
                    batch_hidden[m] = synth_hidden(se_b, 0u, m);
                    for (uint32_t r = 1u; r < 3u; ++r) {
                        const auto hr = synth_hidden(se_b, r, m);
                        CHECK(hr.size() == batch_hidden[m].size() &&
                              std::memcmp(hr.data(), batch_hidden[m].data(), hr.size() * 4u) == 0);
                    }
                }
                if (!vmengine::Ds41PrefillSafetyTest::prefill(*se_b.eng, rep_b, toks.data() + 16u, 16u, 1u, &why)) {
                    std::printf("FAIL fast-prefill parity tail M=1: %s\n", why.c_str());
                    ++fails;
                } else {
                    batch_hidden[16] = synth_hidden(se_b, 0u, 0u);
                    for (uint32_t m = 0; m < kTotal; ++m) {
                        if (!vmengine::Ds41PrefillSafetyTest::prefill(*se_s.eng, rep_s, &toks[m], m, 1u, &why)) {
                            std::printf("FAIL fast-prefill parity serial token %u: %s\n", m, why.c_str());
                            ++fails;
                            break;
                        }
                        serial_hidden[m] = synth_hidden(se_s, 0u, 0u);
                    }
                    uint32_t equal = 0;
                    for (uint32_t m = 0; m < kTotal; ++m) {
                        CHECK(batch_hidden[m].size() == serial_hidden[m].size());
                        CHECK(batch_hidden[m].size() == static_cast<size_t>(4u * kSynthHidden));
                        if (batch_hidden[m].size() != serial_hidden[m].size() ||
                            batch_hidden[m].size() != static_cast<size_t>(4u * kSynthHidden))
                            continue;
                        const bool bit_eq = std::memcmp(batch_hidden[m].data(), serial_hidden[m].data(),
                                                        batch_hidden[m].size() * sizeof(float)) == 0;
                        CHECK(bit_eq);
                        if (bit_eq) ++equal;
                    }
                    std::printf("  VEGAJET_DS41_VERIFY=6 + FAST_PREFILL: %u/%u tokens bit-exact (M=16 + M=1 vs M=1)\n",
                                equal, kTotal);
                    const auto tc = check_synth_trace(*se_b.be);
                    CHECK(tc.ok);
                    if (!tc.ok) std::printf("FAIL fast-prefill trace: %s\n", tc.why.c_str());
                    CHECK(se_b.be->unknown.empty() && se_b.be->zero_va == 0u);
                }
            }
        }
    }

    // ---- B. W4 wo_a verify steps bind the verify layout (not the scalar fast-prefill layout) when both coexist.
    {
        configure_synth_env("8");
        set_env("VJ_DS41_WOA_W4", "1");
        set_env("VJ_DS41_OLORA_W4_V2", "1");
        set_env("VEGAJET_DS41_VERIFY", "6");
        std::string why;
        bringup::Options bo;
        bo.tp = 3;
        bo.layers = "0,1";
        bo.mtp = "none";
        bo.probe_payload = false;
        bringup::Result r;
        if (!bringup::open_and_plan(fixture.bundle, bo, &r, &why) || !r.ok()) {
            std::printf("FAIL W4 verify plan: %s\n", why.c_str());
            for (const auto& error : r.wc.errors) std::puts(error.c_str());
            ++fails;
            return;
        }
        std::vector<bringup::SourceTensor> overrides;
        if (!bringup::resolve_source_overrides(r, &overrides, &why)) {
            std::printf("FAIL W4 verify source overrides: %s\n", why.c_str());
            ++fails;
            return;
        }
        auto ex = bringup::build_executor(r, overrides, &why);
        if (!ex || !ex->ok()) {
            std::printf("FAIL W4 verify executor: %s\n", why.c_str());
            ++fails;
            return;
        }
        auto be = std::make_shared<SafetyBackend>(8ull << 30);
        vmengine::Options vo;
        vo.tp = 3;
        vo.dp = 1;
        vo.ctx = 64;
        vo.max_batch_slots = 1;
        vo.upload_weights = true;
        vo.plan_override = std::make_shared<const vmplan::TokenPlan>(r.plan);
        vo.tokenize = [](const serve::GenerateRequest&) { return std::vector<int32_t>{1, 2, 3}; };
        vo.detokenize = [](int32_t) { return std::string(); };
        auto engine = vmengine::VmEngine::create(*ex, be, vo, &why);
        if (!engine) {
            std::printf("FAIL W4 verify engine create: %s\n", why.c_str());
            ++fails;
            return;
        }
        auto& rep = *engine->replicas()[0];
        CHECK(rep.st.size() == 3u);
        for (const auto& st : rep.st) {
            CHECK(st.ds41_prefill && st.ds41_verify && st.hy4_hybrid && st.batch_M >= 6u);
            const size_t n_w4 = static_cast<size_t>(std::count_if(st.standalone.begin(), st.standalone.end(),
                [](const auto& sd) {
                    return sd.object == vmds41::kWoAW4V2Object || sd.object == vmds41::kWoAW4UltraObject ||
                           sd.object == vmds41::kWoAW4Object;
                }));
            CHECK(n_w4 > 0u);
        }
        const int32_t toks[] = {1, 4, 2, 8, 3};
        constexpr uint32_t M = sizeof(toks) / sizeof(*toks);
        if (!vmengine::Ds41PrefillSafetyTest::prefill(*engine, rep, toks, 0u, M, &why)) {
            std::printf("FAIL W4 verify prefill M=5: %s\n", why.c_str());
            ++fails;
            return;
        }
        size_t woa_seen = 0, layout_diff = 0;
        for (size_t rank = 0; rank < rep.st.size(); ++rank) {
            const auto& st = rep.st[rank];
            for (size_t si = 0; si < st.standalone.size(); ++si) {
                const auto& sd = st.standalone[si];
                if (sd.object != vmds41::kWoAW4V2Object && sd.object != vmds41::kWoAW4UltraObject &&
                    sd.object != vmds41::kWoAW4Object)
                    continue;
                if (!st.standalone_args || si >= st.standalone_args->size()) continue;
                const auto& ov = (*st.standalone_args)[si];
                if (ov.size() != sizeof(WoaBaseArgsCpu)) continue;
                WoaBaseArgsCpu orig{};
                std::memcpy(&orig, ov.data(), sizeof orig);
                std::vector<uint8_t> step_args;
                if (!vmengine::Ds41PrefillSafetyTest::woa_w4_verify_probe(*engine, st, si, M, &step_args)) {
                    CHECK(false);
                    continue;
                }
                ++woa_seen;
                CHECK(step_args.size() == sizeof(WoaBaseArgsCpu));
                if (step_args.size() != sizeof(WoaBaseArgsCpu)) continue;
                WoaBaseArgsCpu a{};
                std::memcpy(&a, step_args.data(), sizeof a);
                CHECK(a.m == M && a.weights == orig.weights && a.rows == orig.rows && a.dg == orig.dg &&
                      a.flags == orig.flags);
                const auto* sin = st.ds41_verify_layout.find(sd.launch, orig.o);
                const auto* sout = st.ds41_verify_layout.find(sd.launch, orig.out);
                CHECK(sin && sout);
                if (!sin || !sout) continue;
                const uint64_t exp_o =
                    vmengine::ds41rows::row(st.batch_values, sin->offset, st.batch_M, 0, sin->bytes) + (orig.o - sin->scalar);
                const uint64_t exp_out =
                    vmengine::ds41rows::row(st.batch_values, sout->offset, st.batch_M, 0, sout->bytes) + (orig.out - sout->scalar);
                CHECK(a.o == exp_o);
                CHECK(a.out == exp_out);
                const uint64_t scalar_o = vmengine::ds41rows::row(st.batch_values, sin->scalar - st.values, st.batch_M, 0, sin->bytes);
                const uint64_t scalar_out = vmengine::ds41rows::row(st.batch_values, sout->scalar - st.values, st.batch_M, 0, sout->bytes);
                if (exp_o != scalar_o || exp_out != scalar_out) ++layout_diff;
            }
        }
        std::printf("  W4 verify M=5: %zu steps probed, %zu verify-layout distinct from scalar layout\n",
                    woa_seen, layout_diff);
        CHECK(woa_seen > 0u);
        CHECK(layout_diff > 0u);
    }
}

// ---------------------------------------------------------------------------------------------------------
// W45A regression: VJ_DS41_FAST_PREFILL=1 + VEGAJET_DS41_VERIFY=6 on DS4.1 must arm fast chunked prefill and
// preserve the DS4.1 batched verify path (VJ_DS41_FAST_VERIFY=1 + GU_COMPACT / dense_v4 / down_v4 /
// template_cache) at M = 2..6, with hy4_verify (VJ_HY4_BATCH verify=1) OFF. Before the fix fast prefill raised
// the shared batch_M above 6, the DS4.1 verify probe rejected "k7 verify needs M = 2..6", and decode verify fell
// back to serial M=1 (93.24 ms/step instead of the 36.07 ms fast verify path).
// ---------------------------------------------------------------------------------------------------------
[[maybe_unused]] void run_fast_prefill_verify_decouple_test() {
    SynthFixture fixture;
    if (!fixture.build()) {
        std::printf("FAIL W45A decouple synthetic fixture build\n");
        ++fails;
        return;
    }
    configure_synth_env("8");
    set_env("VEGAJET_DS41_VERIFY", "6");
    set_env("VJ_DS41_FAST_VERIFY", "1");
    set_env("VJ_DS41_VERIFY_GU_COMPACT", "1");
    set_env("VJ_DS41_VERIFY_DENSE_V4", "1");
    set_env("VJ_DS41_VERIFY_DOWN_V3", "1");
    set_env("VJ_DS41_VERIFY_DOWN_V4", "1");
    set_env("VJ_DS41_VERIFY_TEMPLATE_CACHE", "1");
    set_env("VJ_DS41_VERIFY_HOST_FAST", "1");
    std::string why;
    SynthEngine se;
    if (!make_synth_engine_from_env(fixture.bundle, &se, &why)) {
        std::printf("FAIL W45A decouple engine create: %s\n", why.c_str());
        ++fails;
        return;
    }
    auto& rep = *se.eng->replicas()[0];
    CHECK(rep.st.size() == 3u);
    for (const auto& st : rep.st) {
        // Fast prefill is armed for its own M<=8 chunk width.
        CHECK(st.ds41_prefill);
        CHECK(st.batch_M == 8u);
        CHECK(st.ds41_prefill_max_M == 8u);
        CHECK(st.fast_kernels.size() == 17u);
        // DS4.1 fast verify stays selected at M=2..6 and is NOT the Hy4 batch verify path.
        CHECK(st.ds41_verify);
        CHECK(!st.hy4_verify);
        CHECK(!st.hy4_prefill);
        CHECK(st.hybrid_verify_rows == 6u);
        CHECK(st.ds41_verify_dense == vmds41::VerifyDense::V4);
        CHECK(st.ds41_verify_k.count(vjverify::compact::prep(6)) > 0u);
        CHECK(st.ds41_verify_k.count(vjverify::compact::gu(6, false)) > 0u);
        CHECK(st.ds41_verify_k.count(vjdensev4::symbol(6, vjdensev4::kW4A4)) > 0u);
        CHECK(st.ds41_verify_k.count(vjdensev4::symbol(6, vjdensev4::kQ8)) > 0u);
        CHECK(st.ds41_verify_k.count(vjverify::downv4::kM6Symbol) > 0u);
        CHECK(st.ds41_verify_k.count(vjds41seed::kSymbol) > 0u);
    }
    std::printf("  W45A decouple: fast prefill M<=8 armed; DS4.1 fast verify M=2..6 selected "
                "(GU_COMPACT/dense_v4/down_v4/template_cache), VJ_HY4_BATCH verify=1 off\n");
}

// Use the production geometry and the production pack binder, dropping large uploads in the mock.
// This complements the numerical synthetic suite; it is a dispatch/ABI check, not a GPU oracle.
void run_promoted_schedule(const std::string& pack, bool raw_boundary = false, bool w40 = false, bool raw = false,
                           bool sol = false) {
    apply_ds41_promoted_defaults();
    // These layers contain external Engram weights. Hash I/O is not needed to exercise
    // the W4/sharded-attention/HC dispatch contracts.
    set_env("VJ_DS41_ENGRAM", "0");
    set_env("VJ_DS41_FAST_PREFILL", raw_boundary ? "0" : "1");
    set_env("VJ_DS41_FUSE_ATTN_BOUNDARY", raw_boundary && !raw ? "1" : "0");
    if (raw) {
        set_env("VEGAJET_DS41_VERIFY", "0");
        set_env("VJ_DS41_RAW_SOL_V2", sol ? "1" : "0");
        set_env("VJ_DS41_RAW_650GBS", sol ? "0" : "1");
        set_env("VJ_DS41_RAW_MEGA_FUSE", sol ? "0" : "1");
        if (sol) {
            // The promoted defaults enable the overlap/fused WO-B decode receiver; this regression pins the
            // unfused SOL table (raw_wob + sol_mega) that the assertions below inspect.
            set_env("VJ_DS41_RAW_WOB_AR_OVERLAP", "0");
            set_env("VJ_DS41_RAW_WOB_MEGA_FUSE", "0");
        }
    }
    set_env("VJ_DS41_ROUTER_ONEPASS", raw_boundary && !w40 ? "1" : "0");
    set_env("VJ_DS41_ROUTER_SUPER", w40 ? "1" : "0");
    set_env("VJ_DS41_HC_BOUNDARY_V3", w40 ? "1" : "0");
    bringup::Options bo;
    bo.tp = 3;
    bo.layers = "0,1";
    bo.mtp = "none";
    bo.probe_payload = false;
    bringup::Result r;
    std::string why;
    if (!bringup::open_and_plan(pack, bo, &r, &why) || !r.ok()) {
        std::printf("FAIL promoted pack plan: %s\n", why.c_str());
        for (const auto& error : r.wc.errors) std::puts(error.c_str());
        ++fails;
        return;
    }
    CHECK(r.plan.shard_attn_tp3 && r.plan.is_shard_attn_layer(0));
    bool dual = false, mega = false;
    for (const auto& l : r.plan.launches) {
        dual |= l.tag == (raw ? vmds41::kTagDualQkvRms : vmds41::kTagTrunkGemvDual);
        mega |= l.attrs.count("hc_mega") != 0;
    }
    CHECK(dual && mega);
    std::vector<bringup::SourceTensor> overrides;
    auto ex = bringup::resolve_source_overrides(r, &overrides, &why) ? bringup::build_executor(r, overrides, &why) : nullptr;
    auto be = std::make_shared<SafetyBackend>(32ull << 30);
    be->discard_large_uploads = true;
    vmengine::Options vo;
    vo.tp = 3; vo.ctx = 256;
    for (auto& ov : overrides) vo.source_overrides.emplace(ov.name, std::move(ov.bytes));
    vo.tokenize = [](const serve::GenerateRequest&) { return std::vector<int32_t>{1}; };
    vo.detokenize = [](int32_t) { return std::string(); };
    vo.plan_override = std::make_shared<const vmplan::TokenPlan>(r.plan);
    auto engine = ex ? vmengine::VmEngine::create(*ex, be, vo, &why) : nullptr;
    if (!engine) {
        std::printf("FAIL promoted VM create: %s\n", why.c_str());
        ++fails;
        return;
    }
    auto& rep = *engine->replicas()[0];
    if (raw) {
        CHECK(rep.st.size() == 3);
        const bool overlap = sol && vmplan::ds41_toggles_from_env().raw_wob_ar_overlap;
        for (size_t t = 0; t < rep.st.size(); ++t) {
            const auto& s = rep.st[t];
            unsigned woa = 0, gu = 0, down = 0, hc = 0, chain = 0, duals = 0, csa = 0, wob = 0;
            uint64_t partial = 0;
            vjwob::Push producer{};
            for (size_t i = 0; i < s.standalone.size(); ++i) {
                const auto& d = s.standalone[i];
                const auto& bytes = (*s.standalone_args)[i];
                woa += d.symbol == "vj_ds41_raw_woa";
                gu += d.symbol == "vj_ds41_raw_gu";
                chain += d.symbol == (sol ? "vj_ds41_sol_chain" : "vj_ds41_attn_chain");
                if (overlap && d.symbol == "vj_ds41_raw_wob_bar0") {
                    ++wob;
                    CHECK(bytes.size() == sizeof producer && d.grid_x == 40 * 512 && d.wg_x == 512);
                    if (bytes.size() != sizeof producer) continue;
                    std::memcpy(&producer, bytes.data(), sizeof producer);
                    CHECK(producer.w && producer.ws && producer.x && producer.me == t && producer.status);
                    CHECK(producer.cols >= 2048 && producer.cols <= 4096 && !(producer.cols % 32));
                    CHECK(!s.straight_all_ar && !d.bar0_ar_tiles && d.bar0_epoch_off == UINT32_MAX);
                    const auto& packet = s.launches.at(d.launch);
                    CHECK(packet.system_collective && !packet.rank_local && !packet.bar0_collective);
                }
                if (sol && d.symbol == "vj_ds41_raw_wob") {
                    CHECK(!overlap);
                    ++wob;
                    CHECK(bytes.size() == 64 && d.grid_x == 320 * 256 && d.wg_x == 256);
                    if (bytes.size() == 64) std::memcpy(&partial, bytes.data() + 32, 8);
                }
                if (sol && d.symbol == "vj_ds41_sol_dual") {
                    ++duals;
                    CHECK(bytes.size() == 160 && d.grid_x == 104 * 512 && d.wg_x == 512);
                    uint64_t table = 0;
                    if (bytes.size() == 160) std::memcpy(&table, bytes.data()+88, 8);
                    CHECK(table && !(table & 15));
                }
                if (sol && d.symbol == "vj_ds41_sol_csa") {
                    ++csa;
                    CHECK(bytes.size() == 128 && d.grid_x >= 16*4*256 && d.grid_x % (4*256) == 0 && d.wg_x == 256);
                    CHECK(d.csa_ultra_patch < s.grid_patches.size());
                    if (d.csa_ultra_patch < s.grid_patches.size()) {
                        const auto& g = s.grid_patches[d.csa_ultra_patch];
                        CHECK(g.sol_csa && g.grid_at(20) == d.grid_x && g.kernel_at(20) != g.kernel_at(513));
                    }
                }
                if (sol && d.symbol == "vj_ds41_k7_down") {
                    ++down;
                    CHECK(d.grid_x == 59 * 1024 && d.wg_x == 1024 && d.bar0_ar_tiles == 59);
                }
                if (d.symbol == "vj_ds41_raw_down") {
                    CHECK(!sol);
                    ++down;
                    CHECK(d.grid_x == 180 * 512 && d.wg_x == 512 && d.bar0_ar_tiles == 60);
                    vjds41spec::K7DownArgs a{};
                    CHECK(bytes.size() == sizeof a);
                    if (bytes.size() != sizeof a) continue;
                    std::memcpy(&a, bytes.data(), sizeof a);
                    CHECK(a.ar.tile_rows == 86 && a.ar.me == t && a.ar.epoch && a.hc);
                    CHECK(a.ar.partial && a.ar.partial != a.ar.out && a.ar.out == d.bar0_va);
                }
                if (d.symbol == (overlap ? "vj_ds41_raw_mega_recv" : sol ? "vj_ds41_sol_mega" : "vj_ds41_raw_mega")) {
                    ++hc;
                    CHECK(bytes.size() == 272 && d.wg_x == (overlap ? 512 : 256) && d.grid_x == (overlap ? 40 : sol ? 58 : 49) * d.wg_x);
                    if (bytes.size() != 272) continue;
                    vjds41spec::HcBoundaryArgs a{};
                    std::memcpy(&a, bytes.data(), sizeof a);
                    uint64_t table = 0;
                    std::memcpy(&table, bytes.data() + sizeof a, 8);
                    CHECK(table && !(table & 15u) && a.status && a.scratch && a.y && a.me == t && a.epoch);
                    CHECK(d.bar0_ar_tiles == 40 && a.tile_rows == 128 && d.bar0_va == a.partial);
                    if (overlap) {
                        CHECK(i && s.standalone[i-1].symbol == "vj_ds41_raw_wob_bar0");
                        CHECK(producer.status == a.status && producer.epoch_va);
                        for (unsigned c = 0; c < 3; ++c)
                            CHECK(producer.rx[c] == a.peer_rx[c] && producer.flag[c] == a.peer_flag[c]);
                        const auto it = std::find(s.ar_epoch_dst.begin(), s.ar_epoch_dst.end(), producer.epoch_va);
                        CHECK(it != s.ar_epoch_dst.end());
                        if (it != s.ar_epoch_dst.end()) {
                            const auto ai = it - s.ar_epoch_dst.begin();
                            CHECK(s.ar_epoch_mirror_host.at(ai).first == i);
                            CHECK(s.ar_epoch_mirror.at(ai) == d.kernarg_va + d.bar0_epoch_off);
                        }
                    } else if (sol) {
                        CHECK(partial && partial == a.partial && i && s.standalone[i-1].symbol == "vj_ds41_raw_wob");
                        partial = 0;
                    }
                    CHECK(d.bar0_epoch_off == offsetof(vjds41spec::HcBoundaryArgs, epoch));
                }
            }
            CHECK(woa == 2 && gu == 2 && down == 2 && hc == 2 && chain == 2);
            if (sol) CHECK(duals == 2 && csa == 2 && wob == 2);
        }
        return;
    }
    if (raw_boundary) {
        CHECK(rep.st.size() == 3);
        for (size_t t = 0; t < rep.st.size(); ++t) {
            const auto& s = rep.st[t];
            size_t boundaries = 0, routers = 0, v3_count = 0;
            for (size_t i = 0; i < s.standalone.size(); ++i) {
                const auto& d = s.standalone[i];
                if (d.symbol == (w40 ? vjds41super::kSymbol : vjds41onepass::kSymbol)) {
                    ++routers;
                    if (w40) {
                        CHECK(d.kernarg_bytes == sizeof(vjds41super::Args));
                        CHECK(d.wg_x == vjds41super::kThreads && d.grid_x == vjds41super::kGroups * d.wg_x);
                    }
                }
                if (d.symbol == vjhcboundaryv3::kSymbol) {
                    ++v3_count;
                    const auto& bytes = (*s.standalone_args)[i];
                    vjds41spec::HcBoundaryArgs a{};
                    CHECK(bytes.size() == sizeof a);
                    if (bytes.size() != sizeof a) continue;
                    std::memcpy(&a, bytes.data(), sizeof a);
                    CHECK(d.wg_x == vjhcmega::kThreads && d.grid_x == vjhcmega::kBlocks * d.wg_x);
                    CHECK(d.bar0_ar_tiles == 20 && d.bar0_epoch_off == offsetof(vjds41spec::HcBoundaryArgs, epoch));
                    CHECK(d.bar0_va == a.partial && a.scratch && a.status && a.me == t && a.nranks == 3 && a.epoch == 1);
                }
                if (d.symbol != "vj_ds41_hc_attn_boundary_fused") continue;
                ++boundaries;
                const auto& bytes = (*s.standalone_args)[i];
                vjds41spec::K7AttnBoundaryArgs a{};
                CHECK(bytes.size() == sizeof a);
                if (bytes.size() != sizeof a) continue;
                std::memcpy(&a, bytes.data(), sizeof a);
                CHECK(d.wg_x == 1024 && d.grid_x == 59 * d.wg_x);
                CHECK(d.bar0_ar_tiles == 59 && d.bar0_epoch_off == offsetof(vjds41spec::K7AttnBoundaryArgs, epoch));
                CHECK(d.bar0_va == a.ar_out && d.bar0_va != a.down_img);
                CHECK(a.me == t && a.nranks == 3 && a.epoch == 1 && a.tile_rows == 88);
                CHECK(a.hc && a.pre_in && a.pre_out && a.post_out && a.comb_out && a.yq8 && a.yq8s);
                CHECK(a.ar_out && a.eaq && a.eas && a.easum && a.idx && a.w && a.peer_tbl && a.status);
            }
            CHECK(boundaries == 1 && routers == 2 && v3_count == (w40 ? 2u : 0u));
        }
        std::printf("  raw TP3: checked bound FFN->attention boundary and %s on all ranks\n",
                    w40 ? "Super routers + V3 boundaries" : "one-pass routers");
        return;
    }
    for (const auto& rank : rep.st) CHECK(rank.ds41_prefill && rank.batch_M >= 5u);
    be->capture_promoted = true;
    be->discard_large_uploads = false;
    const int32_t tokens[] = {1, 4, 2, 8, 3};
    constexpr uint32_t M = sizeof(tokens) / sizeof(*tokens);
    if (!vmengine::Ds41PrefillSafetyTest::prefill(*engine, rep, tokens, 0, M, &why)) {
        std::printf("FAIL promoted M=5 prefill: %s\n", why.c_str());
        ++fails;
        return;
    }
    CHECK(be->total_dispatches > 0);
    // Compare each rank's actual batched V2 dispatch to its M=1 launch image.
    // In particular, rank >0's input can point inside a full-width activation slot.
    for (size_t t = 0; t < rep.st.size(); ++t) {
        const auto& s = rep.st[t];
        size_t woa_count = 0, mega_count = 0, dual_count = 0;
        size_t si = 0;
        for (const auto& [name, bd] : be->promoted[t]) {
            if (name == "vj_ds41_hc_boundary_mega") {
                ++mega_count;
                CHECK(bd.system_collective && bd.bar0_collective && bd.bar0_epoch && bd.barrier);
                continue;
            }
            if (name != vmds41::kWoAW4V2Symbol) { ++dual_count; continue; }
            ++woa_count;
            while (si < s.standalone.size() && s.standalone[si].symbol != name) ++si;
            if (si == s.standalone.size()) { CHECK(false); break; }
            const auto& sd = s.standalone[si];
            const auto& orig = (*s.standalone_args)[si++];
            struct Args { uint64_t in, weights, out; uint32_t m, rows, dg, in_stride, out_stride, flags; };
            static_assert(sizeof(Args) == 48);
            if (orig.size() != sizeof(Args) || bd.kernarg_bytes != sizeof(Args)) { CHECK(false); break; }
            Args a{}, b{};
            std::memcpy(&a, orig.data(), sizeof a);
            std::memcpy(&b, bd.kernarg, sizeof b);
            const auto check_operand = [&](uint64_t va, uint64_t batch_va, uint64_t stride) {
                const auto span = std::find_if(sd.value_spans.begin(), sd.value_spans.end(),
                                               [&](const auto& v) { return va >= v.first && va - v.first < v.second; });
                if (span == sd.value_spans.end()) { CHECK(false); return; }
                const auto base = s.batch_values + (span->first - s.values) * s.batch_M;
                for (uint32_t m = 0; m < M; ++m)
                    CHECK(batch_va + m * stride == base + m * span->second + va - span->first);
            };
            CHECK(a.m == 1 && b.m == M && bd.grid_z == M && bd.grid_x == sd.grid_x && bd.grid_y == sd.grid_y);
            CHECK(a.weights == b.weights && a.rows == b.rows && a.dg == b.dg && a.flags == b.flags);
            check_operand(a.in, b.in, b.in_stride * 2ull);
            check_operand(a.out, b.out, b.out_stride * ((b.flags & vmds41::kFlagOutF32) ? 4ull : 2ull));
        }
        CHECK(woa_count == 2 && mega_count == 2 * M && dual_count == 2 * M);
    }
    std::printf("  promoted TP3 M=5: %zu packets over %zu submissions\n", be->total_dispatches, be->chunk_sizes.size());
}

}  // namespace

#ifdef VJ_W43D_FAST_PREFILL_ONLY
int main() {
    run_fast_prefill_verify_suite();
    run_fast_prefill_verify_decouple_test();
    if (fails) {
        std::printf("test_ds41_fast_prefill: %d FAILED\n", fails);
        return 1;
    }
    std::puts("test_ds41_fast_prefill: PASS");
    return 0;
}
#else
int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--serve-pack") {
        SynthFixture fixture;
        if (!fixture.build()) return 1;
        // Deliberately put the tokenizer in the manifest-adjacent source, not at the pack root.
        std::ofstream tok(fixture.dir + "/source/tokenizer.json");
        tok << R"({"model":{"vocab":{"H":2,"e":3,"l":4,"o":5},"merges":[]},"added_tokens":[
          {"id":0,"content":"<｜begin▁of▁sentence｜>","special":true},
          {"id":1,"content":"<｜end▁of▁sentence｜>","special":true},
          {"id":6,"content":"<｜System｜>","special":false},
          {"id":7,"content":"<｜User｜>","special":false},
          {"id":8,"content":"<｜Assistant｜>","special":false},
          {"id":9,"content":"<think>","special":false},
          {"id":10,"content":"</think>","special":false},
          {"id":11,"content":"｜DSML｜","special":false}]})";
        tok.close();
        auto dry_run = [&](const char* cmd, const std::vector<const char*>& extra = {},
                           const char* setting = nullptr) {
            int out[2];
            if (::pipe(out) != 0) { ++fails; return std::string(); }
            const pid_t child = ::fork();
            if (child == 0) {
                ::close(out[0]);
                if (::dup2(out[1], STDOUT_FILENO) < 0 || ::dup2(out[1], STDERR_FILENO) < 0) ::_exit(127);
                ::close(out[1]);
                std::vector<const char*> args{argv[2], cmd, fixture.bundle.c_str(), "--dry-run", "--gpu", "0-2"};
                args.insert(args.end(), extra.begin(), extra.end());
                args.push_back(nullptr);
                std::string root = "VJ_SYSFS_ROOT=" + fixture.dir;
                char* const env[] = {root.data(), const_cast<char*>(setting), nullptr};
                ::execve(argv[2], const_cast<char* const*>(args.data()), env);
                ::_exit(127);
            }
            ::close(out[1]);
            std::string text;
            char buf[4096];
            for (ssize_t n; (n = ::read(out[0], buf, sizeof(buf))) > 0;) text.append(buf, static_cast<size_t>(n));
            ::close(out[0]);
            int status = 0;
            const bool ok = child > 0 && ::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0;
            if (!ok) std::fprintf(stderr, "%s dry run: %s\n", cmd, text.c_str());
            CHECK(ok);
            return text;
        };
        auto policy = [](const std::string& text) {
            const size_t start = text.find("DS4.1 policy requested:");
            if (start == std::string::npos) return std::string();
            CHECK(text.find("DS4.1 policy requested:", start + 1) == std::string::npos);
            return text.substr(start, text.find('\n', start) - start);
        };
        const auto report = dry_run("serve");
        std::puts(report.c_str());
        CHECK(report.find("architecture: deepseek_v41") != std::string::npos);
        CHECK(report.find("source/tokenizer.json (BOS=0 EOS=1)") != std::string::npos);
        CHECK(report.find("DeepSeek-V4.1 + DSML (9 probe tokens)") != std::string::npos);
        const auto baseline = policy(report);
        CHECK(baseline.find("effective: tp=3 ctx=8192 slots=1 verify=12 cascade=1 vram_kernarg=1") != std::string::npos);
        for (const char* cmd : {"bench", "run"}) {
            CHECK(policy(dry_run(cmd)) == baseline);
            CHECK(policy(dry_run(cmd, {"--raw"})) == baseline); // raw prompt, not raw engine
            CHECK(policy(dry_run(cmd, {"--dspark-p-min", "0"})).find("p_min=0") != std::string::npos);
        }
        CHECK(policy(dry_run("serve", {"--raw"})).find("mode=raw") != std::string::npos);
        for (const char* cmd : {"bench", "run", "serve"}) {
            CHECK(policy(dry_run(cmd, {"--spec", "off"}, "VJ_SPEC=auto")).find("mode=spec-off") != std::string::npos);
            CHECK(policy(dry_run(cmd, {}, "VJ_DS41_NO_DEFAULTS=1")).find("mode=no-defaults") != std::string::npos);
        }
        CHECK(report.find("shard_attn=1") != std::string::npos && report.find("fast_prefill=0") != std::string::npos);
        return fails ? 1 : 0;
    }
    if (argc == 3 && (std::string(argv[1]) == "--promoted" || std::string(argv[1]) == "--raw-boundary" ||
                      std::string(argv[1]) == "--raw-w40" || std::string(argv[1]) == "--raw-w42" ||
                      std::string(argv[1]) == "--raw-sol")) {
        if (!bringup::is_pack_dir(argv[2])) return 77;
        run_promoted_schedule(argv[2], std::string(argv[1]) != "--promoted", std::string(argv[1]) == "--raw-w40",
                              std::string(argv[1]) == "--raw-w42" || std::string(argv[1]) == "--raw-sol",
                              std::string(argv[1]) == "--raw-sol");
        return fails ? 1 : 0;
    }
    // Hermetic flush-helper negative controls and synthetic DS4.1 geometry always run (CPU only).
    run_flush_preflight_tests();
    run_padded_router_packet_test();
    run_synthetic_suite();
    run_fast_prefill_verify_decouple_test();
    run_raw_prefill_parity_test();
    const char* env = std::getenv("VJ_DS41_PACK");
    const std::string pack = argc > 1 && argv[1][0] ? argv[1] : (env ? env : "");
    if (pack.empty() || !bringup::is_pack_dir(pack)) {
        std::printf("test_ds41_prefill_safety: optional VJ_DS41_PACK absent (synthetic checks still executed)\n");
    } else {
        struct Case { bool k7_moe, k7_hc_post, upload; };
        // 1) The reported hang config: HC_FUSED, non-k7 grouped MoE -> per-token hc_post_ar_fused BAR0 AllReduce.
        // 2) HC_FUSED + K7_MOE, K7_HC_POST=0 (batched hc_post after the grouped MoE AR).
        // 3) HC_FUSED + K7_MOE, K7_HC_POST=1 (compact vj_ds41_hc_post epilogue geometry).
        const Case cases[] = {{false, false, true}, {true, false, true}, {true, true, true}};
        for (const Case& c : cases) {
            const CaseResult r = run_case(pack, c.k7_moe, c.k7_hc_post, c.upload);
            if (!r.ok) {
                std::printf("FAIL case (K7_MOE=%d K7_HC_POST=%d): %s\n", int(c.k7_moe), int(c.k7_hc_post), r.why.c_str());
                ++fails;
            }
        }
    }
    if (fails) {
        std::printf("test_ds41_prefill_safety: %d FAILED\n", fails);
        return 1;
    }
    std::puts("test_ds41_prefill_safety: PASS");
    return 0;
}
#endif  // VJ_W43D_FAST_PREFILL_ONLY
