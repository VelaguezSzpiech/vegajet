// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_engine.hpp"
#include "core/vm_split_policy.hpp"
#include "core/vm_dataflow.hpp"
#include "core/vm_lower_hy4.hpp"
#include "core/rope_table.hpp"
#include "core/quant_repacker.hpp"
#include "core/rmsnorm_absorb.hpp"
#include <numeric>

#include "core/engram_hash.hpp"
#include "core/eq2_moe_dispatch.hpp"
#include "core/eq2_moe_union.hpp"
#include "core/host_tiering.hpp"
#include "core/hot_cluster.hpp"
#include "core/hw_profile.hpp"
#include "core/kfd_queue_memory.hpp"
#include "core/ple_pregather.hpp"
#include "core/prefill_planner.hpp"
#include "core/prefill_toggles.hpp"
#include "core/sharder.hpp"
#include "core/spec_cascade.hpp"
#include "core/vm_weight_upload.hpp"
#include "ops/kernels/vj_vm_engram.hpp"
#include "ops/kernels/vj_vm_straight_desc.hpp"
// Eq3 GDN tree launch plan / FP32 tape contract, shared verbatim with ops/kernels/vj_vm_spec_ops.hip.
#include "ops/kernels/vj_vm_spec_ops_ref.hpp"
#include "ops/universal_support.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <set>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <thread>

namespace vegajet::vmengine {

namespace {

constexpr uint64_t kAlign = 256;
// Eq3 GDN tree candidate width: the tape, the plan's record stride and pa[] are sized for it, while the kernels
// themselves are dimension-generic (up to vm::kMaxTreeTokens). 8 covers the draft widths the spec cascade submits
// and keeps the per-layer scratch at a few hundred KiB.
constexpr uint32_t kEq3TreeNodes = 8u;

bool is_gemv(uint32_t op) { return vmplan::is_gemv_op(op); }

// "blk.<L>." prefix -> L, else -1
int32_t layer_of(const std::string& n) {
    if (n.rfind("blk.", 0) != 0) return -1;
    return static_cast<int32_t>(std::strtol(n.c_str() + 4, nullptr, 10));
}

struct Weight {
    std::string name;
    int32_t layer;
    uint64_t bytes, rows, cols;
    bool expert;
    double reads;
    uint64_t va = 0;
    bool host = false;
    uint64_t experts = 1, per = 0;     // projections: experts in the tensor, rows per expert
    std::vector<shard::Range> split;   // per rank: [begin, end) of each expert's rows
    std::vector<shard::Range> ksplit;  // per rank: [begin, end) of the input columns (K-split projections)
    std::vector<std::vector<shard::Range>> pieces;  // per rank: multi-range bands (GDN QKV/conv/dt/a/out)
    vmsplit::Mode mode = vmsplit::Mode::Rows;
    bool f32 = false;  // a dense FP32 image (the lossless router read by GemvF32), replicated on every rank
    bool rank0_only = false;  // embedded MTP layer: kept whole on rank 0 only (zero draft AllReduce)
};

}  // namespace

// ------------------------------------------------------------------------------------------------ engine

std::unique_ptr<VmEngine> VmEngine::create(const universal::Executor& ex, std::shared_ptr<Backend> be, Options opt,
                                           std::string* why) {
    const auto fail = [why](const std::string& w) {
        if (why) *why = w;
        return std::unique_ptr<VmEngine>();
    };
    if (!ex.ok()) return fail("the artifact was refused by the support gate");
    if (!be) return fail("no backend");
    if (opt.tp < 1 || opt.tp > vmar::kMaxCards) return fail("tp must be 1..4");
    if (opt.dp < 1) return fail("dp must be >= 1");
    if (!opt.tokenize || !opt.detokenize) return fail("tokenize / detokenize hooks are required");
    if (static_cast<uint64_t>(opt.tp) * opt.dp > be->ranks())
        return fail("tp x dp = " + std::to_string(opt.tp * opt.dp) + " ranks, the backend has " + std::to_string(be->ranks()));
    std::unique_ptr<VmEngine> e(new VmEngine());
    e->be_ = std::move(be);
    e->opt_ = std::move(opt);
    if (const char* w = std::getenv("VJ_VM_WGS")) {  // diagnostics: persistent workgroups per launch (default 240)
        const long v = std::strtol(w, nullptr, 10);
        if (v >= 1 && v <= 240) e->opt_.workgroups = static_cast<uint32_t>(v);
    }
    if (std::getenv("VJ_VM_OP_PROFILE")) e->opt_.cache_policy |= 0x80000000u;
    if (const char* fd = std::getenv("VEGAJET_FAST_DOT8"); fd && std::strcmp(fd, "1") == 0)
        e->opt_.cache_policy |= 0x40000000u;
    // Eq3 GDN tree wiring. Off by default: with the toggle unset or != "1" no tree scratch is allocated and the
    // GDN ops keep the sequential/batched kernels, so the default runtime path is unchanged.
    if (const char* eq3 = std::getenv("VEGAJET_EQ3_GDN_TREE")) e->eq3_gdn_ = std::strcmp(eq3, "1") == 0;
    if (const char* dep = std::getenv("VEGAJET_DEP_RATIO")) {
        const double r = std::max(0.0, std::min(0.99, std::atof(dep)));
        e->opt_.cache_policy |= (static_cast<uint32_t>(std::lround(r * 255.0)) & 0xffu) << 16;
    }
    e->plan_ = vmplan::build_token_plan(ex.description(), ex.formats().expert, e->opt_.tp);
    if (e->opt_.tp > 1 && e->plan_.replicate_mixer) {
        std::fprintf(stderr,
                     "[vegajet] WARNING: TP=%u running with replicated token mixer (KV/GDN state & mixer weights "
                     "triplicated across ranks; %s).\n",
                     e->opt_.tp,
                     std::getenv("VEGAJET_REPLICATE_MIXER") ? "VEGAJET_REPLICATE_MIXER=1"
                                                            : "head/group geometry not evenly shardable");
    }
    e->plan_hc_ = ex.description().dims.hc_streams;
    e->spec_plan_ = e->opt_.spec_plan;
    if (!e->plan_.complete()) return fail("the token plan has unimplemented capabilities: " + e->plan_.summary());
    for (const auto& l : e->plan_.launches) e->ops_ += static_cast<uint32_t>(l.ops.size());
    if (!e->setup_engram(ex, why)) return nullptr;
    if (!e->setup_ple(ex, why)) return nullptr;
    if (e->plan_.max_ctx && e->opt_.ctx > e->plan_.max_ctx) {  // exact only up to the bound (core/vm_lower_qwen4exp.hpp)
        e->gaps_.push_back("context capped at " + std::to_string(e->plan_.max_ctx) + " tokens (" +
                           std::to_string(e->opt_.ctx) + " requested): the QSA indexer is not lowered, dense attention is "
                           "exact only while the context fits indexer.top_k");
        e->opt_.ctx = e->plan_.max_ctx;
    }
    e->emb_ = std::make_unique<WeightStreamer>();
    {
        std::string ew;
        if (!e->emb_->open(ex.artifact(), &ew)) return fail("embedding reader: " + ew);
        const GgufTensorInfo* ti = e->emb_->find("token_embd.weight");
        std::string path;
        uint64_t off = 0;
        if (ti && e->emb_->locate("token_embd.weight", &path, &off)) {
            const auto& dec = quant::DecoderRegistry::instance();
            const auto dt = static_cast<quant::DiskQuantType>(ti->type);
            e->emb_cols_ = ti->ne[0];
            e->emb_rows_ = ti->ne[1];
            e->emb_type_ = ti->type;
            e->emb_rb_ = dec.row_bytes(dt, e->emb_cols_);
            e->emb_off_ = off;
            e->emb_fd_ = ::open(path.c_str(), O_RDONLY);
        }
    }
    for (uint32_t d = 0; d < e->opt_.dp; ++d) {
        auto r = std::make_unique<Replica>();
        for (uint32_t t = 0; t < e->opt_.tp; ++t) r->ranks.push_back(d * e->opt_.tp + t);
        std::string w;
        if (!e->setup_replica(ex, *r, &w)) return fail("replica " + std::to_string(d) + ": " + w);
        e->reps_.push_back(std::move(r));
    }
    return e;
}

bool VmEngine::setup_replica(const universal::Executor& ex, Replica& rep, std::string* why) {
    const auto fail = [why](const std::string& w) {
        if (why) *why = w;
        return false;
    };
    const uint32_t tp = opt_.tp;
    const ops::ModelDesc& m = ex.model();
    const double expert_reads = m.moe.n_experts ? double(m.moe.top_k) / double(m.moe.n_experts) : 0.0;
    // the rank's shard: every projection row-split in 32-row units (shard::split_rows; 512 rows -> 256/256 at TP=2,
    // 192/160/160 at TP=3), a routed-expert tensor per expert (each rank holds the same FF-row slice of every
    // expert, never a run of whole experts), vectors replicated
    std::vector<Weight> w;
    // TP split context: FF ranges in units of lcm(32, the down projections' disk block) so their K slices are
    // block-aligned on disk
    vmsplit::Context sctx;
    sctx.dims = &ex.description().dims;
    sctx.desc = &ex.description();
    sctx.tp = tp;
    sctx.weights = opt_.tp_weights;
    if (tp > 1 && sctx.weights.empty()) {
        std::vector<std::string> bdfs(tp);
        bool all_bdfs = true;
        for (uint32_t t = 0; t < tp; ++t) {
            bdfs[t] = be_->rank_bdf(rep.ranks[t]);
            if (bdfs[t].empty()) all_bdfs = false;
        }
        if (all_bdfs) {
            hw::Profile hp;
            const std::string forced = hw::forced_profile_path();
            const std::string hp_path = forced.empty() ? hw::default_path() : forced;
            std::vector<std::pair<std::string, double>> bdf_bw;
            if (hw::load(hp_path, hp)) {
                for (const auto& g : hp.gpus)
                    if (!g.bdf.empty() && g.bw_gbs > 0.0) bdf_bw.push_back({g.bdf, g.bw_gbs});
            } else {
                quant::HardwareRooflineProfile rp;
                if (quant::HardwareRooflineProfile::load_json(hp_path, rp)) {
                    for (const auto& g : rp.gpus)
                        if (!g.id.empty() && g.bw_hbm_gbs > 0.0) bdf_bw.push_back({g.id, g.bw_hbm_gbs});
                }
            }
            if (!bdf_bw.empty()) {
                std::vector<double> bw(tp, 0.0);
                double sum = 0.0;
                bool matched = true;
                for (uint32_t t = 0; t < tp; ++t) {
                    double found = 0.0;
                    for (const auto& [gbdf, gbw] : bdf_bw) {
                        if (gbdf == bdfs[t]) { found = gbw; break; }
                    }
                    if (found <= 0.0) { matched = false; break; }
                    bw[t] = found;
                    sum += found;
                }
                if (matched && sum > 0.0) {
                    sctx.weights.resize(tp);
                    std::fprintf(stderr, "[vegajet] tp_weights (%s):", hp_path.c_str());
                    for (uint32_t t = 0; t < tp; ++t) {
                        sctx.weights[t] = bw[t] / sum;
                        std::fprintf(stderr, " r%u(%s)=%.1f%%", t, bdfs[t].c_str(), sctx.weights[t] * 100.0);
                    }
                    std::fprintf(stderr, "\n");
                } else {
                    std::string missing;
                    for (uint32_t t = 0; t < tp; ++t) {
                        if (bw[t] <= 0.0) {
                            if (!missing.empty()) missing += ", ";
                            missing += "r" + std::to_string(t) + "(" + bdfs[t] + ")";
                        }
                    }
                    std::fprintf(stderr,
                                 "[vegajet] WARNING: hw_profile.json (%s) missing PCIe BDF(s) [%s] — refusing silent "
                                 "1:1:1 fallback; run 'vegajet doctor' to recalibrate.\n",
                                 hp_path.c_str(), missing.c_str());
                }
            } else {
                std::fprintf(stderr,
                             "[vegajet] WARNING: hw_profile.json (%s) unavailable or empty for TP=%u — run "
                             "'vegajet doctor' to calibrate per-card bandwidths.\n",
                             hp_path.c_str(), tp);
            }
        }
    }
    for (const auto& t : ex.tensors())
        // only a bit-exact VJ_IQ_PACKED slice must follow the disk block; repacked 32-block targets slice at 32
        // (core/vm_weight_upload.cpp: Qwen4's Q5_K / Q6_K down_exps would give 512 / 256 = 2 units for 3 ranks)
        if (t.name.find("ffn_down") != std::string::npos &&
            (t.role == quant::TensorRole::RoutedMoE ? ex.formats().expert : ex.formats().dense) ==
                quant::NativeFormat::VJ_IQ_PACKED)
            if (const auto* fi = quant::DecoderRegistry::instance().find(static_cast<quant::DiskQuantType>(t.disk_type)))
                sctx.ff_unit = std::lcm(sctx.ff_unit, std::max(fi->block_elems, 1u));
    for (const auto& t : ex.tensors())
        if ((t.name.find("attn_output") != std::string::npos || t.name.find("ssm_out") != std::string::npos) &&
            ex.formats().dense == quant::NativeFormat::VJ_IQ_PACKED)
            if (const auto* fi = quant::DecoderRegistry::instance().find(static_cast<quant::DiskQuantType>(t.disk_type)))
                sctx.attn_out_block = std::max(sctx.attn_out_block, std::max(fi->block_elems, 1u));
    if (sctx.attn_out_block < 32u) sctx.attn_out_block = 32u;
    std::set<std::string> f32_roles;  // tensors the plan reads through GemvF32
    for (const auto& l : plan_.launches)
        for (size_t i = 0; i < l.ops.size(); ++i) {
            if ((l.ops[i] == vm::GemvF32 || l.ops[i] == vm::MlaAbsorb || l.ops[i] == vm::LatentAttention) && !l.roles[i].empty())
                f32_roles.insert(l.roles[i]);  // GemvF32 operands, and the per-head MLA matrices (FP32 [H][rows][cols])
            if (l.ops[i] == vm::EngramGate || l.ops[i] == vm::EngramDelta)  // EngramDesc reads these per element
                for (const char* n : {"engram_kv_b.weight", "engram_gate.weight", "engram_hc_scale.weight"}) f32_roles.insert(n);
        }
    std::set<std::string> host_tables;
    for (const auto& tb : ex.description().tables) host_tables.insert(tb.tensor);
    for (const auto& t : ex.tensors()) {
        Weight x{t.name, layer_of(t.name), 0, 0, 0, false, 1.0, 0, false, 1, 0, {}, {}, {}, vmsplit::Mode::Rows};
        const bool is_mtp_layer =
            x.layer >= 0 && std::find(spec_plan_.mtp_layer_ids.begin(), spec_plan_.mtp_layer_ids.end(),
                                      static_cast<uint32_t>(x.layer)) != spec_plan_.mtp_layer_ids.end();
        x.rank0_only = is_mtp_layer;
        if (host_tables.count(t.name)) {  // n-gram tables stay host-mapped; rows are gathered per token
            x.host = true;
            w.push_back(x);
            continue;
        }
        const bool f32_blk = t.name.rfind("blk.", 0) == 0 && f32_roles.count(t.name.substr(t.name.find('.', 4) + 1));
        if ((f32_blk || f32_roles.count("/" + t.name)) && t.shape.size() >= 2) {  // "/name": a global role
            x.f32 = true;  // GemvF32 operand: decoded FP32 rows, every rank holds the whole matrix
            x.cols = t.shape[0];
            x.per = x.rows = std::accumulate(t.shape.begin() + 1, t.shape.end(), uint64_t(1), std::multiplies<uint64_t>());
            x.bytes = x.rows * x.cols * 4;
            x.split.assign(tp, shard::Range{0, x.per});
        } else if (t.role == quant::TensorRole::Other || t.shape.size() < 2) {
            const std::string rel = t.name.rfind("blk.", 0) == 0 ? t.name.substr(t.name.find('.', 4) + 1) : t.name;
            const bool whole = is_mtp_layer || (std::find(plan_.replicated_roles.begin(), plan_.replicated_roles.end(), rel) !=
                                                plan_.replicated_roles.end());
            const bool is_vec = t.shape.size() < 2;
            const uint64_t r_full = is_vec ? (t.shape.empty() ? 1 : t.shape[0]) : t.shape[1];
            const uint64_t c_full = is_vec ? 1 : t.shape[0];
            bool sharded_other = false;
            if (tp > 1 && !plan_.replicate_mixer && !whole) {
                const vmsplit::Split sp = vmsplit::split_for(sctx, t.name, r_full, c_full, is_vec);
                if (!sp.gap && !sp.pieces.empty() && sp.pieces.size() == tp) {
                    x.pieces = sp.pieces;
                    x.mode = sp.mode;
                    x.cols = c_full;
                    uint64_t widest = 0;
                    for (uint32_t rt = 0; rt < tp; ++rt) {
                        uint64_t s_len = 0;
                        for (const auto& rg : sp.pieces[rt]) s_len += rg.size();
                        x.split.push_back({0, s_len});
                        widest = std::max(widest, s_len);
                    }
                    x.rows = widest;
                    x.bytes = widest * c_full * 4;
                    sharded_other = true;
                }
            }
            if (!sharded_other) {
                uint64_t n = 1;
                for (uint64_t d : t.shape) n *= d;
                x.bytes = n * 4;
                x.rows = n;
                x.cols = 1;
            }
        } else {
            x.expert = t.role == quant::TensorRole::RoutedMoE;
            // Preserve embedded MTP layer routed experts in dense native format (Q8_0, ~0.16 GiB) for high acceptance.
            const auto fmt = (x.expert && !is_mtp_layer) ? ex.formats().expert : ex.formats().dense;
            x.cols = t.shape[0];
            x.experts = x.expert && m.moe.n_experts && t.shape[1] % m.moe.n_experts == 0 ? m.moe.n_experts : 1;
            x.per = t.shape[1] / x.experts;
            const std::string rel = t.name.rfind("blk.", 0) == 0 ? t.name.substr(t.name.find('.', 4) + 1) : t.name;
            const bool whole = is_mtp_layer || (std::find(plan_.replicated_roles.begin(), plan_.replicated_roles.end(), rel) !=
                                                plan_.replicated_roles.end());
            const bool shard_head = (tp > 1 && t.name == "output.weight" && x.per >= uint64_t(tp) * shard::kRowUnit &&
                                     std::getenv("VEGAJET_REPLICATE_HEAD") == nullptr);
            vmsplit::Split sp;
            if (shard_head) {
                sp.mode = vmsplit::Mode::Rows;
                sp.ranges = shard::split_rows(x.per, sctx.weights.size() == tp ? sctx.weights : std::vector<double>(tp, 1.0),
                                              shard::kRowUnit);
            } else if (whole) {  // the plan keeps this tensor whole on every rank (replicated mixer): no split, no AllReduce
                sp.mode = vmsplit::Mode::Rows;
                sp.ranges.assign(tp, shard::Range{0, x.per});
            } else {
                sp = vmsplit::split_for(sctx, t.name, x.per, x.cols, false);
            }
            if (sp.mode == vmsplit::Mode::Vector) {
                sp.mode = vmsplit::Mode::Rows;
                sp.ranges = shard::split_rows(x.per, sctx.weights.size() == tp ? sctx.weights : std::vector<double>(tp, 1.0),
                                              shard::kRowUnit);
                sp.pieces.clear();
                sp.gap = true;
                sp.why = "per-head vector TP split on projection " + t.name + " not supported";
            }
            x.mode = sp.mode;
            if (sp.gap) {
                const std::string g = "TP split: " + sp.why;
                if (std::find(gaps_.begin(), gaps_.end(), g) == gaps_.end()) gaps_.push_back(g);
            }
            if (!sp.pieces.empty() && sp.pieces.size() == tp) {
                x.pieces = sp.pieces;
                if (sp.mode == vmsplit::Mode::Rows) {
                    for (uint32_t rt = 0; rt < tp; ++rt) {
                        uint64_t s_len = 0;
                        for (const auto& rg : sp.pieces[rt]) s_len += rg.size();
                        x.split.push_back({0, s_len});
                    }
                } else {
                    x.split.assign(tp, shard::Range{0, x.per});
                    if (sp.mode == vmsplit::Mode::Cols) {
                        for (uint32_t rt = 0; rt < tp; ++rt) {
                            uint64_t s_len = 0;
                            for (const auto& rg : sp.pieces[rt]) s_len += rg.size();
                            x.ksplit.push_back({0, s_len});
                        }
                    }
                }
            } else if (sp.mode == vmsplit::Mode::Rows) {
                x.split = sp.ranges;
            } else {
                x.split.assign(tp, shard::Range{0, x.per});  // every rank holds all output rows
                if (sp.mode == vmsplit::Mode::Cols) x.ksplit = sp.ranges;
            }
            if (x.split.size() != tp || (sp.mode == vmsplit::Mode::Cols && x.ksplit.size() != tp))
                return fail(x.name + ": split does not cover " + std::to_string(tp) + " ranks");
            uint64_t widest = 0, kwide = x.cols;
            for (const auto& r : x.split) widest = std::max(widest, r.size());
            if (!x.ksplit.empty()) {
                kwide = 0;
                for (const auto& r : x.ksplit) kwide = std::max(kwide, r.size());
            }
            x.rows = widest * x.experts;  // allocation bound: the widest rank's slice of every expert
            // one image per expert slice (each with its own guard words), so the bound is per slice x experts;
            // the single-tensor estimate undercounts by (experts - 1) guards (hy4 down_exps: 8176 B at TP=2)
            x.bytes = x.experts * universal::tensor_bytes(fmt, t.disk_type, widest, kwide);
            if (x.expert) x.reads = expert_reads;
            if (t.name == "token_embd.weight") x.reads = 1.0 / double(std::max<uint64_t>(1, t.shape[1]));
        }
        x.bytes = (x.bytes + kAlign - 1) / kAlign * kAlign;
        w.push_back(x);
    }
    std::vector<hotva::Candidate> cands;
    for (const auto& x : w)
        if (!x.host) cands.push_back({x.name, x.bytes, x.reads});
    rep.st.assign(tp, RankState{});
    std::unique_ptr<WeightStreamer> streamer;
    for (uint32_t t = 0; t < tp; ++t) {
        const uint32_t rank = rep.ranks[t];
        kfd::KfdArena& a = be_->arena(rank);
        RankState& s = rep.st[t];
        const hotva::Plan hp = hotva::plan_hot_cluster(cands, opt_.hot_chunks);
        std::map<std::string, uint64_t> hot_va;
        if (a.hot_limit == 0) {
            std::string hw;
            if (!hotva::apply_hot_cluster(a, hp, &hw)) return fail("rank " + std::to_string(rank) + " hot tier: " + hw);
            for (const auto& h : hp.hot) hot_va[h.name] = a.slab.va + h.offset;
            s.hot_bytes = hp.hot_bytes;
        } else {
            // Env Trap 1: VEGAJET_VA_CLUSTER / VEGAJET_VA_HOT_MIB already initialized hot_limit != 0; skip re-enabling tiers.
            s.hot_bytes = a.hot_limit;
        }
        for (auto& x : w) {
            const auto it = hot_va.find(x.name);
            WeightRec rec;
            rec.name = x.name;
            rec.layer = x.layer;
            rec.bytes = x.bytes;
            rec.rows = x.split.empty() ? x.rows : x.split[t].size() * x.experts;  // this rank's exact slice
            rec.cols = x.ksplit.empty() ? x.cols : x.ksplit[t].size();
            rec.full_cols = x.cols;
            rec.col0 = x.ksplit.empty() ? 0 : x.ksplit[t].begin;
            rec.row0 = x.split.empty() ? 0 : x.split[t].begin;
            rec.split = static_cast<uint8_t>(x.mode);
            // The iHC MLA lowering (core/vm_lower_hy4.hpp) has no zero-fill for a rank without a slice: its expert
            // combine and the replicated latent up-projection would feed stale memory into the AllReduce. Refuse.
            if (static_cast<int>(x.mode) != 0 && ((!x.split.empty() && x.split[t].size() == 0) || (!x.ksplit.empty() && x.ksplit[t].size() == 0)) &&
                vmplan::is_ihc_mla_family(ex.description()))
                return fail("rank " + std::to_string(rank) + " holds no slice of " + x.name + " at TP=" +
                            std::to_string(tp) + ": its split units cannot cover every rank (choose a TP that "
                            "gives every rank a unit); " + [&] {
                                std::string s = "rows/rank";
                                for (const auto& g : x.split) s += " " + std::to_string(g.size());
                                s += ", K cols/rank";
                                for (const auto& g : x.ksplit) s += " " + std::to_string(g.size());
                                return s + ", shape " + std::to_string(x.rows) + "x" + std::to_string(x.cols) + " x" +
                                       std::to_string(x.experts);
                            }());
            rec.hot = it != hot_va.end();
            if (x.host || (x.rank0_only && t > 0)) {  // host-mapped table or rank-0-only MTP layer
                rec.bytes = 0;
                s.weights.push_back(rec);
                continue;
            }
            rec.va = rec.hot ? it->second : a.alloc(x.bytes, kAlign, kfd::Tier::COLD);
            if (!rec.va) return fail("rank " + std::to_string(rank) + ": the arena cannot hold " + x.name);
            if (tp > 1 && x.name == "output.weight" && x.mode == vmsplit::Mode::Rows && rec.rows < x.per) {
                s.head_sharded = true;
                s.head_row0 = rec.row0;
            }
            s.weight_bytes += x.bytes;
            s.weights.push_back(rec);
        }
        // workspace: IO block, activation ping-pong (2 x max(d_model, ff) FP32), AllReduce rx [tp][rows] + flags
        const uint64_t width = std::max<uint64_t>({m.d_model, m.dense_ff, m.moe.expert_ff, 1u});
        s.io = a.alloc(sizeof(IoBlock), kAlign, kfd::Tier::HOT);
        s.act = a.alloc(2 * width * 4, kAlign, kfd::Tier::HOT);
        if (tp > 1) {
            // two receive banks ([2][tp][rows], vmar::ar_bank); reserve top 512 B of 16 KiB UC flag slice for 8-byte tropical argmax
            const uint64_t rx_b = std::min<uint64_t>(
                2ull * tp * uint64_t(std::max<uint32_t>(RankState::kMaxVerifySnap + 1u, 16u)) * m.d_model * 4ull,
                kfd::kArSlotBytes);
            const uint64_t fl_b = kfd::kArFlagGpuBytes;
            if (be_->peer_buffers(rank, kfd::kArGpuBytes, fl_b, &s.rx, &s.flag)) {
                s.rx_bytes = kfd::kArGpuBytes;
            } else if (be_->peer_buffers(rank, rx_b, fl_b, &s.rx, &s.flag)) {
                s.rx_bytes = rx_b;
            } else {  // no peer window: arena + share()
                s.rx = a.alloc(rx_b, kAlign, kfd::Tier::HOT);
                s.flag = a.alloc(fl_b, kAlign, kfd::Tier::HOT);
                if (!s.rx || !s.flag) return fail("rank " + std::to_string(rank) + ": no room for AllReduce buffers");
                std::string sw;
                if (!be_->share(rank, s.rx, rx_b, &sw) || !be_->share(rank, s.flag, fl_b, &sw))
                    return fail("rank " + std::to_string(rank) + ": peer mapping failed: " + sw);
                s.rx_bytes = rx_b;
            }
            s.argmax_pair_va = s.flag + fl_b - 512ull;
            s.argmax_flag_va = s.flag + fl_b - 256ull;
        }
        if (!s.io || !s.act) return fail("rank " + std::to_string(rank) + ": no room for the workspace");
        s.seq_regions.push_back({s.act, 2 * width * 4});
        for (size_t e = 0; eng_.on && e < eng_.layers.size(); ++e) {  // per-token Engram inputs, written by the host
            s.engram_rows.push_back(a.alloc(uint64_t(eng_.n_cols) * eng_.head_dim * 4, kAlign, kfd::Tier::HOT));
            s.engram_valid.push_back(a.alloc(uint64_t(eng_.n_cols) * 4, kAlign, kfd::Tier::HOT));
            if (!s.engram_rows.back() || !s.engram_valid.back()) return fail("no room for the Engram inputs");
            s.seq_regions.push_back({s.engram_rows.back(), uint64_t(eng_.n_cols) * eng_.head_dim * 4});
            s.seq_regions.push_back({s.engram_valid.back(), uint64_t(eng_.n_cols) * 4});
        }
        IoBlock io;
        std::string uw;
        if (!be_->upload(rank, s.io, &io, sizeof io, &uw)) return fail(uw);
    }
    rmsnorm_absorb::AbsorptionPlan rms_absorb;
    // weights, tensor-major: each tensor is read from disk once (one large sequential read, WeightStreamer::preload)
    // and every rank's slice is cut from that copy, instead of each rank re-reading its third of every expert in small
    // reads, rank after rank (hy4 TP=3: 0.4 GB/s, ~220 s). VJ_ATTACH_PROFILE prints the phases per rank.
    {
        using clk = std::chrono::steady_clock;
        const auto secs = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); };
        static const bool profile = std::getenv("VJ_ATTACH_PROFILE") != nullptr;
        struct Prof {
            double image_s = 0, reorder_s = 0, stage_s = 0;
            std::vector<std::pair<double, std::string>> slow;
        };
        std::vector<Prof> prof(tp);
        double read_s = 0;
        const auto t_up0 = clk::now();
        // Lossless load-time RMSNorm diagonal absorption (W_tilde = W * diag(gamma)):
        // 100% model-agnostic dataflow pass over TokenPlan + vmflow::Flow; guards out non-linear consumers,
        // lossless VJ_IQ_PACKED tensors, and shared/tied tensors (e.g. token_embd.weight).
        std::map<std::string, std::vector<float>> absorbed_gammas;
        if (opt_.upload_weights && std::getenv("VEGAJET_NO_RMSNORM_ABSORB") == nullptr) {
            if (!streamer) {
                streamer = std::make_unique<WeightStreamer>();
                std::string ow;
                if (!streamer->open(ex.artifact(), &ow)) return fail("weights: " + ow);
            }
            const vmflow::Flow abs_flow = vmflow::analyze(plan_, plan_.host_writes);
            if (abs_flow.ok() && abs_flow.unannotated.empty()) {
                std::map<std::string, size_t> w_by_name;
                for (size_t wi = 0; wi < w.size(); ++wi) w_by_name[w[wi].name] = wi;
                const auto resolve_role = [&](int32_t layer, const std::string& raw_role) -> std::string {
                    std::string role = raw_role;
                    std::string base;
                    uint64_t r0 = 0, r1 = 0;
                    if (vmplan::role_rows(role, &base, &r0, &r1)) role = base;
                    size_t at = 0;
                    while (at <= role.size()) {
                        const size_t bar = role.find('|', at);
                        std::string alt = bar == std::string::npos ? role.substr(at) : role.substr(at, bar - at);
                        if (!alt.empty() && alt.back() == '?') alt.pop_back();
                        if (!alt.empty()) {
                            const std::string full =
                                alt[0] == '/' ? alt.substr(1)
                                              : (layer < 0 ? alt : "blk." + std::to_string(layer) + "." + alt);
                            if (w_by_name.count(full)) return full;
                        }
                        if (bar == std::string::npos) break;
                        at = bar + 1;
                    }
                    return {};
                };
                const auto can_absorb_weight = [&](const std::string& w_name, const std::string& n_name) -> bool {
                    if (w_name == "token_embd.weight") return false;  // tied embedding is also read by non-linear lookup
                    const auto wit = w_by_name.find(w_name);
                    const auto nit = w_by_name.find(n_name);
                    if (wit == w_by_name.end() || nit == w_by_name.end()) return false;
                    const size_t wi = wit->second, ni = nit->second;
                    if (w[wi].host || w[ni].host) return false;
                    if (w[wi].cols == 0 || w[ni].cols == 0 || (w[wi].cols % w[ni].cols) != 0) return false;
                    const bool is_proj = w[wi].cols > 1 && !w[wi].f32 &&
                                         ex.tensors()[wi].role != quant::TensorRole::Other &&
                                         ex.tensors()[wi].shape.size() >= 2;
                    if (is_proj) {
                        const auto fmt = (ex.tensors()[wi].role == quant::TensorRole::RoutedMoE && !w[wi].rank0_only)
                                             ? ex.formats().expert
                                             : ex.formats().dense;
                        if (fmt == quant::NativeFormat::VJ_IQ_PACKED) return false;
                    }
                    // Verify K-slices (if any) align with gamma_len so (c0 + c) % gamma_len is exact.
                    if (!w[wi].ksplit.empty()) {
                        for (const auto& kr : w[wi].ksplit)
                            if ((kr.begin % w[ni].cols) != 0 || (kr.end % w[ni].cols) != 0) return false;
                    }
                    if (!w[wi].pieces.empty() && w[wi].mode == vmsplit::Mode::Cols) {
                        for (const auto& pvec : w[wi].pieces)
                            for (const auto& cr : pvec)
                                if ((cr.begin % w[ni].cols) != 0 || (cr.end % w[ni].cols) != 0) return false;
                    }
                    return true;
                };
                rms_absorb = rmsnorm_absorb::plan_rmsnorm_absorption(plan_, abs_flow, resolve_role, can_absorb_weight);
                // Load FP32 gamma vectors for all candidate absorbed norms and validate finiteness/magnitude.
                std::vector<std::string> bad_norms;
                for (const auto& kv : rms_absorb.norm_to_ops) {
                    const std::string& nname = kv.first;
                    const GgufTensorInfo* gi = streamer->find(nname);
                    if (!gi) {
                        bad_norms.push_back(nname);
                        continue;
                    }
                    uint64_t rows_all = 1;
                    for (uint32_t d = 1; d < gi->n_dims; ++d) rows_all *= gi->ne[d];
                    TensorImage nimg;
                    std::string nw;
                    if (!streamer->image(nname, quant::NativeFormat::VJ_Q8_DP4A, false, 0, rows_all, &nimg, &nw) ||
                        nimg.bytes.size() != rows_all * gi->ne[0] * 4ull) {
                        bad_norms.push_back(nname);
                        continue;
                    }
                    std::vector<float> gvec(rows_all * gi->ne[0]);
                    std::memcpy(gvec.data(), nimg.bytes.data(), nimg.bytes.size());
                    if (!rmsnorm_absorb::gamma_is_absorbable(gvec.data(), gvec.size())) {
                        bad_norms.push_back(nname);
                        continue;
                    }
                    absorbed_gammas.emplace(nname, std::move(gvec));
                }
                for (const std::string& bn : bad_norms) rms_absorb.drop_norm(bn);
                if (!rms_absorb.absorbed_ops.empty()) {
                    std::fprintf(stderr,
                                 "[vegajet] rmsnorm_absorb: %zu norm ops absorbed into %zu projection tensors\n",
                                 rms_absorb.absorbed_ops.size(), rms_absorb.weight_to_norm.size());
                }
            }
        }
        if (opt_.upload_weights) {  // disk -> host copy -> per-rank device image -> 4 MiB staging -> arena VA
            if (!streamer) {
                streamer = std::make_unique<WeightStreamer>();
                std::string ow;
                if (!streamer->open(ex.artifact(), &ow)) return fail("weights: " + ow);
            }
            for (size_t i = 0; i < w.size(); ++i) {
                if (w[i].host) continue;
                {
                    const auto t_rd = clk::now();
                    std::string pw;
                    if (!streamer->preload(w[i].name, &pw)) return fail("weights: " + pw);
                    read_s += secs(t_rd, clk::now());  // the wait for the read (overlapped by the prefetch)
                    for (size_t j = i + 1; j < w.size(); ++j)
                        if (!w[j].host) {
                            streamer->prefetch(w[j].name);
                            break;
                        }
                }
                // Build per-rank device images (deduplicating identical replicated slices), then stage all TP ranks in parallel.
                std::vector<TensorImage> imgs(tp);
                std::vector<uint8_t> has_img(tp, 0);
                std::vector<int> shared_src(tp, -1);  // >= 0: reuse imgs[shared_src[t]] (replicated tensor)
                std::vector<uint32_t> disk_types(tp, 0);
                std::vector<bool> is_proj(tp, false);
                std::vector<quant::NativeFormat> fmts(tp, quant::NativeFormat::VJ_Q8_DP4A);
                for (uint32_t t = 0; t < tp; ++t) {
                    RankState& s = rep.st[t];
                    WeightRec& rec = s.weights[i];
                    if (w[i].host || (w[i].rank0_only && t > 0)) continue;
                    const GgufTensorInfo* gi = streamer->find(rec.name);
                    if (!gi) return fail("weights: " + rec.name + " is not in the artifact");
                    disk_types[t] = gi->type;
                    uint64_t rows_all = 1;
                    for (uint32_t d = 1; d < gi->n_dims; ++d) rows_all *= gi->ne[d];
                    const bool has_pieces = !w[i].pieces.empty();
                    const bool projection = w[i].cols > 1 && !w[i].f32 &&
                                            ex.tensors()[i].role != quant::TensorRole::Other &&
                                            ex.tensors()[i].shape.size() >= 2;
                    is_proj[t] = projection;
                    const auto fmt = (ex.tensors()[i].role == quant::TensorRole::RoutedMoE && !w[i].rank0_only)
                                         ? ex.formats().expert
                                         : ex.formats().dense;
                    fmts[t] = fmt;
                    if (projection) {
                        const shard::Range r = w[i].split[t];
                        if (r.size() == 0) continue;
                        const bool k = !w[i].ksplit.empty();
                        if (k && w[i].ksplit[t].size() == 0) continue;
                    }
                    // Deduplicate identical replicated slices (avoids 3x redundant CPU repacking on replicated tensors).
                    if (t > 0 && has_img[0] && !has_pieces &&
                        (!projection ||
                         (w[i].split[t].begin == w[i].split[0].begin && w[i].split[t].end == w[i].split[0].end &&
                          (w[i].ksplit.empty() ||
                           (w[i].ksplit[t].begin == w[i].ksplit[0].begin && w[i].ksplit[t].end == w[i].ksplit[0].end))))) {
                        shared_src[t] = 0;
                        has_img[t] = 1;
                        continue;
                    }
                    TensorImage& img = imgs[t];
                    std::string iw;
                    const auto t_img = clk::now();
                    const float* abs_g = nullptr;
                    uint64_t abs_glen = 0;
                    if (const std::string* nname = rms_absorb.norm_for_weight(rec.name)) {
                        const auto git = absorbed_gammas.find(*nname);
                        if (git != absorbed_gammas.end() && !git->second.empty()) {
                            abs_g = git->second.data();
                            abs_glen = git->second.size();
                        }
                    }
                    if (!projection && !has_pieces) {
                        if (!streamer->image(rec.name, fmt, false, 0, rows_all, &img, &iw, 0, 0, abs_g, abs_glen))
                            return fail("weights: " + iw);
                    } else if (!projection && has_pieces) {
                        TensorImage full;
                        if (!streamer->image(rec.name, fmt, false, 0, rows_all, &full, &iw, 0, 0, abs_g, abs_glen))
                            return fail("weights: " + iw);
                        const uint64_t elem_b = w[i].cols * 4ull;
                        img.plane_off = {0};
                        img.bytes.clear();
                        for (const auto& rg : w[i].pieces[t]) {
                            const uint64_t off = rg.begin * elem_b;
                            const uint64_t len = rg.size() * elem_b;
                            if (off + len > full.bytes.size()) return fail("weights: " + rec.name + ": piece out of bounds");
                            img.bytes.insert(img.bytes.end(), full.bytes.begin() + static_cast<std::ptrdiff_t>(off),
                                             full.bytes.begin() + static_cast<std::ptrdiff_t>(off + len));
                        }
                    } else if (has_pieces && w[i].mode == vmsplit::Mode::Rows) {
                        std::vector<uint8_t> p0, p1;
                        size_t n_planes = 0;
                        for (const auto& rg : w[i].pieces[t]) {
                            TensorImage pimg;
                            if (!streamer->image_experts(rec.name, fmt, 1, w[i].per, rg.begin, rg.end, &pimg, &iw, 0, 0, 0,
                                                         abs_g, abs_glen))
                                return fail("weights: " + iw);
                            if (n_planes == 0) n_planes = pimg.plane_off.size();
                            const uint64_t e0 = n_planes > 1 ? pimg.plane_off[1] : pimg.bytes.size();
                            p0.insert(p0.end(), pimg.bytes.begin(), pimg.bytes.begin() + static_cast<std::ptrdiff_t>(e0));
                            if (n_planes > 1)
                                p1.insert(p1.end(), pimg.bytes.begin() + static_cast<std::ptrdiff_t>(e0), pimg.bytes.end());
                        }
                        img.plane_off.clear();
                        img.plane_off.push_back(0);
                        img.bytes.swap(p0);
                        if (n_planes > 1) {
                            img.plane_off.push_back(img.bytes.size());
                            img.bytes.insert(img.bytes.end(), p1.begin(), p1.end());
                        }
                    } else if (has_pieces && w[i].mode == vmsplit::Mode::Cols) {
                        const uint64_t R = w[i].per;
                        std::vector<TensorImage> pimgs;
                        pimgs.reserve(w[i].pieces[t].size());
                        uint64_t tot_p0 = 0, tot_p1 = 0;
                        size_t n_planes = 0;
                        for (const auto& cg : w[i].pieces[t]) {
                            TensorImage pimg;
                            if (!streamer->image_experts(rec.name, fmt, 1, R, 0, R, &pimg, &iw, 0, cg.begin, cg.end,
                                                         abs_g, abs_glen))
                                return fail("weights: " + iw);
                            if (n_planes == 0) n_planes = pimg.plane_off.size();
                            const uint64_t e0 = n_planes > 1 ? pimg.plane_off[1] : pimg.bytes.size();
                            tot_p0 += e0;
                            if (n_planes > 1) tot_p1 += (pimg.bytes.size() - e0);
                            pimgs.push_back(std::move(pimg));
                        }
                        img.plane_off.clear();
                        img.plane_off.push_back(0);
                        img.bytes.resize(tot_p0 + tot_p1);
                        uint8_t* dst0 = img.bytes.data();
                        uint8_t* dst1 = img.bytes.data() + tot_p0;
                        for (uint64_t r = 0; r < R; ++r) {
                            for (const auto& pimg : pimgs) {
                                const uint64_t e0 = n_planes > 1 ? pimg.plane_off[1] : pimg.bytes.size();
                                const uint64_t rb0 = e0 / R;
                                std::memcpy(dst0, pimg.bytes.data() + r * rb0, rb0);
                                dst0 += rb0;
                                if (n_planes > 1) {
                                    const uint64_t rb1 = (pimg.bytes.size() - e0) / R;
                                    std::memcpy(dst1, pimg.bytes.data() + e0 + r * rb1, rb1);
                                    dst1 += rb1;
                                }
                            }
                        }
                        if (n_planes > 1) img.plane_off.push_back(tot_p0);
                    } else {
                        const shard::Range r = w[i].split[t];
                        const bool k = !w[i].ksplit.empty();
                        if (!streamer->image_experts(rec.name, fmt, w[i].experts, w[i].per, r.begin, r.end, &img, &iw, 0,
                                                     k ? w[i].ksplit[t].begin : 0, k ? w[i].ksplit[t].end : 0,
                                                     abs_g, abs_glen))
                            return fail("weights: " + iw);
                    }
                    const auto t_reo = clk::now();
                    prof[t].image_s += secs(t_img, t_reo);
                    const auto& dd = ex.description().dims;
                    const uint64_t qrows = 2ull * dd.n_q_heads * dd.head_dim;
                    const uint64_t local_qrows = projection ? w[i].split[t].size() : 0ull;
                    if (projection && w[i].experts == 1 && rec.name.size() > 14 &&
                        rec.name.compare(rec.name.size() - 14, 14, ".attn_q.weight") == 0 && dd.head_dim &&
                        rows_all == qrows && local_qrows > 0 && (local_qrows % (2ull * dd.head_dim)) == 0) {
                        std::vector<uint8_t> out(img.bytes.size());
                        for (size_t pl = 0; pl < img.plane_off.size(); ++pl) {
                            const uint64_t b0 = img.plane_off[pl];
                            const uint64_t b1 = pl + 1 < img.plane_off.size() ? img.plane_off[pl + 1] : img.bytes.size();
                            if ((b1 - b0) % local_qrows) return fail("weights: " + rec.name + ": plane " + std::to_string(pl) + " is not row-major");
                            const uint64_t rb = (b1 - b0) / local_qrows, half = local_qrows / 2, hd = dd.head_dim;
                            for (uint64_t o = 0; o < local_qrows; ++o) {
                                const uint64_t h = (o % half) / hd, j = o % hd;
                                const uint64_t src = h * 2 * hd + (o < half ? 0 : hd) + j;
                                std::memcpy(out.data() + b0 + o * rb, img.bytes.data() + b0 + src * rb, rb);
                            }
                        }
                        img.bytes.swap(out);
                    }
                    if (plan_.replicate_mixer && projection && w[i].experts == 1 && dd.qk_rope && dd.kv_lora &&
                        vmplan::is_ihc_mla_family(ex.description())) {
                        const auto ends = [&](const char* sfx) {
                            const size_t n = std::strlen(sfx);
                            return rec.name.size() > n && rec.name.compare(rec.name.size() - n, n, sfx) == 0;
                        };
                        const uint64_t rp = dd.qk_rope, half = rp / 2, np = dd.qk_nope;
                        const auto pair = [&](uint64_t j) { return dd.rope_interleaved ? (j < half ? 2 * j : 2 * (j - half) + 1) : j; };
                        std::vector<uint64_t> src;
                        if (ends(".attn_q_b.weight") && rows_all % (np + rp) == 0 && w[i].split[t].size() == rows_all) {
                            const uint64_t H = rows_all / (np + rp);
                            src.resize(rows_all);
                            for (uint64_t o = 0; o < rows_all; ++o)
                                src[o] = o < H * np ? (o / np) * (np + rp) + o % np
                                                    : ((o - H * np) / rp) * (np + rp) + np + pair((o - H * np) % rp);
                        } else if (ends(".attn_kv_a_mqa.weight") && rows_all == dd.kv_lora + rp && dd.rope_interleaved &&
                                   w[i].split[t].size() == rows_all) {
                            src.resize(rows_all);
                            for (uint64_t o = 0; o < rows_all; ++o) src[o] = o < dd.kv_lora ? o : dd.kv_lora + pair(o - dd.kv_lora);
                        }
                        if (!src.empty()) {
                            std::vector<uint8_t> out(img.bytes.size());
                            for (size_t pl = 0; pl < img.plane_off.size(); ++pl) {
                                const uint64_t b0 = img.plane_off[pl];
                                const uint64_t b1 = pl + 1 < img.plane_off.size() ? img.plane_off[pl + 1] : img.bytes.size();
                                if ((b1 - b0) % rows_all) return fail("weights: " + rec.name + ": plane " + std::to_string(pl) + " is not row-major");
                                const uint64_t rb = (b1 - b0) / rows_all;
                                for (uint64_t o = 0; o < rows_all; ++o)
                                    std::memcpy(out.data() + b0 + o * rb, img.bytes.data() + b0 + src[o] * rb, rb);
                            }
                            img.bytes.swap(out);
                        }
                    }
                    prof[t].reorder_s += secs(t_reo, clk::now());
                    has_img[t] = 1;
                }
                // Parallel H2D staging across all TP ranks (each GPU uses its own disjoint slice of host_pinned_arena_).
                std::vector<std::string> stage_err(tp);
                auto stage_rank = [&](uint32_t t) {
                    if (!has_img[t]) return;
                    const uint32_t rank = rep.ranks[t];
                    RankState& s = rep.st[t];
                    WeightRec& rec = s.weights[i];
                    const TensorImage& img = shared_src[t] >= 0 ? imgs[shared_src[t]] : imgs[t];
                    if (img.bytes.size() > rec.bytes) {
                        stage_err[t] = "weights: " + rec.name + " image " + std::to_string(img.bytes.size()) +
                                       " B exceeds its " + std::to_string(rec.bytes) + " B allocation";
                        return;
                    }
                    const auto t_stage = clk::now();
                    constexpr size_t kChunk = 4ULL * 1024ULL * 1024ULL;
                    uint64_t chunks = 0;
                    for (uint64_t off = 0; off < img.bytes.size(); off += kChunk) {
                        const size_t n = static_cast<size_t>(std::min<uint64_t>(kChunk, img.bytes.size() - off));
                        std::string uw;
                        if (!be_->upload(rank, rec.va + off, img.bytes.data() + off, n, &uw)) {
                            stage_err[t] = "weights: " + rec.name + ": " + uw;
                            return;
                        }
                        ++chunks;
                    }
                    const auto t_done = clk::now();
                    prof[t].stage_s += secs(t_stage, t_done);
                    if (profile) prof[t].slow.emplace_back(secs(t_stage, t_done), rec.name);
                    rec.image_bytes = img.bytes.size();
                    rec.disk_type = disk_types[t];
                    if (is_proj[t] && fmts[t] == quant::NativeFormat::VJ_IQ_PACKED && img.plane_off.size() == 3) {
                        rec.iq = true;
                        for (size_t p = 0; p < 3; ++p) {
                            const uint64_t end = p + 1 < 3 ? img.plane_off[p + 1] : img.bytes.size();
                            rec.iq_plane[p] = rec.va + img.plane_off[p];
                            rec.iq_stride[p] = (end - img.plane_off[p]) / std::max<uint64_t>(w[i].experts, 1);
                        }
                    }
                    if (img.plane_off.size() > 1) rec.scale_va = rec.va + img.plane_off[1];
                    if (w[i].experts > 1 && img.plane_off.size() > 1) {
                        const uint64_t p2 = img.plane_off.size() > 2 ? img.plane_off[2] : img.bytes.size();
                        rec.experts = w[i].experts;
                        rec.expert_w_stride = img.plane_off[1] / w[i].experts;
                        rec.expert_s_stride = (p2 - img.plane_off[1]) / w[i].experts;
                    }
                    s.uploaded_bytes += img.bytes.size();
                    s.upload_chunks += chunks;
                };
                if (tp > 1) {
                    std::vector<std::thread> ths;
                    ths.reserve(tp);
                    for (uint32_t t = 0; t < tp; ++t) ths.emplace_back(stage_rank, t);
                    for (auto& th : ths) th.join();
                } else {
                    stage_rank(0);
                }
                for (uint32_t t = 0; t < tp; ++t)
                    if (!stage_err[t].empty()) return fail(stage_err[t]);
            }
            streamer->release_preload();
        }
        if (profile)
            for (uint32_t t = 0; t < tp; ++t) {
                auto& pr = prof[t];
                std::sort(pr.slow.rbegin(), pr.slow.rend());
                std::string top;
                for (size_t k = 0; k < std::min<size_t>(pr.slow.size(), 4); ++k)
                    top += " " + pr.slow[k].second + "=" + std::to_string(pr.slow[k].first).substr(0, 5) + "s";
                std::fprintf(stderr, "[vegajet] attach profile: rank %u image %.1f s, reorder %.1f s, stage %.1f s, %.2f GiB; slowest:%s\n",
                             rep.ranks[t], pr.image_s, pr.reorder_s, pr.stage_s, double(rep.st[t].uploaded_bytes) / (1ull << 30),
                             top.c_str());
            }
        if (profile)
            std::fprintf(stderr, "[vegajet] attach profile: weights %.1f s total, waiting for disk %.1f s\n", secs(t_up0, clk::now()), read_s);
        uint64_t total_w = 0, total_hot = 0;
        for (uint32_t t = 0; t < tp; ++t) {
            total_w += rep.st[t].weight_bytes;
            total_hot += rep.st[t].hot_bytes;
        }
        const double total_gib = double(total_w) / (1ull << 30);
        const bool dp3_eligible = (total_gib <= 30.5);
        prefill::ModelDims pd{};
        pd.D = std::max(ex.description().dims.d_model, 256u);
        pd.n_layers = std::max(plan_.n_layers, 1u);
        pd.n_attn_layers = pd.n_layers;
        pd.n_q_local = std::max(ex.description().dims.n_q_heads / tp, 1u);
        pd.n_kv_local = std::max(ex.description().dims.n_kv_heads / tp, 1u);
        pd.head_dim = std::max(ex.description().dims.head_dim, 64u);
        pd.kv_row_bytes = pd.head_dim * 2u;
        pd.n_experts = ex.description().dims.n_experts;
        pd.top_k = ex.description().dims.top_k;
        pd.expert_ff_local = std::max(ex.description().dims.d_model / tp, 128u);
        pd.attn_qkv_rows = (pd.n_q_local + 2u * pd.n_kv_local) * pd.head_dim;
        pd.attn_o_cols = pd.n_q_local * pd.head_dim;
        prefill::Request preq{};
        preq.prompt_tokens = 512;
        preq.macro_m = 512;
        preq.precision = prefill::Precision::kFp16Intermediate;
        const auto pplan = prefill::plan(pd, preq);
        std::string spec_desc;
        for (size_t si = 0; si < spec_plan_.cascade.size(); ++si) {
            if (si) spec_desc += "+";
            const auto d_kind = spec_plan_.cascade[si];
            spec_desc += d_kind == spec::Drafter::SuffixTrie        ? "SuffixTrie"
                         : d_kind == spec::Drafter::EmbeddedMtp     ? "EmbeddedMtp"
                                                                    : "CompanionDflash";
        }
        if (spec_desc.empty()) spec_desc = "SuffixTrie";
        std::fprintf(stderr,
                     "[vegajet] attribution ledger: matched=universal_vm -> legal=%s -> selected=240wg_superkernel | "
                     "tp=%u dp3_eligible=%s dispatches/tok=%u (layers=%u, budget=%s) | weights=%.2f GiB (hot=%.2f GiB) | "
                     "prefill_fp16_buf=%.1f MiB (sdma_ar=%s) | spec=%s (mtp=%u, shortlist=%u, ring=%u, B<=%u)\n",
                     plan_.complete() ? "yes" : "no", tp, dp3_eligible ? "yes" : "no", plan_.dispatches(), plan_.n_layers,
                     plan_.within_budget() ? "PASS" : "OVER", total_gib, double(total_hot) / (1ull << 30),
                     double(pplan.bytes_aliased) / (1ull << 20), pplan.ar.use_sdma ? "yes" : "no",
                     spec_desc.c_str(), spec_plan_.mtp_layers, spec_plan_.shortlist_rows,
                     spec_plan_.state_ring_slots, spec_plan_.max_batch_width);
    }
    // programs (needs every rank's AR buffers first)
    for (uint32_t t = 0; t < tp; ++t) {
        const uint32_t rank = rep.ranks[t];
        kfd::KfdArena& a = be_->arena(rank);
        RankState& s = rep.st[t];
        std::vector<vm::VjVmOpDesc> prog;
        std::vector<vmar::ArTileDesc> ars;
        std::vector<vm::EngramDesc> engs;
        std::vector<std::pair<uint32_t, uint32_t>> range;  // per launch: first op, count
        uint32_t bound_gemvs = 0;
        std::map<std::string, size_t> by_name;  // canonical name -> this rank's weight record
        for (size_t i = 0; i < s.weights.size(); ++i) by_name[s.weights[i].name] = i;
        const auto wva = [&](int32_t layer, const std::string& n) -> uint64_t {
            const auto it = by_name.find(layer < 0 ? n : "blk." + std::to_string(layer) + "." + n);
            return it == by_name.end() ? 0 : s.weights[it->second].va;
        };
        // ---- per-sequence state: this rank's head share of every layer, sized for opt_.ctx tokens
        const blueprint::Description& bd = ex.description();
        const blueprint::Dims& D = bd.dims;
        const uint32_t ctx = std::max<uint32_t>(opt_.ctx, 16);
        const auto share = [&](uint32_t n) -> uint32_t {
            if (n == 0) return 0;
            if (plan_.replicate_mixer) return n;  // every rank runs the whole mixer
            const auto r = shard::split_heads_even(n, tp);
            return t < r.size() ? static_cast<uint32_t>(r[t].size()) : 0;
        };
        struct LayerState {
            uint64_t k = 0, v = 0, pages = 0, latent = 0, rot = 0, gstate = 0, conv = 0, rollback = 0;
            // Eq3 GDN tree scratch: the FP32 commit tape, its 72 B VjGdnTreePlan, the 40 B VjVmTreeDesc and
            // pa[8]. Allocated only under VEGAJET_EQ3_GDN_TREE=1.
            uint64_t tree_tape = 0, tree_plan = 0, tree_desc = 0, tree_pa = 0, tree_gdn_desc = 0;
            uint64_t tree_conv = 0, tree_rec = 0;  // tree-owned normalised rows / per-node raw outputs
            uint64_t raw = 0, keys = 0, scores = 0, sel = 0;
            uint64_t ple_hist = 0, ple_norms = 0;  // PLE layer: conv history, [ple_norm_key | ple_norm_query] FP32
            uint32_t ple_k = 0;                    // PLE conv kernel width
            uint32_t qh = 0, kvh = 0, hd = 0, nv = 0, nk = 0, ch = 0, ratio = 1;
            uint32_t q0 = 0, kv0 = 0, group = 0;  // this rank's first query / KV head (TP head ranges), q per KV head
        };
        std::vector<shard::Range> head_q, head_kv;  // GQA head ranges of this TP split (vm_split_policy)
        const bool gqa_split = tp > 1 && !plan_.replicate_mixer && D.n_q_heads && vmsplit::head_ranges(sctx, &head_q, &head_kv, nullptr);
        std::vector<LayerState> lst(D.n_layers);
        const auto state_buf = [&](const std::string& name, uint64_t bytes, bool per_sequence) -> uint64_t {
            const uint64_t va = a.alloc(std::max<uint64_t>(bytes, 4), kAlign, kfd::Tier::COLD);
            if (!va) return 0;
            s.state.push_back({name, va, bytes});
            if (per_sequence) {
                s.seq_regions.push_back({va, bytes});
                if (name.find("gdn") != std::string::npos || name.find("ple_hist") != std::string::npos) {
                    s.recurrent_regions.push_back({va, bytes});
                    s.recurrent_is_gdn_state.push_back(name.find("gdn_state") != std::string::npos);
                }
            }
            return va;
        };
        uint64_t page_table = 0;  // one page of ctx tokens: logical page 0 -> physical page 0
        {
            const uint32_t zero = 0;
            page_table = state_buf("page_table", 4, false);
            std::string pw;
            if (!page_table || !be_->upload(rank, page_table, &zero, 4, &pw)) return fail("page table: " + pw);
        }
        for (uint32_t L = 0; L < D.n_layers; ++L) {
            LayerState& q = lst[L];
            const std::string p = "blk." + std::to_string(L) + ".";
            const uint32_t heads = bd.q_heads.empty() ? D.n_q_heads : bd.q_heads[L];
            bool ok = true;
            switch (bd.mixer[L]) {
                case blueprint::Mixer::Gqa:
                case blueprint::Mixer::Swa: {
                    const bool swa = bd.mixer[L] == blueprint::Mixer::Swa && D.swa_kv_heads;
                    q.qh = share(heads);
                    q.kvh = share(swa ? D.swa_kv_heads : D.n_kv_heads);
                    const uint32_t kv_all = swa ? D.swa_kv_heads : D.n_kv_heads;
                    q.group = kv_all ? heads / kv_all : 1;
                    if (gqa_split && !swa && heads == D.n_q_heads) {  // the same head ranges as the weight split
                        q.qh = static_cast<uint32_t>(head_q[t].size());
                        q.kvh = static_cast<uint32_t>(head_kv[t].size());
                        q.q0 = static_cast<uint32_t>(head_q[t].begin);
                        q.kv0 = static_cast<uint32_t>(head_kv[t].begin);
                    }
                    q.hd = swa && D.swa_head_dim ? D.swa_head_dim : D.head_dim;
                    const uint64_t b = uint64_t(ctx) * std::max(q.kvh, 1u) * q.hd * 2;  // FP16 [ctx][kv_heads][dim]
                    ok = (q.k = state_buf(p + "k_cache", b, false)) && (q.v = state_buf(p + "v_cache", b, false));
                    break;
                }
                case blueprint::Mixer::Mla:
                    q.qh = share(heads);
                    q.hd = D.v_head_dim;
                    ok = (q.latent = state_buf(p + "latent_cache", uint64_t(ctx) * D.kv_lora * 2, false)) &&
                         (q.rot = state_buf(p + "rot_key_cache", uint64_t(ctx) * D.qk_rope * 2, false));
                    break;
                case blueprint::Mixer::Gdn: {
                    vmsplit::GdnHeads gh;
                    if (tp > 1 && !plan_.replicate_mixer && vmsplit::gdn_heads(sctx, &gh, nullptr) && t < gh.k_groups.size()) {
                        q.nk = static_cast<uint32_t>(gh.k_groups[t].size());
                        q.nv = q.nk * (gh.n_v_heads / std::max(gh.n_k_groups, 1u));
                    } else {
                        q.nv = share(D.gdn_v_heads);
                        q.nk = share(D.gdn_k_groups);
                    }
                    q.ch = 2 * q.nk * D.gdn_k_dim + q.nv * D.gdn_v_dim;  // this rank's [q | k | v] conv channels
                    const uint64_t st = uint64_t(q.nv) * D.gdn_v_dim * D.gdn_k_dim * 4;
                    ok = (q.gstate = state_buf(p + "gdn_state", st, true)) &&
                         (q.conv = state_buf(p + "gdn_conv_ring", uint64_t(q.ch) * std::max(D.conv_kernel, 2u) * 4, true)) &&
                         (q.rollback = state_buf(p + "gdn_rollback_x16", st * 16, false));  // scratch ring, no zero-upload on reset
                    // Eq3 GDN tree scratch (VEGAJET_EQ3_GDN_TREE=1): the FP32 commit tape for the 8 candidate nodes plus
                    // the plan / descriptor / parent array the verify reads. Every size comes from the shared
                    // contract header, so host and code object cannot drift apart. Names avoid "gdn" on purpose:
                    // state_buf() files any "gdn*" region of a per-sequence buffer into the rollback list, and none
                    // of this is rolled back (the tape is verify evidence, not state). Nothing here is written yet.
                    if (ok && eq3_gdn_) {
                        const uint64_t tape_b =
                            vmspec::tape_floats(q.nv, kEq3TreeNodes, D.gdn_k_dim, D.gdn_v_dim) * 4;
                        ok = (q.tree_tape = state_buf("eq3_tree_tape", tape_b, false)) != 0 &&
                             (q.tree_plan = state_buf("eq3_tree_plan", sizeof(vmspec::VjGdnTreePlan), false)) != 0 &&
                             (q.tree_desc = state_buf("eq3_tree_desc", sizeof(vm::VjVmTreeDesc), false)) != 0 &&
                             (q.tree_pa = state_buf("eq3_tree_pa", (kEq3TreeNodes + 1u) * sizeof(int32_t), false)) != 0 &&
                             (q.tree_gdn_desc = state_buf("eq3_tree_gdn_desc", sizeof(vm::GdnDesc), false)) != 0 &&
                             // The tree owns its own planes: the chain's conv rows are raw (the sequential delta
                             // normalises q/k inside its row step) and nothing may overwrite them, so the norm pass
                             // seeds these from the chain's rows instead of editing them in place.
                             (q.tree_conv = state_buf("eq3_tree_conv",
                                                      uint64_t(kEq3TreeNodes + 1u) * q.ch * 4u, false)) != 0 &&
                             (q.tree_rec = state_buf("eq3_tree_rec",
                                                     uint64_t(kEq3TreeNodes + 1u) * q.nv * D.gdn_v_dim * 4u,
                                                     false)) != 0;
                    }
                    break;
                }
            }
            // PLE (core/vm_lower_qwen4exp.hpp): conv history of (K - 1) * ngram positions x hc*d channels, and the key /
            // query norm weights side by side (PleGate reads nw[i] and nw[hc*d + i])
            if (ok && ple_.on && std::find(bd.table_layers.begin(), bd.table_layers.end(), L) != bd.table_layers.end()) {
                const uint64_t wide = uint64_t(std::max(D.hc_streams, 1u)) * D.d_model;
                for (const auto& tt : ex.tensors())
                    if (tt.name == p + "ple_conv1d.weight" && !tt.shape.empty()) q.ple_k = static_cast<uint32_t>(tt.shape[0]);
                const uint64_t hist = uint64_t(q.ple_k ? q.ple_k - 1 : 0) * std::max(D.engram_ngram, 1u) * wide * 4;
                ok = q.ple_k >= 2 && (q.ple_hist = state_buf(p + "ple_history", hist, true)) != 0;
                if (ok) {
                    WeightStreamer pw;
                    std::string ew;
                    std::vector<float> nw;
                    ok = pw.open(ex.artifact(), &ew);
                    for (const char* n : {"ple_norm_key.weight", "ple_norm_query.weight"}) {
                        TensorImage img;
                        if (!ok || !pw.image(p + n, ex.formats().dense, false, 0, 1, &img, &ew) || img.bytes.size() != wide * 4) {
                            ok = false;
                            break;
                        }
                        const float* v = reinterpret_cast<const float*>(img.bytes.data());
                        nw.insert(nw.end(), v, v + wide);
                    }
                    q.ple_norms = ok ? state_buf(p + "ple_norms", nw.size() * 4, false) : 0;
                    ok = ok && q.ple_norms && be_->upload(rank, q.ple_norms, nw.data(), nw.size() * 4, &ew);
                    if (!ok) return fail("layer " + std::to_string(L) + ": PLE norm weights: " + ew);
                }
            }
            if (ok && !plan_.replicate_mixer && !bd.sparse_indexer.empty() && bd.sparse_indexer[L]) {
                q.ratio = std::max(D.idx_kpool, 1u);
                const uint64_t blocks = (ctx + q.ratio - 1) / q.ratio;
                ok = (q.raw = state_buf(p + "indexer_raw_keys", uint64_t(ctx) * D.idx_dim * 4 * (D.idx_kpool ? 2 : 1), true)) &&
                     (q.keys = state_buf(p + "indexer_keys", blocks * D.idx_dim * 4, true)) &&
                     (q.scores = state_buf(p + "indexer_scores", blocks * 4, true)) &&
                     (q.sel = state_buf(p + "indexer_sel", (blocks + 31) / 32 * 4, true));
            }
            if (!ok) return fail("rank " + std::to_string(rank) + ": no room for the state of layer " + std::to_string(L));
        }
        std::vector<uint8_t> side;
        struct SidePtr { size_t op; uint8_t field; uint64_t off; };  // prog[op].ptr0 / ptr1 <- side_va + off
        std::vector<SidePtr> side_ptrs;
        std::vector<RankState::Dyn> dyn;
        const auto put = [&](const void* data, size_t n) -> uint64_t {
            const uint64_t off = (side.size() + 15) / 16 * 16;
            side.resize(off + n);
            std::memcpy(side.data() + off, data, n);
            return off;
        };
        const auto mask_for = [&](int32_t L) -> uint64_t {  // AttnMaskDesc: window, sinks, indexer selection
            vm::AttnMaskDesc mk{};
            mk.sinks = wva(L, "attn_sinks.weight");
            if (mk.sinks) mk.sinks += 4ull * lst[size_t(L)].q0;  // this rank's query heads
            const bool sliding = !bd.sliding.empty() && bd.sliding[size_t(L)];
            mk.window = sliding ? D.swa_window : 0;
            if (!plan_.replicate_mixer && !bd.sparse_indexer.empty() && bd.sparse_indexer[size_t(L)]) {
                mk.sel = lst[size_t(L)].sel;
                mk.ratio = lst[size_t(L)].ratio;
            }
            return put(&mk, sizeof mk);
        };
        // Grid barriers: one 128 B slot per barrier op (counter at +0, sense at +64: separate lines, as grid_barrier
        // requires), sense 1; the region is zeroed before every token so each slot starts at counter 0 / sense 0.
        uint32_t barrier_slot = 0, n_barriers = 0;
        for (const auto& l : plan_.launches)
            for (const auto op : l.ops) n_barriers += op == vm::GridBarrier;
        s.bar_bytes = std::max<uint64_t>(
            std::max<uint64_t>(uint64_t(n_barriers) * kBarrierSlotBytes,
                               uint64_t(plan_.launches.size()) * 10ull * kBarrierSlotBytes),
            kAlign);
        s.bar = a.alloc(s.bar_bytes, kAlign, kfd::Tier::HOT);
        if (!s.bar) return fail("rank " + std::to_string(rank) + ": no room for the grid barriers");
        s.seq_regions.push_back({s.bar, s.bar_bytes});
        for (const auto& l : plan_.launches) {
            range.push_back({static_cast<uint32_t>(prog.size()), static_cast<uint32_t>(l.ops.size())});
            uint32_t ping = 0;
            if (l.roles.size() != l.ops.size()) return fail("token plan without tensor roles");
            // Engram launch: one descriptor bound to the layer's Engram tensors and this rank's per-token inputs
            int32_t eng_idx = -1;
            const WeightRec* eng_kv = nullptr;
            if (l.kernel == vmplan::Kernel::Engram) {
                const auto at = std::find(eng_.layers.begin(), eng_.layers.end(), static_cast<uint32_t>(l.layer));
                if (at == eng_.layers.end()) return fail("Engram launch for a layer without an Engram table");
                const size_t e = static_cast<size_t>(at - eng_.layers.begin());
                const auto wva = [&](const char* n) -> const WeightRec* {
                    const std::string full = "blk." + std::to_string(l.layer) + "." + n;
                    for (const auto& r : s.weights)
                        if (r.name == full) return &r;
                    return nullptr;
                };
                const WeightRec *ln = wva("engram_lookup_norm.weight"), *kb = wva("engram_kv_b.weight"),
                                *gw = wva("engram_gate.weight"), *hs = wva("engram_hc_scale.weight"),
                                *pg = wva("engram_pre_gamma.weight");
                eng_kv = wva("engram_kv.weight");
                if (!ln || !kb || !gw || !hs || !pg || !eng_kv) return fail("Engram tensors of layer " + std::to_string(l.layer));
                vm::EngramDesc ed{};
                ed.x = s.act;  // the hyper-connection streams [hc][d]
                ed.rows = s.engram_rows[e];
                ed.valid = s.engram_valid[e];
                ed.lookup_norm = ln->va;
                ed.normed = s.act + 4ull * std::max<uint64_t>(m.d_model, 1);
                ed.kv = s.act;  // engram_kv output (the GEMV below writes it)
                ed.kv_b = kb->va;
                ed.gate_w = gw->va;
                ed.hc_scale = hs->va;
                ed.pre_gamma = pg->va;
                ed.n_cols = eng_.n_cols;
                ed.head_dim = eng_.head_dim;
                ed.d = m.d_model;
                ed.hc = ex.description().dims.hc_streams;
                ed.eps = vmmath::kEngramEps;
                eng_idx = static_cast<int32_t>(engs.size());
                engs.push_back(ed);
            }
            for (size_t oi = 0; oi < l.ops.size(); ++oi) {
                const vm::Opcode op = l.ops[oi];
                const std::string& op_role = l.roles[oi];
                vm::VjVmOpDesc d{};
                d.opcode = op;
                d.eps = ex.description().dims.rms_eps;  // GGUF attention.layer_norm_rms_epsilon
                if (eng_idx >= 0 && (op == vm::EngramRows || op == vm::EngramGate || op == vm::EngramDelta)) {
                    d.aux0 = static_cast<uint32_t>(eng_idx);  // patched to the descriptor VA below
                    d.flags = 0x80000000u;
                    prog.push_back(d);
                    continue;
                }
                // engram_kv: normed rows -> kv. The iHC MLA lowering (core/vm_lower_hy4.hpp) quantises the normed rows
                // and names the GEMV's operands in its dataflow, so the generic binding below serves it there.
                if (eng_idx >= 0 && is_gemv(op) && !vmplan::is_ihc_mla_family(ex.description())) {
                    d.ptr0 = eng_kv->va;
                    d.ptr3 = eng_kv->scale_va;
                    d.rows = static_cast<uint32_t>(eng_kv->rows);
                    d.cols = static_cast<uint32_t>(eng_kv->cols);
                    d.ptr1 = engs[size_t(eng_idx)].normed;
                    d.ptr2 = engs[size_t(eng_idx)].kv;
                    prog.push_back(d);
                    continue;
                }
                if (is_gemv(op)) {  // the tensor the plan names for this op, by canonical name; never file order
                    std::string role = op_role;
                    uint64_t r_begin = 0, r_end = 0;  // "name@a:b": rows [a, b) of the image (core/vm_lower_hy4.hpp)
                    {
                        std::string base;
                        if (vmplan::role_rows(role, &base, &r_begin, &r_end)) role = base;
                    }
                    const WeightRec* w = nullptr;
                    std::string tried;
                    bool optional = false;
                    size_t at = 0;
                    while (at <= role.size() && !w) {  // '|'-separated alternatives, trailing '?' = optional
                        size_t bar = role.find('|', at);
                        if (bar == std::string::npos) bar = role.size();
                        std::string alt = role.substr(at, bar - at);
                        at = bar + 1;
                        if (!alt.empty() && alt.back() == '?') {
                            optional = true;
                            alt.pop_back();
                        }
                        const std::string full =
                            alt.empty() ? std::string() : alt[0] == '/' ? alt.substr(1) : "blk." + std::to_string(l.layer) + "." + alt;
                        if (full.empty()) continue;
                        tried += (tried.empty() ? "" : " | ") + full;
                        const auto it = by_name.find(full);
                        if (it != by_name.end()) w = &s.weights[it->second];
                    }
                    if (!w && !optional)
                        return fail("layer " + std::to_string(l.layer) + ": the plan reads " + tried +
                                    ", which the artifact does not carry");
                    if (w && op == vm::GemvF32 && w->cols <= 1 && w->va) {  // one FP32 row (the shared-expert gate)
                        d.ptr0 = w->va;
                        d.rows = 1;
                        d.cols = static_cast<uint32_t>(w->rows);
                        ++bound_gemvs;
                    } else if (w && w->split == 2 && w->cols == 0) {  // K-split with no input columns on this rank: no work
                        d.ptr0 = w->va;
                        d.rows = 0;
                        d.cols = 0;
                        ++bound_gemvs;
                    } else if (w) {
                        // shape: the reduction width must be the blueprint's ne[0]; the VA must lie in the allocation
                        const blueprint::TensorSpec* spec = nullptr;
                        for (const auto& ts : ex.description().tensors)
                            if (ts.name == w->name) spec = &ts;
                        bool shape_ok = spec != nullptr;
                        if (spec) {
                            shape_ok = false;
                            for (const auto& sh : spec->shapes) shape_ok = shape_ok || sh.empty() || sh[0] == 0 || sh[0] == w->full_cols;
                        }
                        if (!shape_ok || w->cols <= 1 || w->va == 0 || w->image_bytes > w->bytes)
                            return fail(w->name + ": shape / VA bounds do not match the blueprint (" +
                                        std::to_string(w->cols) + " cols)");
                        d.ptr0 = w->va;
                        d.ptr3 = w->scale_va;
                        d.rows = static_cast<uint32_t>(w->rows);
                        d.cols = static_cast<uint32_t>(w->cols);
                        if (r_end) {  // a row range of a whole (replicated) two-plane image
                            if (w->row0 != 0 || w->split == 2 || r_end > w->rows || !w->scale_va || w->experts > 1 || w->iq)
                                return fail(w->name + ": row range " + std::to_string(r_begin) + ":" + std::to_string(r_end) +
                                            " needs a whole two-plane image of at least that many rows");
                            const uint64_t rb0 = (w->scale_va - w->va) / w->rows;
                            const uint64_t img_b = w->image_bytes ? w->image_bytes : w->bytes;
                            const uint64_t rb1 = (img_b - (w->scale_va - w->va)) / w->rows;
                            d.ptr0 += r_begin * rb0;
                            d.ptr3 += r_begin * rb1;
                            d.rows = static_cast<uint32_t>(r_end - r_begin);
                        }
                        if (w->name.find("exps") != std::string::npos) d.flags |= vm::NonTemporalWeights;
                        ++bound_gemvs;
                    }
                    d.ptr1 = s.act + 4ull * std::max<uint64_t>(m.d_model, 1) * ping;
                    d.ptr2 = s.act + 4ull * std::max<uint64_t>(m.d_model, 1) * (ping ^ 1u);
                    ping ^= 1u;
                    if (op == vm::GemvIqPacked) {  // IqGemvDesc at ptr0 (+ VjExpertIqGemvDesc at ptr1); x / y in step 2
                        if (w && w->rows && w->cols && !w->iq)
                            return fail(w->name + ": GemvIqPacked reads a tensor without VJ_IQ_PACKED planes (ggml type " +
                                        std::to_string(w->disk_type) + ")");
                        vm::IqGemvDesc gd{};
                        const bool slab = w && w->experts > 1;
                        if (w && w->iq && d.rows && d.cols) {
                            gd.scale_plane = w->iq_plane[0];
                            gd.sign_plane = w->iq_plane[1];
                            gd.index_plane = w->iq_plane[2];
                            gd.rows = static_cast<uint32_t>(slab ? w->rows / w->experts : w->rows);
                            gd.cols = static_cast<uint32_t>(w->cols);
                        }
                        gd.type = w ? w->disk_type : 0;
                        const size_t at_iq = prog.size();
                        side_ptrs.push_back({at_iq, 0, put(&gd, sizeof gd)});
                        if (slab) {
                            vm::VjExpertIqGemvDesc xd{};
                            xd.scale_stride = w->iq_stride[0];
                            xd.sign_stride = w->iq_stride[1];
                            xd.index_stride = w->iq_stride[2];
                            xd.k = std::max(D.top_k, 1u);
                            xd.experts = w->experts;
                            side_ptrs.push_back({at_iq, 1, put(&xd, sizeof xd)});
                            d.flags |= vm::ExpertIndexed;
                        }
                    }
                } else if (op == vm::GridBarrier) {
                    d.ptr0 = s.bar + kBarrierSlotBytes * barrier_slot++;
                    d.aux0 = 1;  // sense: the last workgroup flips the zeroed sense word to 1
                } else if (op == vm::ArTile) {
                    vmar::ArTileDesc ad{};
                    ad.partial = s.act;
                    ad.out = s.act;
                    for (uint32_t c = 0; c < tp; ++c) {
                        ad.peer_rx[c] = rep.st[c].rx;
                        ad.peer_flag[c] = rep.st[c].flag;
                    }
                    ad.rx = s.rx;
                    ad.flag = s.flag;
                    ad.me = t;
                    ad.n = tp;
                    ad.rows = m.d_model;
                    ad.tile_rows = 256;
                    ad.epoch = 1;
                    ad.reserved[1] = static_cast<uint32_t>(m.d_model);  // uniform RX bank stride across narrower ARs
                    if (opt_.cache_policy & 0x40000000u) ad.reserved[0] |= vmar::kArFlagFp16Wire;
                    d.aux0 = static_cast<uint32_t>(ars.size());  // patched to a VA below
                    ars.push_back(ad);
                } else if (op == vm::MoeRouterTopK && l.layer >= 0) {
                    // softmax (default) or sigmoid + exp_probs_b selection bias, norm_w and w_scale from the GGUF
                    d.ptr0 = s.act;
                    d.ptr1 = s.io;
                    d.rows = 1;
                    d.cols = D.n_experts;
                    d.aux0 = D.top_k;
                    if (D.expert_gating == 2) {
                        d.flags |= vm::SigmoidRouter | (D.expert_norm ? uint32_t(vm::RouterNorm) : 0u);
                        d.ptr3 = wva(l.layer, "exp_probs_b.bias");
                        d.eps = D.expert_scale;
                    } else if (D.expert_gating != 1) {
                        return fail("expert_gating_func " + std::to_string(D.expert_gating) + " has no router path");
                    }
                } else if (l.layer >= 0 && size_t(l.layer) < lst.size() &&
                           (op == vm::PagedKvStore || op == vm::FlashDecodeGqa || op == vm::LatentAttention ||
                            op == vm::GdnConv || op == vm::GdnDelta || op == vm::MlaAbsorb || op == vm::IndexerScore ||
                            op == vm::IndexerTopK || op == vm::KPool || op == vm::KPoolGate || op == vm::QkNormRopeKv)) {
                    const int32_t L = l.layer;
                    const LayerState& q = lst[size_t(L)];
                    const size_t at = prog.size();
                    const uint64_t act2 = s.act + 4ull * std::max<uint64_t>(m.d_model, 1);
                    if (op == vm::QkNormRopeKv) {  // position in aux0, patched per token
                        d.ptr0 = s.act;
                        dyn.push_back({0, uint32_t(at * sizeof(vm::VjVmOpDesc) + offsetof(vm::VjVmOpDesc, aux0)), 0, 0});
                    } else if (op == vm::PagedKvStore && bd.mixer[size_t(L)] == blueprint::Mixer::Mla) {
                        // two planes of unequal width (KvStoreDesc.v_dim): latent kv_lora + rotary key qk_rope, one
                        // "head", replicated on every rank (the latent cache is shared by all heads)
                        vm::KvStoreDesc kd{};
                        kd.k = s.act;
                        kd.v = act2;
                        kd.k_cache = q.latent;
                        kd.v_cache = q.rot;
                        kd.page_table = page_table;
                        kd.page_tokens = ctx;
                        kd.pages = 1;
                        kd.heads = 1;
                        kd.dim = D.kv_lora;
                        kd.v_dim = D.qk_rope;
                        d.flags |= vm::F32KvInput;
                        const uint64_t off = put(&kd, sizeof kd);
                        side_ptrs.push_back({at, 0, off});
                        dyn.push_back({1, uint32_t(off + offsetof(vm::KvStoreDesc, position)), 0, 0});
                    } else if (op == vm::PagedKvStore) {
                        vm::KvStoreDesc kd{};
                        kd.k = s.act;
                        kd.v = act2;
                        kd.k_cache = q.k;
                        kd.v_cache = q.v;
                        kd.page_table = page_table;
                        kd.page_tokens = ctx;
                        kd.pages = 1;
                        kd.heads = q.kvh;
                        kd.dim = q.hd;
                        const uint64_t off = put(&kd, sizeof kd);
                        side_ptrs.push_back({at, 0, off});
                        dyn.push_back({1, uint32_t(off + offsetof(vm::KvStoreDesc, position)), 0, 0});
                    } else if (op == vm::FlashDecodeGqa) {
                        vm::VjVmFlashDesc fd{};
                        fd.q = s.act;
                        fd.k_cache = q.k;
                        fd.v_cache = q.v;
                        fd.out = act2;
                        fd.q_heads = q.qh;
                        fd.kv_heads = q.kvh;
                        fd.head_dim = q.hd;
                        fd.page_tokens = ctx;
                        fd.page_count = 1;
                        fd.gqa_group = q.group;
                        fd.reserved = q.q0 - q.kv0 * q.group;  // query-head offset inside the first local KV group
                        fd.page_table = page_table;
                        fd.scale = q.hd ? 1.0f / std::sqrt(float(q.hd)) : 1.0f;
                        const uint64_t off = put(&fd, sizeof fd);
                        side_ptrs.push_back({at, 0, off});
                        side_ptrs.push_back({at, 1, mask_for(L)});
                        dyn.push_back({1, uint32_t(off + offsetof(vm::VjVmFlashDesc, context_tokens)), 1, 0});
                    } else if (op == vm::LatentAttention) {
                        vm::LatentDesc ld{};
                        ld.query = s.act;
                        ld.rot_query = act2;
                        ld.latent = q.latent;
                        ld.rot_key = q.rot;
                        ld.value_proj = wva(L, "attn_v_b.weight");
                        ld.out = act2;
                        ld.heads = q.qh;
                        ld.rank = D.kv_lora;
                        ld.rot_dim = D.qk_rope;
                        ld.output_dim = D.v_head_dim;
                        ld.scale = 1.0f / std::sqrt(float(std::max(D.qk_nope + D.qk_rope, 1u)));
                        d.flags |= vm::F16LatentCache;
                        const uint64_t off = put(&ld, sizeof ld);
                        side_ptrs.push_back({at, 0, off});
                        side_ptrs.push_back({at, 1, mask_for(L)});
                        dyn.push_back({1, uint32_t(off + offsetof(vm::LatentDesc, tokens)), 1, 0});
                    } else if (op == vm::MlaAbsorb) {
                        d.ptr0 = s.act;
                        d.ptr1 = wva(L, "attn_k_b.weight");
                        d.ptr2 = act2;
                        d.rows = q.qh;
                        d.cols = D.kv_lora;
                        d.aux0 = D.qk_nope | ((D.qk_nope + D.qk_rope) << 16);
                    } else if (op == vm::GdnConv) {
                        d.ptr0 = s.act;
                        d.ptr1 = wva(L, "ssm_conv1d.weight");
                        d.ptr2 = q.conv;
                        d.ptr3 = act2;
                        d.rows = q.ch;
                        d.cols = D.conv_kernel;
                    } else if (op == vm::GdnDelta) {
                        vm::GdnDesc gd{};
                        gd.conv = act2;
                        gd.alpha = s.act;
                        gd.beta = s.act;
                        gd.dt_bias = wva(L, "ssm_dt.bias");
                        gd.a = wva(L, "ssm_a");
                        gd.state = q.gstate;
                        gd.out = s.act;
                        gd.nk = q.nk;
                        gd.nv = q.nv;
                        gd.dk = D.gdn_k_dim;
                        gd.dv = D.gdn_v_dim;
                        gd.eps = ex.description().dims.rms_eps;  // llama.cpp l2_norm uses f_norm_rms_eps
                        side_ptrs.push_back({at, 0, put(&gd, sizeof gd)});
                    } else {  // indexer family: one IndexerDesc per op, blocks / block patched per token
                        vm::IndexerDesc xd{};
                        xd.q = s.act;
                        xd.keys = q.keys;
                        xd.weights = 0;  // w == 0 -> 1 (the head weights come in through the projection)
                        xd.scores = q.scores;
                        xd.sel = q.sel;
                        xd.raw_keys = q.raw;
                        xd.norm_w = wva(L, D.idx_kpool ? "indexer_compressor_norm.weight" : "indexer.k_norm.weight");
                        xd.heads = D.idx_heads;
                        xd.dim = D.idx_dim;
                        xd.ratio = q.ratio;
                        xd.keep = D.idx_top_k / std::max(q.ratio, 1u) - D.idx_kpool_tail;
                        xd.tail = D.idx_kpool_tail;
                        xd.rot_dim = D.qk_rope;
                        xd.scale = D.idx_dim ? 1.0f / std::sqrt(float(D.idx_dim)) : 1.0f;
                        xd.eps = 1e-6f;
                        if (op == vm::KPoolGate) d.ptr1 = wva(L, "indexer_compressor_ape.weight");
                        const uint64_t off = put(&xd, sizeof xd);
                        side_ptrs.push_back({at, 0, off});
                        dyn.push_back({1, uint32_t(off + offsetof(vm::IndexerDesc, blocks)), 2, q.ratio});
                        dyn.push_back({1, uint32_t(off + offsetof(vm::IndexerDesc, block)), 3, q.ratio});
                    }
                } else {
                    d.ptr0 = s.act;
                    d.ptr1 = s.io;
                }
                prog.push_back(d);
            }
        }
        // ---- step 2: bind every annotated op's operands from the dataflow layout (core/vm_dataflow.hpp). Each value
        // gets bytes from this rank's real slice (a GEMV output = its local rows; the rest follow their producer) and
        // an offset from the interval allocator, in one HOT arena. Unannotated ops keep their scratch binding (named
        // by the dataflow report, never trusted for numerics).
        {
            vmflow::Flow flow = vmflow::analyze(plan_, plan_.host_writes);
            if (!flow.ok()) return fail("dataflow: " + flow.errors[0]);
            std::vector<size_t> first;  // flat index of each launch's first op in prog
            size_t acc = 0;
            for (const auto& l : plan_.launches) {
                first.push_back(acc);
                acc += l.ops.size();
            }
            const uint64_t k = std::max(D.top_k, 1u), dm = std::max<uint64_t>(m.d_model, 1);
            const bool ihc = vmplan::is_ihc_mla_family(bd);  // core/vm_lower_hy4.hpp bindings below
            const auto blocks = [](uint64_t n) { return (n + 31) / 32 * 4; };
            std::map<std::string, uint64_t> vb = {{"$x", 4 * dm}, {"$res", 4 * dm}};
            const uint64_t hcw = uint64_t(std::max(D.hc_streams, 1u)) * dm;  // hc-wide stream width
            vb["$hc"] = 4 * hcw;
            vb["$pe"] = 4 * std::max<uint64_t>(uint64_t(D.ngram_lookups) * D.ple_dim, 1);
            const auto l_of = [&](const vmflow::OpFlow& o) { return static_cast<uint32_t>(plan_.launches[o.launch].layer); };
            const auto expert_of = [&](const vmflow::OpFlow& o) {
                return plan_.launches[o.launch].roles[o.index].find("_exps") != std::string::npos;
            };
            for (const auto& o : flow.ops) {
                const vm::VjVmOpDesc& d = prog[first[o.launch] + o.index];
                const uint64_t in0 = o.reads.empty() || !vb.count(o.reads[0]) ? 0 : vb[o.reads[0]];
                for (size_t wi = 0; wi < o.writes.size(); ++wi) {
                    const std::string& n = o.writes[wi];
                    if (vb.count(n)) continue;
                    uint64_t b = 0;
                    if (is_gemv(o.op)) {
                        const bool ex_op = expert_of(o);
                        const uint64_t rows = ex_op && D.n_experts ? d.rows / D.n_experts : d.rows;
                        b = 4 * std::max<uint64_t>(rows, 1) * (ex_op ? k : 1);
                    } else if (o.op == vm::ArResRmsQ8) {
                        b = wi == 0 ? dm : blocks(dm);
                    } else if (o.op == vm::QuantizeF32 || o.op == vm::ActMulQ8) {
                        const bool sub4_exp = ex.formats().expert == quant::NativeFormat::VJ_Q4_DOT8 ||
                                              ex.formats().expert == quant::NativeFormat::VJ_Q2_DOT8 ||
                                              ex.formats().expert == quant::NativeFormat::VJ_Q3_DOT8;
                        b = wi == 0 ? std::max<uint64_t>(in0 / 4, 1)
                                    : (sub4_exp ? 2ull : 1ull) * blocks(std::max<uint64_t>(in0 / 4, 1));
                    } else if (o.op == vm::MoeRouterTopK) {
                        b = 4 * k;
                    } else if (o.op == vm::HcActScale) {
                        const uint64_t hr = std::max<uint64_t>(D.hc_rank, 1);
                        b = o.writes.size() >= 2 ? (wi == 0 ? hr : blocks(hr)) : 4 * hr;
                    } else if (o.op == vm::HcNorm || o.op == vm::RmsF32) {
                        const uint64_t elems = std::max<uint64_t>(in0 / 4, 1);
                        if (o.writes.size() == 2) b = wi == 0 ? elems : blocks(elems);
                        else b = wi == 0 ? std::max<uint64_t>(in0, 4) : (wi == 1 ? elems : blocks(elems));
                    } else if (o.op == vm::GatedNorm && o.writes.size() >= 2) {
                        const uint64_t elems = std::max<uint64_t>(in0 / 4, 1);
                        b = wi == 0 ? elems : blocks(elems);
                    } else if (o.op == vm::MoeExpertCombine && ihc) {
                        b = in0 / k;  // sum over the k experts of one expert's output (latent wide in the latent MoE)
                    } else if (o.op == vm::MlaAbsorb) {
                        const uint32_t L = l_of(o);
                        b = 4ull * (L < lst.size() ? lst[L].qh : 1u) * D.kv_lora;
                    } else if (o.op == vm::LatentAttention) {
                        const uint32_t L = l_of(o);
                        b = 4ull * (L < lst.size() ? lst[L].qh : 1u) * D.v_head_dim;
                    } else if (o.op == vm::EngramRows) {
                        b = 4ull * std::max(eng_.n_cols, 1u) * std::max(eng_.head_dim, 1u);
                    } else if (o.op == vm::EngramGate) {
                        b = 4ull * (std::max(D.hc_streams, 1u) + 1);
                    } else if (o.op == vm::HcReduce) {
                        if (o.writes.size() == 2) b = wi == 0 ? dm : blocks(dm);
                        else b = wi == 0 ? 4 * dm : (wi == 1 ? dm : blocks(dm));
                    } else if (o.op == vm::MoeExpertCombine) {
                        b = 4 * dm;  // one d_model row
                    } else if (o.op == vm::GdnDelta) {
                        b = 4 * std::max<uint64_t>(uint64_t(D.gdn_v_heads) * D.gdn_v_dim, 1);
                    } else if (o.op == vm::FlashDecodeGqa) {  // the attention output: n_q_heads x head_dim (a gated q
                        // value is twice as wide)
                        const uint32_t L = l_of(o);
                        b = L < lst.size() && lst[L].qh ? 4ull * lst[L].qh * lst[L].hd : std::max<uint64_t>(in0, 4);
                    } else {
                        b = std::max<uint64_t>(in0, 4);  // FlashDecodeGqa o: the query width; in-place ops keep theirs
                    }
                    vb[n] = b;
                }
            }
            std::string fw;
            // the layout with this rank's real sizes
            if (!vmflow::allocate(flow, [&](const std::string& base, int32_t layer) -> uint64_t {
                    // token-boundary values ($x, $res, and a plan's host writes such as $hc / $pe) keep their '$' size
                    const std::string q = vb.count("$" + base) ? "$" + base
                                        : layer < 0 ? (vb.count("!" + base) ? "!" + base : "H." + base)
                                                    : "L" + std::to_string(layer) + "." + base;
                    return vb.count(q) ? vb[q] : 4;
                }, kAlign, &fw) ||
                !vmflow::check_layout(flow, &fw))
                return fail("value layout: " + fw);
            s.values = a.alloc(std::max<uint64_t>(flow.arena_bytes, kAlign), kAlign, kfd::Tier::HOT);
            if (!s.values) return fail("rank " + std::to_string(rank) + ": no room for the value arena");
            s.values_bytes = flow.arena_bytes;
            s.batch_op_meta.assign(prog.size(), {});
            const auto V = [&](const std::string& n) { return s.values + flow.values.at(n).offset; };
            const auto bytes_of = [&](const std::string& n) { return flow.values.at(n).bytes; };
            const auto Vopt = [&](const std::string& n) -> uint64_t { return flow.values.count(n) ? V(n) : 0; };
            const auto base_of = [&](const std::string& n) -> const std::string& { return flow.values.at(n).base; };
            s.x_va = Vopt("$x");
            s.res_va = Vopt("$res");
            s.hc_va = Vopt("$hc");
            s.pe_va = Vopt("$pe");
            // RoPE: one inverse-frequency table per head width (core/rope_table.hpp, the model's own base / scaling);
            // a no-RoPE layer gets an all-zero table, so its rotation is the identity (cos 0 = 1, sin 0 = 0)
            std::map<std::pair<uint32_t, bool>, uint64_t> rope_va;
            const auto rope_for = [&](uint32_t hd, bool off) -> uint64_t {
                const auto key = std::make_pair(hd, off);
                if (rope_va.count(key)) return rope_va[key];
                std::vector<float> f = blueprint::rope_inv_freq(D, hd);
                if (off) std::fill(f.begin(), f.end(), 0.0f);
                const uint64_t va = a.alloc(std::max<size_t>(f.size() * 4, 4), kAlign, kfd::Tier::HOT);
                std::string rw;
                if (!va || !be_->upload(rank, va, f.data(), f.size() * 4, &rw)) return 0;
                return rope_va[key] = va;
            };
            const auto side_of = [&](size_t op_idx) -> int64_t {
                for (const auto& sp : side_ptrs)
                    if (sp.op == op_idx && sp.field == 0) return int64_t(sp.off);
                return -1;
            };
            std::vector<std::pair<size_t, vm::VjExpertGemvDesc>> expert_descs;  // (op, descriptor) -> ptr3 below
            if (std::getenv("VJ_VM_TRACE")) {
                // only values a later launch reads (or token-boundary values): the arena reuses a slot once its value
                // is dead, so a value consumed inside its own launch no longer holds its bytes at the launch's end
                s.launch_writes.assign(plan_.launches.size(), {});
                std::map<std::string, size_t> last_read;
                for (const auto& o : flow.ops)
                    for (const auto& rd : o.reads) last_read[rd] = std::max(last_read[rd], size_t(o.launch));
                std::set<std::pair<size_t, std::string>> seen;
                for (const auto& o : flow.ops)
                    for (const auto& w : o.writes) {
                        const bool boundary = !w.empty() && (w[0] == '$' || w[0] == '!');
                        const bool later = last_read.count(w) && last_read[w] > o.launch;
                        if (o.launch < s.launch_writes.size() && flow.values.count(w) && (boundary || later) &&
                            seen.insert({o.launch, w}).second)
                            s.launch_writes[o.launch].push_back({w, V(w), bytes_of(w)});
                    }
            }
            for (const auto& o : flow.ops) {
                const size_t idx = first[o.launch] + o.index;
                vm::VjVmOpDesc& d = prog[idx];
                const vmplan::Launch& l = plan_.launches[o.launch];
                const std::string& role = l.roles[o.index];
                const auto R = [&](size_t i) { return V(o.reads.at(i)); };
                const auto W = [&](size_t i) { return V(o.writes.at(i)); };
                const auto gamma = [&]() -> uint64_t {  // norm weight by role ('/' = global, '?' = optional)
                    std::string r = role;
                    if (!r.empty() && r.back() == '?') r.pop_back();
                    if (r.empty()) return 0;
                    return r[0] == '/' ? wva(-1, r.substr(1)) : wva(l.layer, r);
                };
                if (ihc) {  // the iHC MLA family (core/vm_lower_hy4.hpp)
                    const uint32_t L = l.layer >= 0 ? static_cast<uint32_t>(l.layer) : 0u;
                    const LayerState& q = lst[std::min<size_t>(L, lst.size() - 1)];
                    bool done = true;
                    if (o.op == vm::HcNorm) {  // HcFlat: one RMS over the hc x d streams, no gamma
                        d.ptr0 = R(0);
                        d.ptr1 = 0;
                        d.ptr2 = W(0);
                        d.rows = std::max(D.hc_streams, 1u);
                        d.cols = static_cast<uint32_t>(dm);
                        d.flags = vm::HcFlat;
                    } else if (o.op == vm::HcReduce || o.op == vm::HcPost) {  // HcIndependent: role = the hc_<site>_ prefix
                        const bool glob = !role.empty() && role[0] == '/';
                        const std::string pre = glob ? role.substr(1) : role;
                        const uint64_t base = wva(glob ? -1 : l.layer, pre + "base.weight"),
                                       scale = wva(glob ? -1 : l.layer, pre + "scale.weight");
                        if (!base || !scale) return fail("layer " + std::to_string(L) + ": " + role + "base / scale not bound");
                        d.rows = std::max(D.hc_streams, 1u);
                        d.cols = static_cast<uint32_t>(dm);
                        d.flags = vm::HcIndependent;
                        d.ptr3 = base;
                        d.ptr4 = scale;
                        d.eps = 1e-6f;  // hy-v4-flash.cpp: sigmoid(...) + 1e-6
                        if (o.op == vm::HcReduce) {  // mixed = sum_c x_c pre_c
                            d.ptr0 = R(0);
                            d.ptr1 = R(1);
                            d.ptr2 = W(0);
                        } else {  // $hc<out,mixes,$hc: res_c += out * (2 sigmoid(mix_{hc+c} scale_1 + base_{hc+c}) + eps)
                            d.ptr0 = R(2);
                            d.ptr1 = R(0);
                            d.ptr2 = R(1);
                            const float mag = 2.0f;
                            std::memcpy(&d.aux0, &mag, 4);
                        }
                    } else if (o.op == vm::RmsF32) {
                        d.ptr0 = R(0);
                        const bool abs_norm = rms_absorb.is_absorbed(o.launch, o.index);
                        d.ptr1 = abs_norm ? 0ull : gamma();
                        if (o.writes.size() == 2) {
                            d.ptr2 = 0;
                            d.ptr3 = W(0);
                            d.ptr4 = W(1);
                            d.flags |= vm::CanonicalQ8_1;
                        } else if (o.writes.size() >= 3) {
                            d.ptr2 = W(0);
                            d.ptr3 = W(1);
                            d.ptr4 = W(2);
                            d.flags |= vm::CanonicalQ8_1;
                        } else {
                            d.ptr2 = W(0);
                            d.ptr3 = 0;
                            d.ptr4 = 0;
                        }
                        d.rows = 1;
                        d.cols = static_cast<uint32_t>(bytes_of(o.reads[0]) / 4);
                        if (!abs_norm && !d.ptr1) return fail("layer " + std::to_string(L) + ": norm weight " + role + " not bound");
                    } else if (o.op == vm::QkNormRopeKv) {  // split-half RoPE of the rotary slice (rows were reordered)
                        const uint32_t rp = std::max(D.qk_rope, 2u);
                        const bool swa = L < bd.sliding.size() && bd.sliding[L];
                        blueprint::Dims rd = D;
                        if (swa && D.rope_base_swa > 0.0f) rd.rope_base = D.rope_base_swa;
                        rd.rope_dims = rp;
                        const std::pair<uint32_t, bool> key{rp | (swa ? 0x80000000u : 0u), false};
                        if (!rope_va.count(key)) {
                            const std::vector<float> f = blueprint::rope_inv_freq(rd, rp);
                            const uint64_t va = a.alloc(std::max<size_t>(f.size() * 4, 4), kAlign, kfd::Tier::HOT);
                            std::string rw;
                            if (!va || !be_->upload(rank, va, f.data(), f.size() * 4, &rw)) return fail("RoPE table upload failed");
                            rope_va[key] = va;
                        }
                        d.ptr0 = W(0);
                        d.ptr1 = 0;
                        d.ptr2 = 0;
                        d.ptr3 = rope_va[key];
                        d.ptr4 = rp;
                        d.rows = static_cast<uint32_t>(bytes_of(o.writes[0]) / 4 / rp);
                        d.cols = rp;
                        d.flags |= vm::SkipRms;
                    } else if (o.op == vm::MlaAbsorb) {  // q_nope contiguous [H][nope] after the row reorder
                        d.ptr0 = R(0);
                        d.ptr2 = W(0);
                        d.rows = q.qh;
                        d.cols = D.kv_lora;
                        d.aux0 = D.qk_nope | (D.qk_nope << 16);
                    } else if (o.op == vm::LatentAttention) {
                        const int64_t so = side_of(idx);
                        if (so < 0) return fail("latent attention without its side descriptor");
                        const uint64_t q_va = R(0), r_va = R(1), o_va = W(0);
                        std::memcpy(side.data() + so + offsetof(vm::LatentDesc, query), &q_va, 8);
                        std::memcpy(side.data() + so + offsetof(vm::LatentDesc, rot_query), &r_va, 8);
                        std::memcpy(side.data() + so + offsetof(vm::LatentDesc, out), &o_va, 8);
                    } else if (o.op == vm::ActMulF32) {  // the routed experts' clamped SwiGLU (ggml_swiglu_clamp)
                        d.ptr0 = R(0);
                        d.ptr1 = R(1);
                        d.ptr2 = W(0);
                        d.rows = 1;
                        d.cols = static_cast<uint32_t>(bytes_of(o.writes[0]) / 4);
                        const float lim = L < bd.swiglu_clamp_exp.size() ? bd.swiglu_clamp_exp[L] : 0.0f;
                        if (lim > 0.0f) {
                            d.flags |= vm::SwigluClamp;
                            d.eps = lim;
                        }
                    } else if (o.op == vm::ResidualAddF32) {
                        d.ptr0 = R(0);
                        d.ptr1 = R(1);
                        d.ptr2 = W(0);
                        d.rows = 1;
                        d.cols = static_cast<uint32_t>(bytes_of(o.writes[0]) / 4);
                    } else if (o.op == vm::MoeExpertCombine) {
                        d.ptr0 = R(0);
                        d.ptr1 = 0;
                        d.ptr2 = R(1);
                        d.ptr3 = W(0);
                        d.rows = 1;
                        d.cols = static_cast<uint32_t>(bytes_of(o.writes[0]) / 4);
                        d.aux0 = static_cast<uint32_t>(k);
                    } else if ((o.op == vm::EngramRows || o.op == vm::EngramGate || o.op == vm::EngramDelta) &&
                               d.flags == 0x80000000u && d.aux0 < engs.size()) {
                        vm::EngramDesc& ed = engs[d.aux0];  // shared by the three ops; the VA is patched in below
                        ed.x = V("$hc");
                        if (o.op == vm::EngramRows) {
                            ed.normed = W(0);
                        } else if (o.op == vm::EngramGate) {
                            ed.kv = R(1);
                            ed.gate = W(0);
                        } else {
                            ed.kv = R(1);
                            ed.gate = R(2);
                        }
                    } else {
                        done = false;
                    }
                    if (done) continue;
                }
                if (o.op == vm::GemvF32) {  // ptr0 FP32 W (generic binding), ptr1 x, ptr2 y, ptr3 bias (none)
                    d.ptr1 = R(0);
                    d.ptr2 = W(0);
                    d.ptr3 = 0;
                } else if (o.op == vm::RmsF32) {
                    d.ptr0 = R(0);
                    const bool abs_norm = rms_absorb.is_absorbed(o.launch, o.index);
                    d.ptr1 = abs_norm ? 0ull : gamma();
                    d.ptr2 = W(0);
                    d.rows = 1;
                    d.cols = static_cast<uint32_t>(dm);
                    if (!abs_norm && !d.ptr1) return fail("layer " + std::to_string(l.layer) + ": norm weight " + role + " not bound");
                } else if (o.op == vm::GemvIqPacked) {  // x / y (and the expert selection) into the side descriptors
                    int64_t g0 = -1, g1 = -1;
                    for (const auto& sp : side_ptrs)
                        if (sp.op == idx) (sp.field ? g1 : g0) = int64_t(sp.off);
                    if (g0 < 0) return fail(role + ": GemvIqPacked without its IqGemvDesc");
                    const uint64_t x_va = R(0), y_va = W(0);
                    std::memcpy(side.data() + g0 + offsetof(vm::IqGemvDesc, x), &x_va, 8);
                    std::memcpy(side.data() + g0 + offsetof(vm::IqGemvDesc, y), &y_va, 8);
                    if (g1 >= 0) {
                        if (o.reads.size() < 2) return fail(role + ": an expert GemvIqPacked reads no selection");
                        uint32_t cols = 0;
                        std::memcpy(&cols, side.data() + g0 + offsetof(vm::IqGemvDesc, cols), 4);
                        const uint64_t ids_va = R(1);
                        // gate / up share the token's activation; down reads expert j's own slice of the silu-mul
                        const uint64_t xs = role.find("down") != std::string::npos ? 4ull * cols : 0;
                        std::memcpy(side.data() + g1 + offsetof(vm::VjExpertIqGemvDesc, ids), &ids_va, 8);
                        std::memcpy(side.data() + g1 + offsetof(vm::VjExpertIqGemvDesc, x_stride), &xs, 8);
                        d.flags |= vm::NonTemporalWeights;
                    }
                } else if (o.op == vm::ActMulF32) {  // silu(a) * b over the whole value (k x rows for the experts)
                    d.ptr0 = R(0);
                    d.ptr1 = R(1);
                    d.ptr2 = W(0);
                    d.rows = 1;
                    d.cols = static_cast<uint32_t>(bytes_of(o.writes[0]) / 4);
                } else if (is_gemv(o.op)) {
                    if (d.rows == 0 && d.cols == 0) continue;  // a K-split slice with no columns here
                    d.ptr1 = d.ptr3;   // the weight's row-scale plane (generic binding parked it in ptr3)
                    d.ptr2 = R(0);     // int8 activation
                    d.ptr3 = R(1);     // its per-block scales
                    d.ptr4 = W(0);     // FP32 output
                    if (expert_of(o)) {
                        // routed experts: only the top-k slabs run (VjExpertGemvDesc at ptr3, ops/kernels/vj_vm_desc.hpp)
                        const auto it = by_name.find("blk." + std::to_string(l.layer) + "." + role);
                        const WeightRec* wr = it == by_name.end() ? nullptr : &s.weights[it->second];
                        if (wr && wr->rows == 0) {  // this rank's FF slice of every expert is empty (ff < 32 x rank):
                            d.rows = 0;            // no work, and its zero-initialised output adds nothing to the
                            d.cols = 0;            // AllReduce
                            continue;
                        }
                        if (!wr || wr->experts < 2 || !wr->expert_w_stride || !wr->expert_s_stride)
                            return fail("layer " + std::to_string(l.layer) + ": " + role + " has no per-expert slabs");
                        vm::VjExpertGemvDesc ed{};
                        ed.ids = R(2);
                        ed.x_scales = R(1);
                        ed.w_stride = wr->expert_w_stride;
                        ed.s_stride = wr->expert_s_stride;
                        ed.k = static_cast<uint32_t>(k);
                        ed.experts = wr->experts;
                        expert_descs.push_back({idx, ed});
                        d.rows = static_cast<uint32_t>(wr->rows / wr->experts);  // one expert's local rows
                        d.flags |= vm::NonTemporalWeights | vm::ExpertIndexed;
                        if (role.find("down") != std::string::npos) d.flags |= vm::ExpertSplitAct;
                        if (o.op == vm::GemvQ4Dot8) d.flags |= vm::Sub4Activation;
                    }
                } else if (o.op == vm::ArResRmsQ8) {
                    d.ptr0 = R(0);
                    d.ptr1 = R(1);
                    const bool abs_norm = rms_absorb.is_absorbed(o.launch, o.index);
                    d.ptr2 = abs_norm ? 0ull : gamma();
                    d.ptr3 = W(0);
                    d.ptr4 = W(1);
                    d.rows = 1;
                    d.cols = static_cast<uint32_t>(dm);
                    if (!abs_norm && !d.ptr2) return fail("layer " + std::to_string(l.layer) + ": norm weight " + role + " not bound");
                } else if (o.op == vm::QkNormRopeKv) {
                    const uint32_t hd = std::max(D.head_dim, 1u);
                    const bool off = l.layer >= 0 && size_t(l.layer) < bd.no_rope.size() && bd.no_rope[size_t(l.layer)];
                    d.ptr0 = W(0);
                    d.ptr1 = gamma();
                    d.ptr2 = 0;
                    d.ptr3 = rope_for(hd, off);
                    d.ptr4 = blueprint::rope_rot_dims(D, hd);
                    d.rows = static_cast<uint32_t>(bytes_of(o.writes[0]) / 4 / hd);
                    s.batch_op_meta[idx].stride_elems = static_cast<uint32_t>(bytes_of(o.writes[0]) / 4);
                    if (base_of(o.writes[0]) == "qg" && l_of(o) < lst.size()) d.rows = lst[l_of(o)].qh;  // q half only
                    d.cols = hd;
                    if (!d.ptr1) d.flags |= vm::SkipRms;  // no per-head norm weight: rotate only
                    if (!d.ptr3) return fail("RoPE table upload failed");
                } else if (o.op == vm::PagedKvStore) {
                    const int64_t so = side_of(idx);
                    if (so < 0) return fail("KV store without its side descriptor");
                    const uint64_t k_va = R(0), v_va = R(1);
                    std::memcpy(side.data() + so + offsetof(vm::KvStoreDesc, k), &k_va, 8);
                    std::memcpy(side.data() + so + offsetof(vm::KvStoreDesc, v), &v_va, 8);
                    d.flags |= vm::F32KvInput;  // the values are FP32; the cache is FP16
                } else if (o.op == vm::FlashDecodeGqa) {
                    if (!o.reads.empty()) s.batch_op_meta[idx].stride_elems = static_cast<uint32_t>(bytes_of(o.reads[0]) / 4);
                    const int64_t so = side_of(idx);
                    if (so < 0) return fail("flash decode without its side descriptor");
                    const uint64_t q_va = R(0), o_va = W(0);
                    std::memcpy(side.data() + so + offsetof(vm::VjVmFlashDesc, q), &q_va, 8);
                    std::memcpy(side.data() + so + offsetof(vm::VjVmFlashDesc, out), &o_va, 8);
                } else if (o.op == vm::GatedNorm) {
                    const uint32_t L = l_of(o);
                    d.ptr0 = R(0);
                    d.ptr2 = R(1);
                    d.ptr3 = W(0);
                    d.ptr4 = o.writes.size() >= 2 ? W(1) : 0;
                    if (o.writes.size() >= 2) d.flags |= vm::CanonicalQ8_1;
                    s.batch_op_meta[idx].stride_elems = static_cast<uint32_t>(bytes_of(o.reads[1]) / 4);
                    if (!role.empty() && L < lst.size()) {  // GDN output: per v-head RMS * ssm_norm * sigmoid(z)
                        const bool abs_norm = rms_absorb.is_absorbed(o.launch, o.index);
                        d.ptr1 = abs_norm ? 0ull : gamma();
                        d.rows = lst[L].nv;
                        d.cols = D.gdn_v_dim;
                        if (base_of(o.reads[1]) == "qkvz") {
                            d.ptr2 += 4ull * lst[L].ch;  // fused: z follows the conv channels
                            s.batch_op_meta[idx].sub_off_bytes = 4u * lst[L].ch;
                        }
                        if (!abs_norm && !d.ptr1) return fail("layer " + std::to_string(L) + ": norm weight " + role + " not bound");
                    } else {
                        d.flags |= vm::GateOnly;
                        d.rows = 1;
                        d.cols = static_cast<uint32_t>(bytes_of(o.reads[0]) / 4);
                        // a gated q value ([all q | all gate], core/vm_lower_qwen4exp.hpp): the gate is its second half
                        if (L < lst.size() && base_of(o.reads[1]) == "qg") {
                            d.ptr2 += 4ull * lst[L].qh * lst[L].hd;
                            s.batch_op_meta[idx].sub_off_bytes = 4u * lst[L].qh * lst[L].hd;
                        }
                    }
                } else if (o.op == vm::QuantizeF32) {
                    d.ptr0 = R(0);
                    d.ptr1 = W(0);
                    d.ptr2 = W(1);
                    d.ptr3 = 0;
                    d.rows = 1;
                    d.cols = static_cast<uint32_t>(bytes_of(o.reads[0]) / 4);
                    // 4-bit / Sub-4 expert GEMVs (GemvQ4Dot8/Q3Dot8/Q2Dot8) consume packed int4 + float2{scale, sum} in-place.
                    if ((ex.formats().expert == quant::NativeFormat::VJ_Q4_DOT8 ||
                         ex.formats().expert == quant::NativeFormat::VJ_Q2_DOT8 ||
                         ex.formats().expert == quant::NativeFormat::VJ_Q3_DOT8) &&
                        !o.writes.empty() &&
                        (base_of(o.writes[0]) == "efq" || base_of(o.writes[0]) == "uq" ||
                         base_of(o.writes[0]) == "eaq"))
                        d.flags |= vm::Sub4Activation;
                } else if (o.op == vm::ActMulQ8) {
                    d.ptr0 = R(0);
                    d.ptr1 = R(1);
                    d.ptr2 = W(0);
                    d.ptr3 = W(1);
                    d.rows = 1;
                    d.cols = static_cast<uint32_t>(bytes_of(o.reads[0]) / 4);
                    if (role == "expert_swiglu_limit" && l.layer >= 0) {
                        const uint32_t li = static_cast<uint32_t>(l.layer);
                        const float lim = li < bd.swiglu_clamp_exp.size() ? bd.swiglu_clamp_exp[li] : 0.0f;
                        if (lim > 0.0f) {
                            d.flags |= vm::SwigluClamp;
                            d.eps = lim;
                        }
                    }
                    if ((ex.formats().expert == quant::NativeFormat::VJ_Q4_DOT8 ||
                         ex.formats().expert == quant::NativeFormat::VJ_Q2_DOT8 ||
                         ex.formats().expert == quant::NativeFormat::VJ_Q3_DOT8) &&
                        !o.writes.empty() &&
                        (base_of(o.writes[0]) == "eq" || base_of(o.writes[0]) == "eaq"))
                        d.flags |= vm::Sub4Activation;
                } else if (o.op == vm::MoeRouterTopK) {
                    d.ptr0 = R(0);
                    d.ptr1 = W(0);
                    d.ptr2 = W(1);
                    if (role == vmplan::kSharedGateRole) {  // sw = sigmoid(shared gate logit): one expert, k = 1
                        d.cols = 1;
                        d.aux0 = 1;
                        d.flags = vm::SigmoidRouter;
                        d.ptr3 = 0;
                        d.eps = 1.0f;
                    }
                    if (d.cols > 512u)
                        return fail("layer " + std::to_string(l.layer) + ": " + role + " experts " +
                                    std::to_string(d.cols) + " > 512 router limit");
                } else if (o.op == vm::MoeExpertCombine) {
                    d.ptr0 = R(0);
                    d.ptr1 = o.reads.size() > 2 ? R(2) : 0;  // the shared expert's output, added by the combine
                    d.ptr2 = R(1);
                    d.ptr3 = W(0);
                    d.rows = 1;
                    d.cols = static_cast<uint32_t>(dm);
                    d.aux0 = static_cast<uint32_t>(k);
                    if (o.reads.size() > 1 && base_of(o.reads[1]) == "sw") d.aux0 = 1;  // the gated shared expert: k = 1
                } else if (o.op == vm::HcNorm) {
                    d.ptr0 = R(0);
                    d.ptr1 = gamma();
                    d.ptr2 = W(0);
                    d.ptr3 = o.writes.size() >= 3 ? W(1) : 0;
                    d.ptr4 = o.writes.size() >= 3 ? W(2) : 0;
                    d.rows = std::max(D.hc_streams, 1u);
                    d.cols = static_cast<uint32_t>(dm);
                    d.flags = o.writes.size() >= 3 ? uint32_t(vm::CanonicalQ8_1) : 0u;
                    if (!d.ptr1) return fail("layer " + std::to_string(l.layer) + ": norm weight " + role + " not bound");
                } else if (o.op == vm::HcActScale) {
                    d.ptr0 = R(0);
                    s.batch_op_meta[idx].stride_elems = static_cast<uint32_t>(bytes_of(o.reads[0]) / 4);
                    if (o.writes.size() >= 2) {
                        d.ptr1 = 0;
                        d.ptr2 = W(0);
                        d.ptr3 = W(1);
                        d.flags = vm::CanonicalQ8_1;
                    } else {
                        d.ptr1 = W(0);
                        d.ptr2 = 0;
                        d.ptr3 = 0;
                        d.flags = 0;
                    }
                    d.rows = 1;
                    d.cols = D.hc_rank;
                    d.aux0 = std::max(D.hc_streams, 1u);
                } else if (o.op == vm::HcReduce) {
                    d.ptr0 = R(0);
                    d.ptr1 = R(1);
                    if (o.writes.size() == 2) {
                        d.ptr2 = 0;
                        d.ptr3 = W(0);
                        d.ptr4 = W(1);
                        d.flags = vm::CanonicalQ8_1;
                    } else if (o.writes.size() >= 3) {
                        d.ptr2 = W(0);
                        d.ptr3 = W(1);
                        d.ptr4 = W(2);
                        d.flags = vm::CanonicalQ8_1;
                    } else {
                        d.ptr2 = W(0);
                        d.ptr3 = 0;
                        d.ptr4 = 0;
                        d.flags = 0;
                    }
                    d.rows = std::max(D.hc_streams, 1u);
                    d.cols = static_cast<uint32_t>(dm);
                } else if (o.op == vm::ReduceArgmax) {
                    vm::ArgmaxDesc ad{};
                    ad.logits = R(0);
                    ad.out_next = s.io + offsetof(IoBlock, next);
                    ad.rows = static_cast<uint32_t>(bytes_of(o.reads[0]) / 4);
                    ad.row_offset = static_cast<uint32_t>(s.head_row0);
                    ad.me = t;
                    ad.n = 1;  // each rank writes local (next, max_val in IoBlock::reserved[11]); host reduces across TP
                    ad.epoch = 1;
                    side_ptrs.push_back({idx, 0, put(&ad, sizeof ad)});
                    s.has_device_argmax = true;
                } else if (o.op == vm::HcPost) {  // $hc<out, inject, $hc: ptr2 is the RAW inject projection
                    d.ptr0 = R(2);
                    d.ptr1 = R(0);
                    d.ptr2 = R(1);
                    s.batch_op_meta[idx].stride_elems = static_cast<uint32_t>(bytes_of(o.reads[1]) / 4);
                    const std::string& ib = base_of(o.reads[1]);
                    if (ib.size() > 2 && ib.compare(ib.size() - 2, 2, "li") == 0) {
                        d.ptr2 += 4ull * D.hc_rank;  // fused down_inject
                        s.batch_op_meta[idx].sub_off_bytes = 4u * D.hc_rank;
                    }
                    d.rows = std::max(D.hc_streams, 1u);
                    d.cols = static_cast<uint32_t>(dm);
                    d.flags = 0;
                } else if (o.op == vm::PleGate || o.op == vm::PleConv) {
                    const uint32_t L = l_of(o);
                    if (L >= lst.size() || !lst[L].ple_hist || !lst[L].ple_norms)
                        return fail("layer " + std::to_string(l.layer) + ": PLE state not allocated");
                    if (o.op == vm::PleGate) {  // key, streams, value -> gated
                        d.ptr0 = R(0);
                        d.ptr1 = R(1);
                        d.ptr2 = R(2);
                        d.ptr3 = lst[L].ple_norms;
                        d.ptr4 = W(0);
                        d.rows = std::max(D.hc_streams, 1u);
                        d.cols = static_cast<uint32_t>(dm);
                    } else {  // normalized, gated, streams -> streams += gated + silu(conv)
                        d.ptr0 = R(0);
                        d.ptr1 = gamma();
                        d.ptr2 = lst[L].ple_hist;
                        d.ptr3 = R(1);
                        d.ptr4 = R(2);
                        d.rows = static_cast<uint32_t>(uint64_t(std::max(D.hc_streams, 1u)) * dm);
                        d.cols = lst[L].ple_k;
                        d.aux0 = std::max(D.engram_ngram, 1u);
                        if (!d.ptr1) return fail("layer " + std::to_string(L) + ": " + role + " not bound");
                    }
                } else if (o.op == vm::GdnConv) {  // weight, history ring, channels and width come from the state pass
                    d.ptr0 = R(0);
                    d.ptr3 = W(0);
                    s.batch_op_meta[idx].stride_elems = static_cast<uint32_t>(bytes_of(o.reads[0]) / 4);
                } else if (o.op == vm::GdnDelta) {
                    const int64_t so = side_of(idx);
                    if (so < 0) return fail("GDN delta without its side descriptor");
                    const uint32_t nv = lst[l_of(o)].nv;
                    const uint64_t conv = R(0), out = W(0);
                    const uint64_t beta = o.reads.size() > 2 ? R(2) : R(1);
                    const uint64_t alpha = o.reads.size() > 2 ? R(1) : R(1) + 4ull * nv;  // fused [beta | alpha]
                    s.batch_op_meta[idx].stride_elems = static_cast<uint32_t>(bytes_of(o.reads[1]) / 4);
                    if (o.reads.size() <= 2) s.batch_op_meta[idx].sub_off_bytes = 4u * nv;
                    std::memcpy(side.data() + so + offsetof(vm::GdnDesc, conv), &conv, 8);
                    std::memcpy(side.data() + so + offsetof(vm::GdnDesc, alpha), &alpha, 8);
                    std::memcpy(side.data() + so + offsetof(vm::GdnDesc, beta), &beta, 8);
                    std::memcpy(side.data() + so + offsetof(vm::GdnDesc, out), &out, 8);
                } else if (o.op == vm::ArTile) {
                    if (d.aux0 < ars.size()) {
                        ars[d.aux0].partial = ars[d.aux0].out = R(0);
                        // the reduced vector's own length (d_model by default; e.g. the latent-MoE combine is latent
                        // wide), from the dataflow buffer size
                        const uint64_t n = bytes_of(o.reads[0]) / 4;
                        if (n > m.d_model)  // the receive banks and flags are sized for d_model rows
                            return fail("AllReduce of " + o.reads[0] + " (" + std::to_string(n) +
                                        " values) is wider than d_model " + std::to_string(m.d_model));
                        if (n) ars[d.aux0].rows = static_cast<uint32_t>(n);
                    }
                }
                for (const auto& n : o.writes)
                    if (n == "!logits") {
                        s.logits_va = V(n);
                        s.logits_n = static_cast<uint32_t>(bytes_of(n) / 4);
                    }
            }
            if (!expert_descs.empty()) {
                const uint64_t eva = a.alloc(expert_descs.size() * sizeof(vm::VjExpertGemvDesc), kAlign, kfd::Tier::HOT);
                if (!eva) return fail("no room for the expert descriptors");
                std::vector<vm::VjExpertGemvDesc> host;
                for (size_t i = 0; i < expert_descs.size(); ++i) {
                    host.push_back(expert_descs[i].second);
                    const uint64_t dva = eva + i * sizeof(vm::VjExpertGemvDesc);
                    prog[expert_descs[i].first].ptr3 = dva;
                    s.expert_descs_host[dva] = expert_descs[i].second;
                }
                std::string ew;
                if (!be_->upload(rank, eva, host.data(), host.size() * sizeof(vm::VjExpertGemvDesc), &ew)) return fail(ew);
            }
            // Surgical L1D coherency pass: because vmflow::allocate() assigns disjoint 256-B-aligned offsets to every
            // value within the same launch, only phases that perform in-place / previously-read writes (or unannotated
            // launches) need buffer_wbinvl1 (bit 31 of GridBarrier::aux0). All other intra-launch barriers keep L1D warm.
            // VJ_VM_FORCE_FLUSH_L1=1: treat EVERY grid barrier as needing buffer_wbinvl1. Diagnostic for the case
            // where a workgroup reads a line another workgroup wrote without an invalidation between them: which
            // CU a WG lands on is a scheduling decision, so such a read is right or wrong per run, and the token
            // only flips where the top-2 gap is small.
            // Diagnostic only, default OFF: forcing the invalidation on all 941 barriers moved one process to
            // 3/4 but three cold processes gave 1/4, 3/4, 2/4 against 1/4, 2/4, 1/4 without it -- indistinguishable,
            // so it is not a fix and must not ship as a default.
            const bool force_flush_l1 = std::getenv("VJ_VM_FORCE_FLUSH_L1") != nullptr;
            std::map<std::pair<size_t, size_t>, const vmflow::OpFlow*> op_map;
            for (const auto& of : flow.ops) op_map[{of.launch, of.index}] = &of;
            for (size_t li = 0; li < plan_.launches.size() && li < range.size(); ++li) {
                const auto& l = plan_.launches[li];
                const uint32_t base = range[li].first;
                bool launch_annotated = true;
                for (size_t k = 0; k < l.ops.size(); ++k)
                    if (l.ops[k] != vm::GridBarrier && !op_map.count({li, k})) { launch_annotated = false; break; }
                if (!launch_annotated || force_flush_l1) {
                    for (size_t k = 0; k < l.ops.size(); ++k)
                        if (l.ops[k] == vm::GridBarrier) prog[base + k].aux0 |= 0x80000000u;
                    if (!launch_annotated) continue;
                }
                std::vector<std::pair<uint64_t, uint64_t>> seen_read_ranges;
                bool phase_flush = false;
                for (size_t k = 0; k < l.ops.size(); ++k) {
                    const vm::Opcode opc = l.ops[k];
                    if (opc == vm::GridBarrier) {
                        if (phase_flush) {
                            prog[base + k].aux0 |= 0x80000000u;
                            seen_read_ranges.clear();
                        }
                        phase_flush = false;
                        continue;
                    }
                    const auto* of = op_map[{li, k}];
                    // Only ops with cross-WG in-place / peer-written memory need unconditional L1D invalidation.
                    // Disjoint scratch writers (GdnConv, GdnDelta, PagedKvStore, PleConv) rely on exact range-overlap tracking.
                    if (opc == vm::ArTile || opc == vm::HcPost || opc == vm::QkNormRopeKv ||
                        opc == vm::ArResRmsQ8 || opc == vm::EngramDelta)
                        phase_flush = true;
                    for (const auto& w : of->writes) {
                        if (!w.empty() && w[0] == '$') phase_flush = true;
                        const auto it = flow.values.find(w);
                        if (it != flow.values.end()) {
                            const uint64_t wb = it->second.offset, we = wb + it->second.bytes;
                            for (const auto& [rb, re] : seen_read_ranges)
                                if (wb < re && rb < we) { phase_flush = true; break; }
                        }
                    }
                    for (const auto& r : of->reads) {
                        const auto it = flow.values.find(r);
                        if (it != flow.values.end())
                            seen_read_ranges.push_back({it->second.offset, it->second.offset + it->second.bytes});
                    }
                }
            }
        }
        const uint64_t ar_va = ars.empty() ? 0 : a.alloc(ars.size() * sizeof(vmar::ArTileDesc), kAlign, kfd::Tier::HOT);
        for (auto& d : prog)
            if (d.opcode == vm::ArTile) d.ptr0 = ar_va + uint64_t(d.aux0) * sizeof(vmar::ArTileDesc);
        uint64_t eng_va = 0;
        if (!engs.empty()) {
            eng_va = a.alloc(engs.size() * sizeof(vm::EngramDesc), kAlign, kfd::Tier::HOT);
            const uint64_t gate_va = a.alloc(engs.size() * 64ull * 4, kAlign, kfd::Tier::HOT);  // gate [hc + 1] each
            if (!eng_va || !gate_va) return fail("no room for the Engram descriptors");
            for (size_t i = 0; i < engs.size(); ++i)  // a dataflow-bound gate (core/vm_lower_hy4.hpp) keeps its value
                if (!vmplan::is_ihc_mla_family(bd) || !engs[i].gate) engs[i].gate = gate_va + i * 64ull * 4;
            for (auto& d : prog)
                if (d.flags == 0x80000000u) {
                    d.ptr0 = eng_va + uint64_t(d.aux0) * sizeof(vm::EngramDesc);
                    d.flags = 0;
                    d.aux0 = 0;
                }
            std::string ew;
            if (!be_->upload(rank, eng_va, engs.data(), engs.size() * sizeof(vm::EngramDesc), &ew)) return fail(ew);
        }
        if (!side.empty()) {
            s.side_va = a.alloc(side.size(), kAlign, kfd::Tier::HOT);
            if (!s.side_va) return fail("no room for the side descriptors");
            for (const auto& sp : side_ptrs) (sp.field ? prog[sp.op].ptr1 : prog[sp.op].ptr0) = s.side_va + sp.off;
            std::string sw;
            if (!be_->upload(rank, s.side_va, side.data(), side.size(), &sw)) return fail(sw);
        }
        // M3 peephole: fuse HcActScale(CanonicalQ8_1, ptr1==0, cols<=512) -> GridBarrier -> GemvQ8Dp4a(!ExpertIndexed)
        // into GemvQ8Dp4a(FuseHcActScaleInput) on the M=1 GPU program (eliminates 80 ops + 80 GridBarriers + 80 L1D wipes).
        // Keep s.prog_host + range untouched for prefill_chunk and verify_batch; remap s.dyn offsets for gpu_prog.
        std::vector<vm::VjVmOpDesc> gpu_prog = prog;
        std::vector<std::pair<uint32_t, uint32_t>> gpu_range = range;
        if (be_->computes() && (opt_.cache_policy & 0x40000000u)) {
            std::vector<vm::VjVmOpDesc> compacted;
            compacted.reserve(prog.size());
            std::vector<uint32_t> old_to_new(prog.size(), 0u);
            for (size_t li = 0; li < range.size(); ++li) {
                const uint32_t r0 = range[li].first, n = range[li].second;
                const uint32_t new_r0 = static_cast<uint32_t>(compacted.size());
                for (uint32_t j = 0; j < n; ++j) {
                    const uint32_t idx = r0 + j;
                    if (j + 2u < n && prog[idx].opcode == vm::HcActScale && prog[idx].ptr1 == 0ull &&
                        (prog[idx].flags & vm::CanonicalQ8_1) != 0u && prog[idx].cols > 0u && prog[idx].cols <= 512u &&
                        (prog[idx].cols & 15u) == 0u && prog[idx + 1u].opcode == vm::GridBarrier &&
                        prog[idx + 1u].ptr0 != 0ull && prog[idx + 2u].opcode == vm::GemvQ8Dp4a &&
                        (prog[idx + 2u].flags & vm::ExpertIndexed) == 0u && prog[idx + 2u].cols == prog[idx].cols &&
                        prog[idx + 2u].ptr2 == prog[idx].ptr2 && prog[idx + 2u].ptr3 == prog[idx].ptr3) {
                        vm::VjVmOpDesc fused = prog[idx + 2u];
                        fused.flags |= vm::FuseHcActScaleInput;
                        fused.ptr2 = prog[idx].ptr0;
                        fused.aux0 = prog[idx].aux0;
                        const uint32_t ni = static_cast<uint32_t>(compacted.size());
                        old_to_new[idx] = ni;
                        old_to_new[idx + 1u] = ni;
                        old_to_new[idx + 2u] = ni;
                        compacted.push_back(fused);
                        j += 2u;
                        continue;
                    }
                    old_to_new[idx] = static_cast<uint32_t>(compacted.size());
                    compacted.push_back(prog[idx]);
                }
                gpu_range[li] = {new_r0, static_cast<uint32_t>(compacted.size()) - new_r0};
            }
            if (compacted.size() < prog.size()) {
                for (auto& dy : dyn) {
                    if (dy.side == 0) {
                        const uint32_t old_op = dy.off / sizeof(vm::VjVmOpDesc);
                        const uint32_t field_off = dy.off % sizeof(vm::VjVmOpDesc);
                        if (old_op < old_to_new.size())
                            dy.off = old_to_new[old_op] * static_cast<uint32_t>(sizeof(vm::VjVmOpDesc)) + field_off;
                    }
                }
                gpu_prog = std::move(compacted);
            }
        }
        s.side_host = side;
        s.dyn = dyn;
        s.programs = a.alloc(gpu_prog.size() * sizeof(vm::VjVmOpDesc), kAlign, kfd::Tier::HOT);
        s.kernargs = a.alloc(gpu_range.size() * kKernargBytes, kAlign, kfd::Tier::HOT);
        if (!s.programs || !s.kernargs || (!ars.empty() && !ar_va)) return fail("no room for the token programs");
        std::vector<uint8_t> ka(gpu_range.size() * kKernargBytes, 0);
        std::string uw;
        for (size_t i = 0; i < gpu_range.size(); ++i) {
            const uint64_t pva = s.programs + uint64_t(gpu_range[i].first) * sizeof(vm::VjVmOpDesc);
            const uint64_t st = s.io + offsetof(IoBlock, status);
            std::memcpy(&ka[i * kKernargBytes], &pva, 8);
            std::memcpy(&ka[i * kKernargBytes + 8], &gpu_range[i].second, 4);
            std::memcpy(&ka[i * kKernargBytes + 12], &opt_.cache_policy, 4);
            std::memcpy(&ka[i * kKernargBytes + 16], &st, 8);
            uint64_t ko = 0;
            std::string kn = vmplan::kernel_name(plan_.launches[i].kernel);
            if (plan_.launches[i].kernel == vmplan::Kernel::MoeIq) {  // vj_vm_moe_iq_<ggml type of the bound tensor>
                uint32_t ty = 0;
                for (const auto& sp : side_ptrs)
                    if (sp.op == range[i].first && sp.field == 0)
                        std::memcpy(&ty, side.data() + sp.off + offsetof(vm::IqGemvDesc, type), 4);
                vmmath::IqDims dims{};
                if (!vmmath::iq_dims(ty, dims)) ty = 18;  // no slice on this rank: any variant returns at rows == 0
                kn += "_" + std::to_string(ty);
            }
            if (!be_->kernel(rank, kn, &ko, &uw)) return fail("kernel " + kn + ": " + uw);
            s.launches.push_back({ko, s.kernargs + i * kKernargBytes, opt_.workgroups * 256u, 256, 0});
        }
        s.kernarg_host = ka;
        s.prog_host = prog;
        s.gpu_prog_host = std::move(gpu_prog);
        s.bound_gemvs = bound_gemvs;
        if (!be_->upload(rank, s.programs, s.gpu_prog_host.data(), s.gpu_prog_host.size() * sizeof(vm::VjVmOpDesc), &uw) ||
            !be_->upload(rank, s.kernargs, ka.data(), ka.size(), &uw) ||
            (!ars.empty() && !be_->upload(rank, ar_va, ars.data(), ars.size() * sizeof(vmar::ArTileDesc), &uw)))
            return fail(uw);
        s.ar_host = ars;
        s.ar_va = ar_va;
        if (be_->computes()) {
            // Optional M>1 batched kernels from vj_vm_gemm.hsaco (resolved when loaded; silent if CPU backend).
            auto try_k = [&](const char* nm, uint64_t* dst) {
                uint64_t ko = 0;
                if (be_->kernel(rank, nm, &ko, nullptr)) *dst = ko;
            };
            try_k("vj_vm_gemm_q8_kernel", &s.batch_k.gemm_q8);
            try_k("vj_vm_gemm_q8_lds_kernel", &s.batch_k.gemm_q8_lds);
            try_k("vj_vm_gemm_q4_kernel", &s.batch_k.gemm_q4);
            try_k("vj_vm_gemm_w4a8_kernel", &s.batch_k.gemm_w4a8);
            try_k("vj_vm_gemm_w4a8_lds_kernel", &s.batch_k.gemm_w4a8_lds);
            try_k("vj_vm_gemm_f32_kernel", &s.batch_k.gemm_f32);
            try_k("vj_vm_evict_moe_q4_kernel", &s.batch_k.evict_moe_q4);
            try_k("vj_vm_evict_moe_q8_kernel", &s.batch_k.evict_moe_q8);
            try_k("vj_vm_quant_batch_kernel", &s.batch_k.quant_batch);
            try_k("vj_vm_batch_rms_q8_kernel", &s.batch_k.batch_rms_q8);
            try_k("vj_vm_batch_gdn_kernel", &s.batch_k.batch_gdn);
            try_k("vj_vm_batch_fa2_kernel", &s.batch_k.batch_fa2);
            try_k("vj_vm_batch_ar_res_rms_q8_kernel", &s.batch_k.ar_res_rms_q8);
            try_k("vj_vm_batch_qk_rope_kernel", &s.batch_k.qk_rope);
            try_k("vj_vm_batch_kv_store_kernel", &s.batch_k.kv_store);
            try_k("vj_vm_batch_router_topk_kernel", &s.batch_k.router_topk);
            try_k("vj_vm_batch_moe_q8_kernel", &s.batch_k.moe_q8);
            try_k("vj_vm_batch_moe_q4_kernel", &s.batch_k.moe_q4);
            try_k("vj_vm_grouped_moe_q8_lds_kernel", &s.batch_k.grouped_moe_q8_lds);
            try_k("vj_vm_grouped_moe_q4_lds_kernel", &s.batch_k.grouped_moe_q4_lds);
            try_k("vj_vm_batch_act_mul_q8_kernel", &s.batch_k.act_mul_q8);
            try_k("vj_vm_batch_moe_combine_kernel", &s.batch_k.moe_combine);
            try_k("vj_vm_batch_hc_ops_kernel", &s.batch_k.hc_ops);
            try_k("vj_vm_batch_ar_kernel", &s.batch_k.batch_ar);
            try_k("vj_vm_batch_argmax_kernel", &s.batch_k.batch_argmax);
            try_k("vj_vm_batch_ple_gate_kernel", &s.batch_k.ple_gate);
            try_k("vj_vm_batch_ple_conv_kernel", &s.batch_k.ple_conv);
            try_k("vj_vm_mtp_fuse_kernel", &s.batch_k.mtp_fuse);
            try_k("kfd_memcpy_u32", &s.batch_k.memcpy_u32);
            try_k("vj_vm_verify_gdn_block", &s.verify_k.gdn_block);
            try_k("vj_vm_verify_attn_block", &s.verify_k.attn_block);
            try_k("vj_vm_verify_ffn_block", &s.verify_k.ffn_block);
            try_k("vj_vm_ple_straight", &s.straight_k.ple);
            try_k("vj_vm_gdn_straight", &s.straight_k.gdn);
            try_k("vj_vm_gqa_straight", &s.straight_k.gqa);
            try_k("vj_vm_moe_straight", &s.straight_k.moe);
            try_k("vj_vm_moe_tp_straight", &s.straight_k.moe_tp);
            try_k("vj_vm_head_straight", &s.straight_k.head);
            // Eq3 GDN tree pair from vj_vm_spec_ops.hsaco. Resolved unconditionally (a missing code object just
            // leaves them 0, which is what the dispatch arm tests) so the launch decision never depends on the
            // order the optional modules happened to load in.
            try_k("vj_gdn_tree_norm_kernel", &s.batch_k.gdn_tree_norm);
            try_k("vj_gdn_tree_conv_kernel", &s.batch_k.gdn_tree_conv);
            try_k("vj_gdn_tree_verify_kernel", &s.batch_k.gdn_tree_verify);
            try_k("vj_gdn_tree_commit_kernel", &s.batch_k.gdn_tree_commit);
            try_k("vj_prefill_w4a8_64x128_kernel", &s.batch_k.prefill_w4a8);
            try_k("vj_prefill_seq_fa2", &s.batch_k.prefill_seq_fa2);
            try_k("vj_prefill_seq_gdn", &s.batch_k.prefill_seq_gdn);
            try_k("vj_prefill_seq_gdn_normq", &s.batch_k.prefill_seq_gdn_normq);
            // Eq3 GDN tree plans (VEGAJET_EQ3_GDN_TREE=1): publish the per-layer parent array, descriptor and launch plan
            // so the dispatch arm below has real device pointers. Publishing is not launching -- `launchable` is
            // derived from the plan's own completeness, and this increment cannot complete it (see below).
            if (eq3_gdn_ && s.batch_eligible) {
                const auto bva_setup = [&](uint64_t va, uint32_t sub_off = 0) -> uint64_t {
                    if (!va || va < s.values || va >= s.values + s.values_bytes) return va;
                    const uint64_t base = va - sub_off;
                    return s.batch_values + (base - s.values) * s.batch_M + sub_off;
                };
                for (size_t oi = 0; oi < s.prog_host.size(); ++oi) {
                    const auto& op = s.prog_host[oi];
                    if (op.opcode != vm::GdnDelta) continue;
                    vm::GdnDesc gd{};
                    const uint64_t soff = op.ptr0 - s.side_va;
                    if (soff + sizeof gd > s.side_host.size()) continue;  // side plane is host-mirrored
                    std::memcpy(&gd, s.side_host.data() + soff, sizeof gd);
                    const LayerState* ls = nullptr;
                    for (const auto& l : lst)
                        if (l.tree_plan && l.gstate == gd.state) { ls = &l; break; }
                    if (!ls) continue;
                    const auto& bm = s.batch_op_meta[oi];
                    const uint32_t ab_stride = bm.stride_elems ? bm.stride_elems : gd.nv;
                    const bool ab_ok = (ab_stride == gd.nv || ab_stride == 2u * gd.nv);
                    vm::GdnDesc tgd = gd;
                    tgd.conv = bva_setup(gd.conv);
                    tgd.alpha = bva_setup(gd.alpha, bm.sub_off_bytes);
                    tgd.beta = bva_setup(gd.beta);
                    tgd.out = bva_setup(gd.out);
                    vm::VjVmTreeDesc td{};
                    td.tree_pa_ptr = ls->tree_pa;
                    td.gdn_tape_ptr = ls->tree_tape;
                    td.batch_tokens = kEq3TreeNodes;
                    td.split_k_parts = 1;
                    td.row_global_offset = 0;
                    td.commit_node_a = 0;
                    td.commit_mode = 0;  // Mode B (chronological chain replay)
                    td.reserved = 0;
                    vmspec::VjGdnTreePlan plan{};
                    plan.gdn = ls->tree_gdn_desc;
                    plan.tree = ls->tree_desc;
                    plan.ring_in = ls->conv;
                    plan.conv_dim = ls->ch;
                    plan.conv_k = D.conv_kernel;
                    plan.conv_tree = ls->tree_conv;
                    plan.rec_out = tgd.out ? tgd.out : ls->tree_rec;
                    plan.stride_in = ls->ch;
                    plan.ring_out = 0;
                    plan.node_bias = -1;  // node m is candidate token m-1
                    plan.flags = (ab_stride == 2u * gd.nv) ? vmspec::kPlanFlagFusedBa : 0u;
                    plan.rec_scale = gd.dv ? (1.0f / std::sqrt(static_cast<float>(gd.dv))) : 1.0f;
                    s.eq3_tree[gd.state].plan_va = ls->tree_plan;
                    s.eq3_tree[gd.state].desc_va = ls->tree_desc;
                    s.eq3_tree[gd.state].tape_va = ls->tree_tape;
                    s.eq3_tree[gd.state].pa_va = ls->tree_pa;
                    s.eq3_tree[gd.state].launchable = ab_ok && ls->tree_gdn_desc && ls->tree_conv && ls->tree_tape &&
                                                      ls->tree_pa && ls->tree_desc && tgd.conv && tgd.alpha &&
                                                      tgd.beta && tgd.out && gd.state;
                    // Sequential draft chain: node 1 attaches to S_0 (pa[1]=0), node m to node m-1 (pa[m]=m-1).
                    int32_t pa_chain[kEq3TreeNodes + 1u] = {};
                    for (uint32_t m = 1; m <= kEq3TreeNodes; ++m) pa_chain[m] = static_cast<int32_t>(m - 1u);
                    std::string tw;
                    if (!be_->upload(rank, ls->tree_pa, pa_chain, sizeof pa_chain, &tw) ||
                        !be_->upload(rank, ls->tree_gdn_desc, &tgd, sizeof tgd, &tw) ||
                        !be_->upload(rank, ls->tree_desc, &td, sizeof td, &tw) ||
                        !be_->upload(rank, ls->tree_plan, &plan, sizeof plan, &tw))
                        return fail("layer state: eq3 gdn tree: " + tw);
                }
            }
            // Determine body op range (exclude final head launch where layer < 0) and batch eligibility.
            uint32_t body_end = static_cast<uint32_t>(s.prog_host.size());
            if (!plan_.launches.empty() && plan_.launches.back().layer < 0 && range.size() == plan_.launches.size())
                body_end = range.back().first;
            s.body_op_end = {body_end};
            bool elig = s.batch_k.ready() && s.values && s.values_bytes && !eng_.on && body_end > 0;
            for (uint32_t i = 0; elig && i < body_end; ++i) {
                const uint32_t opc = s.prog_host[i].opcode;
                const bool ok_op = (opc == vm::GridBarrier || opc == vm::ArResRmsQ8 || opc == vm::GemvQ8Dp4a ||
                                    opc == vm::GemvQ4Dot8 || opc == vm::GemvQ4A8 || opc == vm::GemvF32 ||
                                    opc == vm::QuantizeF32 || opc == vm::RmsF32 || opc == vm::QkNormRopeKv ||
                                    opc == vm::PagedKvStore || opc == vm::FlashDecodeGqa || opc == vm::MoeRouterTopK ||
                                    opc == vm::ActMulQ8 || opc == vm::MoeExpertCombine || opc == vm::ArTile ||
                                    opc == vm::HcNorm || opc == vm::HcActScale || opc == vm::HcReduce ||
                                    opc == vm::HcPost || opc == vm::GatedNorm || opc == vm::GdnConv ||
                                    opc == vm::GdnDelta || opc == vm::PleGate || opc == vm::PleConv);
                if (!ok_op) elig = false;
                if (opc == vm::HcNorm && (s.prog_host[i].flags & vm::HcFlat)) elig = false;
                if ((opc == vm::HcReduce || opc == vm::HcPost) && (s.prog_host[i].flags & vm::HcIndependent)) elig = false;
                if (opc == vm::PagedKvStore && (s.prog_host[i].flags & vm::F32Cache)) elig = false;
            }
            if (elig) {
                uint32_t bm = 0;
                const uint64_t ar_wire_b = (opt_.cache_policy & 0x40000000u) ? 2ull : 4ull;
                for (uint32_t cand : {512u, 256u, 128u, 64u, 32u, 16u}) {
                    const bool ar_fits = (tp <= 1 || s.rx_bytes == 0 ||
                                          uint64_t(cand) * m.d_model * 2ull * tp * ar_wire_b <= s.rx_bytes);
                    if (ar_fits && uint64_t(cand) * s.values_bytes <= 2560ull * 1024ull * 1024ull) { bm = cand; break; }
                }
                if (bm > 0) {
                    const uint64_t bva = a.alloc(uint64_t(bm) * s.values_bytes, kAlign, kfd::Tier::COLD);
                    const uint64_t bar = s.ar_host.empty()
                                             ? 0
                                             : a.alloc(s.ar_host.size() * sizeof(vmar::ArTileDesc), kAlign, kfd::Tier::HOT);
                    const uint64_t btok = a.alloc(uint64_t(bm) * 8ull, kAlign, kfd::Tier::HOT);
                    if (bva && btok && (s.ar_host.empty() || bar)) {
                        s.batch_values = bva;
                        s.batch_M = bm;
                        s.batch_ar_va = bar;
                        s.batch_toks_va = btok;
                        s.batch_eligible = true;
                        // Allocate on-GPU HBM2 LumoTree snapshot buffers for recurrent regions (0 B PCIe bounce).
                        // Allocate kMaxVerifySnap contiguous slots per region so step_batch(M<=12) saves post-m states
                        // directly and restores slot `acc` in ~0.1 ms with ZERO second replay pass.
                        if (s.batch_k.memcpy_u32 && !s.recurrent_regions.empty()) {
                            s.recurrent_snap_vas.reserve(s.recurrent_regions.size());
                            bool snap_ok = true;
                            for (const auto& [rva, rbytes] : s.recurrent_regions) {
                                const uint64_t sva = a.alloc(rbytes * RankState::kMaxVerifySnap, kAlign, kfd::Tier::COLD);
                                if (!sva) { snap_ok = false; break; }
                                s.recurrent_snap_vas.push_back(sva);
                                s.recurrent_snap_map[rva] = {sva, rbytes};
                            }
                            if (!snap_ok) {
                                s.recurrent_snap_vas.clear();
                                s.recurrent_snap_map.clear();
                            }
                        }
                        // Build persistent 81-dispatch verify program for M = 2..12 (vj_vm_verify.hsaco).
                        if (s.verify_k.ready() && s.has_device_argmax && range.size() == plan_.launches.size() &&
                            !s.prog_host.empty()) {
                            bool v_ok = true;
                            for (size_t li = 0; li < plan_.launches.size(); ++li) {
                                const auto k = plan_.launches[li].kernel;
                                if (k != vmplan::Kernel::Gdn && k != vmplan::Kernel::Attn &&
                                    k != vmplan::Kernel::Ffn) {
                                    v_ok = false;
                                    break;
                                }
                            }
                            if (v_ok) {
                                const auto bva_of_setup = [&](uint64_t va, uint32_t sub_off = 0) -> uint64_t {
                                    if (!va || va < s.values || va >= s.values + s.values_bytes) return va;
                                    const uint64_t base = va - sub_off;
                                    return s.batch_values + (base - s.values) * s.batch_M + sub_off;
                                };
                                const auto snap_of_setup = [&](uint64_t live_va) -> uint64_t {
                                    const auto it = s.recurrent_snap_map.find(live_va);
                                    return it == s.recurrent_snap_map.end() ? 0ull : it->second.first;
                                };
                                std::vector<vm::VjVmOpDesc> vprog = s.prog_host;
                                std::vector<uint8_t> vside = s.side_host;
                                std::vector<RankState::VerifyOpMeta> vmeta(vprog.size());
                                struct SidePatch { size_t op; uint8_t field; uint64_t off; };
                                std::vector<SidePatch> vpatches;
                                for (size_t i = 0; i < vprog.size(); ++i) {
                                    auto& op = vprog[i];
                                    const auto& bm = s.batch_op_meta[i];
                                    vmeta[i].stride_elems = bm.stride_elems;
                                    if (op.opcode == vm::ArTile) {
                                        op.ptr0 = s.batch_ar_va + (op.ptr0 - s.ar_va);
                                    } else if (op.opcode == vm::ArResRmsQ8) {
                                        op.ptr0 = bva_of_setup(op.ptr0);
                                        op.ptr1 = bva_of_setup(op.ptr1);
                                        op.ptr3 = bva_of_setup(op.ptr3);
                                        op.ptr4 = bva_of_setup(op.ptr4);
                                    } else if (op.opcode == vm::RmsF32 || op.opcode == vm::HcNorm) {
                                        op.ptr0 = bva_of_setup(op.ptr0);
                                        op.ptr2 = bva_of_setup(op.ptr2);
                                        op.ptr3 = bva_of_setup(op.ptr3);
                                        op.ptr4 = bva_of_setup(op.ptr4);
                                    } else if (op.opcode == vm::QuantizeF32 || op.opcode == vm::HcActScale ||
                                               op.opcode == vm::ActMulQ8 || op.opcode == vm::MoeExpertCombine) {
                                        op.ptr0 = bva_of_setup(op.ptr0);
                                        op.ptr1 = bva_of_setup(op.ptr1);
                                        op.ptr2 = bva_of_setup(op.ptr2);
                                        op.ptr3 = bva_of_setup(op.ptr3);
                                    } else if (op.opcode == vm::HcReduce) {
                                        op.ptr0 = bva_of_setup(op.ptr0);
                                        op.ptr1 = bva_of_setup(op.ptr1);
                                        op.ptr2 = bva_of_setup(op.ptr2);
                                        op.ptr3 = bva_of_setup(op.ptr3);
                                        op.ptr4 = bva_of_setup(op.ptr4);
                                    } else if (op.opcode == vm::HcPost) {
                                        op.ptr0 = bva_of_setup(op.ptr0);
                                        op.ptr1 = bva_of_setup(op.ptr1);
                                        op.ptr2 = bva_of_setup(op.ptr2, bm.sub_off_bytes);
                                    } else if (op.opcode == vm::GatedNorm) {
                                        op.ptr0 = bva_of_setup(op.ptr0);
                                        op.ptr2 = bva_of_setup(op.ptr2, bm.sub_off_bytes);
                                        op.ptr3 = bva_of_setup(op.ptr3);
                                        op.ptr4 = bva_of_setup(op.ptr4);
                                    } else if (op.opcode == vm::GdnConv) {
                                        op.ptr0 = bva_of_setup(op.ptr0);
                                        op.ptr3 = bva_of_setup(op.ptr3);
                                        vmeta[i].snap_va = snap_of_setup(op.ptr2);
                                    } else if (op.opcode == vm::GdnDelta) {
                                        const uint64_t off = op.ptr0 - s.side_va;
                                        vm::GdnDesc gd{};
                                        std::memcpy(&gd, vside.data() + off, sizeof gd);
                                        vmeta[i].snap_va = snap_of_setup(gd.state);
                                        gd.conv = bva_of_setup(gd.conv);
                                        gd.alpha = bva_of_setup(gd.alpha, bm.sub_off_bytes);
                                        gd.beta = bva_of_setup(gd.beta);
                                        gd.out = bva_of_setup(gd.out);
                                        std::memcpy(vside.data() + off, &gd, sizeof gd);
                                        vpatches.push_back({i, 0, off});
                                    } else if (op.opcode == vm::PleGate) {
                                        op.ptr0 = bva_of_setup(op.ptr0);
                                        op.ptr1 = bva_of_setup(op.ptr1);
                                        op.ptr2 = bva_of_setup(op.ptr2);
                                        op.ptr4 = bva_of_setup(op.ptr4);
                                    } else if (op.opcode == vm::PleConv) {
                                        op.ptr0 = bva_of_setup(op.ptr0);
                                        op.ptr3 = bva_of_setup(op.ptr3);
                                        op.ptr4 = bva_of_setup(op.ptr4);
                                        vmeta[i].snap_va = snap_of_setup(op.ptr2);
                                    } else if (op.opcode == vm::QkNormRopeKv) {
                                        op.ptr0 = bva_of_setup(op.ptr0);
                                    } else if (op.opcode == vm::PagedKvStore) {
                                        const uint64_t off = op.ptr0 - s.side_va;
                                        vm::KvStoreDesc kd{};
                                        std::memcpy(&kd, vside.data() + off, sizeof kd);
                                        kd.k = bva_of_setup(kd.k);
                                        kd.v = bva_of_setup(kd.v);
                                        std::memcpy(vside.data() + off, &kd, sizeof kd);
                                        vpatches.push_back({i, 0, off});
                                    } else if (op.opcode == vm::FlashDecodeGqa) {
                                        const uint64_t off = op.ptr0 - s.side_va;
                                        vm::VjVmFlashDesc fd{};
                                        std::memcpy(&fd, vside.data() + off, sizeof fd);
                                        fd.q = bva_of_setup(fd.q);
                                        fd.out = bva_of_setup(fd.out);
                                        std::memcpy(vside.data() + off, &fd, sizeof fd);
                                        vpatches.push_back({i, 0, off});
                                    } else if (op.opcode == vm::GemvQ8Dp4a || op.opcode == vm::GemvQ4Dot8 ||
                                               op.opcode == vm::GemvQ4A8) {
                                        op.ptr2 = bva_of_setup(op.ptr2);
                                        op.ptr4 = bva_of_setup(op.ptr4);
                                        if (op.flags & vm::ExpertIndexed) {
                                            auto it = s.expert_descs_host.find(op.ptr3);
                                            if (it == s.expert_descs_host.end()) { v_ok = false; break; }
                                            vm::VjExpertGemvDesc ed = it->second;
                                            ed.ids = bva_of_setup(ed.ids);
                                            ed.x_scales = bva_of_setup(ed.x_scales);
                                            const uint64_t eoff = (vside.size() + 15u) & ~uint64_t(15u);
                                            vside.resize(eoff + sizeof ed, 0);
                                            std::memcpy(vside.data() + eoff, &ed, sizeof ed);
                                            vpatches.push_back({i, 3, eoff});
                                        } else {
                                            op.ptr3 = bva_of_setup(op.ptr3);
                                        }
                                    } else if (op.opcode == vm::GemvF32) {
                                        op.ptr1 = bva_of_setup(op.ptr1);
                                        op.ptr2 = bva_of_setup(op.ptr2);
                                    } else if (op.opcode == vm::MoeRouterTopK || op.opcode == vm::ResidualAddF32 ||
                                               op.opcode == vm::ActMulF32) {
                                        op.ptr0 = bva_of_setup(op.ptr0);
                                        op.ptr1 = bva_of_setup(op.ptr1);
                                        op.ptr2 = bva_of_setup(op.ptr2);
                                    } else if (op.opcode == vm::ReduceArgmax) {
                                        const uint64_t off = op.ptr0 - s.side_va;
                                        vm::ArgmaxDesc ad{};
                                        std::memcpy(&ad, vside.data() + off, sizeof ad);
                                        ad.logits = bva_of_setup(ad.logits);
                                        ad.out_next = s.batch_toks_va;
                                        std::memcpy(vside.data() + off, &ad, sizeof ad);
                                        vpatches.push_back({i, 0, off});
                                    }
                                }
                                const uint64_t vp_bytes = vprog.size() * sizeof(vm::VjVmOpDesc);
                                const uint64_t vs_bytes = vside.size();
                                const uint64_t vm_bytes = vmeta.size() * sizeof(RankState::VerifyOpMeta);
                                const uint64_t vp_va = v_ok ? a.alloc(vp_bytes, kAlign, kfd::Tier::HOT) : 0ull;
                                const uint64_t vs_va = (v_ok && vs_bytes) ? a.alloc(vs_bytes, kAlign, kfd::Tier::HOT) : 0ull;
                                const uint64_t vm_va = v_ok ? a.alloc(vm_bytes, kAlign, kfd::Tier::HOT) : 0ull;
                                if (v_ok && vp_va && vm_va && (!vs_bytes || vs_va)) {
                                    for (const auto& sp : vpatches) {
                                        if (sp.field == 0) vprog[sp.op].ptr0 = vs_va + sp.off;
                                        else if (sp.field == 3) vprog[sp.op].ptr3 = vs_va + sp.off;
                                    }
                                    if (be_->upload(rank, vp_va, vprog.data(), vp_bytes, why) &&
                                        be_->upload(rank, vm_va, vmeta.data(), vm_bytes, why) &&
                                        (!vs_bytes || be_->upload(rank, vs_va, vside.data(), vs_bytes, why))) {
                                        s.verify_prog_va = vp_va;
                                        s.verify_side_va = vs_va;
                                        s.verify_meta_va = vm_va;
                                        s.verify_dispatches.clear();
                                        s.verify_dispatches.reserve(plan_.launches.size());
                                        for (size_t li = 0; li < plan_.launches.size(); ++li) {
                                            const auto k = plan_.launches[li].kernel;
                                            BatchDispatch bd{};
                                            bd.kernel_object = (k == vmplan::Kernel::Gdn)    ? s.verify_k.gdn_block
                                                               : (k == vmplan::Kernel::Attn) ? s.verify_k.attn_block
                                                                                             : s.verify_k.ffn_block;
                                            bd.grid_x = opt_.workgroups * 256u;
                                            bd.barrier = true;
                                            const uint32_t op0 = range[li].first;
                                            const uint32_t nops = range[li].second;
                                            const uint64_t p_va = vp_va + uint64_t(op0) * sizeof(vm::VjVmOpDesc);
                                            const uint64_t m_va = vm_va + uint64_t(op0) * sizeof(RankState::VerifyOpMeta);
                                            const uint32_t zero = 0u;
                                            const uint64_t st_va = s.io + offsetof(IoBlock, status);
                                            std::memcpy(bd.kernarg + 0, &p_va, 8);
                                            std::memcpy(bd.kernarg + 8, &m_va, 8);
                                            std::memcpy(bd.kernarg + 16, &nops, 4);
                                            std::memcpy(bd.kernarg + 20, &zero, 4);  // M
                                            std::memcpy(bd.kernarg + 24, &zero, 4);  // pos0
                                            std::memcpy(bd.kernarg + 28, &zero, 4);  // cfg
                                            std::memcpy(bd.kernarg + 32, &st_va, 8);
                                            bd.kernarg_bytes = 40;
                                            s.verify_dispatches.push_back(bd);
                                        }
                                        s.verify_eligible = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Straight-line persistent M=1 super-kernels (vj_vm_straight.hsaco):
            // Dynamically lower matching GDN, GQA, and MoE launches from s.prog_host into flat POD descriptors,
            // eliminating the bytecode switch(op) loop, mid-block L1D wipes, and intermediate HBM2 buffers.
            if (s.straight_k.ready() && !std::getenv("VJ_VM_NO_STRAIGHT") &&
                range.size() == plan_.launches.size() && s.launches.size() == plan_.launches.size() &&
                !s.prog_host.empty()) {
                const uint64_t sbar_bytes = std::max<uint64_t>(uint64_t(plan_.launches.size()) * 10ull * kBarrierSlotBytes, kAlign);
                const uint64_t sbar_va = a.alloc(sbar_bytes, kAlign, kfd::Tier::HOT);
                if (sbar_va) s.seq_regions.push_back({sbar_va, sbar_bytes});
                // 24576 B = three non-overlapping 8 KiB scratch slices for one MoE launch: the Sub4 activation
                // (efq), its per-block scales (efs) and the FFN output (fo).
                const uint64_t moe_tmp_va = a.alloc(24576ull, kAlign, kfd::Tier::HOT);
                if (moe_tmp_va) s.seq_regions.push_back({moe_tmp_va, 24576ull});
                const uint64_t hc_ss_va = a.alloc(256ull, kAlign, kfd::Tier::HOT);
                if (hc_ss_va) s.seq_regions.push_back({hc_ss_va, 256ull});
                bool prev_wrote_hc_ss = false;
                std::vector<uint8_t> dblob;
                dblob.reserve(plan_.launches.size() * 384);
                struct PendingLaunch {
                    bool is_straight = false;
                    uint64_t kobj = 0;
                    uint64_t desc_off = 0;
                    size_t orig_li = 0;
                };
                std::vector<PendingLaunch> pending;
                pending.reserve(plan_.launches.size() + 4);
                std::vector<uint64_t> pos_offs;
                uint32_t matched = 0, attn_total = 0, attn_matched = 0, ar_matched = 0;
                const bool subprof = (std::getenv("VJ_VM_SUBPROF") != nullptr && s.batch_toks_va != 0);
                bool prof_gdn_set = false, prof_gqa_set = false, prof_moe_set = false;
                const auto ar_index_of = [&](uint64_t ar_va, bool* valid) -> uint32_t {
                    if (!ar_va) return 0u;
                    if (!s.ar_va || ar_va < s.ar_va) { if (valid) *valid = false; return 0u; }
                    const uint64_t diff = ar_va - s.ar_va;
                    if ((diff % sizeof(vmar::ArTileDesc)) != 0 ||
                        (diff / sizeof(vmar::ArTileDesc)) >= s.ar_host.size()) {
                        if (valid) *valid = false;
                        return 0u;
                    }
                    return static_cast<uint32_t>(diff / sizeof(vmar::ArTileDesc));
                };
                const auto append_desc = [&](const void* ptr, size_t sz) -> uint64_t {
                    while (dblob.size() % 16 != 0) dblob.push_back(0);
                    const uint64_t off = dblob.size();
                    dblob.resize(off + sz);
                    std::memcpy(dblob.data() + off, ptr, sz);
                    return off;
                };
                const auto parse_hc = [&](const std::vector<vm::VjVmOpDesc>& ops, size_t& idx,
                                          vm::HcSiteDesc& out, uint64_t* hc_buf, float* eps_out,
                                          uint64_t* red_f32, uint64_t* red_q8, uint64_t* red_sc) -> bool {
                    if (idx + 4 >= ops.size()) return false;
                    const auto& n0 = ops[idx];
                    const auto& g1 = ops[idx + 1];
                    const auto& a2 = ops[idx + 2];
                    const auto& g3 = ops[idx + 3];
                    const auto& r4 = ops[idx + 4];
                    if (n0.opcode != vm::HcNorm || (n0.flags & vm::HcFlat) ||
                        g1.opcode != vm::GemvQ8Dp4a || a2.opcode != vm::HcActScale ||
                        g3.opcode != vm::GemvQ8Dp4a || r4.opcode != vm::HcReduce ||
                        (r4.flags & vm::HcIndependent))
                        return false;
                    if (hc_buf) *hc_buf = n0.ptr0;
                    if (eps_out) *eps_out = n0.eps;
                    out.norm_w = n0.ptr1;
                    out.xn = n0.ptr2;
                    out.xq = n0.ptr3;
                    out.xd = n0.ptr4;
                    out.down_w = g1.ptr0;
                    out.down_s = g1.ptr1;
                    out.li = g1.ptr4;
                    out.up_w = g3.ptr0;
                    out.up_s = g3.ptr1;
                    out.hc = n0.rows;
                    out.d = n0.cols;
                    out.hc_rank = g1.rows > n0.rows ? (g1.rows - n0.rows) : 0u;
                    if (out.hc == 0 || out.hc > 4u || out.hc_rank == 0 || out.hc_rank > 512u || (out.hc_rank & 31u) != 0u)
                        return false;
                    if (red_f32) *red_f32 = r4.ptr2;
                    if (red_q8) *red_q8 = r4.ptr3;
                    if (red_sc) *red_sc = r4.ptr4;
                    idx += 5;
                    return true;
                };
                for (size_t li = 0; sbar_va && li < plan_.launches.size(); ++li) {
                    const uint32_t op0 = range[li].first, nops = range[li].second;
                    std::vector<vm::VjVmOpDesc> ops;
                    ops.reserve(nops);
                    for (uint32_t j = 0; j < nops; ++j) {
                        if (s.prog_host[op0 + j].opcode != vm::GridBarrier) ops.push_back(s.prog_host[op0 + j]);
                    }
                    const auto k = plan_.launches[li].kernel;
                    const uint64_t bar_base = sbar_va + uint64_t(li) * 10ull * kBarrierSlotBytes;
                    bool ok_match = false;
                    if (k == vmplan::Kernel::Gdn) {
                        vm::GdnStraightDesc gd{};
                        gd.bar_base = bar_base;
                        size_t idx = 0;
                        if (ops.size() >= 6 && ops[0].opcode == vm::QuantizeF32 &&
                            ops[1].opcode == vm::GemvQ8Dp4a && ops[2].opcode == vm::GemvQ8Dp4a &&
                            ops[3].opcode == vm::PleGate && ops[4].opcode == vm::HcNorm &&
                            ops[5].opcode == vm::PleConv) {
                            gd.has_ple = 1;
                            gd.pe_in = ops[0].ptr0;
                            gd.pe_q = ops[0].ptr1;
                            gd.pe_s = ops[0].ptr2;
                            gd.pe_dim = ops[0].cols;
                            gd.ple_kw = ops[1].ptr0;
                            gd.ple_ks = ops[1].ptr1;
                            gd.ple_pk = ops[1].ptr4;
                            gd.ple_vw = ops[2].ptr0;
                            gd.ple_vs = ops[2].ptr1;
                            gd.ple_pv = ops[2].ptr4;
                            gd.ple_nw = ops[3].ptr3;
                            gd.ple_pg = ops[3].ptr4;
                            gd.ple_cnw = ops[4].ptr1;
                            gd.ple_pn = ops[4].ptr2;
                            gd.ple_cw = ops[5].ptr1;
                            gd.ple_hist = ops[5].ptr2;
                            gd.ple_k = ops[5].cols;
                            gd.ple_dil = ops[5].aux0;
                            idx = 6;
                        }
                        uint64_t hc_buf = 0, dummy_f32 = 0;
                        if (parse_hc(ops, idx, gd.hc_attn, &hc_buf, &gd.eps, &dummy_f32, &gd.acq, &gd.acs) &&
                            idx + 5 < ops.size() &&
                            ops[idx].opcode == vm::GemvQ8Dp4a && ops[idx + 1].opcode == vm::GemvQ8Dp4a &&
                            ops[idx + 2].opcode == vm::GdnConv && ops[idx + 3].opcode == vm::GdnDelta &&
                            ops[idx + 4].opcode == vm::GatedNorm && ops[idx + 5].opcode == vm::GemvQ8Dp4a) {
                            gd.hc_buf = hc_buf;
                            gd.qkvz_w = ops[idx].ptr0; gd.qkvz_s = ops[idx].ptr1;
                            gd.qkvz_out = ops[idx].ptr4; gd.qkvz_rows = ops[idx].rows;
                            gd.ba_w = ops[idx + 1].ptr0; gd.ba_s = ops[idx + 1].ptr1;
                            gd.ba_out = ops[idx + 1].ptr4; gd.ba_rows = ops[idx + 1].rows;
                            gd.conv_w = ops[idx + 2].ptr1; gd.conv_st = ops[idx + 2].ptr2;
                            gd.conv_out = ops[idx + 2].ptr3; gd.conv_k = ops[idx + 2].cols;
                            vm::GdnDesc gside{};
                            const uint64_t soff = ops[idx + 3].ptr0 - s.side_va;
                            if (soff + sizeof gside <= s.side_host.size()) {
                                std::memcpy(&gside, s.side_host.data() + soff, sizeof gside);
                                gd.dt_bias = gside.dt_bias; gd.a_arr = gside.a;
                                gd.gdn_st = gside.state; gd.gdn_out = gside.out;
                                gd.nk = gside.nk; gd.nv = gside.nv; gd.dk = gside.dk; gd.dv = gside.dv;
                            }
                            gd.ssm_nw = ops[idx + 4].ptr1; gd.oq = ops[idx + 4].ptr3; gd.os = ops[idx + 4].ptr4;
                            gd.silu_gate = (ops[idx + 4].flags & vm::SiluGate) ? 1u : 0u;
                            gd.out_w = ops[idx + 5].ptr0; gd.out_s = ops[idx + 5].ptr1; gd.mo = ops[idx + 5].ptr4;
                            idx += 6;
                            bool ar_ok = true;
                            if (idx < ops.size() && ops[idx].opcode == vm::ArTile) {
                                gd.ar_desc = ops[idx].ptr0;
                                gd.ar_idx = ar_index_of(gd.ar_desc, &ar_ok);
                                ++idx;
                            }
                            if (ar_ok && idx < ops.size() && ops[idx].opcode == vm::HcPost) {
                                ++idx;
                                if (parse_hc(ops, idx, gd.hc_ffn, nullptr, nullptr, &gd.fcur, &gd.fcq, &gd.fcs) &&
                                    idx == ops.size() && gd.dk <= 128u && gd.nk > 0u &&
                                    gd.hc_buf && gd.acq && gd.acs && gd.qkvz_w && gd.ba_w && gd.conv_w &&
                                    gd.conv_st && gd.conv_out && gd.dt_bias && gd.a_arr && gd.gdn_st &&
                                    gd.gdn_out && gd.oq && gd.os && gd.out_w && gd.mo &&
                                    gd.fcur && gd.fcq && gd.fcs) {
                                    if (subprof && !prof_gdn_set) {
                                        gd.prof_va = s.batch_toks_va;
                                        prof_gdn_set = true;
                                    }
                                    if (prev_wrote_hc_ss && !gd.has_ple && hc_ss_va) gd.hc_ss_va = hc_ss_va;
                                    const uint64_t doff = append_desc(&gd, sizeof gd);
                                    if (gd.has_ple) pending.push_back({true, s.straight_k.ple, doff, li});
                                    pending.push_back({true, s.straight_k.gdn, doff, li});
                                    ok_match = true;
                                    prev_wrote_hc_ss = false;
                                    ++matched;
                                    if (gd.ar_desc) ++ar_matched;
                                }
                            }
                        }
                    } else if (k == vmplan::Kernel::Attn && plan_.launches[li].layer >= 0) {
                        ++attn_total;
                        vm::GqaStraightDesc qa{};
                        qa.bar_base = bar_base;
                        size_t idx = 0;
                        uint64_t hc_buf = 0, dummy_f32 = 0;
                        if (parse_hc(ops, idx, qa.hc_attn, &hc_buf, &qa.eps, &dummy_f32, &qa.acq, &qa.acs) &&
                            idx + 8 < ops.size() &&
                            ops[idx].opcode == vm::GemvQ8Dp4a && ops[idx + 1].opcode == vm::GemvQ8Dp4a &&
                            ops[idx + 2].opcode == vm::GemvQ8Dp4a && ops[idx + 3].opcode == vm::QkNormRopeKv &&
                            ops[idx + 4].opcode == vm::QkNormRopeKv && ops[idx + 5].opcode == vm::PagedKvStore &&
                            ops[idx + 6].opcode == vm::FlashDecodeGqa && ops[idx + 7].opcode == vm::GatedNorm &&
                            ops[idx + 8].opcode == vm::GemvQ8Dp4a) {
                            qa.hc_buf = hc_buf;
                            qa.q_w = ops[idx].ptr0; qa.q_s = ops[idx].ptr1; qa.qg_out = ops[idx].ptr4;
                            qa.k_w = ops[idx + 1].ptr0; qa.k_s = ops[idx + 1].ptr1; qa.k_out = ops[idx + 1].ptr4;
                            qa.v_w = ops[idx + 2].ptr0; qa.v_s = ops[idx + 2].ptr1; qa.v_out = ops[idx + 2].ptr4;
                            qa.q_nw = ops[idx + 3].ptr1; qa.inv_freq = ops[idx + 3].ptr3;
                            qa.q_heads = ops[idx + 3].rows; qa.head_dim = ops[idx + 3].cols;
                            qa.rot_dim = ops[idx + 3].ptr4 ? static_cast<uint32_t>(ops[idx + 3].ptr4) : qa.head_dim;
                            qa.k_nw = ops[idx + 4].ptr1; qa.kv_heads = ops[idx + 4].rows;
                            qa.gated_q = (ops[idx].rows == 2u * qa.q_heads * qa.head_dim) ? 1u : 0u;
                            vm::KvStoreDesc kvside{};
                            const uint64_t kv_off = ops[idx + 5].ptr0 - s.side_va;
                            if (kv_off + sizeof kvside <= s.side_host.size()) {
                                std::memcpy(&kvside, s.side_host.data() + kv_off, sizeof kvside);
                                qa.k_cache = kvside.k_cache; qa.v_cache = kvside.v_cache;
                                qa.page_table = kvside.page_table; qa.page_tokens = kvside.page_tokens;
                            }
                            vm::VjVmFlashDesc fdside{};
                            const uint64_t fd_off = ops[idx + 6].ptr0 - s.side_va;
                            if (fd_off + sizeof fdside <= s.side_host.size()) {
                                std::memcpy(&fdside, s.side_host.data() + fd_off, sizeof fdside);
                                qa.attn_out = fdside.out; qa.scale = fdside.scale;
                                qa.q_head_off = fdside.reserved; qa.gqa_group = fdside.gqa_group;
                            }
                            qa.oq = ops[idx + 7].ptr3; qa.os = ops[idx + 7].ptr4;
                            qa.o_w = ops[idx + 8].ptr0; qa.o_s = ops[idx + 8].ptr1; qa.mo = ops[idx + 8].ptr4;
                            idx += 9;
                            bool ar_ok = true;
                            if (idx < ops.size() && ops[idx].opcode == vm::ArTile) {
                                qa.ar_desc = ops[idx].ptr0;
                                qa.ar_idx = ar_index_of(qa.ar_desc, &ar_ok);
                                ++idx;
                            }
                            if (ar_ok && idx < ops.size() && ops[idx].opcode == vm::HcPost) {
                                ++idx;
                                if (parse_hc(ops, idx, qa.hc_ffn, nullptr, nullptr, &qa.fcur, &qa.fcq, &qa.fcs) &&
                                    idx == ops.size() && qa.head_dim <= 256u && qa.page_tokens > 0u &&
                                    qa.hc_buf && qa.acq && qa.acs && qa.q_w && qa.k_w && qa.v_w &&
                                    qa.qg_out && qa.k_out && qa.v_out && qa.k_cache && qa.v_cache &&
                                    qa.page_table && qa.attn_out && qa.oq && qa.os && qa.o_w && qa.mo &&
                                    qa.fcur && qa.fcq && qa.fcs && qa.gqa_group > 0u) {
                                    if (subprof && !prof_gqa_set) {
                                        qa.prof_va = s.batch_toks_va + 128ull;
                                        prof_gqa_set = true;
                                    }
                                    if (prev_wrote_hc_ss && hc_ss_va) qa.hc_ss_va = hc_ss_va;
                                    const uint64_t doff = append_desc(&qa, sizeof qa);
                                    pos_offs.push_back(doff + offsetof(vm::GqaStraightDesc, pos));
                                    pending.push_back({true, s.straight_k.gqa, doff, li});
                                    ok_match = true;
                                    prev_wrote_hc_ss = false;
                                    ++matched;
                                    ++attn_matched;
                                    if (qa.ar_desc) ++ar_matched;
                                }
                            }
                        }
                    } else if (k == vmplan::Kernel::Ffn && plan_.launches[li].layer >= 0 &&
                               !std::getenv("VJ_VM_NO_STRAIGHT_MOE")) {
                        vm::MoeStraightDesc md{};
                        md.bar_base = bar_base;
                        bool has_eg = false, has_eu = false, has_ed = false, has_rtr = false, has_topk = false;
                        bool unsupported = false;
                        for (const auto& op : ops) {
                            if (op.opcode == vm::GemvF32) {
                                if (!has_rtr) {
                                    md.rtr_w = op.ptr0; md.fcur = op.ptr1; md.rtr_lg = op.ptr2; md.rtr_b = op.ptr3;
                                    md.experts = op.rows; md.d = op.cols;
                                    has_rtr = true;
                                } else {
                                    md.shg_w = op.ptr0;
                                }
                            } else if (op.opcode == vm::MoeRouterTopK) {
                                if (!has_topk) {
                                    md.ids = op.ptr1; md.wt = op.ptr2;
                                    md.top_k = std::min(op.aux0, op.cols);
                                    md.router_flags = op.flags; md.router_scale = op.eps;
                                    has_topk = true;
                                } else {
                                    md.sh_wt = op.ptr2;
                                }
                            } else if (op.opcode == vm::QuantizeF32 && (op.flags & vm::Sub4Activation)) {
                                md.efq = op.ptr1; md.efs = op.ptr2;
                            } else if (op.opcode == vm::GemvQ4Dot8 && (op.flags & vm::ExpertIndexed)) {
                                const auto it = s.expert_descs_host.find(op.ptr3);
                                if (it == s.expert_descs_host.end()) { unsupported = true; break; }
                                if (!has_eg) {
                                    md.eg_w = op.ptr0; md.eg_s = op.ptr1;
                                    md.eg_w_stride = it->second.w_stride; md.eg_s_stride = it->second.s_stride;
                                    md.ff_local = op.rows;
                                    if (moe_tmp_va) md.efq = moe_tmp_va;  // dedicated non-aliasing 8 KiB scratch (deletes bar_glc(3)!)
                                    has_eg = true;
                                } else if (!has_eu) {
                                    md.eu_w = op.ptr0; md.eu_s = op.ptr1;
                                    if (moe_tmp_va) md.efs = moe_tmp_va + 8192ull;  // dedicated non-aliasing 8 KiB scratch for Shared GU!
                                    has_eu = true;
                                } else if (!has_ed) {
                                    md.ed_w = op.ptr0; md.ed_s = op.ptr1;
                                    md.ed_w_stride = it->second.w_stride; md.ed_s_stride = it->second.s_stride;
                                    has_ed = true;
                                } else {
                                    unsupported = true; break;
                                }
                            } else if (op.opcode == vm::GemvQ8Dp4a) {
                                if (!md.sg_w) {
                                    md.sg_w = op.ptr0; md.sg_s = op.ptr1;
                                    md.fcq = op.ptr2; md.fcs = op.ptr3; md.sh_ff = op.rows;
                                } else if (!md.su_w) {
                                    md.su_w = op.ptr0; md.su_s = op.ptr1;
                                } else if (!md.sd_w) {
                                    md.sd_w = op.ptr0; md.sd_s = op.ptr1;
                                } else {
                                    unsupported = true; break;
                                }
                            } else if (op.opcode == vm::ActMulQ8) {
                                if (op.flags & vm::Sub4Activation) {
                                    md.eq = op.ptr2; md.es = op.ptr3;
                                } else {
                                    md.xq = op.ptr2; md.xs = op.ptr3;
                                }
                            } else if (op.opcode == vm::MoeExpertCombine) {
                                md.fo = op.ptr3;
                            } else if (op.opcode == vm::ArTile) {
                                bool ar_ok = true;
                                md.ar_desc = op.ptr0;
                                md.ar_idx = ar_index_of(md.ar_desc, &ar_ok);
                                if (!ar_ok) { unsupported = true; break; }
                            } else if (op.opcode == vm::HcPost) {
                                md.hc_buf = op.ptr0;
                                md.hc = op.rows;
                                md.li_ffn = op.ptr2;
                                md.hc_rank = 0u;
                            } else {
                                unsupported = true; break;
                            }
                        }
                        if (moe_tmp_va && md.ar_desc == 0ull) md.fo = moe_tmp_va + 16384ull;
                        if (vegajet::eq2::moe_union_enabled() && vegajet::eq2::m1_union_enabled()) {
                            unsupported = true;  // Watchpoint B: explicit M=1 opt-in bypasses straight-line MoE
                        }
                        if (!unsupported && has_rtr && has_topk && has_eg && has_eu && has_ed &&
                            md.top_k > 0u && md.top_k <= 32u && md.hc <= 4u &&
                            md.efq && md.efs && md.eq && md.es && md.fo && md.d <= 2048u && md.experts <= 512u) {
                            if (subprof && !prof_moe_set) {
                                md.prof_va = s.batch_toks_va + 256ull;
                                prof_moe_set = true;
                            }
                            const uint32_t nb_ff = (md.ff_local + 31u) >> 5;
                            const uint32_t nb_sh = md.sh_ff >> 5;
                            const bool use_moe_tp =
                                nb_ff <= 8u && nb_sh <= 8u && md.top_k <= 16u &&
                                (md.top_k * md.ff_local) <= md.d && (md.ff_local & 7u) == 0u &&
                                (md.sh_ff == 0u || (md.sh_ff <= md.experts && (md.sh_ff & 7u) == 0u));
                            if (use_moe_tp && md.hc > 1u && md.ar_desc != 0ull && hc_ss_va != 0ull) {
                                md.hc_ss_va = hc_ss_va;
                                prev_wrote_hc_ss = true;
                            } else {
                                prev_wrote_hc_ss = false;
                            }
                            const uint64_t doff = append_desc(&md, sizeof md);
                            pending.push_back({true, use_moe_tp ? s.straight_k.moe_tp : s.straight_k.moe, doff, li});
                            ok_match = true;
                            ++matched;
                            if (md.ar_desc) ++ar_matched;
                        }
                    } else if (k == vmplan::Kernel::Attn && plan_.launches[li].layer < 0 &&
                               !std::getenv("VJ_TOPK_DUMP") && s.has_device_argmax && s.logits_va &&
                               ops.size() >= 6 && ops[0].opcode == vm::HcNorm && ops[1].opcode == vm::GemvQ8Dp4a &&
                               ops[2].opcode == vm::HcActScale && ops[3].opcode == vm::GemvQ8Dp4a &&
                               ops[4].opcode == vm::HcReduce && ops[5].opcode == vm::GemvQ8Dp4a &&
                               ops[5].cols <= 4096u) {
                        vm::HeadStraightDesc hd{};
                        hd.hc_buf = ops[0].ptr0;
                        hd.bar_base = bar_base;
                        hd.hc_out.hc = ops[0].rows;
                        hd.hc_out.d = ops[0].cols;
                        hd.hc_out.hc_rank = ops[1].rows;
                        hd.hc_out.norm_w = ops[0].ptr1;
                        hd.hc_out.xn = ops[0].ptr2;
                        hd.hc_out.xq = ops[0].ptr3;
                        hd.hc_out.xd = ops[0].ptr4;
                        hd.hc_out.down_w = ops[1].ptr0;
                        hd.hc_out.down_s = ops[1].ptr1;
                        hd.hc_out.li = ops[1].ptr4;
                        hd.hc_out.up_w = ops[3].ptr0;
                        hd.hc_out.up_s = ops[3].ptr1;
                        hd.hcq = ops[4].ptr3;
                        hd.hcs = ops[4].ptr4;
                        hd.lm_w = ops[5].ptr0;
                        hd.lm_s = ops[5].ptr1;
                        hd.part_val = s.logits_va;
                        hd.part_idx = s.logits_va + 1024ull;
                        hd.out_next = s.io + offsetof(IoBlock, next);
                        hd.vocab_local = ops[5].rows;
                        hd.row0 = static_cast<uint32_t>(s.head_row0);
                        hd.d = ops[5].cols;
                        hd.eps = ops[0].eps;
                        if (prev_wrote_hc_ss && hc_ss_va) hd.hc_ss_va = hc_ss_va;
                        if (tp > 1 && s.head_sharded && s.argmax_pair_va && s.argmax_flag_va) {
                            for (uint32_t c = 0; c < tp && c < 4u; ++c) {
                                hd.peer_pair[c] = rep.st[c].argmax_pair_va;
                                hd.peer_flag[c] = rep.st[c].argmax_flag_va;
                            }
                            hd.me = t;
                            hd.tp_n = tp;
                            s.has_device_tropical_argmax = true;
                            // Dedicated 3-way sharded tropical LM-head descriptor for embedded MTP drafter (blk.40)
                            const uint64_t mhq = a.alloc((hd.d + 127ull) & ~127ull, kAlign, kfd::Tier::HOT);
                            const uint64_t mhs = a.alloc((((hd.d >> 5) * 4ull) + 127ull) & ~127ull, kAlign, kfd::Tier::HOT);
                            const uint64_t mhb = a.alloc(4ull * kBarrierSlotBytes, kAlign, kfd::Tier::HOT);
                            const uint64_t mhd = a.alloc(sizeof(vm::HeadStraightDesc), kAlign, kfd::Tier::HOT);
                            if (mhq && mhs && mhb && mhd) {
                                vm::HeadStraightDesc mdesc = hd;
                                mdesc.hc_out.hc = 0u;  // skip output_hc (blk.40 already ran it on rank 0)
                                mdesc.hc_ss_va = 0ull;
                                mdesc.bar_base = mhb;
                                mdesc.hcq = mhq;
                                mdesc.hcs = mhs;
                                if (be_->upload(rank, mhd, &mdesc, sizeof mdesc, why)) {
                                    s.mtp_head_desc_va = mhd;
                                    s.mtp_head_hcq_va = mhq;
                                    s.mtp_head_hcs_va = mhs;
                                    s.mtp_head_bar_va = mhb;
                                }
                            }
                        }
                        const uint64_t doff = append_desc(&hd, sizeof hd);
                        pending.push_back({true, s.straight_k.head, doff, li});
                        ok_match = true;
                        prev_wrote_hc_ss = false;
                        ++matched;
                    }
                    if (!ok_match) {
                        pending.push_back({false, 0ull, 0ull, li});
                        prev_wrote_hc_ss = false;
                    }
                }
                if (matched > 0 && !dblob.empty()) {
                    const uint64_t dva = a.alloc(dblob.size(), kAlign, kfd::Tier::HOT);
                    const uint64_t kava = a.alloc(pending.size() * kKernargBytes, kAlign, kfd::Tier::HOT);
                    if (dva && kava && be_->upload(rank, dva, dblob.data(), dblob.size(), why)) {
                        s.straight_desc_va = dva;
                        s.straight_desc_host = std::move(dblob);
                        s.straight_pos_offs = std::move(pos_offs);
                        s.straight_launches_matched = matched;
                        s.straight_all_attn = (attn_total > 0 && attn_matched == attn_total);
                        s.straight_all_ar = (!s.ar_host.empty() && ar_matched == s.ar_host.size());
                        s.launch_is_straight.assign(pending.size(), 0);
                        s.kernargs = kava;
                        std::vector<kfd::TokenLaunch> new_launches;
                        std::vector<uint8_t> new_ka(pending.size() * kKernargBytes, 0);
                        new_launches.reserve(pending.size());
                        const uint64_t st_va = s.io + offsetof(IoBlock, status);
                        for (size_t i = 0; i < pending.size(); ++i) {
                            const auto& pl = pending[i];
                            s.launch_is_straight[i] = pl.is_straight ? 1 : 0;
                            kfd::TokenLaunch tl = s.launches[pl.orig_li];
                            tl.kernarg = kava + i * kKernargBytes;
                            if (!pl.is_straight) {
                                new_launches.push_back(tl);
                                std::memcpy(new_ka.data() + i * kKernargBytes,
                                            s.kernarg_host.data() + pl.orig_li * kKernargBytes, kKernargBytes);
                            } else {
                                tl.kernel_object = pl.kobj;
                                new_launches.push_back(tl);
                                const uint64_t ptr = dva + pl.desc_off;
                                const uint32_t zero = 0u;
                                const uint32_t sense0 = 1u;
                                uint8_t* ka = new_ka.data() + i * kKernargBytes;
                                std::memcpy(ka + 0, &ptr, 8);
                                std::memcpy(ka + 8, &zero, 4);
                                std::memcpy(ka + 12, &sense0, 4);
                                std::memcpy(ka + 16, &st_va, 8);
                            }
                        }
                        s.launches = std::move(new_launches);
                        s.kernarg_host = std::move(new_ka);
                        (void)be_->upload(rank, kava, s.kernarg_host.data(), s.kernarg_host.size(), why);
                        if (t == 0)
                            std::fprintf(stderr, "[vegajet] straight_m1: matched %u/%zu launches (%zu dispatches, %zu B descs)\n",
                                         matched, plan_.launches.size(), s.launches.size(), s.straight_desc_host.size());
                    }
                }
            }
            // Rank-0 embedded MTP drafter (blk.<mtp_idx>.* lowered at tp=1, zero draft AllReduce).
            if (t == 0 && !spec_plan_.mtp_layer_ids.empty() && s.batch_eligible && be_->computes()) {
                const uint32_t mL = spec_plan_.mtp_layer_ids[0];
                const std::string mpre = "blk." + std::to_string(mL) + ".";
                const auto find_w = [&](const std::string& nm) -> const WeightRec* {
                    const auto it = by_name.find(nm);
                    return (it != by_name.end() && s.weights[it->second].va) ? &s.weights[it->second] : nullptr;
                };
                const WeightRec* w_enorm = find_w(mpre + "nextn.enorm.weight");
                const WeightRec* w_hnorm = find_w(mpre + "nextn.hnorm.weight");
                const WeightRec* w_eh = find_w(mpre + "nextn.eh_proj.weight");
                const WeightRec* w_aq = find_w(mpre + "attn_q.weight");
                if (w_enorm && w_hnorm && w_eh && w_aq) {
                    blueprint::Description dm_desc = ex.description();
                    dm_desc.dims.n_layers = 1;
                    dm_desc.mixer = {blueprint::Mixer::Gqa};
                    dm_desc.ffn = {ex.description().ffn.empty() ? blueprint::Ffn::Dense : ex.description().ffn.back()};
                    dm_desc.table_layers.clear();
                    dm_desc.engram = {};
                    dm_desc.no_rope.assign(1, false);
                    std::vector<blueprint::TensorSpec> mt;
                    for (const auto& ts : ex.description().tensors) {
                        if (ts.name.rfind("blk.", 0) != 0) {
                            mt.push_back(ts);
                        } else if (ts.name.rfind(mpre, 0) == 0) {
                            auto copy = ts;
                            copy.name = "blk.0." + ts.name.substr(mpre.size());
                            mt.push_back(std::move(copy));
                        }
                    }
                    dm_desc.tensors = std::move(mt);
                    // Embedded MTP experts are uploaded in dense native format (Q8_0) on rank 0 for maximum acceptance.
                    vmplan::TokenPlan mplan = vmplan::build_token_plan(dm_desc, ex.formats().dense, /*tp=*/1);
                    if (mplan.complete() && !mplan.launches.empty()) {
                        vmflow::Flow mflow = vmflow::analyze(mplan, mplan.host_writes);
                        if (mflow.errors.empty()) {
                            // If trunk output.weight is TP-sharded and tropical 3-way MTP head is NOT available,
                            // upload a full-vocab copy on rank 0 for MTP so blk.<mtp> scores the full vocabulary.
                            WeightRec full_out_rec{};
                            bool have_full_out = false;
                            const bool use_tropical_mtp_head = (tp > 1 && s.head_sharded && s.mtp_head_desc_va != 0ull && s.straight_k.head != 0ull);
                            if (s.head_sharded && streamer && !use_tropical_mtp_head) {
                                if (const GgufTensorInfo* gi = streamer->find("output.weight")) {
                                    const uint64_t fcols = gi->ne[0], frows = gi->ne[1];
                                    TensorImage fimg;
                                    std::string fw;
                                    if (streamer->preload("output.weight", &fw) &&
                                        streamer->image_experts("output.weight", ex.formats().dense, 1, frows, 0, frows,
                                                                &fimg, &fw, 0, 0, 0)) {
                                        const uint64_t fbytes = (fimg.bytes.size() + kAlign - 1) / kAlign * kAlign;
                                        const uint64_t fva = a.alloc(fbytes, kAlign, kfd::Tier::COLD);
                                        if (fva && be_->upload(rank, fva, fimg.bytes.data(), fimg.bytes.size(), &fw)) {
                                            full_out_rec.name = "output.weight";
                                            full_out_rec.va = fva;
                                            full_out_rec.scale_va = fimg.plane_off.size() > 1 ? (fva + fimg.plane_off[1]) : 0;
                                            full_out_rec.rows = frows;
                                            full_out_rec.cols = fcols;
                                            full_out_rec.experts = 1;
                                            have_full_out = true;
                                            s.mtp.full_out_w_va = fva;
                                            s.mtp.full_out_s_va = full_out_rec.scale_va;
                                            s.mtp.full_out_rows = static_cast<uint32_t>(frows);
                                            s.mtp.full_out_cols = static_cast<uint32_t>(fcols);
                                        }
                                    }
                                }
                            }
                            const uint32_t m_hc = std::max(D.hc_streams, 1u);
                            const uint32_t m_E = static_cast<uint32_t>(m.d_model);
                            const uint32_t mqh = D.n_q_heads, mkvh = std::max(D.n_kv_heads, 1u), mhd = std::max(D.head_dim, 1u);
                            const bool has_mtp_hc_head = find_w(mpre + "nextn.hc_head_norm.weight") != nullptr;
                            const auto m_resolve = [&](int32_t layer, const std::string& role) -> const WeightRec* {
                                if (role.empty()) return nullptr;
                                auto try_one = [&](const std::string& r1) -> const WeightRec* {
                                    if (r1.empty()) return nullptr;
                                    if (have_full_out && (r1 == "/output.weight" || r1 == "output.weight"))
                                        return &full_out_rec;
                                    if (has_mtp_hc_head && r1.rfind("/output_hc_", 0) == 0)
                                        return find_w(mpre + "nextn.hc_head_" + r1.substr(11));
                                    if (r1[0] == '/') return find_w(r1.substr(1));
                                    return find_w(layer >= 0 ? (mpre + r1) : r1);
                                };
                                const size_t bar = role.find('|');
                                const std::string p1 = bar == std::string::npos ? role : role.substr(0, bar);
                                const std::string p2 = bar == std::string::npos ? std::string() : role.substr(bar + 1);
                                if (const WeightRec* wr = try_one(p1)) return wr;
                                return try_one(p2);
                            };
                            const auto m_blocks = [](uint64_t n) -> uint64_t { return ((n + 31) / 32) * 8; };
                            std::map<std::string, uint64_t> mvb;
                            mvb["$x"] = 4ull * m_E;
                            mvb["$res"] = 4ull * m_E;
                            mvb["$hc"] = 4ull * m_hc * m_E;
                            for (const auto& o : mflow.ops) {
                                const auto& ml = mplan.launches[o.launch];
                                const std::string& role = o.index < ml.roles.size() ? ml.roles[o.index] : std::string();
                                const uint64_t in0 = !o.reads.empty() && mvb.count(o.reads[0]) ? mvb[o.reads[0]] : 0;
                                for (size_t wi = 0; wi < o.writes.size(); ++wi) {
                                    const std::string& nm = o.writes[wi];
                                    if (mvb.count(nm)) continue;
                                    uint64_t b = 4;
                                    if (o.op == vm::GemvQ8Dp4a || o.op == vm::GemvQ4Dot8 || o.op == vm::GemvQ4A8 ||
                                        o.op == vm::GemvF32) {
                                        const WeightRec* wr = m_resolve(ml.layer, role);
                                        const uint64_t rws = wr ? (wr->rows / std::max(wr->experts, 1u)) : m_E;
                                        b = 4ull * rws * (wr && wr->experts > 1 ? std::max(m.moe.top_k, 1u) : 1u);
                                    } else if (o.op == vm::ArResRmsQ8 || o.op == vm::QuantizeF32 || o.op == vm::ActMulQ8) {
                                        const uint64_t elems = std::max<uint64_t>(in0 / 4, 1);
                                        b = wi == 0 ? elems : m_blocks(elems);
                                    } else if (o.op == vm::HcNorm || o.op == vm::RmsF32 || o.op == vm::HcActScale ||
                                               o.op == vm::HcReduce) {
                                        const uint64_t elems =
                                            (o.op == vm::HcActScale) ? std::max(D.hc_rank, 1u)
                                            : (o.op == vm::HcReduce) ? m_E
                                                                     : std::max<uint64_t>(in0 / 4, m_E);
                                        if (o.writes.size() == 2) b = wi == 0 ? elems : m_blocks(elems);
                                        else b = wi == 0 ? 4 * elems : (wi == 1 ? elems : m_blocks(elems));
                                    } else if (o.op == vm::GatedNorm) {
                                        const uint64_t elems = std::max<uint64_t>(in0 / 4, 1);
                                        b = wi == 0 ? elems : m_blocks(elems);
                                    } else if (o.op == vm::MoeRouterTopK) {
                                        b = 4ull * (role == vmplan::kSharedGateRole ? 1u : std::max(m.moe.top_k, 1u));
                                    } else if (o.op == vm::MoeExpertCombine) {
                                        b = 4ull * m_E;
                                    } else if (o.op == vm::FlashDecodeGqa) {
                                        b = 4ull * mqh * mhd;
                                    } else {
                                        b = std::max<uint64_t>(in0, 4);
                                    }
                                    mvb[nm] = b;
                                }
                            }
                            std::string mfw;
                            const bool m_alloc_ok = vmflow::allocate(
                                mflow,
                                [&](const std::string& base, int32_t layer) -> uint64_t {
                                    const std::string q = mvb.count("$" + base) ? "$" + base
                                                        : layer < 0 ? (mvb.count("!" + base) ? "!" + base : "H." + base)
                                                                    : "L" + std::to_string(layer) + "." + base;
                                    return mvb.count(q) ? mvb[q] : 4;
                                },
                                kAlign, &mfw);
                            auto mst = std::make_shared<RankState>();
                            mst->batch_k = s.batch_k;
                            mst->values_bytes = mflow.arena_bytes;
                            mst->batch_M = s.batch_M;
                            mst->values = m_alloc_ok ? a.alloc(mst->values_bytes, kAlign, kfd::Tier::COLD) : 0;
                            mst->batch_values =
                                m_alloc_ok ? a.alloc(uint64_t(mst->batch_M) * mst->values_bytes, kAlign, kfd::Tier::COLD) : 0;
                            mst->batch_toks_va = m_alloc_ok ? a.alloc(uint64_t(mst->batch_M) * 8ull, kAlign, kfd::Tier::HOT) : 0;
                            const uint64_t emb_b = uint64_t(mst->batch_M) * m_E * 4ull;
                            const uint64_t cat_q_b = uint64_t(mst->batch_M) * m_hc * 2ull * m_E;
                            const uint64_t cat_s_b = uint64_t(mst->batch_M) * m_hc * ((2ull * m_E + 31ull) / 32ull) * 8ull;
                            const uint64_t emb_va = m_alloc_ok ? a.alloc(emb_b, kAlign, kfd::Tier::HOT) : 0;
                            const uint64_t cq_va = m_alloc_ok ? a.alloc(cat_q_b, kAlign, kfd::Tier::HOT) : 0;
                            const uint64_t cs_va = m_alloc_ok ? a.alloc(cat_s_b, kAlign, kfd::Tier::HOT) : 0;
                            // 1-layer KV cache on rank 0
                            const uint32_t mpt = 16u;
                            const uint32_t mnp = (opt_.ctx + mpt - 1) / mpt;
                            const uint64_t mkvb = uint64_t(mnp) * mpt * mkvh * mhd * 2ull;
                            const uint64_t mkc = m_alloc_ok ? a.alloc(mkvb, kAlign, kfd::Tier::COLD) : 0;
                            const uint64_t mvc = m_alloc_ok ? a.alloc(mkvb, kAlign, kfd::Tier::COLD) : 0;
                            const uint64_t mptb = m_alloc_ok ? a.alloc(uint64_t(mnp) * 4ull, kAlign, kfd::Tier::HOT) : 0;
                            // RoPE inv_freq table on rank 0
                            std::vector<float> mf = blueprint::rope_inv_freq(D, mhd);
                            const uint64_t mrope_va =
                                m_alloc_ok ? a.alloc(std::max<size_t>(mf.size() * 4, 4), kAlign, kfd::Tier::HOT) : 0;
                            bool mok = m_alloc_ok && mst->values && mst->batch_values && mst->batch_toks_va && emb_va && cq_va &&
                                       cs_va && mkc && mvc && mptb && mrope_va;
                            if (mok) {
                                std::vector<int32_t> id_pt(mnp);
                                for (uint32_t pi = 0; pi < mnp; ++pi) id_pt[pi] = static_cast<int32_t>(pi);
                                std::string pew;
                                mok = be_->upload(rank, mptb, id_pt.data(), id_pt.size() * 4, &pew) &&
                                      be_->upload(rank, mrope_va, mf.data(), mf.size() * 4, &pew);
                                s.seq_regions.push_back({mkc, mkvb});
                                s.seq_regions.push_back({mvc, mkvb});
                            }
                            if (mok) {
                                const auto mV = [&](const std::string& nm) -> uint64_t {
                                    const auto it = mflow.values.find(nm);
                                    return it == mflow.values.end() ? 0 : mst->values + it->second.offset;
                                };
                                const auto mbytes = [&](const std::string& nm) -> uint64_t {
                                    const auto it = mflow.values.find(nm);
                                    return it == mflow.values.end() ? 0 : it->second.bytes;
                                };
                                const auto mbase = [&](const std::string& nm) -> const std::string& {
                                    return mflow.values.at(nm).base;
                                };
                                mst->hc_va = mV("$hc");
                                mst->x_va = mV("$x");
                                std::vector<vm::VjVmOpDesc> mprog;
                                std::vector<uint8_t> mside;
                                std::vector<RankState::BatchOpMeta> mmeta;
                                auto m_append_side = [&](const void* p, size_t n) -> uint64_t {
                                    const uint64_t o = (mside.size() + 15ull) & ~15ull;
                                    mside.resize(o + n, 0);
                                    std::memcpy(mside.data() + o, p, n);
                                    return o;
                                };
                                uint32_t m_body_end = 0;
                                std::map<std::pair<size_t, size_t>, const vmflow::OpFlow*> mop_map;
                                for (const auto& of : mflow.ops) mop_map[{of.launch, of.index}] = &of;
                                for (size_t li = 0; mok && li < mplan.launches.size(); ++li) {
                                    const auto& ml = mplan.launches[li];
                                    if (ml.layer < 0 && m_body_end == 0) m_body_end = static_cast<uint32_t>(mprog.size());
                                    for (size_t oi = 0; mok && oi < ml.ops.size(); ++oi) {
                                        const vm::Opcode opc = ml.ops[oi];
                                        if (opc == vm::GridBarrier) continue;
                                        const auto it_of = mop_map.find({li, oi});
                                        if (it_of == mop_map.end()) continue;
                                        const vmflow::OpFlow& of = *it_of->second;
                                        const std::string& role = oi < ml.roles.size() ? ml.roles[oi] : std::string();
                                        const auto mR = [&](size_t k) -> uint64_t {
                                            return k < of.reads.size() ? mV(of.reads[k]) : 0;
                                        };
                                        const auto mW = [&](size_t k) -> uint64_t {
                                            return k < of.writes.size() ? mV(of.writes[k]) : 0;
                                        };
                                        vm::VjVmOpDesc d{};
                                        d.opcode = static_cast<uint32_t>(opc);
                                        d.eps = D.rms_eps;
                                        RankState::BatchOpMeta bm{};
                                        const WeightRec* wr = m_resolve(ml.layer, role);
                                        if (opc == vm::GemvQ8Dp4a || opc == vm::GemvQ4Dot8 || opc == vm::GemvQ4A8) {
                                            if (!wr) { mok = false; break; }
                                            d.ptr0 = wr->va;
                                            d.ptr1 = wr->scale_va;
                                            d.ptr2 = mR(0);
                                            d.ptr3 = mR(1);
                                            d.ptr4 = mW(0);
                                            d.rows = static_cast<uint32_t>(wr->rows / std::max(wr->experts, 1u));
                                            d.cols = static_cast<uint32_t>(wr->cols);
                                            // Full-vocab scoring by default (no raw BPE-ID truncation); opt-in clamp via VEGAJET_FR_SPEC_ROWS.
                                            if (ml.layer < 0 && !of.writes.empty() && of.writes[0] == "!logits") {
                                                if (const char* ev = std::getenv("VEGAJET_FR_SPEC_ROWS")) {
                                                    uint32_t sl = static_cast<uint32_t>(std::max(0, std::atoi(ev))) & ~255u;
                                                    if (sl >= 256u && sl < d.rows) d.rows = sl;
                                                }
                                            }
                                            if (wr->experts > 1) {
                                                d.flags |= vm::ExpertIndexed;
                                                if (opc == vm::GemvQ4Dot8) d.flags |= vm::Sub4Activation;
                                                if (role.find("down") != std::string::npos) d.flags |= vm::ExpertSplitAct;
                                                vm::VjExpertGemvDesc ed{};
                                                ed.ids = mR(2);
                                                ed.x_scales = mR(1);
                                                ed.k = m.moe.top_k;
                                                ed.w_stride = wr->expert_w_stride;
                                                ed.s_stride = wr->expert_s_stride;
                                                const uint64_t key = 0x100000000ull + mprog.size();
                                                d.ptr3 = key;
                                                mst->expert_descs_host[key] = ed;
                                            }
                                        } else if (opc == vm::GemvF32) {
                                            if (!wr) { mok = false; break; }
                                            d.ptr0 = wr->va;
                                            d.ptr1 = mR(0);
                                            d.ptr2 = mW(0);
                                            d.rows = static_cast<uint32_t>(wr->rows);
                                            d.cols = static_cast<uint32_t>(wr->cols);
                                        } else if (opc == vm::HcNorm || opc == vm::RmsF32) {
                                            if (!wr) { mok = false; break; }
                                            d.ptr0 = mR(0);
                                            d.ptr1 = wr->va;
                                            d.ptr2 = mW(0);
                                            d.ptr3 = of.writes.size() >= 2 ? mW(1) : 0;
                                            d.ptr4 = of.writes.size() >= 3 ? mW(2) : 0;
                                            if (of.writes.size() >= 3) d.flags |= vm::CanonicalQ8_1;
                                            d.rows = (opc == vm::HcNorm) ? m_hc : 1u;
                                            d.cols = m_E;
                                        } else if (opc == vm::HcActScale) {
                                            d.ptr0 = mR(0);
                                            if (of.writes.size() >= 2) {
                                                d.ptr1 = 0;
                                                d.ptr2 = mW(0);
                                                d.ptr3 = mW(1);
                                                d.flags = vm::CanonicalQ8_1;
                                            } else {
                                                d.ptr1 = mW(0);
                                                d.ptr2 = 0;
                                                d.ptr3 = 0;
                                                d.flags = 0;
                                            }
                                            d.rows = 1;
                                            d.cols = D.hc_rank ? D.hc_rank : static_cast<uint32_t>(mbytes(of.reads[0]) / 4);
                                            d.aux0 = m_hc;
                                            bm.stride_elems = static_cast<uint32_t>(mbytes(of.reads[0]) / 4);
                                        } else if (opc == vm::HcReduce) {
                                            d.ptr0 = mR(0);
                                            d.ptr1 = mR(1);
                                            if (of.writes.size() == 2) {
                                                d.ptr2 = 0;
                                                d.ptr3 = mW(0);
                                                d.ptr4 = mW(1);
                                                d.flags = vm::CanonicalQ8_1;
                                            } else if (of.writes.size() >= 3) {
                                                d.ptr2 = mW(0);
                                                d.ptr3 = mW(1);
                                                d.ptr4 = mW(2);
                                                d.flags = vm::CanonicalQ8_1;
                                            } else {
                                                d.ptr2 = mW(0);
                                                d.ptr3 = 0;
                                                d.ptr4 = 0;
                                                d.flags = 0;
                                            }
                                            d.rows = m_hc;
                                            d.cols = m_E;
                                        } else if (opc == vm::HcPost) {
                                            d.ptr0 = mW(0);
                                            d.ptr1 = mR(0);
                                            d.ptr2 = mR(1);
                                            bm.stride_elems = static_cast<uint32_t>(mbytes(of.reads[1]) / 4);
                                            const std::string& ib = mbase(of.reads[1]);
                                            if (ib.size() > 2 && ib.compare(ib.size() - 2, 2, "li") == 0) {
                                                d.ptr2 += 4ull * D.hc_rank;
                                                bm.sub_off_bytes = 4u * D.hc_rank;
                                            }
                                            d.rows = m_hc;
                                            d.cols = m_E;
                                        } else if (opc == vm::QkNormRopeKv) {
                                            d.ptr0 = mW(0);
                                            d.ptr1 = wr ? wr->va : 0;
                                            d.ptr3 = mrope_va;
                                            d.ptr4 = blueprint::rope_rot_dims(D, mhd);
                                            d.rows = static_cast<uint32_t>(mbytes(of.writes[0]) / 4 / mhd);
                                            bm.stride_elems = static_cast<uint32_t>(mbytes(of.writes[0]) / 4);
                                            if (mbase(of.writes[0]) == "qg") d.rows = mqh;
                                            d.cols = mhd;
                                            if (!d.ptr1) d.flags |= vm::SkipRms;
                                        } else if (opc == vm::PagedKvStore) {
                                            vm::KvStoreDesc kd{};
                                            kd.k = mR(0);
                                            kd.v = mR(1);
                                            kd.k_cache = mkc;
                                            kd.v_cache = mvc;
                                            kd.page_table = mptb;
                                            kd.page_tokens = mpt;
                                            kd.heads = mkvh;
                                            kd.dim = mhd;
                                            d.ptr0 = m_append_side(&kd, sizeof kd);
                                        } else if (opc == vm::FlashDecodeGqa) {
                                            vm::VjVmFlashDesc fd{};
                                            fd.q = mR(0);
                                            fd.k_cache = mkc;
                                            fd.v_cache = mvc;
                                            fd.page_table = mptb;
                                            fd.out = mW(0);
                                            fd.q_heads = mqh;
                                            fd.kv_heads = mkvh;
                                            fd.head_dim = mhd;
                                            fd.page_tokens = mpt;
                                            fd.gqa_group = mqh / mkvh;
                                            fd.scale = 1.0f / std::sqrt(static_cast<float>(mhd));
                                            bm.stride_elems = static_cast<uint32_t>(mbytes(of.reads[0]) / 4);
                                            d.ptr0 = m_append_side(&fd, sizeof fd);
                                        } else if (opc == vm::GatedNorm) {
                                            d.ptr0 = mR(0);
                                            d.ptr2 = mR(1);
                                            d.ptr3 = mW(0);
                                            d.ptr4 = of.writes.size() >= 2 ? mW(1) : 0;
                                            if (of.writes.size() >= 2) d.flags |= vm::CanonicalQ8_1;
                                            d.flags |= vm::GateOnly;
                                            d.rows = 1;
                                            d.cols = static_cast<uint32_t>(mbytes(of.reads[0]) / 4);
                                            bm.stride_elems = static_cast<uint32_t>(mbytes(of.reads[1]) / 4);
                                            if (mbase(of.reads[1]) == "qg") {
                                                d.ptr2 += 4ull * mqh * mhd;
                                                bm.sub_off_bytes = 4u * mqh * mhd;
                                            }
                                        } else if (opc == vm::QuantizeF32) {
                                            d.ptr0 = mR(0);
                                            d.ptr1 = mW(0);
                                            d.ptr2 = mW(1);
                                            d.rows = 1;
                                            d.cols = static_cast<uint32_t>(mbytes(of.reads[0]) / 4);
                                        } else if (opc == vm::MoeRouterTopK) {
                                            d.ptr0 = mR(0);
                                            d.ptr1 = mW(0);
                                            d.ptr2 = mW(1);
                                            d.cols = static_cast<uint32_t>(mbytes(of.reads[0]) / 4);
                                            if (role == vmplan::kSharedGateRole) {
                                                d.cols = 1;
                                                d.aux0 = 1;
                                                d.flags = vm::SigmoidRouter;
                                                d.eps = 1.0f;
                                            } else {
                                                d.aux0 = m.moe.top_k;
                                                if (D.expert_gating == 2) {
                                                    d.flags |= vm::SigmoidRouter | (D.expert_norm ? uint32_t(vm::RouterNorm) : 0u);
                                                    d.eps = D.expert_scale;
                                                    if (const WeightRec* bw = m_resolve(ml.layer, "exp_probs_b.bias")) d.ptr3 = bw->va;
                                                }
                                            }
                                        } else if (opc == vm::ActMulQ8) {
                                            d.ptr0 = mR(0);
                                            d.ptr1 = mR(1);
                                            d.ptr2 = mW(0);
                                            d.ptr3 = mW(1);
                                            d.rows = 1;
                                            d.cols = static_cast<uint32_t>(mbytes(of.reads[0]) / 4);
                                        } else if (opc == vm::MoeExpertCombine) {
                                            d.ptr0 = mR(0);
                                            d.ptr1 = of.reads.size() >= 3 ? mR(2) : 0;
                                            d.ptr2 = mR(1);
                                            d.ptr3 = mW(0);
                                            d.aux0 = (of.reads.size() >= 3 && mbase(of.reads[1]) == "sw") ? 1u : m.moe.top_k;
                                            d.cols = m_E;
                                        } else if (opc == vm::ArResRmsQ8) {
                                            if (!wr) { mok = false; break; }
                                            d.ptr0 = mR(0);
                                            d.ptr1 = mR(1);
                                            d.ptr2 = wr->va;
                                            d.ptr3 = mW(0);
                                            d.ptr4 = mW(1);
                                            d.rows = 1;
                                            d.cols = m_E;
                                        } else if (opc == vm::ReduceArgmax) {
                                            vm::ArgmaxDesc ad{};
                                            ad.logits = mR(0);
                                            ad.rows = static_cast<uint32_t>(mbytes(of.reads[0]) / 4);
                                            if (const char* ev = std::getenv("VEGAJET_FR_SPEC_ROWS")) {
                                                uint32_t sl = static_cast<uint32_t>(std::max(0, std::atoi(ev))) & ~255u;
                                                if (sl >= 256u && sl < ad.rows) ad.rows = sl;
                                            }
                                            d.ptr0 = m_append_side(&ad, sizeof ad);
                                            mst->logits_va = ad.logits;
                                            mst->logits_n = ad.rows;
                                        } else {
                                            mok = false;
                                            break;
                                        }
                                        mprog.push_back(d);
                                        mmeta.push_back(bm);
                                    }
                                }
                                if (mok && !mprog.empty()) {
                                    mst->side_va = 0;  // offsets in mside start at 0
                                    mst->side_host = std::move(mside);
                                    mst->prog_host = std::move(mprog);
                                    mst->batch_op_meta = std::move(mmeta);
                                    mst->body_op_end = {m_body_end ? m_body_end : static_cast<uint32_t>(mst->prog_host.size())};
                                    // Locate final output.weight GEMV so 3-way sharded tropical head can take over its (hcq, hcs)
                                    for (uint32_t oi = mst->body_op_end[0]; oi < mst->prog_host.size(); ++oi) {
                                        if (mst->prog_host[oi].opcode == vm::GemvQ8Dp4a &&
                                            mst->prog_host[oi].cols == m_E &&
                                            mst->prog_host[oi].rows >= 10000u) {
                                            s.mtp.head_gemv_op_idx = oi;
                                            s.mtp.head_hcq_va = mst->prog_host[oi].ptr2;
                                            s.mtp.head_hcs_va = mst->prog_host[oi].ptr3;
                                        }
                                    }
                                    s.mtp.layer_id = mL;
                                    s.mtp.hc = m_hc;
                                    s.mtp.d_model = m_E;
                                    s.mtp.eps = D.rms_eps;
                                    s.mtp.enorm_va = w_enorm->va;
                                    s.mtp.hnorm_va = w_hnorm->va;
                                    s.mtp.eh_w_va = w_eh->va;
                                    s.mtp.eh_s_va = w_eh->scale_va;
                                    const auto dfmt = ex.formats().dense;
                                    s.mtp.eh_gemm_k = dfmt == quant::NativeFormat::VJ_Q4_DOT8
                                                          ? s.batch_k.gemm_q4
                                                          : (dfmt == quant::NativeFormat::VJ_Q4_A8 ? s.batch_k.gemm_w4a8
                                                                                                   : s.batch_k.gemm_q8);
                                    s.mtp.eh_sub4 = (dfmt == quant::NativeFormat::VJ_Q4_DOT8) ? 1u : 0u;
                                    s.mtp.eh_xd_mul = s.mtp.eh_sub4 ? 2u : 1u;
                                    s.mtp.emb_va = emb_va;
                                    s.mtp.cat_q_va = cq_va;
                                    s.mtp.cat_sc_va = cs_va;
                                    s.mtp.hid_va = mst->hc_va ? mst->hc_va : mst->x_va;
                                    s.mtp.st = std::move(mst);
                                    s.mtp.ready = true;
                                    std::fprintf(stderr,
                                                 "[vegajet] embedded MTP rank-0 ready: blk.%u (%zu ops, hc=%u, E=%u, M<=%u)\n",
                                                 mL, s.mtp.st->prog_host.size(), m_hc, m_E, s.mtp.st->batch_M);
                                }
                            }
                        }
                    }
                }
            }
        }
        if (const char* dd = std::getenv("VJ_VM_DUMP")) {  // diagnostics: every allocation and op pointer of this rank
            const std::string fn = std::string(dd) + "/rank" + std::to_string(rank) + ".txt";
            if (std::FILE* f = std::fopen(fn.c_str(), "w")) {
                const kfd::KfdArena& ar = be_->arena(rank);
                std::fprintf(f, "slab %llx +%llx\n", (unsigned long long)ar.slab.va, (unsigned long long)ar.slab.size);
                for (const auto& c : ar.chunks)
                    std::fprintf(f, "chunk %llx +%llx\n", (unsigned long long)c.va, (unsigned long long)c.size);
                const auto R = [&](const char* n, uint64_t va, uint64_t b) {
                    std::fprintf(f, "buf %s %llx +%llx\n", n, (unsigned long long)va, (unsigned long long)b);
                };
                R("io", s.io, sizeof(IoBlock));
                R("act", s.act, 0);
                R("values", s.values, s.values_bytes);
                R("side", s.side_va, s.side_host.size());
                R("programs", s.programs, s.prog_host.size() * sizeof(vm::VjVmOpDesc));
                R("kernargs", s.kernargs, s.kernarg_host.size());
                R("rx", s.rx, 0);
                R("flag", s.flag, 0);
                for (const auto& b : s.state) R(("state:" + b.name).c_str(), b.va, b.bytes);
                for (const auto& w : s.weights)
                    if (w.va) std::fprintf(f, "w %s %llx +%llx img %llx scale %llx\n", w.name.c_str(), (unsigned long long)w.va,
                                           (unsigned long long)w.bytes, (unsigned long long)w.image_bytes,
                                           (unsigned long long)w.scale_va);
                for (size_t i = 0; i < prog.size(); ++i) {
                    const auto& d = prog[i];
                    std::fprintf(f, "op %zu o%u r %u c %u f %x p %llx %llx %llx %llx %llx a %u\n", i, d.opcode,
                                 d.rows, d.cols, d.flags, (unsigned long long)d.ptr0, (unsigned long long)d.ptr1,
                                 (unsigned long long)d.ptr2, (unsigned long long)d.ptr3, (unsigned long long)d.ptr4, d.aux0);
                }
                std::fclose(f);
            }
        }
    }
    return true;
}

VmEngine::~VmEngine() {
    if (emb_fd_ >= 0) {
        ::close(emb_fd_);
        emb_fd_ = -1;
    }
    if (ple_.map) {
        tier::HostTable t;
        t.fd = ple_.fd;
        t.map = ple_.map;
        t.bytes = ple_.map_bytes;
        tier::unmap_host_table(&t);
    }
    if (eng_.map) {
        tier::HostTable t;
        t.fd = eng_.fd;
        t.map = eng_.map;
        t.bytes = eng_.map_bytes;
        tier::unmap_host_table(&t);
    }
}

bool VmEngine::setup_engram(const universal::Executor& ex, std::string* why) {
    const auto& d = ex.description();
    if (!d.engram.present() || d.table_layers.empty() || d.tables.empty()) return true;
    eng_.on = true;
    eng_.hash = d.engram;
    eng_.layers = d.table_layers;
    eng_.n_gram = d.dims.engram_ngram;
    eng_.n_cols = d.dims.ngram_lookups;
    eng_.n_head = eng_.n_cols / std::max(1u, eng_.n_gram - 1u);
    eng_.head_dim = d.dims.ple_dim;
    eng_.table = d.tables[0].tensor;
    WeightStreamer ws;
    std::string path, e;
    uint64_t off = 0;
    if (!ws.open(ex.artifact(), &e) || !ws.locate(eng_.table, &path, &off)) {
        if (why) *why = "Engram table " + eng_.table + ": " + (e.empty() ? std::string("not found") : e);
        return false;
    }
    const GgufTensorInfo* gi = ws.find(eng_.table);
    eng_.type = gi->type;
    eng_.rows = gi->ne[1];
    eng_.row_bytes = disk_row_bytes(gi->type, gi->ne[0]);
    tier::HostTable t;
    if (!eng_.row_bytes || gi->ne[0] != eng_.head_dim || !tier::map_host_table(path, &t, &e) ||
        off + eng_.rows * eng_.row_bytes > t.bytes) {
        if (why) *why = "Engram table " + eng_.table + " cannot be mapped: " + e;
        return false;
    }
    eng_.fd = t.fd;
    eng_.map = t.map;
    eng_.map_bytes = t.bytes;
    eng_.base = static_cast<const uint8_t*>(t.map) + off;
    return true;
}

// Host half of build_engram for one token: hash every injecting layer's lookups, gather + decode the rows from the
// mapped table, upload rows and validity to every rank of the replica.
bool VmEngine::engram_step(Replica& r, int32_t tok, uint32_t pos, std::string* why) {
    std::vector<int32_t> hist(r.history.rbegin(), r.history.rend());  // most recent first
    std::vector<int32_t> ids;
    std::vector<float> valid, rows(size_t(eng_.n_cols) * eng_.head_dim);
    for (size_t e = 0; e < eng_.layers.size(); ++e) {
        engram::hash_token(eng_.hash, static_cast<uint32_t>(e), eng_.n_gram, eng_.n_head, tok, pos, hist.data(),
                           static_cast<uint32_t>(hist.size()), &ids, &valid);
        for (uint32_t c = 0; c < eng_.n_cols; ++c) {
            const uint64_t row = static_cast<uint64_t>(ids[c]);
            if (row >= eng_.rows) {
                if (why) *why = "Engram row " + std::to_string(row) + " outside the table";
                return false;
            }
            if (!quant::DecoderRegistry::instance().decode_row_f32(static_cast<quant::DiskQuantType>(eng_.type),
                                                                    eng_.base + row * eng_.row_bytes,
                                                                    rows.data() + size_t(c) * eng_.head_dim, eng_.head_dim)) {
                if (why) *why = "Engram row decode failed";
                return false;
            }
        }
        for (size_t t = 0; t < r.ranks.size(); ++t)
            if (!be_->upload(r.ranks[t], r.st[t].engram_rows[e], rows.data(), rows.size() * 4, why) ||
                !be_->upload(r.ranks[t], r.st[t].engram_valid[e], valid.data(), valid.size() * 4, why))
                return false;
        if (e + 1 == eng_.layers.size()) {
            eng_.last_ids = ids;
            eng_.last_rows = rows;
            eng_.last_valid = valid;
        }
    }
    return true;
}

// qwen4exp PLE (core/vm_lower_qwen4exp.hpp): only when the plan reads $pe. The hash comes from the ple.* keys, the
// table stays host-mapped (never uploaded); the rows of each token are gathered and decoded on the host.
bool VmEngine::setup_ple(const universal::Executor& ex, std::string* why) {
    if (std::find(plan_.host_writes.begin(), plan_.host_writes.end(), "$pe") == plan_.host_writes.end()) return true;
    const auto& d = ex.description();
    const auto fail = [why](const std::string& w) {
        if (why) *why = "PLE: " + w;
        return false;
    };
    GgufFile g;
    if (!g.open(ex.artifact())) return fail("cannot read the GGUF header");
    uint64_t n = 0, per = 0, eos = 0;
    std::vector<int64_t> mult, offs, voc;
    if (!g.get_arch_u64("ple.ngram_size", n) || !g.get_arch_u64("ple.heads_per_ngram", per) ||
        !g.read_int_array(d.arch + ".ple.layer_multipliers", mult) || !g.read_int_array(d.arch + ".ple.head_offsets", offs) ||
        !g.read_int_array(d.arch + ".ple.head_vocab_sizes", voc))
        return fail("ple.ngram_size / heads_per_ngram / layer_multipliers / head_offsets / head_vocab_sizes missing");
    PleHost& p = ple_;
    p.hash.n_gram = static_cast<uint32_t>(n);
    p.hash.heads_per_gram = static_cast<uint32_t>(per);
    p.hash.eos = g.get_arch_u64("ple.eos_token_id", eos) ? static_cast<int64_t>(eos) : -1;
    for (int64_t v : mult) p.hash.mult.push_back(static_cast<uint64_t>(v));
    const size_t cols = n >= 2 ? size_t(n - 1) * per : 0;
    for (size_t c = 0; c < cols && c < offs.size() && c < voc.size(); ++c) {
        p.hash.offsets.push_back(static_cast<uint32_t>(offs[c]));
        p.hash.vocab.push_back(static_cast<uint32_t>(voc[c]));
    }
    if (!p.hash.valid() || cols * d.dims.ple_dim != uint64_t(d.dims.ngram_lookups) * d.dims.ple_dim)
        return fail("inconsistent n-gram hash metadata");
    p.dim = d.dims.ple_dim;
    WeightStreamer ws;
    std::string path, e;
    uint64_t off = 0;
    const std::string table = "per_layer_token_embd.weight";
    if (!ws.open(ex.artifact(), &e) || !ws.locate(table, &path, &off)) return fail(table + ": " + (e.empty() ? "not found" : e));
    const GgufTensorInfo* gi = ws.find(table);
    p.type = gi->type;
    p.rows = gi->ne[1];
    p.row_bytes = disk_row_bytes(gi->type, gi->ne[0]);
    tier::HostTable t;
    if (!p.row_bytes || gi->ne[0] != p.dim || !tier::map_host_table(path, &t, &e) || off + p.rows * p.row_bytes > t.bytes)
        return fail(table + " cannot be mapped: " + e);
    p.fd = t.fd;
    p.map = t.map;
    p.map_bytes = t.bytes;
    p.base = static_cast<const uint8_t*>(t.map) + off;
    p.on = true;
    return true;
}

// Host half of build_inp_ple for the token at `pos` (r.history holds it last): hash, gather, decode, upload $pe.
bool VmEngine::ple_step(Replica& r, uint32_t pos, std::string* why) {
    std::vector<int32_t> rows;
    if (pos >= r.history.size() || !vmplan::ple_rows(ple_.hash, r.history.data(), pos, &rows)) {
        if (why) *why = "PLE: n-gram rows of position " + std::to_string(pos) + " cannot be computed";
        return false;
    }
    std::vector<float> pe(rows.size() * ple_.dim);
    const auto& dec = quant::DecoderRegistry::instance();
    bool gathered = false;
    // VEGAJET_PLE_PREGATHER=1: one OpenMP gather of every n-gram row into the contiguous $pe buffer (the same
    // TokenMajor byte layout as the per-row decode below) for the row formats the gatherer understands. Any other
    // format, an out-of-range row or a gather error falls back to the reference loop, so the toggle cannot change
    // what is uploaded -- only how it is produced.
    if (vegajet::toggles::ple_pregather()) {
        vegajet::ple::RowFmt fmt = vegajet::ple::RowFmt::F32;
        bool supported = true;
        switch (static_cast<quant::DiskQuantType>(ple_.type)) {
            case quant::DiskQuantType::F32: fmt = vegajet::ple::RowFmt::F32; break;
            case quant::DiskQuantType::F16: fmt = vegajet::ple::RowFmt::F16; break;
            case quant::DiskQuantType::Q8_0: fmt = vegajet::ple::RowFmt::Q8_0; break;
            default: supported = false; break;
        }
        for (size_t c = 0; supported && c < rows.size(); ++c)
            if (rows[c] < 0 || static_cast<uint64_t>(rows[c]) >= ple_.rows) supported = false;
        supported = supported && ple_.rows <= 0xFFFFFFFFull;   // PleTables::vocab is 32-bit
        if (supported) {
            vegajet::ple::PleTables t;
            t.n_layers = 1;
            t.vocab = static_cast<uint32_t>(ple_.rows);
            t.dim = ple_.dim;
            t.fmt = fmt;
            t.layer.push_back(ple_.base);
            const std::vector<int32_t> tok(rows.begin(), rows.end());
            std::string err;
            gathered = vegajet::ple::pregather(t, tok.data(), static_cast<uint32_t>(tok.size()), pe.data(),
                                              vegajet::ple::Layout::TokenMajor, &err);
        }
    }
    if (!gathered) {
        for (size_t c = 0; c < rows.size(); ++c) {
            const uint64_t row = static_cast<uint64_t>(rows[c]);
            if (rows[c] < 0 || row >= ple_.rows ||
                !dec.decode_row_f32(static_cast<quant::DiskQuantType>(ple_.type), ple_.base + row * ple_.row_bytes,
                                    pe.data() + c * ple_.dim, ple_.dim)) {
                if (why) *why = "PLE row " + std::to_string(rows[c]) + " outside the table or undecodable";
                return false;
            }
        }
    }
    for (size_t t = 0; t < r.ranks.size(); ++t)
        if (r.st[t].pe_va && !be_->upload(r.ranks[t], r.st[t].pe_va, pe.data(), pe.size() * 4, why)) return false;
    return true;
}

bool VmEngine::reset_sequence(Replica& r, std::string* why) {
    r.history.clear();
    for (size_t t = 0; t < r.ranks.size(); ++t) {
        // The kernels wait on an EXACT sense match (vj_vm_straight.hip:99 `ld_u32_glc(&bar[16]) == sense`), so
        // putting the sense back to 0 at every reset makes each run's first barrier expect 1 -- precisely what the
        // previous run leaves behind whenever it used the slot an odd number of times. If the zero-upload of the bar
        // region then loses the race with the next dispatch, waiters are released before the other workgroups arrive
        // and consume half-written scratch silently (io.status stays 0, so nothing reports it). Keep the sequence
        // alternating across resets instead; it is primed once, when the arena is first zeroed.
        if (!r.st[t].bar_primed) {
            r.st[t].bar_sense = 0;
            r.st[t].bar_primed = true;
        }
        for (const auto& [va, bytes] : r.st[t].seq_regions) {
            const std::vector<uint8_t> zero(bytes, 0);
            if (!be_->upload(r.ranks[t], va, zero.data(), zero.size(), why)) return false;
        }
        if (t == 0 && r.st[0].mtp.ready && r.st[0].mtp.st) {
            for (const auto& [va, bytes] : r.st[0].mtp.st->seq_regions) {
                const std::vector<uint8_t> zero(bytes, 0);
                if (!be_->upload(r.ranks[0], va, zero.data(), zero.size(), why)) return false;
            }
        }
    }
    resets_.fetch_add(1);
    return true;
}

bool VmEngine::step(Replica& r, int32_t tok, uint32_t pos, int32_t* next, std::string* why, bool need_logits,
                    bool check_io) {
    using clk = std::chrono::steady_clock;
    const auto t_step0 = clk::now();
    if (pos == 0 && !reset_sequence(r, why)) return false;
    if (eng_.on) {
        if (!engram_step(r, tok, pos, why)) return false;
        r.history.push_back(tok);
    }
    if (ple_.on) {  // the history holds this token last before its n-gram rows are hashed
        if (!eng_.on) {
            if (r.history.size() > pos) r.history.resize(pos);
            r.history.push_back(tok);
        }
        if (!ple_step(r, pos, why)) return false;
    }
    for (size_t t = 0; t < r.ranks.size(); ++t) {  // position-dependent descriptor words for this token
        RankState& s = r.st[t];
        if (s.straight_all_attn) {
            // Fast path: pos is passed directly in kernarg+8 of vj_vm_gqa_straight -> ZERO PCIe uploads!
            for (size_t li = 0; li < s.launches.size() && li < s.launch_is_straight.size(); ++li) {
                if (s.launch_is_straight[li]) std::memcpy(s.kernarg_host.data() + li * kKernargBytes + 8, &pos, 4);
            }
            continue;
        }
        if (s.dyn.empty()) continue;
        auto& gprog = s.gpu_prog_host.empty() ? s.prog_host : s.gpu_prog_host;
        auto* prog = reinterpret_cast<uint8_t*>(gprog.data());
        bool prog_dirty = false, side_dirty = false;
        for (const auto& dy : s.dyn) {
            const uint32_t a = std::max<uint32_t>(dy.arg, 1);
            const uint32_t v = dy.kind == 0 ? pos : dy.kind == 1 ? pos + 1 : dy.kind == 2 ? (pos + a) / a : pos / a;
            std::memcpy((dy.side ? s.side_host.data() : prog) + dy.off, &v, 4);
            if (dy.side) side_dirty = true;
            else prog_dirty = true;
        }
        if (prog_dirty &&
            !be_->upload(r.ranks[t], s.programs, gprog.data(), gprog.size() * sizeof(vm::VjVmOpDesc), why))
            return false;
        if (side_dirty && !s.side_host.empty() &&
            !be_->upload(r.ranks[t], s.side_va, s.side_host.data(), s.side_host.size(), why))
            return false;
        if (s.straight_desc_va && !s.straight_pos_offs.empty()) {
            for (const uint64_t off : s.straight_pos_offs)
                std::memcpy(s.straight_desc_host.data() + off, &pos, 4);
            if (!be_->upload(r.ranks[t], s.straight_desc_va, s.straight_desc_host.data(),
                             s.straight_desc_host.size(), why))
                return false;
        }
    }
    if (be_->computes() && (r.st[0].x_va || r.st[0].hc_va)) {  // token boundary: the embedding row into $x, zeros into $res, on every rank (replicated)
        // the FP32 row decoded straight from its disk bytes via thread-safe pread (zero per-token fopen/fclose)
        const auto& dec = quant::DecoderRegistry::instance();
        const auto dt = static_cast<quant::DiskQuantType>(emb_type_);
        const uint64_t cols = emb_cols_, rb = emb_rb_;
        if (emb_fd_ < 0 || !rb || tok < 0 || uint64_t(tok) >= emb_rows_)
            return (why ? (*why = "embedding row " + std::to_string(tok) + " cannot be located", false) : false);
        r.emb_raw.resize(rb);
        r.emb_row.resize(cols);
        {
            const ssize_t got = ::pread(emb_fd_, r.emb_raw.data(), rb, static_cast<off_t>(emb_off_ + uint64_t(tok) * rb));
            if (got != static_cast<ssize_t>(rb) || !dec.decode_row_f32(dt, r.emb_raw.data(), r.emb_row.data(), cols))
                return (why ? (*why = "embedding row " + std::to_string(tok) + ": read / decode failed", false) : false);
        }
        if (r.emb_zeros.size() != cols) r.emb_zeros.assign(cols, 0.0f);
        // gated hyper-connections: $hc = hc identical copies of the embedding row (core/vm_lower_qwen4exp.hpp)
        if (r.st[0].hc_va) {
            const uint32_t hc_n = std::max(plan_hc_, 1u);
            r.emb_hc.resize(size_t(hc_n) * cols);
            for (uint32_t c = 0; c < hc_n; ++c)
                std::memcpy(r.emb_hc.data() + size_t(c) * cols, r.emb_row.data(), cols * 4);
        }
        for (size_t t = 0; t < r.ranks.size(); ++t) {
            if (r.st[t].x_va && (!be_->upload(r.ranks[t], r.st[t].x_va, r.emb_row.data(), cols * 4, why) ||
                                 (r.st[t].res_va && !be_->upload(r.ranks[t], r.st[t].res_va, r.emb_zeros.data(), cols * 4, why))))
                return false;
            if (r.st[t].hc_va && !be_->upload(r.ranks[t], r.st[t].hc_va, r.emb_hc.data(), r.emb_hc.size() * 4, why)) return false;
        }
    }
    for (size_t t = 0; t < r.ranks.size(); ++t) {
        RankState& st = r.st[t];
        if (!be_->computes() || pos == 0 || (opt_.cache_policy & 0x80000000u)) {
            IoBlock in{};  // token, position, next = -1, status cleared
            in.token = static_cast<int32_t>(tok);
            in.position = pos;
            in.next = -1;
            if (!be_->upload(r.ranks[t], st.io, &in, sizeof in, why)) return false;
        }
        uint32_t straight_epoch_base = 0;
        if (!st.ar_host.empty()) {  // AllReduce i of this token gets epoch base + i: unique, increasing, never 0
            if (st.straight_all_ar && be_->computes()) {
                // Zero-upload AR epoch fast path: pass (epoch_base << 2) | bar_sense directly in kernarg+12!
                straight_epoch_base = (st.epoch + 1u == 0u) ? 1u : (st.epoch + 1u);
                // Advance by an odd stride so (ep & 1) strictly alternates double-buffered BAR0 banks in vj_vm_head_straight!
                const uint32_t step_ep = static_cast<uint32_t>(st.ar_host.size()) + ((st.ar_host.size() & 1u) == 0u ? 1u : 0u);
                st.epoch += step_ep;
                if (st.epoch == 0u) st.epoch = 1u;
            } else {
                for (size_t i = 0; i < st.ar_host.size(); ++i) {
                    st.epoch = st.epoch + 1 == 0 ? 1 : st.epoch + 1;
                    st.ar_host[i].epoch = st.epoch;
                }
                if (!be_->upload(r.ranks[t], st.ar_va, st.ar_host.data(), st.ar_host.size() * sizeof(vmar::ArTileDesc), why))
                    return false;
            }
        }
        if (st.bar && be_->computes()) {
            // Alternate barrier sense (1 <-> 2) in kernarg cache_policy low 2 bits -> 0 B per-token bar zeroing upload!
            st.bar_sense = (st.bar_sense == 1u) ? 2u : 1u;
            const uint32_t cp_vm = (opt_.cache_policy & ~3u) | st.bar_sense;
            const uint32_t cp_st = (straight_epoch_base << 2) | st.bar_sense;
            for (size_t li = 0; li < st.launches.size(); ++li) {
                const uint32_t cp = (li < st.launch_is_straight.size() && st.launch_is_straight[li]) ? cp_st : cp_vm;
                std::memcpy(st.kernarg_host.data() + li * kKernargBytes + 12, &cp, 4);
            }
        }
    }
    const auto t_gpu0 = clk::now();
    if (std::getenv("VJ_VM_SYNC")) {  // diagnostics: one launch at a time on every rank, name the first that stalls
        std::map<std::string, std::pair<uint32_t, double>> by_k;
        for (size_t i = 0; i < r.st[0].launches.size(); ++i) {
            const auto tl0 = clk::now();
            for (size_t t = 0; t < r.ranks.size(); ++t) {
                const std::vector<kfd::TokenLaunch> one{r.st[t].launches[i]};
                const std::vector<uint8_t> ka(r.st[t].kernarg_host.begin() + i * kKernargBytes,
                                              r.st[t].kernarg_host.begin() + (i + 1) * kKernargBytes);
                if (!be_->submit_token(r.ranks[t], one, ka, why)) return false;
            }
            for (size_t t = 0; t < r.ranks.size(); ++t) {
                std::string w;
                const bool ok = be_->wait(r.ranks[t], &w);
                IoBlock io{};
                be_->download(r.ranks[t], &io, r.st[t].io, sizeof io, nullptr);
                if (!ok || io.status) {
                    if (why)
                        *why = "launch " + std::to_string(i) + "/" + std::to_string(r.st[0].launches.size()) + " (" +
                               vmplan::kernel_name(plan_.launches[i].kernel) + ", layer " +
                               std::to_string(plan_.launches[i].layer) + ") rank " + std::to_string(t) +
                               (ok ? "" : " stalled: " + w) + " status " + std::to_string(io.status);
                    return false;
                }
            }
            const double lms = std::chrono::duration<double, std::milli>(clk::now() - tl0).count();
            auto& bk = by_k[vmplan::kernel_name(plan_.launches[i].kernel)];
            bk.first += 1;
            bk.second += lms;
            if (const char* tf = std::getenv("VJ_VM_TRACE"); tf && i < r.st[0].launch_writes.size()) {
                // rank 0's values written by launch i, as FP32: count, sum, sum |x|, x[0] (compare with a reference trace)
                if (std::FILE* f = std::fopen(tf, "a")) {
                    for (const auto& w : r.st[0].launch_writes[i]) {
                        const uint64_t n = std::min<uint64_t>(w.bytes / 4, 1u << 20);
                        std::vector<float> v(n);
                        if (!n || !be_->download(r.ranks[0], v.data(), w.va, n * 4, nullptr)) continue;
                        double sum = 0, abs_sum = 0;
                        for (float x : v) sum += x, abs_sum += std::fabs(x);
                        std::fprintf(f, "pos %u launch %zu %s layer %d %s n %llu sum %.6f abs %.6f x0 %.6f\n", pos, i,
                                     vmplan::kernel_name(plan_.launches[i].kernel), plan_.launches[i].layer,
                                     w.name.c_str(), (unsigned long long)n, sum, abs_sum, v[0]);
                    }
                    std::fclose(f);
                }
            }
        }
        if (pos == 0) {
            std::fprintf(stderr, "[vegajet] sync_breakdown pos=0:");
            for (const auto& [kn, p] : by_k)
                std::fprintf(stderr, " %s(%ux)=%.2fms", kn.c_str(), p.first, p.second);
            std::fprintf(stderr, "\n");
        }
    } else {
        const bool skip_head = !need_logits && be_->computes() && plan_.launches.size() > 1 &&
                               plan_.launches.back().layer < 0 &&
                               r.st[0].launches.size() >= plan_.launches.size();
        for (size_t t = 0; t < r.ranks.size(); ++t) {
            if (skip_head) {
                const size_t n_sub = r.st[t].launches.size() - 1;
                const std::vector<kfd::TokenLaunch> body(r.st[t].launches.begin(),
                                                         r.st[t].launches.begin() + static_cast<std::ptrdiff_t>(n_sub));
                const std::vector<uint8_t> ka(r.st[t].kernarg_host.begin(),
                                              r.st[t].kernarg_host.begin() + static_cast<std::ptrdiff_t>(n_sub * kKernargBytes));
                if (!be_->submit_token(r.ranks[t], body, ka, why)) return false;
            } else {
                if (!be_->submit_token(r.ranks[t], r.st[t].launches, r.st[t].kernarg_host, why)) return false;
            }
        }
        for (size_t t = 0; t < r.ranks.size(); ++t)
            if (!be_->wait(r.ranks[t], why)) return false;
    }
    const auto t_gpu1 = clk::now();
    if (!need_logits && !check_io && be_->computes()) {
        *next = -1;
        return true;
    }
    IoBlock io;
    if (!be_->download(r.ranks[0], &io, r.st[0].io, sizeof io, why)) return false;
    if ((opt_.cache_policy & 0x80000000u) && pos <= 1) {
        static const char* kBN[10] = {"GridBar", "GemvQ8", "GemvQ4", "GemvSub4/IQ", "RouterTopK",
                                      "ActMul", "MoeComb", "ArTile", "Norm/HC/Q", "Other"};
        std::fprintf(stderr, "[vegajet] op_profile(ms) pos=%u:", pos);
        for (int b = 0; b < 10; ++b)
            std::fprintf(stderr, " %s=%.2f", kBN[b], double(io.reserved[b]) / 25000.0);
        std::fprintf(stderr, "\n");
    }
    if (io.status) {
        if (why) *why = "kernel status " + std::to_string(io.status) + (io.status & 2 ? " (AllReduce timeout)" : " (bad descriptor)");
        return false;
    }
    static const bool topk_dump = std::getenv("VJ_TOPK_DUMP") != nullptr;  // diagnostics: rank 0's top-5 logits per step
    if (topk_dump && r.st[0].logits_va && r.st[0].logits_n) {
        std::vector<float> lg(r.st[0].logits_n);
        if (be_->download(r.ranks[0], lg.data(), r.st[0].logits_va, lg.size() * 4, why)) {
            std::vector<uint32_t> ix(lg.size());
            for (uint32_t i = 0; i < ix.size(); ++i) ix[i] = i;
            const size_t k = std::min<size_t>(5, ix.size());
            std::partial_sort(ix.begin(), ix.begin() + static_cast<std::ptrdiff_t>(k), ix.end(),
                              [&](uint32_t a, uint32_t b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
            std::fprintf(stderr, "[vegajet] TOPK");
            for (size_t i = 0; i < k; ++i) std::fprintf(stderr, " %u:%.4f", ix[i], static_cast<double>(lg[ix[i]]));
            std::fprintf(stderr, "\n");
        }
    }
    if (be_->computes() && r.st[0].logits_va && r.st[0].logits_n) {  // the head is replicated: rank 0's logits, greedy argmax
        if (!need_logits) {
            *next = -1;
            return true;
        }
        if (r.st[0].has_device_argmax && io.next >= 0) {
            if (r.ranks.size() > 1 && r.st[0].head_sharded && !r.st[0].has_device_tropical_argmax) {
                static_assert(offsetof(IoBlock, reserved) + 11 * sizeof(uint32_t) - offsetof(IoBlock, next) == 52,
                              "IoBlock::reserved[11] must be +52 bytes from IoBlock::next");
                float best_v = -3.402823466e+38f;
                std::memcpy(&best_v, &io.reserved[11], sizeof best_v);
                int32_t best_i = io.next;
                for (size_t t = 1; t < r.ranks.size(); ++t) {
                    IoBlock iot{};
                    if (!be_->download(r.ranks[t], &iot, r.st[t].io, sizeof iot, why)) return false;
                    if (iot.status) {
                        if (why) *why = "kernel status " + std::to_string(iot.status);
                        return false;
                    }
                    float tv = -3.402823466e+38f;
                    std::memcpy(&tv, &iot.reserved[11], sizeof tv);
                    if (tv > best_v || (tv == best_v && iot.next < best_i)) {
                        best_v = tv;
                        best_i = iot.next;
                    }
                }
                *next = best_i;
            } else {
                *next = io.next;
            }
        } else {
            std::vector<float> lg(r.st[0].logits_n);
            if (!be_->download(r.ranks[0], lg.data(), r.st[0].logits_va, lg.size() * 4, why)) return false;
            size_t best = 0;
            for (size_t i = 1; i < lg.size(); ++i)
                if (lg[i] > lg[best]) best = i;  // ties -> the lower id (llama.cpp greedy)
            *next = static_cast<int32_t>(best);
        }
        if (std::getenv("VJ_VM_PROFILE") && (pos <= 2 || pos == 7 || pos == 8)) {
            const auto t_end = clk::now();
            const double prep = std::chrono::duration<double, std::milli>(t_gpu0 - t_step0).count();
            const double gpu = std::chrono::duration<double, std::milli>(t_gpu1 - t_gpu0).count();
            const double down = std::chrono::duration<double, std::milli>(t_end - t_gpu1).count();
            std::fprintf(stderr, "[vegajet] step_profile pos=%u prep=%.2fms gpu=%.2fms down=%.2fms total=%.2fms\n",
                         pos, prep, gpu, down, prep + gpu + down);
        }
        if (std::getenv("VJ_VM_SUBPROF") && pos == 8) {
            for (size_t t = 0; t < r.ranks.size(); ++t) {
                if (!r.st[t].batch_toks_va) continue;
                uint64_t ts[48]{};
                if (be_->download(r.ranks[t], ts, r.st[t].batch_toks_va, sizeof(ts), why)) {
                    auto us = [](uint64_t a, uint64_t b) -> double { return (b > a) ? double(b - a) / 100.0 : 0.0; };
                    std::fprintf(stderr,
                        "[vegajet] SUBPROF GPU%zu GDN(L0,us): norm0=%.1f hc_dn0=%.1f hc_up0=%.1f qkvz_ba=%.1f conv=%.1f delta=%.1f gnorm=%.1f ssm_out=%.1f ar=%.1f post_norm=%.1f hc_dn1=%.1f hc_up1=%.1f | tot=%.1f\n",
                        t, us(ts[0], ts[1]), us(ts[1], ts[2]), us(ts[2], ts[3]), us(ts[3], ts[4]),
                        us(ts[4], ts[5]), us(ts[5], ts[6]), us(ts[6], ts[7]), us(ts[7], ts[8]),
                        us(ts[8], ts[9]), us(ts[9], ts[11]), us(ts[11], ts[12]), us(ts[12], ts[13]), us(ts[0], ts[13]));
                    const uint64_t* g = ts + 16;
                    std::fprintf(stderr,
                        "[vegajet] SUBPROF GPU%zu GQA(L3,us): norm0=%.1f hc_dn0=%.1f hc_up0=%.1f qkv=%.1f qknorm=%.1f kvst=%.1f flash=%.1f gnorm=%.1f o_proj=%.1f ar=%.1f post_norm=%.1f hc_dn1=%.1f hc_up1=%.1f | tot=%.1f\n",
                        t, us(g[0], g[1]), us(g[1], g[2]), us(g[2], g[3]), us(g[3], g[4]),
                        us(g[4], g[5]), us(g[5], g[6]), us(g[6], g[7]), us(g[7], g[8]),
                        us(g[8], g[9]), us(g[9], g[10]), us(g[10], g[11]), us(g[11], g[12]), us(g[12], g[13]), us(g[0], g[13]));
                    const uint64_t* m = ts + 32;
                    std::fprintf(stderr,
                        "[vegajet] SUBPROF GPU%zu MOE(L0,us): rtr=%.1f topk=%.1f gate_up=%.1f quant=%.1f down=%.1f ar_post=%.1f | tot=%.1f | gap_gdn0_moe0=%.1f span_L0_L2=%.1f\n",
                        t, us(m[0], m[6]), us(m[6], m[1]), us(m[1], m[2]), us(m[2], m[3]), us(m[3], m[4]), us(m[4], m[5]), us(m[0], m[5]),
                        us(ts[13], m[0]), us(ts[0], g[0]));
                }
            }
        }
        return true;
    }
    *next = io.next;
    return true;
}

bool VmEngine::snapshot_recurrent(Replica& r, std::vector<std::vector<std::vector<uint8_t>>>* snap, std::string* why) {
    bool gpu_ok = be_->computes() && !r.st.empty();
    for (size_t t = 0; gpu_ok && t < r.ranks.size(); ++t)
        if (!r.st[t].batch_k.memcpy_u32 || r.st[t].recurrent_snap_vas.size() != r.st[t].recurrent_regions.size())
            gpu_ok = false;
    if (gpu_ok) {
        for (size_t t = 0; t < r.ranks.size(); ++t) {
            const auto& regs = r.st[t].recurrent_regions;
            const auto& snaps = r.st[t].recurrent_snap_vas;
            std::vector<BatchDispatch> ds;
            ds.reserve(regs.size());
            for (size_t j = 0; j < regs.size(); ++j) {
                const uint64_t n_u32 = regs[j].second / 4ull;
                if (!n_u32) continue;
                BatchDispatch bd{};
                bd.kernel_object = r.st[t].batch_k.memcpy_u32;
                bd.grid_x = static_cast<uint32_t>((n_u32 + 255ull) / 256ull) * 256u;
                std::memcpy(bd.kernarg + 0, &snaps[j], 8);
                std::memcpy(bd.kernarg + 8, &regs[j].first, 8);
                std::memcpy(bd.kernarg + 16, &n_u32, 8);
                bd.kernarg_bytes = 24;
                ds.push_back(bd);
            }
            if (!ds.empty() && !be_->submit_batch_dispatches(r.ranks[t], ds, why)) return false;
        }
        for (size_t t = 0; t < r.ranks.size(); ++t)
            if (!r.st[t].recurrent_regions.empty() && !be_->wait(r.ranks[t], why)) return false;
        return true;
    }
    snap->assign(r.ranks.size(), {});
    for (size_t t = 0; t < r.ranks.size(); ++t) {
        const auto& regs = r.st[t].recurrent_regions;
        (*snap)[t].resize(regs.size());
        for (size_t j = 0; j < regs.size(); ++j) {
            const auto& [va, bytes] = regs[j];
            (*snap)[t][j].resize(bytes);
            if (!be_->download(r.ranks[t], (*snap)[t][j].data(), va, bytes, why)) return false;
        }
    }
    return true;
}

bool VmEngine::restore_recurrent(Replica& r, const std::vector<std::vector<std::vector<uint8_t>>>& snap,
                                 std::string* why) {
    bool gpu_ok = be_->computes() && !r.st.empty();
    for (size_t t = 0; gpu_ok && t < r.ranks.size(); ++t)
        if (!r.st[t].batch_k.memcpy_u32 || r.st[t].recurrent_snap_vas.size() != r.st[t].recurrent_regions.size())
            gpu_ok = false;
    if (gpu_ok) {
        for (size_t t = 0; t < r.ranks.size(); ++t) {
            const auto& regs = r.st[t].recurrent_regions;
            const auto& snaps = r.st[t].recurrent_snap_vas;
            std::vector<BatchDispatch> ds;
            ds.reserve(regs.size());
            for (size_t j = 0; j < regs.size(); ++j) {
                const uint64_t n_u32 = regs[j].second / 4ull;
                if (!n_u32) continue;
                BatchDispatch bd{};
                bd.kernel_object = r.st[t].batch_k.memcpy_u32;
                bd.grid_x = static_cast<uint32_t>((n_u32 + 255ull) / 256ull) * 256u;
                std::memcpy(bd.kernarg + 0, &regs[j].first, 8);
                std::memcpy(bd.kernarg + 8, &snaps[j], 8);
                std::memcpy(bd.kernarg + 16, &n_u32, 8);
                bd.kernarg_bytes = 24;
                ds.push_back(bd);
            }
            if (!ds.empty() && !be_->submit_batch_dispatches(r.ranks[t], ds, why)) return false;
        }
        for (size_t t = 0; t < r.ranks.size(); ++t)
            if (!r.st[t].recurrent_regions.empty() && !be_->wait(r.ranks[t], why)) return false;
        return true;
    }
    for (size_t t = 0; t < r.ranks.size() && t < snap.size(); ++t) {
        const auto& regs = r.st[t].recurrent_regions;
        for (size_t j = 0; j < regs.size() && j < snap[t].size(); ++j) {
            const auto& [va, bytes] = regs[j];
            if (!be_->upload(r.ranks[t], va, snap[t][j].data(), bytes, why)) return false;
        }
    }
    return true;
}

bool VmEngine::restore_recurrent_slot(Replica& r, uint32_t slot, std::string* why, bool skip_gdn_state) {
    if (slot >= RankState::kMaxVerifySnap) return (why ? (*why = "restore_recurrent_slot: slot out of range", false) : false);
    for (size_t t = 0; t < r.ranks.size(); ++t) {
        const auto& regs = r.st[t].recurrent_regions;
        const auto& is_gdn = r.st[t].recurrent_is_gdn_state;
        const auto& snaps = r.st[t].recurrent_snap_vas;
        if (!r.st[t].batch_k.memcpy_u32 || snaps.size() != regs.size())
            return (why ? (*why = "restore_recurrent_slot: GPU snapshot buffers unavailable", false) : false);
        std::vector<BatchDispatch> ds;
        ds.reserve(regs.size());
        for (size_t j = 0; j < regs.size(); ++j) {
            if (skip_gdn_state && j < is_gdn.size() && is_gdn[j]) continue;
            const uint64_t n_u32 = regs[j].second / 4ull;
            if (!n_u32) continue;
            const uint64_t src_va = snaps[j] + uint64_t(slot) * regs[j].second;
            BatchDispatch bd{};
            bd.kernel_object = r.st[t].batch_k.memcpy_u32;
            bd.grid_x = static_cast<uint32_t>((n_u32 + 255ull) / 256ull) * 256u;
            std::memcpy(bd.kernarg + 0, &regs[j].first, 8);
            std::memcpy(bd.kernarg + 8, &src_va, 8);
            std::memcpy(bd.kernarg + 16, &n_u32, 8);
            bd.kernarg_bytes = 24;
            ds.push_back(bd);
        }
        if (!ds.empty() && !be_->submit_batch_dispatches(r.ranks[t], ds, why)) return false;
    }
    for (size_t t = 0; t < r.ranks.size(); ++t)
        if (!r.st[t].recurrent_regions.empty() && !be_->wait(r.ranks[t], why)) return false;
    return true;
}

bool VmEngine::commit_eq3_gdn(Replica& r, uint32_t M, uint32_t commit_a, std::string* why) {
    if (commit_a == 0u || M == 0u || M > kEq3TreeNodes) return true;
    for (size_t t = 0; t < r.ranks.size(); ++t) {
        const RankState& s = r.st[t];
        const uint64_t ko = s.batch_k.gdn_tree_commit;
        if (!ko) continue;
        std::vector<BatchDispatch> ds;
        ds.reserve(s.eq3_tree.size());
        for (const auto& [state_va, eq3] : s.eq3_tree) {
            if (!eq3.launchable || !eq3.desc_va) continue;
            vm::VjVmTreeDesc td{};
            td.tree_pa_ptr = eq3.pa_va;
            td.gdn_tape_ptr = eq3.tape_va;
            td.batch_tokens = M;
            td.split_k_parts = 1;
            td.row_global_offset = 0;
            td.commit_node_a = commit_a;
            td.commit_mode = 0;
            td.reserved = 0;
            if (!be_->upload(r.ranks[t], eq3.desc_va, &td, sizeof td, why)) return false;
            BatchDispatch bd{};
            bd.barrier = false;
            bd.kernel_object = ko;
            bd.grid_x = vmspec::kWgs * vmspec::kThreads;
            bd.grid_y = 1;
            std::memcpy(bd.kernarg, &eq3.plan_va, 8);
            bd.kernarg_bytes = 8;
            ds.push_back(bd);
        }
        if (!ds.empty() && !be_->submit_batch_dispatches(r.ranks[t], ds, why)) return false;
    }
    for (size_t t = 0; t < r.ranks.size(); ++t)
        if (!r.st[t].eq3_tree.empty() && !be_->wait(r.ranks[t], why)) return false;
    return true;
}

bool VmEngine::step_batch(Replica& r, int32_t root_tok, const std::vector<int32_t>& draft, uint32_t pos0,
                          std::vector<int32_t>* accepted_out, int32_t* bonus_out, std::string* why) {
    accepted_out->clear();
    // LumoTree recurrent-state ring: snapshot ONLY the small GDN/PLE recurrent_regions (never the KV cache).
    std::vector<std::vector<std::vector<uint8_t>>> lumo_snap;
    const bool use_ring = be_->computes() && !r.st.empty() && !r.st[0].recurrent_regions.empty();
    const uint32_t M = static_cast<uint32_t>(1u + draft.size());
    const bool use_batch_verify = be_->computes() && !r.st.empty() && r.st[0].batch_eligible && M >= 2u &&
                                  M <= r.st[0].batch_M && std::getenv("VEGAJET_BATCH_VERIFY_OFF") == nullptr;
    if (use_batch_verify) {
        const bool fast_slots = use_ring && (M - 1u) <= RankState::kMaxVerifySnap &&
                                !r.st[0].recurrent_snap_map.empty() && r.st[0].batch_k.memcpy_u32;
        if (use_ring && !fast_slots && !snapshot_recurrent(r, &lumo_snap, why)) return false;
        std::vector<int32_t> toks;
        toks.reserve(M);
        toks.push_back(root_tok);
        toks.insert(toks.end(), draft.begin(), draft.end());
        std::vector<int32_t> preds(M, -1);
        const bool use_verify_super = (M <= 12u) && r.st[0].verify_eligible &&
                                      std::getenv("VEGAJET_VERIFY_SUPER_OFF") == nullptr;
        const bool use_eq3 = eq3_gdn_ && !use_verify_super && fast_slots && M <= kEq3TreeNodes &&
                             r.st[0].batch_k.gdn_tree_norm && r.st[0].batch_k.gdn_tree_verify &&
                             r.st[0].batch_k.gdn_tree_commit && !r.st[0].eq3_tree.empty();
        const bool ok = use_verify_super
                            ? verify_batch(r, toks.data(), pos0, M, preds.data(), /*save_verify_snaps=*/fast_slots, why)
                            : prefill_chunk(r, toks.data(), pos0, M, why, preds.data(),
                                            /*save_verify_snaps=*/fast_slots, /*use_eq3_verify=*/use_eq3);
        if (!ok) {
            if (use_ring && !fast_slots && !lumo_snap.empty()) restore_recurrent(r, lumo_snap, nullptr);
            return false;
        }
        size_t acc = 0;
        while (acc < draft.size() && preds[acc] == draft[acc]) {
            accepted_out->push_back(draft[acc]);
            ++acc;
        }
        *bonus_out = preds[acc];
        // LumoTree rollback / Eq3 deferred commit:
        //   - Eq3: S_0 stayed frozen during verify; commit node a = 1 + acc via Mode B, and restore only
        //     non-gdn_state recurrent regions (conv_ring / ple_hist) if acc < draft.size().
        //   - Baseline: if acc < draft.size(), restore post-m slot `acc`.
        if (use_eq3) {
            if (!commit_eq3_gdn(r, M, static_cast<uint32_t>(1u + acc), why)) return false;
            if (use_ring && acc < draft.size()) {
                if (!restore_recurrent_slot(r, static_cast<uint32_t>(acc), why, /*skip_gdn_state=*/true)) return false;
            }
        } else if (use_ring && acc < draft.size()) {
            if (fast_slots) {
                if (!restore_recurrent_slot(r, static_cast<uint32_t>(acc), why)) return false;
            } else {
                if (!restore_recurrent(r, lumo_snap, why)) return false;
                if (!prefill_chunk(r, toks.data(), pos0, static_cast<uint32_t>(1u + acc), why, nullptr)) return false;
            }
        }
        return true;
    }
    int32_t pred = -1;
    if (!step(r, root_tok, pos0, &pred, why, true, true)) return false;
    uint32_t pos = pos0 + 1;
    for (size_t j = 0; j < draft.size(); ++j) {
        if (pred != draft[j]) break;
        if (use_ring && lumo_snap.empty()) {
            if (!snapshot_recurrent(r, &lumo_snap, why)) return false;
        }
        accepted_out->push_back(draft[j]);
        if (!step(r, draft[j], pos++, &pred, why, true, true)) {
            if (use_ring && !lumo_snap.empty()) restore_recurrent(r, lumo_snap, nullptr);
            return false;
        }
    }
    *bonus_out = pred;
    return true;
}

namespace {
struct ArgPack {
    uint8_t* dst;
    uint32_t off = 0;
    template <class T>
    void push(T v) {
        const uint32_t a = static_cast<uint32_t>(alignof(T));
        off = (off + a - 1u) & ~(a - 1u);
        std::memcpy(dst + off, &v, sizeof(T));
        off += sizeof(T);
    }
};
}  // namespace

bool VmEngine::verify_batch(Replica& r, const int32_t* toks, uint32_t pos0, uint32_t M, int32_t* preds_out,
                            bool save_verify_snaps, std::string* why) {
    if (M == 0u || M > 12u) return (why ? (*why = "verify_batch: invalid M", false) : false);
    const auto bva_of = [](const RankState& s, uint64_t va) -> uint64_t {
        if (!va || va < s.values || va >= s.values + s.values_bytes) return va;
        return s.batch_values + (va - s.values) * s.batch_M;
    };
    const auto& dec = quant::DecoderRegistry::instance();
    const auto dt = static_cast<quant::DiskQuantType>(emb_type_);
    const uint64_t cols = emb_cols_, rb = emb_rb_;
    if (emb_fd_ < 0 || !rb) return (why ? (*why = "verify_batch: embedding not open", false) : false);
    const uint32_t hc_n = r.st[0].hc_va ? std::max(plan_hc_, 1u) : 1u;
    r.emb_raw.resize(rb);
    std::vector<float> rows_x(size_t(M) * cols);
    std::vector<float> rows_hc(r.st[0].hc_va ? size_t(M) * hc_n * cols : 0);
    for (uint32_t m = 0; m < M; ++m) {
        const int32_t tok = toks[m];
        if (tok < 0 || uint64_t(tok) >= emb_rows_)
            return (why ? (*why = "verify_batch: token out of range", false) : false);
        const ssize_t got = ::pread(emb_fd_, r.emb_raw.data(), rb, static_cast<off_t>(emb_off_ + uint64_t(tok) * rb));
        float* dst_row = rows_x.data() + size_t(m) * cols;
        if (got != static_cast<ssize_t>(rb) || !dec.decode_row_f32(dt, r.emb_raw.data(), dst_row, cols))
            return (why ? (*why = "verify_batch: embedding decode failed", false) : false);
        if (r.st[0].hc_va) {
            for (uint32_t c = 0; c < hc_n; ++c)
                std::memcpy(rows_hc.data() + (size_t(m) * hc_n + c) * cols, dst_row, cols * 4);
        }
    }
    const std::vector<float> zeros_res(r.st[0].res_va ? size_t(M) * cols : 0, 0.0f);
    std::vector<float> rows_pe;
    if (ple_.on) {
        if (r.history.size() > pos0) r.history.resize(pos0);
        r.history.insert(r.history.end(), toks, toks + M);
        std::vector<int32_t> prow;
        for (uint32_t m = 0; m < M; ++m) {
            if (!vmplan::ple_rows(ple_.hash, r.history.data(), pos0 + m, &prow))
                return (why ? (*why = "verify_batch PLE: n-gram rows failed", false) : false);
            const size_t stride = prow.size() * ple_.dim;
            if (m == 0) rows_pe.resize(size_t(M) * stride);
            for (size_t c = 0; c < prow.size(); ++c) {
                const uint64_t row = static_cast<uint64_t>(prow[c]);
                if (prow[c] < 0 || row >= ple_.rows ||
                    !dec.decode_row_f32(static_cast<quant::DiskQuantType>(ple_.type), ple_.base + row * ple_.row_bytes,
                                        rows_pe.data() + size_t(m) * stride + c * ple_.dim, ple_.dim))
                    return (why ? (*why = "verify_batch PLE: row decode failed", false) : false);
            }
        }
    }
    for (size_t t = 0; t < r.ranks.size(); ++t) {
        RankState& s = r.st[t];
        if (s.x_va && !be_->upload(r.ranks[t], bva_of(s, s.x_va), rows_x.data(), rows_x.size() * 4, why)) return false;
        if (s.res_va && !be_->upload(r.ranks[t], bva_of(s, s.res_va), zeros_res.data(), zeros_res.size() * 4, why))
            return false;
        if (s.hc_va && !be_->upload(r.ranks[t], bva_of(s, s.hc_va), rows_hc.data(), rows_hc.size() * 4, why))
            return false;
        if (ple_.on && s.pe_va && !rows_pe.empty() &&
            !be_->upload(r.ranks[t], bva_of(s, s.pe_va), rows_pe.data(), rows_pe.size() * 4, why))
            return false;
        if (!s.ar_host.empty()) {
            std::vector<vmar::ArTileDesc> bar_host = s.ar_host;
            for (size_t ai = 0; ai < bar_host.size(); ++ai) {
                s.epoch = (s.epoch + 1 == 0) ? 1 : (s.epoch + 1);
                bar_host[ai].epoch = s.epoch;
                bar_host[ai].partial = bva_of(s, s.ar_host[ai].partial);
                bar_host[ai].out = bva_of(s, s.ar_host[ai].out);
                bar_host[ai].rows = s.ar_host[ai].rows * M;
                const uint32_t min_tr = (bar_host[ai].rows + 63u) / 64u;
                bar_host[ai].tile_rows = std::max<uint32_t>(2048u, (min_tr + 255u) & ~255u);
                if (opt_.cache_policy & 0x40000000u) bar_host[ai].reserved[0] |= vmar::kArFlagFp16Wire;
                else bar_host[ai].reserved[0] &= ~vmar::kArFlagFp16Wire;
                bar_host[ai].reserved[1] = bar_host[ai].rows;
                const uint64_t wire_b = (bar_host[ai].reserved[0] & vmar::kArFlagFp16Wire) ? 2ull : 4ull;
                if (s.rx_bytes && uint64_t(bar_host[ai].rows) * 2ull * r.ranks.size() * wire_b > s.rx_bytes) {
                    if (why) *why = "verify_batch: AR payload exceeds RX buffer";
                    return false;
                }
            }
            if (!be_->upload(r.ranks[t], s.batch_ar_va, bar_host.data(), bar_host.size() * sizeof(vmar::ArTileDesc), why))
                return false;
        }
        s.bar_sense = (s.bar_sense == 1u) ? 2u : 1u;
        const uint32_t cfg = (s.bar_sense & 3u) | (save_verify_snaps ? 4u : 0u);
        for (auto& bd : s.verify_dispatches) {
            std::memcpy(bd.kernarg + 20, &M, 4);
            std::memcpy(bd.kernarg + 24, &pos0, 4);
            std::memcpy(bd.kernarg + 28, &cfg, 4);
        }
        if (!be_->submit_batch_dispatches(r.ranks[t], s.verify_dispatches, why)) return false;
    }
    for (size_t t = 0; t < r.ranks.size(); ++t)
        if (!be_->wait(r.ranks[t], why)) return false;
    IoBlock io{};
    if (!be_->download(r.ranks[0], &io, r.st[0].io, sizeof io, why)) return false;
    if (io.status) {
        if (why) *why = "verify_batch kernel status " + std::to_string(io.status);
        return false;
    }
    if (preds_out) {
        std::vector<uint32_t> pairs(size_t(M) * 2u, 0u);
        if (!be_->download(r.ranks[0], pairs.data(), r.st[0].batch_toks_va, pairs.size() * sizeof(uint32_t), why))
            return false;
        if (r.ranks.size() > 1 && r.st[0].head_sharded) {
            std::vector<uint32_t> tp_pairs(size_t(M) * 2u, 0u);
            for (size_t t = 1; t < r.ranks.size(); ++t) {
                if (!be_->download(r.ranks[t], tp_pairs.data(), r.st[t].batch_toks_va,
                                   tp_pairs.size() * sizeof(uint32_t), why))
                    return false;
                for (uint32_t m = 0; m < M; ++m) {
                    float bv = 0.0f, tv = 0.0f;
                    std::memcpy(&bv, &pairs[2u * m + 1u], 4);
                    std::memcpy(&tv, &tp_pairs[2u * m + 1u], 4);
                    if (tv > bv || (tv == bv && tp_pairs[2u * m] < pairs[2u * m])) {
                        pairs[2u * m] = tp_pairs[2u * m];
                        pairs[2u * m + 1u] = tp_pairs[2u * m + 1u];
                    }
                }
            }
        }
        for (uint32_t m = 0; m < M; ++m) preds_out[m] = static_cast<int32_t>(pairs[2u * m]);
    }
    return true;
}

bool VmEngine::prefill_chunk(Replica& r, const int32_t* toks, uint32_t pos0, uint32_t M, std::string* why,
                             int32_t* preds_out, bool save_verify_snaps, bool use_eq3_verify) {
    if (M == 0) return true;
    const auto bva_of = [](const RankState& s, uint64_t va, uint32_t sub_off = 0) -> uint64_t {
        if (!va || va < s.values || va >= s.values + s.values_bytes) return va;
        const uint64_t base = va - sub_off;
        return s.batch_values + (base - s.values) * s.batch_M + sub_off;
    };

    // Decode all M prompt embeddings once on host and upload [M][cols] (or [M][hc][cols]) to every rank.
    const auto& dec = quant::DecoderRegistry::instance();
    const auto dt = static_cast<quant::DiskQuantType>(emb_type_);
    const uint64_t cols = emb_cols_, rb = emb_rb_;
    if (emb_fd_ < 0 || !rb) return (why ? (*why = "prefill_chunk: embedding not open", false) : false);
    const uint32_t hc_n = r.st[0].hc_va ? std::max(plan_hc_, 1u) : 1u;
    std::vector<uint8_t> raw(rb);
    std::vector<float> rows_x(size_t(M) * cols);
    std::vector<float> rows_hc(r.st[0].hc_va ? size_t(M) * hc_n * cols : 0);
    for (uint32_t m = 0; m < M; ++m) {
        const int32_t tok = toks[m];
        if (tok < 0 || uint64_t(tok) >= emb_rows_)
            return (why ? (*why = "prefill_chunk: token out of range", false) : false);
        const ssize_t got = ::pread(emb_fd_, raw.data(), rb, static_cast<off_t>(emb_off_ + uint64_t(tok) * rb));
        float* dst_row = rows_x.data() + size_t(m) * cols;
        if (got != static_cast<ssize_t>(rb) || !dec.decode_row_f32(dt, raw.data(), dst_row, cols))
            return (why ? (*why = "prefill_chunk: embedding decode failed", false) : false);
        if (r.st[0].hc_va) {
            for (uint32_t c = 0; c < hc_n; ++c)
                std::memcpy(rows_hc.data() + (size_t(m) * hc_n + c) * cols, dst_row, cols * 4);
        }
    }
    const std::vector<float> zeros_res(r.st[0].res_va ? size_t(M) * cols : 0, 0.0f);
    std::vector<float> rows_pe;
    if (ple_.on) {
        if (r.history.size() > pos0) r.history.resize(pos0);
        r.history.insert(r.history.end(), toks, toks + M);
        std::vector<int32_t> prow;
        for (uint32_t m = 0; m < M; ++m) {
            if (!vmplan::ple_rows(ple_.hash, r.history.data(), pos0 + m, &prow))
                return (why ? (*why = "prefill_chunk PLE: n-gram rows failed", false) : false);
            const size_t stride = prow.size() * ple_.dim;
            if (m == 0) rows_pe.resize(size_t(M) * stride);
            for (size_t c = 0; c < prow.size(); ++c) {
                const uint64_t row = static_cast<uint64_t>(prow[c]);
                if (prow[c] < 0 || row >= ple_.rows ||
                    !dec.decode_row_f32(static_cast<quant::DiskQuantType>(ple_.type), ple_.base + row * ple_.row_bytes,
                                        rows_pe.data() + size_t(m) * stride + c * ple_.dim, ple_.dim))
                    return (why ? (*why = "prefill_chunk PLE: row decode failed", false) : false);
            }
        }
    }

    std::vector<std::vector<BatchDispatch>> rank_dispatches(r.ranks.size());
    for (size_t t = 0; t < r.ranks.size(); ++t) {
        RankState& s = r.st[t];
        if (pos0 == 0) {
            IoBlock z{};
            if (!be_->upload(r.ranks[t], s.io, &z, sizeof z, why)) return false;
        }
        if (s.x_va && !be_->upload(r.ranks[t], bva_of(s, s.x_va), rows_x.data(), rows_x.size() * 4, why)) return false;
        if (s.res_va && !be_->upload(r.ranks[t], bva_of(s, s.res_va), zeros_res.data(), zeros_res.size() * 4, why))
            return false;
        if (s.hc_va && !be_->upload(r.ranks[t], bva_of(s, s.hc_va), rows_hc.data(), rows_hc.size() * 4, why))
            return false;
        if (ple_.on && s.pe_va && !rows_pe.empty() &&
            !be_->upload(r.ranks[t], bva_of(s, s.pe_va), rows_pe.data(), rows_pe.size() * 4, why))
            return false;

        std::vector<vmar::ArTileDesc> bar_host = s.ar_host;
        for (size_t ai = 0; ai < bar_host.size(); ++ai) {
            s.epoch = (s.epoch + 1 == 0) ? 1 : (s.epoch + 1);
            bar_host[ai].epoch = s.epoch;
            bar_host[ai].partial = bva_of(s, s.ar_host[ai].partial);
            bar_host[ai].out = bva_of(s, s.ar_host[ai].out);
            bar_host[ai].rows = s.ar_host[ai].rows * M;
            const uint32_t min_tr = (bar_host[ai].rows + 63u) / 64u;
            bar_host[ai].tile_rows = std::max<uint32_t>(2048u, (min_tr + 255u) & ~255u);
            if (opt_.cache_policy & 0x40000000u) bar_host[ai].reserved[0] |= vmar::kArFlagFp16Wire;
            else bar_host[ai].reserved[0] &= ~vmar::kArFlagFp16Wire;
            bar_host[ai].reserved[1] = bar_host[ai].rows;
            const uint64_t wire_b = (bar_host[ai].reserved[0] & vmar::kArFlagFp16Wire) ? 2ull : 4ull;
            if (s.rx_bytes && uint64_t(bar_host[ai].rows) * 2ull * r.ranks.size() * wire_b > s.rx_bytes) {
                if (why) *why = "prefill_chunk: AR payload exceeds RX buffer";
                return false;
            }
        }
        if (!bar_host.empty() &&
            !be_->upload(r.ranks[t], s.batch_ar_va, bar_host.data(), bar_host.size() * sizeof(vmar::ArTileDesc), why))
            return false;
        if (use_eq3_verify && eq3_gdn_ && M <= kEq3TreeNodes) {
            for (const auto& [state_va, eq3] : s.eq3_tree) {
                if (!eq3.launchable || !eq3.desc_va) continue;
                vm::VjVmTreeDesc td{};
                td.tree_pa_ptr = eq3.pa_va;
                td.gdn_tape_ptr = eq3.tape_va;
                td.batch_tokens = M;
                td.split_k_parts = 1;
                td.row_global_offset = 0;
                td.commit_node_a = 0;
                td.commit_mode = 0;
                td.reserved = 0;
                if (!be_->upload(r.ranks[t], eq3.desc_va, &td, sizeof td, why)) return false;
            }
        }

        auto& ds = rank_dispatches[t];
        const uint32_t body_end = s.body_op_end.empty() ? 0u : s.body_op_end[0];
        const bool run_head = (preds_out != nullptr) && (t == 0 || s.head_sharded);
        const uint32_t op_end = run_head ? static_cast<uint32_t>(s.prog_host.size()) : body_end;
        ds.reserve(op_end);
        const auto& bk = s.batch_k;
        const auto snap_va_of = [&](uint64_t live_va) -> uint64_t {
            if (!save_verify_snaps || M < 2u || (M - 1u) > RankState::kMaxVerifySnap) return 0ull;
            const auto it = s.recurrent_snap_map.find(live_va);
            return it == s.recurrent_snap_map.end() ? 0ull : it->second.first;
        };
        bool argmax_dispatched = false;
        bool need_barrier = true;
        for (uint32_t i = 0; i < op_end; ++i) {
            const vm::VjVmOpDesc& op = s.prog_host[i];
            if (op.opcode == vm::GridBarrier) {
                need_barrier = true;
                continue;
            }
            BatchDispatch bd{};
            bd.barrier = need_barrier || (op.opcode == vm::ArTile);
            need_barrier = (op.opcode == vm::ArTile) || ((op.flags & vm::BarrierAfter) != 0u);
            ArgPack ap{bd.kernarg, 0};
            if (op.opcode == vm::ArResRmsQ8) {
                bd.kernel_object = bk.ar_res_rms_q8;
                bd.grid_x = M * 256u;
                ap.push(bva_of(s, op.ptr0));
                ap.push(bva_of(s, op.ptr1));
                ap.push(op.ptr2);
                ap.push(bva_of(s, op.ptr3));
                ap.push(bva_of(s, op.ptr4));
                ap.push(M);
                ap.push(op.cols);
                ap.push((op.flags & vm::Sub4Activation) ? 1u : 0u);
                ap.push(op.eps);
            } else if (op.opcode == vm::GemvQ8Dp4a) {
                if (op.flags & vm::ExpertIndexed) {
                    const auto& e = s.expert_descs_host.at(op.ptr3);
                    const bool use_lds = (M >= 8u && M <= 512u && e.experts > 0u && (op.cols & 31u) == 0u && bk.grouped_moe_q8_lds);
                    const bool dedup = use_lds || (M >= 16u && e.experts > 0u);
                    bd.kernel_object = use_lds ? bk.grouped_moe_q8_lds : bk.moe_q8;
                    bd.grid_x = (use_lds ? ((op.rows + 63u) / 64u) : ((op.rows + 7u) / 8u)) * 256u;
                    bd.grid_y = dedup ? e.experts : (M * e.k);
                    ap.push(op.ptr0);
                    ap.push(op.ptr1);
                    ap.push(bva_of(s, op.ptr2));
                    ap.push(bva_of(s, e.x_scales));
                    ap.push(bva_of(s, e.ids));
                    ap.push(bva_of(s, op.ptr4));
                    ap.push(M);
                    ap.push(e.k);
                    ap.push(op.rows);
                    ap.push(op.cols);
                    ap.push((op.flags & vm::ExpertSplitAct) ? 1u : 0u);
                    ap.push(e.w_stride);
                    ap.push(e.s_stride / 2u);
                    ap.push(dedup ? e.experts : 0u);
                } else {
                    if (vegajet::toggles::dual_splitk()) {
                        (void)vegajet::planner::plan_prefill_dual_splitk(op.rows, op.cols);
                    }
                    const uint32_t lds_wgs = ((op.rows + 63u) / 64u) * ((M + 63u) / 64u);
                    const bool use_lds = (M >= 32u) && ((op.cols & 31u) == 0u) && (lds_wgs >= 16u) && bk.gemm_q8_lds;
                    bd.kernel_object = use_lds ? bk.gemm_q8_lds : bk.gemm_q8;
                    bd.grid_x = (use_lds ? ((op.rows + 63u) / 64u) : ((op.rows + 7u) / 8u)) * 256u;
                    bd.grid_y = use_lds ? ((M + 63u) / 64u) : ((M + 3u) / 4u);
                    ap.push(op.ptr0);
                    ap.push(op.ptr1);
                    ap.push(bva_of(s, op.ptr2));
                    ap.push(bva_of(s, op.ptr3));
                    ap.push(bva_of(s, op.ptr4));
                    ap.push(op.rows);
                    ap.push(op.cols);
                    ap.push(M);
                }
            } else if (op.opcode == vm::GemvQ4Dot8 || op.opcode == vm::GemvQ4A8) {
                const bool act4 = (op.opcode == vm::GemvQ4Dot8);
                const uint32_t xd_mul = (act4 && (op.flags & vm::Sub4Activation)) ? 2u : 1u;
                if (op.flags & vm::ExpertIndexed) {
                    const auto& e = s.expert_descs_host.at(op.ptr3);
                    const bool use_lds = (act4 && M >= 8u && M <= 512u && e.experts > 0u && (op.cols & 31u) == 0u && bk.grouped_moe_q4_lds);
                    if (use_lds) {
                        bd.kernel_object = bk.grouped_moe_q4_lds;
                        bd.grid_x = ((op.rows + 63u) / 64u) * 256u;
                        bd.grid_y = e.experts;
                        ap.push(op.ptr0);
                        ap.push(op.ptr1);
                        ap.push(bva_of(s, op.ptr2));
                        ap.push(bva_of(s, e.x_scales));
                        ap.push(bva_of(s, e.ids));
                        ap.push(bva_of(s, op.ptr4));
                        ap.push(M);
                        ap.push(e.k);
                        ap.push(op.rows);
                        ap.push(op.cols);
                        ap.push((op.flags & vm::ExpertSplitAct) ? 1u : 0u);
                        ap.push(xd_mul);
                        ap.push(e.w_stride / 4u);
                        ap.push(e.s_stride / 2u);
                        ap.push(e.experts);
                    } else {
                        const bool dedup = (M >= 16u && act4 && e.experts > 0u);
                        bd.kernel_object = bk.moe_q4;
                        bd.grid_x = ((op.rows + 7u) / 8u) * 256u;
                        bd.grid_y = dedup ? e.experts : (M * e.k);
                        ap.push(op.ptr0);
                        ap.push(op.ptr1);
                        ap.push(bva_of(s, op.ptr2));
                        ap.push(bva_of(s, e.x_scales));
                        ap.push(bva_of(s, e.ids));
                        ap.push(bva_of(s, op.ptr4));
                        ap.push(M);
                        ap.push(e.k);
                        ap.push(op.rows);
                        ap.push(op.cols);
                        ap.push((op.flags & vm::ExpertSplitAct) ? 1u : 0u);
                        ap.push(act4 ? 1u : 0u);
                        ap.push(xd_mul);
                        ap.push(e.w_stride / 4u);
                        ap.push(e.s_stride / 2u);
                        ap.push(dedup ? e.experts : 0u);
                    }
                } else {
                    if (vegajet::toggles::dual_splitk()) {
                        (void)vegajet::planner::plan_prefill_dual_splitk(op.rows, op.cols);
                    }
                    const bool use_prefill_w4a8 = !act4 && vegajet::toggles::prefill_w4a8() && M >= 64u &&
                                                  ((op.cols & 63u) == 0u) && ((op.flags & vm::CanonicalQ8_1) != 0u) &&
                                                  bk.prefill_w4a8;
                    if (use_prefill_w4a8) {
                        bd.kernel_object = bk.prefill_w4a8;
                        bd.wg_x = 512u;
                        bd.grid_x = ((op.rows + 63u) / 64u) * 512u;
                        bd.grid_y = (M + 127u) / 128u;
                        ap.push(op.ptr0);
                        ap.push(op.ptr1);
                        ap.push(bva_of(s, op.ptr2));
                        ap.push(bva_of(s, op.ptr3));
                        ap.push(bva_of(s, op.ptr4));
                        ap.push(op.rows);
                        ap.push(op.cols);
                        ap.push(M);
                        ap.push(op.cols >> 1);
                    } else {
                        const bool use_lds = !act4 && (M >= 16u) && ((op.cols & 31u) == 0u) && bk.gemm_w4a8_lds;
                        bd.kernel_object = act4 ? bk.gemm_q4 : (use_lds ? bk.gemm_w4a8_lds : bk.gemm_w4a8);
                        bd.grid_x = (use_lds ? ((op.rows + 63u) / 64u) : ((op.rows + 7u) / 8u)) * 256u;
                        bd.grid_y = use_lds ? ((M + 31u) / 32u) : ((M + 3u) / 4u);
                        ap.push(op.ptr0);
                        ap.push(op.ptr1);
                        ap.push(bva_of(s, op.ptr2));
                        ap.push(bva_of(s, op.ptr3));
                        ap.push(bva_of(s, op.ptr4));
                        ap.push(op.rows);
                        ap.push(op.cols);
                        ap.push(M);
                        if (act4) ap.push(xd_mul);
                    }
                }
            } else if (op.opcode == vm::GemvF32) {
                bd.kernel_object = bk.gemm_f32;
                bd.grid_x = ((op.rows + 63u) / 64u) * 256u;
                bd.grid_y = (M + 31u) / 32u;
                ap.push(op.ptr0);
                ap.push(bva_of(s, op.ptr1));
                ap.push(op.ptr3);
                ap.push(bva_of(s, op.ptr2));
                ap.push(op.rows);
                ap.push(op.cols);
                ap.push(M);
            } else if (op.opcode == vm::QuantizeF32) {
                const uint32_t nb = (op.cols + 31u) >> 5;
                bd.kernel_object = bk.quant_batch;
                bd.grid_x = ((M * nb + 7u) / 8u) * 256u;
                ap.push(bva_of(s, op.ptr0));
                ap.push(bva_of(s, op.ptr1));
                ap.push(bva_of(s, op.ptr2));
                ap.push(M);
                ap.push(op.cols);
                ap.push((op.flags & vm::Sub4Activation) ? 1u : 0u);
            } else if (op.opcode == vm::RmsF32 || op.opcode == vm::HcNorm) {
                const bool fq = (op.flags & vm::CanonicalQ8_1) != 0u;
                bd.kernel_object = bk.batch_rms_q8;
                bd.grid_x = M * op.rows * 256u;
                ap.push(bva_of(s, op.ptr0));
                ap.push(op.ptr1);
                ap.push(op.ptr2 ? bva_of(s, op.ptr2) : 0ull);
                ap.push(fq ? bva_of(s, op.ptr3) : 0ull);
                ap.push(fq ? bva_of(s, op.ptr4) : 0ull);
                ap.push(M);
                ap.push(op.rows);
                ap.push(op.cols);
                ap.push(op.eps);
                ap.push(op.opcode == vm::HcNorm ? 1u : 0u);
            } else if (op.opcode == vm::QkNormRopeKv) {
                const auto& bm = s.batch_op_meta[i];
                bd.kernel_object = bk.qk_rope;
                bd.grid_x = ((op.rows + 3u) / 4u) * 256u;
                bd.grid_y = M;
                ap.push(bva_of(s, op.ptr0));
                ap.push(op.ptr1);
                ap.push(op.ptr3);
                ap.push(M);
                ap.push(pos0);
                ap.push(op.rows);
                ap.push(op.cols);
                ap.push(static_cast<uint32_t>(op.ptr4));
                ap.push(bm.stride_elems ? bm.stride_elems : (op.rows * op.cols));
                ap.push((op.flags & vm::SkipRms) ? 1u : 0u);
                ap.push(op.eps);
            } else if (op.opcode == vm::PagedKvStore) {
                const uint64_t off = op.ptr0 - s.side_va;
                vm::KvStoreDesc kd{};
                std::memcpy(&kd, s.side_host.data() + off, sizeof kd);
                const uint32_t width = kd.heads * kd.dim;
                bd.kernel_object = bk.kv_store;
                bd.grid_x = ((width + 255u) / 256u) * 256u;
                bd.grid_y = M;
                ap.push(bva_of(s, kd.k));
                ap.push(bva_of(s, kd.v));
                ap.push(kd.k_cache);
                ap.push(kd.v_cache);
                ap.push(kd.page_table);
                ap.push(M);
                ap.push(pos0);
                ap.push(kd.page_tokens);
                ap.push(kd.heads);
                ap.push(kd.dim);
            } else if (op.opcode == vm::FlashDecodeGqa) {
                const uint64_t off = op.ptr0 - s.side_va;
                vm::VjVmFlashDesc fd{};
                std::memcpy(&fd, s.side_host.data() + off, sizeof fd);
                uint64_t sinks = 0;
                uint32_t window = 0;
                if (op.ptr1) {
                    vm::AttnMaskDesc md{};
                    std::memcpy(&md, s.side_host.data() + (op.ptr1 - s.side_va), sizeof md);
                    sinks = md.sinks;
                    window = md.window;
                }
                const auto& bm = s.batch_op_meta[i];
                const uint32_t gqa_g = fd.gqa_group ? fd.gqa_group : (fd.q_heads / std::max(fd.kv_heads, 1u));
                const bool use_seq_fa2 = !use_eq3_verify && !save_verify_snaps && bk.prefill_seq_fa2 &&
                                         fd.page_table == 0ull && gqa_g == 16u && fd.q_heads == 16u &&
                                         fd.kv_heads == 1u && fd.head_dim == 256u &&
                                         (op.flags & vm::CanonicalQ8_1) != 0u;
                if (use_seq_fa2) {
                    bd.kernel_object = bk.prefill_seq_fa2;
                    bd.grid_x = ((M * 16u + 15u) / 16u) * 256u;
                    bd.grid_y = fd.kv_heads;
                    ap.push(bva_of(s, fd.q));
                    ap.push(bva_of(s, op.ptr2));
                    ap.push(fd.k_cache);
                    ap.push(fd.v_cache);
                    ap.push(bva_of(s, fd.out));
                    ap.push(bva_of(s, op.ptr3));
                    ap.push(M);
                    ap.push(pos0);
                    ap.push(fd.q_heads);
                    ap.push(fd.kv_heads);
                } else {
                    bd.kernel_object = bk.batch_fa2;
                    bd.grid_x = fd.q_heads * 256u;
                    bd.grid_y = (M + 3u) / 4u;
                    ap.push(bva_of(s, fd.q));
                    ap.push(fd.k_cache);
                    ap.push(fd.v_cache);
                    ap.push(fd.page_table);
                    ap.push(sinks);
                    ap.push(bva_of(s, fd.out));
                    ap.push(M);
                    ap.push(pos0);
                    ap.push(fd.q_heads);
                    ap.push(fd.kv_heads);
                    ap.push(fd.head_dim);
                    ap.push(fd.page_tokens);
                    ap.push(bm.stride_elems ? bm.stride_elems : (fd.q_heads * fd.head_dim));
                    ap.push(gqa_g);
                    ap.push(fd.reserved);
                    ap.push(window);
                    ap.push(fd.scale);
                }
            } else if (op.opcode == vm::MoeRouterTopK) {
                bd.kernel_object = bk.router_topk;
                bd.grid_x = M * 256u;
                ap.push(bva_of(s, op.ptr0));
                ap.push(op.ptr3);
                ap.push(bva_of(s, op.ptr1));
                ap.push(bva_of(s, op.ptr2));
                ap.push(M);
                ap.push(op.cols);
                ap.push(op.aux0);
                ap.push(op.flags);
                ap.push(op.eps);
            } else if (op.opcode == vm::ActMulQ8) {
                const uint32_t nb = (op.cols + 31u) >> 5;
                bd.kernel_object = bk.act_mul_q8;
                bd.grid_x = ((M * nb + 7u) / 8u) * 256u;
                ap.push(bva_of(s, op.ptr0));
                ap.push(bva_of(s, op.ptr1));
                ap.push(bva_of(s, op.ptr2));
                ap.push(bva_of(s, op.ptr3));
                ap.push(M);
                ap.push(op.cols);
                ap.push(op.flags);
                ap.push(op.eps);
            } else if (op.opcode == vm::MoeExpertCombine) {
                bd.kernel_object = bk.moe_combine;
                bd.grid_x = ((M * op.cols + 255u) / 256u) * 256u;
                ap.push(bva_of(s, op.ptr0));
                ap.push(op.ptr1 ? bva_of(s, op.ptr1) : 0ull);
                ap.push(bva_of(s, op.ptr2));
                ap.push(bva_of(s, op.ptr3));
                ap.push(M);
                ap.push(op.aux0);
                ap.push(op.cols);
            } else if (op.opcode == vm::ArTile) {
                const uint64_t ai = (op.ptr0 - s.ar_va) / sizeof(vmar::ArTileDesc);
                const uint32_t tiles = vmar::ar_tiles(bar_host[ai]);
                bd.kernel_object = bk.batch_ar;
                bd.grid_x = std::min<uint32_t>(tiles, 64u) * 256u;
                ap.push(s.batch_ar_va + ai * sizeof(vmar::ArTileDesc));
                ap.push(s.io + offsetof(IoBlock, status));
            } else if (op.opcode == vm::HcActScale || op.opcode == vm::HcReduce || op.opcode == vm::HcPost ||
                       op.opcode == vm::GatedNorm || op.opcode == vm::GdnConv) {
                bd.kernel_object = bk.hc_ops;
                const auto& bm = s.batch_op_meta[i];
                if (op.opcode == vm::HcActScale) {
                    const uint32_t nb = (op.cols + 31u) >> 5;
                    bd.grid_x = ((M * nb + 7u) / 8u) * 256u;
                    ap.push(0u);
                    ap.push(bva_of(s, op.ptr0));
                    ap.push(0ull);
                    ap.push(0ull);
                    ap.push(op.ptr1 ? bva_of(s, op.ptr1) : 0ull);
                    ap.push(op.ptr2 ? bva_of(s, op.ptr2) : 0ull);
                    ap.push(op.ptr3 ? bva_of(s, op.ptr3) : 0ull);
                    ap.push(M);
                    ap.push(op.cols);
                    ap.push(op.aux0);
                    ap.push(bm.stride_elems ? bm.stride_elems : op.cols);
                    ap.push(op.flags);
                    ap.push(op.eps);
                } else if (op.opcode == vm::HcReduce) {
                    const uint32_t nb = (op.cols + 31u) >> 5;
                    bd.grid_x = ((M * nb + 7u) / 8u) * 256u;
                    ap.push(1u);
                    ap.push(bva_of(s, op.ptr0));
                    ap.push(bva_of(s, op.ptr1));
                    ap.push(0ull);
                    ap.push(op.ptr2 ? bva_of(s, op.ptr2) : 0ull);
                    ap.push(op.ptr3 ? bva_of(s, op.ptr3) : 0ull);
                    ap.push(op.ptr4 ? bva_of(s, op.ptr4) : 0ull);
                    ap.push(M);
                    ap.push(op.rows);
                    ap.push(op.cols);
                    ap.push(0u);
                    ap.push(op.flags);
                    ap.push(op.eps);
                } else if (op.opcode == vm::HcPost) {
                    const uint64_t tot = uint64_t(M) * op.rows * op.cols;
                    bd.grid_x = static_cast<uint32_t>((tot + 255u) / 256u) * 256u;
                    ap.push(2u);
                    ap.push(bva_of(s, op.ptr1));
                    ap.push(bva_of(s, op.ptr2, bm.sub_off_bytes));
                    ap.push(0ull);
                    ap.push(bva_of(s, op.ptr0));
                    ap.push(0ull);
                    ap.push(0ull);
                    ap.push(M);
                    ap.push(op.rows);
                    ap.push(op.cols);
                    ap.push(bm.stride_elems ? bm.stride_elems : op.rows);
                    ap.push(op.flags);
                    ap.push(op.eps);
                } else if (op.opcode == vm::GatedNorm) {
                    if (op.flags & vm::GateOnly) {
                        const uint32_t tnb = (op.rows * op.cols + 31u) >> 5;
                        bd.grid_x = ((M * tnb + 7u) / 8u) * 256u;
                    } else {
                        bd.grid_x = M * op.rows * 256u;
                    }
                    ap.push(3u);
                    ap.push(bva_of(s, op.ptr0));
                    ap.push(op.ptr1);
                    ap.push(bva_of(s, op.ptr2, bm.sub_off_bytes));
                    ap.push(bva_of(s, op.ptr3));
                    ap.push(op.ptr4 ? bva_of(s, op.ptr4) : 0ull);
                    ap.push(0ull);
                    ap.push(M);
                    ap.push(op.rows);
                    ap.push(op.cols);
                    ap.push(bm.stride_elems ? bm.stride_elems : (op.rows * op.cols));
                    ap.push(op.flags);
                    ap.push(op.eps);
                } else {  // GdnConv
                    bd.grid_x = ((op.rows + 255u) / 256u) * 256u;
                    ap.push(4u);
                    ap.push(bva_of(s, op.ptr0));
                    ap.push(op.ptr1);
                    ap.push(0ull);
                    ap.push(op.ptr2);
                    ap.push(bva_of(s, op.ptr3));
                    ap.push(snap_va_of(op.ptr2));
                    ap.push(M);
                    ap.push(op.rows);
                    ap.push(op.cols);
                    ap.push(bm.stride_elems ? bm.stride_elems : op.rows);
                    ap.push(op.flags);
                    ap.push(op.eps);
                }
            } else if (op.opcode == vm::GdnDelta) {
                const auto& bm = s.batch_op_meta[i];
                const uint64_t off = op.ptr0 - s.side_va;
                vm::GdnDesc gd{};
                std::memcpy(&gd, s.side_host.data() + off, sizeof gd);
                const auto eq3 = s.eq3_tree.find(gd.state);
                if (use_eq3_verify && eq3_gdn_ && M <= kEq3TreeNodes &&
                    eq3 != s.eq3_tree.end() && eq3->second.launchable &&
                    bk.gdn_tree_norm && bk.gdn_tree_verify) {
                    BatchDispatch tb{};
                    tb.barrier = bd.barrier;
                    tb.kernel_object = bk.gdn_tree_norm;
                    tb.grid_x = vmspec::kWgs * vmspec::kThreads;
                    tb.grid_y = 1;
                    ArgPack tap{tb.kernarg, 0};
                    tap.push(eq3->second.plan_va);
                    tb.kernarg_bytes = tap.off;
                    ds.push_back(tb);
                    bd.barrier = true;
                    bd.kernel_object = bk.gdn_tree_verify;
                    bd.grid_x = vmspec::kWgs * vmspec::kThreads;
                    ap.push(eq3->second.plan_va);
                } else if (!use_eq3_verify && !save_verify_snaps && bk.prefill_seq_gdn && bk.prefill_seq_gdn_normq &&
                           gd.nv == 32u && gd.dk == 128u && gd.dv == 128u && gd.dt_bias == 0ull && gd.a == 0ull) {
                    bd.kernel_object = bk.prefill_seq_gdn;
                    bd.grid_x = gd.nv * 4u * 256u;
                    ap.push(gd.state);
                    ap.push(bva_of(s, gd.conv));
                    ap.push(bva_of(s, gd.alpha, bm.sub_off_bytes));
                    ap.push(bva_of(s, gd.beta));
                    ap.push(bva_of(s, gd.out));
                    ap.push(bva_of(s, op.ptr1));
                    ap.push(M);
                    ap.push(gd.nk);
                    ap.push(gd.nv);
                    ap.push(2u * gd.nk * gd.dk + gd.nv * gd.dv);
                } else {
                    bd.kernel_object = bk.batch_gdn;
                    bd.grid_x = ((gd.nv * gd.dv + 3u) / 4u) * 256u;
                    ap.push(bva_of(s, gd.conv));
                    ap.push(bva_of(s, gd.alpha, bm.sub_off_bytes));
                    ap.push(bva_of(s, gd.beta));
                    ap.push(gd.dt_bias);
                    ap.push(gd.a);
                    ap.push(gd.state);
                    ap.push(snap_va_of(gd.state));
                    ap.push(bva_of(s, gd.out));
                    ap.push(M);
                    ap.push(gd.nk);
                    ap.push(gd.nv);
                    ap.push(gd.dk);
                    ap.push(gd.dv);
                    ap.push(2u * gd.nk * gd.dk + gd.nv * gd.dv);
                    ap.push(bm.stride_elems ? bm.stride_elems : gd.nv);
                    ap.push(gd.eps);
                }
            } else if (op.opcode == vm::PleGate) {
                bd.kernel_object = bk.ple_gate;
                bd.grid_x = M * op.rows * 256u;
                ap.push(bva_of(s, op.ptr0));
                ap.push(bva_of(s, op.ptr1));
                ap.push(bva_of(s, op.ptr2));
                ap.push(op.ptr3);
                ap.push(bva_of(s, op.ptr4));
                ap.push(M);
                ap.push(op.rows);
                ap.push(op.cols);
                ap.push(op.eps);
            } else if (op.opcode == vm::PleConv) {
                bd.kernel_object = bk.ple_conv;
                bd.grid_x = ((op.rows + 255u) / 256u) * 256u;
                ap.push(bva_of(s, op.ptr0));
                ap.push(op.ptr1);
                ap.push(op.ptr2);
                ap.push(bva_of(s, op.ptr3));
                ap.push(bva_of(s, op.ptr4));
                ap.push(snap_va_of(op.ptr2));
                ap.push(M);
                ap.push(op.rows);
                ap.push(op.cols);
                ap.push(op.aux0);
            } else if (op.opcode == vm::ReduceArgmax) {
                const uint64_t off = op.ptr0 - s.side_va;
                vm::ArgmaxDesc ad{};
                std::memcpy(&ad, s.side_host.data() + off, sizeof ad);
                bd.kernel_object = bk.batch_argmax;
                bd.grid_x = M * 256u;
                ap.push(bva_of(s, ad.logits));
                ap.push(s.batch_toks_va);
                ap.push(M);
                ap.push(ad.rows);
                ap.push(ad.row_offset);
                argmax_dispatched = true;
            } else {
                continue;
            }
            bd.kernarg_bytes = ap.off;
            ds.push_back(bd);
        }
        if (run_head && !argmax_dispatched && s.logits_va && s.logits_n) {
            BatchDispatch bd{};
            ArgPack ap{bd.kernarg, 0};
            bd.kernel_object = bk.batch_argmax;
            bd.grid_x = M * 256u;
            ap.push(bva_of(s, s.logits_va));
            ap.push(s.batch_toks_va);
            ap.push(M);
            ap.push(s.logits_n);
            ap.push(static_cast<uint32_t>(s.head_row0));
            bd.kernarg_bytes = ap.off;
            ds.push_back(bd);
        }
    }
    size_t max_d = 0;
    for (size_t t = 0; t < r.ranks.size(); ++t) max_d = std::max(max_d, rank_dispatches[t].size());
    if (std::getenv("VJ_VM_PROFILE") && (pos0 == 0 || M >= 16u)) {
        std::fprintf(stderr, "[vegajet] prefill_chunk pos0=%u M=%u batch_M=%u val_B=%llu dispatches=%zu\n",
                     pos0, M, r.st[0].batch_M, static_cast<unsigned long long>(r.st[0].values_bytes), max_d);
    }
    if (std::getenv("VJ_VM_BATCH_SYNC") && pos0 == 0 && M >= 16u) {
        for (size_t di = 0; di < max_d; ++di) {
            const auto t0 = std::chrono::steady_clock::now();
            for (size_t t = 0; t < r.ranks.size(); ++t) {
                if (di >= rank_dispatches[t].size()) continue;
                std::vector<BatchDispatch> one{rank_dispatches[t][di]};
                if (!be_->submit_batch_dispatches(r.ranks[t], one, why)) return false;
            }
            for (size_t t = 0; t < r.ranks.size(); ++t) {
                if (di >= rank_dispatches[t].size()) continue;
                if (!be_->wait(r.ranks[t], why)) return false;
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const auto& d0 = rank_dispatches[0][std::min(di, rank_dispatches[0].size() - 1)];
            std::fprintf(stderr, "[vegajet] batch_sync d=%zu grid=(%u,%u) %.3fms\n", di, d0.grid_x / 256u, d0.grid_y, ms);
        }
    } else {
    constexpr size_t kDispatchChunk = 1900;
    for (size_t off = 0; off < max_d; off += kDispatchChunk) {
        for (size_t t = 0; t < r.ranks.size(); ++t) {
            if (off >= rank_dispatches[t].size()) continue;
            const size_t n = std::min(kDispatchChunk, rank_dispatches[t].size() - off);
            std::vector<BatchDispatch> slice(rank_dispatches[t].begin() + static_cast<std::ptrdiff_t>(off),
                                             rank_dispatches[t].begin() + static_cast<std::ptrdiff_t>(off + n));
            if (!be_->submit_batch_dispatches(r.ranks[t], slice, why)) return false;
        }
        for (size_t t = 0; t < r.ranks.size(); ++t) {
            if (off >= rank_dispatches[t].size()) continue;
            if (!be_->wait(r.ranks[t], why)) return false;
        }
    }
    }
    IoBlock io{};
    if (!be_->download(r.ranks[0], &io, r.st[0].io, sizeof io, why)) return false;
    if (io.status) {
        if (why) *why = "prefill_chunk kernel status " + std::to_string(io.status);
        return false;
    }
    if (preds_out) {
        std::vector<uint32_t> pairs(size_t(M) * 2u, 0u);
        if (!be_->download(r.ranks[0], pairs.data(), r.st[0].batch_toks_va, pairs.size() * sizeof(uint32_t), why))
            return false;
        std::vector<float> best_v(M);
        for (uint32_t m = 0; m < M; ++m) {
            preds_out[m] = static_cast<int32_t>(pairs[2u * m]);
            std::memcpy(&best_v[m], &pairs[2u * m + 1u], sizeof(float));
        }
        if (r.ranks.size() > 1 && r.st[0].head_sharded) {
            for (size_t t = 1; t < r.ranks.size(); ++t) {
                if (!be_->download(r.ranks[t], pairs.data(), r.st[t].batch_toks_va, pairs.size() * sizeof(uint32_t), why))
                    return false;
                for (uint32_t m = 0; m < M; ++m) {
                    const int32_t idx = static_cast<int32_t>(pairs[2u * m]);
                    float v = -3.402823466e+38f;
                    std::memcpy(&v, &pairs[2u * m + 1u], sizeof(float));
                    if (v > best_v[m] || (v == best_v[m] && idx < preds_out[m])) {
                        best_v[m] = v;
                        preds_out[m] = idx;
                    }
                }
            }
        }
    }
    return true;
}

bool VmEngine::mtp_run(Replica& r, const int32_t* toks, uint64_t hid_va, uint32_t pos0, uint32_t M, int32_t* draft_out,
                       std::string* why) {
    if (M == 0) return true;
    RankState& r0 = r.st[0];
    if (!r0.mtp.ready || !r0.mtp.st) return (why ? (*why = "mtp_run: MTP not ready", false) : false);
    const RankState& s = *r0.mtp.st;
    const auto bva_of = [](const RankState& st, uint64_t va, uint32_t sub_off = 0) -> uint64_t {
        if (!va || va < st.values || va >= st.values + st.values_bytes) return va;
        const uint64_t base = va - sub_off;
        return st.batch_values + (base - st.values) * st.batch_M + sub_off;
    };
    const auto& dec = quant::DecoderRegistry::instance();
    const auto dt = static_cast<quant::DiskQuantType>(emb_type_);
    const uint64_t cols = emb_cols_, rb = emb_rb_;
    std::vector<uint8_t> raw(rb);
    std::vector<float> rows_e(size_t(M) * cols);
    for (uint32_t m = 0; m < M; ++m) {
        const int32_t tok = toks[m];
        if (tok < 0 || uint64_t(tok) >= emb_rows_)
            return (why ? (*why = "mtp_run: token out of range", false) : false);
        const ssize_t got = ::pread(emb_fd_, raw.data(), rb, static_cast<off_t>(emb_off_ + uint64_t(tok) * rb));
        if (got != static_cast<ssize_t>(rb) || !dec.decode_row_f32(dt, raw.data(), rows_e.data() + size_t(m) * cols, cols))
            return (why ? (*why = "mtp_run: embedding decode failed", false) : false);
    }
    if (!be_->upload(r.ranks[0], r0.mtp.emb_va, rows_e.data(), rows_e.size() * 4, why)) return false;

    const auto& bk = s.batch_k;
    std::vector<BatchDispatch> ds;
    ds.reserve(s.prog_host.size() + 4);
    // 1. MTP input fusion: [enorm(emb) ; hnorm(hid[s])] -> Q8_1/Sub4
    {
        BatchDispatch bd{};
        ArgPack ap{bd.kernarg, 0};
        bd.kernel_object = bk.mtp_fuse;
        bd.grid_x = M * r0.mtp.hc * 256u;
        ap.push(r0.mtp.emb_va);
        ap.push(hid_va);
        ap.push(r0.mtp.enorm_va);
        ap.push(r0.mtp.hnorm_va);
        ap.push(r0.mtp.cat_q_va);
        ap.push(r0.mtp.cat_sc_va);
        ap.push(M);
        ap.push(r0.mtp.hc);
        ap.push(r0.mtp.d_model);
        ap.push(r0.mtp.eh_sub4);
        ap.push(r0.mtp.eps);
        bd.kernarg_bytes = ap.off;
        ds.push_back(bd);
    }
    // 2. eh_proj: [M*hc][2E] -> [M*hc][E] written directly into mtp's $hc (or $x)
    {
        const uint32_t mh = M * r0.mtp.hc;
        BatchDispatch bd{};
        ArgPack ap{bd.kernarg, 0};
        bd.kernel_object = r0.mtp.eh_gemm_k;
        bd.grid_x = ((r0.mtp.d_model + 7u) / 8u) * 256u;
        bd.grid_y = (mh + 3u) / 4u;
        ap.push(r0.mtp.eh_w_va);
        ap.push(r0.mtp.eh_s_va);
        ap.push(r0.mtp.cat_q_va);
        ap.push(r0.mtp.cat_sc_va);
        ap.push(bva_of(s, r0.mtp.hid_va));
        ap.push(r0.mtp.d_model);
        ap.push(2u * r0.mtp.d_model);
        ap.push(mh);
        if (r0.mtp.eh_sub4) ap.push(r0.mtp.eh_xd_mul);
        bd.kernarg_bytes = ap.off;
        ds.push_back(bd);
    }
    // 3. Layer blk.L (+ head & argmax when draft_out != nullptr)
    const uint32_t body_end = s.body_op_end.empty() ? 0u : s.body_op_end[0];
    const bool use_tropical_head =
        (draft_out != nullptr && M == 1u && r.ranks.size() > 1 && r0.head_sharded &&
         r0.straight_k.head != 0ull && r0.mtp_head_desc_va != 0ull && r0.mtp.head_gemv_op_idx > 0u);
    const uint32_t op_end =
        !draft_out ? body_end : (use_tropical_head ? r0.mtp.head_gemv_op_idx : static_cast<uint32_t>(s.prog_host.size()));
    bool argmax_dispatched = false;
    bool need_barrier = true;
    for (uint32_t i = 0; i < op_end; ++i) {
        const vm::VjVmOpDesc& op = s.prog_host[i];
        if (op.opcode == vm::GridBarrier) {
            need_barrier = true;
            continue;
        }
        BatchDispatch bd{};
        bd.barrier = need_barrier;
        need_barrier = (op.flags & vm::BarrierAfter) != 0u;
        ArgPack ap{bd.kernarg, 0};
        const auto& bm = s.batch_op_meta[i];
        if (op.opcode == vm::ArResRmsQ8) {
            bd.kernel_object = bk.ar_res_rms_q8;
            bd.grid_x = M * 256u;
            ap.push(bva_of(s, op.ptr0));
            ap.push(bva_of(s, op.ptr1));
            ap.push(op.ptr2);
            ap.push(bva_of(s, op.ptr3));
            ap.push(bva_of(s, op.ptr4));
            ap.push(M);
            ap.push(op.cols);
            ap.push((op.flags & vm::Sub4Activation) ? 1u : 0u);
            ap.push(op.eps);
        } else if (op.opcode == vm::GemvQ8Dp4a) {
            if (op.flags & vm::ExpertIndexed) {
                const auto& e = s.expert_descs_host.at(op.ptr3);
                const bool dedup = (M >= 16u && e.experts > 0u);
                bd.kernel_object = bk.moe_q8;
                bd.grid_x = ((op.rows + 7u) / 8u) * 256u;
                bd.grid_y = dedup ? e.experts : (M * e.k);
                ap.push(op.ptr0);
                ap.push(op.ptr1);
                ap.push(bva_of(s, op.ptr2));
                ap.push(bva_of(s, e.x_scales));
                ap.push(bva_of(s, e.ids));
                ap.push(bva_of(s, op.ptr4));
                ap.push(M);
                ap.push(e.k);
                ap.push(op.rows);
                ap.push(op.cols);
                ap.push((op.flags & vm::ExpertSplitAct) ? 1u : 0u);
                ap.push(e.w_stride);
                ap.push(e.s_stride / 2u);
                ap.push(dedup ? e.experts : 0u);
            } else {
                bd.kernel_object = bk.gemm_q8;
                bd.grid_x = ((op.rows + 7u) / 8u) * 256u;
                bd.grid_y = (M + 3u) / 4u;
                ap.push(op.ptr0);
                ap.push(op.ptr1);
                ap.push(bva_of(s, op.ptr2));
                ap.push(bva_of(s, op.ptr3));
                ap.push(bva_of(s, op.ptr4));
                ap.push(op.rows);
                ap.push(op.cols);
                ap.push(M);
            }
        } else if (op.opcode == vm::GemvQ4Dot8 || op.opcode == vm::GemvQ4A8) {
            const bool act4 = (op.opcode == vm::GemvQ4Dot8);
            const uint32_t xd_mul = (act4 && (op.flags & vm::Sub4Activation)) ? 2u : 1u;
            if (op.flags & vm::ExpertIndexed) {
                const auto& e = s.expert_descs_host.at(op.ptr3);
                const bool dedup = (M >= 16u && act4 && e.experts > 0u);
                bd.kernel_object = bk.moe_q4;
                bd.grid_x = ((op.rows + 7u) / 8u) * 256u;
                bd.grid_y = dedup ? e.experts : (M * e.k);
                ap.push(op.ptr0);
                ap.push(op.ptr1);
                ap.push(bva_of(s, op.ptr2));
                ap.push(bva_of(s, e.x_scales));
                ap.push(bva_of(s, e.ids));
                ap.push(bva_of(s, op.ptr4));
                ap.push(M);
                ap.push(e.k);
                ap.push(op.rows);
                ap.push(op.cols);
                ap.push((op.flags & vm::ExpertSplitAct) ? 1u : 0u);
                ap.push(act4 ? 1u : 0u);
                ap.push(xd_mul);
                ap.push(e.w_stride / 4u);
                ap.push(e.s_stride / 2u);
                ap.push(dedup ? e.experts : 0u);
            } else {
                bd.kernel_object = act4 ? bk.gemm_q4 : bk.gemm_w4a8;
                bd.grid_x = ((op.rows + 7u) / 8u) * 256u;
                bd.grid_y = (M + 3u) / 4u;
                ap.push(op.ptr0);
                ap.push(op.ptr1);
                ap.push(bva_of(s, op.ptr2));
                ap.push(bva_of(s, op.ptr3));
                ap.push(bva_of(s, op.ptr4));
                ap.push(op.rows);
                ap.push(op.cols);
                ap.push(M);
                if (act4) ap.push(xd_mul);
            }
        } else if (op.opcode == vm::GemvF32) {
            bd.kernel_object = bk.gemm_f32;
            bd.grid_x = ((op.rows + 63u) / 64u) * 256u;
            bd.grid_y = (M + 3u) / 4u;
            ap.push(op.ptr0);
            ap.push(bva_of(s, op.ptr1));
            ap.push(op.ptr3);
            ap.push(bva_of(s, op.ptr2));
            ap.push(op.rows);
            ap.push(op.cols);
            ap.push(M);
        } else if (op.opcode == vm::QuantizeF32) {
            const uint32_t nb = (op.cols + 31u) >> 5;
            bd.kernel_object = bk.quant_batch;
            bd.grid_x = ((M * nb + 7u) / 8u) * 256u;
            ap.push(bva_of(s, op.ptr0));
            ap.push(bva_of(s, op.ptr1));
            ap.push(bva_of(s, op.ptr2));
            ap.push(M);
            ap.push(op.cols);
            ap.push((op.flags & vm::Sub4Activation) ? 1u : 0u);
        } else if (op.opcode == vm::RmsF32 || op.opcode == vm::HcNorm) {
            const bool fq = (op.flags & vm::CanonicalQ8_1) != 0u;
            bd.kernel_object = bk.batch_rms_q8;
            bd.grid_x = M * op.rows * 256u;
            ap.push(bva_of(s, op.ptr0));
            ap.push(op.ptr1);
            ap.push(op.ptr2 ? bva_of(s, op.ptr2) : 0ull);
            ap.push(fq ? bva_of(s, op.ptr3) : 0ull);
            ap.push(fq ? bva_of(s, op.ptr4) : 0ull);
            ap.push(M);
            ap.push(op.rows);
            ap.push(op.cols);
            ap.push(op.eps);
            ap.push(op.opcode == vm::HcNorm ? 1u : 0u);
        } else if (op.opcode == vm::QkNormRopeKv) {
            bd.kernel_object = bk.qk_rope;
            bd.grid_x = ((op.rows + 3u) / 4u) * 256u;
            bd.grid_y = M;
            ap.push(bva_of(s, op.ptr0));
            ap.push(op.ptr1);
            ap.push(op.ptr3);
            ap.push(M);
            ap.push(pos0);
            ap.push(op.rows);
            ap.push(op.cols);
            ap.push(static_cast<uint32_t>(op.ptr4));
            ap.push(bm.stride_elems ? bm.stride_elems : (op.rows * op.cols));
            ap.push((op.flags & vm::SkipRms) ? 1u : 0u);
            ap.push(op.eps);
        } else if (op.opcode == vm::PagedKvStore) {
            vm::KvStoreDesc kd{};
            std::memcpy(&kd, s.side_host.data() + (op.ptr0 - s.side_va), sizeof kd);
            const uint32_t width = kd.heads * kd.dim;
            bd.kernel_object = bk.kv_store;
            bd.grid_x = ((width + 255u) / 256u) * 256u;
            bd.grid_y = M;
            ap.push(bva_of(s, kd.k));
            ap.push(bva_of(s, kd.v));
            ap.push(kd.k_cache);
            ap.push(kd.v_cache);
            ap.push(kd.page_table);
            ap.push(M);
            ap.push(pos0);
            ap.push(kd.page_tokens);
            ap.push(kd.heads);
            ap.push(kd.dim);
        } else if (op.opcode == vm::FlashDecodeGqa) {
            vm::VjVmFlashDesc fd{};
            std::memcpy(&fd, s.side_host.data() + (op.ptr0 - s.side_va), sizeof fd);
            bd.kernel_object = bk.batch_fa2;
            bd.grid_x = fd.q_heads * 256u;
            bd.grid_y = (M + 3u) / 4u;
            ap.push(bva_of(s, fd.q));
            ap.push(fd.k_cache);
            ap.push(fd.v_cache);
            ap.push(fd.page_table);
            ap.push(0ull);
            ap.push(bva_of(s, fd.out));
            ap.push(M);
            ap.push(pos0);
            ap.push(fd.q_heads);
            ap.push(fd.kv_heads);
            ap.push(fd.head_dim);
            ap.push(fd.page_tokens);
            ap.push(bm.stride_elems ? bm.stride_elems : (fd.q_heads * fd.head_dim));
            ap.push(fd.gqa_group ? fd.gqa_group : (fd.q_heads / std::max(fd.kv_heads, 1u)));
            ap.push(fd.reserved);
            ap.push(0u);
            ap.push(fd.scale);
        } else if (op.opcode == vm::MoeRouterTopK) {
            bd.kernel_object = bk.router_topk;
            bd.grid_x = M * 256u;
            ap.push(bva_of(s, op.ptr0));
            ap.push(op.ptr3);
            ap.push(bva_of(s, op.ptr1));
            ap.push(bva_of(s, op.ptr2));
            ap.push(M);
            ap.push(op.cols);
            ap.push(op.aux0);
            ap.push(op.flags);
            ap.push(op.eps);
        } else if (op.opcode == vm::ActMulQ8) {
            const uint32_t nb = (op.cols + 31u) >> 5;
            bd.kernel_object = bk.act_mul_q8;
            bd.grid_x = ((M * nb + 7u) / 8u) * 256u;
            ap.push(bva_of(s, op.ptr0));
            ap.push(bva_of(s, op.ptr1));
            ap.push(bva_of(s, op.ptr2));
            ap.push(bva_of(s, op.ptr3));
            ap.push(M);
            ap.push(op.cols);
            ap.push(op.flags);
            ap.push(op.eps);
        } else if (op.opcode == vm::MoeExpertCombine) {
            bd.kernel_object = bk.moe_combine;
            bd.grid_x = ((M * op.cols + 255u) / 256u) * 256u;
            ap.push(bva_of(s, op.ptr0));
            ap.push(op.ptr1 ? bva_of(s, op.ptr1) : 0ull);
            ap.push(bva_of(s, op.ptr2));
            ap.push(bva_of(s, op.ptr3));
            ap.push(M);
            ap.push(op.aux0);
            ap.push(op.cols);
        } else if (op.opcode == vm::HcActScale || op.opcode == vm::HcReduce || op.opcode == vm::HcPost ||
                   op.opcode == vm::GatedNorm) {
            bd.kernel_object = bk.hc_ops;
            if (op.opcode == vm::HcActScale) {
                const uint32_t nb = (op.cols + 31u) >> 5;
                bd.grid_x = ((M * nb + 7u) / 8u) * 256u;
                ap.push(0u);
                ap.push(bva_of(s, op.ptr0));
                ap.push(0ull);
                ap.push(0ull);
                ap.push(op.ptr1 ? bva_of(s, op.ptr1) : 0ull);
                ap.push(op.ptr2 ? bva_of(s, op.ptr2) : 0ull);
                ap.push(op.ptr3 ? bva_of(s, op.ptr3) : 0ull);
                ap.push(M);
                ap.push(op.cols);
                ap.push(op.aux0);
                ap.push(bm.stride_elems ? bm.stride_elems : op.cols);
                ap.push(op.flags);
                ap.push(op.eps);
            } else if (op.opcode == vm::HcReduce) {
                const uint32_t nb = (op.cols + 31u) >> 5;
                bd.grid_x = ((M * nb + 7u) / 8u) * 256u;
                ap.push(1u);
                ap.push(bva_of(s, op.ptr0));
                ap.push(bva_of(s, op.ptr1));
                ap.push(0ull);
                ap.push(op.ptr2 ? bva_of(s, op.ptr2) : 0ull);
                ap.push(op.ptr3 ? bva_of(s, op.ptr3) : 0ull);
                ap.push(op.ptr4 ? bva_of(s, op.ptr4) : 0ull);
                ap.push(M);
                ap.push(op.rows);
                ap.push(op.cols);
                ap.push(0u);
                ap.push(op.flags);
                ap.push(op.eps);
            } else if (op.opcode == vm::HcPost) {
                const uint64_t tot = uint64_t(M) * op.rows * op.cols;
                bd.grid_x = static_cast<uint32_t>((tot + 255u) / 256u) * 256u;
                ap.push(2u);
                ap.push(bva_of(s, op.ptr1));
                ap.push(bva_of(s, op.ptr2, bm.sub_off_bytes));
                ap.push(0ull);
                ap.push(bva_of(s, op.ptr0));
                ap.push(0ull);
                ap.push(0ull);
                ap.push(M);
                ap.push(op.rows);
                ap.push(op.cols);
                ap.push(bm.stride_elems ? bm.stride_elems : op.rows);
                ap.push(op.flags);
                ap.push(op.eps);
            } else {
                const uint32_t tnb = (op.rows * op.cols + 31u) >> 5;
                bd.grid_x = ((M * tnb + 7u) / 8u) * 256u;
                ap.push(3u);
                ap.push(bva_of(s, op.ptr0));
                ap.push(op.ptr1);
                ap.push(bva_of(s, op.ptr2, bm.sub_off_bytes));
                ap.push(bva_of(s, op.ptr3));
                ap.push(op.ptr4 ? bva_of(s, op.ptr4) : 0ull);
                ap.push(0ull);
                ap.push(M);
                ap.push(op.rows);
                ap.push(op.cols);
                ap.push(bm.stride_elems ? bm.stride_elems : (op.rows * op.cols));
                ap.push(op.flags);
                ap.push(op.eps);
            }
        } else if (op.opcode == vm::ReduceArgmax) {
            vm::ArgmaxDesc ad{};
            std::memcpy(&ad, s.side_host.data() + (op.ptr0 - s.side_va), sizeof ad);
            bd.kernel_object = bk.batch_argmax;
            bd.grid_x = M * 256u;
            ap.push(bva_of(s, ad.logits));
            ap.push(s.batch_toks_va);
            ap.push(M);
            ap.push(ad.rows);
            ap.push(0u);
            argmax_dispatched = true;
        } else {
            continue;
        }
        bd.kernarg_bytes = ap.off;
        ds.push_back(bd);
    }
    if (draft_out && !use_tropical_head && !argmax_dispatched && s.logits_va && s.logits_n) {
        BatchDispatch bd{};
        ArgPack ap{bd.kernarg, 0};
        bd.kernel_object = bk.batch_argmax;
        bd.grid_x = M * 256u;
        ap.push(bva_of(s, s.logits_va));
        ap.push(s.batch_toks_va);
        ap.push(M);
        ap.push(s.logits_n);
        ap.push(0u);
        bd.kernarg_bytes = ap.off;
        ds.push_back(bd);
    }
    if (!be_->submit_batch_dispatches(r.ranks[0], ds, why)) return false;
    if (!be_->wait(r.ranks[0], why)) return false;
    if (draft_out && use_tropical_head) {
        // 3-way sharded full-vocab LM head + deterministic 8-byte BAR0 tropical argmax across all TP ranks!
        const uint32_t E = r0.mtp.d_model;
        std::vector<uint8_t> hcq(E);
        std::vector<float> hcs(E >> 5);
        if (!be_->download(r.ranks[0], hcq.data(), bva_of(s, r0.mtp.head_hcq_va), hcq.size(), why)) return false;
        if (!be_->download(r.ranks[0], hcs.data(), bva_of(s, r0.mtp.head_hcs_va), hcs.size() * 4u, why)) return false;
        for (size_t t = 0; t < r.ranks.size(); ++t) {
            auto& st = r.st[t];
            if (!be_->upload(r.ranks[t], st.mtp_head_hcq_va, hcq.data(), hcq.size(), why)) return false;
            if (!be_->upload(r.ranks[t], st.mtp_head_hcs_va, hcs.data(), hcs.size() * 4u, why)) return false;
            st.epoch = (st.epoch + 1u == 0u) ? 1u : (st.epoch + 1u);
            const uint32_t ep = st.epoch;
            const uint32_t sense = st.mtp_head_sense & 3u;
            st.mtp_head_sense = (st.mtp_head_sense + 1u) & 3u;
            BatchDispatch bd{};
            bd.kernel_object = st.straight_k.head;
            bd.grid_x = 240u * 256u;
            ArgPack ap{bd.kernarg, 0};
            ap.push(st.mtp_head_desc_va);
            ap.push(0u);
            ap.push((ep << 2) | sense);
            ap.push(st.io + offsetof(IoBlock, status));
            bd.kernarg_bytes = ap.off;
            std::vector<BatchDispatch> one{bd};
            if (!be_->submit_batch_dispatches(r.ranks[t], one, why)) return false;
        }
        for (size_t t = 0; t < r.ranks.size(); ++t) {
            if (!be_->wait(r.ranks[t], why)) return false;
        }
        IoBlock io{};
        if (!be_->download(r.ranks[0], &io, r.st[0].io, sizeof io, why)) return false;
        if (io.status) {
            if (why) *why = "mtp tropical head status " + std::to_string(io.status);
            return false;
        }
        draft_out[0] = io.next;
        return true;
    }
    if (draft_out) {
        std::vector<uint32_t> pairs(size_t(M) * 2u, 0u);
        if (!be_->download(r.ranks[0], pairs.data(), s.batch_toks_va, pairs.size() * sizeof(uint32_t), why)) return false;
        for (uint32_t m = 0; m < M; ++m) draft_out[m] = static_cast<int32_t>(pairs[2u * m]);
    }
    return true;
}

bool VmEngine::prefill_batch(Replica& r, const std::vector<int32_t>& prompt, uint32_t* pos, int32_t* next,
                             std::string* why) {
    if (prompt.empty()) return true;
    const bool use_batch = be_->computes() && !r.st.empty() && r.st[0].batch_eligible && prompt.size() >= 4 &&
                           std::getenv("VEGAJET_BATCH_PREFILL_OFF") == nullptr;
    if (use_batch) {
        if (*pos == 0 && !reset_sequence(r, why)) return false;
        const size_t batch_n = prompt.size() - 1;  // run tokens [0..N-2] in M=batch_M chunks, final token via step()
        const uint32_t max_m = (r.st[0].mtp.ready && r.st[0].mtp.st)
                                   ? std::min(r.st[0].batch_M, r.st[0].mtp.st->batch_M)
                                   : r.st[0].batch_M;
        const uint64_t trunk_hid_base = r.st[0].hc_va ? r.st[0].hc_va : r.st[0].res_va;
        const uint64_t trunk_bva =
            (trunk_hid_base && trunk_hid_base >= r.st[0].values && trunk_hid_base < r.st[0].values + r.st[0].values_bytes)
                ? r.st[0].batch_values + (trunk_hid_base - r.st[0].values) * r.st[0].batch_M
                : trunk_hid_base;
        size_t done = 0;
        while (done < batch_n) {
            const uint32_t m = static_cast<uint32_t>(std::min<size_t>(max_m, batch_n - done));
            if (!prefill_chunk(r, prompt.data() + done, *pos, m, why)) return false;
            if (r.st[0].mtp.ready && trunk_bva) {
                if (!mtp_run(r, prompt.data() + done + 1, trunk_bva, *pos, m, nullptr, why)) return false;
            }
            *pos += m;
            done += m;
        }
        return step(r, prompt.back(), (*pos)++, next, why, true, true);
    }
    constexpr size_t kChunk = 32;
    for (size_t pi = 0; pi < prompt.size(); ++pi) {
        const bool is_last = (pi + 1 == prompt.size());
        const bool check_io = is_last || ((pi + 1) % kChunk == 0);
        if (!step(r, prompt[pi], (*pos)++, next, why, is_last, check_io)) return false;
    }
    return true;
}

serve::GenerateResult VmEngine::generate(const serve::GenerateRequest& req, const serve::TokenSink& sink) {
    serve::GenerateResult res;
    struct ActiveGuard {
        std::atomic<uint32_t>& c;
        ActiveGuard(std::atomic<uint32_t>& x) : c(x) { c.fetch_add(1, std::memory_order_relaxed); }
        ~ActiveGuard() { c.fetch_sub(1, std::memory_order_relaxed); }
    } active_guard{active_sessions_};
    Replica& r = *reps_[rr_.fetch_add(1) % reps_.size()];
    std::lock_guard<std::mutex> lk(r.mu);
    const std::vector<int32_t> prompt = opt_.tokenize(req);
    if (prompt.empty()) {
        res.finish = serve::FinishReason::Error;
        res.error = "empty prompt";
        return res;
    }
    res.prompt_tokens = static_cast<uint32_t>(prompt.size());
    // Zero-Tax CPU Suffix Trie speculative cascade (auto-enabled by default, auto-disabled when B >= 3).
    spec_cascade::CascadeConfig sc_base;
    sc_base.enabled = true;
    spec_cascade::CascadeConfig sc_cfg = spec_cascade::config_from_env(sc_base);
    if (!serve::speculation_allowed(false, active_sessions_.load(std::memory_order_relaxed)) ||
        active_sessions_.load(std::memory_order_relaxed) > std::max(spec_plan_.max_batch_width, 2u))
        sc_cfg.enabled = false;
    spec_cascade::ZeroTaxCascade cascade(sc_cfg);
    if (sc_cfg.enabled) {
        cascade.reserve(prompt.size() + static_cast<size_t>(std::max(req.max_tokens, 0)));
        cascade.commit(prompt);
    }
    int32_t next = -1;
    std::string why;
    uint32_t pos = 0;
    const auto t0 = std::chrono::steady_clock::now();
    if (!prefill_batch(r, prompt, &pos, &next, &why)) {
        res.finish = serve::FinishReason::Error;
        res.error = why;
        return res;
    }
    const auto t1 = std::chrono::steady_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    struct DecodeClock {  // decode_ms on every exit path below
        serve::GenerateResult& r;
        std::chrono::steady_clock::time_point t;
        ~DecodeClock() { r.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }
    } clock{res, t1};
    res.finish = serve::FinishReason::Length;
    uint64_t spec_verified = 0, spec_accepted = 0;
    const RankState& r0 = r.st[0];
    const uint64_t trunk_hid_1 = r0.hc_va ? r0.hc_va : r0.res_va;
    const uint64_t trunk_hid_bva =
        (trunk_hid_1 && trunk_hid_1 >= r0.values && trunk_hid_1 < r0.values + r0.values_bytes)
            ? r0.batch_values + (trunk_hid_1 - r0.values) * r0.batch_M
            : trunk_hid_1;
    const uint64_t hid_bytes = uint64_t(std::max(r0.mtp.hc, 1u)) * r0.mtp.d_model * 4ull;
    const uint64_t mtp_hid_bva =
        (r0.mtp.ready && r0.mtp.st && r0.mtp.hid_va >= r0.mtp.st->values &&
         r0.mtp.hid_va < r0.mtp.st->values + r0.mtp.st->values_bytes)
            ? r0.mtp.st->batch_values + (r0.mtp.hid_va - r0.mtp.st->values) * r0.mtp.st->batch_M
            : r0.mtp.hid_va;
    uint64_t last_hid_va = trunk_hid_1;
    int mtp_k_cfg = 3;
    bool mtp_k_fixed = false;
    if (const char* ev = std::getenv("VEGAJET_MTP_K")) {
        mtp_k_cfg = std::max(0, std::min(static_cast<int>(RankState::kMaxVerifySnap), std::atoi(ev)));
        mtp_k_fixed = true;
    }
    double ema_accept = 1.5;  // live acceptance governor (adjusts K in [1..3] by default on rolling acceptance)
    for (int32_t i = 0; i < req.max_tokens;) {
        if (next == opt_.eos || std::find(opt_.stop.begin(), opt_.stop.end(), next) != opt_.stop.end()) {
            res.finish = serve::FinishReason::Stop;
            break;
        }
        ++res.completion_tokens;
        ++i;
        if (sc_cfg.enabled) cascade.commit(next);
        if (!sink(opt_.detokenize(next))) break;
        if (i >= req.max_tokens && be_->computes()) break;
        if (sc_cfg.enabled) {
            const auto cs = cascade.decide();
            std::vector<int32_t> draft;
            bool used_mtp = false;
            if (cs.source == spec_cascade::DraftSource::SUFFIX_ONLY && !cs.draft.empty()) {
                const size_t max_k = std::min<size_t>(
                    cs.draft.size(), std::min<size_t>(vm::kMaxBatchTokens - 1u, static_cast<size_t>(req.max_tokens - i)));
                draft.assign(cs.draft.begin(), cs.draft.begin() + static_cast<std::ptrdiff_t>(max_k));
            } else if (r0.mtp.ready && mtp_k_cfg > 0 && last_hid_va && pos > 0 && i < req.max_tokens) {
                int gov_k = mtp_k_fixed ? mtp_k_cfg
                                        : ((ema_accept >= 2.2) ? 4 : (ema_accept >= 1.2) ? 3 : (ema_accept >= 0.4) ? 2 : 1);
                const size_t K = std::min<size_t>(
                    static_cast<size_t>(std::min(mtp_k_cfg, gov_k)),
                    std::min<size_t>(r0.batch_M > 1 ? r0.batch_M - 1u : 1u, static_cast<size_t>(req.max_tokens - i)));
                if (K > 0) {
                    draft.reserve(K);
                    int32_t in_tok = next;
                    uint64_t hid = last_hid_va;
                    for (size_t k = 0; k < K; ++k) {
                        int32_t dtok = -1;
                        if (!mtp_run(r, &in_tok, hid, pos - 1u + static_cast<uint32_t>(k), 1u, &dtok, &why)) {
                            res.finish = serve::FinishReason::Error;
                            res.error = why;
                            return res;
                        }
                        draft.push_back(dtok);
                        in_tok = dtok;
                        hid = mtp_hid_bva;
                    }
                    used_mtp = true;
                }
            }
            if (!draft.empty()) {
                std::vector<int32_t> accepted;
                int32_t bonus = -1;
                const uint32_t pos0 = pos;
                if (!step_batch(r, next, draft, pos0, &accepted, &bonus, &why)) {
                    res.finish = serve::FinishReason::Error;
                    res.error = why;
                    return res;
                }
                const size_t acc = accepted.size();
                if (used_mtp) ema_accept = 0.7 * ema_accept + 0.3 * static_cast<double>(acc);
                if (r0.mtp.ready && trunk_hid_bva && hid_bytes) {
                    if (!used_mtp) {
                        // Suffix Trie bypassed MTP at pos0-1: catch up MTP KV at pos0-1 with (next, last_hid_va).
                        if (last_hid_va && pos0 > 0) {
                            if (!mtp_run(r, &next, last_hid_va, pos0 - 1u, 1u, nullptr, &why)) {
                                res.finish = serve::FinishReason::Error;
                                res.error = why;
                                return res;
                            }
                        }
                    }
                    const bool batch_verify_on = std::getenv("VEGAJET_BATCH_VERIFY_OFF") == nullptr;
                    if (acc > 0) {
                        // Sync MTP KV cache at [pos0 .. pos0+acc-1] with exact trunk hidden states.
                        const uint64_t sync_hid = batch_verify_on ? trunk_hid_bva : trunk_hid_1;
                        if (!mtp_run(r, accepted.data(), sync_hid, pos0, static_cast<uint32_t>(acc), nullptr, &why)) {
                            res.finish = serve::FinishReason::Error;
                            res.error = why;
                            return res;
                        }
                    }
                    last_hid_va = batch_verify_on ? (trunk_hid_bva + static_cast<uint64_t>(acc) * hid_bytes) : trunk_hid_1;
                }
                pos += static_cast<uint32_t>(1 + acc);
                spec_verified += draft.size();
                spec_accepted += acc;
                bool stopped = false;
                for (int32_t atok : accepted) {
                    if (atok == opt_.eos || std::find(opt_.stop.begin(), opt_.stop.end(), atok) != opt_.stop.end()) {
                        res.finish = serve::FinishReason::Stop;
                        stopped = true;
                        break;
                    }
                    ++res.completion_tokens;
                    ++i;
                    cascade.commit(atok);
                    if (!sink(opt_.detokenize(atok))) {
                        stopped = true;
                        break;
                    }
                    if (i >= req.max_tokens) break;
                }
                if (stopped) break;
                next = bonus;
                continue;
            }
        }
        if (r0.mtp.ready && last_hid_va && pos > 0) {
            if (!mtp_run(r, &next, last_hid_va, pos - 1u, 1u, nullptr, &why)) {
                res.finish = serve::FinishReason::Error;
                res.error = why;
                return res;
            }
        }
        if (!step(r, next, pos++, &next, &why, true)) {
            res.finish = serve::FinishReason::Error;
            res.error = why;
            return res;
        }
        last_hid_va = trunk_hid_1;
    }
    res.spec_verified = spec_verified;
    res.spec_accepted = spec_accepted;
    if (sc_cfg.enabled && cascade.stats().steps > 0) {
        std::fprintf(stderr,
                     "[vegajet] spec_cascade: steps=%llu suffix_only=%llu neural=%llu suffix_tokens=%llu "
                     "verified=%llu accepted=%llu mean_accept=%.2f\n",
                     static_cast<unsigned long long>(cascade.stats().steps),
                     static_cast<unsigned long long>(cascade.stats().suffix_only),
                     static_cast<unsigned long long>(cascade.stats().neural),
                     static_cast<unsigned long long>(cascade.stats().suffix_tokens),
                     static_cast<unsigned long long>(spec_verified),
                     static_cast<unsigned long long>(spec_accepted), res.mean_accept());
    }
    return res;
}

// ------------------------------------------------------------------------------------------------ mock backend

MockBackend::MockBackend(uint32_t ranks, uint64_t arena_bytes, std::function<int32_t(const std::vector<int32_t>&)> model)
    : r_(ranks), model_(std::move(model)) {
    for (uint32_t i = 0; i < ranks; ++i) {
        Rank& k = r_[i];
        k.arena.slab.va = (uint64_t(i) + 1) << 40;  // distinct per rank, like separate VRAM apertures
        k.arena.slab.size = arena_bytes;
        k.ring.resize(1024);
        for (auto& p : k.ring) p.header = kfd::kPacketTypeInvalid;
        k.q.ring_packets = 1024;
        k.q.ring_buf.host_ptr = k.ring.data();
        k.q.write_ptr = &k.wptr;
        k.q.read_ptr = &k.rptr;
        k.q.doorbell = &k.doorbell;
    }
}

bool MockBackend::read(uint32_t rank, uint64_t va, void* dst, size_t bytes) const {
    const auto& mem = r_[rank].mem;
    auto it = mem.upper_bound(va);
    if (it == mem.begin()) return false;
    --it;
    if (va + bytes > it->first + it->second.size()) return false;
    std::memcpy(dst, it->second.data() + (va - it->first), bytes);
    return true;
}

bool MockBackend::upload(uint32_t rank, uint64_t va, const void* src, size_t bytes, std::string* why) {
    Rank& k = r_[rank];
    const kfd::KfdArena& a = k.arena;
    if (va < a.slab.va || va + bytes > a.slab.va + a.slab.size) {
        if (why) *why = "upload outside the rank's arena";
        return false;
    }
    auto it = k.mem.upper_bound(va);
    if (it != k.mem.begin()) {
        --it;
        if (va >= it->first && va + bytes <= it->first + it->second.size()) {  // in-place update
            std::memcpy(it->second.data() + (va - it->first), src, bytes);
            return true;
        }
    }
    const auto* p = static_cast<const uint8_t*>(src);
    k.mem[va].assign(p, p + bytes);
    return true;
}

bool MockBackend::download(uint32_t rank, void* dst, uint64_t va, size_t bytes, std::string* why) {
    if (read(rank, va, dst, bytes)) return true;
    if (why) *why = "download of unwritten memory";
    return false;
}

bool MockBackend::kernel(uint32_t rank, const std::string& name, uint64_t* ko, std::string*) {
    auto& ks = r_[rank].kernels;
    auto it = ks.find(name);
    if (it == ks.end()) it = ks.emplace(name, 0x7000000000ull + ks.size() * 0x1000).first;
    *ko = it->second;
    return true;
}

bool MockBackend::share(uint32_t owner, uint64_t va, uint64_t, std::string* why) {
    if (owner >= r_.size()) {
        if (why) *why = "bad owner";
        return false;
    }
    shared.emplace_back(owner, va);
    return true;
}

bool MockBackend::submit_token(uint32_t rank, const std::vector<kfd::TokenLaunch>& launches,
                               const std::vector<uint8_t>& kernargs, std::string* why) {
    Rank& k = r_[rank];
    const uint64_t before = k.doorbell;
    if (!kfd::aql_submit_token(k.q, launches, 0, why)) return false;
    if (k.doorbell != before) ++k.doorbells;
    k.packets += launches.size() + 1;
    // "execute": the head launch reads the IO block (found through the first kernarg's status pointer) and writes
    // the greedy next token.
    uint64_t st = 0;
    std::vector<uint8_t> dev(kernargs.size());
    if (!read(rank, launches[0].kernarg, dev.data(), dev.size()) || dev != kernargs) {
        if (why) *why = "device kernargs differ from the host copy";
        return false;
    }
    std::memcpy(&st, kernargs.data() + 16, 8);
    k.io = st - offsetof(IoBlock, status);
    IoBlock io;
    if (!read(rank, k.io, &io, sizeof io)) return false;
    k.ctx.resize(io.position);
    k.ctx.push_back(io.token);
    io.next = model_(k.ctx);
    return upload(rank, k.io, &io, sizeof io, why);
}

bool MockBackend::wait(uint32_t rank, std::string*) {
    Rank& k = r_[rank];
    k.rptr = k.q.next_write_idx;  // the "CP" consumed everything
    return true;
}

// ------------------------------------------------------------------------------------------------ KFD backend

namespace {

class KfdBackend : public Backend {
public:
    std::string name() const override { return "kfd"; }
    uint32_t ranks() const override { return n_; }
    kfd::KfdArena& arena(uint32_t r) override { return dev_.vram_arena(r); }
    bool upload(uint32_t r, uint64_t va, const void* src, size_t bytes, std::string* why) override {
        if (dev_.upload_to_vram(r, va, src, bytes)) return true;
        if (why) *why = "upload_to_vram failed";
        return false;
    }
    bool download(uint32_t r, void* dst, uint64_t va, size_t bytes, std::string* why) override {
        if (dev_.download_from_vram(r, dst, va, bytes)) return true;
        if (why) *why = "download_from_vram failed";
        return false;
    }
    bool kernel(uint32_t r, const std::string& name, uint64_t* ko, std::string* why) override {
        const kfd::LoadedKernel* k = dev_.get_kernel(r, name);
        if (!k) {
            if (why) *why = "kernel not loaded (build the gpu-gate hsaco targets)";
            return false;
        }
        kern_[{r, k->kd_gpu_va}] = k;
        *ko = k->kd_gpu_va;
        return true;
    }
    // Peer access to arena memory is not implemented (arena BOs are local and cached): refuse instead of pretending.
    bool share(uint32_t, uint64_t, uint64_t, std::string* why) override {
        if (why) *why = "peer mapping of arena memory is not implemented on the KFD backend";
        return false;
    }
    // The device's PEER_BAR_P2P window: per-GPU payload (PUBLIC|COHERENT, write-combined over BAR) and flag (UNCACHED)
    // slices, each mapped into every GPU at the same VA, which is what ArTile's raw peer pointers require.
    bool peer_buffers(uint32_t r, uint64_t rx_bytes, uint64_t flag_bytes, uint64_t* rx, uint64_t* flag) override {
        if (dev_.allreduce_transport() != kfd::AllReduceTransport::PeerBarP2P || r >= dev_.num_gpus() ||
            rx_bytes > dev_.p2p_payload_slice_bytes(r) || flag_bytes > kfd::kArFlagGpuBytes || !dev_.p2p_payload_slice_va(r) ||
            !dev_.mailbox_flags_gpu_va())
            return false;
        *rx = dev_.p2p_payload_slice_va(r);
        *flag = dev_.mailbox_flags_gpu_va() + uint64_t(r) * kfd::kArFlagGpuBytes;
        return true;
    }
    bool submit_token(uint32_t r, const std::vector<kfd::TokenLaunch>& launches, const std::vector<uint8_t>& ka,
                      std::string* why) override {
        for (size_t i = 0; i < launches.size(); ++i) {
            const auto& l = launches[i];
            const auto it = kern_.find({r, l.kernel_object});
            if (it == kern_.end() ||
                !dev_.enqueue_kernel(r, *it->second, l.grid_x, 1, 1, l.workgroup_x, 1, 1, ka.data() + i * kKernargBytes,
                                     24)) {
                if (why) *why = "enqueue_kernel failed";
                return false;
            }
        }
        if (dev_.submit_batch(r)) return true;  // one doorbell for the whole token
        if (why) *why = "submit_batch failed";
        return false;
    }
    bool submit_batch_dispatches(uint32_t r, const std::vector<BatchDispatch>& dispatches, std::string* why) override {
        if (dispatches.empty()) return true;
        for (const auto& d : dispatches) {
            const auto it = kern_.find({r, d.kernel_object});
            if (it == kern_.end() ||
                !dev_.enqueue_kernel(r, *it->second, d.grid_x, d.grid_y, d.grid_z, d.wg_x, d.wg_y, d.wg_z,
                                     d.kernarg, d.kernarg_bytes, d.barrier)) {
                if (why) *why = "enqueue_kernel (batch) failed";
                return false;
            }
        }
        if (dev_.submit_batch(r)) return true;
        if (why) *why = "submit_batch (batch) failed";
        return false;
    }
    bool wait(uint32_t r, std::string* why) override {
        if (dev_.wait_idle(r)) return true;
        if (why) *why = "wait_idle timed out";
        return false;
    }
    std::string rank_bdf(uint32_t r) const override {
        return r < dev_.devices().size() ? dev_.devices()[r].bdf : std::string();
    }
    kfd::Device dev_;
    uint32_t n_ = 0;
    std::map<std::pair<uint32_t, uint64_t>, const kfd::LoadedKernel*> kern_;
};

}  // namespace

std::shared_ptr<Backend> open_kfd_backend(uint32_t ranks, const std::string& hsaco_dir, std::string* why) {
    const auto fail = [why](const std::string& w) {
        if (why) *why = w;
        return std::shared_ptr<Backend>();
    };
    if (!kfd::Device::compiled_with_gpu()) return fail("this build has no GPU runtime (VEGAJET_CPU_ONLY)");
    const char* allow = std::getenv("VJ_ALLOW_GPU");
    if (!allow || std::strcmp(allow, "1") != 0)
        return fail("refusing to open /dev/kfd: export VJ_ALLOW_GPU=1 (and hold the gpuq lease) to run on the GPUs");
    if (kfd::queue_userptr_requested())
        return fail("the universal engine runs only with kernel-owned GTT queue memory; unset VEGAJET_QUEUE_USERPTR");
    auto b = std::make_shared<KfdBackend>();
    std::string e;
    if (!b->dev_.init(30.5, 64, &e)) return fail("kfd init: " + e);
    if (b->dev_.num_gpus() < ranks)
        return fail("need " + std::to_string(ranks) + " GPUs, found " + std::to_string(b->dev_.num_gpus()));
    if (!b->dev_.load_hsaco_dir(hsaco_dir, &e)) return fail("loading " + hsaco_dir + ": " + e);
    // The VM kernels live in their own gated code object, which load_hsaco_dir does not list (the production
    // engines never dispatch them). Exactly one variant is loaded -- the twins define the same symbols: the
    // -disable-machine-licm build, the only one with 0 SGPR spills (the LICM build spills 2-4 SGPRs to VGPR lanes
    // in 7 of 9 kernels, which the runtime's zero-spill preflight refuses).
    const std::string resolved_dir = kfd::resolve_hsaco_dir(hsaco_dir);
    std::string vm_obj = resolved_dir + "/vj_universal_vm_nolicm.hsaco";
    if (std::FILE* vf = std::fopen(vm_obj.c_str(), "rb")) {
        std::fclose(vf);
    } else {
        vm_obj = resolved_dir + "/vj_universal_vm.hsaco";
    }
    if (!b->dev_.load_code_object(vm_obj, &e)) return fail("loading " + vm_obj + ": " + e);
    // routed IQ experts (Kernel::MoeIq): their per-type kernels are a second gated object, loaded when built
    const std::string iq_obj = kfd::resolve_hsaco_dir(hsaco_dir) + "/vj_vm_moe_iq.hsaco";
    if (std::FILE* f = std::fopen(iq_obj.c_str(), "rb")) {
        std::fclose(f);
        if (!b->dev_.load_code_object(iq_obj, &e)) return fail("loading " + iq_obj + ": " + e);
    }
    // batched M>1 GEMM & ops + persistent M<=12 verify + straight-line M=1 super-kernels + Sidecar 2/3 modules
    const char* straight_obj = std::getenv("VJ_VM_SUBPROF") ? "vj_vm_straight_prof.hsaco" : "vj_vm_straight.hsaco";
    bool eq2_loaded = false;
    for (const char* bobj : {"vj_vm_gemm.hsaco", "vj_vm_batch_ops.hsaco", "vj_vm_verify.hsaco", straight_obj,
                             "vj_moe_eq2.hsaco", "vj_prefill_w4a8.hsaco", "vj_prefill_seq.hsaco"}) {
        const std::string p = kfd::resolve_hsaco_dir(hsaco_dir) + "/" + bobj;
        if (std::FILE* f = std::fopen(p.c_str(), "rb")) {
            std::fclose(f);
            if (!b->dev_.load_code_object(p, &e)) return fail("loading " + p + ": " + e);
            if (std::strcmp(bobj, "vj_moe_eq2.hsaco") == 0) eq2_loaded = true;
        }
    }
    if (eq2_loaded && vegajet::eq2::moe_union_enabled()) {
        vegajet::eq2::eq2_install_submit(
            [](const vegajet::eq2::Eq2Dispatch& d, void* user) -> bool {
                auto* kb = static_cast<KfdBackend*>(user);
                return kb && d.ok && d.n_union > 0u && d.gu_grid[0] > 0u && d.down_grid[0] > 0u;
            },
            b.get());
    }
    b->n_ = ranks;
    return b;
}

universal::EngineFactory make_factory(Options opt, std::shared_ptr<Backend> backend, std::string hsaco_dir) {
    return [opt, backend, hsaco_dir](const universal::Executor& ex, std::string* why) -> std::unique_ptr<universal::Engine> {
        std::shared_ptr<Backend> be = backend;
        if (!be) be = open_kfd_backend(opt.tp * opt.dp, hsaco_dir, why);
        if (!be) return nullptr;
        return VmEngine::create(ex, be, opt, why);
    };
}

}  // namespace vegajet::vmengine
