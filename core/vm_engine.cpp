// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_engine.hpp"

#include "core/engram_hash.hpp"
#include "core/host_tiering.hpp"
#include "core/hot_cluster.hpp"
#include "core/kfd_queue_memory.hpp"
#include "core/sharder.hpp"
#include "core/vm_weight_upload.hpp"
#include "ops/kernels/vj_vm_engram.hpp"
#include "ops/universal_support.hpp"

#include <algorithm>
#include <chrono>
#include <set>
#include <cstdlib>
#include <cstring>

namespace vegajet::vmengine {

namespace {

constexpr uint64_t kAlign = 256;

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
    std::vector<shard::Range> split;   // per rank: [begin, end) of each expert's rows, 32-row units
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
    e->plan_ = vmplan::build_token_plan(ex.description(), ex.formats().expert, e->opt_.tp);
    if (!e->plan_.complete()) return fail("the token plan has unimplemented capabilities: " + e->plan_.summary());
    for (const auto& l : e->plan_.launches) e->ops_ += static_cast<uint32_t>(l.ops.size());
    if (!e->setup_engram(ex, why)) return nullptr;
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
    std::set<std::string> host_tables;
    for (const auto& tb : ex.description().tables) host_tables.insert(tb.tensor);
    for (const auto& t : ex.tensors()) {
        Weight x{t.name, layer_of(t.name), 0, 0, 0, false, 1.0, 0, false, 1, 0, {}};
        if (host_tables.count(t.name)) {  // n-gram tables stay host-mapped; rows are gathered per token
            x.host = true;
            w.push_back(x);
            continue;
        }
        if (t.role == quant::TensorRole::Other || t.shape.size() < 2) {
            uint64_t n = 1;
            for (uint64_t d : t.shape) n *= d;
            x.bytes = n * 4;
            x.rows = n;
            x.cols = 1;
        } else {
            x.expert = t.role == quant::TensorRole::RoutedMoE;
            const auto fmt = x.expert ? ex.formats().expert : ex.formats().dense;
            x.cols = t.shape[0];
            x.experts = x.expert && m.moe.n_experts && t.shape[1] % m.moe.n_experts == 0 ? m.moe.n_experts : 1;
            x.per = t.shape[1] / x.experts;
            x.split = shard::split_rows(x.per, std::vector<double>(tp, 1.0), shard::kRowUnit);
            if (x.split.size() != tp) return fail(x.name + ": row split does not cover " + std::to_string(tp) + " ranks");
            uint64_t widest = 0;
            for (const auto& r : x.split) widest = std::max(widest, r.size());
            x.rows = widest * x.experts;  // allocation bound: the widest rank's slice of every expert
            x.bytes = universal::tensor_bytes(fmt, t.disk_type, x.rows, x.cols);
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
        std::string hw;
        if (!hotva::apply_hot_cluster(a, hp, &hw)) return fail("rank " + std::to_string(rank) + " hot tier: " + hw);
        std::map<std::string, uint64_t> hot_va;
        for (const auto& h : hp.hot) hot_va[h.name] = a.slab.va + h.offset;
        s.hot_bytes = hp.hot_bytes;
        for (auto& x : w) {
            const auto it = hot_va.find(x.name);
            WeightRec rec;
            rec.name = x.name;
            rec.layer = x.layer;
            rec.bytes = x.bytes;
            rec.rows = x.split.empty() ? x.rows : x.split[t].size() * x.experts;  // this rank's exact slice
            rec.cols = x.cols;
            rec.hot = it != hot_va.end();
            if (x.host) {  // host-mapped table: no device allocation
                s.weights.push_back(rec);
                continue;
            }
            rec.va = rec.hot ? it->second : a.alloc(x.bytes, kAlign, kfd::Tier::COLD);
            if (!rec.va) return fail("rank " + std::to_string(rank) + ": the arena cannot hold " + x.name);
            s.weight_bytes += x.bytes;
            s.weights.push_back(rec);
        }
        if (opt_.upload_weights) {  // disk rows -> device image -> 4 MiB double-buffered staging -> arena VA
            if (!streamer) {
                streamer = std::make_unique<WeightStreamer>();
                std::string ow;
                if (!streamer->open(ex.artifact(), &ow)) return fail("weights: " + ow);
            }
            for (size_t i = 0; i < w.size(); ++i) {
                WeightRec& rec = s.weights[i];
                if (w[i].host) continue;
                const GgufTensorInfo* gi = streamer->find(rec.name);
                if (!gi) return fail("weights: " + rec.name + " is not in the artifact");
                uint64_t rows_all = 1;
                for (uint32_t d = 1; d < gi->n_dims; ++d) rows_all *= gi->ne[d];
                const bool projection = w[i].cols > 1;  // vectors / Other tensors were sized as FP32 (cols = 1)
                const auto fmt = ex.tensors()[i].role == quant::TensorRole::RoutedMoE ? ex.formats().expert : ex.formats().dense;
                TensorImage img;
                std::string iw;
                if (!projection) {
                    if (!streamer->image(rec.name, fmt, false, 0, rows_all, &img, &iw)) return fail("weights: " + iw);
                } else {
                    const shard::Range r = w[i].split[t];
                    if (r.size() == 0) continue;  // this rank's row slice is empty (rows < 32 x rank)
                    // one image per expert slice, concatenated plane by plane: at TP=1 this is the whole-tensor image
                    std::vector<TensorImage> parts(w[i].experts);
                    for (uint64_t e = 0; e < w[i].experts; ++e)
                        if (!streamer->image(rec.name, fmt, true, e * w[i].per + r.begin, e * w[i].per + r.end, &parts[e], &iw))
                            return fail("weights: " + iw);
                    const size_t planes = parts[0].plane_off.empty() ? 1 : parts[0].plane_off.size();
                    for (size_t pl = 0; pl < planes; ++pl) {
                        img.plane_off.push_back(img.bytes.size());
                        for (const auto& part : parts) {
                            const uint64_t b = part.plane_off.empty() ? 0 : part.plane_off[pl];
                            const uint64_t e = pl + 1 < planes ? part.plane_off[pl + 1] : part.bytes.size();
                            img.bytes.insert(img.bytes.end(), part.bytes.begin() + long(b), part.bytes.begin() + long(e));
                        }
                    }
                }
                if (img.bytes.size() > rec.bytes)
                    return fail("weights: " + rec.name + " image " + std::to_string(img.bytes.size()) + " B exceeds its " +
                                std::to_string(rec.bytes) + " B allocation");
                const uint64_t before = streamer->stats().chunks;
                if (!streamer->stage(img, [&](uint64_t off, const void* p, size_t n) {
                        std::string uw;
                        return be_->upload(rank, rec.va + off, p, n, &uw);
                    }, &iw))
                    return fail("weights: " + rec.name + ": " + iw);
                rec.image_bytes = img.bytes.size();
                if (img.plane_off.size() > 1) rec.scale_va = rec.va + img.plane_off[1];
                s.uploaded_bytes += img.bytes.size();
                s.upload_chunks += streamer->stats().chunks - before;
            }
        }
        // workspace: IO block, activation ping-pong (2 x max(d_model, ff) FP32), AllReduce rx [tp][rows] + flags
        const uint64_t width = std::max<uint64_t>({m.d_model, m.dense_ff, m.moe.expert_ff, 1u});
        s.io = a.alloc(sizeof(IoBlock), kAlign, kfd::Tier::HOT);
        s.act = a.alloc(2 * width * 4, kAlign, kfd::Tier::HOT);
        if (tp > 1) {
            s.rx = a.alloc(uint64_t(tp) * m.d_model * 4, kAlign, kfd::Tier::HOT);
            s.flag = a.alloc(uint64_t(tp) * ((m.d_model + 255) / 256) * 4, kAlign, kfd::Tier::HOT);
            if (!s.rx || !s.flag) return fail("rank " + std::to_string(rank) + ": no room for AllReduce buffers");
            std::string sw;
            if (!be_->share(rank, s.rx, uint64_t(tp) * m.d_model * 4, &sw) ||
                !be_->share(rank, s.flag, uint64_t(tp) * ((m.d_model + 255) / 256) * 4, &sw))
                return fail("rank " + std::to_string(rank) + ": peer mapping failed: " + sw);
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
        uint32_t barrier_slot = 0;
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
                d.eps = 1e-6f;
                if (eng_idx >= 0 && (op == vm::EngramRows || op == vm::EngramGate || op == vm::EngramDelta)) {
                    d.aux0 = static_cast<uint32_t>(eng_idx);  // patched to the descriptor VA below
                    d.flags = 0x80000000u;
                    prog.push_back(d);
                    continue;
                }
                if (eng_idx >= 0 && is_gemv(op)) {  // engram_kv: normed rows -> kv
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
                    const std::string& role = op_role;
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
                    if (w) {
                        // shape: the reduction width must be the blueprint's ne[0]; the VA must lie in the allocation
                        const blueprint::TensorSpec* spec = nullptr;
                        for (const auto& ts : ex.description().tensors)
                            if (ts.name == w->name) spec = &ts;
                        bool shape_ok = spec != nullptr;
                        if (spec) {
                            shape_ok = false;
                            for (const auto& sh : spec->shapes) shape_ok = shape_ok || sh.empty() || sh[0] == 0 || sh[0] == w->cols;
                        }
                        if (!shape_ok || w->cols <= 1 || w->va == 0 || w->image_bytes > w->bytes)
                            return fail(w->name + ": shape / VA bounds do not match the blueprint (" +
                                        std::to_string(w->cols) + " cols)");
                        d.ptr0 = w->va;
                        d.ptr3 = w->scale_va;
                        d.rows = static_cast<uint32_t>(w->rows);
                        d.cols = static_cast<uint32_t>(w->cols);
                        if (w->name.find("exps") != std::string::npos) d.flags |= vm::NonTemporalWeights;
                        ++bound_gemvs;
                    }
                    d.ptr1 = s.act + 4ull * std::max<uint64_t>(m.d_model, 1) * ping;
                    d.ptr2 = s.act + 4ull * std::max<uint64_t>(m.d_model, 1) * (ping ^ 1u);
                    ping ^= 1u;
                } else if (op == vm::GridBarrier) {
                    d.ptr0 = s.io + offsetof(IoBlock, reserved) + 4ull * (barrier_slot++ % 12);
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
                    d.aux0 = static_cast<uint32_t>(ars.size());  // patched to a VA below
                    ars.push_back(ad);
                } else {
                    d.ptr0 = s.act;
                    d.ptr1 = s.io;
                }
                prog.push_back(d);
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
            for (size_t i = 0; i < engs.size(); ++i) engs[i].gate = gate_va + i * 64ull * 4;
            for (auto& d : prog)
                if (d.flags == 0x80000000u) {
                    d.ptr0 = eng_va + uint64_t(d.aux0) * sizeof(vm::EngramDesc);
                    d.flags = 0;
                    d.aux0 = 0;
                }
            std::string ew;
            if (!be_->upload(rank, eng_va, engs.data(), engs.size() * sizeof(vm::EngramDesc), &ew)) return fail(ew);
        }
        s.programs = a.alloc(prog.size() * sizeof(vm::VjVmOpDesc), kAlign, kfd::Tier::HOT);
        s.kernargs = a.alloc(range.size() * kKernargBytes, kAlign, kfd::Tier::HOT);
        if (!s.programs || !s.kernargs || (!ars.empty() && !ar_va)) return fail("no room for the token programs");
        std::vector<uint8_t> ka(range.size() * kKernargBytes, 0);
        std::string uw;
        for (size_t i = 0; i < range.size(); ++i) {
            const uint64_t pva = s.programs + uint64_t(range[i].first) * sizeof(vm::VjVmOpDesc);
            const uint64_t st = s.io + offsetof(IoBlock, status);
            std::memcpy(&ka[i * kKernargBytes], &pva, 8);
            std::memcpy(&ka[i * kKernargBytes + 8], &range[i].second, 4);
            std::memcpy(&ka[i * kKernargBytes + 12], &opt_.cache_policy, 4);
            std::memcpy(&ka[i * kKernargBytes + 16], &st, 8);
            uint64_t ko = 0;
            const char* kn = vmplan::kernel_name(plan_.launches[i].kernel);
            if (!be_->kernel(rank, kn, &ko, &uw)) return fail(std::string("kernel ") + kn + ": " + uw);
            s.launches.push_back({ko, s.kernargs + i * kKernargBytes, opt_.workgroups * 256u, 256, 0});
        }
        s.kernarg_host = ka;
        s.bound_gemvs = bound_gemvs;
        if (!be_->upload(rank, s.programs, prog.data(), prog.size() * sizeof(vm::VjVmOpDesc), &uw) ||
            !be_->upload(rank, s.kernargs, ka.data(), ka.size(), &uw) ||
            (!ars.empty() && !be_->upload(rank, ar_va, ars.data(), ars.size() * sizeof(vmar::ArTileDesc), &uw)))
            return fail(uw);
    }
    return true;
}

VmEngine::~VmEngine() {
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

bool VmEngine::reset_sequence(Replica& r, std::string* why) {
    r.history.clear();
    for (size_t t = 0; t < r.ranks.size(); ++t)
        for (const auto& [va, bytes] : r.st[t].seq_regions) {
            const std::vector<uint8_t> zero(bytes, 0);
            if (!be_->upload(r.ranks[t], va, zero.data(), zero.size(), why)) return false;
        }
    resets_.fetch_add(1);
    return true;
}

bool VmEngine::step(Replica& r, int32_t tok, uint32_t pos, int32_t* next, std::string* why) {
    if (pos == 0 && !reset_sequence(r, why)) return false;
    if (eng_.on) {
        if (!engram_step(r, tok, pos, why)) return false;
        r.history.push_back(tok);
    }
    for (size_t t = 0; t < r.ranks.size(); ++t) {
        const uint32_t in[2] = {static_cast<uint32_t>(tok), pos};
        if (!be_->upload(r.ranks[t], r.st[t].io, in, sizeof in, why)) return false;
    }
    for (size_t t = 0; t < r.ranks.size(); ++t)
        if (!be_->submit_token(r.ranks[t], r.st[t].launches, r.st[t].kernarg_host, why)) return false;
    for (size_t t = 0; t < r.ranks.size(); ++t)
        if (!be_->wait(r.ranks[t], why)) return false;
    IoBlock io;
    if (!be_->download(r.ranks[0], &io, r.st[0].io, sizeof io, why)) return false;
    if (io.status) {
        if (why) *why = "kernel status " + std::to_string(io.status) + (io.status & 2 ? " (AllReduce timeout)" : " (bad descriptor)");
        return false;
    }
    *next = io.next;
    return true;
}

serve::GenerateResult VmEngine::generate(const serve::GenerateRequest& req, const serve::TokenSink& sink) {
    serve::GenerateResult res;
    Replica& r = *reps_[rr_.fetch_add(1) % reps_.size()];
    std::lock_guard<std::mutex> lk(r.mu);
    const std::vector<int32_t> prompt = opt_.tokenize(req);
    if (prompt.empty()) {
        res.finish = serve::FinishReason::Error;
        res.error = "empty prompt";
        return res;
    }
    res.prompt_tokens = static_cast<uint32_t>(prompt.size());
    int32_t next = -1;
    std::string why;
    uint32_t pos = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int32_t t : prompt)  // prefill as decode steps (the batched prefill path is a separate planner)
        if (!step(r, t, pos++, &next, &why)) {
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
    for (int32_t i = 0; i < req.max_tokens; ++i) {
        if (next == opt_.eos) {
            res.finish = serve::FinishReason::Stop;
            break;
        }
        ++res.completion_tokens;
        if (!sink(opt_.detokenize(next))) break;
        if (!step(r, next, pos++, &next, &why)) {
            res.finish = serve::FinishReason::Error;
            res.error = why;
            return res;
        }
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
    // Arena chunks are allocated with map_all_gpus, so every rank's VRAM is already in every rank's VA space
    // (PEER_BAR_P2P large-BAR mapping on the rig); nothing more to map.
    bool share(uint32_t, uint64_t, uint64_t, std::string*) override { return true; }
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
    bool wait(uint32_t r, std::string* why) override {
        if (dev_.wait_idle(r)) return true;
        if (why) *why = "wait_idle timed out";
        return false;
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
