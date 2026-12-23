// SPDX-License-Identifier: AGPL-3.0-only
// test_ds41_98pct_rank_ledger PACK layers.csv [all|A|Ar|C|Cm|D2] [rank_bytes.json]
// Default ledger mode: metadata only. The separate --fitq-t3 integration mode
// exercises a sparse upload and host AQL graph. In ledger mode the Q3
// fixture supplies shapes, not FITQ images or evidence of executable FITQ kernels.
#include "core/ds41_bringup.hpp"
#include "core/ds41_defaults.hpp"
#include "core/ds41_dispatch_hot.hpp"
#include "core/ds41_verify_pass.hpp"
#include "core/ds41_verify_tree.hpp"
#include "core/vm_weight_upload.hpp"
#include "core/vm_dataflow.hpp"
#include "ops/kernels/vj_ds41_fitq_gu.hip"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"
#include "ops/kernels/vj_ds41_verify_idx.hpp"
#include "tests/ds41_plan_fixture.hpp"
#include "models/ds41_names.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "ops/kernels/vj_ds41_verify_router_onepass.hpp"
#include "ops/kernels/vj_router_math.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

using namespace vegajet;
namespace mf = vjpack::manifest;
namespace ve = vmengine;
namespace hot = ve::ds41hot;
namespace fs = std::filesystem;
namespace vegajet::vmengine {
struct Ds41VerifyPacketsTest {
    static bool cone(VmEngine& engine, std::string* why, uint32_t pos, uint32_t m, uint32_t layers) {
        std::vector<int32_t> tokens(m);
        return engine.prefill_chunk(*engine.replicas()[0], tokens.data(), pos, m, why, nullptr,
                                    false, false, 0, nullptr, layers);
    }
    static bool run(VmEngine& engine, std::string* why, uint32_t pos = 0, uint32_t m = 12,
                    bool seed = false, bool* hit = nullptr, const ds41tree::Tree* tree = nullptr) {
        Ds41VerifyPass pass{};
        int32_t tokens[12]{}, preds[12]{};
        if (tree) {
            if (seed || tree->M != m || m > 12) return false;
            pass.tree_anc = tree->anc;
            std::copy_n(tree->token.begin(), m, tokens);
        }
        const bool ok = engine.prefill_chunk(*engine.replicas()[0], tokens, pos, m, why, seed ? nullptr : preds,
                                             !seed, false, 0, seed ? nullptr : &pass, 40, seed);
        if (hit) *hit = pass.full_template_hit;
        return ok;
    }
};
}
namespace {
using Bytes = uint64_t;
constexpr Bytes MiB = 1ull << 20, limit = 299 * (1ull << 30) / 10;
constexpr Bytes outside = 36 * MiB, reserve = (128 + 8) * MiB;
constexpr Bytes arena = (limit - outside) / (2 * MiB) * (2 * MiB);
constexpr Bytes q3 = 5120 * 768 / 32 * 12 + 5120 * 768 / 64 * 4 + 16;
constexpr Bytes align256(Bytes n) { return (n + 255) / 256 * 256; }
static_assert(limit == 32104880537 && arena == 32065454080 && q3 == 1720336);

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}
#define CHECK(x) require(bool(x), std::string("line ") + std::to_string(__LINE__) + ": " #x)

struct Layer {
    unsigned n = 0, tile = 0; // 0: guarded g64; 96/80: signed t3/t25
    uint32_t codec() const { return tile == 96 ? mf::VJ_FMT_FITQ_T3 : tile == 80 ? mf::VJ_FMT_FITQ_T25 : 0u; }
    Bytes bank(bool signed_t3 = false) const {
        if (!tile) return 3 * align256(n * q3);
        if (signed_t3) return n * 4436992ull + align256(1472);
        return n * (tile == 96 ? 4436992ull : 3699712ull) + align256(928 * n + 640);
    }
    Bytes price() const { return bank() + 10240 * n + 2 * align256(4 * n); }
};
using Schedule = std::array<Layer, 40>;
struct Target { unsigned n, t3, t25; Bytes price; };
// Independent plans.json totals. Do NOT use arena_proxy to admit candidates.
const std::map<std::string, Target> targets = {
    {"A", {5368, 0, 0, 27759328000}}, {"Ar", {5368, 0, 0, 27759317760}},
    {"C", {6248, 6248, 0, 27792195328}}, {"Cm", {7128, 1816, 5312, 27790147840}},
    {"D2", {6672, 4112, 2560, 27790780416}}};

Bytes number(const std::string& field) {
    Bytes n = 0;
    auto end = field.data() + field.size();
    auto parsed = std::from_chars(field.data(), end, n);
    require(parsed.ec == std::errc{} && parsed.ptr == end, "bad unsigned CSV integer: " + field);
    return n;
}

std::map<std::string, Schedule> schedules(std::istream& in, const std::string& id) {
    std::map<std::string, Schedule> out;
    for (const auto& t : targets) if (id == t.first || id == "all") out[t.first] = {};
    require(!out.empty(), "unknown scenario: " + id);
    std::string line;
    const std::string header = "arch,layer,format,count,pins8,bank,price";
    CHECK(std::getline(in, line));
    if (!line.empty() && line.back() == '\r') line.pop_back();
    CHECK(line == header || line.rfind(header + ",", 0) == 0);
    const auto commas = std::count(line.begin(), line.end(), ',');
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream row(line);
        std::string name, index, fmt, count, pins, bank, price;
        CHECK(std::getline(row, name, ','));
        if (!out.count(name)) continue; // full blueprint has other experimental architectures
        CHECK(std::count(line.begin(), line.end(), ',') == commas);
        for (auto* f : {&index, &fmt, &count, &pins, &bank, &price}) CHECK(std::getline(row, *f, ','));
        const auto i = number(index), n = number(count);
        require(i < 40 && !out.at(name)[i].n, "duplicate or invalid layer " + name + ":" + index);
        CHECK(n >= 96 && n <= 224 && n % 8 == 0 && number(pins) <= n);
        CHECK(fmt == "g64" || fmt == "t3" || fmt == "t25");
        Layer l{unsigned(n), fmt == "g64" ? 0u : fmt == "t3" ? 96u : 80u};
        require(l.bank() == number(bank) && l.price() == number(price), name + ":" + index + " bank/price mismatch");
        out.at(name)[i] = l;
    }
    CHECK(in.eof() && !in.bad());
    for (const auto& [name, plan] : out) {
        const auto& t = targets.at(name);
        Target sum{};
        for (auto l : plan) {
            CHECK(l.n && (name != "A" || l.n == 128 || l.n == 136));
            sum.n += l.n;
            if (l.tile == 96) sum.t3 += l.n;
            if (l.tile == 80) sum.t25 += l.n;
            sum.price += l.price();
        }
        require(sum.n == t.n && sum.t3 == t.t3 && sum.t25 == t.t25 && sum.price == t.price,
                name + " differs from plans.json");
    }
    return out;
}

struct Fixture {
    char dir[32] = "./ledger-XXXXXX";
    Fixture() { CHECK(::mkdtemp(dir)); }
    ~Fixture() { std::error_code ec; fs::remove_all(dir, ec); }
};

// Rebuild the sparse Recipe D shape carrier. Preserve every non-backbone record,
// especially the actual sparse DSpark source IDs. Backbone IDs are placeholders.
void resize(const bringup::Result& base, const Schedule& plan, const std::string& dir, bool signed_t3 = false) {
    auto man = base.manifest;
    man.source_dir = base.source_dir;
    man.prune.kept_experts = 0;
    std::map<unsigned, unsigned> widths, formats;
    for (auto& layer : man.prune.layers) {
        const auto n = plan.at(layer.layer).n;
        formats[plan.at(layer.layer).codec()] += n;
        // Recipe D's MTP ids are positions in the original layer-zero list.
        // Preserve that prefix when testing actual router gathers on upload.
        if (signed_t3 && layer.layer == 0) {
            CHECK(layer.ids.size() <= n);
            for (unsigned id = 0; layer.ids.size() < n; ++id)
                if (std::find(layer.ids.begin(),layer.ids.end(),id) == layer.ids.end()) layer.ids.push_back(id);
        } else {
            layer.ids.resize(n);
            std::iota(layer.ids.begin(), layer.ids.end(), 0u);
        }
        man.prune.kept_experts = std::max<Bytes>(man.prune.kept_experts, n);
        ++widths[n];
    }
    mf::Index idx;
    auto append = [&](mf::IndexEntry e) {
        e.offset = idx.data_bytes;
        idx.data_bytes += e.bytes;
        idx.entries.push_back(std::move(e));
    };
    for (auto e : base.index.entries) {
        vegajet::ds41::Name x;
        if (vegajet::ds41::classify(e.name, x) && x.layer >= 0 && x.mtp < 0) {
            const unsigned n = plan.at(x.layer).n;
            if (x.expert >= 0) {
                if (x.expert) continue;
                if (auto fmt = plan[x.layer].codec()) {
                    e.format = fmt; e.group = mf::kFitqFwhtH128;
                    e.disk_type = 0x3c800000; // positive test unit; W7 index, not a signed disk ABI
                    if (signed_t3) {
                        e.group = mf::kFitqSigned128;
                        std::memcpy(&e.disk_type, &mf::kFitqT3Unit, 4);
                    }
                    e.bytes = ve::fitq_image_bytes(fmt, e.rows, e.cols);
                }
                for (unsigned j = 0; j < n; ++j) {
                    e.name = vegajet::ds41::hf_name_of("layers." + std::to_string(x.layer) + ".", x.role, j);
                    append(e);
                }
                continue;
            }
            if (x.group == vegajet::ds41::Group::Router) {
                CHECK(e.rows == 136 && !(e.bytes % e.rows));
                e.bytes = e.bytes / e.rows * n;
                e.rows = n;
            }
        }
        append(e);
    }
    auto patterns = std::move(man.patterns);
    man.patterns.clear();
    man.formats.clear();
    std::map<std::string, mf::FormatTotal> totals;
    auto record = [&](const mf::Pattern& p) {
        man.patterns.push_back(p);
        auto& f = totals[p.format];
        f.format = p.format; f.group = p.group;
        f.bytes += p.bytes_each * p.count; f.tensors += p.count;
    };
    for (auto p : patterns) {
        if (p.pattern.rfind("layers.N.ffn.gate.", 0) == 0) {
            CHECK(p.rows == 136 && p.count == 40);
            for (auto [n, count] : widths) {
                auto gate = p;
                gate.rows = n; gate.count = count; gate.bytes_each = p.bytes_each / p.rows * n;
                record(gate);
            }
        } else if (p.pattern == "layers.N.ffn.experts.N.wN.weight") {
            for (auto [fmt, n] : formats) {
                auto bank = p;
                bank.count = n * (p.rows == 2304 ? 2 : 1);
                if (fmt) {
                    bank.format = mf::fitq_name(fmt); bank.group = mf::kFitqFwhtH128;
                    if (signed_t3) bank.group = mf::kFitqSigned128;
                    bank.bytes_each = ve::fitq_image_bytes(fmt, p.rows, p.cols);
                }
                record(bank);
            }
        } else record(p);
    }
    for (auto& f : totals) man.formats.push_back(f.second);
    man.data_bytes = idx.data_bytes;
    man.data_shards = {"sparse.vjdata"};
    CHECK(man.weights_bytes() == idx.data_bytes && man.tensors() == idx.entries.size());
    std::string why;
    if (!man.save(dir, &why) || !idx.save(dir, &why)) throw std::runtime_error(why);
    const auto file = dir + "/sparse.vjdata";
    std::ofstream(file, std::ios::binary).close();
    fs::resize_file(file, idx.data_bytes);
}

struct Backend : ve::MockBackend {
    explicit Backend(Bytes cap) : MockBackend(3, cap, [](const auto&) { return 0; }) {}
    bool computes() const override { return true; }
    bool supports_batch_dispatch() const override { return true; }
    uint32_t compute_units(uint32_t) const override { return 60; }
    bool peer_buffers(uint32_t rank, Bytes bytes, Bytes flags, Bytes* rx, Bytes* flag) override {
        // RX payload is the 16 MiB bank. Separate flags fit in the contingency.
        CHECK(bytes <= 16 * MiB && flags <= kfd::kArFlagGpuBytes && flags <= 4 * MiB);
        *rx = 0x400000000000ull + (Bytes(rank) << 32);
        *flag = *rx + bytes;
        return true;
    }
};

void lower(const std::string& pack, const Schedule& plan, bringup::Result& r, bool sizing = true) {
    bringup::Options bo;
    bo.tp = 3; bo.layers = bo.mtp = "all";
    bo.probe_payload = false; bo.sizing_only = sizing;
    std::string why;
    if (!bringup::open_and_plan(pack, bo, &r, &why)) throw std::runtime_error("open_and_plan: " + why);
    for (auto& msg : r.wc.errors) std::cerr << msg << '\n';
    if (!r.ok() && !r.report.layers.empty())
        for (auto& msg : r.report.layers.front().problems) std::cerr << msg << '\n';
    CHECK(r.ok() && r.recipe == vmplan::Ds41Recipe::DTrunkW4 && r.source_overrides.empty());
    CHECK(r.spec.top_k == 6 && r.spec.n_experts == 384 && r.spec.mtp_n_experts == 44);
    CHECK(r.mtp_experts.size() == 3 && r.manifest.prune.layers.size() == 40);
    for (auto& m : r.mtp_experts) CHECK(m.second.size() == 44);
    CHECK(r.shortlist_text.rfind("armed: 32768/", 0) == 0);
    for (const auto& layer : r.spec.layers) if (!layer.mtp) {
        CHECK(layer.packed_router_rows == plan.at(layer.id).n);
        CHECK(layer.fitq_format == plan.at(layer.id).codec());
    }
    std::set<int> downs;
    for (auto& l : r.plan.launches) {
        CHECK(!l.attrs.count("q2_moe") && !l.attrs.count("q2_down") && !l.attrs.count("dspark_q2_experts"));
        if (l.layer < 0 || l.layer >= 40 || l.tag != vmds41::kTagK7Down) continue;
        CHECK(downs.insert(l.layer).second);
        if (plan[l.layer].tile) CHECK(l.attrs.at("fitq_format") == plan[l.layer].codec());
    }
    CHECK(downs.size() == 40);
}

struct Rank {
    unsigned granted = 0;
    Bytes used = 0, hot = 0, cold = 0, hot_limit = 0, hot_spill = 0, cold_spill = 0;
    Bytes weights = 0, hot_weights = 0, routed = 0, draft = 0, gates = 0, biases = 0, signs = 0, shortlist = 0;
    Bytes kv[4]{}, verify = 0, batch = 0, v3 = 0, upload_only = 0;
};

using Triple = std::array<Rank, 3>;
bool within_limit(Bytes bytes, Bytes extra) {
    return bytes <= limit - outside && extra <= limit - outside - bytes;
}
bool admitted(const Triple& ranks, unsigned requested, Bytes cap) {
    for (const auto& r : ranks) {
        if (requested != 12 || r.granted != requested || r.upload_only || !within_limit(cap, r.upload_only) ||
            !within_limit(r.used, r.upload_only) || r.used > cap || cap - r.used < reserve) return false;
    }
    return true;
}

bool route_matches(unsigned width, unsigned logits, unsigned top, const std::string& symbol) {
    return width == logits && width == top && symbol.rfind("vj_router_sqrtsf_topp_", 0) == 0;
}

// Validate the real scalar producer and consumer. Also ask the M-row binder:
// neither fixed-width pair may accept a ragged layer, even with padded logits.
void routers(const vmplan::TokenPlan& p, const std::vector<ve::RankState>& states, unsigned t,
             const Schedule& plan, const std::map<std::string, const ve::WeightRec*>& weights) {
    const auto& s = states[t];
    std::set<int> seen;
    CHECK(s.standalone_args);
    for (size_t i = 0; i < s.standalone.size(); ++i) {
        const auto& sd = s.standalone[i];
        const auto& l = p.launches.at(sd.launch);
        if (l.layer < 0 || l.layer >= 40 || l.attrs.count("draft_only")) continue;
        if (l.tag != vmds41::kTagRouterLogits) continue;
        CHECK(seen.insert(l.layer).second && sd.symbol == "vj_ds41_router_logits");
        const auto& top = s.standalone.at(i+1);
        const auto& next = p.launches.at(top.launch);
        CHECK(top.launch == sd.launch+1 && next.layer == l.layer && next.tag == vmds41::kTagRouter);
        const auto& a = s.standalone_args->at(i);
        const auto& b = s.standalone_args->at(i+1);
        vjds41spec::RouterLogitsArgs q{};
        CHECK(a.size() == sizeof q && b.size() == 76);
        std::memcpy(&q, a.data(), sizeof q);
        uint32_t n, k;
        Bytes logits, bias;
        std::memcpy(&logits, b.data(), 8); std::memcpy(&bias, b.data()+8, 8);
        std::memcpy(&n, b.data()+44, 4); std::memcpy(&k, b.data()+48, 4);
        const auto prefix = "blk." + std::to_string(l.layer) + ".";
        CHECK(q.w == weights.at(prefix+"ffn_gate_inp.weight")->va && q.dim == 5120 && q.w_fmt == 1);
        CHECK(q.y == logits && bias == weights.at(prefix+"exp_probs_b.bias")->va);
        CHECK(route_matches(plan[l.layer].n, q.rows, n, top.symbol) && k == 6);
        if (n == 136) continue;
        ve::BatchDispatch step{};
        CHECK(hot::ds41_verify_router_onepass_step(p, states, t, sd.launch, top.launch, i, i+1, 12, step));
        vjds41verifyonepass::Args one{};
        std::memcpy(&one, step.kernarg, sizeof one);
        CHECK(one.n_experts == n && one.M == 12 && one.w == q.w && one.bias == bias);
        for (auto version : {hot::VerifyRouterPair::V2, hot::VerifyRouterPair::V3}) {
            ve::BatchDispatch d{};
            std::array<ve::BatchDispatch, 2> tail{};
            CHECK(!hot::ds41_verify_batch_boundary_step(p, states, t, sd.launch, i, 12, d, &tail, version));
            CHECK(!hot::ds41_verify_batch_boundary_step(p, states, t, top.launch, i+1, 12, d, &tail, version));
        }
    }
    CHECK(seen.size() == 40);
}

using WeightMap = std::map<std::string, const ve::WeightRec*>;
bool add_weight(WeightMap& weights, const ve::WeightRec& w, Rank& r) {
    if (!weights.emplace(w.name, &w).second) return false;
    // No upload runs: inspect the uploader's actual additional-image requests.
    if (w.row_il_extra || w.row_il_va || w.row_il_bytes) {
        r.upload_only += w.row_il_bytes ? w.row_il_bytes : w.bytes;
        return false;
    }
    return true;
}

Rank inspect(const vmplan::TokenPlan& p, const std::vector<ve::RankState>& states, unsigned t,
             const kfd::KfdArena& a, const Schedule& plan, unsigned requested) {
    const auto& s = states[t];
    const bool signed_t3 = s.ds41_verify_k.count("vj_ds41_fitq_groups");
    Rank r;
    r.granted = s.ds41_verify ? s.hybrid_verify_rows : 0;
    CHECK(r.granted == requested && s.batch_M == requested && !s.ds41_prefill && s.scratch_alias);
    CHECK(s.ds41_verify_v3_scratch && s.ds41_verify_boundary_rx && s.ds41_head_batch_activation);
    CHECK(s.ds41_verify_onepass_count && s.ds41_verify_split_scratch && s.ds41_verify_arrivals);
    r.used = a.used(); r.hot = a.hot_used(); r.cold = a.cold_used(); r.hot_limit = a.hot_limit;
    r.hot_spill = a.hot_spill_bytes; r.cold_spill = a.cold_spill_bytes;
    CHECK(a.tiered() && r.hot + r.cold == r.used && a.offset <= a.capacity());
    r.verify = s.ds41_verify_arena_bytes;
    r.v3 = s.ds41_verify_v3_scratch_bytes;
    r.batch = s.batch_M * std::max(s.values_bytes, s.ds41_verify_layout.bytes_per_token);
    CHECK(r.verify >= r.batch + r.v3 && r.v3 && r.batch < requested * 8 * MiB);
    unsigned ikeys = 0;
    for (auto& kv : s.prefix_kv_regions) {
        if (kv.kind < 4) r.kv[kv.kind] += kv.bytes;
        if (kv.kind == 2) { CHECK(kv.row_stride == 68); ++ikeys; }
    }
    CHECK(ikeys == 4 && r.kv[1] == 754974720 && r.kv[2] == 178257920);
    CHECK(!s.uploaded_bytes && !s.draft_head_q2_bytes && !s.screen_head_q2_bytes);
    CHECK(s.dspark_compact_head.va && s.dspark_rowmap_va && s.dspark_compact_head.genesis_w4 == 1);
    r.shortlist = s.dspark_compact_head.bytes + align256(4 * s.dspark_compact_head.rows);
    r.weights = r.shortlist;
    WeightMap weights;
    std::map<Bytes, Bytes> spans;
    unsigned banks = 0;
    for (const auto& w : s.weights) {
        require(add_weight(weights, w, r), "duplicate allocation or upload image: " + w.name);
        if (w.name.find("_exps.") != std::string::npos) ++banks;
        if (!w.bytes) continue;
        CHECK(w.va && w.bytes <= UINT64_MAX - w.va && spans.emplace(w.va, w.bytes).second);
        r.weights += w.bytes;
        if (w.hot) r.hot_weights += w.bytes;
    }
    Bytes end = 0;
    for (auto [va, bytes] : spans) { CHECK(va >= end); end = va + bytes; }
    CHECK(banks == 129 && r.weights == s.weight_bytes);
    for (int i = 0; i < 43; ++i) {
        const auto l = i < 40 ? plan[i] : Layer{44, 0};
        const auto prefix = "blk." + std::to_string(i) + ".";
        Bytes bank = 0;
        for (auto role : {"gate", "up", "down"}) {
            const auto& w = *weights.at(prefix+"ffn_"+role+"_exps.weight");
            const bool down = w.split == 2;
            CHECK(down == (std::string(role) == "down") && w.layer == i && w.experts == l.n);
            CHECK(w.rows == l.n * (down ? 5120 : 768) && w.cols == (down ? 768 : 5120));
            CHECK(w.row0 == (down ? 0 : 768*t) && w.col0 == (down ? 768*t : 0));
            if (!l.tile) {
                CHECK(w.bytes == align256(q3*l.n)); // 16-byte allocation guard, not part of K7's interleaved stride
                if (i < 40) CHECK(w.row_il && w.expert_w_stride == q3-16);
            } else {
                const Bytes stride = (l.tile == 96 ? 1474560 : 1228800) + (down ? 10240 : 1536);
                const Bytes signs = down ? align256(signed_t3 ? 1472 : l.n * 928 + 640) : 0;
                CHECK(!w.row_il && w.expert_w_stride == stride && w.bytes == l.n * stride + signs);
                r.signs += signs;
            }
            bank += w.bytes;
        }
        CHECK(bank == l.bank(signed_t3));
        if (i >= 40) { r.draft += bank; continue; }
        r.routed += bank;
        const auto& gate = *weights.at(prefix+"ffn_gate_inp.weight");
        CHECK(gate.bf16_exact && gate.rows == l.n && gate.bytes == 10240*l.n);
        r.gates += gate.bytes;
        for (auto role : {"exp_probs_b.bias", "exp_probs_b_vl.bias"}) {
            const auto& w = *weights.at(prefix+role);
            CHECK(w.bytes == align256(4*l.n));
            r.biases += w.bytes;
        }
    }
    CHECK(r.draft == 681253632);
    routers(p, states, t, plan, weights);
    return r;
}

Triple measure(bringup::Result& r, const Schedule& plan, unsigned m, Bytes cap) {
    ::setenv("VEGAJET_DS41_VERIFY", std::to_string(m).c_str(), 1);
    std::string why;
    auto ex = bringup::build_executor(r, {}, &why);
    if (!ex) throw std::runtime_error("build_executor: " + why);
    auto be = std::make_shared<Backend>(cap);
    be->ds41_fitq_sign_plane = true;
    ve::Options vo;
    vo.tp = 3; vo.dp = 1; vo.ctx = 1048576; vo.max_batch_slots = 1; vo.upload_weights = false;
    vo.plan_override = std::make_shared<const vmplan::TokenPlan>(r.plan);
    vo.tokenize = [](const serve::GenerateRequest&) { return std::vector<int32_t>{1}; };
    vo.detokenize = [](int32_t) { return std::string(); };
    auto engine = ve::VmEngine::create(*ex, be, vo, &why);
    if (!engine) throw std::runtime_error("VmEngine::create: " + why);
    CHECK(!engine->raw_plan() && engine->replicas().size() == 1);
    const auto& states = engine->replicas()[0]->st;
    CHECK(states.size() == 3);
    Triple ranks;
    Bytes rows = 0;
    for (unsigned t = 0; t < 3; ++t) {
        CHECK(be->arena(t).capacity() == cap && !be->state()[t].packets);
        rows += states[t].dspark_compact_head.rows;
        ranks[t] = inspect(engine->plan(), states, t, be->arena(t), plan, m);
    }
    CHECK(rows == 32768);
    return ranks;
}

void emit(std::ostream& out, const std::string& name, unsigned n, const Triple& ranks, unsigned m, Bytes cap) {
    const bool ok = admitted(ranks, m, cap);
    out << "\n  \"" << name << "\":{\"experts\":" << n << ",\"requested_M\":" << m << ",\"arena_capacity\":" << cap
        << ",\"admitted\":" << (ok ? "true" : "false") << ",\"ranks\":[";
    std::cout << name << " N=" << n << " admitted=" << ok;
    for (unsigned t = 0; t < 3; ++t) {
        const auto& r = ranks[t];
        const auto kv = std::accumulate(r.kv, r.kv+4, Bytes{});
        CHECK(r.weights + r.verify + kv <= r.used);
        std::cout << " R" << t << "=" << r.used << " M=" << r.granted;
        out << (t ? ",\n" : "\n") << "    {\"rank\":" << t << ",\"granted_M\":" << r.granted
            << ",\"arena_used\":" << r.used << ",\"hot_used\":" << r.hot << ",\"cold_used\":" << r.cold
            << ",\"hot_limit\":" << r.hot_limit << ",\"hot_spill\":" << r.hot_spill << ",\"cold_spill\":" << r.cold_spill
            << ",\"weights\":" << r.weights << ",\"weight_records\":" << r.weights-r.shortlist
            << ",\"hot_weight_records\":" << r.hot_weights
            << ",\"cold_weight_records\":" << r.weights-r.hot_weights-r.shortlist << ",\"shortlist_and_map\":" << r.shortlist
            << ",\"routed\":" << r.routed << ",\"included_sign_plane\":" << r.signs << ",\"draft_routed\":" << r.draft
            << ",\"gates\":" << r.gates << ",\"biases\":" << r.biases << ",\"window\":" << r.kv[0]
            << ",\"compressed_kv\":" << r.kv[1] << ",\"ikey\":" << r.kv[2] << ",\"pool\":" << r.kv[3]
            << ",\"verify_scratch\":" << r.verify << ",\"included_verify_values\":" << r.batch
            << ",\"included_v3_scratch\":" << r.v3 << ",\"other_arena\":" << r.used-r.weights-r.verify-kv
            << ",\"upload_only\":" << r.upload_only << ",\"outside_allowance\":" << outside
            << ",\"used_plus_outside\":" << r.used+r.upload_only+outside
            << ",\"policy_slack\":" << int64_t(arena-reserve)-int64_t(r.used+r.upload_only) << '}';
    }
    std::cout << std::endl;
    out << "]}";
}

#include "test_ds41_fitq_t3_e2e.hpp"
#include "test_ds41_fitq_giga.hpp"

void negative_controls() {
    // Equal-stride, disjoint layer scratch may reuse all 12 rows. A live
    // overlap, a different physical stride or an exported tap may not.
    vmplan::TokenPlan plan;
    plan.launches.resize(5);
    vmflow::Flow flow;
    for (unsigned i = 0; i < 5; ++i) {
        auto name = "L" + std::to_string(i) + ".lg";
        flow.values[name] = {name, "lg", int(i), i, i+1, i==1 ? 3u : i+1,
                             i==3 ? 896u : 1536u, i*2048u};
        vmflow::OpFlow op;
        op.launch = i; op.writes.push_back(name);
        flow.ops.push_back(op);
    }
    const auto layout = ve::ds41rows::make_layout(flow, 4096, 5, 256, "L4.lg", &plan);
    const auto offset = [&](unsigned i) { return layout.launches.at(i).at(0).offset; };
    CHECK(offset(0) == offset(1) && offset(1) != offset(2));
    CHECK(offset(3) != offset(0) && offset(4) != offset(0));
    CHECK(layout.bytes_per_token == 3*1536 + 1024);
    CHECK(within_limit(limit-outside, 0) && !within_limit(limit-outside+1, 0));
    CHECK(!within_limit(limit-outside, 1));
    Triple test{};
    for (auto& r : test) { r.used = arena-reserve; r.granted = 12; }
    CHECK(admitted(test, 12, arena));
    ++test[2].used; CHECK(!admitted(test, 12, arena)); --test[2].used;
    test[1].granted = 11; CHECK(!admitted(test, 12, arena)); test[1].granted = 12;
    test[0].upload_only = 1; CHECK(!admitted(test, 12, arena));
    CHECK(align256(136*(q3-16))*3 != (Layer{136, 0}.bank()));
    CHECK(!route_matches(128, 128, 136, "vj_router_sqrtsf_topp_r3k6"));
    CHECK(!route_matches(128, 128, 128, "vj_ds41_router_top6_136_kernel"));
    ve::WeightRec w;
    w.name = "blk.1.ffn_gate_exps.weight"; w.bytes = 128*q3;
    Rank rank;
    WeightMap weights;
    CHECK(add_weight(weights, w, rank) && !add_weight(weights, w, rank));
    weights.clear(); w.row_il_extra = true;
    CHECK(!add_weight(weights, w, rank) && rank.upload_only == w.bytes);
}
} // namespace

int main(int argc, char** argv) try {
    negative_controls();
    if (argc == 2 && std::string(argv[1]) == "--giga-wide") return giga_test(false, false, false, true);
    if (argc == 2 && std::string(argv[1]) == "--giga") return giga_test();
    if (argc == 2 && std::string(argv[1]) == "--giga-rescue") return giga_test(true, true);
    if (argc == 2 && std::string(argv[1]) == "--recipe-e-rescue") return giga_test(false, true, true);
    if (argc == 2 && std::string(argv[1]) == "--giga-fused") return giga_test(true);
    const char* dir = argc > 1 && *argv[1] ? argv[1] : std::getenv("VJ_DS41_PACK");
    if (!dir || !*dir) { std::cout << "Recipe D pack not configured\n"; return 77; }
    const bool e2e = argc == 6 && std::string(argv[4]) == "--fitq-t3";
    require(argc >= 3 && (argc <= 5 || e2e), "usage: test_ds41_98pct_rank_ledger PACK layers.csv [all|A|Ar|C|Cm|D2] [output.json]");
    std::ifstream input(argv[2]);
    const auto plans = schedules(input, argc >= 4 ? argv[3] : "all");
    const std::string pack = fs::absolute(dir).string();
    // Isolate this single-purpose test from inherited runtime knobs/overlays.
    const char* sl = std::getenv("VEGAJET_DSPARK_SHORTLIST");
    const std::string shortlist = sl ? sl : pack + "/ds41_fr_spec_32k.bin";
    std::vector<std::string> keys;
    for (auto e = environ; *e; ++e) {
        const std::string entry(*e);
        if (!entry.rfind("VJ_", 0) || !entry.rfind("VEGAJET_", 0)) keys.push_back(entry.substr(0, entry.find('=')));
    }
    for (auto& key : keys) ::unsetenv(key.c_str());
    ::setenv("VEGAJET_DSPARK_SHORTLIST", shortlist.c_str(), 1);
    ::setenv("VJ_ENGRAM_HASH_TABLES", (pack+"/engram_hash_tables.bin").c_str(), 1);
    ::setenv("VEGAJET_DS41_VERIFY", "12", 1);
    for (auto key : {"VJ_DS41_DSPARK", "VJ_DS41_FITQ", "VJ_DS41_IKEY_MXFP4", "VEGAJET_GENESIS_BF16_ROUTER",
                     "VJ_DS41_COMPACT_VERIFY_ARENA", "VJ_DS41_TIGHT_ROUTER"}) ::setenv(key, "1", 1);
    for (auto key : {"VEGAJET_PREFIX_CACHE_SPILL", "VJ_DS41_FAST_PREFILL", "VJ_DS41_DUAL_PLAN_RAW",
                     "VJ_DS41_DSPARK_Q2_EXPERTS", "VJ_DS41_SPEC_SAMPLED"}) ::setenv(key, "0", 1);
    apply_ds41_promoted_defaults();
    Schedule control;
    control.fill({136, 0});
    bringup::Result base;
    lower(pack, control, base);
    if (e2e) return fitq_e2e(base, plans.at("C"), argv[5]);
    std::ostringstream json;
    json << "{\"backend\":\"MockBackend/sizing-only\",\"ctx\":1048576,\"tp\":3,\"limit\":" << limit
         << ",\"policy_arena\":" << arena << ",\"inside_reserve\":" << reserve << ",\"scenarios\":{";
    constexpr Bytes roomy = 36ull << 30;
    const Triple m12 = measure(base, control, 12, roomy);
    emit(json, "control_M12", 5440, m12, 12, roomy);
    json << ',';
    const Triple m6 = measure(base, control, 6, roomy);
    emit(json, "control_M6", 5440, m6, 6, roomy);
    // 384-wide macro logits, then compact the additional 1,374,720 B/token
    // of same-role scratch. Keep the pre-compaction control independently visible.
    const Bytes anchor12[] = {32261433600, 31930767104, 32261086208};
    const Bytes anchor6[] = {32202851072, 31872209152, 32202505216};
    constexpr Bytes saved = 1374720;
    for (unsigned t = 0; t < 3; ++t) {
        CHECK(m12[t].used == anchor12[t] - 12*saved && m6[t].used == anchor6[t] - 6*saved);
        // Separate 30.2 GiB envelope, not admission under the stricter 29.9 policy.
        constexpr Bytes cap = (302 * (1ull << 30) / 10 - outside) / (2 * MiB) * (2 * MiB);
        CHECK(m12[t].used + reserve <= cap);
    }
    CHECK(!within_limit(m12[0].used, 0) && !within_limit(m6[0].used, 0));
    CHECK(m12[0].weights - m12[0].shortlist == 31164697600 && m12[0].batch == 68861952);
    ::setenv("VEGAJET_DS41_VERIFY", "12", 1);
    for (const auto& [name, plan] : plans) {
        Fixture tmp;
        resize(base, plan, tmp.dir);
        bringup::Result r;
        lower(tmp.dir, plan, r);
        CHECK(r.mtp_experts == base.mtp_experts);
        const auto ranks = measure(r, plan, 12, arena);
        json << ',';
        emit(json, name, targets.at(name).n, ranks, 12, arena);
        require(admitted(ranks, 12, arena), name + " exceeds policy");
    }
    if (plans.count("C")) {
        // 6248 SPARE allocation from the 16K run. Not the historical C
        // blueprint: signed T3 shares one sign tail and adds M12 batch scratch.
        const auto giga = giga_schedule();
        Fixture tmp;
        resize(base, giga, tmp.dir, true);
        ::setenv("VJ_DS41_FITQ_T3", "1", 1);
        ::setenv("VJ_DS41_FITQ_VERIFY_BATCH", "1", 1);
        bringup::Result r;
        lower(tmp.dir, giga, r);
        CHECK(r.mtp_experts == base.mtp_experts);
        const auto ranks = measure(r, giga, 12, arena);
        for (const auto& rank : ranks) CHECK(rank.signs == 40*align256(1472));
        CHECK(admitted(ranks, 12, arena));
        json << ',';
        emit(json, "GIGA_signed_M12", 6248, ranks, 12, arena);
    }
    std::ofstream output(argc == 5 ? argv[4] : "rank_bytes.json");
    output << json.str() << "\n}}\n";
    output.close(); CHECK(output);
    std::cout << "test_ds41_98pct_rank_ledger PASS\n";
    return 0;
} catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << '\n'; return 1; }
