// SPDX-License-Identifier: AGPL-3.0-only
#include "core/autopack/placement.hpp"
#include "core/json_lite.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace vegajet::pack {
namespace {
uint64_t add(uint64_t a, uint64_t b) {
    if (b > UINT64_MAX - a) throw std::invalid_argument("placement byte sum overflow");
    return a + b;
}
uint64_t mul(uint64_t a, uint64_t b) {
    if (a && b > UINT64_MAX / a) throw std::invalid_argument("placement byte product overflow");
    return a * b;
}
uint32_t meta(const GgufFile& f, const std::string& k, uint32_t fallback = 0) {
    uint64_t n = 0;
    if (!f.find(f.architecture() + "." + k) && fallback) return fallback;
    if (!f.get_arch_u64(k, n) || !n || n > UINT32_MAX) throw std::invalid_argument("missing/invalid geometry: " + k);
    return uint32_t(n);
}
uint32_t layer_of(const std::string& name) {
    if (name.compare(0, 4, "blk.")) return UINT32_MAX;
    auto end = name.find('.', 4);
    uint32_t n = 0;
    if (end == std::string::npos) throw std::invalid_argument("invalid layer tensor name");
    auto r = std::from_chars(name.data() + 4, name.data() + end, n);
    if (r.ec != std::errc() || r.ptr != name.data() + end) throw std::invalid_argument("invalid layer tensor name");
    return n;
}
std::string role_of(const GgufTensorInfo& t) {
    const auto& n = t.name;
    if (n.find("_exps.") != std::string::npos || n.find(".experts.") != std::string::npos) return "experts";
    if (n.find("norm") != std::string::npos) return "norm";
    if (n == "token_embd.weight") return "embedding";
    if (n == "output.weight" || n == "output.bias") return "output";
    if (n.find(".attn_") != std::string::npos) return "attention";
    if (n.find(".ffn_") != std::string::npos) return "ffn";
    throw std::invalid_argument("unsupported tensor role: " + n);
}
using Id = std::pair<uint32_t, uint32_t>;
} // namespace
Placement place(const GgufFile& f, const HwProfile& hw, const planning::Plan& plan, const PlacementOptions& o) {
    Placement p;
    p.options = o;
    try {
        if (plan.error || !plan.prediction) throw std::invalid_argument("planner decision is refused or absent");
        if (!o.context || !o.batch || hw.gpus.empty() || hw.gpus.size() > hw::kMaxGpus || f.tensors().empty())
            throw std::invalid_argument("empty inventory/tensor table or zero context/batch");
        if (unsigned(o.kv_type) > unsigned(kv::KvTier::TQ3)) throw std::invalid_argument("invalid KV dtype");
        if ((plan.prediction->prune > 0 && plan.cut_experts.empty()) ||
            (plan.prediction->offload > 0 && plan.host_experts.empty()))
            throw std::invalid_argument(
                "expert fractions lack explicit layer/expert identities; scoring adapter required");
        const auto layers = meta(f, "block_count"), hidden = meta(f, "embedding_length");
        const auto heads = meta(f, "attention.head_count"), kvheads = meta(f, "attention.head_count_kv", heads);
        if (hidden % heads || kvheads > heads || heads % kvheads) throw std::invalid_argument("invalid GQA geometry");
        const auto dk = meta(f, "attention.key_length", hidden / heads),
                   dv = meta(f, "attention.value_length", hidden / heads);
        if (f.find(f.architecture() + ".ssm.state_size") || f.find(f.architecture() + ".attention.kv_lora_rank") ||
            f.find(f.architecture() + ".full_attention_interval"))
            throw std::invalid_argument("hybrid/MLA KV needs IR adapter");
        std::vector<double> bw;
        for (const auto& g : hw.gpus) {
            if (!g.vram_bytes || !std::isfinite(g.bw_gbs) || g.bw_gbs <= 0)
                throw std::invalid_argument("invalid card capacity/bandwidth");
            bw.push_back(g.bw_gbs);
        }
        // Validate and normalize through the public sharder before using attention apportionment.
        (void)planning::shard_rows(0, hw);
        const double maxbw = *std::max_element(bw.begin(), bw.end());
        for (auto& b : bw)
            b /= maxbw;
        const auto attention = shard::plan_attention(heads, kvheads, bw);
        std::set<Id> host, cut, seen;
        for (const auto& id : plan.host_experts)
            if (!host.emplace(id.layer, id.expert).second) throw std::invalid_argument("duplicate host expert");
        for (const auto& id : plan.cut_experts)
            if (!cut.emplace(id.layer, id.expert).second || host.count({id.layer, id.expert}))
                throw std::invalid_argument("duplicate/conflicting cut expert");
        p.cards.resize(hw.gpus.size());
        uint64_t maxwidth = hidden;
        std::set<std::string> names;
        for (const auto& t : f.tensors()) {
            if (!names.insert(t.name).second || !t.n_dims || t.n_dims > 4 || !t.n_bytes() ||
                t.offset > f.file_size() - f.data_offset() || t.n_bytes() > f.file_size() - f.data_offset() - t.offset)
                throw std::invalid_argument("invalid tensor geometry/extent: " + t.name);
            auto role = role_of(t);
            const auto layer = layer_of(t.name);
            if (layer != UINT32_MAX && layer >= layers) throw std::invalid_argument("tensor layer out of range");
            const bool experts = role == "experts";
            if (experts && (layer == UINT32_MAX || t.n_dims != 3 || t.ne[2] != meta(f, "expert_count")))
                throw std::invalid_argument("unsupported expert layout: " + t.name);
            if (!experts && t.n_dims > 2) throw std::invalid_argument("unsupported non-matrix tensor: " + t.name);
            maxwidth = std::max(maxwidth, t.ne[0]);
            if (t.n_dims >= 2) maxwidth = std::max(maxwidth, t.ne[1]);
            const uint64_t count = experts ? t.ne[2] : 1, rows = t.n_dims == 1 ? 1 : t.ne[1];
            const auto traits = ggml_type_traits(t.type);
            if (t.ne[0] % traits.block_elems) throw std::invalid_argument("quant row is not block aligned: " + t.name);
            const auto rowbytes = mul(t.ne[0] / traits.block_elems, traits.block_bytes);
            const auto ranges = planning::shard_rows(rows, hw);
            for (uint64_t e = 0; e < count; ++e) {
                const auto expert = experts ? uint32_t(e) : UINT32_MAX;
                const Id id{layer, expert};
                const bool onhost = experts && (host.count(id) || cut.count(id));
                if (experts) seen.insert(id);
                auto emit = [&](int rank, shard::Range range) {
                    const auto bytes = mul(range.size(), rowbytes);
                    if (!bytes) return;
                    const auto offset = add(t.offset, mul(add(mul(e, rows), range.begin), rowbytes));
                    p.slices.push_back({t, role, layer, expert, rank, bool(cut.count(id)), range, offset, bytes});
                    if (rank < 0)
                        p.ram_bytes = add(p.ram_bytes, bytes);
                    else
                        p.cards[size_t(rank)].weights = add(p.cards[size_t(rank)].weights, bytes);
                };
                if (onhost)
                    emit(-1, {0, rows});
                else
                    for (size_t r = 0; r < hw.gpus.size(); ++r) {
                        // Scalar/vector norms and biases are replicated; matrices use row shards.
                        emit(int(r), (role == "norm" || t.n_dims == 1) ? shard::Range{0, rows} : ranges[r]);
                    }
            }
        }
        for (const auto& id : host)
            if (!seen.count(id)) throw std::invalid_argument("host expert identity not present in tensor table");
        for (const auto& id : cut)
            if (!seen.count(id)) throw std::invalid_argument("cut expert identity not present in tensor table");
        for (size_t r = 0; r < p.cards.size(); ++r) {
            auto& c = p.cards[r];
            c.capacity = hw.gpus[r].vram_bytes;
            auto stored = attention.gpus[r].kv_heads.size();
            // Single-head sequence sharding: conservatively reserve the full latent KV on each card.
            if (attention.mode == shard::AttnShardMode::SequenceSharded) stored = kvheads;
            const kv::KvGeometry geom{layers, uint32_t(stored), dk, dv};
            // Bound intermediates before the existing double-based, page-rounded calculator.
            const auto tokens = mul((uint64_t(o.context) + kv::kPageTokens - 1) / kv::kPageTokens, kv::kPageTokens);
            if (mul(mul(mul(layers, stored), add(dk, dv)), mul(tokens, 2)) > (1ull << 53))
                throw std::invalid_argument("KV estimate exceeds exact calculator range");
            c.kv = mul(kv::kv_bytes(geom, o.context, o.kv_type), o.batch);
            // Eight FP32 scratch vectors at the largest source matrix dimension, per batch item.
            c.activations = mul(mul(maxwidth, o.batch), 32);
            c.workspace = o.workspace;
            c.reserve = o.reserve;
            c.total = add(add(add(add(c.weights, c.kv), c.activations), c.workspace), c.reserve);
            if (c.total > c.capacity) {
                if (!p.error.empty()) p.error += ';';
                p.error += " card rank " + std::to_string(r) + " (index " + std::to_string(hw.gpus[r].index) +
                           ") overflow " + std::to_string(c.total - c.capacity) + " bytes";
            }
        }
        p.fits = p.error.empty();
    } catch (const std::invalid_argument& e) {
        p.error = e.what();
    }
    return p;
}
std::string Placement::to_json(const Sub4Plan* sub4) const {
    if (sub4 && (!sub4->applied || !sub4->fits || sub4->cards.size() != cards.size()))
        throw std::invalid_argument("cannot serialize refused sub4 placement");
    const auto& capacity = sub4 ? sub4->cards : cards;
    std::ostringstream s;
    s << "{\"schema\":1,\"metadata_only\":true,\"fits\":" << ((fits || sub4) ? "true" : "false")
      << ",\"error\":" << json::quote(sub4 ? "" : error) << ",\"context\":" << options.context
      << ",\"batch\":" << options.batch << ",\"kv_type\":" << json::quote(kv::tier_name(options.kv_type))
      << ",\"ram_bytes\":" << ram_bytes << ",\"cards\":[";
    for (size_t r = 0; r < capacity.size(); ++r) {
        if (r) s << ',';
        const auto& c = capacity[r];
        s << "{\"rank\":" << r << ",\"capacity\":" << c.capacity << ",\"weights\":" << c.weights << ",\"kv\":" << c.kv
          << ",\"activations\":" << c.activations << ",\"workspace\":" << c.workspace << ",\"reserve\":" << c.reserve
          << ",\"total\":" << c.total << '}';
    }
    s << "],\"capacity_mode\":" << (sub4 && sub4->capacity_mode ? "true" : "false");
    s << ",\"slices\":[";
    size_t choice = 0;
    for (size_t i = 0; i < slices.size(); ++i) {
        if (i) s << ',';
        const auto& t = slices[i];
        s << "{\"tensor\":" << json::quote(t.source.name) << ",\"type\":" << t.source.type << ",\"dims\":[";
        for (uint32_t d = 0; d < t.source.n_dims; ++d) {
            if (d) s << ',';
            s << t.source.ne[d];
        }
        s << "],\"role\":" << json::quote(t.role) << ",\"layer\":" << t.layer << ",\"expert\":" << t.expert
          << ",\"cut\":" << (t.cut ? "true" : "false") << ",\"rank\":" << t.rank << ",\"row_begin\":" << t.rows.begin
          << ",\"row_end\":" << t.rows.end << ",\"source_offset\":" << t.source_offset << ",\"bytes\":" << t.bytes;
        if (sub4 && t.rank >= 0 && t.role == "experts") {
            if (choice >= sub4->choices.size()) throw std::invalid_argument("missing sub4 choice");
            const auto& c = sub4->choices[choice++];
            if (c.tensor != t.source.name || c.source_bytes != t.bytes)
                throw std::invalid_argument("sub4 choice/source mismatch");
            s << ",\"format\":" << json::quote(c.format) << ",\"group\":" << c.group << ",\"bits\":" << c.bits
              << ",\"xor\":false,\"planned_bytes\":" << c.planned_bytes;
        }
        s << '}';
    }
    if (sub4 && choice != sub4->choices.size()) throw std::invalid_argument("extra sub4 choice");
    s << "]}";
    return s.str();
}
std::string Placement::table() const {
    std::ostringstream s;
    s << "Per-card capacity (bytes; passthrough source weights):\nrank capacity weights KV activations workspace "
         "reserve total\n";
    for (size_t r = 0; r < cards.size(); ++r) {
        const auto& c = cards[r];
        s << r << ' ' << c.capacity << ' ' << c.weights << ' ' << c.kv << ' ' << c.activations << ' ' << c.workspace
          << ' ' << c.reserve << ' ' << c.total << '\n';
    }
    s << "RAM expert payload bytes: " << ram_bytes << '\n';
    if (!fits) s << "Placement refused: " << error << '\n';
    return s.str();
}

const char* sub4_mode_name(Sub4Mode m) {
    switch (m) {
    case Sub4Mode::Off:
        return "off";
    case Sub4Mode::Q3:
        return "q3";
    case Sub4Mode::Q2Capacity:
        return "q2-capacity";
    }
    return "off";
}

Sub4Plan plan_sub4(const Placement& p, Sub4Mode mode) {
    // The card picture is always reported (fits mirrors the source placement until weights change).
    Sub4Plan r;
    r.mode = mode;
    r.cards = p.cards;
    r.fits = p.fits;
    if (mode == Sub4Mode::Off) {
        r.error = "sub4 fallback disabled";
        return r;
    }
    if (p.fits) {
        r.error = "source-byte placement already fits; VJQ3/VJQ2 not needed";
        return r;
    }
    if (p.error.find("overflow") == std::string::npos) {
        r.error = "placement error is not a capacity overflow: " + p.error;
        return r;
    }
    if (p.slices.empty() || p.cards.empty()) {
        r.error = "empty placement";
        return r;
    }
    r.tight = true;
    r.capacity_mode = mode == Sub4Mode::Q2Capacity;
    const auto fmt = r.capacity_mode ? quant::NativeFormat::VJ_Q2_DOT8 : quant::NativeFormat::VJ_Q3_DOT8;
    const char* name = r.capacity_mode ? "VJ_Q2_DOT8" : "VJ_Q3_DOT8";
    auto fail = [&r](const std::string& e) {
        r.error = e;
        r.choices.clear();
        r.cards.clear();
        r.fits = false;
        r.applied = false;
        return r;
    };
    try {
        for (auto& c : r.cards)
            c.weights = 0;
        for (const auto& s : p.slices) {
            uint64_t bytes = s.bytes;
            // Only on-card routed experts change format: host/cut experts stay on disk, and no other
            // tensor class is allowed to lose precision silently.
            if (s.rank >= 0 && s.role == "experts") {
                const uint64_t cols = s.source.ne[0], rows = s.rows.end - s.rows.begin;
                const uint32_t group = quant::sub4_group_for(rows, cols);
                if (!group)
                    return fail("VJQ3/2 unsupported for " + s.source.name + ": cols " + std::to_string(cols) +
                                " is not a multiple of 64");
                if (!quant::sub4_source_supported(static_cast<quant::DiskQuantType>(s.source.type)) ||
                    !ggml_row_bytes(s.source.type, cols))
                    return fail("VJQ3/2 unsupported for " + s.source.name + ": source type " +
                                ggml_type_name(s.source.type) + " has no CPU decoder");
                const uint64_t planned = quant::sub4_tensor_bytes(fmt, rows, cols, group);
                if (!planned) return fail("VJQ3/2 unsupported geometry for " + s.source.name);
                r.choices.push_back({s.source.name, s.role, name, quant::sub4_bits(fmt), group, s.bytes, planned});
                if (s.bytes > planned) r.saved_bytes = add(r.saved_bytes, s.bytes - planned);
                bytes = planned;
            }
            if (s.rank < 0) continue;
            if (static_cast<size_t>(s.rank) >= r.cards.size()) throw std::invalid_argument("slice rank out of range");
            r.cards[size_t(s.rank)].weights = add(r.cards[size_t(s.rank)].weights, bytes);
        }
        if (r.choices.empty()) return fail("no routed expert slice to repack");
        r.fits = true;
        for (size_t i = 0; i < r.cards.size(); ++i) {
            auto& c = r.cards[i];
            c.total = add(add(add(add(c.weights, c.kv), c.activations), c.workspace), c.reserve);
            if (c.total > c.capacity) {
                r.fits = false;
                if (!r.error.empty()) r.error += ';';
                r.error += " card rank " + std::to_string(i) + " overflow " + std::to_string(c.total - c.capacity) +
                           " bytes with " + name;
            }
        }
        // Fail closed: a refused plan carries no applicable choice list.
        if (!r.fits)
            r.choices.clear();
        else
            r.applied = true;
    } catch (const std::invalid_argument& e) {
        return fail(e.what());
    }
    return r;
}

bool promote_sub4_q3(double q3_bw, double q4_bw, double kld, double kld_budget, bool routed_expert, bool enabled) {
    return enabled && routed_expert && std::isfinite(q3_bw) && std::isfinite(q4_bw) && q3_bw > 0 && q4_bw > 0 &&
           std::isfinite(kld) && std::isfinite(kld_budget) && kld >= 0 && kld_budget >= 0 && kld <= kld_budget &&
           q3_bw / q4_bw > 3.5 / 4.5;
}

std::string Sub4Plan::table() const {
    std::ostringstream s;
    s << "Sub-4-bit fallback (" << sub4_mode_name(mode);
    if (capacity_mode) s << ", capacity mode";
    s << "): source bytes fit: " << (tight ? "no" : "yes") << " applied: " << (applied ? "yes" : "no");
    if (capacity_mode && applied) s << " [capacity mode: quality floor relaxed]";
    s << '\n';
    if (!choices.empty()) {
        s << "tensor role format group bits source_bytes planned_bytes\n";
        for (const auto& c : choices)
            s << c.tensor << ' ' << c.role << ' ' << c.format << ' ' << c.group << ' ' << c.bits << ' '
              << c.source_bytes << ' ' << c.planned_bytes << '\n';
    }
    if (!cards.empty()) {
        s << "rank capacity weights KV activations workspace reserve total\n";
        for (size_t r = 0; r < cards.size(); ++r) {
            const auto& c = cards[r];
            s << r << ' ' << c.capacity << ' ' << c.weights << ' ' << c.kv << ' ' << c.activations << ' ' << c.workspace
              << ' ' << c.reserve << ' ' << c.total << '\n';
        }
    }
    s << "saved bytes: " << saved_bytes << '\n';
    if (!error.empty()) {
        // A refusal is only a refusal once the fallback was actually attempted on a tight placement.
        if (tight && !fits)
            s << "Sub4 refused: " << error << '\n';
        else
            s << "Sub4: " << error << '\n';
    }
    return s.str();
}

std::string Sub4Plan::to_json() const {
    std::ostringstream s;
    s << "{\"mode\":" << json::quote(sub4_mode_name(mode))
      << ",\"capacity_mode\":" << (capacity_mode ? "true" : "false") << ",\"tight\":" << (tight ? "true" : "false")
      << ",\"fits\":" << (fits ? "true" : "false") << ",\"applied\":" << (applied ? "true" : "false")
      << ",\"error\":" << json::quote(error) << ",\"saved_bytes\":" << saved_bytes << ",\"choices\":[";
    for (size_t i = 0; i < choices.size(); ++i) {
        if (i) s << ',';
        const auto& c = choices[i];
        s << "{\"tensor\":" << json::quote(c.tensor) << ",\"role\":" << json::quote(c.role)
          << ",\"format\":" << json::quote(c.format) << ",\"group\":" << c.group << ",\"bits\":" << c.bits
          << ",\"source_bytes\":" << c.source_bytes << ",\"planned_bytes\":" << c.planned_bytes << '}';
    }
    s << "],\"cards\":[";
    for (size_t i = 0; i < cards.size(); ++i) {
        if (i) s << ',';
        const auto& c = cards[i];
        s << "{\"rank\":" << i << ",\"capacity\":" << c.capacity << ",\"weights\":" << c.weights << ",\"kv\":" << c.kv
          << ",\"activations\":" << c.activations << ",\"workspace\":" << c.workspace << ",\"reserve\":" << c.reserve
          << ",\"total\":" << c.total << '}';
    }
    s << "]}";
    return s.str();
}
} // namespace vegajet::pack
