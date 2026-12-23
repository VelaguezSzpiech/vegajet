// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_dspark_fast_draft.hpp"

#include "core/vj_preflight_guards.hpp"
#include "core/vm_layer_program.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace vegajet::ds41_dspark_fast_draft {
namespace {

// Local copy of the 64-row largest-remainder quorum used by core/dspark_shortlist.cpp. Keeping the small pure
// helper here makes the fast-draft planner linkable without the shortlist loader when compiled standalone.
std::vector<uint32_t> balanced_counts(uint32_t n, uint32_t n_ranks, uint32_t granule) {
    std::vector<uint32_t> out(n_ranks, 0u);
    if (!n || !n_ranks) return out;
    uint32_t unit = granule ? granule : 1u;
    if (n % unit != 0u) unit = 1u;
    const uint32_t total_units = n / unit;
    const uint32_t base = total_units / n_ranks;
    const uint32_t rem = total_units % n_ranks;
    for (uint32_t r = 0; r < n_ranks; ++r) out[r] = (base + (r < rem ? 1u : 0u)) * unit;
    return out;
}

float rms_norm_into(const float* x, const float* w, uint32_t n, float eps, std::vector<float>& out) {
    double ss = 0.0;
    for (uint32_t i = 0; i < n; ++i) ss += double(x[i]) * double(x[i]);
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / double(n > 0 ? n : 1u) + double(eps)));
    for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
    return inv;
}

void matvec_add(const float* w, const float* x, uint32_t rows, uint32_t cols, float* y) {
    for (uint32_t r = 0; r < rows; ++r) {
        float s = 0.0f;
        const float* wr = w + size_t(r) * cols;
        for (uint32_t c = 0; c < cols; ++c) s += wr[c] * x[c];
        y[r] += s;
    }
}

void matvec(const float* w, const float* x, uint32_t rows, uint32_t cols, float* y) {
    for (uint32_t r = 0; r < rows; ++r) {
        float s = 0.0f;
        const float* wr = w + size_t(r) * cols;
        for (uint32_t c = 0; c < cols; ++c) s += wr[c] * x[c];
        y[r] = s;
    }
}

float silu_clamped(float g, float u, float limit) {
    const float gc = std::min(g, limit);
    const float uc = std::max(-limit, std::min(u, limit));
    return (gc / (1.0f + std::exp(-gc))) * uc;
}

// One DSpark stage on all draft rows. Both the standard and the fast path call this exact routine, so the
// parity gate isolates the replay/fixup/head wiring rather than a different math implementation.
void run_stage(const DsparkCpuStageWeights& W, const DsparkCpuModel& m, std::vector<float>& hidden) {
    const uint32_t D = m.dim, I = m.inter, E = m.experts, M = m.draft_rows;
    std::vector<float> n(D), att(D), nr(D), moe(D), act(I), out(D);
    std::vector<float> rlog(E), score(E);
    std::vector<uint32_t> order(E);
    for (uint32_t row = 0; row < M; ++row) {
        float* x = hidden.data() + size_t(row) * D;
        rms_norm_into(x, W.norm_w.data(), D, m.norm_eps, n);
        att = std::vector<float>(x, x + D);
        matvec_add(W.attn_w.data(), n.data(), D, D, att.data());
        rms_norm_into(att.data(), W.norm_w.data(), D, m.norm_eps, nr);
        matvec(W.router_w.data(), nr.data(), E, D, rlog.data());
        for (uint32_t e = 0; e < E; ++e) {
            // sqrtsoftplus router score (monotone in logit, same ordering as the gfx906 kernel).
            const float sp = rlog[e] > 30.0f ? rlog[e] : std::log1p(std::exp(rlog[e]));
            score[e] = std::sqrt(sp);
            order[e] = e;
        }
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            if (score[a] != score[b]) return score[a] > score[b];
            return a < b;
        });
        const uint32_t k = std::min(m.top_k, E);
        float sum = 0.0f;
        for (uint32_t j = 0; j < k; ++j) sum += score[order[j]];
        moe.assign(D, 0.0f);
        std::fill(act.begin(), act.end(), 0.0f);
        std::vector<float> g(I), u(I);
        for (uint32_t j = 0; j < k; ++j) {
            const uint32_t e = order[j];
            const float w = (sum > 0.0f ? score[e] / sum : 0.0f) * m.route_scale;
            matvec(W.gate_w.data() + size_t(e) * I * D, nr.data(), I, D, g.data());
            matvec(W.up_w.data() + size_t(e) * I * D, nr.data(), I, D, u.data());
            for (uint32_t i = 0; i < I; ++i) act[i] = silu_clamped(g[i], u[i], m.swiglu_limit);
            std::vector<float> d(D, 0.0f);
            matvec(W.down_w.data() + size_t(e) * D * I, act.data(), D, I, d.data());
            for (uint32_t i = 0; i < D; ++i) moe[i] += w * d[i];
        }
        // Shared W4 expert.
        matvec(W.shared_gate_w.data(), nr.data(), I, D, g.data());
        matvec(W.shared_up_w.data(), nr.data(), I, D, u.data());
        for (uint32_t i = 0; i < I; ++i) act[i] = silu_clamped(g[i], u[i], m.swiglu_limit);
        {
            std::vector<float> d(D, 0.0f);
            matvec(W.shared_down_w.data(), act.data(), D, I, d.data());
            for (uint32_t i = 0; i < D; ++i) moe[i] += d[i];
        }
        for (uint32_t i = 0; i < D; ++i) out[i] = att[i] + moe[i];
        std::memcpy(x, out.data(), sizeof(float) * D);
    }
}

// Sequential intra-block fixup: draft row m consumes the already-fixed row m-1 (left-to-right order).
void run_fixup(const DsparkCpuModel& m, std::vector<float>& hidden) {
    const uint32_t D = m.dim;
    for (uint32_t row = 1; row < m.draft_rows; ++row) {
        const float a = m.fixup_alpha.empty() ? 0.0f : m.fixup_alpha[row % m.fixup_alpha.size()];
        float* cur = hidden.data() + size_t(row) * D;
        const float* prev = hidden.data() + size_t(row - 1) * D;
        for (uint32_t i = 0; i < D; ++i) cur[i] += a * prev[i];
    }
}

void run_head_row(const DsparkCpuModel& m, const float* h, float* logits_row, std::vector<float>& hn,
                  float bias) {
    rms_norm_into(h, m.head_norm_w.data(), m.dim, m.norm_eps, hn);
    matvec(m.head_w.data(), hn.data(), m.vocab, m.dim, logits_row);
    for (uint32_t r = 0; r < m.vocab; ++r) logits_row[r] += bias;
}

int32_t argmax_lowest(const float* v, uint32_t n) {
    int32_t best = 0;
    float bv = v[0];
    for (uint32_t i = 1; i < n; ++i) {
        if (v[i] > bv) {
            bv = v[i];
            best = static_cast<int32_t>(i);
        }
    }
    return best;
}

}  // namespace

const char* fence_scope_name(FenceScope s) { return s == FenceScope::System ? "SYSTEM" : "AGENT"; }
const char* packet_kind_name(PacketKind k) {
    switch (k) {
        case PacketKind::SameGpu: return "same-gpu";
        case PacketKind::CrossGpuAllReduce: return "cross-gpu-allreduce";
        case PacketKind::CrossGpuHeadMailbox: return "cross-gpu-head-mailbox";
    }
    return "?";
}

std::vector<uint32_t> balanced_shortlist_rows(uint32_t rows, uint32_t tp) {
    return balanced_counts(rows, tp ? tp : 1u, kShortlistGranule);
}

ReplayPlan build_replay(const ReplayConfig& cfg, std::string* why) {
    ReplayPlan p;
    const auto fail = [&](const std::string& w) {
        if (why) *why = w;
        p = {};
        return p;
    };
    if (cfg.tp != kTpRanks) return fail("DSpark fast draft replay is a three-card (TP=3) plan");
    if (cfg.draft_rows != kDraftRows) return fail("DSpark fast draft needs dspark_block_size = 5");
    if (cfg.experts != kExperts || cfg.top_k != kTopK)
        return fail("DSpark draft stages are 128 routed experts / top-3");
    if (cfg.shortlist_rows != kShortlistRows)
        return fail("DSpark fast draft head requires the 32K shortlist (" + std::to_string(kShortlistRows) + " rows)");
    if (cfg.start_epoch == 0u) return fail("BAR0 epochs must start non-zero");
    if (cfg.dim == 0u || cfg.inter == 0u) return fail("invalid DSpark draft geometry");

    p.enabled = true;
    p.prebaked = true;
    p.single_submission = true;
    p.zero_host_waits_between_stages = true;
    p.host_roundtrips_between_stages = 0u;
    p.stages = kStages;
    p.shortlist_rank_rows = balanced_shortlist_rows(cfg.shortlist_rows, cfg.tp);
    const std::vector<uint32_t> want_rows = {kShortlistRankRows[0], kShortlistRankRows[1], kShortlistRankRows[2]};
    if (p.shortlist_rank_rows != want_rows)
        return fail("balanced shortlist split is not 10944/10944/10880");

    uint64_t kva = cfg.kernel_va_base;
    uint64_t va = cfg.base_va;
    uint32_t epoch_ar = cfg.start_epoch;
    uint32_t epoch_head = cfg.start_epoch;
    const uint32_t ar_tiles = std::min<uint32_t>(
        kBar0FlagTiles, (cfg.draft_rows * cfg.dim + 511u) / 512u);  // 5*5120/512 = 50 tiles
    if (ar_tiles == 0u) return fail("BAR0 AllReduce geometry produces zero tiles");

    const auto add_same = [&](uint32_t stage, uint32_t grid_x, uint32_t kern_bytes, PacketKind kind = PacketKind::SameGpu) {
        Packet pk;
        pk.stage = stage;
        pk.kind = kind;
        pk.acquire = FenceScope::Agent;
        pk.release = FenceScope::Agent;
        pk.system_collective = false;
        pk.bar0_push = false;
        pk.direct_push_3 = false;
        pk.host_wait_before = false;
        pk.kernel_object = ++kva;
        pk.va = ++va;
        pk.grid_x = grid_x;
        pk.wg_x = 256u;
        pk.kernarg_bytes = kern_bytes;
        p.packets.push_back(pk);
    };
    const auto add_cross = [&](uint32_t stage, PacketKind kind, uint32_t tiles) {
        Packet pk;
        pk.stage = stage;
        pk.kind = kind;
        pk.acquire = FenceScope::System;
        pk.release = FenceScope::System;
        pk.system_collective = true;
        pk.bar0_push = true;
        pk.direct_push_3 = (kind == PacketKind::CrossGpuAllReduce);
        pk.host_wait_before = false;
        pk.kernel_object = ++kva;
        pk.va = ++va;
        pk.ar_tiles = kind == PacketKind::CrossGpuHeadMailbox ? 1u : tiles;
        pk.epoch_stream = kind == PacketKind::CrossGpuHeadMailbox ? 1u : 0u;
        if (kind == PacketKind::CrossGpuHeadMailbox) pk.epoch = epoch_head++;
        else pk.epoch = epoch_ar++;
        pk.grid_x = pk.ar_tiles * 256u;
        pk.wg_x = 256u;
        pk.kernarg_bytes = kind == PacketKind::CrossGpuAllReduce ? 256u : 160u;
        p.packets.push_back(pk);
    };

    // Three DSpark draft stages: each stage has attention + router + MoE/head dispatch on the local GPU and
    // one cross-GPU BAR0 AllReduce (direct_push_3) for the FFN output. Stage boundaries are contiguous with
    // no host wait packet between them.
    for (uint32_t s = 0; s < kStages; ++s) {
        const size_t begin = p.packets.size();
        StageKernelPath ap;
        ap.stage = s;
        ap.tag = "mtp_attn_m6";
        ap.object = "vj_ds41_dspark_attn_m6";
        ap.w4_q3 = true;
        ap.vgpr_max = kMaxVgpr;
        ap.waves = kTargetWaves;
        ap.bytecode_fallback = false;
        ap.direct_push_3 = true;
        p.kernels.push_back(ap);
        StageKernelPath fp;
        fp.stage = s;
        fp.tag = "mtp_ffn_m6";
        fp.object = "vj_ds41_dspark_moe_w4q3_m6";
        fp.w4_q3 = true;
        fp.vgpr_max = kMaxVgpr;
        fp.waves = kTargetWaves;
        fp.bytecode_fallback = false;
        fp.direct_push_3 = true;
        p.kernels.push_back(fp);

        // Same-GPU packets: attention norm/proj/attn/out + MoE norm/router/gate-up/down.
        for (uint32_t q = 0; q < 8u; ++q) add_same(s, 256u * (q + 1u), 144u);
        // Cross-GPU FFN AllReduce via direct_push_3() BAR0 push.
        add_cross(s, PacketKind::CrossGpuAllReduce, ar_tiles);
        p.stage_ranges.push_back({begin, p.packets.size()});
    }

    if (cfg.include_fixup) {
        p.fixup_begin = p.packets.size();
        // Sequential intra-block fixup (rows 0..4 left-to-right) stays in the same replay, no host sync.
        for (uint32_t row = 0; row < cfg.draft_rows; ++row) add_same(3u, 256u, 96u);
        p.fixup_end = p.packets.size();
    }
    if (cfg.include_head) {
        p.head_begin = p.packets.size();
        // Head collapse + norm (same GPU).
        add_same(4u, 256u, 96u);
        add_same(4u, 256u, 96u);
        // 5 Markov steps: embed, 3 rank-striped shortlist GEMV shards (10944/10944/10880), BAR0 mailbox reduce.
        for (uint32_t s = 0; s < cfg.draft_rows; ++s) {
            add_same(4u, 256u, 128u);
            for (uint32_t r = 0; r < cfg.tp; ++r) {
                const uint32_t rows = p.shortlist_rank_rows[r];
                const uint32_t grid = rows / 4u > 0u ? rows / 4u : 1u;
                add_same(4u, grid * 256u, 160u);
            }
            add_cross(4u, PacketKind::CrossGpuHeadMailbox, 1u);
        }
        add_same(4u, 256u, 64u);  // confidence head
        p.head_end = p.packets.size();
    }

    // Fill stage boundaries for fixup/head stages if not emitted.
    if (!cfg.include_fixup) p.fixup_end = p.fixup_begin = p.packets.size();
    if (!cfg.include_head) p.head_end = p.head_begin = p.packets.size();

    std::string pw;
    const PreflightResult pf = preflight_replay(p, 0, 0);
    if (!pf.ok) {
        if (why) *why = pf.why;
        p = {};
        return p;
    }
    (void)pw;
    return p;
}

PreflightResult preflight_replay(const ReplayPlan& plan, uint64_t prev_epoch_stream0,
                                 uint64_t prev_epoch_stream1) {
    namespace pg = vegajet::preflight_guards;
    PreflightResult r;
    const auto fail = [&](const std::string& w) {
        r.ok = false;
        r.why = w;
        return r;
    };
    if (!plan.enabled) return fail("fast draft replay is not enabled");
    if (!plan.prebaked) return fail("fast draft replay is not pre-baked");
    if (!plan.single_submission) return fail("fast draft replay must be a single submission");
    if (!plan.zero_host_waits_between_stages || plan.host_roundtrips_between_stages != 0u)
        return fail("fast draft replay must have zero host roundtrips between stages 0..2");
    if (plan.stages != kStages) return fail("fast draft replay must contain exactly 3 DSpark stages");
    if (plan.packets.empty()) return fail("fast draft replay has no packets");
    const uint64_t n = plan.packets.size();
    r.dispatches = n;
    if (n >= kMaxSingleSubmissionDispatches)
        return fail("fast draft replay dispatches=" + std::to_string(n) + " >= " +
                    std::to_string(kMaxSingleSubmissionDispatches) + " (must be < 1536)");
    if (const auto g = pg::check_aql_chunk_packet_count(n, kMaxSingleSubmissionDispatches); !g.ok)
        return fail(g.why);

    if (plan.shortlist_rank_rows.size() != kTpRanks ||
        plan.shortlist_rank_rows[0] != kShortlistRankRows[0] ||
        plan.shortlist_rank_rows[1] != kShortlistRankRows[1] ||
        plan.shortlist_rank_rows[2] != kShortlistRankRows[2] ||
        uint64_t(plan.shortlist_rank_rows[0]) + plan.shortlist_rank_rows[1] + plan.shortlist_rank_rows[2] !=
            kShortlistRows)
        return fail("draft head is not the balanced 10944/10944/10880 32K FR-Spec stripe");

    // Lean <=40 VGPR 6-wave W4/Q3 draft kernels, no slow bytecode fallback.
    uint32_t seen_stages = 0;
    bool seen_attn = false, seen_ffn = false;
    for (const StageKernelPath& k : plan.kernels) {
        if (k.stage >= kStages) return fail("draft kernel path has invalid stage " + std::to_string(k.stage));
        seen_stages |= (1u << k.stage);
        if (k.tag == "mtp_attn_m6" || k.tag == "mtp_attn_m4") seen_attn = true;
        if (k.tag == "mtp_ffn_m6" || k.tag == "mtp_ffn_m4") seen_ffn = true;
        if (!k.w4_q3) return fail("DSpark draft kernel '" + k.tag + "' is not on the W4/Q3 path");
        if (k.vgpr_max > kMaxVgpr || k.vgpr_max == 0u)
            return fail("DSpark draft kernel '" + k.tag + "' VGPR budget " + std::to_string(k.vgpr_max) + " > 40");
        if (k.waves < kTargetWaves)
            return fail("DSpark draft kernel '" + k.tag + "' is " + std::to_string(k.waves) +
                        "-wave, need >= 6 (<=40 VGPR)");
        if (k.bytecode_fallback)
            return fail("DSpark draft kernel '" + k.tag + "' has a slow bytecode fallback enabled");
        if (!k.direct_push_3) return fail("DSpark draft kernel '" + k.tag + "' lacks direct_push_3() BAR0 push");
    }
    if (seen_stages != ((1u << kStages) - 1u))
        return fail("fast draft replay does not cover stages mtp.0, mtp.1 and mtp.2");
    if (!seen_attn || !seen_ffn) return fail("fast draft replay lacks the attn or ffn lean kernel path");

    // Per-packet AQL + AMDA §2.3 fence preflight.
    std::vector<pg::Bar0DispatchCheck> bar0;
    bar0.reserve(plan.packets.size());
    for (size_t i = 0; i < plan.packets.size(); ++i) {
        const Packet& pk = plan.packets[i];
        const std::string pfx = "fast draft packet " + std::to_string(i) + " (" + packet_kind_name(pk.kind) + "): ";
        if (pk.kernel_object == 0ull) return fail(pfx + "kernel_object VA == 0");
        if (pk.va == 0ull) return fail(pfx + "primary VA == 0");
        if (pk.host_wait_before) return fail(pfx + "host wait/roundtrip inside the replay");
        if (pk.wg_x == 0u || pk.grid_x == 0u || pk.grid_y == 0u || pk.grid_z == 0u ||
            pk.grid_x % pk.wg_x != 0u)
            return fail(pfx + "invalid work-item grid");
        if (pk.kernarg_bytes == 0u || pk.kernarg_bytes > 1024u)
            return fail(pfx + "kernarg_bytes out of range");
        const bool cross = pk.kind != PacketKind::SameGpu;
        if (!cross) {
            if (pk.system_collective) return fail(pfx + "same-GPU packet has system_collective=1");
            if (pk.bar0_push || pk.ar_tiles != 0u || pk.epoch != 0u)
                return fail(pfx + "same-GPU packet carries BAR0 collective metadata");
            if (pk.acquire != FenceScope::Agent || pk.release != FenceScope::Agent)
                return fail(pfx + "same-GPU packet must use AGENT/AGENT fences");
            continue;
        }
        if (!pk.system_collective)
            return fail(pfx + "cross-GPU BAR0 packet requires system_collective=1");
        if (pk.acquire != FenceScope::System || pk.release != FenceScope::System)
            return fail(pfx + "cross-GPU BAR0 packet requires SYSTEM/SYSTEM fences");
        if (!pk.bar0_push) return fail(pfx + "cross-GPU BAR0 packet has bar0_push=false");
        if (pk.kind == PacketKind::CrossGpuAllReduce && !pk.direct_push_3)
            return fail(pfx + "cross-GPU AllReduce must use direct_push_3() BAR0 push");
        if (pk.kind == PacketKind::CrossGpuHeadMailbox && pk.direct_push_3)
            return fail(pfx + "head mailbox uses the tropical mailbox path, not direct_push_3");
        const uint32_t tiles = pk.kind == PacketKind::CrossGpuHeadMailbox ? 1u : pk.ar_tiles;
        if (tiles == 0u || tiles > kBar0FlagTiles)
            return fail(pfx + "ar_tiles=" + std::to_string(tiles) + " outside 1..64 (BAR0 flag ring)");
        if (pk.epoch == 0u) return fail(pfx + "BAR0 epoch == 0 (non-zero required)");
        if (pk.epoch_stream > 1u) return fail(pfx + "invalid BAR0 epoch stream");
        pg::Bar0DispatchCheck bc;
        bc.kernel_object = pk.kernel_object;
        bc.va = pk.va;
        bc.ar_tiles = tiles;
        bc.epoch = pk.epoch;
        bc.epoch_stream = pk.epoch_stream;
        bc.is_bar0 = true;
        bc.system_collective = pk.system_collective;
        bc.tropical_argmax = pk.kind == PacketKind::CrossGpuHeadMailbox;
        bar0.push_back(bc);
    }
    if (!bar0.empty()) {
        if (const auto g = pg::check_bar0_batch_safety(bar0.data(), bar0.size(), n, prev_epoch_stream0,
                                                       prev_epoch_stream1);
            !g.ok)
            return fail(g.why);
    }
    r.ok = true;
    r.why.clear();
    return r;
}

bool validate_lowered_plan(const vmplan::TokenPlan& plan, std::string* why) {
    const auto fail = [&](const std::string& w) {
        if (why) *why = w;
        return false;
    };
    if (why) why->clear();
    bool any = false;
    uint32_t stages = 0;
    uint32_t ffn = 0, attn = 0;
    std::map<std::string, uint32_t> tags;
    for (const auto& l : plan.launches) {
        const bool marked = l.attrs.count("fast_draft") && l.attrs.at("fast_draft") > 0.5;
        const bool mtp_tag = l.tag.rfind("mtp_", 0) == 0 && l.tag != "mtp_main_tap";
        if (!marked && !mtp_tag) continue;
        if (mtp_tag && !marked)
            return fail("mtp launch '" + l.tag + "' layer " + std::to_string(l.layer) +
                        " is missing the fast-draft marker (slow bytecode fallback)");
        any = true;
        if (!marked) continue;
        const auto need_attr = [&](const char* k, double lo, double hi) -> bool {
            const auto it = l.attrs.find(k);
            return it != l.attrs.end() && it->second >= lo && it->second <= hi;
        };
        if (!need_attr("fast_draft_bytecode_fallback", 0.0, 0.0))
            return fail("fast-draft launch '" + l.tag + "' still allows a bytecode fallback");
        if (!need_attr("fast_draft_vgpr_max", 1.0, double(kMaxVgpr)))
            return fail("fast-draft launch '" + l.tag + "' VGPR budget is above 40");
        if (!need_attr("fast_draft_waves", double(kTargetWaves), 1e9))
            return fail("fast-draft launch '" + l.tag + "' is below the 6-wave target");
        if (!need_attr("fast_draft_w4q3", 1.0, 1.0))
            return fail("fast-draft launch '" + l.tag + "' is not on the W4/Q3 path");
        if (!need_attr("fast_draft_host_waits", 0.0, 0.0))
            return fail("fast-draft launch '" + l.tag + "' allows host waits between stages");
        if (!need_attr("fast_draft_prebaked", 1.0, 1.0) || !need_attr("fast_draft_single_replay", 1.0, 1.0))
            return fail("fast-draft launch '" + l.tag + "' is not a single pre-baked AQL replay");
        if (!need_attr("fast_draft_direct_push_3", 1.0, 1.0))
            return fail("fast-draft launch '" + l.tag + "' lacks direct_push_3() BAR0 push");
        if (const auto st = l.attrs.find("mtp_stage"); st != l.attrs.end())
            stages |= (1u << static_cast<uint32_t>(st->second));
        if (l.tag == "mtp_ffn_m6" || l.tag == "mtp_ffn_m4" || l.tag == "k7_q2") ++ffn;
        if (l.tag == "mtp_attn_m6" || l.tag == "mtp_attn_m4") ++attn;
        ++tags[l.tag];
    }
    if (!any) return fail("no DSpark fast-draft launches are present in the lowered plan");
    if (stages != ((1u << kStages) - 1u))
        return fail("lowered plan does not cover all three mtp.0/1/2 stages");
    if (ffn == 0u || attn == 0u)
        return fail("lowered plan lacks the DSpark mtp_attn / mtp_ffn lean launches");
    if (tags["mtp_markov_shortlist_tp"] == 0u)
        return fail("lowered plan does not use the 3-way striped 32K shortlist draft head");
    // Check the balanced stripe attrs carried by the lowering.
    for (const auto& l : plan.launches) {
        if (!l.attrs.count("fast_draft")) continue;
        const auto r0 = l.attrs.find("shortlist_rank_rows0");
        const auto r1 = l.attrs.find("shortlist_rank_rows1");
        const auto r2 = l.attrs.find("shortlist_rank_rows2");
        if (r0 != l.attrs.end() || r1 != l.attrs.end() || r2 != l.attrs.end()) {
            if (r0 == l.attrs.end() || r1 == l.attrs.end() || r2 == l.attrs.end() ||
                static_cast<uint32_t>(r0->second) != kShortlistRankRows[0] ||
                static_cast<uint32_t>(r1->second) != kShortlistRankRows[1] ||
                static_cast<uint32_t>(r2->second) != kShortlistRankRows[2])
                return fail("lowered plan shortlist stripe is not 10944/10944/10880");
        }
    }
    return true;
}

// ------------------------------------------------------------------------------------------------
// CPU parity paths
// ------------------------------------------------------------------------------------------------
DsparkCpuModel make_cpu_model(const ReplayConfig& cfg, uint64_t seed) {
    DsparkCpuModel m;
    m.dim = cfg.dim > 64u ? 16u : cfg.dim;
    m.inter = cfg.inter > 32u ? 8u : cfg.inter;
    m.experts = cfg.experts > 16u ? 8u : cfg.experts;
    m.top_k = std::min(cfg.top_k, m.experts);
    m.draft_rows = cfg.draft_rows;
    m.shortlist_rows = cfg.shortlist_rows;
    m.vocab = m.shortlist_rows;
    uint64_t s = seed ? seed : 0x9E3779B97F4A7C15ull;
    const auto rnd = [&]() -> float {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const uint32_t u = static_cast<uint32_t>(s >> 32);
        return (static_cast<float>(u & 0xFFFFu) / 32768.0f - 1.0f) * 0.125f;
    };
    const auto vec = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = rnd();
        return v;
    };
    const uint32_t D = m.dim, I = m.inter, E = m.experts;
    m.stage.resize(kStages);
    for (auto& w : m.stage) {
        w.norm_w = vec(D);
        for (float& x : w.norm_w) x = 1.0f + x;  // keep RMSNorm gains near 1
        w.attn_w = vec(size_t(D) * D);
        w.router_w = vec(size_t(E) * D);
        w.gate_w = vec(size_t(E) * I * D);
        w.up_w = vec(size_t(E) * I * D);
        w.down_w = vec(size_t(E) * D * I);
        w.shared_gate_w = vec(size_t(I) * D);
        w.shared_up_w = vec(size_t(I) * D);
        w.shared_down_w = vec(size_t(D) * I);
    }
    m.fixup_alpha.assign(m.draft_rows, 0.0f);
    for (uint32_t i = 0; i < m.draft_rows; ++i) m.fixup_alpha[i] = (i ? 0.0625f * float(i) : 0.0f);
    m.head_norm_w = vec(D);
    for (float& x : m.head_norm_w) x = 1.0f + x;
    m.head_w = vec(size_t(m.vocab) * D);
    m.head_bias = vec(m.draft_rows);
    m.rowmap.resize(m.shortlist_rows);
    for (uint32_t i = 0; i < m.shortlist_rows; ++i) m.rowmap[i] = i;
    return m;
}

DsparkCpuOutput standard_draft_cpu(const DsparkCpuModel& m, const DsparkCpuInput& in) {
    DsparkCpuOutput out;
    out.stages = kStages;
    out.hidden = in.hidden;
    out.host_roundtrips_between_stages = kStages;  // legacy per-stage host roundtrip
    out.used_prebaked_single_replay = false;
    out.head_shard_rows[0] = m.vocab;
    out.head_shard_rows[1] = 0u;
    out.head_shard_rows[2] = 0u;
    for (uint32_t s = 0; s < kStages && s < m.stage.size(); ++s) run_stage(m.stage[s], m, out.hidden);
    run_fixup(m, out.hidden);
    out.logits.assign(size_t(m.draft_rows) * m.vocab, 0.0f);
    out.tokens.assign(m.draft_rows, 0);
    out.confidence.assign(m.draft_rows, 0.0f);
    std::vector<float> hn(m.dim);
    for (uint32_t row = 0; row < m.draft_rows; ++row) {
        float* lr = out.logits.data() + size_t(row) * m.vocab;
        const float bias = m.head_bias.empty() ? 0.0f : m.head_bias[row % m.head_bias.size()];
        run_head_row(m, out.hidden.data() + size_t(row) * m.dim, lr, hn, bias);
        out.tokens[row] = argmax_lowest(lr, m.vocab);
        float c = 0.0f;
        for (uint32_t i = 0; i < m.dim; ++i) c += out.hidden[size_t(row) * m.dim + i];
        out.confidence[row] = c;
    }
    return out;
}

DsparkCpuOutput fast_draft_cpu(const DsparkCpuModel& m, const DsparkCpuInput& in) {
    DsparkCpuOutput out;
    out.stages = kStages;
    out.hidden = in.hidden;
    out.host_roundtrips_between_stages = 0u;  // single pre-baked replay: zero host waits between stages 0..2
    out.used_prebaked_single_replay = true;
    // Build + preflight the replay plan so the parity path also exercises the planner guards.
    ReplayConfig cfg;  // production DSpark geometry (3 stages, 128 experts top-3, 32K shortlist)
    cfg.draft_rows = m.draft_rows;
    cfg.shortlist_rows = m.shortlist_rows;
    const ReplayPlan plan = build_replay(cfg, nullptr);
    const PreflightResult pf = preflight_replay(plan);
    if (!plan.enabled || !pf.ok) return out;
    for (uint32_t s = 0; s < kStages && s < m.stage.size(); ++s) run_stage(m.stage[s], m, out.hidden);
    run_fixup(m, out.hidden);
    out.logits.assign(size_t(m.draft_rows) * m.vocab, 0.0f);
    out.tokens.assign(m.draft_rows, 0);
    out.confidence.assign(m.draft_rows, 0.0f);
    std::vector<float> hn(m.dim);
    // Balanced 3-way shortlist head: each rank owns its 10944/10944/10880 row stripe, then the tropical max
    // (lowest global id on ties) is resolved across rank 0,1,2 in order.
    const std::vector<uint32_t> counts = balanced_shortlist_rows(m.shortlist_rows, kTpRanks);
    uint32_t base = 0;
    for (uint32_t r = 0; r < kTpRanks; ++r) out.head_shard_rows[r] = counts[r];
    for (uint32_t row = 0; row < m.draft_rows; ++row) {
        float* lr = out.logits.data() + size_t(row) * m.vocab;
        std::vector<float> local_logits(m.vocab, 0.0f);
        const float bias = m.head_bias.empty() ? 0.0f : m.head_bias[row % m.head_bias.size()];
        rms_norm_into(out.hidden.data() + size_t(row) * m.dim, m.head_norm_w.data(), m.dim, m.norm_eps, hn);
        float best = -1e30f;
        int32_t best_id = -1;
        base = 0;
        for (uint32_t r = 0; r < kTpRanks; ++r) {
            const uint32_t cnt = counts[r];
            for (uint32_t j = 0; j < cnt; ++j) {
                const uint32_t sl_row = base + j;
                const uint32_t gid = sl_row < m.rowmap.size() ? m.rowmap[sl_row] : sl_row;
                if (gid >= m.vocab) continue;
                float v = 0.0f;
                const float* wr = m.head_w.data() + size_t(gid) * m.dim;
                for (uint32_t c = 0; c < m.dim; ++c) v += wr[c] * hn[c];
                v += bias;
                local_logits[gid] = v;
                if (v > best || (v == best && best_id >= 0 && int32_t(gid) < best_id)) {
                    best = v;
                    best_id = static_cast<int32_t>(gid);
                }
            }
            base += cnt;
        }
        std::memcpy(lr, local_logits.data(), sizeof(float) * m.vocab);
        out.tokens[row] = best_id;
        float c = 0.0f;
        for (uint32_t i = 0; i < m.dim; ++i) c += out.hidden[size_t(row) * m.dim + i];
        out.confidence[row] = c;
    }
    return out;
}

double rel_l2(const std::vector<float>& got, const std::vector<float>& ref) {
    if (got.size() != ref.size()) return 1e30;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - double(ref[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
    }
    return std::sqrt(num / (den > 0.0 ? den : 1.0));
}

}  // namespace vegajet::ds41_dspark_fast_draft
