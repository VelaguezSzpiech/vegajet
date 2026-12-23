// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// VJ_PREFILL_WIDE_SEED=1: the draft head's prompt state (three hidden-state taps and the 18 context launches) for one group of rows of a
// wide chunk. Same kernels and arithmetic as compact_seed() of the 12-row pass, but operands live in the prefill arena: row r of a value is
// at its batch base + r * span, where the span is the one of this very launch. Never used for rows that may be rolled back (no undo log).
#include "core/ds41_verify_compact.hpp"
#include "core/ds41_prefill_trunk.hpp"

namespace vegajet::vmengine::ds41pf {
inline constexpr uint32_t kSeedGroup = 12u;  // rows per dispatch
inline bool wide_seed(const vmplan::TokenPlan& plan, const RankState& s, uint32_t li, size_t i, uint32_t first, uint32_t m, uint32_t pos,
                      BatchDispatch& d, bool& pair, const char** why) {
    namespace ds = vjdsparkstraight;
    namespace att = vjds41verifyattn;
    const auto bad = [&](const char* w) { *why = w; return false; };
    pair = false;
    if (!m || m > kSeedGroup || first >= s.batch_M || m > s.batch_M - first || !s.batch_values || li >= plan.launches.size() ||
        !s.standalone_args || i >= s.standalone.size() || i >= s.standalone_args->size() || pos > UINT32_MAX - m) return bad("range");
    const auto& l = plan.launches[li];
    const auto& tag = l.tag;
    const bool rope = tag == vmds41::kTagCsaRope, tap = tag == "mtp_main_tap";
    if (l.attrs.count("draft_only") || (!tap && !l.attrs.count("verify_seed"))) return bad("not a prompt launch");
    const auto valid = [&](size_t j, uint32_t launch, uint32_t pos_off) {
        if (j >= s.standalone.size() || j >= s.standalone_args->size()) return false;
        const auto& sd = s.standalone[j];
        if (sd.launch != launch || !sd.kernel_object || sd.bar0_epoch_off != UINT32_MAX || sd.bar0_ar_tiles || sd.bar0_tropical ||
            sd.grid_y != 1 || sd.wg_x != 256 || !sd.grid_x || sd.grid_x % 256 || sd.kernarg_bytes != s.standalone_args->at(j).size())
            return false;
        for (auto& h : s.handoff_patch) if (h.args == j) return false;
        unsigned n = 0;
        for (auto& p : s.pos_patches) if (p.arg == j) {
            if (p.offset != pos_off || (p.kind && !(pos_off == 16 && p.kind == 4 && !p.div))) return false;
            ++n;
        }
        return n == unsigned(pos_off != 0);
    };
    if (!valid(i, li, rope ? 16 : 0)) return bad("launch form");
    const auto& sd = s.standalone[i];
    const auto& src = s.standalone_args->at(i);
    const auto kernel = [&](const char* name) -> uint64_t {
        const auto it = s.ds41_verify_k.find(name);
        return it == s.ds41_verify_k.end() ? 0 : it->second;
    };
    const auto rows = [&](const RankState::StandaloneDispatch& of, uint64_t va, uint64_t bytes, uint64_t& base, uint32_t& stride) {
        for (const auto& [b, n] : of.value_spans) {
            if (!va || va < b || va - b >= n) continue;
            if (va - b + bytes > n || b < s.values || n > s.values_bytes || b - s.values > s.values_bytes - n || n > UINT32_MAX || n % 4) return false;
            base = s.batch_values + (b - s.values) * s.batch_M + uint64_t(first) * n + (va - b);
            stride = uint32_t(n);
            return true;
        }
        return false;
    };
    const auto fixed = [&](uint64_t va) { return va && (va < s.values || va - s.values >= s.values_bytes); };
    const auto send = [&](const auto& a, uint64_t ko, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
        static_assert(sizeof(a) <= sizeof d.kernarg && sizeof(a) % 8 == 0);
        if (!ko || !gx || gx % 256) return bad("kernel not bound");
        d = {};
        d.kernel_object = ko; d.wg_x = 256; d.grid_x = gx; d.grid_y = gy; d.grid_z = gz;
        d.barrier = true;
        d.kernarg_bytes = sizeof a;
        std::memcpy(d.kernarg, &a, sizeof a);
        return true;
    };
    if (tap) {
        vjcompact::Tap a{};
        if (sd.symbol != "vj_ds41_hc_pre" || src.size() != 32) return bad("tap form");
        std::memcpy(&a, src.data(), 32);
        uint32_t xs = 0, ys = 0;
        if (a.rows != 1 || !a.dim || a.dim > (1u << 20) || !fixed(a.pre) || sd.grid_x != ((a.dim + 255) / 256) * 256 ||
            !rows(sd, a.y, 4ull * a.dim, a.y, ys) || !rows(sd, a.x, 16ull * a.dim, a.x, xs) || xs != 16ull * a.dim) return bad("tap operands");
        a.y_stride = ys / 4;
        a.rows = m;
        return send(a, kernel(vjcompact::tap), sd.grid_x, m);
    }
    if (rope) {
        if (!li || plan.launches[li - 1].tag != "mtp_seed_norm" || l.layer != plan.launches[li - 1].layer || li + 1 >= plan.launches.size() ||
            !valid(i + 1, li + 1, 24) || plan.launches[li + 1].tag != vmds41::kTagRingFuse || plan.launches[li + 1].layer != l.layer ||
            sd.symbol != "vj_ds41_rope_tail" || s.standalone[i + 1].symbol != "vj_ds41_ring_fuse" || src.size() != 36) return bad("ring pair");
        const auto& dst = s.standalone_args->at(i + 1);
        if (dst.size() != 36) return bad("ring form");
        const auto word = [](const auto& v, size_t at) { uint32_t x; std::memcpy(&x, v.data() + at, 4); return x; };
        const auto ptr = [](const auto& v, size_t at) { uint64_t x; std::memcpy(&x, v.data() + at, 8); return x; };
        const auto undo = s.ds41_undo.find(li + 1);
        uint64_t x = 0, other = 0;
        uint32_t xs = 0, os = 0;
        if (word(src, 8) != 1 || word(src, 12) != 512 || word(src, 32) != 1 || !fixed(ptr(src, 24)) || word(dst, 16) != 1 ||
            word(dst, 20) != 512 || word(dst, 28) != att::kSlots || word(dst, 32) != 1 || !rows(sd, ptr(src, 0), 2048, x, xs) ||
            !rows(s.standalone[i + 1], ptr(dst, 0), 2048, other, os) || x != other || xs != os || undo == s.ds41_undo.end() ||
            !undo->second.base || undo->second.base != ptr(dst, 8) || undo->second.slots != att::kSlots || undo->second.bytes != att::kWinBytes)
            return bad("ring operands");
        att::RopeRingLongMArgs a{};
        auto& r = a.rope.ring;
        r.m = r.rope.n = r.rope.rows[0] = r.rope.sign[0] = r.fmt = 1;
        r.D = r.rope.dim[0] = 512;
        r.start_pos = pos;
        r.ring_slots = att::kSlots;
        r.rope.x[0] = x;
        r.rope.table[0] = ptr(src, 24);
        r.ring_dst = undo->second.base;
        a.rope.x_stride[0] = xs;
        pair = send(a.rope, kernel(att::kRopeRingMSymbol), 256, 1, m);
        return pair;
    }
    if (tag == "mtp_seed_quant") {
        ds::QuantArgs a{};
        if (src.size() != sizeof a || sd.symbol != "vj_dspark_tile_quant") return bad("quantiser form");
        std::memcpy(&a, src.data(), sizeof a);
        if (a.m != 1 || !a.cols || a.cols % 32 || a.cols > (1u << 20) || a.sub4 || a.groups_per_row != (a.cols + 255) / 256 ||
            sd.grid_x != a.groups_per_row * 256) return bad("quantiser shape");
        vjcompact::SeedQuant12Args w{};
        w.cols = a.cols; w.m = m; w.groups_per_row = a.groups_per_row;
        if (!rows(sd, a.row[0].x, 4ull * a.cols, w.x, w.x_stride) || !rows(sd, a.row[0].q, a.cols, w.q, w.q_stride) ||
            !rows(sd, a.row[0].scale, a.cols / 8, w.scale, w.scale_stride)) return bad("quantiser operands");
        return send(w, kernel(vjcompact::kSeedQuant12Symbol), m * sd.grid_x);
    }
    if (tag == "mtp_seed_norm") {
        ds::NormArgs a{};
        if (src.size() != sizeof a || sd.symbol != "vj_dspark_tile_norm" || sd.grid_x != 256) return bad("norm form");
        std::memcpy(&a, src.data(), sizeof a);
        const auto r = a.row[0];
        if (a.m != 1 || !a.cols || a.cols % 32 || a.mode || r.q || r.scale || !fixed(r.norm)) return bad("norm shape");
        vjcompact::SeedNorm12Args w{};
        w.norm = r.norm; w.cols = a.cols; w.m = m; w.eps = a.eps;
        if (!rows(sd, r.x, 4ull * a.cols, w.x, w.x_stride) || !rows(sd, r.y, 4ull * a.cols, w.y, w.y_stride)) return bad("norm operands");
        return send(w, kernel(vjcompact::kSeedNorm12Symbol), m * 256);
    }
    if (tag != "mtp_main_proj" && tag != "mtp_main_kv") return bad("unknown launch");
    ds::DenseArgs a{};
    if (src.size() != sizeof a) return bad("projection form");
    std::memcpy(&a, src.data(), sizeof a);
    const bool kv = tag == "mtp_main_kv";
    const uint32_t per = kv ? 8 : 4;
    if (a.m != 1 || !a.cols || a.cols % 32 || !a.rows || !fixed(a.w) || !fixed(a.ws) || sd.grid_x != ((uint64_t(a.rows) + per - 1) / per) * 256 ||
        a.format != (kv ? ds::W4A8 : ds::Q8Wave64) || sd.symbol != (kv ? "vj_dspark_tile_w4a8_m3" : "vj_dspark_tile_q8_wave"))
        return bad("projection shape");
    vjcompact::SeedDense12Args w{};
    w.w = a.w; w.ws = a.ws; w.rows = a.rows; w.cols = a.cols; w.m = m;
    if (!rows(sd, a.row[0].x, a.cols, w.x, w.x_stride) || !rows(sd, a.row[0].xs, a.cols / 8, w.xs, w.xs_stride) ||
        !rows(sd, a.row[0].y, 4ull * a.rows, w.y, w.y_stride)) return bad("projection operands");
    return send(w, kernel(kv ? vjcompact::kSeedW4A812Symbol : vjcompact::kSeedQ8Wave12Symbol), sd.grid_x);
}
}  // namespace vegajet::vmengine::ds41pf
