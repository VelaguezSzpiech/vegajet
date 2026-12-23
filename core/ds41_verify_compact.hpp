// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/ds41_dispatch_hot.hpp"
#include "ops/kernels/vj_ds41_verify_attn_abi.hpp"
#include "ops/kernels/vj_ds41_verify_compact.hpp"
#include "ops/kernels/vj_dspark_straight_abi.hpp"
#include <cstring>

namespace vegajet::vmengine::ds41hot {
// Promote only the verifier's seed path. Proposal tiles already have their
// own row lists and may not address the verifier arena at all.
inline bool compact_seed(const vmplan::TokenPlan& plan, const RankState& s, uint32_t li, size_t i, uint32_t M,
                         uint32_t pos, BatchDispatch& d, bool& pair, bool committed = false) {
    namespace ds = vjdsparkstraight;
    namespace att = vjds41verifyattn;
    pair = false;
    constexpr uint32_t kSeedWideMaxM = 12u;
    if (M < 1 || M > kSeedWideMaxM || M > s.batch_M || li >= plan.launches.size() || !s.standalone_args ||
        pos > UINT32_MAX - M)
        return false;
    const auto& l = plan.launches[li];
    const auto& tag = l.tag;
    const bool rope = tag == vmds41::kTagCsaRope;
    if (!rope && tag != "mtp_main_tap" && tag != "mtp_seed_quant" && tag != "mtp_seed_norm" && tag != "mtp_main_proj" &&
        tag != "mtp_main_kv")
        return false;
    const auto valid = [&](size_t j, uint32_t launch, uint32_t pos_off) {
        if (j >= s.standalone.size() || j >= s.standalone_args->size() || launch >= plan.launches.size() ||
            plan.launches[launch].attrs.count("draft_only"))
            return false;
        const auto& sd = s.standalone[j];
        if (sd.launch != launch || !sd.kernel_object || sd.bar0_epoch_off != UINT32_MAX || sd.bar0_ar_tiles ||
            sd.bar0_tropical || sd.grid_y != 1 || sd.wg_x != 256 || !sd.grid_x || sd.grid_x % 256 ||
            sd.kernarg_bytes != s.standalone_args->at(j).size())
            return false;
        for (auto& h : s.handoff_patch)
            if (h.args == j) return false;
        unsigned n = 0;
        for (auto& p : s.pos_patches)
            if (p.arg == j) {
                // Draft-tail RoPE uses kind 4 (pos + div); only offset zero
                // is equivalent to the ring kernel's absolute position.
                if (p.offset != pos_off || (p.kind && !(pos_off == 16 && p.kind == 4 && !p.div))) return false;
                ++n;
            }
        return n == unsigned(pos_off != 0);
    };
    if (!valid(i, li, rope ? 16 : 0) || s.ds41_undo.count(li)) return false;
    if (!rope && tag != "mtp_main_tap" && !l.attrs.count("verify_seed")) return false;
    const auto& sd = s.standalone[i];
    const auto& src = s.standalone_args->at(i);
    const auto kernel = [&](const char* name) -> uint64_t {
        auto it = s.ds41_verify_k.find(name);
        return it == s.ds41_verify_k.end() ? 0 : it->second;
    };
    const auto send = [&](const auto& a, uint64_t ko, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
        static_assert(sizeof(a) <= sizeof d.kernarg && sizeof(a) % 8 == 0);
        if (!ko || !gx || gx % 256) return false;
        d = {};
        d.kernel_object = ko;
        d.wg_x = 256;
        d.grid_x = gx;
        d.grid_y = gy;
        d.grid_z = gz;
        d.kernarg_bytes = sizeof a;
        std::memcpy(d.kernarg, &a, sizeof a);
        return true;
    };
    const auto row = [&](uint64_t va, uint64_t bytes, unsigned m, uint64_t& out) {
        uint64_t stride = 0;
        return va && ds41_value_row(s, li, va, m, &out, &stride, true) && out && stride >= bytes;
    };
    // Wide (M=7..12) compact-seed entries pass the token-0 row base and the
    // verify-layout per-token byte stride instead of a fixed six-row pointer
    // table.  Confirm every token row is the linear lane the kernel addresses.
    const auto row_span = [&](uint64_t va, uint64_t bytes, uint64_t& base, uint32_t& stride) {
        uint64_t out = 0, st = 0;
        if (!va || !ds41_value_row(s, li, va, 0, &out, &st, true) || !out || st < bytes || st > UINT32_MAX)
            return false;
        for (unsigned m = 1; m < M; ++m) {
            uint64_t om = 0, sm = 0;
            if (!ds41_value_row(s, li, va, m, &om, &sm, true) || sm != st ||
                om != out + uint64_t(m) * st)
                return false;
        }
        base = out;
        stride = static_cast<uint32_t>(st);
        return true;
    };
    const auto fixed = [&](uint64_t va) { return va && (va < s.values || va - s.values >= s.values_bytes); };
    if (tag == "mtp_main_tap") {
        if (sd.symbol != "vj_ds41_hc_pre" || src.size() != 32) return false;
        vjcompact::Tap a{};
        std::memcpy(&a, src.data(), 32);
        uint64_t stride = 0, x_stride = 0;
        const auto span = s.ds41_verify_layout.find(li, a.y);
        if (a.rows != 1 || !a.dim || a.dim > (1u << 20) || !fixed(a.pre) || sd.grid_x != ((a.dim + 255) / 256) * 256 ||
            !span || (a.y - span->scalar) % 4 || a.y - span->scalar + 4ull * a.dim > span->bytes ||
            !ds41_value_row(s, li, a.y, 0, &a.y, &stride) || !a.y || stride % 4 || stride > UINT32_MAX ||
            !ds41_value_row(s, li, a.x, 0, &a.x, &x_stride, true) || !a.x || x_stride != 16ull * a.dim)
            return false;
        a.y_stride = stride / 4;
        a.rows = M;
        return send(a, kernel(vjcompact::tap), sd.grid_x, M);
    }
    if (rope) {
        // Only the KV-only seed writer, never an attention producer. Committed
        // prompt rows never need the evicted bytes, even after a wrap.
        if (!li || plan.launches[li - 1].tag != "mtp_seed_norm" || l.layer != plan.launches[li - 1].layer ||
            !valid(i + 1, li + 1, 24) || plan.launches[li + 1].tag != vmds41::kTagRingFuse ||
            plan.launches[li + 1].layer != l.layer || sd.symbol != "vj_ds41_rope_tail" ||
            s.standalone[i + 1].symbol != "vj_ds41_ring_fuse" || src.size() != 36)
            return false;
        const auto& dst = s.standalone_args->at(i + 1);
        if (dst.size() != 36) return false;
        const auto word = [](const auto& v, size_t at) {
            uint32_t x;
            std::memcpy(&x, v.data() + at, 4);
            return x;
        };
        const auto ptr = [](const auto& v, size_t at) {
            uint64_t x;
            std::memcpy(&x, v.data() + at, 8);
            return x;
        };
        const auto undo = s.ds41_undo.find(li + 1);
        uint64_t x, other, stride, other_stride;
        if (word(src, 8) != 1 || word(src, 12) != 512 || word(src, 32) != 1 || !fixed(ptr(src, 24)) ||
            word(dst, 16) != 1 || word(dst, 20) != 512 || word(dst, 28) != att::kSlots || word(dst, 32) != 1 ||
            !ds41_value_row(s, li, ptr(src, 0), 0, &x, &stride, true) || !x || stride != 2048 ||
            !ds41_value_row(s, li + 1, ptr(dst, 0), 0, &other, &other_stride, true) || x != other ||
            stride != other_stride || undo == s.ds41_undo.end() || (!committed && !undo->second.undo) || !undo->second.base ||
            undo->second.base != ptr(dst, 8) || undo->second.slots != att::kSlots ||
            undo->second.bytes != att::kWinBytes)
            return false;
        att::RopeRingLongMArgs a{};
        auto& r = a.rope.ring;
        r.m = r.rope.n = r.rope.rows[0] = r.rope.sign[0] = r.fmt = 1;
        r.D = r.rope.dim[0] = 512;
        r.start_pos = pos;
        r.ring_slots = att::kSlots;
        r.rope.x[0] = x;
        r.rope.table[0] = ptr(src, 24);
        r.ring_dst = undo->second.base;
        a.rope.x_stride[0] = stride;
        a.undo = undo->second.undo;
        pair = committed ? send(a.rope, kernel(att::kRopeRingMSymbol), 256, 1, M)
                         : send(a, kernel(att::kRopeRingLongMSymbol), 256, 1, M);
        return pair;
    }
    if (tag == "mtp_seed_quant") {
        ds::QuantArgs a{};
        if (src.size() != sizeof a || sd.symbol != "vj_dspark_tile_quant") return false;
        std::memcpy(&a, src.data(), sizeof a);
        if (a.m != 1 || !a.cols || a.cols % 32 || a.cols > (1u << 20) || a.sub4 ||
            a.groups_per_row != (a.cols + 255) / 256 || sd.grid_x != a.groups_per_row * 256)
            return false;
        const auto r = a.row[0];
        if (M > ds::kMaxRows) {
            vjcompact::SeedQuant12Args w{};
            w.cols = a.cols; w.m = M; w.sub4 = 0; w.groups_per_row = a.groups_per_row;
            if (!row_span(r.x, 4ull * a.cols, w.x, w.x_stride) ||
                !row_span(r.q, a.cols, w.q, w.q_stride) ||
                !row_span(r.scale, a.cols / 8, w.scale, w.scale_stride))
                return false;
            return send(w, kernel(vjcompact::kSeedQuant12Symbol), M * sd.grid_x);
        }
        a.m = M;
        for (unsigned m = 0; m < M; ++m)
            if (!row(r.x, 4ull * a.cols, m, a.row[m].x) || !row(r.q, a.cols, m, a.row[m].q) ||
                !row(r.scale, a.cols / 8, m, a.row[m].scale))
                return false;
        return send(a, sd.kernel_object, M * sd.grid_x);
    }
    if (tag == "mtp_seed_norm") {
        ds::NormArgs a{};
        if (src.size() != sizeof a || sd.symbol != "vj_dspark_tile_norm" || sd.grid_x != 256) return false;
        std::memcpy(&a, src.data(), sizeof a);
        const auto r = a.row[0];
        if (a.m != 1 || !a.cols || a.cols % 32 || a.mode || r.q || r.scale || !fixed(r.norm)) return false;
        if (M > ds::kMaxRows) {
            vjcompact::SeedNorm12Args w{};
            w.norm = r.norm; w.cols = a.cols; w.m = M; w.mode = 0; w.eps = a.eps;
            if (!row_span(r.x, 4ull * a.cols, w.x, w.x_stride) ||
                !row_span(r.y, 4ull * a.cols, w.y, w.y_stride))
                return false;
            return send(w, kernel(vjcompact::kSeedNorm12Symbol), M * 256);
        }
        a.m = M;
        for (unsigned m = 0; m < M; ++m) {
            a.row[m].norm = r.norm;
            if (!row(r.x, 4ull * a.cols, m, a.row[m].x) || !row(r.y, 4ull * a.cols, m, a.row[m].y)) return false;
        }
        return send(a, sd.kernel_object, M * 256);
    }
    ds::DenseArgs a{};
    if (src.size() != sizeof a) return false;
    std::memcpy(&a, src.data(), sizeof a);
    const bool kv = tag == "mtp_main_kv";
    const uint32_t per = kv ? 8 : 4;
    if (a.m != 1 || !a.cols || a.cols % 32 || !a.rows || !fixed(a.w) || !fixed(a.ws) ||
        sd.grid_x != ((uint64_t(a.rows) + per - 1) / per) * 256 || a.format != (kv ? ds::W4A8 : ds::Q8Wave64) ||
        sd.symbol != (kv ? "vj_dspark_tile_w4a8_m3" : "vj_dspark_tile_q8_wave"))
        return false;
    // Never pass M>3 to the original m3 specialization.
    const auto r = a.row[0];
    if (M > ds::kMaxRows) {
        vjcompact::SeedDense12Args w{};
        w.w = a.w; w.ws = a.ws; w.rows = a.rows; w.cols = a.cols; w.m = M;
        if (!row_span(r.x, a.cols, w.x, w.x_stride) ||
            !row_span(r.xs, a.cols / 8, w.xs, w.xs_stride) ||
            !row_span(r.y, 4ull * a.rows, w.y, w.y_stride))
            return false;
        return send(w, kernel(kv ? vjcompact::kSeedW4A812Symbol : vjcompact::kSeedQ8Wave12Symbol), sd.grid_x);
    }
    a.m = M;
    for (unsigned m = 0; m < M; ++m)
        if (!row(r.x, a.cols, m, a.row[m].x) || !row(r.xs, a.cols / 8, m, a.row[m].xs) ||
            !row(r.y, 4ull * a.rows, m, a.row[m].y))
            return false;
    return send(a, kv ? kernel("vj_dspark_tile_w4a8") : sd.kernel_object, sd.grid_x);
}
} // namespace vegajet::vmengine::ds41hot
