// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/vj_dspark_straight_abi.hpp"
#include "ops/kernels/vj_dspark_ultra_v2.hpp"
#include "ops/kernels/vj_vm_desc.hpp"
#include <cstddef>

namespace vegajet::vmengine::dsparkbind {
namespace ds = vjdsparkstraight;

// Read the VM descriptors (including their expert-side mirror), not a parallel
// weight/format selection policy. The emitter also sees the original value spans.
template<class Op, class Planes, class Expert, class ReadBytes, class WriteBytes, class Emit, class Fail>
bool pack(ds::Kind kind, size_t n, Op op, Planes planes, Expert expert, ReadBytes rb, WriteBytes wb,
          Emit emit, Fail fail, bool fast, bool ffn_q8, unsigned vm_wgs, uint32_t dim, uint64_t status, bool uploaded,
          bool ultra_v2 = false, unsigned markov_format = 0, bool ultra_v3 = false, bool head_w4 = false) {
    if (!n) return fail("empty DSpark straight launch");
    const auto& d = op(0);
    if (kind == ds::Dense) {
        ds::DenseArgs a{};
        if (n > ds::kMaxRows || !d.rows || !d.cols || d.cols % 32 ||
            (d.flags & (vm::AsymQ4Weights | vm::Q3Weights | vm::ExpertIndexed)))
            return fail("unsupported DSpark dense tile extent or layout");
        a.w = d.ptr0; a.rows = d.rows; a.cols = d.cols; a.m = n;
        uint32_t rpg = 8;
        const char* symbol = nullptr;
        const bool q4_head = head_w4 && d.opcode == vm::GemvQ8Dp4a && ffn_q8;
        if (d.opcode == vm::GemvQ4Dot8 || q4_head) {
            a.format = ds::W4A4;
            symbol = ultra_v3 && n <= 5 && uint64_t(a.rows)*a.cols < (1ull<<32)
                ? "vj_dspark_tile_w4a4_v3" :
                ultra_v2 && n <= 5 && uint64_t(a.rows)*a.cols < (1ull<<32)
                ? "vj_dspark_tile_w4a4_v2" : "vj_dspark_tile_w4a4";
        }
        else if (d.opcode == vm::GemvQ4A8) {
            a.format = ds::W4A8;
            symbol = n <= 3 ? "vj_dspark_tile_w4a8_m3" : "vj_dspark_tile_w4a8";
        } else if (d.opcode == vm::GemvQ8Dp4a) {
            if (!fast) { a.format = ds::Q8Wave64; symbol = "vj_dspark_tile_q8_wave"; rpg = 4; }
            else if (ffn_q8) { a.format = ds::Q8Ffn; symbol = "vj_dspark_tile_q8_ffn"; }
            else if (d.rows <= vm_wgs * 2 && d.cols >= 512) {
                a.format = ds::Q8Workgroup; symbol = "vj_dspark_tile_q8_wg"; rpg = 1;
            } else if (d.cols > 256) {
                a.format = ds::Q8Halfwave;
                symbol = n <= 3 ? "vj_dspark_tile_q8_halfwave_m3" : "vj_dspark_tile_q8_halfwave";
            }
        }
        const bool w4 = a.format == ds::W4A4 || a.format == ds::W4A8;
        const bool a4 = a.format == ds::W4A4;
        if (!symbol || !(a.ws = planes(0, uint64_t(a.rows) * a.cols / (w4 ? 2 : 1), uint64_t(a.rows) * (a.cols/16))))
            return fail("DSpark dense tile needs a symmetric W4 or Q8 two-plane image");
        for (size_t j = 0; j < a.m; ++j) {
            const auto& e = op(j);
            if (e.opcode != d.opcode || e.ptr0 != d.ptr0 || e.ptr1 != d.ptr1 || e.rows != d.rows || e.cols != d.cols ||
                !e.ptr2 || !e.ptr3 || !e.ptr4 || rb(j,0) < a.cols / (a4 ? 2 : 1) ||
                rb(j,1) < uint64_t(a.cols/32) * (a4 ? 8 : 4) || wb(j,0) < 4ull*a.rows)
                return fail("DSpark dense tile row shape or operands disagree");
            a.row[j] = {e.ptr2, e.ptr3, e.ptr4};
        }
        return emit(symbol, a, (a.rows + rpg - 1) / rpg);
    }
    if (kind == ds::Norm) {
        ds::NormArgs a{};
        const bool fused = op(n-1).opcode == vm::QuantizeF32;
        a.m = fused ? n/2 : n; a.cols = d.cols; a.eps = d.eps;
        a.mode = fused ? ((op(a.m).flags & vm::Sub4Activation) ? 3 : 2) : d.ptr3 ? 1 : 0;
        if (!a.m || a.m > ds::kMaxRows || !a.cols || a.cols % 32 || (fused && n%2)) return fail("DSpark RMS extent");
        for (size_t j = 0; j < a.m; ++j) {
            const auto& e = op(j);
            if (e.opcode != vm::RmsF32 || !e.ptr0 || e.cols != a.cols || e.eps != a.eps)
                return fail("DSpark RMS row shape disagrees");
            a.row[j] = {e.ptr0, e.ptr1, e.ptr2, e.ptr3, e.ptr4};
            if (fused) {
                const auto& q = op(j + a.m);
                if (q.opcode != vm::QuantizeF32 || !q.ptr0 || q.ptr0 != e.ptr2 || q.cols != a.cols ||
                    ((q.flags & vm::Sub4Activation) != 0u) != (a.mode == 3))
                    return fail("DSpark RMS+quant row shape disagrees");
                a.row[j].q = q.ptr1;
                a.row[j].scale = q.ptr2;
            }
            if (a.mode ? (!a.row[j].q || !a.row[j].scale) : !e.ptr2) return fail("DSpark RMS output is unbound");
        }
        return emit("vj_dspark_tile_norm", a, a.m);
    }
    if (kind == ds::Quant) {
        ds::QuantArgs a{};
        a.m = n; a.cols = d.cols; a.sub4 = (d.flags & vm::Sub4Activation) != 0;
        if (a.m > ds::kMaxRows || !a.cols || a.cols % 32) return fail("DSpark quant extent");
        a.groups_per_row = (a.cols + 255) / 256;
        for (size_t j = 0; j < a.m; ++j) {
            const auto& q = op(j);
            if (q.opcode != vm::QuantizeF32 || q.cols != a.cols || !q.ptr0 || !q.ptr1 || !q.ptr2 ||
                ((q.flags & vm::Sub4Activation) != 0u) != bool(a.sub4)) return fail("DSpark quant row shape disagrees");
            a.row[j] = {q.ptr0, q.ptr1, q.ptr2};
        }
        return emit("vj_dspark_tile_quant", a, a.m * a.groups_per_row);
    }
    if (kind == ds::F32) {
        if (markov_format) {
            if (!ultra_v2 || !fast || n != 1 || d.opcode != vm::GemvF32 || !d.ptr0 || !d.ptr1 || !d.ptr2 || d.ptr3 ||
                !d.rows || !d.cols || d.cols % 32 || (d.rows <= vm_wgs*2 && d.cols >= 256) ||
                (markov_format != ds::Wave64 && markov_format != ds::BF16 && markov_format != vjdsparkv2::kQ8Exact) ||
                uint64_t(d.rows)*d.cols > UINT32_MAX || rb(0,0) < d.cols*4ull || wb(0,0) < d.rows*4ull ||
                !planes(0, vjdsparkv2::markov_bytes(uint64_t(d.rows)*d.cols, markov_format), 0))
                return fail("invalid DSpark Markov wave tile");
            ds::F32Args a{};
            a.w = d.ptr0; a.x = d.ptr1; a.y = d.ptr2; a.rows = d.rows; a.cols = d.cols;
            a.format = markov_format; a.gemv_groups = (a.rows + 3)/4;
            return emit("vj_dspark_markov_v2", a, a.gemv_groups);
        }
        const bool bf16 = (d.flags & vm::Bf16Weights) != 0;
        if (d.opcode != vm::GemvF32 || !d.ptr0 || !d.ptr1 || !d.ptr2 || d.ptr3 ||
            !d.rows || !d.cols || d.cols % 32 || !planes(0, uint64_t(d.rows)*d.cols*(bf16 ? 2 : 4), 0))
            return fail("DSpark logits needs an FP32 or exact-BF16 matrix");
        ds::F32Args a{};
        a.w = d.ptr0; a.x = d.ptr1; a.y = d.ptr2; a.rows = d.rows; a.cols = d.cols;
        a.format = bf16 ? ds::BF16 : !fast ? ds::Serial :
            d.rows <= vm_wgs*2 && d.cols >= 256 ? ds::Workgroup : ds::Wave64;
        uint32_t rpg = a.format == ds::Serial ? 8 : a.format == ds::Workgroup ? 1 : 4;
        a.gemv_groups = (a.rows + rpg - 1)/rpg;
        for (size_t j = 1; j < n; ++j) {
            const auto& q = op(j);
            if (q.opcode != vm::QuantizeF32 || q.ptr0 != a.x || q.cols != a.cols || !q.ptr1 || !q.ptr2)
                return fail("DSpark FFN quantization is not of the router input");
            if (q.flags & vm::Sub4Activation) { a.q4 = q.ptr1; a.sc4 = q.ptr2; }
            else { a.q8 = q.ptr1; a.sc8 = q.ptr2; }
        }
        // V3's vector loads use 32-bit byte offsets. Larger images keep the
        // original 64-bit addressing and the same numerical format.
        const bool v3 = ultra_v3 && fast && uint64_t(a.rows) * a.cols * (bf16 ? 2 : 4) <= UINT32_MAX;
        return emit(v3 ? "vj_dspark_f32_v3" : "vj_dspark_f32", a,
                    a.gemv_groups + ((a.q4 || a.q8) ? (a.cols+255)/256 : 0));
    }
    const auto get_expert = [&](size_t j, ds::ExpertPlane& plane) -> const vm::VjExpertGemvDesc* {
        const auto& e = op(j);
        const auto* ed = expert(e.ptr3);
        if (e.opcode != vm::GemvQ3Dot8 || !e.rows || !e.cols || e.cols % 64 || !ed || !ed->ids || !ed->x_scales ||
            !ed->experts || ed->experts > 128 || !ed->k || ed->k > 3) return nullptr;
        const uint64_t codes = uint64_t(e.rows)*(e.cols/32)*12, ss = uint64_t(e.rows)*(e.cols/64)*4;
        // WeightStreamer::image_experts concatenates the planes, including
        // each slab's four guard words after its codes. Rows within the slab
        // are tight; only the expert base stride includes the guard.
        const uint64_t ws = uploaded ? ed->w_stride : codes + 16;
        if ((ws != codes && ws != codes + 16) || (uploaded && ed->s_stride != ss)) return nullptr;
        const uint64_t scale = planes(j, ws*ed->experts, ss*ed->experts);
        if (!scale) return nullptr;
        plane = {e.ptr0, scale, ws, ss};
        return ed;
    };
    const auto shared_scale = [&](size_t j, uint32_t rows, uint32_t cols) -> uint64_t {
        const auto& e = op(j);
        return e.opcode == vm::GemvQ4Dot8 && e.rows == rows && e.cols == cols
            ? planes(j, uint64_t(rows)*(cols/2), uint64_t(rows)*(cols/16)) : 0;
    };
    if (kind == ds::GateUp) {
        if (n != 6) return fail("DSpark gate/up op count");
        ds::GateUpArgs a{};
        a.inter = d.rows; a.dim = d.cols; a.status = status;
        const auto* g = get_expert(0, a.gate);
        const auto* u = get_expert(1, a.up);
        const auto& rg = op(4); const auto& sh = op(5);
        a.shared_gate = op(2).ptr0; a.shared_gate_s = shared_scale(2, a.inter, a.dim);
        a.shared_up = op(3).ptr0; a.shared_up_s = shared_scale(3, a.inter, a.dim);
        if (!g || !u || g->ids != u->ids || g->x_scales != u->x_scales || g->experts != u->experts || g->k != u->k || op(1).cols != a.dim ||
            op(1).rows != a.inter || a.inter % 64 || !a.shared_gate_s || !a.shared_up_s ||
            ((d.flags | op(1).flags) & vm::ExpertSplitAct) || !d.ptr2 ||
            op(1).ptr2 != d.ptr2 || op(2).ptr2 != d.ptr2 || op(3).ptr2 != d.ptr2 ||
            op(2).ptr3 != g->x_scales || op(3).ptr3 != g->x_scales ||
            rg.opcode != vm::ActMulQ8 || sh.opcode != vm::ActMulQ8 || rg.cols != g->k*a.inter || sh.cols != a.inter ||
            !(rg.flags & sh.flags & vm::Sub4Activation) || rg.flags != sh.flags || rg.eps != sh.eps ||
            (rg.flags & ~(vm::Sub4Activation | vm::SwigluClamp)) || !rg.ptr2 || !rg.ptr3 || !sh.ptr2 || !sh.ptr3)
            return fail("DSpark gate/up needs 128 Q3 and one W4 expert with matching local split and A4 images");
        a.x = d.ptr2; a.xs = g->x_scales; a.ids = g->ids; a.top_k = g->k; a.experts = g->experts;
        a.eq = rg.ptr2; a.es = rg.ptr3; a.sq = sh.ptr2; a.ss = sh.ptr3;
        a.limit = (rg.flags & vm::SwigluClamp) ? rg.eps : 0.f;
        return emit(ultra_v3 ? "vj_dspark_moe_gu_v3" : "vj_dspark_moe_gu", a, (a.inter/32) * (a.top_k+1));
    }
    if (kind == ds::Down) {
        if (n != 4) return fail("DSpark down op count");
        ds::DownArgs a{};
        a.dim = d.rows; a.inter = d.cols; a.status = status;
        const auto* e = get_expert(0, a.down);
        const auto& sh = op(1); const auto& combine = op(2); const auto& add = op(3);
        a.shared_down = sh.ptr0; a.shared_down_s = shared_scale(1, a.dim, a.inter);
        if (!e || !a.shared_down_s || a.dim != dim || !(d.flags & vm::ExpertSplitAct) ||
            combine.opcode != vm::MoeExpertCombine || combine.ptr0 != d.ptr4 || combine.ptr1 || combine.aux0 != e->k ||
            add.opcode != vm::ResidualAddF32 || add.ptr0 != combine.ptr3 || add.ptr1 != sh.ptr4 || add.cols != a.dim ||
            !d.ptr2 || !sh.ptr2 || !sh.ptr3 || !combine.ptr2 || !add.ptr2)
            return fail("DSpark down needs split A4 and FP32 routed combine followed by the shared add");
        a.ids = e->ids; a.weights = combine.ptr2; a.eq = d.ptr2; a.es = e->x_scales;
        a.sq = sh.ptr2; a.ss = sh.ptr3; a.y = add.ptr2; a.top_k = e->k; a.experts = e->experts;
        return emit(ultra_v3 ? "vj_dspark_moe_down_v3" : "vj_dspark_moe_down", a, (a.dim+7)/8);
    }
    return fail("unknown DSpark straight operation");
}
} // namespace vegajet::vmengine::dsparkbind
