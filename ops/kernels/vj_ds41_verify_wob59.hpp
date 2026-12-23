// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/vj_ds41_verify_wob_moe.hpp"
#include "ops/kernels/vj_ds41_verify_router_onepass.hpp"
#include "ops/kernels/vj_ds41_fitq_verify.hpp"
namespace vjw59 {
constexpr uint32_t kGroups = 59, kExperts = 384; // expert limit of the merged router
// Everything one MoE entry needs, in one 288 byte packet: distances in units of 4 bytes. The low 32 bits have their own field, bits 32..33 of
// distance k are bit pair k of `high`: +-32 GiB. The engine's arena is up to 31 GiB with a hot tier at one end, 32 bits (+-8 GiB) are not enough.
enum : uint32_t { k_ws, k_bias, k_scale, k_base, k_pre_in, k_pre, k_post, k_comb, k_logits, k_ids, k_weights, k_k_eff, k_groups, k_work, k_sync };
struct RouteArgs {
    vjds41split::ArArgs ar;               // epoch stays at 120; `partial` carries the router weights
    uint64_t w, x, xs, fn, gamma, y, signs, frame;
    int32_t ws, bias;                     // from w; from the router weights
    int32_t scale, base;                  // from fn
    int32_t pre_in, pre, post, comb, logits, ids, weights, k_eff; // from y; k_eff 0 = none
    int32_t groups, work;                 // from frame; work = fitq w4_pack output
    int32_t sync;                         // from ar.scratch
    uint16_t stride, scale_stride;
    uint32_t high;
    uint16_t cols, flags, experts, logits_stride;
    float hc_eps, norm_eps, gate_temp, route_scale;
};
static_assert(sizeof(RouteArgs) == 288 && offsetof(vjds41split::ArArgs, epoch) == 120);
VJ_FHD uint64_t at(uint64_t base, int32_t d, uint32_t high, uint32_t k) {
    const int64_t h = int64_t(int32_t((high >> (2 * k)) << 30) >> 30);
    return base + (uint64_t(h) << 34) + (uint64_t(uint32_t(d)) << 2);
}
#define VJ_W59_AT(a, base, f) vjw59::at(base, (a).f, (a).high, vjw59::k_##f)
inline bool dist(uint64_t base, uint64_t p, int32_t* out, uint32_t* high, uint32_t k) {
    const int64_t d = int64_t(p - base), u = d / 4;
    if ((d & 3) || u >= (int64_t(1) << 33) || u < -(int64_t(1) << 33)) return false;
    *out = int32_t(uint32_t(uint64_t(u)));
    *high |= uint32_t(uint64_t(u) >> 32 & 3) << (2 * k);
    return true;
}
VJ_FHD vjwmo::Args wob(const RouteArgs& a) {
    vjwmo::Args r{};
    r.ar = a.ar; r.w = a.w; r.ws = VJ_W59_AT(a, a.w, ws); r.x = a.x; r.xs = a.xs; r.cols = a.cols; r.stride = a.stride; r.scale_stride = a.scale_stride; r.flags = a.flags;
    r.fn = a.fn; r.scale = VJ_W59_AT(a, a.fn, scale); r.base = VJ_W59_AT(a, a.fn, base); r.pre_in = VJ_W59_AT(a, a.y, pre_in); r.gamma = a.gamma;
    r.pre = VJ_W59_AT(a, a.y, pre); r.post = VJ_W59_AT(a, a.y, post); r.comb = VJ_W59_AT(a, a.y, comb); r.y = a.y; r.sync = VJ_W59_AT(a, a.ar.scratch, sync);
    r.hc_eps = a.hc_eps; r.norm_eps = a.norm_eps;
    return r;
}
// frame: act_bridge output [M][5136]; groups: Group table; work: w4_pack output.
inline bool pack(const vjwmo::Args& h, const vjds41verifyonepass::Args& r, uint64_t signs, uint64_t frame, uint64_t groups, uint64_t work, RouteArgs* out) {
    RouteArgs a{};
    uint32_t high = 0; a.ar = h.ar; a.ar.partial = r.w; a.w = h.w; a.x = h.x; a.xs = h.xs; a.fn = h.fn; a.gamma = h.gamma; a.y = h.y; a.signs = signs; a.frame = frame;
    if (h.ar.write_out || r.x != h.y || r.M != h.ar.M || r.dim != 5120 || r.slot_stride != 6 || r.n_experts < 6 || r.n_experts > kExperts || r.logits_stride < r.n_experts ||
        r.logits_stride > 65535 || h.cols > 4096 || h.flags > 65535 || h.stride > 65535 || h.scale_stride > 65535 || !frame || !groups || !work ||
        !dist(h.w, h.ws, &a.ws, &high, k_ws) || !dist(r.w, r.bias, &a.bias, &high, k_bias) || !dist(h.fn, h.scale, &a.scale, &high, k_scale) || !dist(h.fn, h.base, &a.base, &high, k_base) || !dist(h.y, h.pre_in, &a.pre_in, &high, k_pre_in) || !dist(h.y, h.pre, &a.pre, &high, k_pre) ||
        !dist(h.y, h.post, &a.post, &high, k_post) || !dist(h.y, h.comb, &a.comb, &high, k_comb) || !dist(h.y, r.logits, &a.logits, &high, k_logits) || !dist(h.y, r.ids, &a.ids, &high, k_ids) ||
        !dist(h.y, r.weights, &a.weights, &high, k_weights) || (r.k_eff && !dist(h.y, r.k_eff, &a.k_eff, &high, k_k_eff)) || !dist(frame, groups, &a.groups, &high, k_groups) || !dist(frame, work, &a.work, &high, k_work) ||
        !dist(h.ar.scratch, h.sync, &a.sync, &high, k_sync)) return false;
    a.stride = uint16_t(h.stride); a.scale_stride = uint16_t(h.scale_stride); a.cols = uint16_t(h.cols); a.flags = uint16_t(h.flags); a.experts = uint16_t(r.n_experts);
    a.logits_stride = uint16_t(r.logits_stride); a.hc_eps = h.hc_eps; a.norm_eps = h.norm_eps; a.gate_temp = r.gate_temp; a.route_scale = r.route_scale;
    a.high = high;
    *out = a;
    return true;
}
} // namespace vjw59
