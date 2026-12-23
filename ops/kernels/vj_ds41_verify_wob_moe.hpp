// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/vj_ds41_verify_wob_ar_v6.hpp"

namespace vjwmo {
namespace sp = vjds41split;
constexpr unsigned sync_offset = 256, sync_bytes = 512;
inline constexpr const char* names[] = {"vj_ds41_verify_wob_moe_m4", "vj_ds41_verify_wob_moe_m6",
                                        "vj_ds41_verify_wob_moe_m12"};
// Only a single W4A4 projection (including Ultra raw M2/3) and FP32-only collapse.
// Keep the AR prefix (including epoch patch at 120) unchanged.
struct Args {
    sp::ArArgs ar;
    uint64_t w, ws, x, xs;
    uint32_t cols, stride, scale_stride, flags;
    uint64_t fn, scale, base, pre_in, gamma, pre, post, comb, y, sync;
    float hc_eps, norm_eps;
    VJ_FHD vjwar6::Args wob() const {
        return {ar, {w, ws, 0, 0, x, xs, ar.partial, 0, vjds41batch::kDim, 0, cols, vjwar6::kW4A4,
                     flags, ar.M, stride, scale_stride, 4 * vjds41batch::kDim, 0}};
    }
    VJ_FHD sp::HcArgs hc() const {
        return {ar.hc, fn, scale, base, pre_in, gamma, pre, post, comb, y, 0, 0, 0, 0,
                ar.status, ar.scratch, hc_eps, norm_eps, ar.M, 1};
    }
};
static_assert(sizeof(Args) == 264 && offsetof(Args, ar) == 0);
inline Args pack(const vjwar6::Args& f, const sp::CombinedArgs& c) {
    const auto& d = f.d;
    const auto& h = c.hc;
    return {f.ar, d.w_a, d.ws_a, d.x, d.xs, d.cols, d.x_tok_bytes, d.xs_tok_bytes, d.flags,
            h.hc_fn, h.hc_scale, h.hc_base, h.pre_in, h.norm_w, h.pre, h.post, h.comb, h.y,
            c.arrivals + sync_offset, h.hc_eps, h.norm_eps};
}
} // namespace vjwmo
