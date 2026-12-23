// SPDX-License-Identifier: AGPL-3.0-only
// Kernarg packing of the bailingmoe3 standalone dispatches; contract in core/vm_ling_dispatch.hpp.
#include "core/vm_ling_dispatch.hpp"

#include "core/vm_activation_layout.hpp"
#include "core/vm_layer_program.hpp"
#include "core/vm_lower_hy4.hpp"
#include "ops/kernels/vj_ling_abi.hpp"
#include "ops/kernels/vj_ling_straight_abi.hpp"
#include "ops/kernels/vj_ling_verify_abi.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <set>
#include <utility>

namespace vegajet::vmling {
namespace {

bool no(std::string* why, const std::string& w) {
    if (why) *why = w;
    return false;
}

template <class T>
void put(Dispatch* d, const T& a) {
    d->kernarg_bytes = static_cast<uint32_t>(sizeof(T));
    d->args.resize(sizeof(T));
    std::memcpy(d->args.data(), &a, sizeof(T));
}

std::string two(uint32_t t) { return (t < 10 ? "0" : "") + std::to_string(t); }

// Opt-in Ling dense W4 (4.5 bpw VJ_Q4_DOT8 XOR-8): default OFF, so the lossless Q8 path (vj_ling_straight.hsaco,
// *_q8 symbols) is byte-for-byte untouched. VEGAJET_DENSE_W4=1 selects the W4 twins in vj_ling_dense_w4.hsaco: the
// weight uploader/universal_support settle dense Q8_0 projections as VJ_Q4_DOT8 (routers stay BF16/FP32, routed
// K-quant experts stay VJ_IQ_PACKED) and these kernels decode the 4-bit nibble planes with the XOR-8 identity.
// The opt-in fusions have twins as well: vj_ling_kda_recur_post_w4 / vj_ling_kda_full_w4 (same object) and
// vj_ling_ffn_post_kq_w4_<type> (vj_ling_ffn_post_kq_w4.hsaco).
bool dense_w4_on() {
    const char* e = std::getenv("VEGAJET_DENSE_W4");
    return e && std::strcmp(e, "1") == 0;
}

// The routed down projection folded into the FFN tail (vj_ling_ffn_post_kq_*). Opt-in: the dispatch needs
// vj_ling_ffn_post_kq.hsaco (vj_ling_ffn_post_kq_w4.hsaco under VEGAJET_DENSE_W4=1) and the five-op LingFfnPost
// binding in core/vm_engine.cpp.
bool fuse_down_on() {
    const char* e = std::getenv("VJ_LING_FUSE_DOWN");
    return e && std::strcmp(e, "1") == 0;
}

// The routed gate / up / SwiGLU launch folded into vj_ling_ffn_pre_q8 (vj_ling_ffn_pre_gu_*). Opt-in: the dispatch needs
// vj_ling_ffn_pre_gu.hsaco and the per-token hand-off epoch of core/vm_engine.cpp. Q8 dense planes, or the vj_ling_ffn_pre_gu_w4_*
// twins when VEGAJET_DENSE_W4=1 (shared-expert gate / up as VJ_Q4_DOT8; routed K-quant experts unchanged).
bool fuse_ffn_pre_gu_on() {
    const char* e = std::getenv("VJ_LING_FUSE_FFN_PRE_GU");
    return e && std::strcmp(e, "1") == 0;
}

// gate / up pairs and down types with a vj_ling_kq_moe.hip entry point
bool gu_variant(uint32_t g, uint32_t u) {
    return (g == 12 && (u == 12 || u == 14)) || (g == 14 && (u == 12 || u == 14)) || (g == 8 && u == 8) ||
           (g == 2 && u == 2);
}
bool down_variant(uint32_t t) { return t == 12 || t == 13 || t == 14 || t == 8 || t == 2; }

// Validate one routed gate / up side and fill the device geometry (row bytes, per-expert plane-0 stride, and
// gate_row0 / up_row0: 0 for in-place GGUF blocks, kMoeW4Marker | total experts for a native VJ_Q4_DOT8 image).
bool gu_side_geom(uint32_t type, bool dot8, uint64_t k, uint32_t rows, uint32_t experts, uint64_t image,
                  const char* who, const char* side, uint32_t* row_bytes, uint64_t* expert_stride,
                  uint32_t* row0, std::string* why) {
    if (dot8) {
        if (type != 12u)
            return no(why, std::string(who) + ": " + side + " requests a VJ_Q4_DOT8 image from type " +
                               std::to_string(type) + " (only Q4_K / 12 is repacked)");
        if (!experts || k % 32u || image % experts)
            return no(why, std::string(who) + ": the " + side + " VJ_Q4_DOT8 image geometry is invalid");
        const uint64_t per = uint64_t(rows) * (k / 2u + (k / 32u) * 2u);
        if (image / experts != per)
            return no(why, std::string(who) + ": the " + side +
                               " VJ_Q4_DOT8 image is not [expert][rows][cols/2 + FP16 scales]");
        *row_bytes = static_cast<uint32_t>(k / 2u);
        *expert_stride = uint64_t(rows) * (k / 2u);
        *row0 = vjling::kMoeW4Marker | experts;
        return true;
    }
    const uint64_t rb = kq_row_bytes(type, k);
    if (!rb || !experts || image % experts)
        return no(why, std::string(who) + ": the " + side + " expert image has no row size");
    const uint64_t es = image / experts;
    if (es < rb * rows)
        return no(why, std::string(who) + ": the " + side + " expert image is not [expert][rows][row bytes]");
    *row_bytes = static_cast<uint32_t>(rb);
    *expert_stride = es;
    *row0 = 0;
    return true;
}

}  // namespace

uint64_t kq_row_bytes(uint32_t type, uint64_t cols) {
    switch (type) {
        case 12: return cols % 256 ? 0 : cols / 256 * 144;  // Q4_K
        case 13: return cols % 256 ? 0 : cols / 256 * 176;  // Q5_K
        case 14: return cols % 256 ? 0 : cols / 256 * 210;  // Q6_K
        case 8: return cols % 32 ? 0 : cols / 32 * 34;      // Q8_0
        case 2: return cols % 32 ? 0 : cols / 32 * 18;      // Q4_0
        default: return 0;
    }
}

bool pack_kda(const KdaIn& in, Dispatch* out, std::string* why) {
    using vjling::kKdaHeadDim;
    if (!in.heads) return no(why, "KDA: no heads on this rank");
    if (!in.T) return no(why, "KDA: a chunk of zero tokens");
    if (!in.n_snap || in.n_snap > in.T) return no(why, "KDA: n_snap must be 1..T (one slot per snapped token)");
    const uint64_t ch = uint64_t(in.heads) * kKdaHeadDim;
    const uint64_t vec = ch * 4;
    if (in.q_bytes < vec || in.k_bytes < vec || in.v_bytes < vec || in.f_bytes < vec || in.g_bytes < vec ||
        in.beta_bytes < uint64_t(in.heads) * 4 || in.out_bytes < vec * in.T)
        return no(why, "KDA: a projection / output value is narrower than " + std::to_string(in.T) + " row(s) of " +
                           std::to_string(in.heads) + " heads");
    if (in.conv_bytes < 3 * ch * 3 * 4 || in.state_bytes < uint64_t(in.heads) * kKdaHeadDim * kKdaHeadDim * 4)
        return no(why, "KDA: conv ring / state narrower than this rank's heads");
    // The kernel writes conv_out / state_out at slot * slot_stride for slot < min(T, n_snap): overlapping slots would
    // silently alias two post-token states, which is exactly what the rollback of a verify batch reads back.
    const uint64_t conv_slot = ch * 9, state_slot = uint64_t(in.heads) * kKdaHeadDim * kKdaHeadDim;
    if (in.T > 1 || in.n_snap > 1) {
        if (uint64_t(in.conv_slot_stride) < conv_slot)
            return no(why, "KDA: a chunk with snapshots needs conv_slot_stride >= 9 * heads * 128 floats");
        if (uint64_t(in.state_slot_stride) < state_slot)
            return no(why, "KDA: a chunk with snapshots needs state_slot_stride >= heads * 128 * 128 floats");
    }
    const uint64_t ptrs[] = {in.q, in.k, in.v, in.f, in.g, in.beta, in.conv_wq, in.conv_wk, in.conv_wv,
                             in.conv, in.state, in.dt_bias, in.ssm_a, in.norm_w, in.out};
    for (uint64_t p : ptrs)
        if (!p || (p & 3)) return no(why, "KDA: an unbound or misaligned operand");
    if ((in.conv_wq | in.conv_wk | in.conv_wv) & 15) return no(why, "KDA: conv taps are read as float4 (16 B aligned)");
    if (in.state & 15) return no(why, "KDA: the state is read as float4 (16 B aligned)");
    const uint64_t base = std::min({in.q, in.k, in.v, in.f, in.g, in.beta});
    const auto off = [&](uint64_t p) { return static_cast<uint32_t>((p - base) / 4); };
    const uint64_t top = std::max({in.q + in.q_bytes, in.k + in.k_bytes, in.v + in.v_bytes, in.f + in.f_bytes,
                                   in.g + in.g_bytes, in.beta + in.beta_bytes});
    if ((top - base) / 4 > 0xffffffffull) return no(why, "KDA: projection span exceeds 32-bit offsets");
    vjling::KdaArgs a{};
    a.proj = reinterpret_cast<const float*>(base);
    a.conv_wq = reinterpret_cast<const float*>(in.conv_wq);
    a.conv_wk = reinterpret_cast<const float*>(in.conv_wk);
    a.conv_wv = reinterpret_cast<const float*>(in.conv_wv);
    a.conv_in = reinterpret_cast<const float*>(in.conv);
    a.conv_out = reinterpret_cast<float*>(in.conv);  // slot 0 aliases the input (one work-item per element)
    a.dt_bias = reinterpret_cast<const float*>(in.dt_bias);
    a.ssm_a = reinterpret_cast<const float*>(in.ssm_a);
    a.norm_w = reinterpret_cast<const float*>(in.norm_w);
    a.state_in = reinterpret_cast<const float*>(in.state);
    a.state_out = reinterpret_cast<float*>(in.state);
    a.out = reinterpret_cast<float*>(in.out);
    a.T = in.T;
    a.proj_stride = in.proj_row_stride ? in.proj_row_stride : static_cast<uint32_t>((top - base) / 4);
    a.off_q = off(in.q);
    a.off_k = off(in.k);
    a.off_v = off(in.v);
    a.off_f = off(in.f);
    a.off_g = off(in.g);
    a.off_beta = off(in.beta);
    a.out_stride = in.out_row_stride ? in.out_row_stride : static_cast<uint32_t>(ch);
    a.n_snap = in.n_snap;
    a.conv_slot_stride = in.conv_slot_stride;
    a.state_slot_stride = in.state_slot_stride;
    a.gate_lower_bound = in.gate_lower_bound;
    a.eps = in.eps;
    out->symbol = "vj_kda_recur_chunk_kernel";
    out->object = "vj_vm_kda.hsaco";
    out->wg_x = vjling::kKdaThreads;
    out->grid_x = in.heads * vjling::kKdaThreads;
    out->grid_y = 1;
    put(out, a);
    return true;
}

bool pack_router(const RouterIn& in, Dispatch* out, std::string* why) {
    using namespace vjling;
    if (!in.sigmoid) return no(why, "grouped router: only sigmoid gating has a kernel");
    if (in.n_experts != kRouterExperts || in.groups != kRouterGroups || in.groups_used != kRouterGroupUsed ||
        in.top_k != kRouterTopK)
        return no(why, "grouped router: vj_ling_group_router_top8_kernel is built for 512 experts, 8 groups, 4 kept, "
                       "top-8 (got " + std::to_string(in.n_experts) + "/" + std::to_string(in.groups) + "/" +
                       std::to_string(in.groups_used) + "/" + std::to_string(in.top_k) + ")");
    if (!in.M || !in.logits || !in.ids || !in.weights) return no(why, "grouped router: an unbound operand");
    if (in.logits_bytes < uint64_t(in.M) * in.n_experts * 4 || in.ids_bytes < uint64_t(in.M) * in.top_k * 4 ||
        in.weights_bytes < uint64_t(in.M) * in.top_k * 4)
        return no(why, "grouped router: logits / ids / weights values are too small");
    RouterArgs a{};
    a.logits = reinterpret_cast<const float*>(in.logits);
    a.bias = reinterpret_cast<const float*>(in.bias);
    a.ids = reinterpret_cast<int32_t*>(in.ids);
    a.weights = reinterpret_cast<float*>(in.weights);
    a.logit_stride = in.n_experts;
    a.norm_w = in.norm_w ? 1u : 0u;
    a.w_scale = in.scale;
    out->symbol = "vj_ling_group_router_top8_kernel";
    out->object = "vj_vm_group_router.hsaco";
    out->wg_x = kRouterThreads;
    out->grid_x = in.M * kRouterThreads;
    out->grid_y = 1;
    put(out, a);
    return true;
}

bool pack_kq_gu(const KqGuIn& in, Dispatch* out, std::string* why) {
    if (in.gate_dot8 || in.up_dot8)
        return no(why, "vj_ling_kq_gu: VJ_Q4_DOT8 routed experts need the fused gu_q8 kernel (VJ_LING_KQ_FUSED != 0)");
    if (!gu_variant(in.gate_type, in.up_type))
        return no(why, "vj_ling_kq_gu has no variant for gate type " + std::to_string(in.gate_type) + " / up type " +
                           std::to_string(in.up_type));
    if (in.k != 2560) return no(why, "vj_ling_kq_gu is unrolled for 2560 input columns (got " + std::to_string(in.k) + ")");
    if (!in.rows || in.rows % 8 || !in.experts || !in.top_k)
        return no(why, "vj_ling_kq_gu: local rows must be a non-zero multiple of 8 (got " + std::to_string(in.rows) + ")");
    uint32_t gb = 0, ub = 0, gr0 = 0, ur0 = 0;
    uint64_t gs = 0, us = 0;
    if (!gu_side_geom(in.gate_type, in.gate_dot8, in.k, in.rows, in.experts, in.gate_image, "vj_ling_kq_gu",
                      "gate", &gb, &gs, &gr0, why) ||
        !gu_side_geom(in.up_type, in.up_dot8, in.k, in.rows, in.experts, in.up_image, "vj_ling_kq_gu",
                      "up", &ub, &us, &ur0, why)) return false;
    if (in.mid_bytes < uint64_t(in.top_k) * in.rows * 4 || in.xq_bytes < in.k || in.xd_bytes < in.k / 32 * 4 ||
        in.ids_bytes < uint64_t(in.top_k) * 4)
        return no(why, "vj_ling_kq_gu: an activation / mid / ids value is too small");
    if (!in.gate || !in.up || !in.ids || !in.xq || !in.xd || !in.mid) return no(why, "vj_ling_kq_gu: an unbound operand");
    vjling::VjLingKqGuArgs a{};
    a.gate = reinterpret_cast<const void*>(in.gate);
    a.up = reinterpret_cast<const void*>(in.up);
    a.ids = reinterpret_cast<const int32_t*>(in.ids);
    a.xq = reinterpret_cast<const int8_t*>(in.xq);
    a.xd = reinterpret_cast<const float*>(in.xd);
    a.mid = reinterpret_cast<float*>(in.mid);
    a.k = in.k;
    a.rows = in.rows;
    a.gate_row_bytes = gb;
    a.up_row_bytes = ub;
    a.gate_expert_stride = gs;
    a.up_expert_stride = us;
    a.clamp = in.clamp;
    a.nslots = in.top_k;
    a.gate_row0 = gr0;
    a.up_row0 = ur0;
    a.mid_stride = in.rows;
    out->symbol = "vj_ling_kq_gu_" + two(in.gate_type) + two(in.up_type);
    out->object = "vj_ling_kq_moe.hsaco";
    out->wg_x = 64;
    out->grid_x = in.rows / 8 * 64;
    out->grid_y = in.top_k;
    put(out, a);
    return true;
}

bool pack_kq_gu_q8(const KqGuQ8In& in, Dispatch* out, std::string* why) {
    if (!gu_variant(in.gate_type, in.up_type))
        return no(why, "vj_ling_kq_gu_q8 has no variant for gate type " + std::to_string(in.gate_type) + " / up type " +
                           std::to_string(in.up_type));
    if (in.k != 2560)
        return no(why, "vj_ling_kq_gu_q8 is unrolled for 2560 input columns (got " + std::to_string(in.k) + ")");
    if (!in.rows || in.rows % 32 || !in.experts || !in.top_k)
        return no(why, "vj_ling_kq_gu_q8: local rows must be a non-zero multiple of 32 (one int8 scale group per "
                       "work-group; got " + std::to_string(in.rows) + ")");
    uint32_t gb = 0, ub = 0, gr0 = 0, ur0 = 0;
    uint64_t gs = 0, us = 0;
    if (!gu_side_geom(in.gate_type, in.gate_dot8, in.k, in.rows, in.experts, in.gate_image, "vj_ling_kq_gu_q8",
                      "gate", &gb, &gs, &gr0, why) ||
        !gu_side_geom(in.up_type, in.up_dot8, in.k, in.rows, in.experts, in.up_image, "vj_ling_kq_gu_q8",
                      "up", &ub, &us, &ur0, why)) return false;
    if (in.q8_bytes < uint64_t(in.top_k) * in.rows || in.d_bytes < uint64_t(in.top_k) * (in.rows / 32) * 4 ||
        in.xq_bytes < in.k || in.xd_bytes < in.k / 32 * 4 || in.ids_bytes < uint64_t(in.top_k) * 4)
        return no(why, "vj_ling_kq_gu_q8: an activation / eq / es / ids value is too small");
    if (!in.gate || !in.up || !in.ids || !in.xq || !in.xd || !in.q8 || !in.d)
        return no(why, "vj_ling_kq_gu_q8: an unbound operand");
    vjling::VjLingKqGuQ8Args a{};
    a.gate = reinterpret_cast<const void*>(in.gate);
    a.up = reinterpret_cast<const void*>(in.up);
    a.ids = reinterpret_cast<const int32_t*>(in.ids);
    a.xq = reinterpret_cast<const int8_t*>(in.xq);
    a.xd = reinterpret_cast<const float*>(in.xd);
    a.out_q8 = reinterpret_cast<int8_t*>(in.q8);
    a.out_d = reinterpret_cast<float*>(in.d);
    a.k = in.k;
    a.rows = in.rows;
    a.gate_row_bytes = gb;
    a.up_row_bytes = ub;
    a.gate_expert_stride = gs;
    a.up_expert_stride = us;
    a.clamp = in.clamp;
    a.nslots = in.top_k;
    a.gate_row0 = gr0;
    a.up_row0 = ur0;
    a.q8_stride = in.rows;       // == vj_ling_kq_down_*'s mid_stride (k)
    a.d_stride = in.rows / 32;   // == its mid_d_stride (k / 32)
    out->symbol = "vj_ling_kq_gu_q8_" + two(in.gate_type) + two(in.up_type);
    out->object = "vj_ling_kq_moe.hsaco";
    out->wg_x = 256;
    out->grid_x = in.rows / 32 * 256;
    out->grid_y = in.top_k;
    put(out, a);
    return true;
}

bool pack_kq_requant(const KqRequantIn& in, Dispatch* out, std::string* why) {
    if (!in.rows || in.rows % 32 || in.rows / 32 > 64 || !in.top_k)
        return no(why, "vj_ling_kq_requant: rows must be a multiple of 32, at most 2048 (got " + std::to_string(in.rows) + ")");
    if (in.mid_bytes < uint64_t(in.top_k) * in.rows * 4 || in.q8_bytes < uint64_t(in.top_k) * in.rows ||
        in.d_bytes < uint64_t(in.top_k) * (in.rows / 32) * 4)
        return no(why, "vj_ling_kq_requant: mid / q8 / scale values are too small");
    if (!in.mid || !in.q8 || !in.d) return no(why, "vj_ling_kq_requant: an unbound operand");
    vjling::VjLingKqRequantArgs a{};
    a.mid = reinterpret_cast<const float*>(in.mid);
    a.out_q8 = reinterpret_cast<int8_t*>(in.q8);
    a.out_d = reinterpret_cast<float*>(in.d);
    a.group = 32;
    a.nslots = in.top_k;
    a.rows = in.rows;
    a.stride = in.rows;
    out->symbol = "vj_ling_kq_requant";
    out->object = "vj_ling_kq_moe.hsaco";
    out->wg_x = 64;
    out->grid_x = 64;
    out->grid_y = in.top_k;
    put(out, a);
    return true;
}

bool pack_kq_down(const KqDownIn& in, Dispatch* out, std::string* why) {
    if (!down_variant(in.type)) return no(why, "vj_ling_kq_down has no variant for type " + std::to_string(in.type));
    if (in.dot8 && (in.type != 12u || (in.w & 15)))
        return no(why, "vj_ling_kq_down: a VJ_Q4_DOT8 routed down image needs Q4_K (12) and a 16 B aligned plane");
    const bool kq = !in.dot8 && (in.type == 12 || in.type == 13 || in.type == 14);
    if (!in.k || in.k % (kq ? 256 : 32) || !in.d_model || in.d_model % 32 || !in.experts || !in.top_k)
        return no(why, "vj_ling_kq_down: K slice " + std::to_string(in.k) + " is not whole blocks, or d_model " +
                           std::to_string(in.d_model) + " is not a multiple of 32");
    uint64_t rb = 0, es = 0;
    if (in.dot8) {
        const uint64_t per = uint64_t(in.d_model) * (in.k / 2u + (in.k / 32u) * 2u);
        if (in.image % in.experts || in.image / in.experts != per)
            return no(why, "vj_ling_kq_down: the VJ_Q4_DOT8 expert image is not [expert][d_model rows][K/2 + scales]");
        rb = in.k / 2u;
        es = uint64_t(in.d_model) * (in.k / 2u);  // plane-0 bytes per expert; plane 1 stride is es / 8
    } else {
        rb = kq_row_bytes(in.type, in.k);
        es = in.experts ? in.image / in.experts : 0;
        if (!rb || in.image % in.experts || es < rb * in.d_model)
            return no(why, "vj_ling_kq_down: the expert image is not [expert][d_model rows][K slice bytes]");
    }
    if (in.q8_bytes < uint64_t(in.top_k) * in.k || in.d_bytes < uint64_t(in.top_k) * (in.k / 32) * 4 ||
        in.out_bytes < uint64_t(in.top_k) * in.d_model * 4 || in.ids_bytes < uint64_t(in.top_k) * 4)
        return no(why, "vj_ling_kq_down: mid / out / ids values are too small");
    if (!in.w || !in.ids || !in.q8 || !in.d || !in.out) return no(why, "vj_ling_kq_down: an unbound operand");
    vjling::VjLingKqDownArgs a{};
    a.w = reinterpret_cast<const void*>(in.w);
    a.ids = reinterpret_cast<const int32_t*>(in.ids);
    a.mid_q8 = reinterpret_cast<const int8_t*>(in.q8);
    a.mid_d = reinterpret_cast<const float*>(in.d);
    a.out = reinterpret_cast<float*>(in.out);
    a.d_model = in.d_model;
    a.k = in.k;
    a.row_bytes_full = static_cast<uint32_t>(rb);
    a.k_off_bytes = 0;  // the image holds only this rank's K slice of every row
    a.expert_stride = es;
    a.nslots = in.top_k;
    a.mid_stride = in.k;
    a.mid_d_stride = in.k / 32;
    a.pad0 = in.dot8 ? (vjling::kMoeW4Marker | in.experts) : 0u;
    out->symbol = "vj_ling_kq_down_" + two(in.type);
    out->object = "vj_ling_kq_moe.hsaco";
    out->wg_x = 256;
    out->grid_x = in.d_model / 32 * 256;
    out->grid_y = in.top_k;
    put(out, a);
    return true;
}

// =============================================================================================================
// Straight-line dense-projection phases (ops/kernels/vj_ling_straight.hip). Contract in core/vm_ling_dispatch.hpp.
// =============================================================================================================

bool pack_kda_pre(const KdaPreIn& in, Dispatch* out, std::string* why) {
    namespace st = vjling::straight;
    if (!in.delta || !in.hidden || !in.hout) return no(why, "kda_pre: the residual fold needs delta, hidden and hout");
    if (in.hout == in.hidden || in.hout == in.delta) return no(why, "kda_pre: hout must not alias hidden or delta");
    if (!in.d || in.d > st::kMaxD || in.d % 32u) return no(why, "kda_pre: d must be a multiple of 32 up to 2560 (got " +
                                                                  std::to_string(in.d) + ")");
    uint32_t rows5 = 0;
    const uint64_t ptrs[] = {in.hidden, in.delta, in.hout, in.gate};
    for (uint64_t p : ptrs)
        if (p && (p & 3)) return no(why, "kda_pre: a misaligned operand");
    for (uint32_t m = 0; m < st::kProjCount; ++m) {
        if (!in.w[m] || !in.ws[m] || !in.y[m]) return no(why, "kda_pre: projection " + std::to_string(m) + " is unbound");
        if (!in.rows[m]) return no(why, "kda_pre: projection " + std::to_string(m) + " has no rows on this rank");
        if (in.y_bytes[m] < uint64_t(in.rows[m]) * 4u)
            return no(why, "kda_pre: projection " + std::to_string(m) + " output is narrower than its rows");
        if ((in.w[m] & 15) || (in.y[m] & 3) || (in.ws[m] & 1))
            return no(why, "kda_pre: a projection plane is misaligned (weights 16 B, scales 2 B, output 4 B)");
        rows5 = std::max(rows5, in.rows[m]);
    }
    st::KdaPreArgs a{};
    a.hidden = reinterpret_cast<const float*>(in.hidden);
    a.delta = reinterpret_cast<const float*>(in.delta);
    a.hout = reinterpret_cast<float*>(in.hout);
    a.norm_w = reinterpret_cast<const float*>(in.gate);  // 0 = the loader absorbed the gamma into the six planes
    for (uint32_t m = 0; m < st::kProjCount; ++m) {
        a.wq[m] = reinterpret_cast<const int8_t*>(in.w[m]);
        a.ws[m] = reinterpret_cast<const uint16_t*>(in.ws[m]);
        a.y[m] = reinterpret_cast<float*>(in.y[m]);
        a.rows[m] = in.rows[m];
    }
    a.d = in.d;
    a.eps = in.eps;
    const bool w4 = dense_w4_on();
    out->symbol = w4 ? "vj_ling_kda_pre_w4" : "vj_ling_kda_pre_q8";
    out->object = w4 ? "vj_ling_dense_w4.hsaco" : "vj_ling_straight.hsaco";
    out->wg_x = st::kThreads;
    out->grid_x = st::kda_pre_grid(rows5) * st::kThreads;  // work-items: 8 rows per work-group
    out->grid_y = 1;
    put(out, a);
    return true;
}

bool pack_kda_post(const KdaPostIn& in, Dispatch* out, std::string* why) {
    namespace st = vjling::straight;
    if (!in.y || !in.w || !in.ws || !in.partial || !in.hidden || !in.ar) return no(why, "kda_post: an unbound operand");
    if (!in.rows || !in.k || (in.k & 31u) || in.k > st::kMaxInner)
        return no(why, "kda_post: k must be this rank's d_inner, a multiple of 32 up to 1536 (got " +
                           std::to_string(in.k) + ")");
    if (in.partial == in.hidden) return no(why, "kda_post: partial must not alias the residual");
    if (in.y_bytes < uint64_t(in.k) * 4u || in.partial_bytes < uint64_t(in.rows) * 4u ||
        in.hidden_bytes < uint64_t(in.rows) * 4u)
        return no(why, "kda_post: an activation value is narrower than k / rows (y " + std::to_string(in.y_bytes) +
                           " B, partial " + std::to_string(in.partial_bytes) + " B, residual " +
                           std::to_string(in.hidden_bytes) + " B for k " + std::to_string(in.k) + ", rows " +
                           std::to_string(in.rows) + ")");
    if ((in.partial & 3) || (in.hidden & 3) || (in.y & 3) || (in.w & 15) || (in.ws & 1))
        return no(why, "kda_post: a misaligned operand");
    // One work-group per AllReduce tile, and the tile is exactly the row block that work-group computes. The
    // descriptor keeps the engine's peers / rx / flag / epoch and only re-picks the tile width, so the flag array
    // stays within its 64 slots and every tile is 8-row aligned (selectable FP16 wire).
    vegajet::vmar::ArTileDesc d = *in.ar;
    const uint32_t cus = in.cus ? in.cus : 60u;
    d.tile_rows = st::kda_post_tile_rows(in.rows, cus);
    d.rows = in.rows;
    d.partial = in.partial;
    d.out = in.partial;  // reduced in place, like the VM's ArTile on $x
    if (!d.tile_rows) return no(why, "kda_post: no AllReduce tile fits " + std::to_string(in.rows) + " rows");
    const uint32_t tiles = st::kda_post_grid(in.rows, d.tile_rows);
    if (tiles > 64u) return no(why, "kda_post: " + std::to_string(tiles) + " AllReduce tiles exceed the 64-slot flags");
    st::KdaPostArgs a{};
    a.y = reinterpret_cast<const float*>(in.y);
    a.w = reinterpret_cast<const int8_t*>(in.w);
    a.ws = reinterpret_cast<const uint16_t*>(in.ws);
    a.partial = reinterpret_cast<float*>(in.partial);
    a.hidden = reinterpret_cast<float*>(in.hidden);
    a.status = reinterpret_cast<uint32_t*>(in.status);
    a.ar = d;
    a.k = in.k;
    a.rows = in.rows;
    *in.ar = d;  // the engine uploads this slot and mirrors its epoch word into the by-value copy
    const bool w4 = dense_w4_on();
    out->symbol = w4 ? "vj_ling_kda_post_w4" : "vj_ling_kda_post_q8";
    out->object = w4 ? "vj_ling_dense_w4.hsaco" : "vj_ling_straight.hsaco";
    out->wg_x = st::kThreads;
    out->grid_x = tiles * st::kThreads;
    out->grid_y = 1;
    put(out, a);
    return true;
}

uint32_t kda_recur_post_epoch_offset() {
    namespace st = vjling::straight;
    return static_cast<uint32_t>(offsetof(st::KdaRecurPostArgs, post) + offsetof(st::KdaPostArgs, ar) +
                                 offsetof(vegajet::vmar::ArTileDesc, epoch));
}

bool pack_kda_recur_post(const KdaRecurPostIn& in, Dispatch* out, std::string* why) {
    namespace st = vjling::straight;
    if (in.r.T != 1 || in.r.n_snap != 1) return no(why, "kda_recur_post: one token per launch (T = n_snap = 1)");
    if (!in.r.heads || in.r.heads > st::kMaxRecurHeads)
        return no(why, "kda_recur_post: 1.." + std::to_string(st::kMaxRecurHeads) + " heads per rank (got " +
                           std::to_string(in.r.heads) + ")");
    const uint32_t k = in.r.heads * vjling::kKdaHeadDim, n_prod = in.r.heads * st::kRecurWgsPerHead;
    if (in.p.k != k) return no(why, "kda_recur_post: attn_output is " + std::to_string(in.p.k) +
                                        " columns wide, the recurrence writes " + std::to_string(k));
    if (in.r.out != in.p.y) return no(why, "kda_recur_post: the post phase does not read the recurrence output");
    if (in.r.out & 15) return no(why, "kda_recur_post: o is read in 16 B groups");
    if (!in.sync || (in.sync & 3) || in.sync_bytes < uint64_t(n_prod) * 4u)
        return no(why, "kda_recur_post: the producer flags need " + std::to_string(n_prod) + " aligned u32");
    // Other work-groups still read the projections while o / partial / the residual / the flags are written.
    const uint64_t vec = uint64_t(k) * 4u, row = uint64_t(in.p.rows) * 4u;
    const std::pair<uint64_t, uint64_t> rd[] = {{in.r.q, vec}, {in.r.k, vec}, {in.r.v, vec}, {in.r.f, vec},
                                                {in.r.g, vec}, {in.r.beta, uint64_t(in.r.heads) * 4u}};
    const std::pair<uint64_t, uint64_t> wr[] = {{in.r.out, vec}, {in.p.partial, row}, {in.p.hidden, row},
                                                {in.sync, uint64_t(n_prod) * 4u}};
    const auto hit = [](const std::pair<uint64_t, uint64_t>& x, const std::pair<uint64_t, uint64_t>& y) {
        return x.first < y.first + y.second && y.first < x.first + x.second;
    };
    for (size_t i = 0; i < std::size(wr); ++i) {
        for (const auto& r : rd)
            if (hit(wr[i], r)) return no(why, "kda_recur_post: a written operand shares bytes with a projection");
        for (size_t j = i + 1; j < std::size(wr); ++j)
            if (hit(wr[i], wr[j])) return no(why, "kda_recur_post: two written operands share bytes");
    }
    Dispatch r, p;
    if (!pack_kda(in.r, &r, why) || !pack_kda_post(in.p, &p, why)) return false;
    st::KdaRecurPostArgs a{};
    std::memcpy(&a.r, r.args.data(), sizeof a.r);
    std::memcpy(&a.post, p.args.data(), sizeof a.post);
    a.sync = reinterpret_cast<uint32_t*>(in.sync);
    a.n_prod = n_prod;
    const uint32_t tiles = p.grid_x / p.wg_x;
    a.shift_wg0 = st::kda_recur_shift_wg0(n_prod, tiles);
    const bool w4 = dense_w4_on();
    out->symbol = w4 ? "vj_ling_kda_recur_post_w4" : "vj_ling_kda_recur_post_q8";
    out->object = w4 ? "vj_ling_dense_w4.hsaco" : "vj_ling_straight.hsaco";
    out->wg_x = st::kThreads;
    out->grid_x = st::kda_recur_post_grid(in.r.heads, tiles) * st::kThreads;
    out->grid_y = 1;
    put(out, a);
    return true;
}

uint32_t kda_full_epoch_offset() {
    return static_cast<uint32_t>(offsetof(vjling::straight::KdaFullArgs, rp)) + kda_recur_post_epoch_offset();
}

bool pack_kda_full(const KdaFullIn& in, Dispatch* out, std::string* why) {
    namespace st = vjling::straight;
    Dispatch pre, rp;
    if (!pack_kda_pre(in.pre, &pre, why) || !pack_kda_recur_post(in.rp, &rp, why)) return false;
    const uint32_t heads = in.rp.r.heads, k = in.rp.p.k, n_pre = heads * st::kPreWgsPerHead;
    // One projection work-group owns rows [8 wg, 8 wg + 8) of every plane in a single pass, and a recurrence work-group
    // finds its head's rows by that rule.
    const uint64_t proj[] = {in.rp.r.q, in.rp.r.k, in.rp.r.v, in.rp.r.f, in.rp.r.g, in.rp.r.beta};
    for (uint32_t m = 0; m < st::kProjCount; ++m) {
        if (in.pre.rows[m] != (m < 5 ? k : heads))
            return no(why, "kda_full: projection " + std::to_string(m) + " has " + std::to_string(in.pre.rows[m]) +
                               " rows, not this rank's " + (m < 5 ? "channels" : "heads"));
        if (in.pre.y[m] != proj[m])
            return no(why, "kda_full: projection " + std::to_string(m) + " is not the recurrence's input");
    }
    if (pre.grid_x != n_pre * st::kThreads) return no(why, "kda_full: the projections do not fit one pass");
    if (in.pre.hout != in.rp.p.hidden) return no(why, "kda_full: the residual add does not update the fold");
    if (!in.pre_sync || (in.pre_sync & 3) || in.pre_sync_bytes < uint64_t(n_pre) * 4u)
        return no(why, "kda_full: the projection flags need " + std::to_string(n_pre) + " aligned u32");
    const uint64_t d4 = uint64_t(in.pre.d) * 4u, vec = uint64_t(k) * 4u, row = uint64_t(in.rp.p.rows) * 4u;
    if (d4 != row) return no(why, "kda_full: the fold and the residual add differ in width");
    using Range = std::pair<uint64_t, uint64_t>;
    const auto hit = [](const Range& x, const Range& y) { return x.first < y.first + y.second && y.first < x.first + x.second; };
    const Range flags{in.pre_sync, uint64_t(n_pre) * 4u};
    const Range wr[] = {{in.rp.r.out, vec}, {in.rp.p.partial, row}, {in.rp.p.hidden, row},
                        {in.rp.sync, uint64_t(in.rp.r.heads) * st::kRecurWgsPerHead * 4u}, flags,
                        {proj[0], vec}, {proj[1], vec}, {proj[2], vec}, {proj[3], vec}, {proj[4], vec},
                        {proj[5], uint64_t(heads) * 4u}};
    for (size_t i = 0; i < std::size(wr); ++i) {
        for (const Range& r : {Range{in.pre.hidden, d4}, Range{in.pre.delta, d4}})
            if (hit(wr[i], r)) return no(why, "kda_full: a written operand shares bytes with the block input");
        for (size_t j = i + 1; j < std::size(wr); ++j)
            if (hit(wr[i], wr[j])) return no(why, "kda_full: two written operands share bytes");
    }
    st::KdaFullArgs a{};
    std::memcpy(&a.rp, rp.args.data(), sizeof a.rp);
    std::memcpy(&a.pre, pre.args.data(), sizeof a.pre);
    a.pre_sync = reinterpret_cast<uint32_t*>(in.pre_sync);
    a.n_pre = n_pre;
    const bool w4 = dense_w4_on();
    out->symbol = w4 ? "vj_ling_kda_full_w4" : "vj_ling_kda_full_q8";
    out->object = rp.object;
    out->wg_x = st::kThreads;
    out->grid_x = pre.grid_x + rp.grid_x;
    out->grid_y = 1;
    put(out, a);
    return true;
}

bool pack_ffn_pre(const FfnPreIn& in, Dispatch* out, std::string* why) {
    namespace st = vjling::straight;
    if (!in.hidden) return no(why, "ffn_pre: hidden is unbound");
    if (in.hout && (in.hout == in.hidden || in.hout == in.delta))
        return no(why, "ffn_pre: hout must not alias hidden or delta");
    if (!in.d || in.d > st::kMaxD || in.d % 32u)
        return no(why, "ffn_pre: d must be a multiple of 32 up to 2560 (got " + std::to_string(in.d) + ")");
    if (in.rrows) {  // bailingmoe3 routers are 512 experts; the kernel reads 64 lanes per row
        if (!in.rw || !in.logits) return no(why, "ffn_pre: the router plane or its logits are unbound");
        if (in.logits_bytes < uint64_t(in.rrows) * 4u) return no(why, "ffn_pre: the logits value is narrower than rrows");
        if (in.rbf16 > 2u) return no(why, "ffn_pre: unknown router plane format code");
        if (in.rbf16 == 2u) {
            // VJ_Q8_DP4A: plane 0 is [rrows][d] int8 codes (16 B aligned for raw_buffer_load_b128) and plane 1 the
            // [rrows][d/32] FP16 scales at rw + rrows*d; every 32-bit MUBUF byte offset must stay in range.
            if (in.rw & 15) return no(why, "ffn_pre: the Q8 router plane is misaligned (16 B)");
            if (uint64_t(in.rrows) * in.d > 0xFFFFFFull)
                return no(why, "ffn_pre: the Q8 router image exceeds the 24-bit row offset range");
        } else if (in.rw & 1) {
            return no(why, "ffn_pre: the router plane is misaligned (BF16 = 2 B)");
        }
    }
    if (!in.gw || !in.gs || !in.gy || !in.uw || !in.us || !in.uy)
        return no(why, "ffn_pre: the shared-expert gate / up planes are unbound");
    if (!in.grows || !in.urows) return no(why, "ffn_pre: the shared expert has no rows on this rank");
    if (in.gy_bytes < uint64_t(in.grows) * 4u || in.uy_bytes < uint64_t(in.urows) * 4u)
        return no(why, "ffn_pre: a shared-expert output is narrower than its rows");
    if ((in.gw & 15) || (in.uw & 15) || (in.gs & 1) || (in.us & 1) || (in.gy & 3) || (in.uy & 3))
        return no(why, "ffn_pre: a misaligned operand");
    // The Q8_1 pair the routed experts read: both halves or neither, and wide enough for d codes / d/32 scales.
    if ((in.fn_q == 0) != (in.fn_sc == 0)) return no(why, "ffn_pre: fn_q and fn_sc must be bound together");
    if (in.fn_q) {
        if (in.fn_q_bytes < uint64_t(in.d) || in.fn_sc_bytes < uint64_t(in.d / 32u) * 4u)
            return no(why, "ffn_pre: the exported Q8_1 pair is narrower than d / d/32");
        if ((in.fn_q & 3) || (in.fn_sc & 3)) return no(why, "ffn_pre: a misaligned Q8_1 export");
    }
    // The fused router: exactly the shape vj_ling_group_router_top8_kernel is built for (pack_router's checks), plus
    // the geometry the hand-off needs -- every one of the 512 logits is written by one of the router work-groups.
    if (in.ids) {
        using namespace vjling;
        if (!in.sigmoid) return no(why, "ffn_pre fused router: only sigmoid gating has a kernel");
        if (in.n_experts != kRouterExperts || in.groups != kRouterGroups || in.groups_used != kRouterGroupUsed ||
            in.top_k != kRouterTopK)
            return no(why, "ffn_pre fused router: built for 512 experts, 8 groups, 4 kept, top-8 (got " +
                               std::to_string(in.n_experts) + "/" + std::to_string(in.groups) + "/" +
                               std::to_string(in.groups_used) + "/" + std::to_string(in.top_k) + ")");
        if (in.rrows != st::kFusedRouterExperts || !in.rw || !in.logits)
            return no(why, "ffn_pre fused router: needs the 512-row router in the same launch (rrows " +
                               std::to_string(in.rrows) + ")");
        if (!in.wt || !in.rcount) return no(why, "ffn_pre fused router: wt / the arrival counter are unbound");
        if (in.ids_bytes < uint64_t(in.top_k) * 4u || in.wt_bytes < uint64_t(in.top_k) * 4u)
            return no(why, "ffn_pre fused router: ids / wt values are narrower than top_k");
        if ((in.ids & 3) || (in.wt & 3) || (in.rcount & 3) || (in.bias & 3) || (in.logits & 3))
            return no(why, "ffn_pre fused router: a misaligned operand");
    }
    st::FfnPreArgs a{};
    a.delta = reinterpret_cast<const float*>(in.delta);
    a.hidden = reinterpret_cast<const float*>(in.hidden);
    a.hout = reinterpret_cast<float*>(in.hout);
    a.norm_w = reinterpret_cast<const float*>(in.gate);
    a.rw = reinterpret_cast<const void*>(in.rw);
    a.logits = reinterpret_cast<float*>(in.logits);
    a.gw = reinterpret_cast<const int8_t*>(in.gw);
    a.gs = reinterpret_cast<const uint16_t*>(in.gs);
    a.gy = reinterpret_cast<float*>(in.gy);
    a.uw = reinterpret_cast<const int8_t*>(in.uw);
    a.us = reinterpret_cast<const uint16_t*>(in.us);
    a.uy = reinterpret_cast<float*>(in.uy);
    a.fn_q = reinterpret_cast<int8_t*>(in.fn_q);
    a.fn_sc = reinterpret_cast<float*>(in.fn_sc);
    a.d = in.d;
    a.rrows = in.rrows;
    a.grows = in.grows;
    a.urows = in.urows;
    a.rbf16 = in.rbf16;
    a.eps = in.eps;
    if (in.ids) {  // RouterArgs' fields, same meaning (norm_w, w_scale with the 0 / 1 = no-scale rule, nullable bias)
        a.rnorm_w = in.norm_w ? 1u : 0u;
        a.rscale = in.scale;
        a.rbias = reinterpret_cast<const float*>(in.bias);
        a.ids = reinterpret_cast<int32_t*>(in.ids);
        a.wt = reinterpret_cast<float*>(in.wt);
        a.rcount = reinterpret_cast<uint32_t*>(in.rcount);
    }
    const bool w4 = dense_w4_on();
    out->symbol = w4 ? "vj_ling_ffn_pre_w4" : "vj_ling_ffn_pre_q8";
    out->object = w4 ? "vj_ling_dense_w4.hsaco" : "vj_ling_straight.hsaco";
    out->wg_x = st::kThreads;
    const uint32_t pre_wgs = in.rbf16 == 2u ? st::ffn_pre_grid_router_q8(in.rrows, in.grows, in.urows, 0u)
                                            : st::ffn_pre_grid(in.rrows, in.grows, in.urows);
    if (uint64_t(pre_wgs) * st::kThreads > 0xFFFFFFFFull)
        return no(why, "ffn_pre: grid exceeds the 32-bit launch geometry");
    out->grid_x = pre_wgs * st::kThreads;
    out->grid_y = 1;
    put(out, a);
    return true;
}

uint32_t ffn_pre_gu_epoch_offset() {
    return static_cast<uint32_t>(offsetof(vjling::straight::FfnPreGuArgs, epoch));
}

bool pack_ffn_pre_gu(const FfnPreGuIn& in, Dispatch* out, std::string* why) {
    namespace st = vjling::straight;
    const FfnPreIn& p = in.pre;
    const KqGuQ8In& g = in.gu;
    if (!p.ids || !p.fn_q) return no(why, "ffn_pre_gu: needs the fused router and the Q8_1 export in the same launch");
    if (g.ids != p.ids || g.xq != p.fn_q || g.xd != p.fn_sc || g.k != p.d || g.top_k != p.top_k)
        return no(why, "ffn_pre_gu: the routed gate / up does not read this launch's ids and Q8_1 pair");
    if (!in.sync || (in.sync & 3) || (in.status & 3)) return no(why, "ffn_pre_gu: the hand-off flag is unbound or misaligned");
    if ((g.q8 & 3) || (g.d & 3)) return no(why, "ffn_pre_gu: a misaligned eq / es operand");
    Dispatch dp, dg;
    if (!pack_ffn_pre(p, &dp, why) || !pack_kq_gu_q8(g, &dg, why)) return false;

    // A work-group may store its output while another has not started reading: nothing written may share bytes with
    // another written value or with anything read from outside.
    struct Span { const char* name; uint64_t va, bytes; };
    const uint64_t row = uint64_t(p.d) * 4u, k = p.top_k;
    const Span written[] = {{"hout", p.hout, p.hout ? row : 0u}, {"logits", p.logits, uint64_t(p.rrows) * 4u},
                            {"shared gate", p.gy, uint64_t(p.grows) * 4u}, {"shared up", p.uy, uint64_t(p.urows) * 4u},
                            {"fn", p.fn_q, p.d}, {"fs", p.fn_sc, uint64_t(p.d / 32u) * 4u}, {"ids", p.ids, k * 4u},
                            {"wt", p.wt, k * 4u}, {"eq", g.q8, k * g.rows}, {"es", g.d, k * (g.rows / 32u) * 4u},
                            {"the arrival counter", p.rcount, 4u}, {"the hand-off flag", in.sync, 4u}};
    const Span read[] = {{"the residual", p.hidden, row}, {"the residual delta", p.delta, p.delta ? row : 0u}};
    const auto hit = [](const Span& x, const Span& y) {
        return x.bytes && y.bytes && x.va < y.va + y.bytes && y.va < x.va + x.bytes;
    };
    for (size_t i = 0; i < std::size(written); ++i) {
        for (const Span& r : read)
            if (hit(written[i], r))
                return no(why, std::string("ffn_pre_gu: ") + written[i].name + " shares bytes with " + r.name +
                                   ", which other work-groups may still be reading");
        for (size_t j = i + 1; j < std::size(written); ++j)
            if (hit(written[i], written[j]))
                return no(why, std::string("ffn_pre_gu: ") + written[i].name + " shares bytes with " + written[j].name);
    }
    st::FfnPreGuArgs a{};
    std::memcpy(&a.pre, dp.args.data(), sizeof a.pre);
    std::memcpy(&a.gu, dg.args.data(), sizeof a.gu);
    a.sync = reinterpret_cast<uint32_t*>(in.sync);
    a.status = reinterpret_cast<uint32_t*>(in.status);
    a.epoch = 0;  // an unpatched launch fails its wait at once instead of reading stale inputs
    a.n_gu = dg.grid_x / dg.wg_x * dg.grid_y;
    const bool w4 = dense_w4_on();
    out->symbol = std::string("vj_ling_ffn_pre_gu_") + (w4 ? "w4_" : "") + two(g.gate_type) + two(g.up_type);
    out->object = "vj_ling_ffn_pre_gu.hsaco";  // Q8 and VJ_Q4_DOT8 (_w4) entry points share this object
    out->wg_x = st::kThreads;
    if (p.rbf16 == 2u) {
        // Rebalance the 240-WG resident budget: 64 router + n_gu routed + the remaining shared work-groups.
        const uint32_t pre_wgs = st::ffn_pre_grid_router_q8(p.rrows, p.grows, p.urows, a.n_gu);
        if (uint64_t(pre_wgs + a.n_gu) * st::kThreads > 0xFFFFFFFFull)
            return no(why, "ffn_pre_gu: grid exceeds the 32-bit launch geometry");
        out->grid_x = (pre_wgs + a.n_gu) * st::kThreads;
    } else {
        out->grid_x = dp.grid_x + a.n_gu * st::kThreads;
    }
    out->grid_y = 1;
    put(out, a);
    return true;
}

bool pack_ffn_post(const FfnPostIn& in, Dispatch* out, std::string* why) {
    namespace st = vjling::straight;
    if (!in.gy || !in.uy || !in.dw || !in.ds || !in.partial || !in.hout || !in.ar)
        return no(why, "ffn_post: an unbound operand");
    if (!in.rows || !in.inner || (in.inner & 31u) || in.inner > st::kMaxFfnInner)
        return no(why, "ffn_post: inner must be this rank's shared-expert width, a multiple of 32 up to 768 (got " +
                           std::to_string(in.inner) + ")");
    if (in.partial == in.hout) return no(why, "ffn_post: the block output must not alias the AllReduce partial");
    if (in.partial_bytes < uint64_t(in.rows) * 4u || in.hout_bytes < uint64_t(in.rows) * 4u)
        return no(why, "ffn_post: an activation value is narrower than rows (partial " + std::to_string(in.partial_bytes) +
                           " B, block output " + std::to_string(in.hout_bytes) + " B for rows " +
                           std::to_string(in.rows) + ")");
    if (in.gy_bytes < uint64_t(in.inner) * 4u || in.uy_bytes < uint64_t(in.inner) * 4u)
        return no(why, "ffn_post: a shared-expert gate / up output is narrower than inner");
    if (in.top_k && (!in.ed || !in.wt))
        return no(why, "ffn_post: top_k set but the routed expert outputs / weights are unbound");
    if ((in.partial & 3) || (in.hout & 3) || (in.gy & 3) || (in.uy & 3) || (in.ed & 3) || (in.wt & 3) ||
        (in.dw & 15) || (in.ds & 1))
        return no(why, "ffn_post: a misaligned operand");
    // One work-group per AllReduce tile, and the tile is exactly the row block that work-group writes. The
    // descriptor keeps the engine's peers / rx / flag / epoch and only re-picks the tile width, so the flag array
    // stays within its 64 slots and every tile is 8-row aligned (selectable FP16 wire). The reduce lands in the
    // block output, not back in the partial, so `out` is `hout`.
    vegajet::vmar::ArTileDesc d = *in.ar;
    const uint32_t cus = in.cus ? in.cus : 60u;
    d.tile_rows = st::ffn_post_tile_rows(in.rows, cus);
    d.rows = in.rows;
    d.partial = in.partial;
    d.out = in.hout;
    if (!d.tile_rows) return no(why, "ffn_post: no AllReduce tile fits " + std::to_string(in.rows) + " rows");
    const uint32_t tiles = st::ffn_post_grid(in.rows, d.tile_rows);
    if (tiles > 64u) return no(why, "ffn_post: " + std::to_string(tiles) + " AllReduce tiles exceed the 64-slot flags");
    st::FfnPostArgs a{};
    a.gy = reinterpret_cast<const float*>(in.gy);
    a.uy = reinterpret_cast<const float*>(in.uy);
    a.dw = reinterpret_cast<const int8_t*>(in.dw);
    a.ds = reinterpret_cast<const uint16_t*>(in.ds);
    a.ed = reinterpret_cast<const float*>(in.ed);
    a.wt = reinterpret_cast<const float*>(in.wt);
    a.hout = reinterpret_cast<float*>(in.hout);
    a.partial = reinterpret_cast<float*>(in.partial);
    a.status = reinterpret_cast<uint32_t*>(in.status);
    a.ar = d;
    a.inner = in.inner;
    a.rows = in.rows;
    a.top_k = in.top_k;
    a.clamp = in.clamp;
    *in.ar = d;  // the engine uploads this slot and mirrors its epoch word into the by-value copy
    const bool w4 = dense_w4_on();
    out->symbol = w4 ? "vj_ling_ffn_post_w4" : "vj_ling_ffn_post_q8";
    out->object = w4 ? "vj_ling_dense_w4.hsaco" : "vj_ling_straight.hsaco";
    out->wg_x = st::kThreads;
    out->grid_x = tiles * st::kThreads;
    out->grid_y = 1;
    put(out, a);
    return true;
}

bool pack_ffn_post_kq(const FfnPostIn& post, const KqDownIn& down, Dispatch* out, std::string* why) {
    namespace st = vjling::straight;
    if (!post.top_k || post.top_k > st::kPostKqMaxTopK || down.top_k != post.top_k)
        return no(why, "ffn_post_kq: top_k must be 1..8 and the same for both halves (got " +
                           std::to_string(post.top_k) + " / " + std::to_string(down.top_k) + ")");
    if (down.d_model != post.rows || down.out != post.ed)
        return no(why, "ffn_post_kq: the routed down projection is not the one this combine reads");
    const uint32_t tr = st::ffn_post_tile_rows(post.rows, post.cus ? post.cus : 60u);
    if (!tr || tr > st::kPostKqMaxTile)
        return no(why, "ffn_post_kq: " + std::to_string(tr) + " rows per AllReduce tile exceed the 64 the LDS holds");
    if ((down.ids & 3) || (down.d & 3) || (down.q8 & 15))
        return no(why, "ffn_post_kq: a misaligned operand (eq is read 16 B at a time)");
    struct Span { const char* name; uint64_t va, bytes; };
    const uint64_t row = uint64_t(post.rows) * 4u, k = post.top_k;
    const Span written[] = {{"partial", post.partial, row}, {"the block output", post.hout, row}};
    const Span read[] = {{"gy", post.gy, uint64_t(post.inner) * 4u}, {"uy", post.uy, uint64_t(post.inner) * 4u},
                         {"wt", post.wt, k * 4u}, {"ids", down.ids, k * 4u},
                         {"eq", down.q8, k * down.k}, {"es", down.d, k * (down.k / 32u) * 4u}};
    for (const Span& w : written)
        for (const Span& r : read)
            if (w.va < r.va + r.bytes && r.va < w.va + w.bytes)
                return no(why, std::string("ffn_post_kq: ") + w.name + " shares bytes with " + r.name +
                                   ", which other work-groups may still be reading");
    if (post.partial < post.hout + row && post.hout < post.partial + row)
        return no(why, "ffn_post_kq: partial overlaps the block output");
    Dispatch p, d;
    if (!pack_kq_down(down, &d, why) || !pack_ffn_post(post, &p, why)) return false;
    st::FfnPostKqArgs a{};
    std::memcpy(&a.post, p.args.data(), sizeof a.post);
    std::memcpy(&a.dn, d.args.data(), sizeof a.dn);
    const bool w4 = dense_w4_on();  // shared down projection; routed Q4_K experts may also be VJ_Q4_DOT8 (MOE_W4_DOT8)
    out->symbol = (w4 ? "vj_ling_ffn_post_kq_w4_" : "vj_ling_ffn_post_kq_") + two(down.type);
    out->object = w4 ? "vj_ling_ffn_post_kq_w4.hsaco" : "vj_ling_ffn_post_kq.hsaco";
    out->wg_x = st::kPostKqThreads;
    out->grid_x = p.grid_x / p.wg_x * st::kPostKqThreads;  // the same tiles, one work-group each
    out->grid_y = 1;
    put(out, a);
    return true;
}

// =============================================================================================================
// M-token verify of the standalone dispatches (VEGAJET_LING_VERIFY=2..6). Contract in core/vm_ling_dispatch.hpp.
// =============================================================================================================
namespace {

constexpr uint64_t kVerifyD = vjling::straight::kMaxD;          // widest normalised vector
constexpr uint64_t kVerifyInner = vjling::straight::kMaxInner;  // widest KDA projection row

uint64_t va_of(const void* p) { return reinterpret_cast<uint64_t>(p); }

struct VerifyBuilder {
    const VerifyEnv& env;
    const uint32_t M;
    std::vector<VerifyStep>* out;
    std::string bad;

    void fail(const std::string& w) {
        if (bad.empty()) bad = w;
    }
    // Token m's copy of the value at `va`, whose token row is `bytes` wide.
    uint64_t row(const void* p, uint64_t bytes, uint32_t m, const char* what) {
        const uint64_t va = va_of(p);
        if (va < env.values || va + bytes > env.values + env.values_bytes) {
            fail(std::string(what) + " is not a value-arena pointer");
            return 0;
        }
        if (env.value_bytes) {
            const uint64_t b = env.value_bytes(va);
            if (b != bytes) {
                fail(std::string(what) + ": the plan value holds " + std::to_string(b) + " B per token, the kernel walks " +
                     std::to_string(bytes));
                return 0;
            }
        }
        return env.batch_values + (va - env.values) * env.batch_M + uint64_t(m) * bytes;
    }
    // Scratch: [M][d] FP32 router input | [M][inner] FP32 beta rows | [M][d] int8 codes | [M][d/32] FP32 scales
    uint64_t fr() const { return env.scratch; }
    uint64_t be() const { return fr() + env.batch_M * kVerifyD * 4u; }
    uint64_t q() const { return be() + env.batch_M * kVerifyInner * 4u; }
    uint64_t sc() const { return q() + env.batch_M * kVerifyD; }

    VerifyStep& kernel(uint64_t ko, uint32_t grid_x, uint32_t grid_y, bool barrier, const char* name) {
        if (!ko) fail(std::string(name) + " is not loaded");
        out->emplace_back();
        VerifyStep& s = out->back();
        s.kernel_object = ko;
        s.grid_x = grid_x;
        s.grid_y = grid_y;
        s.barrier = barrier;
        return s;
    }
    template <class T>
    static void arg(VerifyStep& s, T v) {
        const size_t a = (s.args.size() + alignof(T) - 1u) / alignof(T) * alignof(T);
        s.args.resize(a + sizeof(T), 0u);
        std::memcpy(s.args.data() + a, &v, sizeof(T));
    }
    template <class T>
    void self(uint64_t ko, const Dispatch& d, uint32_t grid_x, bool barrier, const T& a) {
        VerifyStep& s = kernel(ko, grid_x, d.grid_y, barrier, d.symbol.c_str());
        s.wg_x = d.wg_x;
        s.args.resize(sizeof(T));
        std::memcpy(s.args.data(), &a, sizeof(T));
    }
    // vj_vm_gemm_{q8,w4a8}_kernel(w, wd, x, xd, y, rows, cols, M): y[m * rows + r]
    void gemm(bool w4, const void* w, const void* ws, uint64_t x, uint64_t xd, uint64_t y, uint32_t rows, uint32_t cols,
              uint32_t m, bool barrier) {
        VerifyStep& s = kernel(w4 ? env.k.gemm_w4a8 : env.k.gemm_q8, (rows + 7u) / 8u * 256u, (m + 3u) / 4u, barrier,
                               w4 ? "vj_vm_gemm_w4a8_kernel" : "vj_vm_gemm_q8_kernel");
        for (uint64_t p : {va_of(w), va_of(ws), x, xd, y}) arg(s, p);
        for (uint32_t v : {rows, cols, m}) arg(s, v);
    }
    // vj_vm_batch_rms_q8_kernel(x, gamma, out, q, sc, M, rows_per_tok, cols, eps, gamma_per_row)
    void rms(uint64_t x, const void* gamma, uint64_t fp32, uint64_t codes, uint64_t scales, uint32_t d, float eps) {
        VerifyStep& s = kernel(env.k.rms_q8, M * 256u, 1u, true, "vj_vm_batch_rms_q8_kernel");
        for (uint64_t p : {x, va_of(gamma), fp32, codes, scales}) arg(s, p);
        for (uint32_t v : {M, 1u, d}) arg(s, v);
        arg(s, eps);
        arg(s, 0u);
    }
    uint64_t fused(const std::string& name) const { return env.fused ? env.fused(name) : 0ull; }
    // One launch of an M-token kernel (kernarg struct `a`).
    template <class T>
    VerifyStep& fused_step(uint64_t ko, uint32_t groups_x, uint32_t grid_y, uint32_t wg_x, bool barrier, const T& a) {
        VerifyStep& s = kernel(ko, groups_x * wg_x, grid_y, barrier, "M-token kernel");
        s.wg_x = wg_x;
        s.args.resize(sizeof(T));
        std::memcpy(s.args.data(), &a, sizeof(T));
        return s;
    }
    template <class T>
    T* to_row(T* p, uint64_t bytes, uint32_t m, const char* what) {
        return reinterpret_cast<T*>(row(p, bytes, m, what));
    }
    // The inline descriptor keeps the M = 1 tile split; the cards / epoch / pitch are the caller's.
    void inline_ar(vmar::ArTileDesc* d, const float* partial, const float* out, uint32_t rows) {
        if (d->rows != rows || !d->tile_rows || d->tile_rows > 64u || d->tile_rows % 8u)
            fail("the AllReduce descriptor does not cover the rows of this launch");
        d->partial = va_of(partial);
        d->out = va_of(out);
    }
    // Token 0's rows of everything the FFN tail touches except the routed outputs (`ed`).
    void ffn_post_rows(vjling::straight::FfnPostArgs* p) {
        p->gy = to_row(p->gy, 4ull * p->inner, 0, "shared gate");
        p->uy = to_row(p->uy, 4ull * p->inner, 0, "shared up");
        if (p->top_k) p->wt = to_row(p->wt, 4ull * p->top_k, 0, "expert weights");
        p->partial = to_row(p->partial, 4ull * p->rows, 0, "FFN partial");
        p->hout = to_row(p->hout, 4ull * p->rows, 0, "FFN block output");
        inline_ar(&p->ar, p->partial, p->hout, p->rows);
    }
    VerifyStep& interp() {
        out->emplace_back();
        out->back().kind = VerifyStep::Kind::Interp;
        return out->back();
    }
    // dst = a + b for every token (the token path's operand order: block output first, residual second)
    void add(const void* a, const void* b, const void* dst, uint32_t d) {
        VerifyStep& s = interp();
        for (uint32_t m = 0; m < M; ++m) {
            vm::VjVmOpDesc o{};
            o.opcode = vm::ResidualAddF32;
            o.rows = 1;
            o.cols = d;
            o.ptr0 = row(a, 4ull * d, m, "residual delta");
            o.ptr1 = row(b, 4ull * d, m, "residual");
            o.ptr2 = row(dst, 4ull * d, m, "residual fold");
            s.ops.push_back(o);
        }
    }
    void all_reduce() {
        out->emplace_back();
        out->back().kind = VerifyStep::Kind::AllReduce;
    }
    void router(const void* logits, const void* bias, const void* ids, const void* wt, uint32_t norm_w, float scale) {
        using namespace vjling;
        RouterArgs a{};
        a.logits = reinterpret_cast<const float*>(row(logits, kRouterExperts * 4u, 0, "router logits"));
        a.bias = reinterpret_cast<const float*>(va_of(bias));
        a.ids = reinterpret_cast<int32_t*>(row(ids, kRouterTopK * 4u, 0, "expert ids"));
        a.weights = reinterpret_cast<float*>(row(wt, kRouterTopK * 4u, 0, "expert weights"));
        a.logit_stride = kRouterExperts;
        a.norm_w = norm_w;
        a.w_scale = scale;
        VerifyStep& s = kernel(env.k.router, M * kRouterThreads, 1u, true, "vj_ling_group_router_top8_kernel");
        s.wg_x = kRouterThreads;
        s.args.resize(sizeof a);
        std::memcpy(s.args.data(), &a, sizeof a);
    }
};

bool starts_with(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }
// A launch that carries two phases is split; the value handed from one to the other must not share bytes with anything
// the second phase still reads or writes (the M = 1 launch may keep that value in LDS).
struct Span {
    const void* p;
    uint64_t bytes;
};
bool overlaps(const Span& x, const Span& y) {
    return x.p && y.p && va_of(x.p) < va_of(y.p) + y.bytes && va_of(y.p) < va_of(x.p) + x.bytes;
}
template <class T>
Dispatch half(const char* symbol, uint32_t grid_x, uint32_t grid_y, uint32_t wg_x, const T& a) {
    Dispatch h;
    h.symbol = symbol;
    h.grid_x = grid_x;
    h.grid_y = grid_y;
    h.wg_x = wg_x;
    h.kernarg_bytes = sizeof(T);
    h.args.resize(sizeof(T));
    std::memcpy(h.args.data(), &a, sizeof(T));
    return h;
}
bool is_w4(const std::string& s) { return s.size() > 3 && s.compare(s.size() - 3, 3, "_w4") == 0; }

}  // namespace

uint64_t verify_scratch_bytes(uint32_t batch_M) {
    return uint64_t(batch_M) * (kVerifyD * 4u + kVerifyInner * 4u + kVerifyD + kVerifyD / 32u * 4u);
}

const std::vector<std::string>& verify_kernel_names() {
    static const std::vector<std::string> names = {
        "vj_ling_kda_pre_q8_m", "vj_ling_kda_post_q8_m", "vj_ling_ffn_shexp_q8_m", "vj_ling_router_m",
        "vj_ling_ffn_pre_q8_m", "vj_ling_kda_recur_post_q8_m", "vj_ling_ffn_post_q8_m",
        "vj_ling_kda_pre_w4_m", "vj_ling_kda_post_w4_m", "vj_ling_ffn_shexp_w4_m",
        "vj_ling_ffn_pre_w4_m", "vj_ling_kda_recur_post_w4_m", "vj_ling_ffn_post_w4_m",
        "vj_ling_mla_proj_w4_m", "vj_ling_mla_post_w4_m", "vj_ling_mla_latent_w4_m", "vj_ling_mla_out_w4_m",
        "vj_ling_kq_gu_q8_m_1212", "vj_ling_kq_gu_q8_m_1214", "vj_ling_kq_gu_q8_m_1412", "vj_ling_kq_gu_q8_m_1414",
        "vj_ling_kq_gu_q8_m_0808", "vj_ling_kq_gu_q8_m_0202",
        "vj_ling_kq_down_m_12", "vj_ling_kq_down_m_13", "vj_ling_kq_down_m_14", "vj_ling_kq_down_m_08", "vj_ling_kq_down_m_02",
        "vj_ling_ffn_post_kq_m_12", "vj_ling_ffn_post_kq_m_13", "vj_ling_ffn_post_kq_m_14", "vj_ling_ffn_post_kq_m_08",
        "vj_ling_ffn_post_kq_m_02",
        "vj_ling_ffn_post_kq_w4_m_12", "vj_ling_ffn_post_kq_w4_m_13", "vj_ling_ffn_post_kq_w4_m_14",
        "vj_ling_ffn_post_kq_w4_m_08", "vj_ling_ffn_post_kq_w4_m_02",
        // the halves of vj_ling_kda_recur_post_{q8,w4}, vj_ling_ffn_pre_gu_* and vj_ling_ffn_post_kq_[w4_]*
        "vj_ling_ffn_pre_q8", "vj_ling_ffn_pre_w4", "vj_ling_kq_gu_q8_1212", "vj_ling_kq_gu_q8_1214", "vj_ling_kq_gu_q8_1412",
        "vj_ling_kq_gu_q8_1414",
        "vj_ling_kq_gu_q8_0808", "vj_ling_kq_gu_q8_0202",
        "vj_kda_recur_chunk_kernel", "vj_ling_kq_down_12", "vj_ling_kq_down_13", "vj_ling_kq_down_14", "vj_ling_kq_down_08",
        "vj_ling_kq_down_02"};
    return names;
}

bool expand_verify(const Dispatch& d, uint64_t self, const VerifyEnv& env, uint32_t M, std::vector<VerifyStep>* out,
                   std::string* why) {
    namespace st = vjling::straight;
    if (M < 2u || M > kMaxVerifyTokens || M > env.batch_M)
        return no(why, "verify: M = " + std::to_string(M) + " is outside 2.." + std::to_string(kMaxVerifyTokens));
    if (!env.values || !env.batch_values || !env.scratch) return no(why, "verify: the batch arena is not allocated");
    VerifyBuilder b{env, M, out, {}};
    const auto load = [&](auto* a) {
        if (d.args.size() != sizeof(*a)) {
            b.fail("unexpected kernarg size " + std::to_string(d.args.size()));
            return false;
        }
        std::memcpy(a, d.args.data(), sizeof(*a));
        return true;
    };
    // `first` then `second`, each expanded as the launch of its own it was before the fusion.
    const auto split = [&](const Dispatch& first, const Dispatch& second) {
        const uint64_t ko = b.fused(first.symbol);
        if (!ko) return no(why, "verify: " + d.symbol + ": " + first.symbol + " is not loaded");
        return expand_verify(first, ko, env, M, out, why) && expand_verify(second, b.fused(second.symbol), env, M, out, why);
    };
    constexpr uint32_t kCus = 60u, kWg = st::kVerifyThreads;
    // The dense planes of the launch: *_q8 or their *_w4 twins (VEGAJET_DENSE_W4=1). Same kernarg structs, so each phase
    // below is expanded once and only the kernel name carries the format.
    const std::string kq_post = "vj_ling_ffn_post_kq_", kq_post_w4 = kq_post + "w4_";
    const bool w4 = is_w4(d.symbol) || starts_with(d.symbol, kq_post_w4.c_str()) ||
                    starts_with(d.symbol, "vj_ling_ffn_pre_gu_w4_");
    const std::string fmt = w4 ? "w4" : "q8";
    const auto is = [&](const char* phase) { return d.symbol == phase + fmt; };
    if (is("vj_ling_kda_full_")) {
        // the packer proved the halves share nothing but the projections and the fold, which the first one writes
        st::KdaFullArgs a{};
        if (load(&a))
            return expand_verify(half(("vj_ling_kda_pre_" + fmt).c_str(), a.n_pre * st::kThreads, 1u, st::kThreads, a.pre), 0, env, M, out, why) &&
                   expand_verify(half(("vj_ling_kda_recur_post_" + fmt).c_str(), d.grid_x - a.n_pre * st::kThreads, 1u, st::kThreads, a.rp), 0,
                                 env, M, out, why);
    } else if (is("vj_ling_kda_recur_post_")) {
        st::KdaRecurPostArgs a{};
        if (load(&a)) {
            const uint32_t heads = a.n_prod / st::kRecurWgsPerHead;
            const Span o{a.r.out, 4ull * a.post.k}, row_p{a.post.partial, 4ull * a.post.rows},
                row_h{a.post.hidden, 4ull * a.post.rows};
            if (!heads || heads * vjling::kKdaHeadDim != a.post.k || a.r.out != a.post.y || overlaps(o, row_p) || overlaps(o, row_h))
                return no(why, "verify: " + d.symbol + ": the two phases cannot be separated");
            if (a.r.T == 1u && a.r.n_snap == 1u) {
                if (const uint64_t ko = b.fused("vj_ling_kda_recur_post_" + fmt + "_m")) {
                    const uint64_t snap_conv = env.snapshot ? env.snapshot(va_of(a.r.conv_in)) : 0;
                    const uint64_t snap_state = env.snapshot ? env.snapshot(va_of(a.r.state_in)) : 0;
                    if (snap_conv && snap_state) {
                        st::KdaRecurPostMArgs am{};
                        am.rp = a;
                        am.M = M;
                        const uint32_t ch = a.post.k;
                        const uint32_t off[5] = {a.r.off_q, a.r.off_k, a.r.off_v, a.r.off_f, a.r.off_g};
                        uint64_t va[6];
                        for (uint32_t c = 0; c < 5; ++c) va[c] = b.row(a.r.proj + off[c], 4ull * ch, 0, "KDA projection");
                        va[5] = b.be();
                        const uint64_t pbase = *std::min_element(va, va + 6), ptop = *std::max_element(va, va + 6);
                        if ((ptop - pbase) / 4u > 0xffffffffull) b.fail("projection span exceeds 32-bit offsets");
                        uint32_t* const dst[6] = {&am.rp.r.off_q, &am.rp.r.off_k, &am.rp.r.off_v, &am.rp.r.off_f,
                                                  &am.rp.r.off_g, &am.rp.r.off_beta};
                        for (uint32_t c = 0; c < 6; ++c) *dst[c] = static_cast<uint32_t>((va[c] - pbase) / 4u);
                        am.rp.r.proj = reinterpret_cast<const float*>(pbase);
                        am.rp.r.out = reinterpret_cast<float*>(b.row(a.r.out, 4ull * ch, 0, "KDA output"));
                        am.rp.post.y = am.rp.r.out;
                        am.rp.post.partial = b.to_row(a.post.partial, 4ull * a.post.rows, 0, "attn_output");
                        am.rp.post.hidden = b.to_row(a.post.hidden, 4ull * a.post.rows, 0, "residual");
                        b.inline_ar(&am.rp.post.ar, am.rp.post.partial, am.rp.post.partial, am.rp.post.rows);
                        am.rp.r.T = M;
                        am.rp.r.n_snap = M;
                        am.rp.r.proj_stride = ch;
                        am.rp.r.out_stride = ch;
                        am.rp.r.conv_out = reinterpret_cast<float*>(snap_conv);
                        am.rp.r.state_out = reinterpret_cast<float*>(snap_state);
                        am.rp.r.conv_slot_stride = ch * 9u;
                        am.rp.r.state_slot_stride = ch * vjling::kKdaHeadDim;
                        if (b.bad.empty()) {
                            const uint32_t tiles = st::kda_post_grid(a.post.rows, a.post.ar.tile_rows);
                            b.fused_step(ko, st::kda_recur_post_m_grid(heads, tiles), 1u, kWg, true, am).ar_at =
                                static_cast<uint32_t>(offsetof(st::KdaRecurPostMArgs, rp) + offsetof(st::KdaRecurPostArgs, post) +
                                                      offsetof(st::KdaPostArgs, ar));
                        }
                        if (!b.bad.empty()) return no(why, "verify: " + d.symbol + ": " + b.bad);
                        return true;
                    }
                }
            }
            return split(half("vj_kda_recur_chunk_kernel", heads * 1024u, 1u, 1024u, a.r),
                         half(("vj_ling_kda_post_" + fmt).c_str(), st::kda_post_grid(a.post.rows, a.post.ar.tile_rows) * st::kThreads, 1u,
                              st::kThreads, a.post));
        }
    } else if (starts_with(d.symbol, "vj_ling_ffn_pre_gu_")) {
        st::FfnPreGuArgs a{};
        if (load(&a)) {
            const auto& g = a.gu;
            const auto& p = a.pre;
            const Span eq{g.out_q8, uint64_t(g.nslots) * g.q8_stride}, es{g.out_d, 4ull * g.nslots * g.d_stride};
            bool clash = g.ids != p.ids || g.xq != p.fn_q || g.xd != p.fn_sc || a.n_gu != g.nslots * (g.rows / 32u);
            for (const Span& o : {Span{p.hout, p.hout ? 4ull * p.d : 0ull}, Span{p.logits, 4ull * p.rrows}, Span{p.gy, 4ull * p.grows},
                                  Span{p.uy, 4ull * p.urows}, Span{p.fn_q, p.d}, Span{p.fn_sc, p.d / 32u * 4ull},
                                  Span{p.ids, 4ull * g.nslots}, Span{p.wt, 4ull * g.nslots}})
                clash = clash || overlaps(eq, o) || overlaps(es, o);
            if (clash) return no(why, "verify: " + d.symbol + ": the two phases cannot be separated");
            // The routed K-quant experts are the same Q8-activation kernel in both planes; only the shared-expert half
            // swaps to vj_ling_ffn_pre_w4 (VEGAJET_DENSE_W4=1).
            const std::string gu = "vj_ling_kq_gu_q8_" + d.symbol.substr(d.symbol.size() - 4u);
            const std::string pre = w4 ? "vj_ling_ffn_pre_w4" : "vj_ling_ffn_pre_q8";
            if (p.rbf16 == 2u) return no(why, "verify: the VEGAJET_ROUTER_Q8 router is M=1 only");
            return split(half(pre.c_str(), st::ffn_pre_grid(p.rrows, p.grows, p.urows) * st::kThreads, 1u, st::kThreads, p),
                         half(gu.c_str(), g.rows / 32u * 256u, g.nslots, 256u, g));
        }
    } else if (d.symbol.size() == (w4 ? kq_post_w4 : kq_post).size() + 2u && starts_with(d.symbol, kq_post.c_str())) {
        // vj_ling_ffn_post_kq_<type> / vj_ling_ffn_post_kq_w4_<type>
        const std::string type = d.symbol.substr(d.symbol.size() - 2u);
        if (const uint64_t ko = b.fused((w4 ? kq_post_w4 : kq_post) + "m_" + type)) {
            st::FfnPostKqMArgs a{};
            if (load(&a.p)) {
                auto& p = a.p.post;
                auto& t = a.p.dn;
                if (!p.top_k || p.top_k > st::kPostKqMaxTopK || t.nslots != p.top_k || t.d_model != p.rows)
                    b.fail("the two halves do not describe the same routed outputs");
                // pack_ffn_post_kq refused any overlap of partial / hout with an input of the launch. The batch arena
                // scales every offset by batch_M, so disjoint values stay disjoint here.
                t.ids = b.to_row(t.ids, 4ull * t.nslots, 0, "expert ids");
                t.mid_q8 = b.to_row(t.mid_q8, uint64_t(t.nslots) * t.mid_stride, 0, "expert codes");
                t.mid_d = b.to_row(t.mid_d, 4ull * t.nslots * t.mid_d_stride, 0, "expert scales");
                t.out = nullptr;   // the routed outputs stay in the kernel's LDS
                p.ed = nullptr;
                b.ffn_post_rows(&p);
                a.M = M;
                if (b.bad.empty())
                    b.fused_step(ko, st::ffn_post_grid(p.rows, p.ar.tile_rows), 1u, st::kPostKqThreads, true, a).ar_at =
                        static_cast<uint32_t>(offsetof(st::FfnPostKqMArgs, p) + offsetof(st::FfnPostKqArgs, post) +
                                              offsetof(st::FfnPostArgs, ar));
            }
            if (!b.bad.empty()) return no(why, "verify: " + d.symbol + ": " + b.bad);
            return true;
        }
        st::FfnPostKqArgs a{};
        if (load(&a)) {
            const auto& p = a.post;
            const Span ed{a.dn.out, 4ull * a.dn.nslots * a.dn.d_model};
            bool clash = a.dn.out != p.ed || a.dn.nslots != p.top_k || a.dn.d_model != p.rows;
            for (const Span& o : {Span{p.gy, 4ull * p.inner}, Span{p.uy, 4ull * p.inner}, Span{p.wt, 4ull * p.top_k},
                                  Span{p.partial, 4ull * p.rows}, Span{p.hout, 4ull * p.rows},
                                  Span{a.dn.ids, 4ull * a.dn.nslots}, Span{a.dn.mid_q8, uint64_t(a.dn.nslots) * a.dn.mid_stride},
                                  Span{a.dn.mid_d, 4ull * a.dn.nslots * a.dn.mid_d_stride}})
                clash = clash || overlaps(ed, o);
            if (clash) return no(why, "verify: " + d.symbol + ": the two phases cannot be separated");
            const std::string dn = "vj_ling_kq_down_" + type;
            return split(half(dn.c_str(), (a.dn.d_model + 31u) / 32u * 256u, a.dn.nslots, 256u, a.dn),
                         half(("vj_ling_ffn_post_" + fmt).c_str(), st::ffn_post_grid(p.rows, p.ar.tile_rows) * st::kThreads, 1u, st::kThreads, p));
        }
    } else if (const uint64_t ko = is("vj_ling_kda_pre_") ? b.fused("vj_ling_kda_pre_" + fmt + "_m") : 0ull) {
        st::KdaPreMArgs a{};
        if (load(&a.p)) {
            auto& p = a.p;
            const uint32_t ch = p.rows[0], n = p.d;
            uint32_t blocks = 0;
            for (uint32_t c = 0; c < 6; ++c) {
                if (c < 5 && p.rows[c] != ch) b.fail("the five wide KDA projections differ in rows");
                // beta goes to scratch at the wide stride: KdaArgs has one token stride for all six projections
                p.y[c] = c < 5 ? b.to_row(p.y[c], 4ull * ch, 0, "KDA projection") : reinterpret_cast<float*>(b.be());
                a.y_stride[c] = ch;
                blocks += st::verify_blocks(p.rows[c]);
            }
            if (!p.delta || !p.hout || !ch || ch > kVerifyInner || p.rows[5] * vjling::kKdaHeadDim != ch)
                b.fail("not the folded [5 x heads*128 | heads] projection launch");
            p.hidden = b.to_row(p.hidden, 4ull * n, 0, "residual");
            p.delta = b.to_row(p.delta, 4ull * n, 0, "residual delta");
            p.hout = b.to_row(p.hout, 4ull * n, 0, "residual fold");
            a.M = M;
            b.fused_step(ko, st::verify_grid(blocks, kCus), 1u, kWg, true, a);
        }
    } else if (const uint64_t ko = is("vj_ling_kda_post_") ? b.fused("vj_ling_kda_post_" + fmt + "_m") : 0ull) {
        st::KdaPostMArgs a{};
        if (load(&a.p)) {
            auto& p = a.p;
            p.y = b.to_row(p.y, 4ull * p.k, 0, "KDA output");
            p.partial = b.to_row(p.partial, 4ull * p.rows, 0, "attn_output");
            p.hidden = b.to_row(p.hidden, 4ull * p.rows, 0, "residual");
            b.inline_ar(&p.ar, p.partial, p.partial, p.rows);
            a.M = M;
            if (b.bad.empty())
                b.fused_step(ko, st::kda_post_grid(p.rows, p.ar.tile_rows), 1u, kWg, true, a).ar_at =
                    static_cast<uint32_t>(offsetof(st::KdaPostMArgs, p) + offsetof(st::KdaPostArgs, ar));
        }
    } else if (is("vj_ling_ffn_pre_") &&
               (b.fused("vj_ling_ffn_pre_" + fmt + "_m") ||
                (b.fused("vj_ling_router_m") && b.fused("vj_ling_ffn_shexp_" + fmt + "_m")))) {
        st::FfnPreMArgs a{};
        if (load(&a.p)) {
            auto& p = a.p;
            if (p.rbf16 == 2u) return no(why, "verify: the VEGAJET_ROUTER_Q8 router is M=1 only");
            const st::FfnPreArgs m1 = p;
            const uint32_t n = p.d;
            if (!p.hout != !p.delta) b.fail("a residual delta and its fold come together");
            p.hidden = b.to_row(p.hidden, 4ull * n, 0, "residual");
            if (p.delta) p.delta = b.to_row(p.delta, 4ull * n, 0, "residual delta");
            if (p.hout) p.hout = b.to_row(p.hout, 4ull * n, 0, "residual fold");
            p.gy = b.to_row(p.gy, 4ull * p.grows, 0, "shared gate");
            p.uy = b.to_row(p.uy, 4ull * p.urows, 0, "shared up");
            if (p.fn_q) p.fn_q = b.to_row(p.fn_q, n, 0, "FFN input codes");
            if (p.fn_sc) p.fn_sc = b.to_row(p.fn_sc, n / 32u * 4u, 0, "FFN input scales");
            const bool top8 = p.rrows && p.ids && p.wt && p.rcount;
            if (p.rrows) p.logits = b.to_row(p.logits, 4ull * p.rrows, 0, "router logits");
            if (top8) {
                p.ids = b.to_row(p.ids, 4ull * vjling::kRouterTopK, 0, "expert ids");
                p.wt = b.to_row(p.wt, 4ull * vjling::kRouterTopK, 0, "expert weights");
            } else if (p.ids) {
                b.fail("a fused router without its arrival counter");
            }
            a.M = M;
            const uint32_t swgs = st::verify_grid(st::verify_blocks(m1.grows) + st::verify_blocks(m1.urows), kCus);
            const uint32_t rwgs = p.rrows ? (p.rrows + st::kVerifyRouterRowsPerWg - 1u) / st::kVerifyRouterRowsPerWg : 0u;
            if (const uint64_t ko = b.fused("vj_ling_ffn_pre_" + fmt + "_m")) {
                b.fused_step(ko, swgs + rwgs, 1u, kWg, true, a);
            } else {
                b.fused_step(b.fused("vj_ling_ffn_shexp_" + fmt + "_m"), swgs, 1u, kWg, true, a);
                // Both halves normalise the same rows themselves and share no output: no barrier between them. The
                // arrival counter counts this launch's work-groups, so the grid is exactly one per 16 router rows.
                if (p.rrows) b.fused_step(b.fused("vj_ling_router_m"), rwgs, 1u, kWg, false, a);
            }
        }
    } else if (const uint64_t ko = is("vj_ling_ffn_post_") ? b.fused("vj_ling_ffn_post_" + fmt + "_m") : 0ull) {
        st::FfnPostMArgs a{};
        if (load(&a.p)) {
            auto& p = a.p;
            if (p.top_k) p.ed = b.to_row(p.ed, 4ull * p.top_k * p.rows, 0, "expert output");
            b.ffn_post_rows(&p);
            a.M = M;
            if (b.bad.empty())
                b.fused_step(ko, st::ffn_post_grid(p.rows, p.ar.tile_rows), 1u, kWg, true, a).ar_at =
                    static_cast<uint32_t>(offsetof(st::FfnPostMArgs, p) + offsetof(st::FfnPostArgs, ar));
        }
    } else if (const uint64_t ko = starts_with(d.symbol, "vj_ling_kq_gu_q8_")
                                       ? b.fused("vj_ling_kq_gu_q8_m_" + d.symbol.substr(d.symbol.size() - 4u)) : 0ull) {
        vjling::VjLingKqGuQ8MArgs a{};
        if (load(&a.b)) {
            auto& t = a.b;
            t.ids = b.to_row(t.ids, 4ull * t.nslots, 0, "expert ids");
            t.xq = b.to_row(t.xq, t.k, 0, "expert input codes");
            t.xd = b.to_row(t.xd, t.k / 32u * 4u, 0, "expert input scales");
            t.out_q8 = b.to_row(t.out_q8, uint64_t(t.nslots) * t.q8_stride, 0, "expert codes");
            t.out_d = b.to_row(t.out_d, 4ull * t.nslots * t.d_stride, 0, "expert scales");
            a.M = M;
            // One launch over the union of all M token rows (M = 2..6): the kernel deduplicates experts across
            // the full batch and keeps the 6-wave VGPR budget via one or two <= 4-token chunk passes per owner.
            b.fused_step(ko, d.grid_x / 256u, M * t.nslots, 256u, true, a);
        }
    } else if (const uint64_t ko = starts_with(d.symbol, "vj_ling_kq_down_")
                                       ? b.fused("vj_ling_kq_down_m_" + d.symbol.substr(d.symbol.size() - 2u)) : 0ull) {
        vjling::VjLingKqDownMArgs a{};
        if (load(&a.b)) {
            auto& t = a.b;
            t.ids = b.to_row(t.ids, 4ull * t.nslots, 0, "expert ids");
            t.mid_q8 = b.to_row(t.mid_q8, uint64_t(t.nslots) * t.mid_stride, 0, "expert codes");
            t.mid_d = b.to_row(t.mid_d, 4ull * t.nslots * t.mid_d_stride, 0, "expert scales");
            t.out = b.to_row(t.out, 4ull * t.nslots * t.d_model, 0, "expert output");
            a.M = M;
            // One launch over the union of all M token rows; M = 5..6 no longer splits into two host launches.
            b.fused_step(ko, d.grid_x / 256u, M * t.nslots, 256u, true, a);
        }
    } else if (starts_with(d.symbol, "vj_ling_kda_pre_")) {
        st::KdaPreArgs a{};
        if (load(&a)) {
            const uint32_t ch = a.rows[0], n = a.d;
            for (uint32_t c = 1; c < 5; ++c)
                if (a.rows[c] != ch) b.fail("the five wide KDA projections differ in rows");
            if (!a.delta || !a.hout || !ch || ch > kVerifyInner || a.rows[5] * vjling::kKdaHeadDim != ch)
                b.fail("not the folded [5 x heads*128 | heads] projection launch");
            b.add(a.delta, a.hidden, a.hout, n);
            b.rms(b.row(a.hout, 4ull * n, 0, "residual fold"), a.norm_w, 0, b.q(), b.sc(), n, a.eps);
            for (uint32_t c = 0; c < 5; ++c)
                b.gemm(w4, a.wq[c], a.ws[c], b.q(), b.sc(), b.row(a.y[c], 4ull * ch, 0, "KDA projection"), ch, n, M, c == 0);
            // KdaArgs has one token stride for all six projections, and beta is only `heads` wide: write its rows into
            // scratch at the wide stride, one token per launch (heads = 10 / 11 rows: 2 work-groups each).
            for (uint32_t m = 0; m < M; ++m)
                b.gemm(w4, a.wq[5], a.ws[5], b.q() + uint64_t(m) * n, b.sc() + uint64_t(m) * (n / 32u) * 4u,
                       b.be() + uint64_t(m) * ch * 4u, a.rows[5], n, 1u, false);
        }
    } else if (d.symbol == "vj_kda_recur_chunk_kernel") {
        vjling::KdaArgs a{};
        if (load(&a)) {
            const uint32_t heads = d.wg_x ? d.grid_x / d.wg_x : 0u;
            const uint32_t ch = heads * vjling::kKdaHeadDim;
            if (!heads || a.T != 1u || a.n_snap != 1u) b.fail("not a T = 1 recurrence");
            const uint64_t vec = 4ull * ch;
            const uint64_t live_conv = va_of(a.conv_in), live_state = va_of(a.state_in);
            const uint64_t snap_conv = env.snapshot ? env.snapshot(live_conv) : 0;
            const uint64_t snap_state = env.snapshot ? env.snapshot(live_state) : 0;
            if (!snap_conv || !snap_state) b.fail("no snapshot buffer for the KDA state / conv ring");
            const uint32_t off[5] = {a.off_q, a.off_k, a.off_v, a.off_f, a.off_g};
            uint64_t va[6];
            for (uint32_t c = 0; c < 5; ++c) va[c] = b.row(a.proj + off[c], vec, 0, "KDA projection");
            va[5] = b.be();
            const uint64_t base = *std::min_element(va, va + 6), top = *std::max_element(va, va + 6);
            if ((top - base) / 4u > 0xffffffffull) b.fail("projection span exceeds 32-bit offsets");
            uint32_t* const dst[6] = {&a.off_q, &a.off_k, &a.off_v, &a.off_f, &a.off_g, &a.off_beta};
            for (uint32_t c = 0; c < 6; ++c) *dst[c] = static_cast<uint32_t>((va[c] - base) / 4u);
            a.proj = reinterpret_cast<const float*>(base);
            a.out = reinterpret_cast<float*>(b.row(a.out, vec, 0, "KDA output"));
            a.conv_out = reinterpret_cast<float*>(snap_conv);
            a.state_out = reinterpret_cast<float*>(snap_state);
            a.T = M;
            a.n_snap = M;
            a.proj_stride = ch;
            a.out_stride = ch;
            a.conv_slot_stride = ch * 9u;
            a.state_slot_stride = ch * vjling::kKdaHeadDim;
            b.self(self, d, d.grid_x, true, a);
        }
    } else if (starts_with(d.symbol, "vj_ling_kda_post_")) {
        st::KdaPostArgs a{};
        if (load(&a)) {
            VerifyStep& s = b.kernel(env.k.quant, (M * (a.k / 32u) + 7u) / 8u * 256u, 1u, true, "vj_vm_quant_batch_kernel");
            for (uint64_t p : {b.row(a.y, 4ull * a.k, 0, "KDA output"), b.q(), b.sc()}) VerifyBuilder::arg(s, p);
            for (uint32_t v : {M, a.k, 0u}) VerifyBuilder::arg(s, v);
            b.gemm(w4, a.w, a.ws, b.q(), b.sc(), b.row(a.partial, 4ull * a.rows, 0, "attn_output"), a.rows, a.k, M, true);
            b.all_reduce();
            b.add(a.partial, a.hidden, a.hidden, a.rows);
        }
    } else if (starts_with(d.symbol, "vj_ling_ffn_pre_")) {
        st::FfnPreArgs a{};
        if (load(&a)) {
            if (a.rbf16 == 2u) return no(why, "verify: the VEGAJET_ROUTER_Q8 router is M=1 only");
            const uint32_t n = a.d;
            const float* src = a.hidden;
            if (a.hout) {
                if (!a.delta) b.fail("a fold without a delta");
                b.add(a.delta, a.hidden, a.hout, n);
                src = a.hout;
            } else if (a.delta) {
                b.fail("a delta that is normalised but never folded");
            }
            const uint64_t q = a.fn_q ? b.row(a.fn_q, n, 0, "FFN input codes") : b.q();
            const uint64_t sc = a.fn_sc ? b.row(a.fn_sc, n / 32u * 4u, 0, "FFN input scales") : b.sc();
            b.rms(b.row(src, 4ull * n, 0, "residual"), a.norm_w, a.rrows ? b.fr() : 0, q, sc, n, a.eps);
            if (a.rrows) {  // vj_vm_gemm_{f32,bf16}_kernel(w, x, bias, y, rows, cols, M)
                VerifyStep& s = b.kernel(a.rbf16 ? env.k.gemm_bf16 : env.k.gemm_f32, (a.rrows + 63u) / 64u * 256u,
                                         (M + 31u) / 32u, true, a.rbf16 ? "vj_vm_gemm_bf16_kernel" : "vj_vm_gemm_f32_kernel");
                for (uint64_t p : {va_of(a.rw), b.fr(), uint64_t(0), b.row(a.logits, 4ull * a.rrows, 0, "router logits")})
                    VerifyBuilder::arg(s, p);
                for (uint32_t v : {a.rrows, n, M}) VerifyBuilder::arg(s, v);
            }
            b.gemm(w4, a.gw, a.gs, q, sc, b.row(a.gy, 4ull * a.grows, 0, "shared gate"), a.grows, n, M, a.rrows == 0);
            b.gemm(w4, a.uw, a.us, q, sc, b.row(a.uy, 4ull * a.urows, 0, "shared up"), a.urows, n, M, false);
            // The fused top-8 tail elects its work-group with one arrival counter per launch: M tokens use the
            // standalone router kernel (one work-group per token), the selection the fused copy reproduces.
            if (a.ids) b.router(a.logits, a.rbias, a.ids, a.wt, a.rnorm_w, a.rscale);
        }
    } else if (d.symbol == "vj_ling_group_router_top8_kernel") {
        vjling::RouterArgs a{};
        if (load(&a)) b.router(a.logits, a.bias, a.ids, a.weights, a.norm_w, a.w_scale);
    } else if (starts_with(d.symbol, "vj_ling_kq_gu_q8_")) {
        vjling::VjLingKqGuQ8Args a{};
        if (load(&a))
            for (uint32_t m = 0; m < M; ++m) {
                auto t = a;
                t.ids = reinterpret_cast<const int32_t*>(b.row(a.ids, 4ull * a.nslots, m, "expert ids"));
                t.xq = reinterpret_cast<const int8_t*>(b.row(a.xq, a.k, m, "expert input codes"));
                t.xd = reinterpret_cast<const float*>(b.row(a.xd, a.k / 32u * 4u, m, "expert input scales"));
                t.out_q8 = reinterpret_cast<int8_t*>(b.row(a.out_q8, uint64_t(a.nslots) * a.q8_stride, m, "expert codes"));
                t.out_d = reinterpret_cast<float*>(b.row(a.out_d, 4ull * a.nslots * a.d_stride, m, "expert scales"));
                b.self(self, d, d.grid_x, m == 0, t);
            }
    } else if (starts_with(d.symbol, "vj_ling_kq_gu_")) {
        vjling::VjLingKqGuArgs a{};
        if (load(&a))
            for (uint32_t m = 0; m < M; ++m) {
                auto t = a;
                t.ids = reinterpret_cast<const int32_t*>(b.row(a.ids, 4ull * a.nslots, m, "expert ids"));
                t.xq = reinterpret_cast<const int8_t*>(b.row(a.xq, a.k, m, "expert input codes"));
                t.xd = reinterpret_cast<const float*>(b.row(a.xd, a.k / 32u * 4u, m, "expert input scales"));
                t.mid = reinterpret_cast<float*>(b.row(a.mid, 4ull * a.nslots * a.mid_stride, m, "expert mid"));
                b.self(self, d, d.grid_x, m == 0, t);
            }
    } else if (d.symbol == "vj_ling_kq_requant") {
        vjling::VjLingKqRequantArgs a{};
        if (load(&a))
            for (uint32_t m = 0; m < M; ++m) {
                auto t = a;
                t.mid = reinterpret_cast<const float*>(b.row(a.mid, 4ull * a.nslots * a.stride, m, "expert mid"));
                t.out_q8 = reinterpret_cast<int8_t*>(b.row(a.out_q8, uint64_t(a.nslots) * a.stride, m, "expert codes"));
                t.out_d = reinterpret_cast<float*>(b.row(a.out_d, 4ull * a.nslots * (a.rows / 32u), m, "expert scales"));
                b.self(self, d, d.grid_x, m == 0, t);
            }
    } else if (starts_with(d.symbol, "vj_ling_kq_down_")) {
        vjling::VjLingKqDownArgs a{};
        if (load(&a))
            for (uint32_t m = 0; m < M; ++m) {
                auto t = a;
                t.ids = reinterpret_cast<const int32_t*>(b.row(a.ids, 4ull * a.nslots, m, "expert ids"));
                t.mid_q8 = reinterpret_cast<const int8_t*>(b.row(a.mid_q8, uint64_t(a.nslots) * a.mid_stride, m, "expert codes"));
                t.mid_d = reinterpret_cast<const float*>(b.row(a.mid_d, 4ull * a.nslots * a.mid_d_stride, m, "expert scales"));
                t.out = reinterpret_cast<float*>(b.row(a.out, 4ull * a.nslots * a.d_model, m, "expert output"));
                b.self(self, d, d.grid_x, m == 0, t);
            }
    } else if (starts_with(d.symbol, "vj_ling_ffn_post_")) {
        st::FfnPostArgs a{};
        if (load(&a)) {
            // act_mul_q8 of the interpreter: the batched activation kernel has no SiluClampPost form
            VerifyStep& act = b.interp();
            for (uint32_t m = 0; m < M; ++m) {
                vm::VjVmOpDesc o{};
                o.opcode = vm::ActMulQ8;
                o.rows = 1;
                o.cols = a.inner;
                o.ptr0 = b.row(a.gy, 4ull * a.inner, m, "shared gate");
                o.ptr1 = b.row(a.uy, 4ull * a.inner, m, "shared up");
                o.ptr2 = b.q() + uint64_t(m) * a.inner;
                o.ptr3 = b.sc() + uint64_t(m) * (a.inner / 32u) * 4u;
                if (a.clamp > 0.0f) {
                    o.flags = vm::SiluClampPost;
                    o.eps = a.clamp;
                }
                act.ops.push_back(o);
            }
            const uint64_t part = b.row(a.partial, 4ull * a.rows, 0, "FFN partial");
            (void)b.row(a.hout, 4ull * a.rows, 0, "FFN block output");
            b.gemm(w4, a.dw, a.ds, b.q(), b.sc(), part, a.rows, a.inner, M, true);
            if (a.top_k) {  // (x, shared, w, y, M, k, cols): element-wise over y, so y may be the shared operand
                VerifyStep& s = b.kernel(env.k.moe_combine, static_cast<uint32_t>((uint64_t(M) * a.rows + 255u) / 256u) * 256u,
                                         1u, true, "vj_vm_batch_moe_combine_kernel");
                for (uint64_t p : {b.row(a.ed, 4ull * a.top_k * a.rows, 0, "expert output"), part,
                                   b.row(a.wt, 4ull * a.top_k, 0, "expert weights"), part})
                    VerifyBuilder::arg(s, p);
                for (uint32_t v : {M, a.top_k, a.rows}) VerifyBuilder::arg(s, v);
            }
            b.all_reduce();
        }
    } else if (starts_with(d.symbol, "vj_ling_mla_")) {
        // Straight-line W4 MLA phases (VJ_LING_W4_MLA_STRAIGHT): token m of every per-token arena value lives at its
        // M = 1 address + m * width; weights, KV caches, page / RoPE tables and the Split-KV workspace stay shared.
        st::MlaW4MArgs am{};
        const uint64_t ko = b.fused(d.symbol + "_m");
        if (!ko) return no(why, "verify: " + d.symbol + ": its M-token kernel " + d.symbol + "_m is not loaded");
        if (!load(&am.p)) return no(why, "verify: " + d.symbol + ": " + b.bad);
        am.M = M;
        auto& p = am.p;
        const auto row = [&](uint64_t va, uint64_t bytes, const char* what) -> uint64_t {
            if (!va) return 0ull;
            return b.row(reinterpret_cast<const void*>(va), bytes, 0, what);
        };
        if (d.symbol == "vj_ling_mla_proj_w4") {
            if (!p.hidden || !p.gate || !p.d || (p.d & 31u) || p.d > st::kMaxD)
                return no(why, "verify: " + d.symbol + ": hidden / norm gamma / d are required");
            if (p.delta && !p.hout) return no(why, "verify: " + d.symbol + ": a fold delta needs its hout destination");
            p.hidden = row(p.hidden, 4ull * p.d, "MLA hidden");
            p.delta = row(p.delta, 4ull * p.d, "MLA residual delta");
            p.hout = row(p.hout, 4ull * p.d, "MLA residual fold");
            uint32_t blocks = 0;
            for (uint32_t i = 0; i < 5u; ++i) {
                auto& q = p.proj[i];
                if (!q.w || !q.ws || !q.rows || !q.cols || (q.cols & 31u) || q.cols != p.d)
                    return no(why, "verify: " + d.symbol + ": projection " + std::to_string(i) + " is malformed");
                q.y = row(q.y, 4ull * q.rows, "MLA projection output");
                blocks += st::verify_blocks(q.rows);
            }
            if (!b.bad.empty()) return no(why, "verify: " + d.symbol + ": " + b.bad);
            b.fused_step(ko, st::verify_grid(blocks, kCus), 1u, kWg, true, am);
            return true;
        }
        if (d.symbol == "vj_ling_mla_post_w4") {
            if (!p.kv_norm_gamma || !p.kvl || !p.kvn || !p.qn || !p.qp || !p.kpe || !p.qa || !p.kb ||
                !p.rope_invf || !p.cache_k || !p.cache_v)
                return no(why, "verify: " + d.symbol + ": an unbound kv / rope / absorb operand");
            if (!p.heads || !p.kv_lora || (p.kv_lora & 31u) || p.kv_lora > st::kMaxKvW4 || !p.nope ||
                (p.nope & 31u) || !p.rope || (p.rope & 1u) || p.rope > st::kMaxRopeW4 || !p.page_tokens)
                return no(why, "verify: " + d.symbol + ": malformed kv / rope / absorb geometry");
            p.kvl = row(p.kvl, 4ull * p.kv_lora, "MLA kv latent");
            p.kvn = row(p.kvn, 4ull * p.kv_lora, "MLA kv normalised");
            p.kpe = row(p.kpe, 4ull * p.rope, "MLA rotary key");
            p.qn = row(p.qn, 4ull * p.heads * p.nope, "MLA q_nope");
            p.qp = row(p.qp, 4ull * p.heads * p.rope, "MLA q_rot");
            p.qa = row(p.qa, 4ull * p.heads * p.kv_lora, "MLA absorbed query");
            if (!b.bad.empty()) return no(why, "verify: " + d.symbol + ": " + b.bad);
            const uint32_t blocks = st::verify_blocks(static_cast<uint32_t>(static_cast<uint64_t>(p.heads) * p.kv_lora));
            b.fused_step(ko, st::verify_grid(blocks, kCus), 1u, kWg, true, am);
            return true;
        }
        if (d.symbol == "vj_ling_mla_latent_w4") {
            if (!p.lat_query || !p.lat_rot_query || !p.lat_latent || !p.lat_vb || !p.lat_out || !p.lat_ws)
                return no(why, "verify: " + d.symbol + ": an unbound latent-attention operand");
            if (!p.lat_heads || p.lat_heads > 240u || !p.lat_rank || (p.lat_rank & 63u) || p.lat_rank > 512u ||
                !p.lat_rot_dim || (p.lat_rot_dim & 1u) || p.lat_rot_dim > 64u || !p.lat_out_dim || !(p.lat_scale > 0.0f))
                return no(why, "verify: " + d.symbol + ": malformed latent-attention geometry");
            p.lat_query = row(p.lat_query, 4ull * p.lat_heads * p.lat_rank, "MLA absorbed query");
            p.lat_rot_query = row(p.lat_rot_query, 4ull * p.lat_heads * p.lat_rot_dim, "MLA rot query");
            p.lat_out = row(p.lat_out, 4ull * p.lat_heads * p.lat_out_dim, "MLA latent output");
            if (!b.bad.empty()) return no(why, "verify: " + d.symbol + ": " + b.bad);
            b.fused_step(ko, 240u, 1u, st::kThreads, true, am);
            return true;
        }
        if (d.symbol == "vj_ling_mla_out_w4") {
            if (!p.o_va || !p.gt_va || !p.attn_out_w || !p.attn_out_ws || !p.attn_out_y)
                return no(why, "verify: " + d.symbol + ": an unbound gate / attn_output operand");
            if (!p.attn_out_rows || !p.attn_out_cols || (p.attn_out_cols & 31u) || p.attn_out_cols > st::kMaxAttrW4 ||
                !p.v_head_dim || (p.attn_out_cols % p.v_head_dim))
                return no(why, "verify: " + d.symbol + ": malformed attn_output geometry");
            const uint32_t heads = p.attn_out_cols / p.v_head_dim;
            p.o_va = row(p.o_va, 4ull * p.attn_out_cols, "MLA attention output");
            p.gt_va = row(p.gt_va, 4ull * heads, "MLA head gate");
            p.attn_out_y = row(p.attn_out_y, 4ull * p.attn_out_rows, "MLA attn_output");
            if (!b.bad.empty()) return no(why, "verify: " + d.symbol + ": " + b.bad);
            b.fused_step(ko, st::verify_grid(st::verify_blocks(p.attn_out_rows), kCus), 1u, kWg, true, am);
            return true;
        }
        return no(why, "verify: " + d.symbol + ": no M-token form");
    } else {
        b.fail("no M-token form");
    }
    if (!b.bad.empty()) return no(why, "verify: " + d.symbol + ": " + b.bad);
    return true;
}

// ---------------------------------------------------------------------------------------------------------
// Straight-line W4 MLA phases (ops/kernels/vj_ling_mla_w4.hip, VJ_LING_W4_MLA_STRAIGHT): four packers over
// one by-value MlaW4Args. A dense projection is the VJ_Q4_DOT8 image (nibble plane rows*cols/2, FP16 scales);
// attn_k_b / attn_v_b are compact FP16 rows. Every phase is one dispatch with no in-grid barrier.
// ---------------------------------------------------------------------------------------------------------
static bool mla_common_check(const vjling::straight::MlaW4Args& in, Dispatch* out, std::string* why, const char* who) {
    if (!out) return no(why, std::string(who) + ": null dispatch");
    if (!in.hidden && !in.proj[0].w && !in.kvn && !in.lat_vb && !in.o_va)
        return no(why, std::string(who) + ": empty MLA descriptor");
    (void)in;
    return true;
}
static uint32_t mla_max_rows(const vjling::straight::MlaW4Args& in) {
    uint32_t m = 0;
    for (uint32_t i = 0; i < 5u; ++i) m = in.proj[i].rows > m ? in.proj[i].rows : m;
    return m;
}
bool pack_mla_proj_w4(const vjling::straight::MlaW4Args& in, Dispatch* out, std::string* why) {
    if (!mla_common_check(in, out, why, "mla_proj_w4")) return false;
    if (!in.hidden || !in.gate || !in.d || (in.d & 31u) || in.d > vjling::straight::kMaxD)
        return no(why, "mla_proj_w4: hidden / norm gamma / d (multiple of 32, <= 2560) are required");
    if (in.delta && !in.hout) return no(why, "mla_proj_w4: a fold delta needs its hout destination");
    if (in.hout && in.hout == in.hidden) return no(why, "mla_proj_w4: hout must not alias hidden");
    const uint32_t max_rows = mla_max_rows(in);
    if (!max_rows) return no(why, "mla_proj_w4: no projection rows");
    uint64_t seen = 0;
    for (uint32_t i = 0; i < 5u; ++i) {
        const auto& p = in.proj[i];
        if (!p.w || !p.ws || !p.y || !p.rows || !p.cols || (p.cols & 31u) || p.cols != in.d)
            return no(why, "mla_proj_w4: projection " + std::to_string(i) + " is unbound or has the wrong width");
        seen |= 1ull << (p.rows & 63u);
    }
    (void)seen;
    out->symbol = "vj_ling_mla_proj_w4";
    out->object = "vj_ling_mla_w4.hsaco";
    out->wg_x = 256u;
    out->grid_x = vjling::straight::mla_proj_grid(max_rows) * 256u;
    out->grid_y = 1u;
    put(out, in);
    return true;
}
bool pack_mla_post_w4(const vjling::straight::MlaW4Args& in, Dispatch* out, std::string* why) {
    if (!in.kv_norm_gamma || !in.kvl || !in.kvn || !in.qn || !in.qp || !in.kpe || !in.qa || !in.kb ||
        !in.rope_invf || !in.cache_k || !in.cache_v)
        return no(why, "mla_post_w4: an unbound kv / rope / absorb operand");
    if (!in.heads || !in.kv_lora || (in.kv_lora & 31u) || in.kv_lora > vjling::straight::kMaxKvW4)
        return no(why, "mla_post_w4: heads and a 32-aligned kv_lora <= 512 are required");
    if (!in.nope || (in.nope & 31u)) return no(why, "mla_post_w4: nope must be a multiple of 32");
    if (!in.rope || (in.rope & 1u) || in.rope > vjling::straight::kMaxRopeW4)
        return no(why, "mla_post_w4: rope must be even and <= 64");
    if (!in.page_tokens) return no(why, "mla_post_w4: no page_tokens");
    out->symbol = "vj_ling_mla_post_w4";
    out->object = "vj_ling_mla_w4.hsaco";
    out->wg_x = 256u;
    out->grid_x = vjling::straight::mla_post_grid(in.heads, in.kv_lora) * 256u;
    out->grid_y = 1u;
    put(out, in);
    return true;
}
bool pack_mla_latent_w4(const vjling::straight::MlaW4Args& in, Dispatch* out, std::string* why) {
    if (!in.lat_query || !in.lat_rot_query || !in.lat_latent || !in.lat_vb || !in.lat_out || !in.lat_ws)
        return no(why, "mla_latent_w4: an unbound latent-attention operand");
    if (!in.lat_heads || in.lat_heads > 240u) return no(why, "mla_latent_w4: lat_heads must be 1..240");
    if (!in.lat_rank || (in.lat_rank & 63u) || in.lat_rank > 512u)
        return no(why, "mla_latent_w4: lat_rank must be a multiple of 64 and <= 512");
    if (!in.lat_rot_dim || (in.lat_rot_dim & 1u) || in.lat_rot_dim > 64u)
        return no(why, "mla_latent_w4: lat_rot_dim must be even and <= 64");
    if (!in.lat_out_dim) return no(why, "mla_latent_w4: lat_out_dim is zero");
    if (!(in.lat_scale > 0.0f)) return no(why, "mla_latent_w4: lat_scale must be positive");
    out->symbol = "vj_ling_mla_latent_w4";
    out->object = "vj_ling_mla_w4.hsaco";
    out->wg_x = 256u;
    out->grid_x = 240u * 256u;
    out->grid_y = 1u;
    put(out, in);
    return true;
}
bool pack_mla_out_w4(const vjling::straight::MlaW4Args& in, Dispatch* out, std::string* why) {
    if (!in.o_va || !in.gt_va || !in.attn_out_w || !in.attn_out_ws || !in.attn_out_y)
        return no(why, "mla_out_w4: an unbound gate / attn_output operand");
    if (!in.attn_out_rows || !in.attn_out_cols || (in.attn_out_cols & 31u) ||
        in.attn_out_cols > vjling::straight::kMaxAttrW4)
        return no(why, "mla_out_w4: attn_output rows and a 32-aligned cols <= 4096 are required");
    if (!in.v_head_dim || (in.attn_out_cols % in.v_head_dim))
        return no(why, "mla_out_w4: v_head_dim must divide attn_out_cols");
    out->symbol = "vj_ling_mla_out_w4";
    out->object = "vj_ling_mla_w4.hsaco";
    out->wg_x = 256u;
    out->grid_x = vjling::straight::mla_out_grid(in.attn_out_rows) * 256u;
    out->grid_y = 1u;
    put(out, in);
    return true;
}

// =============================================================================================================
// Fused straight-line epilogue folds (ops/kernels/vj_ling_epilogue.hip). The by-value kernarg structs below
// mirror vjep::SwiGluArgs / vjep::MlaGateArgs in that kernel byte for byte (48 B, offsets pinned below).
// =============================================================================================================
namespace vjep {

enum : uint32_t {
    kFlagGeGlu         = 1u << 0,
    kFlagSwigluClamp   = 1u << 1,
    kFlagSiluClampPost = 1u << 2,
    kFlagGatePerRow    = 1u << 3,
};

struct SwiGluArgs {
    const float* gate;    //   0  [rows][cols]
    const float* up;      //   8  [rows][cols]
    int8_t*      q;       //  16  [rows][cols]
    float*       sc;      //  24  [rows][cols/32]
    uint32_t     rows;    //  32
    uint32_t     cols;    //  36
    uint32_t     flags;   //  40
    float        limit;   //  44
};
static_assert(sizeof(SwiGluArgs) == 48, "SwiGluArgs kernarg ABI");
static_assert(offsetof(SwiGluArgs, gate) == 0 && offsetof(SwiGluArgs, up) == 8 && offsetof(SwiGluArgs, q) == 16 &&
              offsetof(SwiGluArgs, sc) == 24 && offsetof(SwiGluArgs, rows) == 32 && offsetof(SwiGluArgs, cols) == 36 &&
              offsetof(SwiGluArgs, flags) == 40 && offsetof(SwiGluArgs, limit) == 44, "SwiGluArgs field offsets");

struct MlaGateArgs {
    const float* o;       //   0  [rows][cols]
    const float* gt;      //   8  [rows][cols] or [rows] (kFlagGatePerRow)
    int8_t*      q;       //  16  [rows][cols]
    float*       sc;      //  24  [rows][cols/32]
    uint32_t     rows;    //  32
    uint32_t     cols;    //  36
    uint32_t     flags;   //  40
    uint32_t     pad;     //  44
};
static_assert(sizeof(MlaGateArgs) == 48, "MlaGateArgs kernarg ABI");
static_assert(offsetof(MlaGateArgs, o) == 0 && offsetof(MlaGateArgs, gt) == 8 && offsetof(MlaGateArgs, q) == 16 &&
              offsetof(MlaGateArgs, sc) == 24 && offsetof(MlaGateArgs, rows) == 32 && offsetof(MlaGateArgs, cols) == 36 &&
              offsetof(MlaGateArgs, flags) == 40 && offsetof(MlaGateArgs, pad) == 44, "MlaGateArgs field offsets");

constexpr uint32_t kThreads = 256u;
constexpr uint32_t kSubs    = 8u;  // 32-lane subgroups per work-group

}  // namespace vjep

static_assert(kEpilogueGeGlu == vjep::kFlagGeGlu && kEpilogueSwigluClamp == vjep::kFlagSwigluClamp &&
              kEpilogueSiluClampPost == vjep::kFlagSiluClampPost && kEpilogueGatePerRow == vjep::kFlagGatePerRow,
              "host epilogue flag mirrors must match ops/kernels/vj_ling_epilogue.hip");

uint32_t epilogue_work_groups(uint32_t rows, uint32_t cols) {
    if (!rows || !cols || (cols % 32u) != 0u) return 0u;
    const uint64_t nblk = uint64_t(rows) * (cols / 32u);
    const uint64_t wg = (nblk + vjep::kSubs - 1u) / vjep::kSubs;
    if (!wg || wg * vjep::kThreads > 0xffffffffull) return 0u;
    return static_cast<uint32_t>(wg);
}

bool pack_epilogue_swiglu_q8(const EpilogueSwiGluIn& in, Dispatch* out, std::string* why) {
    if (!in.gate || !in.up || !in.q || !in.sc) return no(why, "epilogue_swiglu: an unbound operand");
    if (!in.rows || !in.cols) return no(why, "epilogue_swiglu: rows and cols must be non-zero");
    if ((in.cols & 31u) != 0u)
        return no(why, "epilogue_swiglu: cols must be a multiple of 32 (got " + std::to_string(in.cols) + ")");
    if ((in.gate & 3) || (in.up & 3) || (in.sc & 3))
        return no(why, "epilogue_swiglu: a misaligned float operand");
    constexpr uint32_t kKnown = kEpilogueGeGlu | kEpilogueSwigluClamp | kEpilogueSiluClampPost;
    if (in.flags & ~kKnown)
        return no(why, "epilogue_swiglu: unsupported flag bits " + std::to_string(in.flags & ~kKnown));
    if ((in.flags & (kEpilogueSwigluClamp | kEpilogueSiluClampPost)) && !(in.limit > 0.0f))
        return no(why, "epilogue_swiglu: a clamp flag needs a positive limit");
    const uint64_t elems = uint64_t(in.rows) * in.cols;
    const uint64_t blocks = uint64_t(in.rows) * (in.cols / 32u);
    if (in.q_bytes < elems)
        return no(why, "epilogue_swiglu: the Q8_1 payload is narrower than rows * cols");
    if (in.sc_bytes < blocks * 4u)
        return no(why, "epilogue_swiglu: the scale output is narrower than rows * cols/32 * 4 B");
    const uint32_t wgs = epilogue_work_groups(in.rows, in.cols);
    if (!wgs) return no(why, "epilogue_swiglu: the shape overflows the work-item grid");
    vjep::SwiGluArgs a{};
    a.gate = reinterpret_cast<const float*>(in.gate);
    a.up = reinterpret_cast<const float*>(in.up);
    a.q = reinterpret_cast<int8_t*>(in.q);
    a.sc = reinterpret_cast<float*>(in.sc);
    a.rows = in.rows;
    a.cols = in.cols;
    a.flags = in.flags;
    a.limit = in.limit;
    out->symbol = "vj_epilogue_swiglu_q8";
    out->object = "vj_ling_epilogue.hsaco";
    out->wg_x = vjep::kThreads;
    out->grid_x = wgs * vjep::kThreads;
    out->grid_y = 1;
    put(out, a);
    return true;
}

bool pack_epilogue_mla_gate_q8(const EpilogueMlaGateIn& in, Dispatch* out, std::string* why) {
    if (!in.o || !in.gt || !in.q || !in.sc) return no(why, "epilogue_mla_gate: an unbound operand");
    if (!in.rows || !in.cols) return no(why, "epilogue_mla_gate: rows and cols must be non-zero");
    if ((in.cols & 31u) != 0u)
        return no(why, "epilogue_mla_gate: cols must be a multiple of 32 (got " + std::to_string(in.cols) + ")");
    if ((in.o & 3) || (in.gt & 3) || (in.sc & 3))
        return no(why, "epilogue_mla_gate: a misaligned float operand");
    const uint64_t elems = uint64_t(in.rows) * in.cols;
    const uint64_t blocks = uint64_t(in.rows) * (in.cols / 32u);
    if (in.q_bytes < elems)
        return no(why, "epilogue_mla_gate: the Q8_1 payload is narrower than rows * cols");
    if (in.sc_bytes < blocks * 4u)
        return no(why, "epilogue_mla_gate: the scale output is narrower than rows * cols/32 * 4 B");
    const uint32_t wgs = epilogue_work_groups(in.rows, in.cols);
    if (!wgs) return no(why, "epilogue_mla_gate: the shape overflows the work-item grid");
    vjep::MlaGateArgs a{};
    a.o = reinterpret_cast<const float*>(in.o);
    a.gt = reinterpret_cast<const float*>(in.gt);
    a.q = reinterpret_cast<int8_t*>(in.q);
    a.sc = reinterpret_cast<float*>(in.sc);
    a.rows = in.rows;
    a.cols = in.cols;
    a.flags = in.gate_per_row ? kEpilogueGatePerRow : 0u;
    a.pad = 0u;
    out->symbol = "vj_epilogue_mla_gate_q8";
    out->object = "vj_ling_epilogue.hsaco";
    out->wg_x = vjep::kThreads;
    out->grid_x = wgs * vjep::kThreads;
    out->grid_y = 1;
    put(out, a);
    return true;
}

namespace {

using vmplan::ActivationLayout;
using vmplan::Kernel;
using vmplan::Launch;
using vmplan::TokenPlan;

// Non-barrier op indices of a launch, in program order.
std::vector<size_t> ops_without_barriers(const Launch& l) {
    std::vector<size_t> at;
    for (size_t k = 0; k < l.ops.size(); ++k)
        if (l.ops[k] != vm::GridBarrier) at.push_back(k);
    return at;
}

std::string role_at(const Launch& l, size_t k) { return k < l.roles.size() ? l.roles[k] : std::string(); }
std::string io_at(const Launch& l, size_t k) { return k < l.io.size() ? l.io[k] : std::string(); }

// Split "w1,w2<r1,r2" into its write and read lists (empty strings = malformed).
void split_io(const std::string& io, std::vector<std::string>* w, std::vector<std::string>* r) {
    w->clear();
    r->clear();
    const size_t lt = io.find('<');
    const std::string lhs = io.substr(0, lt);
    if (lt == std::string::npos) {
        if (!lhs.empty()) w->push_back(lhs);
        return;
    }
    const std::string rhs = io.substr(lt + 1);
    size_t b = 0;
    while (b <= lhs.size()) {
        const size_t e = lhs.find(',', b);
        w->push_back(lhs.substr(b, e == std::string::npos ? std::string::npos : e - b));
        if (e == std::string::npos) break;
        b = e + 1;
    }
    b = 0;
    while (b <= rhs.size()) {
        const size_t e = rhs.find(',', b);
        r->push_back(rhs.substr(b, e == std::string::npos ? std::string::npos : e - b));
        if (e == std::string::npos) break;
        b = e + 1;
    }
}

std::string join_io(const std::vector<std::string>& w, const std::vector<std::string>& r) {
    std::string out;
    for (size_t i = 0; i < w.size(); ++i) out += (i ? "," : "") + w[i];
    out += "<";
    for (size_t i = 0; i < r.size(); ++i) out += (i ? "," : "") + r[i];
    return out;
}

// "w1,w2<r1,r2" with every read replaced by one value (the fused kernel stages that vector itself, so it no longer
// reads the Q8_1 codes / FP32 copy the bytecode stored).
std::string reads_only(const std::string& io, const std::string& value) {
    std::vector<std::string> w, r;
    split_io(io, &w, &r);
    return join_io(w, {value});
}

// "w1,w2<r1,r2" with the value `from` replaced by `to` on both sides (a residual rename).
std::string rename_value(const std::string& io, const std::string& from, const std::string& to) {
    std::vector<std::string> w, r;
    split_io(io, &w, &r);
    for (auto& v : w)
        if (v == from) v = to;
    for (auto& v : r)
        if (v == from) v = to;
    return join_io(w, r);
}

// Every parallel vector is kept the same length as `ops`; activation_layout / flags are optional and stay optional
// (vmplan::activation_layout_malformed refuses a short one).
void add_op(Launch* l, vm::Opcode op, const std::string& role, const std::string& io,
            ActivationLayout layout = ActivationLayout::Unknown, uint32_t flags = 0u) {
    l->ops.push_back(op);
    l->roles.push_back(role);
    l->io.push_back(io);
    if (!l->activation_layout.empty()) l->activation_layout.push_back(layout);
    if (!l->flags.empty()) l->flags.push_back(flags);
}

void new_phase(Launch* l) {
    if (l->ops.empty()) return;
    add_op(l, vm::GridBarrier, std::string(), std::string());
}

bool is_gemv_role(const Launch& l, size_t k, const char* role) { return l.ops[k] == vm::GemvQ8Dp4a && role_at(l, k) == role; }

// This launch declares a write of `$x` (a block output landing in the residual delta row).
bool writes_x(const Launch& l) {
    for (const auto& io : l.io) {
        std::vector<std::string> w, r;
        split_io(io, &w, &r);
        for (const auto& v : w)
            if (v == "$x") return true;
    }
    return false;
}

// Appends the LingKdaPost launch `post` to the Kernel::Kda launch `k` in front of it, making it one LingKdaRecurPost
// launch. False (k untouched) unless `k` is the [GdnConv x3 | KdaDelta | GatedNorm] recurrence whose output `post`
// quantizes.
bool merge_recur_post(Launch* k, const Launch& post) {
    if (k->kernel != Kernel::Kda || k->layer != post.layer) return false;
    const std::vector<size_t> at = ops_without_barriers(*k), pt = ops_without_barriers(post);
    if (at.size() != 5 || pt.size() != 4 || k->ops[at[0]] != vm::GdnConv || k->ops[at[1]] != vm::GdnConv ||
        k->ops[at[2]] != vm::GdnConv || k->ops[at[3]] != vm::KdaDelta || k->ops[at[4]] != vm::GatedNorm)
        return false;
    std::vector<std::string> w, r, proj;  // q, k, v, fa, be, ga
    for (size_t i = 0; i < 3; ++i) {
        split_io(io_at(*k, at[i]), &w, &r);
        if (r.size() != 1) return false;
        proj.push_back(r[0]);
    }
    split_io(io_at(*k, at[3]), &w, &r);
    if (r.size() != 5) return false;
    proj.push_back(r[3]);
    proj.push_back(r[4]);
    split_io(io_at(*k, at[4]), &w, &r);
    if (w.size() != 1 || r.size() != 2) return false;
    proj.push_back(r[1]);
    const std::string gn = w[0];
    split_io(io_at(post, pt[0]), &w, &r);
    if (r.size() != 1 || r[0] != gn) return false;

    Launch n = *k;
    n.kernel = Kernel::LingKdaRecurPost;
    if (!post.flags.empty() && n.flags.empty()) n.flags.resize(n.ops.size(), 0u);
    if (!post.activation_layout.empty() && n.activation_layout.empty())
        n.activation_layout.resize(n.ops.size(), ActivationLayout::Unknown);
    new_phase(&n);
    for (size_t i = 0; i < post.ops.size(); ++i)
        add_op(&n, post.ops[i], role_at(post, i), io_at(post, i), vmplan::activation_layout_at(post, i),
               i < post.flags.size() ? post.flags[i] : 0u);
    // Keep the projections live to the end of the dispatch (see ling_straight_rewrite's fuse_recur_post).
    for (const auto& v : proj) n.io.back() += "," + v;
    *k = std::move(n);
    return true;
}

// Pulls the LingKdaPre launch `pre` into the LingKdaRecurPost launch `rp` right after it: one LingKdaFull launch. False
// (both untouched) unless `rp` consumes exactly the six projections `pre` writes.
bool merge_kda_full(Launch* pre, const Launch& rp) {
    if (pre->kernel != Kernel::LingKdaPre || rp.kernel != Kernel::LingKdaRecurPost || pre->layer != rp.layer) return false;
    const std::vector<size_t> a = ops_without_barriers(*pre), b = ops_without_barriers(rp);
    if (a.size() != 7 || b.size() != 9) return false;
    std::vector<std::string> w, r, made, used;   // q, k, v, fa, ga, be
    for (size_t i = 1; i < 7; ++i) {
        split_io(io_at(*pre, a[i]), &w, &r);
        if (w.size() != 1) return false;
        made.push_back(w[0]);
    }
    for (size_t i = 0; i < 3; ++i) {
        split_io(io_at(rp, b[i]), &w, &r);
        used.push_back(r[0]);
    }
    split_io(io_at(rp, b[3]), &w, &r);
    const std::string be = r[4];
    used.push_back(r[3]);
    split_io(io_at(rp, b[4]), &w, &r);
    used.push_back(r[1]);
    used.push_back(be);
    if (made != used) return false;

    Launch n = *pre;
    n.kernel = Kernel::LingKdaFull;
    if (!rp.flags.empty() && n.flags.empty()) n.flags.resize(n.ops.size(), 0u);
    if (!rp.activation_layout.empty() && n.activation_layout.empty())
        n.activation_layout.resize(n.ops.size(), ActivationLayout::Unknown);
    new_phase(&n);
    for (size_t i = 0; i < rp.ops.size(); ++i) {
        std::string io = io_at(rp, i);
        // attn_output, ArTile, residual add: `$x` is also the fold's input in this dispatch, so the partial moves to `ao`
        // (nothing reads `$x` after the residual add: ling_straight_rewrite's pending_x)
        if (i >= b[6]) io = rename_value(io, "$x", "ao");
        if (rp.ops[i] == vm::GridBarrier) new_phase(&n);
        else add_op(&n, rp.ops[i], role_at(rp, i), io, vmplan::activation_layout_at(rp, i), i < rp.flags.size() ? rp.flags[i] : 0u);
    }
    *pre = std::move(n);
    return true;
}

// The other residual row of the two-row rotation.
const char* other_residual(const std::string& acc) { return acc == "$res" ? "$res2" : "$res"; }

}  // namespace

bool ling_straight_rewrite(vmplan::TokenPlan* plan, bool fuse_kda, bool fuse_ffn, std::string* why,
                           std::vector<std::string>* log, bool fuse_router, bool fuse_recur_post,
                           bool fuse_kda_full) {
    namespace st = vjling::straight;
    TokenPlan& p = *plan;
    const auto note = [&](const std::string& s) {
        if (log) log->push_back(s);
    };
    // The residual stream of the M = 1 plan: the host writes $x (the embedding row) and $res (zeros) before the
    // first launch, every block folds its output in. A fused fold needs a destination that is neither input, so the
    // rewrite alternates $res / $res2; a bytecode ArResRmsQ8 still folds in place (one work-group, a GridBarrier).
    std::string acc = "$res";
    // "$x holds a block output that is not part of `acc` yet". The host sets it (the embedding row), the fused KDA
    // post clears it (its residual add consumes the mixer output), a bytecode ArResRmsQ8 clears it (it folds), and
    // every launch that writes $x sets it again. A fused fold is only legal while it is set; a norm that must not
    // fold (an MoE block right after a fused KDA post) reads the row the KDA post already folded, because the
    // bytecode residual add is unconditional and the fused kernel only folds when it is declared.
    bool pending_x = true;
    uint32_t n_pre = 0, n_post = 0, n_ffn = 0, n_post_ffn = 0, n_skipped = 0, n_router = 0, n_recur_post = 0,
             n_full = 0, n_mla = 0;
    std::set<size_t> fused_router;           // LingRouter launches whose MoeRouterTopK now runs inside vj_ling_ffn_pre_q8
    std::map<size_t, Launch> pending_merge;  // combine launch index -> the FFN ops that must run right before it
    std::set<size_t> fused_down;             // routed down launches whose GemvIqPacked now runs inside the FFN tail
    std::map<size_t, std::string> tail_in;   // combine launch index -> the fused tail's inputs (",sg,su,eq,es,ids")
    const bool fuse_down = fuse_ffn && fuse_down_on();
    std::set<size_t> fused_gu;               // routed gate / up launches whose ops now run inside the FFN pre launch
    bool fuse_gu = fuse_ffn && fuse_ffn_pre_gu_on();
    if (fuse_gu && !fuse_router) {
        note("straight: VJ_LING_FUSE_FFN_PRE_GU ignored: it needs the fused router (VJ_LING_FUSE_ROUTER)");
        fuse_gu = false;
    }
    std::set<size_t> fuse_post;              // combine launches whose whole tail is one vj_ling_ffn_post_q8 dispatch
    std::vector<Launch> out;
    out.reserve(p.launches.size() + 2 * p.n_layers);
    for (size_t li = 0; li < p.launches.size(); ++li) {
        const Launch& l = p.launches[li];
        if (fused_router.count(li)) continue;  // its op was moved into the preceding vj_ling_ffn_pre_q8 launch
        if (fused_down.count(li)) continue;    // its op was moved into the following FFN tail launch
        if (fused_gu.count(li)) continue;      // its ops were moved into the preceding FFN pre launch
        const auto pend = pending_merge.find(li);
        if (pend != pending_merge.end()) {  // emit the deferred FFN tail in front of the combine phase
            Launch head = std::move(pend->second);
            pending_merge.erase(pend);
            new_phase(&head);  // the combine is a phase of its own: it reads the shared expert's down projection
            for (size_t i = 0; i < l.ops.size(); ++i) {
                if (l.ops[i] == vm::GridBarrier) {
                    if (head.ops.empty() || head.ops.back() != vm::GridBarrier) new_phase(&head);
                    continue;
                }
                std::string io = io_at(l, i);
                if (l.ops[i] == vm::MoeExpertCombine && tail_in.count(li)) io += tail_in[li];  // live until here
                add_op(&head, l.ops[i], role_at(l, i), io, vmplan::activation_layout_at(l, i),
                       i < l.flags.size() ? l.flags[i] : 0u);
            }
            if (fuse_post.count(li)) {
                head.kernel = Kernel::LingFfnPost;  // one dispatch: SwiGLU + Q8_1, shared down, combine, AllReduce
                ++n_post_ffn;
            }
            if (writes_x(head) || writes_x(l)) pending_x = true;  // the combine / down projection writes $x
            out.push_back(std::move(head));
            continue;
        }
        if (l.layer < 0) {  // embedding / head: only the residual rename applies (in place, bytecode)
            out.push_back(l);
            if (acc != "$res") {
                for (size_t k = 0; k < out.back().ops.size(); ++k)
                    if (out.back().ops[k] == vm::ArResRmsQ8) {
                        out.back().io[k] = rename_value(io_at(out.back(), k), "$res", acc);
                        break;
                    }
            }
            continue;
        }
        std::vector<size_t> at = ops_without_barriers(l);

        // ---- 1. KDA pre-projection: [ArResRmsQ8 attn_norm | 6 x GemvQ8Dp4a] -> vj_ling_kda_pre_q8 ------------------
        if (fuse_kda && l.kernel == Kernel::Gdn && at.size() == 7 && l.ops[at[0]] == vm::ArResRmsQ8 &&
            role_at(l, at[0]) == "attn_norm.weight" && is_gemv_role(l, at[1], "attn_q.weight") &&
            is_gemv_role(l, at[2], "attn_k.weight") && is_gemv_role(l, at[3], "attn_v.weight") &&
            is_gemv_role(l, at[4], "ssm_f_a.weight") && is_gemv_role(l, at[5], "ssm_g_a.weight") &&
            is_gemv_role(l, at[6], "ssm_beta.weight")) {
            if (!pending_x) {
                note("straight: layer " + std::to_string(l.layer) + " KDA pre: no unfolded $x; kept bytecode");
                ++n_skipped;
                out.push_back(l);
                continue;
            }
            Launch n = l;
            n.kernel = Kernel::LingKdaPre;
            // "nq,ns,$res<$x,$res" -> "nq,ns,<other><$x,<current>>": the fused kernel writes the fold to the row the
            // current one is not, and normalises that same sum (residual_rms_q8's arithmetic, in one launch).
            std::vector<std::string> w, r;
            split_io(io_at(l, at[0]), &w, &r);
            if (w.size() != 3 || r.size() != 2 || r[1] != "$res")
                return no(why, "straight: unexpected ArResRmsQ8 io at layer " + std::to_string(l.layer) + " (" +
                                   io_at(l, at[0]) + ")");
            const std::string next = other_residual(acc);
            n.io[at[0]] = join_io({w[0], w[1], next}, {r[0], acc});
            acc = next;        // the fused fold produced the new residual row
            pending_x = false;  // and consumed $x
            out.push_back(std::move(n));
            ++n_pre;
            continue;
        }

        // ---- 2. KDA post-projection: [QuantizeF32 | GemvQ8Dp4a attn_output | (ArTile)] -> vj_ling_kda_post_q8 -----
        // The fused post kernel owns the AllReduce inline, so it needs the ArTile the head-sharded plan puts after
        // attn_output; a replicated mixer (no ArTile) keeps the bytecode phase.
        if (fuse_kda && l.kernel == Kernel::Gdn && at.size() == 3 && l.ops[at[0]] == vm::QuantizeF32 &&
            is_gemv_role(l, at[1], "attn_output.weight") && l.ops[at[2]] == vm::ArTile) {
            Launch n = l;
            n.kernel = Kernel::LingKdaPost;
            // The kernel reduces its own GEMV tile inline and then adds the residual in place: declare that add so the
            // dataflow keeps the residual row live across this launch (the ArTile op only names the GEMV partial).
            std::vector<std::string> pw, pr;
            split_io(io_at(l, at[1]), &pw, &pr);
            if (pw.empty()) return no(why, "straight: the attn_output GEMV writes no value at layer " + std::to_string(l.layer));
            new_phase(&n);
            add_op(&n, vm::ResidualAddF32, std::string(), acc + "<" + pw[0] + "," + acc);
            pending_x = false;  // the residual add above folded the mixer output into `acc`
            ++n_post;
            if ((fuse_recur_post || fuse_kda_full) && !out.empty() && merge_recur_post(&out.back(), n)) {
                ++n_recur_post;
                if (fuse_kda_full && out.size() >= 2 && merge_kda_full(&out[out.size() - 2], out.back())) {
                    out.pop_back();
                    ++n_full;
                }
                continue;
            }
            out.push_back(std::move(n));
            continue;
        }

        // ---- 3. FFN (MoE and dense): the norm+router+shared-expert launch -> [vj_ling_ffn_pre_q8] + the remainder --
        if (fuse_ffn && (l.kernel == Kernel::Ffn || l.kernel == Kernel::FfnIq) && at.size() >= 2 &&
            l.ops[at[0]] == vm::ArResRmsQ8 &&
            role_at(l, at[0]) == "ffn_norm.weight") {
            size_t i_gate = at.size(), i_up = at.size(), i_router = at.size(), i_act = at.size();
            for (size_t k = 0; k < at.size(); ++k) {
                const size_t j = at[k];
                if (is_gemv_role(l, j, "ffn_gate_shexp.weight") || is_gemv_role(l, j, "ffn_gate.weight")) i_gate = k;
                if (is_gemv_role(l, j, "ffn_up_shexp.weight") || is_gemv_role(l, j, "ffn_up.weight")) i_up = k;
                if (l.ops[j] == vm::GemvF32 && role_at(l, j) == "ffn_gate_inp.weight") i_router = k;
                if (l.ops[j] == vm::ActMulQ8) i_act = k;
            }
            if (i_gate < at.size() && i_up < at.size() && i_act < at.size()) {
                // A dense and a routed-expert block both start with the same bytecode norm launch; the fused kernel
                // does that fold itself (into the other residual row) and normalises the sum in one dispatch. The one
                // difference is the Q8_1 pair (`fn, fs`): a routed-expert block's k-quant GEMVs read it, so the
                // kernel exports the codes it already staged for its own gate / up projections. That export is what
                // removes the separate bytecode norm + quantise launch the plan used to spend here.
                const bool dense = role_at(l, at[i_gate]) == "ffn_gate.weight";
                std::vector<std::string> nw, nr;
                split_io(io_at(l, at[0]), &nw, &nr);
                if (!dense && nw.size() != 3)
                    return no(why, "straight: unexpected ffn_norm io at layer " + std::to_string(l.layer) + " (" +
                                       io_at(l, at[0]) + ")");
                Launch f2;
                f2.kernel = Kernel::LingFfnPre;
                f2.layer = l.layer;
                std::string src = acc;
                if (pending_x) {
                    src = other_residual(acc);
                    add_op(&f2, vm::ResidualAddF32, std::string(), src + "<$x," + acc);
                    new_phase(&f2);  // the fold is read by the projections below (phases of one dispatch in the kernel)
                    acc = src;
                    pending_x = false;
                }
                if (i_router < at.size())
                    add_op(&f2, vm::GemvF32, role_at(l, at[i_router]), reads_only(io_at(l, at[i_router]), src));
                add_op(&f2, vm::GemvQ8Dp4a, role_at(l, at[i_gate]), reads_only(io_at(l, at[i_gate]), src));
                add_op(&f2, vm::GemvQ8Dp4a, role_at(l, at[i_up]), reads_only(io_at(l, at[i_up]), src));
                // The Q8_1 codes / scales of the same normalised vector, which is exactly what the routed-expert
                // GEMVs of this block read (`fn, fs`). Declared last so the launch still reads the residual first.
                if (!dense) add_op(&f2, vm::QuantizeF32, std::string(), nw[0] + "," + nw[1] + "<" + src);
                // The grouped router: the Kernel::LingRouter launch the lowering put right after this FFN launch reads
                // only the logits written above (MoeRouterTopK ids,wt<lg). Fused, it runs in the last router
                // work-group of this dispatch (vj_ling_ffn_pre_q8's arrival-counter tail), so the launch is dropped.
                // Declared after a phase break: it reads `lg`, which this same launch writes.
                if (fuse_router && !dense && i_router < at.size() && li + 1 < p.launches.size()) {
                    const Launch& r = p.launches[li + 1];
                    std::vector<std::string> lw, lr, rw, rr;
                    split_io(io_at(l, at[i_router]), &lw, &lr);
                    const std::vector<size_t> rat = ops_without_barriers(r);
                    if (r.kernel == Kernel::LingRouter && r.layer == l.layer && rat.size() == 1 &&
                        r.ops[rat[0]] == vm::MoeRouterTopK) {
                        split_io(io_at(r, rat[0]), &rw, &rr);
                        if (lw.size() == 1 && rr.size() == 1 && rr[0] == lw[0] && rw.size() == 2) {
                            new_phase(&f2);
                            if (f2.flags.size() != f2.ops.size()) f2.flags.resize(f2.ops.size(), 0u);
                            add_op(&f2, vm::MoeRouterTopK, role_at(r, rat[0]), io_at(r, rat[0]),
                                   ActivationLayout::Unknown, rat[0] < r.flags.size() ? r.flags[rat[0]] : 0u);
                            fused_router.insert(li + 1);
                            ++n_router;
                            // VJ_LING_FUSE_FFN_PRE_GU: the launch right after the router is the routed gate / up + SwiGLU +
                            // requant, and it reads nothing but this launch's fn, fs and ids.
                            if (fuse_gu) {
                                static const Launch none;
                                const Launch& g = li + 2 < p.launches.size() ? p.launches[li + 2] : none;
                                const std::vector<size_t> gat = ops_without_barriers(g);
                                const std::vector<std::string> want = {nw[0], nw[1], rw[0]};
                                bool ok = g.kernel == Kernel::LingKq && g.layer == l.layer && gat.size() == 3 &&
                                          g.ops[gat[0]] == vm::GemvIqPacked && g.ops[gat[1]] == vm::GemvIqPacked &&
                                          g.ops[gat[2]] == vm::ActMulQ8;
                                for (size_t k = 0; ok && k < 2; ++k) {
                                    std::vector<std::string> gw, gr;
                                    split_io(io_at(g, gat[k]), &gw, &gr);
                                    ok = gw.size() == 1 && gr == want;
                                }
                                if (ok) {
                                    for (size_t k = 0; k < 3; ++k) {
                                        if (k != 1) new_phase(&f2);  // reads ids; then eq, es < eg, eu
                                        add_op(&f2, g.ops[gat[k]], role_at(g, gat[k]), io_at(g, gat[k]),
                                               vmplan::activation_layout_at(g, gat[k]),
                                               gat[k] < g.flags.size() ? g.flags[gat[k]] : 0u);
                                    }
                                    fused_gu.insert(li + 2);
                                } else {
                                    note("straight: layer " + std::to_string(l.layer) +
                                         " has no fused routed gate / up launch right after the router; kept standalone");
                                }
                            }
                        } else {
                            note("straight: layer " + std::to_string(l.layer) +
                                 " router launch does not read this launch's logits; kept standalone");
                        }
                    }
                }
                // The remainder: the shared-expert SwiGLU and its down projection, then whatever followed.
                Launch rest;
                rest.kernel = l.kernel;
                rest.layer = l.layer;
                bool in_rest = false;
                for (size_t i = 0; i < l.ops.size(); ++i) {
                    if (l.ops[i] == vm::GridBarrier) {
                        if (in_rest) new_phase(&rest);
                        continue;
                    }
                    if (i == at[i_act]) in_rest = true;
                    if (!in_rest) continue;
                    add_op(&rest, l.ops[i], role_at(l, i), io_at(l, i), vmplan::activation_layout_at(l, i),
                           i < l.flags.size() ? l.flags[i] : 0u);
                }
                // The Q8_1 pair the routed experts read is exported by the launch above, so no launch is spent on it
                // (this is the `vj_vm_ffn_iq_block (fr<... | fn,fs<fr)` dispatch the X-Ray capture shows 40 times).
                out.push_back(std::move(f2));
                // The FFN's tail: the shared SwiGLU, its down projection, the routed combine and the TP AllReduce.
                // That is one standalone dispatch when the plan puts an ArTile on the block output (a MoE block at
                // TP > 1); otherwise the tail stands alone as bytecode (a dense block, or a single-rank plan whose
                // combine has no AllReduce to fold in).
                size_t ci = p.launches.size();
                for (size_t j = li + 1; j < p.launches.size() && p.launches[j].layer == l.layer; ++j)
                    if ((p.launches[j].kernel == Kernel::Ffn || p.launches[j].kernel == Kernel::FfnIq) &&
                        !p.launches[j].ops.empty() && p.launches[j].ops.front() == vm::MoeExpertCombine) {
                        ci = j;
                        break;
                    }
                pending_x = writes_x(rest);  // the shared-expert down projection / dense down writes the block output
                if (ci < p.launches.size()) {
                    const Launch& c = p.launches[ci];
                    std::vector<size_t> cat = ops_without_barriers(c);
                    std::vector<size_t> rat = ops_without_barriers(rest);
                    const bool post_shape = !dense && cat.size() == 2 && c.ops[cat[0]] == vm::MoeExpertCombine &&
                                            c.ops[cat[1]] == vm::ArTile && rat.size() == 2 &&
                                            rest.ops[rat[0]] == vm::ActMulQ8 && rest.ops[rat[1]] == vm::GemvQ8Dp4a;
                    // VJ_LING_FUSE_DOWN: the launch right before the combine is the routed down projection it reads.
                    if (fuse_down && post_shape && ci > li + 1) {
                        const Launch& dl = p.launches[ci - 1];
                        const std::vector<size_t> dat = ops_without_barriers(dl);
                        std::vector<std::string> dw, dr, cw, cr, aw, ar;
                        if (dl.kernel == Kernel::LingKq && dat.size() == 1 && dl.ops[dat[0]] == vm::GemvIqPacked) {
                            split_io(io_at(dl, dat[0]), &dw, &dr);
                            split_io(io_at(c, cat[0]), &cw, &cr);
                            split_io(io_at(rest, rat[0]), &aw, &ar);
                        }
                        if (dw.size() == 1 && dr.size() == 3 && cr.size() == 3 && cr[0] == dw[0] && ar.size() == 2) {
                            new_phase(&rest);
                            add_op(&rest, vm::GemvIqPacked, role_at(dl, dat[0]), io_at(dl, dat[0]),
                                   vmplan::activation_layout_at(dl, dat[0]));
                            for (const auto* in : {&ar, &dr})
                                for (const std::string& v : *in) tail_in[ci] += "," + v;
                            fused_down.insert(ci - 1);
                        } else {
                            note("straight: layer " + std::to_string(l.layer) +
                                 " has no routed down launch right before the combine; kept standalone");
                        }
                    }
                    pending_merge[ci] = std::move(rest);
                    if (post_shape) fuse_post.insert(ci);
                    else
                        note("straight: layer " + std::to_string(l.layer) +
                             " FFN tail is not [ActMulQ8 | ffn_down_shexp | MoeExpertCombine | ArTile]; kept bytecode");
                } else {
                    out.push_back(std::move(rest));
                }
                ++n_ffn;
                continue;
            }
            note("straight: layer " + std::to_string(l.layer) + " FFN launch has no shared-expert gate/up; kept bytecode");
            ++n_skipped;
        }
        // ---- 4. W4 MLA straight-line phases (VJ_LING_W4_MLA_STRAIGHT, default ON under VEGAJET_DENSE_W4=1) --------
        // One bytecode vj_vm_mla_block launch (14 ops, 7 in-kernel GridBarriers) becomes four standalone dispatches
        // with no in-kernel barrier:
        //   LingMlaProj   : fold + RMSNorm + Q8_1 staging, then q_n/q_p/kvl/kpe/gate dense Q4 projections
        //   LingMlaPost   : kv RMSNorm + k_pe RoPE + KV store + q_p RoPE + MlaAbsorb (FP16 attn_k_b)
        //   LingMlaLatent : absorbed LatentAttention + FP16 value up-projection (Split-KV)
        //   LingMlaOut    : GatedNorm O*sigmoid(gt) -> Q8_1 + attn_output Q4 GEMV
        if (l.kernel == Kernel::Mla && mla_w4_straight_on()) {
            const auto base_role = [&](size_t k) -> std::string {
                const std::string r = role_at(l, k);
                std::string base;
                uint64_t a = 0, b = 0;
                if (vmplan::role_rows(r, &base, &a, &b)) return base;
                return r;
            };
            const bool shape_ok =
                at.size() == 14 && l.ops[at[0]] == vm::ArResRmsQ8 && role_at(l, at[0]) == "attn_norm.weight" &&
                l.ops[at[1]] == vm::GemvQ8Dp4a && base_role(at[1]) == "attn_q.weight" &&
                l.ops[at[2]] == vm::GemvQ8Dp4a && base_role(at[2]) == "attn_q.weight" &&
                l.ops[at[3]] == vm::GemvQ8Dp4a && base_role(at[3]) == "attn_kv_a_mqa.weight" &&
                l.ops[at[4]] == vm::GemvQ8Dp4a && base_role(at[4]) == "attn_kv_a_mqa.weight" &&
                l.ops[at[5]] == vm::GemvQ8Dp4a && base_role(at[5]) == "attn_gate.weight" &&
                l.ops[at[6]] == vm::RmsF32 && l.ops[at[7]] == vm::QkNormRopeKv &&
                l.ops[at[8]] == vm::QkNormRopeKv && l.ops[at[9]] == vm::MlaAbsorb &&
                l.ops[at[10]] == vm::PagedKvStore && l.ops[at[11]] == vm::LatentAttention &&
                l.ops[at[12]] == vm::GatedNorm && l.ops[at[13]] == vm::GemvQ8Dp4a &&
                base_role(at[13]) == "attn_output.weight" && role_at(l, at[9]) == "attn_k_b.weight" &&
                role_at(l, at[11]) == "attn_v_b.weight";
            if (!shape_ok)
                return no(why, "straight: W4 MLA layer " + std::to_string(l.layer) +
                                   " is not the q_lora=0 14-op absorbed-MLA shape (disable VEGAJET_DENSE_W4=1 or "
                                   "set VJ_LING_W4_MLA_STRAIGHT=0 and VEGAJET_DENSE_W4=0)");
            auto append = [&](Launch& n, vm::Opcode op, const std::string& role, const std::string& io,
                              ActivationLayout layout, uint32_t flags) {
                n.ops.push_back(op);
                n.roles.push_back(role);
                n.io.push_back(io);
                n.activation_layout.push_back(layout);
                n.flags.push_back(flags);
            };
            auto copy_op = [&](Launch& n, size_t idx) {
                append(n, l.ops[idx], role_at(l, idx), io_at(l, idx), vmplan::activation_layout_at(l, idx),
                       idx < l.flags.size() ? l.flags[idx] : 0u);
            };
            Launch pa, pb, pc, pd;
            pa.kernel = Kernel::LingMlaProj;
            pb.kernel = Kernel::LingMlaPost;
            pc.kernel = Kernel::LingMlaLatent;
            pd.kernel = Kernel::LingMlaOut;
            pa.layer = pb.layer = pc.layer = pd.layer = l.layer;
            std::string src = acc;
            if (pending_x) {
                const std::string next = other_residual(acc);
                append(pa, vm::ResidualAddF32, std::string(), next + "<$x," + acc, ActivationLayout::Unknown, 0u);
                new_phase(&pa);
                src = next;
                acc = next;
                pending_x = false;
            }
            for (size_t m = 0; m < 5; ++m)
                append(pa, vm::GemvQ8Dp4a, role_at(l, at[1 + m]), reads_only(io_at(l, at[1 + m]), src),
                       vmplan::activation_layout_at(l, at[1 + m]),
                       at[1 + m] < l.flags.size() ? l.flags[at[1 + m]] : 0u);
            copy_op(pb, at[6]);
            copy_op(pb, at[7]);
            new_phase(&pb);  // kvn / rotated kpe are produced before PagedKvStore consumes them (metadata for dataflow)
            for (size_t k = 8; k <= 10; ++k) copy_op(pb, at[k]);
            copy_op(pc, at[11]);
            copy_op(pd, at[12]);
            new_phase(&pd);  // oq / os are produced by GatedNorm before attn_output reads them (metadata for dataflow)
            copy_op(pd, at[13]);
            pending_x = true;  // attn_output writes the block output `$x`
            out.push_back(std::move(pa));
            out.push_back(std::move(pb));
            out.push_back(std::move(pc));
            out.push_back(std::move(pd));
            ++n_mla;
            continue;
        }
        out.push_back(l);
        // A bytecode mixer norm folds the residual in place: it keeps whatever row is current, and after it `$x` is
        // part of `acc`. The ops run in order, so one launch can fold at its start and still leave a fresh block
        // output in `$x` (an MLA block: the pre-attention fold, then the mixer's output projection at the end).
        const bool renames = l.kernel == Kernel::Mla || l.kernel == Kernel::Gdn || l.kernel == Kernel::Attn;
        bool renamed = false;
        for (size_t k = 0; k < out.back().ops.size(); ++k) {
            const std::string spec = io_at(out.back(), k);
            std::vector<std::string> w, r;
            split_io(spec, &w, &r);
            const bool reads_x = std::find(r.begin(), r.end(), "$x") != r.end();
            const bool writes = std::find(w.begin(), w.end(), "$x") != w.end();
            if (out.back().ops[k] == vm::ArResRmsQ8 && reads_x) {
                if (renames && !renamed && acc != "$res")
                    out.back().io[k] = rename_value(spec, "$res", acc);
                renamed = true;
                pending_x = false;  // the fold consumed `$x`
            } else if (writes && !reads_x) {
                pending_x = true;  // a block output lands in `$x` and nothing folded it here
            }
        }
    }
    if (!n_pre && !n_post && !n_ffn && !n_mla)
        return no(why, "no KDA / FFN / MLA phase matched the straight-line kernels");
    p.launches = std::move(out);
    if (!ling_epilogue_rewrite(&p, why, log)) return false;
    note("straight: " + std::to_string(n_pre) + " kda_pre, " + std::to_string(n_post) + " kda_post (" +
         std::to_string(n_recur_post) + " fused with the recurrence" +
         (fuse_kda_full ? ", " + std::to_string(n_full) + " of them with kda_pre as well" : "") + "), " +
         std::to_string(n_mla) + " mla blocks (4 W4 straight phases each), " +
         std::to_string(n_ffn) + " ffn_pre (" + std::to_string(n_router) + " with the fused router" +
         (fuse_gu ? ", " + std::to_string(fused_gu.size()) + " with the routed gate / up" : "") + "), " +
         std::to_string(n_post_ffn) + " ffn_post dispatches" +
         (fuse_down ? " (" + std::to_string(fused_down.size()) + " with the routed down projection)" : "") + "; " +
         std::to_string(p.launches.size()) + " launches");
    return true;
}

bool ling_epilogue_rewrite(vmplan::TokenPlan* plan, std::string* why, std::vector<std::string>* log) {
    if (!plan) return no(why, "epilogue: null plan");
    const auto note = [&](const std::string& s) {
        if (log) log->push_back(s);
    };
    uint32_t n_sw = 0, n_mla = 0;
    for (const Launch& l : plan->launches) {
        for (size_t k = 0; k < l.ops.size(); ++k) {
            const vm::Opcode op = l.ops[k];
            if (op == vm::GridBarrier) continue;
            const uint32_t fl = k < l.flags.size() ? l.flags[k] : 0u;
            const std::string spec = io_at(l, k);
            std::vector<std::string> w, r;
            split_io(spec, &w, &r);
            if (op == vm::ActMulQ8 && (fl & kEpilogueSwiGluFlag)) {
                if (l.kernel != Kernel::Ffn && l.kernel != Kernel::FfnIq && l.kernel != Kernel::LingFfnPost)
                    return no(why, "epilogue: a swiglu-owned ActMulQ8 outside an FFN launch at layer " +
                                       std::to_string(l.layer));
                if (w.size() != 2 || r.size() != 2 || w[0].empty() || w[1].empty() || r[0].empty() || r[1].empty())
                    return no(why, "epilogue: swiglu ActMulQ8 io is not 2 writes < 2 reads at layer " +
                                       std::to_string(l.layer) + " (" + spec + ")");
                ++n_sw;
                note("epilogue: layer " + std::to_string(l.layer) +
                     " SwiGLU -> Q8_1 owned by vj_ling_epilogue.hsaco / vj_epilogue_swiglu_q8");
            } else if (op == vm::GatedNorm && (fl & kEpilogueMlaGateFlag)) {
                if (l.kernel != Kernel::Mla && l.kernel != Kernel::LingMlaOut)
                    return no(why, "epilogue: an mla-gate-owned GatedNorm outside an MLA launch at layer " +
                                       std::to_string(l.layer));
                if ((fl & vm::GateOnly) == 0u || (fl & vm::GateRowBroadcast) == 0u)
                    return no(why, "epilogue: MLA gate fold needs GateOnly | GateRowBroadcast at layer " +
                                       std::to_string(l.layer));
                if (w.size() != 2 || r.size() != 2 || w[0].empty() || w[1].empty() || r[0].empty() || r[1].empty())
                    return no(why, "epilogue: MLA gate GatedNorm io is not 2 writes < 2 reads at layer " +
                                       std::to_string(l.layer) + " (" + spec + ")");
                ++n_mla;
                note("epilogue: layer " + std::to_string(l.layer) +
                     " PW-22 O*sigmoid(gt) -> Q8_1 owned by vj_ling_epilogue.hsaco / vj_epilogue_mla_gate_q8");
            }
        }
    }
    note("epilogue: " + std::to_string(n_sw) + " swiglu_q8, " + std::to_string(n_mla) + " mla_gate_q8 owned phases");
    return true;
}

// =============================================================================================================
// Rank-0 blk.<nextn> (MTP) fast draft descriptor (ops/kernels/vj_ling_straight.hip, vj_ling_mtp_*_q8).
// =============================================================================================================
bool mtp_build_fast_desc(const std::vector<vm::VjVmOpDesc>& serial_prog, const std::vector<uint8_t>& side,
                         uint32_t side_bytes, uint64_t res2_va, uint64_t status_va, uint32_t nwg_vm,
                         MtpFastDesc* out, std::string* why) {
    using namespace vm;
    if (!out) return no(why, "mtp fast: null output descriptor");
    MtpFastDesc d{};
    std::vector<const VjVmOpDesc*> ops;
    ops.reserve(32);
    for (const auto& o : serial_prog)
        if (o.opcode != GridBarrier) ops.push_back(&o);
    // 30 non-barrier ops: MLA (14), FFN pre (7), LingRouter (1), FFN routed (5), head norm + LM head (3).
    // VEGAJET_DENSE_W4=1 with VJ_Q4_DOT8 routed experts inserts QuantizeF32(efq,efs<fr) beside the router,
    // making 31 ops: dense GEMVs are GemvQ4A8 (VJ_Q4_DOT8 image, Q8_1 activations), routed GEMVs are GemvQ4Dot8
    // reading the Sub4Activation pair. Both templates are accepted; mixed dense-Q8/routed-Q4 is refused.
    if (ops.size() != 30u && ops.size() != 31u)
        return no(why, "mtp fast: the per-row template is not the 30/31-op blk.<nextn> program (got " +
                           std::to_string(ops.size()) + " non-barrier ops)");
    const auto op = [&](size_t i) -> const VjVmOpDesc& { return *ops[i]; };
    const auto fail = [&](const std::string& s) -> bool { return no(why, "mtp fast: " + s); };
    const auto want = [&](size_t i, uint32_t opc, const char* nm) -> bool {
        if (op(i).opcode != opc) return fail("op " + std::to_string(i) + " is not " + nm);
        return true;
    };
    const bool dense_w4 = op(1).opcode == GemvQ4A8;
    if (!dense_w4 && op(1).opcode != GemvQ8Dp4a)
        return fail("MLA projection 0 is not GemvQ8Dp4a/GemvQ4A8");
    const bool q4_act = ops.size() == 31u;
    if (q4_act != dense_w4)
        return fail(std::string("unsupported dense/routed format mix (dense=") + (dense_w4 ? "w4" : "q8") +
                           ", routed=" + (q4_act ? "q4" : "q8") + ")");
    const uint32_t dense_opc = dense_w4 ? uint32_t(GemvQ4A8) : uint32_t(GemvQ8Dp4a);
    const uint32_t routed_opc = q4_act ? uint32_t(GemvQ4Dot8) : uint32_t(GemvQ8Dp4a);
    const auto dense_ok = [&](size_t i, uint32_t rows, uint32_t cols, const char* nm) -> bool {
        const VjVmOpDesc& o = op(i);
        if (o.opcode != dense_opc)
            return fail(std::string(nm) + " is not " + (dense_w4 ? "GemvQ4A8" : "GemvQ8Dp4a"));
        if (o.flags & (ExpertIndexed | Sub4Activation | AsymQ4Weights | Q3Weights))
            return fail(std::string(nm) + " has an unsupported flag");
        if (rows && o.rows != rows) return fail(std::string(nm) + " row count does not match the dims");
        if (cols && o.cols != cols) return fail(std::string(nm) + " column count does not match the dims");
        if (!o.ptr0 || !o.ptr1 || !o.ptr4) return fail(std::string(nm) + " is unbound");
        return true;
    };
    d.w4_mode = dense_w4 ? 1u : 0u;
    if (!want(0, ArResRmsQ8, "attn_norm ArResRmsQ8")) return false;
    if (op(0).flags != 0u || !op(0).cols || (op(0).cols & 31u) || op(0).cols > 2560u)
        return fail("attn_norm shape/flags not supported");
    if (!op(0).ptr0 || !op(0).ptr1 || !op(0).ptr2 || !op(0).ptr3 || !op(0).ptr4)
        return fail("attn_norm has an unbound operand");
    d.x_va = op(0).ptr0;
    d.res_va = op(0).ptr1;
    d.attn_gamma = op(0).ptr2;
    d.res2_va = res2_va;
    d.status_va = status_va;
    d.d = op(0).cols;
    d.nwg_vm = nwg_vm ? nwg_vm : 240u;
    d.eps = op(0).eps;
    const uint32_t D = d.d;
    // 1..5: qn, qp, kvl, kpe, gt projections off the normalized vector.
    for (uint32_t p = 0; p < 5u; ++p) {
        const VjVmOpDesc& o = op(1u + p);
        if (!dense_ok(1u + p, 0u, D, "MLA projection"))
            return fail("MLA projection " + std::to_string(p) + ": " + (why ? *why : std::string()));
        if (o.ptr2 != op(0).ptr3 || o.ptr3 != op(0).ptr4)
            return fail("MLA projection " + std::to_string(p) + " does not read the normalized Q8_1 pair");
        d.proj[p] = MtpQ8Proj{o.ptr0, o.ptr1, o.ptr4, o.rows, o.cols};
    }
    if (!want(6, RmsF32, "attn_kv_a_norm RmsF32")) return false;
    if (op(6).rows != 1u || op(6).cols == 0u || (op(6).cols & 31u) || op(6).ptr0 != d.proj[2].y ||
        !op(6).ptr1 || !op(6).ptr2 || op(6).ptr3 || op(6).ptr4)
        return fail("attn_kv_a_norm shape/operands not supported");
    d.kv_lora = op(6).cols;
    d.kv_norm_gamma = op(6).ptr1;
    d.kvn_va = op(6).ptr2;
    if (d.kv_lora > 512u || (d.kv_lora & 63u))
        return fail("attn_kv_a_norm width is not a multiple of 64 up to 512");
    if (!want(7, QkNormRopeKv, "k_pe QkNormRopeKv")) return false;
    if ((op(7).flags & ~uint32_t(SkipRms)) || !(op(7).flags & SkipRms) || op(7).rows != 1u || op(7).cols == 0u ||
        op(7).cols != op(7).ptr4 || op(7).ptr0 != d.proj[3].y || !op(7).ptr3)
        return fail("k_pe QkNormRopeKv shape/flags not supported");
    d.rope = op(7).cols;
    d.kpe_va = op(7).ptr0;
    d.kpe_invf = op(7).ptr3;
    if (d.rope > 64u || (d.rope & 1u)) return fail("rotary width exceeds the kernel limit");
    if (!want(8, QkNormRopeKv, "q_pe QkNormRopeKv")) return false;
    if ((op(8).flags & ~uint32_t(SkipRms)) || !(op(8).flags & SkipRms) || !op(8).rows || op(8).cols != d.rope ||
        op(8).ptr4 != d.rope || op(8).ptr0 != d.proj[1].y || op(8).ptr3 != d.kpe_invf)
        return fail("q_pe QkNormRopeKv shape/flags not supported");
    d.heads = op(8).rows;
    d.qp_va = op(8).ptr0;
    if (!want(9, MlaAbsorb, "MlaAbsorb")) return false;
    if (op(9).flags != 0u || !op(9).rows || op(9).rows != d.heads || op(9).cols != d.kv_lora ||
        op(9).ptr0 != d.proj[0].y || !op(9).ptr1 || !op(9).ptr2 || op(9).ptr3)
        return fail("MlaAbsorb shape/operands not supported");
    d.nope = op(9).aux0 & 0xffffu;
    const uint32_t kb_stride = op(9).aux0 >> 16;
    if (!d.nope || (d.nope & 31u) || kb_stride != d.nope || d.nope > 512u)
        return fail("MlaAbsorb geometry not supported");
    d.kb_aux0 = op(9).aux0;
    d.kb_w = op(9).ptr1;
    d.qa_va = op(9).ptr2;
    if (d.proj[0].rows != d.heads * d.nope || d.proj[1].rows != d.heads * d.rope ||
        d.proj[2].rows != d.kv_lora || d.proj[3].rows != d.rope || d.proj[4].rows != d.heads)
        return fail("MLA projection role rows do not match the dims");
    if (!want(10, PagedKvStore, "PagedKvStore")) return false;
    if ((op(10).flags & ~uint32_t(F32KvInput | BarrierAfter)) != 0u || !(op(10).flags & F32KvInput))
        return fail("PagedKvStore flags not supported");
    KvStoreDesc kd{};
    if (op(10).ptr0 + sizeof kd > side_bytes || op(10).ptr0 + sizeof kd > side.size())
        return fail("PagedKvStore side descriptor is out of range");
    std::memcpy(&kd, side.data() + op(10).ptr0, sizeof kd);
    if (kd.heads != 1u || kd.dim != d.kv_lora || kd.v_dim != d.rope || kd.pages != 1u || !kd.page_tokens ||
        !kd.k_cache || !kd.v_cache || !kd.page_table || kd.k != d.kvn_va || kd.v != d.kpe_va)
        return fail("PagedKvStore descriptor is not the one-row latent/rotary MTP cache");
    d.cache_k = kd.k_cache;
    d.cache_v = kd.v_cache;
    d.page_table = kd.page_table;
    d.kv_page_tokens = kd.page_tokens;
    if (!want(11, LatentAttention, "LatentAttention")) return false;
    if ((op(11).flags & ~uint32_t(F16LatentCache | BarrierAfter)) != 0u || !(op(11).flags & F16LatentCache) ||
        op(11).aux0 != 0u || !op(11).ptr2)
        return fail("LatentAttention flags/descriptor not supported (needs F16 cache + F32 value)");
    LatentDesc ld{};
    if (op(11).ptr0 + sizeof ld > side_bytes || op(11).ptr0 + sizeof ld > side.size())
        return fail("LatentAttention side descriptor is out of range");
    std::memcpy(&ld, side.data() + op(11).ptr0, sizeof ld);
    if (ld.heads != d.heads || ld.rank != d.kv_lora || ld.rot_dim != d.rope || !ld.output_dim ||
        ld.output_dim > 1024u || ld.query != d.qa_va || ld.rot_query != d.qp_va || ld.latent != d.cache_k ||
        ld.rot_key != d.cache_v || !ld.value_proj || !ld.out || !(ld.scale > 0.0f))
        return fail("LatentAttention descriptor does not match the MLA dims");
    d.lat_query = ld.query;
    d.lat_rot_query = ld.rot_query;
    d.lat_latent = ld.latent;
    d.lat_rot_key = ld.rot_key;
    d.lat_value_proj = ld.value_proj;
    d.lat_out = ld.out;
    d.lat_ws = op(11).ptr2;
    d.lat_heads = ld.heads;
    d.lat_rank = ld.rank;
    d.lat_rot_dim = ld.rot_dim;
    d.lat_output_dim = ld.output_dim;
    d.lat_scale = ld.scale;
    d.lat_flags = op(11).flags;
    d.lat_vq8 = op(11).aux0;
    if (!want(12, GatedNorm, "MLA GatedNorm")) return false;
    const uint32_t gn_need = GateOnly | GateRowBroadcast | CanonicalQ8_1;
    if (op(12).flags != gn_need || op(12).rows != d.heads || op(12).cols != ld.output_dim || !op(12).ptr0 ||
        op(12).ptr2 != d.proj[4].y || !op(12).ptr3 || !op(12).ptr4)
        return fail("MLA GatedNorm shape/flags not supported");
    if ((uint64_t)d.heads * ld.output_dim > 8192ull || (ld.output_dim & 31u))
        return fail("MLA gate width exceeds the kernel limit");
    d.o_va = op(12).ptr0;
    d.gt_va = op(12).ptr2;
    d.gn_flags = op(12).flags;
    if (d.lat_out != d.o_va) return fail("LatentAttention output and GatedNorm input are different values");
    if (!dense_ok(13, D, d.heads * ld.output_dim, "attn_output")) return false;
    if (op(13).ptr2 != op(12).ptr3 || op(13).ptr3 != op(12).ptr4 || op(13).ptr4 != d.x_va)
        return fail("attn_output GEMV shape/operands not supported");
    d.attn_out_w = op(13).ptr0;
    d.attn_out_ws = op(13).ptr1;
    d.attn_out_y = op(13).ptr4;
    d.attn_out_rows = op(13).rows;
    d.attn_out_cols = op(13).cols;
    // ---- FFN pre: norm fold + router logits + shared gate / up ----
    if (!want(14, ArResRmsQ8, "ffn_norm ArResRmsQ8")) return false;
    if (op(14).flags != 0u || op(14).cols != D || op(14).ptr0 != d.x_va || op(14).ptr1 != d.res_va ||
        !op(14).ptr2 || !op(14).ptr3 || !op(14).ptr4 || op(14).eps != d.eps)
        return fail("ffn_norm shape/operands not supported");
    d.ffn_gamma = op(14).ptr2;
    d.fn_q_va = op(14).ptr3;
    d.fn_sc_va = op(14).ptr4;
    if (!want(15, RmsF32, "ffn router RmsF32")) return false;
    if (op(15).rows != 1u || op(15).cols != D || op(15).ptr0 != d.res_va || op(15).ptr1 != d.ffn_gamma ||
        !op(15).ptr2 || op(15).ptr3 || op(15).ptr4 || op(15).eps != d.eps)
        return fail("ffn router norm shape/operands not supported");
    const uint64_t fr_va = op(15).ptr2;
    if (!dense_ok(16, 0u, D, "ffn_gate_shexp")) return false;
    if (!dense_ok(17, 0u, D, "ffn_up_shexp")) return false;
    if (!op(16).rows || !op(17).rows || op(16).ptr2 != d.fn_q_va || op(16).ptr3 != d.fn_sc_va ||
        op(17).ptr2 != d.fn_q_va || op(17).ptr3 != d.fn_sc_va)
        return fail("shared-expert gate/up shape/operands not supported");
    d.sg_w = op(16).ptr0; d.sg_ws = op(16).ptr1; d.sg_y = op(16).ptr4; d.sg_rows = op(16).rows;
    d.su_w = op(17).ptr0; d.su_ws = op(17).ptr1; d.su_y = op(17).ptr4; d.su_rows = op(17).rows;
    if (!want(18, GemvF32, "ffn_gate_inp router GemvF32")) return false;
    if ((op(18).flags & ~uint32_t(Bf16Weights)) || !op(18).rows || op(18).cols != D ||
        !op(18).ptr0 || op(18).ptr1 != fr_va || !op(18).ptr2 || op(18).ptr3)
        return fail("router GEMV shape/flags not supported");
    d.router_w = op(18).ptr0;
    d.router_logits = op(18).ptr2;
    d.router_rows = op(18).rows;
    d.router_cols = op(18).cols;
    d.router_bf16 = (op(18).flags & Bf16Weights) ? 1u : 0u;
    if (!want(19, ActMulQ8, "shared ActMulQ8")) return false;
    if ((op(19).flags & ~uint32_t(GeGluActivation | SwigluClamp | SiluClampPost)) ||
        (op(19).flags & Sub4Activation) || op(19).rows != 1u || op(19).cols != d.sg_rows ||
        op(19).ptr0 != d.sg_y || op(19).ptr1 != d.su_y || !op(19).ptr2 || !op(19).ptr3)
        return fail("shared ActMulQ8 shape/flags not supported");
    d.shared_act_flags = op(19).flags;
    d.shared_act_eps = op(19).eps;
    const size_t io = q4_act ? 1u : 0u;  // QuantizeF32(efq,efs<fr) inserted before shared down in the W4 template
    if (q4_act) {
        if (!want(20, QuantizeF32, "Sub4 efq QuantizeF32")) return false;
        if (op(20).flags != Sub4Activation || op(20).rows != 1u || op(20).cols != D || op(20).ptr0 != fr_va ||
            !op(20).ptr1 || !op(20).ptr2)
            return fail("Sub4 activation quantize shape/flags not supported");
        d.efq_va = op(20).ptr1;
        d.efs_va = op(20).ptr2;
    }
    const size_t i_sdown = 20u + io, i_router = 21u + io, i_gate = 22u + io, i_up = 23u + io;
    const size_t i_ract = 24u + io, i_down = 25u + io, i_comb = 26u + io;
    const size_t i_hnorm = 27u + io, i_head = 28u + io, i_argmax = 29u + io;
    if (!dense_ok(i_sdown, D, op(19).cols, "ffn_down_shexp")) return false;
    if (op(i_sdown).ptr2 != op(19).ptr2 || op(i_sdown).ptr3 != op(19).ptr3)
        return fail("shared down projection shape/operands not supported");
    d.sdown_w = op(i_sdown).ptr0; d.sdown_ws = op(i_sdown).ptr1; d.sdown_y = op(i_sdown).ptr4;
    d.sdown_rows = op(i_sdown).rows; d.sdown_cols = op(i_sdown).cols;
    if (d.sdown_cols > 1024u || d.su_rows != d.sg_rows || d.sg_rows != d.sdown_cols)
        return fail("shared-expert width exceeds the kernel limits");
    if (!want(i_router, MoeRouterTopK, "MoeRouterTopK")) return false;
    if (op(i_router).ptr0 != d.router_logits || !op(i_router).ptr1 || !op(i_router).ptr2)
        return fail("MoeRouterTopK operands not supported");
    d.ids_va = op(i_router).ptr1;
    d.wt_va = op(i_router).ptr2;
    // ---- routed expert gate / up ----
    const auto expert_desc = [&](size_t oi, VjExpertGemvDesc* ed) -> bool {
        if (op(oi).ptr3 + sizeof(VjExpertGemvDesc) > side_bytes ||
            op(oi).ptr3 + sizeof(VjExpertGemvDesc) > side.size())
            return fail("expert descriptor is out of range");
        std::memcpy(ed, side.data() + op(oi).ptr3, sizeof *ed);
        return true;
    };
    const uint32_t rq_flags = uint32_t(ExpertIndexed) | (q4_act ? uint32_t(Sub4Activation) : 0u);
    const uint64_t routed_act = q4_act ? d.efq_va : d.fn_q_va;
    const uint64_t routed_sc = q4_act ? d.efs_va : d.fn_sc_va;
    if (!want(i_gate, routed_opc, q4_act ? "ffn_gate_exps GemvQ4Dot8" : "ffn_gate_exps GemvQ8Dp4a")) return false;
    if (!want(i_up, routed_opc, q4_act ? "ffn_up_exps GemvQ4Dot8" : "ffn_up_exps GemvQ8Dp4a")) return false;
    for (size_t oi : {i_gate, i_up}) {
        const VjVmOpDesc& o = op(oi);
        if ((o.flags & ~uint32_t(NonTemporalWeights)) != rq_flags || !o.rows || o.cols != D ||
            o.ptr2 != routed_act || !o.ptr0 || !o.ptr1 || !o.ptr4)
            return fail("routed gate/up shape/flags not supported");
        VjExpertGemvDesc ed{};
        if (!expert_desc(oi, &ed)) return false;
        if (ed.ids != d.ids_va || ed.x_scales != routed_sc || !ed.k || !ed.experts || !ed.w_stride || !ed.s_stride)
            return fail("routed gate/up expert descriptor mismatch");
        if (oi == i_gate) {
            d.rg_w = o.ptr0; d.rg_ws = o.ptr1; d.eg_y = o.ptr4;
            d.rg_w_stride = ed.w_stride; d.rg_s_stride = ed.s_stride;
            d.r_act_rows = o.rows; d.r_cols = o.cols; d.r_k = ed.k; d.r_experts = ed.experts;
        } else {
            d.ru_w = o.ptr0; d.ru_ws = o.ptr1; d.eu_y = o.ptr4;
            d.ru_w_stride = ed.w_stride; d.ru_s_stride = ed.s_stride;
            if (o.rows != d.r_act_rows || ed.k != d.r_k || ed.experts != d.r_experts)
                return fail("routed up descriptor differs from gate");
        }
    }
    if (!want(i_ract, ActMulQ8, "routed ActMulQ8")) return false;
    const uint32_t ract_allowed = uint32_t(GeGluActivation | SwigluClamp | SiluClampPost) |
                                  (q4_act ? uint32_t(Sub4Activation) : 0u);
    if ((op(i_ract).flags & ~ract_allowed) || (q4_act != ((op(i_ract).flags & Sub4Activation) != 0u)) ||
        op(i_ract).rows != 1u || op(i_ract).cols != d.r_k * d.r_act_rows ||
        op(i_ract).ptr0 != d.eg_y || op(i_ract).ptr1 != d.eu_y || !op(i_ract).ptr2 || !op(i_ract).ptr3)
        return fail("routed ActMulQ8 shape/flags not supported");
    d.routed_act_flags = op(i_ract).flags;
    d.routed_act_eps = op(i_ract).eps;
    if (d.r_k > 8u || d.r_act_rows > 1024u || (d.r_act_rows & 31u))
        return fail("routed expert width exceeds the kernel limits");
    if (!want(i_down, routed_opc, q4_act ? "ffn_down_exps GemvQ4Dot8" : "ffn_down_exps GemvQ8Dp4a")) return false;
    {
        const VjVmOpDesc& o = op(i_down);
        if ((o.flags & ~uint32_t(NonTemporalWeights)) != (rq_flags | uint32_t(ExpertSplitAct)) ||
            o.rows != D || o.cols != d.r_act_rows || o.ptr2 != op(i_ract).ptr2 || !o.ptr0 || !o.ptr1 || !o.ptr4)
            return fail("routed down shape/flags not supported");
        VjExpertGemvDesc ed{};
        if (!expert_desc(i_down, &ed)) return false;
        if (ed.ids != d.ids_va || ed.x_scales != op(i_ract).ptr3 || ed.k != d.r_k || ed.experts != d.r_experts ||
            !ed.w_stride || !ed.s_stride)
            return fail("routed down expert descriptor mismatch");
        d.rd_w = o.ptr0; d.rd_ws = o.ptr1; d.ed_y = o.ptr4;
        d.rd_w_stride = ed.w_stride; d.rd_s_stride = ed.s_stride;
        d.rd_rows = o.rows; d.rd_cols = o.cols;
    }
    if (!want(i_comb, MoeExpertCombine, "MoeExpertCombine")) return false;
    if (op(i_comb).rows != 1u || op(i_comb).cols != D || op(i_comb).aux0 != d.r_k || op(i_comb).ptr0 != d.ed_y ||
        op(i_comb).ptr1 != d.sdown_y || op(i_comb).ptr2 != d.wt_va || op(i_comb).ptr3 != d.x_va)
        return fail("MoeExpertCombine operands not supported");
    if (!want(i_hnorm, ArResRmsQ8, "layer_output_norm ArResRmsQ8")) return false;
    if (op(i_hnorm).flags != 0u || op(i_hnorm).cols != D || op(i_hnorm).ptr0 != d.x_va ||
        op(i_hnorm).ptr1 != d.res_va || !op(i_hnorm).ptr2 || !op(i_hnorm).ptr3 || !op(i_hnorm).ptr4 ||
        op(i_hnorm).eps != d.eps)
        return fail("layer_output_norm shape/operands not supported");
    d.headnorm_gamma = op(i_hnorm).ptr2;
    d.hn_va = op(i_hnorm).ptr3;
    d.hs_va = op(i_hnorm).ptr4;
    // Trailing LM head launch (split off by mtp_run's tropical head): only validate its shape/operands so a
    // plan with a different head does not silently enter the fast path.
    if (!dense_ok(i_head, 0u, D, "output.weight")) return false;
    if (op(i_head).ptr2 != d.hn_va || op(i_head).ptr3 != d.hs_va)
        return fail("output.weight GEMV shape/operands not supported");
    if (!want(i_argmax, ReduceArgmax, "ReduceArgmax")) return false;
    *out = d;
    return true;
}

}  // namespace vegajet::vmling
