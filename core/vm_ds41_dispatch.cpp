// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_ds41_dispatch.hpp"
#include "ops/kernels/vj_ds41_verify_attn_abi.hpp"
#include "ops/kernels/vj_ds41_verify_dense_v2.hpp"
#include "ops/kernels/vj_ds41_verify_dense_v3.hpp"
#include "ops/kernels/vj_ds41_verify_dense_v4.hpp"
#include "ops/kernels/vj_ds41_verify_down_v3.hpp"
#include "ops/kernels/vj_ds41_verify_down_v4.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"
#include "ops/kernels/vj_ds41_head_batch.hpp"
#include "ops/kernels/vj_ds41_head_shortlist.hpp"
#include "ops/kernels/vj_ds41_verify_m12.hpp"
#include "ops/kernels/vj_ds41_verify_router_v3.hpp"
#include "core/vm_engine.hpp"
#include "core/ds41_scratch_alias.hpp"
#include "core/ds41_trunk_mega_env.hpp"
#include "core/ds41_shard_attn_tp3.hpp"
#include "core/ds41_ep3_moe.hpp"
#include "core/kfd_device.hpp"
#include "core/vm_layer_program.hpp"
#include "core/vm_lower_ds41.hpp"
#include "core/vm_weight_upload.hpp"
#include <cmath>

#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "ops/kernels/vj_ds41_dual_qkv_rms.hpp"
#include "ops/kernels/vj_ds41_hc_mega.hpp"
#include "ops/kernels/vj_ds41_hc_mega_v2.hpp"
#include "ops/kernels/vj_ds41_hc_boundary_v3.hpp"
#include "ops/kernels/vj_ds41_router_super.hpp"
#include "ops/kernels/vj_ds41_engram_gather.hpp"
#include "ops/kernels/vj_ds41_k7_q2.hip"
#include "ops/kernels/vj_ds41_fitq_act_bridge.hip"
#include "ops/kernels/vj_ds41_fitq_verify.hpp"
#include "ops/kernels/vj_ds41_fitq_gu.hip"
#include "ops/kernels/vj_ds41_fitq_ep3.hip"
#include "ops/kernels/vj_ds41_fitq_dynk_abi.hpp"
#include "ops/kernels/vj_ds41_q2_ffn.hpp"
#include "ops/kernels/vj_ds41_k7_v3.hpp"
#include "ops/kernels/vj_router_r3k6.h"
#include "ops/kernels/vj_ds41_raw_router_136_v2.hpp"
#include "ops/kernels/vj_ds41_trunk_gemv_b_v2.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace vegajet::vmds41 {
namespace {

bool no(std::string* why, const std::string& m) {
    if (why) *why = m;
    return false;
}

// Appends by-value kernel arguments with their natural alignment (the device ABI of the entry points).
struct Args {
    std::vector<uint8_t>* b;
    template <typename T> void put(T v) {
        while (b->size() % alignof(T)) b->push_back(0);
        const size_t at = b->size();
        b->resize(at + sizeof(T));
        std::memcpy(b->data() + at, &v, sizeof(T));
    }
    uint32_t off() const { return static_cast<uint32_t>(b->size()); }
};

struct Fp4RowArgs {
    uint64_t src, dst;
    uint32_t rows, dim, mode, dst_stride;
};
static_assert(sizeof(Fp4RowArgs) == 32);

void fin(vmling::Dispatch* o, const char* symbol, const char* object, uint32_t wg, uint32_t gx_blocks, uint32_t gy = 1,
         uint32_t gz = 1) {
    o->symbol = symbol;
    o->object = object;
    o->wg_x = wg;
    o->grid_x = gx_blocks * wg;
    o->grid_y = gy;
    o->grid_z = gz;
    o->kernarg_bytes = static_cast<uint32_t>(o->args.size());
}

uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

bool woa_37v_on() {
    const char* v = std::getenv("VJ_DS41_WOA_37V");
    if (!v || !*v) return false;
    const std::string t(v);
    return !(t == "0" || t == "off" || t == "false" || t == "no");
}

// VJ_DS41_FAST_MISC=1 (default 0, opt-in): warp-coalesced fp4_row + cached-key idx_select kernels.
bool fast_misc_on() {
    const char* v = std::getenv("VJ_DS41_FAST_MISC");
    if (!v || !*v) return false;
    const std::string t(v);
    return !(t == "0" || t == "off" || t == "false" || t == "no");
}

// VJ_DS41_ROUTER_DPP_136=1 (default 0, opt-in): 136-expert / top-6 Wave64 DPP router
// (vj_ds41_router_top6_136_kernel). Off leaves router_dpp_supported(136, 6) false and the
// existing 384/6, 128/3 selection untouched.
bool router_dpp_136_on() {
    const char* v = std::getenv("VJ_DS41_ROUTER_DPP_136");
    if (!v || !*v) return false;
    const std::string t(v);
    return !(t == "0" || t == "off" || t == "false" || t == "no");
}

}  // namespace

bool csa_olora_ultra_on() {
    const char* v = std::getenv("VJ_DS41_CSA_OLORA_ULTRA");
    return v && std::strcmp(v, "1") == 0;
}

bool csa_fast_on() {
    const char* v = std::getenv("VJ_DS41_CSA_FAST");
    return v && std::strcmp(v, "1") == 0;
}

bool csa_olora_object_enabled(std::string_view object) {
    if (object == kCsaFastObject) return csa_fast_on();
    return (object != kCsaUltraObject && object != kWoAW4UltraObject) || csa_olora_ultra_on();
}

static bool trunk_woa_v3_on() {
    const char* v = std::getenv("VJ_DS41_TRUNK_WOA_V3");
    return v && std::strcmp(v, "1") == 0;
}

bool olora_w4_v2_on() {
    const char* v = std::getenv("VJ_DS41_OLORA_W4_V2");
    if (!v || !*v) return false;
    const std::string t(v);
    return !(t == "0" || t == "off" || t == "false" || t == "no");
}

bool olora_w4_v2_object_enabled(const char* object) {
    return std::strcmp(object, kWoAW4V2Object) != 0 || olora_w4_v2_on() || trunk_woa_v3_on();
}

// VJ_DS41_HC_MEGA_V2=1 (opt-in, default OFF): tile-resident boundary schedule.
bool hc_mega_v2_on() {
    const char* v = std::getenv("VJ_DS41_HC_MEGA_V2");
    if (!v || !*v) return false;
    const std::string t(v);
    return !(t == "0" || t == "off" || t == "false" || t == "no");
}

bool hc_mega_v2_object_enabled(const char* object) {
    return std::strcmp(object, kHcMegaV2Object) != 0 || hc_mega_v2_on();
}

// VJ_DS41_VERIFY_MOE_V2=1 (opt-in, default OFF): weight-once M<=4 down + owner-only activation GU twins.
bool verify_moe_v2_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_MOE_V2");
    if (!v || !*v) return false;
    const std::string t(v);
    return !(t == "0" || t == "off" || t == "false" || t == "no");
}

bool verify_moe_v2_object_enabled(const char* object) {
    return (std::strcmp(object, kVerifyM4V2Object) != 0 && std::strcmp(object, kVerifyM6V2Object) != 0) ||
           verify_moe_v2_on();
}

const char* raw_router_v2_object_if_enabled() {
    const char* v = std::getenv("VJ_DS41_RAW_ROUTER_136_V2");
    return v && !std::strcmp(v, "1") ? vjrawrouter::kObject : nullptr;
}

const char* trunk_b_v2_object_if_enabled() {
    const char* v = std::getenv("VJ_DS41_TRUNK_B_V2");
    return v && !std::strcmp(v, "1") ? vjtrunkv2::kObject : nullptr;
}

bool verify_pmc_kill_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_PMC_KILL");
    return v && !std::strcmp(v, "1");
}

bool verify_lean_m2_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_LEAN_M2");
    if (!v || !*v) return false;
    return !std::strcmp(v, "1") || !std::strcmp(v, "on") || !std::strcmp(v, "true") || !std::strcmp(v, "yes");
}

// MEGA needs the canonical v5 producers, not a trunk_sol replacement.
static bool mega_sources() { return vjtm::enabled(); }

bool verify_sol_v2_on() {
    if (verify_pmc_kill_on()) return true;
    const char* v = std::getenv("VJ_DS41_VERIFY_SOL_V2");
    return v && !std::strcmp(v, "1");
}

bool verify_v5_sources_on() { return mega_sources() || verify_sol_v2_on(); }

bool verify_dense_v6_on() {
    if (!verify_sol_v2_on()) return false;
    const char* v = std::getenv("VJ_DS41_VERIFY_DENSE_V6");
    return !v || std::strcmp(v, "0");
}

bool verify_woa_v4_on() {
    if (!verify_gu_woa_v3_on() && !verify_sol_v2_on() && !verify_woa_csa_v2_on()) return false;
    const char* v = std::getenv("VJ_DS41_VERIFY_WOA_V4");
    return !v || std::strcmp(v, "0");
}

VerifyDense verify_dense_from_env() {
    // V5 promotes supported full octets over a V4 ragged-shape fallback.
    if (verify_v5_sources_on()) return VerifyDense::V4;
    const char* v4 = std::getenv("VJ_DS41_VERIFY_DENSE_V4");
    if (v4 && !std::strcmp(v4, "1")) return VerifyDense::V4;
    const char* v3 = std::getenv("VJ_DS41_VERIFY_DENSE_V3");
    if (v3 && !std::strcmp(v3, "1")) return VerifyDense::V3;
    const char* v2 = std::getenv("VJ_DS41_VERIFY_DENSE_V2");
    return v2 && !std::strcmp(v2, "1") ? VerifyDense::V2 : VerifyDense::Off;
}

const char* verify_dense_object(VerifyDense variant) {
    if (variant == VerifyDense::V4) return vjdensev4::kObject;
    return variant == VerifyDense::V3 ? vjdensev3::kObject :
           variant == VerifyDense::V2 ? vjdensev2::kObject : nullptr;
}

bool verify_down_v3_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_DOWN_V3");
    return v && std::strcmp(v, "1") == 0;
}

bool q2_moe_on() {
    const char* v = std::getenv("VJ_DS41_Q2_MOE_LAYERS");
    if (!v || !*v) return false;
    // Queried multiple times per layer on the verify path. Reparse only
    // when the setting changes, including in multi-plan host tests.
    static thread_local std::string csv;
    static thread_local bool enabled = false;
    if (csv != v) {
        csv = v;
        enabled = !vmplan::parse_hybrid_q2_layers(csv).empty();
    }
    return enabled;
}

bool q2_down_on() {
    const char* v = std::getenv("VJ_DS41_Q2_DOWN");
    return v && !std::strcmp(v, "1") && q2_moe_on();
}

bool verify_gu_compact_on() {
    if (verify_pmc_kill_on()) return true;
    const char* v = std::getenv("VJ_DS41_VERIFY_GU_COMPACT");
    return (v && !std::strcmp(v, "1")) || q2_moe_on();
}

bool verify_down_v4_on() {
    if (q2_down_on()) return true;
    const char* v = std::getenv("VJ_DS41_VERIFY_DOWN_V4");
    return v && std::strcmp(v, "1") == 0;
}

VerifyArVariant verify_ar_from_env() {
    namespace sp = vjds41split;
    const char* v5 = std::getenv("VJ_DS41_VERIFY_AR_V5");
    if (mega_sources() || (v5 && std::strcmp(v5, "1") == 0))
        return {VerifyAr::V5, sp::kArV5Kernel, sp::kArV5Object, vjds41batch::kTiles, sp::kArV5Threads};
    const char* v4 = std::getenv("VJ_DS41_VERIFY_AR_V4");
    if (v4 && std::strcmp(v4, "1") == 0)
        return {VerifyAr::V4, sp::kArV4Kernel, sp::kArV4Object, sp::kArV4Tiles, sp::kArV4Threads};
    const char* v3 = std::getenv("VJ_DS41_VERIFY_AR_POST_V3");
    if (v3 && std::strcmp(v3, "1") == 0)
        return {VerifyAr::V3, sp::kArV3Kernel, sp::kArV3Object, sp::kArV3Tiles, sp::kArV3Threads};
    const char* v2 = std::getenv("VJ_DS41_VERIFY_AR_POST_V2");
    if (v2 && std::strcmp(v2, "1") == 0)
        return {VerifyAr::V2, sp::kArV2Kernel, sp::kArV2Object, sp::kArV2Tiles, sp::kArThreads};
    return {VerifyAr::V1, sp::kArKernel, sp::kObjects[0], vjds41batch::kTiles, sp::kArThreads};
}

const char* verify_ar_symbol() { return verify_ar_from_env().symbol; }

bool verify_head_batch_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_HEAD_BATCH");
    return v && std::strcmp(v, "1") == 0;
}

bool lmhead_shortlist_fast_on() {
    const char* v = std::getenv("VJ_DS41_LMHEAD_SHORTLIST_FAST");
    return v && !std::strcmp(v, "1");
}

std::array<const char*, 5> verify_split_objects(bool ar_post_split) {
    namespace sp = vjds41split;
    if (verify_sol_v2_on())
        return {verify_ar_from_env().object, ar_post_split ? sp::kObjects[1] : nullptr,
                ar_post_split ? sp::kObjects[2] : nullptr, nullptr, nullptr};
    const auto* down = verify_down_v4_on() ? vjverify::downv4::kObjects :
                       verify_down_v3_on() ? vjverify::downv3::kObjects : nullptr;
    return {down || ar_post_split ? verify_ar_from_env().object : nullptr,
            ar_post_split ? sp::kObjects[1] : nullptr, ar_post_split ? sp::kObjects[2] : nullptr,
            down ? down[0] : nullptr, down ? down[1] : nullptr};
}

bool verify_gu_woa_v3_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_GU_WOA_V3");
    return v && std::strcmp(v, "1") == 0;
}

bool verify_woa_csa_v2_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_WOA_CSA_V2");
    if (!v || !*v) return false;
    const std::string t(v);
    return !(t == "0" || t == "off" || t == "false" || t == "no");
}

bool verify_gu_v4_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_GU_V4");
    return v && std::strcmp(v, "1") == 0;
}

bool verify_gu_v5_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_GU_V5");
    return v && std::strcmp(v, "1") == 0;
}

bool verify_gu_v6_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_GU_V6");
    return v && std::strcmp(v, "1") == 0;
}

std::array<const char*, 4> verify_gu_objects() {
    if (verify_gu_compact_on())
        return {"vj_ds41_verify_gu_m4_compact.hsaco", "vj_ds41_verify_gu_m6_compact.hsaco"};
    if (verify_gu_v6_on())
        return {"vj_ds41_verify_gu_m4_v3.hsaco", "vj_ds41_verify_gu_m6_v3.hsaco",
                "vj_ds41_verify_gu_m4_v6.hsaco", "vj_ds41_verify_gu_m6_v6.hsaco"};
    if (verify_gu_v5_on())
        return {"vj_ds41_verify_gu_m4_v3.hsaco", "vj_ds41_verify_gu_m6_v3.hsaco",
                "vj_ds41_verify_gu_m4_v5.hsaco", "vj_ds41_verify_gu_m6_v5.hsaco"};
    if (verify_gu_v4_on()) return {"vj_ds41_verify_gu_m4_v4.hsaco", "vj_ds41_verify_gu_m6_v4.hsaco"};
    if (verify_gu_woa_v3_on()) return {"vj_ds41_verify_gu_m4_v3.hsaco", "vj_ds41_verify_gu_m6_v3.hsaco"};
    return {};
}

// HC and RMS pair are independent opt-ins.
bool hc_pre_fast_on() {
    const char* v = std::getenv("VJ_DS41_HC_PRE_FAST");
    if (!v || !*v) return false;
    const std::string t(v);
    return !(t == "0" || t == "off" || t == "false" || t == "no");
}

bool hc_pre_v2_on() {
    const char* v = std::getenv("VJ_DS41_HC_PRE_V2");
    if (!v || !*v) return false;
    const std::string t(v);
    return !(t == "0" || t == "off" || t == "false" || t == "no");
}

bool hc_pre_v2_object_enabled(const char* object) {
    return std::strcmp(object, kHcPreV2Object) != 0 || hc_pre_v2_on();
}

bool moe_ep3_on() { return vegajet::ds41::ep3::enabled(); }

bool pack_ep3_alltoall(const char* symbol, const void* args, uint64_t args_bytes,
                       uint64_t rx_capacity_bytes, vmling::Dispatch* out, std::string* why) {
    namespace ep3 = vegajet::ds41::ep3;
    if (!out || !symbol || !args || args_bytes != sizeof(ep3::Ep3AllToAllArgs))
        return no(why, "ep3 alltoall: invalid ABI descriptor size");
    if (!moe_ep3_on()) return no(why, "ep3 alltoall: VJ_DS41_MOE_EP3=1 is not enabled");
    const bool valid_sym =
        std::strcmp(symbol, "vj_ds41_ep3_dispatch_post") == 0 ||
        std::strcmp(symbol, "vj_ds41_ep3_dispatch_wait") == 0 ||
        std::strcmp(symbol, "vj_ds41_ep3_combine_post") == 0 ||
        std::strcmp(symbol, "vj_ds41_ep3_combine_reduce") == 0 ||
        std::strcmp(symbol, "vj_ds41_ep3_alltoall_fused") == 0;
    if (!valid_sym) return no(why, "ep3 alltoall: unknown kernel symbol");
    ep3::Ep3AllToAllArgs desc{};
    std::memcpy(&desc, args, sizeof(desc));
    if (!ep3::validate_args(desc, rx_capacity_bytes))
        return no(why, "ep3 alltoall: failed descriptor/RX/epoch validation");
    const auto* p = reinterpret_cast<const uint8_t*>(&desc);
    out->args.assign(p, p + sizeof(desc));
    fin(out, symbol, "vj_ds41_ep3_alltoall.hsaco", ep3::kThreadsPerTile, ep3::kTiles, 1u);
    return true;
}

bool pack_fitq_ep3(unsigned stage, const FitqRoute& r, uint32_t first, uint32_t total,
                   vmling::Dispatch* out, std::string* why) {
    namespace ep = vegajet::ds41::ep3;
    namespace mf = vjpack::manifest;
    using S = ep::Scratch;
    constexpr uint32_t dim=ep::kDim, inter=ep::kInterFull;
    constexpr uint32_t gu=mf::fitq_t3_bytes(inter,dim), dn=mf::fitq_t3_bytes(dim,inter);
    if (!out || stage>6 || !r.m || r.m>ep::kMaxM || total<6 || !ep::valid_slice(first,r.experts,total) ||
        !r.gate || !r.up || !r.down || !r.ids || !r.x || !r.scratch ||
        ((r.scratch|r.gate|r.up|r.down)&15) || ((r.x|r.ids)&3) ||
        r.x>UINT64_MAX-r.m*dim*4 || r.ids>UINT64_MAX-r.m*6*4 ||
        r.scratch>UINT64_MAX-S::bytes || r.down>UINT64_MAX-ep::kSignBytes-uint64_t(r.experts)*dn ||
        std::max(r.gate,r.up)>UINT64_MAX-uint64_t(r.experts)*gu)
        return no(why,"bad EP3 FITQ route");
    const uint64_t gi=r.down+uint64_t(r.experts)*dn, go=gi+dim/8, di=go+inter/8, dout=di+inter/8;
    const auto put=[&](const auto& a, const char* symbol, const char* object, uint32_t wg, uint32_t blocks) {
        const auto* p=reinterpret_cast<const uint8_t*>(&a);
        out->args.assign(p,p+sizeof a);
        fin(out,symbol,object,wg,blocks,stage ? 6*r.m : r.m);
    };
    const uint64_t b=r.scratch;
    const bool down=stage>=4;
    const uint32_t rows=down ? dim : inter, k=down ? inter : dim;
    if (stage==0 || stage==4) {
        put(fitq_act::Args{down ? b+S::act : r.x,down ? di : gi,b+(down ? S::frames : S::input),k,0},
            down ? "vj_ds41_fitq_ep3_bridge" : "vj_ds41_fitq_act_bridge",
            down ? "vj_ds41_fitq_ep3.hsaco" : "vj_ds41_fitq_act_bridge.hsaco",down ? 384 : 512,1);
    } else if (stage==3 || stage==6) {
        put(fitq_hdr::InverseArgs{b+(down ? S::dy : S::gate),down ? dout : go,down ? 0 : b+S::up,
                                  down ? 0 : go,b+(down ? S::result : S::act),rows,fitq_hdr::abi_v1},
            "vj_ds41_fitq_inverse_hdr","vj_ds41_fitq_dot4_hdr.hsaco",64,rows/128);
    } else {
        const uint64_t bank=down ? r.down : stage==1 ? r.gate : r.up;
        const uint32_t stride=down ? dn : gu;
        fitq_hdr::GemvArgs g{bank,bank+stride-2*rows,b+(down ? S::frames : S::input),
                            b+(down ? S::dy : stage==1 ? S::gate : S::up),0,rows,k,mf::kFitqT3Unit,fitq_hdr::abi_v1};
        put(fitq_ep3::Project{{g,r.ids,stride,r.experts},first,total},
            "vj_ds41_fitq_ep3_project","vj_ds41_fitq_ep3.hsaco",256,rows/16);
    }
    return true;
}

// Select exactly one ELF at setup: R and stock export the same scalar ABI.
const char* fitq_scalar_gu_object() {
    const char* v = std::getenv("VJ_DS41_FITQ_GU_R");
    return v && !std::strcmp(v, "1") ? "vj_ds41_fitq_gu_r.hsaco" : "vj_ds41_fitq_gu.hsaco";
}

bool fitq_gu_m12_g37_on() {
    const char* v = std::getenv("VJ_DS41_FITQ_GU_M12_G37");
    return v && !std::strcmp(v, "1");
}

bool fitq_shared_fused_on() {
    const char* v = std::getenv("VJ_DS41_SHARED_COMBINE_FUSED");
    return v && !std::strcmp(v, "1");
}

bool pack_fitq_route(unsigned stage, const FitqRoute& r, vmling::Dispatch* out, std::string* why) {
    namespace mf = vjpack::manifest;
    if (!out || !r.m || r.m>12 || stage > kFitqRawDownH128Stage || !r.gate || !r.up || !r.down || !r.x || !r.ids || !r.scratch ||
        (r.scratch & 15) || r.experts < 6 || r.experts > 384) return no(why, "bad FITQ route");
    constexpr uint32_t dim = 5120, inter = 768, slots = 6;
    constexpr uint32_t gu_stride = mf::fitq_t3_bytes(inter, dim), dn_stride = mf::fitq_t3_bytes(dim, inter);
    // A Q2 down bank is shorter: its shared sign tail follows experts x the Q2 record.
    const uint64_t sign_stride = r.q2 ? vjq2ffn::dn_expert_bytes : dn_stride;
    const uint64_t gi = r.down + uint64_t(r.experts)*sign_stride, go = gi + dim/8;
    const uint64_t di = go + inter/8, dout = di + inter/8;
    const auto pairs = slots*r.m;
    const uint64_t dy = r.scratch + pairs*dim*4, gate = dy + pairs*dim*4;
    const uint64_t up = gate + pairs*inter*4, act = up + pairs*inter*4;
    const uint64_t frame = act + pairs*inter*4 + 8, frames = frame + 5136*r.m;
    const auto put = [&](const auto& a, const char* symbol, uint32_t wg, uint32_t blocks, bool bridge = false) {
        const auto* p = reinterpret_cast<const uint8_t*>(&a);
        out->args.assign(p, p+sizeof(a));
        fin(out, symbol, bridge ? "vj_ds41_fitq_act_bridge.hsaco" :
            stage == kFitqGuStage ? fitq_scalar_gu_object() : "vj_ds41_fitq_dot4_hdr.hsaco",
            wg, blocks, stage ? pairs : r.m);
    };
    if (r.q2) {
        // Bounded-quality VJ_Q2G64 banks: the GU (7) and raw down (15) GEMVs are replaced; the act
        // bridge (0) and the scalar bridge (12) stay stock and read the sign tail computed above.
        if (r.m != 1 || r.dynk.abi || r.q2 != 1 || ((r.gate | r.up | r.down) & 15))
            return no(why, "FITQ Q2: scalar M=1 Q2 banks only (no dynamic-k)");
        if (stage == kFitqGuStage) {
            const vjq2ffn::GuArgs a{r.gate, r.up, frame, r.ids, gate, up, r.experts, vjq2ffn::abi_v1};
            out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
            fin(out, vjq2ffn::kGuSymbol, vjq2ffn::kGuObject, vjq2ffn::gu_threads, vjq2ffn::gu_grid_x, vjq2ffn::slots);
            return true;
        }
        if (stage == kFitqRawDownH128Stage) {
            const vjq2ffn::DownArgs a{r.down, frames, r.ids, dout, r.scratch, r.experts, vjq2ffn::abi_v1};
            out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
            fin(out, vjq2ffn::kDownSymbol, vjq2ffn::kDownObject, vjq2ffn::dn_threads, vjq2ffn::dn_grid_x, vjq2ffn::slots);
            return true;
        }
        if (stage != 0 && stage != kFitqScalarBridgeStage)
            return no(why, "FITQ Q2: stage " + std::to_string(stage) + " has no Q2 kernel (raw route 0/7/12/15 only)");
    }
    if (stage == kFitqRawGuStage || stage == kFitqRawDownStage) {
        if (r.m != 1) return no(why, "FITQ raw fusion requires scalar routing");
        if (stage == kFitqRawGuStage) {
            // Raw GU reuses the by-value layout, not the Q8 frame convention.
            fitq_hdr::GemvArgs g{r.gate, r.gate+gu_stride-2*inter, r.x, gate, gi, inter, dim,
                                 mf::kFitqT3Unit, fitq_hdr::abi_v1};
            put(fitq_hdr::GuArgs{{g,r.ids,gu_stride,r.experts},r.up,up}, "vj_ds41_fitq_raw_gu", 512, inter/16);
        } else {
            fitq_hdr::GemvArgs g{r.down, r.down+dn_stride-2*dim, gate, r.scratch, dout, dim, inter,
                                 mf::kFitqT3Unit, fitq_hdr::abi_v1};
            put(fitq_hdr::RawDownArgs{{g,r.ids,dn_stride,r.experts},up,go,di}, "vj_ds41_fitq_raw_down", 512, dim/256);
        }
        out->object = out->symbol + ".hsaco";
        return true;
    }
    if (stage == kFitqDownH128Stage || stage == kFitqBatchDownStage || stage == kFitqRawDownH128Stage) {
        const bool raw = stage == kFitqRawDownH128Stage;
        const bool grouped = stage == kFitqBatchDownStage;
        if (grouped != (r.m > 1)) return no(why, "FITQ down H128 routing width mismatch");
        // Unlike stage 5, signs are applied after the inverse and the result
        // goes directly to the combine input, not the rotated dy plane.
        fitq_hdr::GemvArgs g{r.down, r.down+dn_stride-2*dim, frames, r.scratch, dout,
                             dim, inter, mf::kFitqT3Unit, fitq_hdr::abi_v1};
        if (r.dynk.abi && !grouped) {
            if (!r.weights || (r.weights & 3) || !fitq_dynk::policy_valid(r.dynk)) return no(why, "FITQ dynk down: bad weights/policy");
            put(fitq_dynk::DownArgs{fitq_hdr::RoutedArgs{g, r.ids, dn_stride, r.experts}, r.weights, r.dynk},
                raw ? fitq_dynk::kRawDownSymbol : fitq_dynk::kDownSymbol, raw ? 256 : 512, dim/128);
            out->object = raw ? fitq_dynk::kRawDownObject : fitq_dynk::kDownObject;
            return true;
        }
        put(fitq_hdr::RoutedArgs{g, r.ids, dn_stride, r.experts},
            raw ? kFitqRawDownH128 : grouped ? "vj_ds41_fitq_down_h128_m" : "vj_ds41_fitq_down_h128",
            raw ? 256 : 512, dim/128);
        out->object = out->symbol + ".hsaco";
        return true;
    }
    if (stage == kFitqBatchBridgeStage || stage == kFitqScalarBridgeStage) {
        if ((stage == kFitqScalarBridgeStage) != (r.m == 1)) return no(why, "FITQ bridge routing width mismatch");
        if (r.dynk.abi && stage == kFitqScalarBridgeStage) {
            if (!r.weights || (r.weights & 3) || !fitq_dynk::policy_valid(r.dynk)) return no(why, "FITQ dynk bridge: bad weights/policy");
            put(fitq_dynk::BridgeArgs{fitq_verify::GuBridge{gate, up, go, di, frames}, r.ids, r.weights, r.experts, 0u, r.dynk},
                fitq_dynk::kBridgeSymbol, 384, 1);
            out->object = fitq_dynk::kBridgeObject;
            return true;
        }
        put(fitq_verify::GuBridge{gate, up, go, di, frames}, kFitqBatchBridge, 384, 1);
        out->object = "vj_ds41_fitq_t3_gu_m.hsaco";
        return true;
    }
    if (stage == kFitqGuStage || stage == kFitqBatchGuStage) {
        const bool grouped = stage == kFitqBatchGuStage;
        if (grouped != (r.m > 1)) return no(why, "FITQ fused GU routing width mismatch");
        fitq_hdr::GemvArgs g{r.gate, r.gate+gu_stride-2*inter, frame, gate, 0, inter, dim,
                             mf::kFitqT3Unit, fitq_hdr::abi_v1};
        if (r.dynk.abi && !grouped) {
            // Rung 2a: same grid, stock GuArgs prefix + router weights + policy.
            if (!r.weights || (r.weights & 3) || !fitq_dynk::policy_valid(r.dynk)) return no(why, "FITQ dynk GU: bad weights/policy");
            put(fitq_dynk::GuArgs{fitq_hdr::GuArgs{{g,r.ids,gu_stride,r.experts},r.up,up},r.weights,r.dynk},
                fitq_dynk::kGuSymbol, 256, inter/16);
            out->object = fitq_dynk::kGuObject;
            return true;
        }
        put(fitq_hdr::GuArgs{{g,r.ids,gu_stride,r.experts},r.up,up},
            grouped ? kFitqBatchGu : "vj_ds41_fitq_t3_gu_hdr", grouped ? 512 : 256, inter/16);
        if (grouped) {
            // Preserve all 72 slots in the ABI and scratch layout. Only the
            // dedicated entry understands the shortened workgroup grid.
            if (r.m == fitq_verify::max_m && fitq_gu_m12_g37_on()) {
                out->symbol = kFitqBatchGuG37;
                out->grid_y = fitq_verify::gu_g37;
                out->object = "vj_ds41_fitq_t3_gu_m_g37.hsaco";
            } else {
                out->object = "vj_ds41_fitq_t3_gu_m.hsaco";
            }
        }
        return true;
    }
    const bool dn = stage >= 4;
    const uint32_t rows = dn ? dim : inter, k = dn ? inter : dim;
    if (stage == 0 || stage == 4) {
        put(fitq_act::Args{dn ? act : r.x, dn ? di : gi, dn ? frames : frame, k, 0},
            "vj_ds41_fitq_act_bridge", dn ? 384 : 512, 1, true);
    } else if (stage == 3 || stage == 6) {
        put(fitq_hdr::InverseArgs{dn ? dy : gate, dn ? dout : go, dn ? 0 : up, dn ? 0 : go,
                                  dn ? r.scratch : act, rows, fitq_hdr::abi_v1},
            "vj_ds41_fitq_inverse_hdr", 64, rows/128);
    } else {
        const uint64_t bank = dn ? r.down : stage == 1 ? r.gate : r.up;
        const uint32_t stride = dn ? dn_stride : gu_stride;
        fitq_hdr::GemvArgs g{bank, bank+stride-2*rows, dn ? frames : frame, dn ? dy : stage == 1 ? gate : up,
                             0, rows, k, mf::kFitqT3Unit, fitq_hdr::abi_v1};
        // Batch ids points to the immutable Group table rather than raw router ids.
        put(fitq_hdr::RoutedArgs{g, r.ids, stride, r.experts},
            r.m>1 ? "vj_ds41_fitq_t3_verify_m" : "vj_ds41_fitq_t3_routed_hdr", 256, rows/(r.m>1 ? 16 : 4));
        if (r.m>1) out->object="vj_ds41_fitq_t3_verify_m.hsaco";
    }
    return true;
}

bool pack_fitq_gemv(uint32_t format, const FitqGemvArgs& a, uint64_t bytes, vmling::Dispatch* out, std::string* why) {
    const auto size = vmengine::fitq_image_bytes(format, a.rows, a.k);
    if (!out || !size || bytes != size || !a.codes || (a.codes & 15) || a.codes > UINT64_MAX-size ||
        a.s_row != a.codes + size - 2ull*a.rows || !a.xq || (a.xq & 15) || !a.out || (a.out & 3) || a.reserved ||
        a.rows > 5120 || a.k > 5120 || !(a.step >= 0) || !std::isfinite(a.step) || !(a.unit > 0) ||
        !std::isfinite(a.unit) || std::abs(int64_t(a.suma)) > 127ll*a.k) return no(why, "bad FITQ GEMV image or activation");
    const auto symbol = format == vjpack::manifest::VJ_FMT_FITQ_T2 ? "vj_ds41_fitq_t2_gemv" :
                        format == vjpack::manifest::VJ_FMT_FITQ_T25 ? "vj_ds41_fitq_t2p5_gemv" : "vj_ds41_fitq_t3_gemv";
    out->args.clear();
    Args{&out->args}.put(a);
    fin(out, symbol, "vj_ds41_fitq_dot4.hsaco", 256, 240);
    return true;
}

bool pack_fitq_fwht(const FitqFwhtArgs& a, vmling::Dispatch* out, std::string* why) {
    if (!out || !a.x || !a.xq || !a.xs || (a.x & 3) || (a.xs & 3) || !a.blocks || a.blocks > UINT32_MAX/128 || a.reserved)
        return no(why, "bad FITQ H128 input");
    out->args.clear();
    Args{&out->args}.put(a);
    fin(out, "vj_ds41_fwht_h128_q8", "vj_ds41_fitq_dot4.hsaco", 256, 240);
    return true;
}

bool select_router_variant(uint32_t n_experts, uint32_t top_k, RouterVariant* out, std::string* why) {
    if (n_experts < 1 || n_experts > 384) return no(why, "router: n_experts " + std::to_string(n_experts) + " outside 1..384 (R <= 6 per lane)");
    const uint32_t r = cdiv(n_experts, 64);
    if (top_k != 3 && top_k != 6) return no(why, "router: no variant for top_k " + std::to_string(top_k) + " (built: 3, 6)");
    if (out) {
        out->r = r;
        out->k = top_k;
        out->symbol = "vj_router_sqrtsf_topp_r" + std::to_string(r) + "k" + std::to_string(top_k);
        out->object = "vj_router_r" + std::to_string(r) + "k" + std::to_string(top_k) + ".hsaco";
    }
    return true;
}

uint32_t olora_tile(uint32_t m) { return m == 0 || m > 8 ? 0 : (m <= 1 ? 1 : (m <= 2 ? 2 : (m <= 4 ? 4 : 8))); }

bool pack_hc_split(const HcSplitIn& in, vmling::Dispatch* out, std::string* why) {
    if (in.hc != 4) return no(why, "hc split: the kernel is built for hc_mult 4 (got " + std::to_string(in.hc) + ")");
    if (!in.n || !in.iters) return no(why, "hc split: n and iters must be non-zero");
    if (!in.mixes || !in.scale || !in.base || !in.pre || !in.post || !in.comb) return no(why, "hc split: an unbound operand");
    if (in.mixes_bytes < uint64_t(in.n) * 24 * 4) return no(why, "hc split: mixes value smaller than n x 24 floats");
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.mixes); a.put<uint64_t>(in.scale); a.put<uint64_t>(in.base);
    a.put<uint64_t>(in.pre); a.put<uint64_t>(in.post); a.put<uint64_t>(in.comb);
    a.put<uint32_t>(in.n); a.put<uint32_t>(in.iters); a.put<float>(in.eps);
    fin(out, "vj_ds41_hc_split_sinkhorn", "vj_ds41_hc.hsaco", 64, cdiv(in.n, 64));
    return true;
}

bool pack_hc_pre(const HcPreIn& in, vmling::Dispatch* out, std::string* why) {
    if (in.hc != 4 || !in.dim || !in.n) return no(why, "hc pre: needs hc_mult 4 and non-zero n / dim");
    if (!in.x || !in.pre || !in.y) return no(why, "hc pre: an unbound operand");
    if (in.x_bytes < uint64_t(in.n) * 4 * in.dim * 4 || in.y_bytes < uint64_t(in.n) * in.dim * 4)
        return no(why, "hc pre: x / y value too small (fp32 [n][4][dim] -> [n][dim])");
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.x); a.put<uint64_t>(in.pre); a.put<uint64_t>(in.y);
    a.put<uint32_t>(in.n); a.put<uint32_t>(in.dim);
    fin(out, "vj_ds41_hc_pre", "vj_ds41_hc.hsaco", 256, cdiv(in.dim, 256), in.n);
    return true;
}

bool pack_hc_post(const HcPostIn& in, vmling::Dispatch* out, std::string* why) {
    if (in.hc != 4 || !in.dim || !in.n) return no(why, "hc post: needs hc_mult 4 and non-zero n / dim");
    if (!in.f || !in.res || !in.post || !in.comb || !in.y) return no(why, "hc post: an unbound operand");
    if (in.f_bytes < uint64_t(in.n) * in.dim * 4 || in.res_bytes < uint64_t(in.n) * 4 * in.dim * 4 ||
        in.y_bytes < uint64_t(in.n) * 4 * in.dim * 4)
        return no(why, "hc post: f / residual / y value too small");
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.f); a.put<uint64_t>(in.res); a.put<uint64_t>(in.post); a.put<uint64_t>(in.comb); a.put<uint64_t>(in.y);
    a.put<uint32_t>(in.n); a.put<uint32_t>(in.dim);
    fin(out, "vj_ds41_hc_post", "vj_ds41_hc.hsaco", 256, cdiv(in.dim, 256), in.n);
    return true;
}

bool pack_hc_pre_fused(const HcPreFusedIn& in, vmling::Dispatch* out, std::string* why) {
    if (in.n == 0 || in.dim == 0) return no(why, "hc pre fused: n and dim must be non-zero");
    if (in.dim > kHcPreMaxDim || (in.dim & 31u)) return no(why, "hc pre fused: dim must be a multiple of 32 and <= 5120");
    if (in.iters == 0) return no(why, "hc pre fused: iters must be non-zero");
    // norm_w == 0 is valid: rmsnorm_absorb folded the gamma into the downstream projections and the kernel skips it.
    if (!in.x || !in.hc_fn || !in.hc_scale || !in.hc_base || !in.pre_in || !in.pre || !in.post || !in.comb)
        return no(why, "hc pre fused: an unbound operand");
    if (in.flags & ~(kHcPreOutF32 | kHcPreOutBf16 | kHcPreOutQ8 | kHcPreOutQ8_1 | kHcPreSkipMixes))
        return no(why, "hc pre fused: unknown flag bits");
    const uint64_t n = in.n, dim = in.dim, nb = dim / 32u;
    if (in.x_bytes < n * 4u * dim * 4u) return no(why, "hc pre fused: x is not a fp32 [n][4][dim] image");
    if (in.pre_in_bytes < n * 4u * 4u) return no(why, "hc pre fused: pre_in is not a fp32 [n][4] image");
    if (in.pre_bytes < n * 4u * 4u || in.post_bytes < n * 4u * 4u || in.comb_bytes < n * 16u * 4u)
        return no(why, "hc pre fused: pre / post / comb value too small");
    if ((in.flags & kHcPreOutF32) && (!in.y || in.y_bytes < n * dim * 4u))
        return no(why, "hc pre fused: kOutF32 needs y [n][dim] fp32");
    if ((in.flags & kHcPreOutBf16) && (!in.ybf16 || in.ybf16_bytes < n * dim * 2u))
        return no(why, "hc pre fused: kOutBf16 needs ybf16 [n][dim] bf16");
    if ((in.flags & kHcPreOutQ8) && (!in.yq8 || !in.yq8s || in.yq8_bytes < n * dim || in.yq8s_bytes < n * nb * 4u))
        return no(why, "hc pre fused: kOutQ8 needs yq8 [n][dim] int8 and yq8s [n][dim/32] fp32");
    if ((in.flags & kHcPreOutQ8_1) && (!in.yq1 || in.yq1_bytes < n * nb * 36u))
        return no(why, "hc pre fused: kOutQ8_1 needs yq1 [n][dim/32] 36 B blocks");
    // Workgroup geometry:
    //   * decode (n == 1 with an arrival word and mixes enabled): 25 WGs (legacy) or 193 WGs (fast);
    //   * n > 1 / status == 0 / kSkipMixes: one self-contained workgroup per token.
    // Only export output pointers whose flag bit is set: an unflagged pointer is neither capacity-checked
    // nor a kernel output, so passing it through would let a device write reach an unvalidated address.
    const uint64_t y_ptr = (in.flags & kHcPreOutF32) ? in.y : 0ull;
    const uint64_t ybf16_ptr = (in.flags & kHcPreOutBf16) ? in.ybf16 : 0ull;
    const uint64_t yq8_ptr = (in.flags & kHcPreOutQ8) ? in.yq8 : 0ull;
    const uint64_t yq8s_ptr = (in.flags & kHcPreOutQ8) ? in.yq8s : 0ull;
    const uint64_t yq1_ptr = (in.flags & kHcPreOutQ8_1) ? in.yq1 : 0ull;
    const bool decode_multi = in.n == 1u && in.status != 0ull && !(in.flags & kHcPreSkipMixes);
    if (!in.force_legacy_fused && (hc_pre_v2_on() || hc_pre_fast_on()) && decode_multi) {
        const bool v2 = hc_pre_v2_on();
        if (!in.scratch || in.scratch_bytes < kHcPreFastScratchBytes)
            return no(why, std::string(v2 ? "hc pre v2: " : "hc pre fast: ") + "missing/undersized scratch (" +
                               std::to_string(kHcPreFastScratchBytes) + " B required)");
        out->args.clear();
        Args fa{&out->args};
        fa.put<uint64_t>(in.x); fa.put<uint64_t>(in.hc_fn); fa.put<uint64_t>(in.hc_scale); fa.put<uint64_t>(in.hc_base);
        fa.put<uint64_t>(in.pre_in); fa.put<uint64_t>(in.norm_w);
        fa.put<uint64_t>(in.pre); fa.put<uint64_t>(in.post); fa.put<uint64_t>(in.comb);
        fa.put<uint64_t>(y_ptr); fa.put<uint64_t>(ybf16_ptr); fa.put<uint64_t>(yq8_ptr); fa.put<uint64_t>(yq8s_ptr);
        fa.put<uint64_t>(yq1_ptr); fa.put<uint64_t>(in.status); fa.put<uint64_t>(in.scratch);
        fa.put<uint32_t>(in.n); fa.put<uint32_t>(in.dim); fa.put<uint32_t>(in.iters); fa.put<uint32_t>(in.flags);
        fa.put<float>(in.hc_eps); fa.put<float>(in.norm_eps);
        if (out->args.size() != 152u) return no(why, "hc pre v2: internal kernarg size error");
        if (v2) fin(out, kHcPreV2Symbol, kHcPreV2Object, 256, kHcPreV2Blocks);
        else fin(out, "vj_ds41_hc_pre_fast", "vj_ds41_hc_pre_fast.hsaco", 256, kHcPreFastBlocks);
        return true;
    }
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.x); a.put<uint64_t>(in.hc_fn); a.put<uint64_t>(in.hc_scale); a.put<uint64_t>(in.hc_base);
    a.put<uint64_t>(in.pre_in); a.put<uint64_t>(in.norm_w);
    a.put<uint64_t>(in.pre); a.put<uint64_t>(in.post); a.put<uint64_t>(in.comb);
    a.put<uint64_t>(y_ptr); a.put<uint64_t>(ybf16_ptr); a.put<uint64_t>(yq8_ptr); a.put<uint64_t>(yq8s_ptr);
    a.put<uint64_t>(yq1_ptr); a.put<uint64_t>(in.status);
    a.put<uint32_t>(in.n); a.put<uint32_t>(in.dim); a.put<uint32_t>(in.iters); a.put<uint32_t>(in.flags);
    a.put<float>(in.hc_eps); a.put<float>(in.norm_eps);
    if (out->args.size() != 144u) return no(why, "hc pre fused: internal kernarg size error");
    // Legacy decode grid: 25 WGs = 24 mix-row WGs + 1 concurrent hc_pre/RMSNorm/quant lane.
    const uint32_t blocks = decode_multi ? 25u : in.n;
    fin(out, "vj_ds41_hc_pre_fused", "vj_ds41_hc_pre_fused.hsaco", 256, blocks);
    return true;
}

bool pack_hc_post_ar_fused(const HcPostArFusedIn& in, vmling::Dispatch* out, uint32_t* epoch_offset, std::string* why) {
    if (in.n == 0 || in.dim == 0) return no(why, "hc post ar fused: n and dim must be non-zero");
    if (in.dim & 1u) return no(why, "hc post ar fused: dim must be even");
    if (in.tile_rows == 0 || (in.tile_rows & 1u)) return no(why, "hc post ar fused: tile_rows must be even and non-zero");
    if (in.splits == 0) return no(why, "hc post ar fused: splits must be non-zero");
    if (in.splits > 1 && !in.counters) return no(why, "hc post ar fused: splits > 1 needs counters");
    if (in.nranks < 1 || in.nranks > kHcPostMaxRanks || in.me >= in.nranks)
        return no(why, "hc post ar fused: nranks must be 1..3 and me < nranks");
    if (in.epoch == 0) return no(why, "hc post ar fused: epoch must be non-zero");
    if (in.wire > 1u) return no(why, "hc post ar fused: wire must be 0 (fp32) or 1 (fp16)");
    if (in.flags != 0) return no(why, "hc post ar fused: no flags are defined");
    if (!in.partial || !in.rx || !in.flag || !in.post || !in.comb || !in.res)
        return no(why, "hc post ar fused: an unbound operand");
    for (uint32_t c = 0; c < in.nranks; ++c)
        if (!in.peer_rx[c] || !in.peer_flag[c]) return no(why, "hc post ar fused: missing peer AllReduce buffer");
    const uint64_t tiles = cdiv(in.dim, in.tile_rows);
    if (tiles > kHcPostMaxTiles) return no(why, "hc post ar fused: tiles > 40 (flag slot limit)");
    const uint64_t n = in.n, dim = in.dim;
    if (in.partial_bytes < n * dim * (in.wire == 1u ? 2u : 4u))
        return no(why, "hc post ar fused: partial is smaller than its [n][dim] wire image");
    if (in.post_bytes < n * 4u * 4u || in.comb_bytes < n * 16u * 4u || in.res_bytes < n * 4u * dim * 4u)
        return no(why, "hc post ar fused: post / comb / res value too small");
    if (in.dst && in.dst_bytes < n * 4u * dim * 4u) return no(why, "hc post ar fused: dst value too small");
    if (in.out && in.out_bytes < n * dim * 4u) return no(why, "hc post ar fused: out value too small");
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.partial); a.put<uint64_t>(in.rx);
    for (uint32_t c = 0; c < kHcPostMaxRanks; ++c) a.put<uint64_t>(in.peer_rx[c]);
    a.put<uint64_t>(in.flag);
    for (uint32_t c = 0; c < kHcPostMaxRanks; ++c) a.put<uint64_t>(in.peer_flag[c]);
    a.put<uint64_t>(in.counters); a.put<uint64_t>(in.post); a.put<uint64_t>(in.comb); a.put<uint64_t>(in.res);
    a.put<uint64_t>(in.dst); a.put<uint64_t>(in.out); a.put<uint64_t>(in.status);
    a.put<uint32_t>(in.n); a.put<uint32_t>(in.dim); a.put<uint32_t>(in.tile_rows); a.put<uint32_t>(in.splits);
    a.put<uint32_t>(in.me); a.put<uint32_t>(in.nranks); a.put<uint32_t>(in.wire); a.put<uint32_t>(in.flags);
    const uint32_t epoch_off = a.off();
    a.put<uint32_t>(in.epoch);
    while (out->args.size() < 168u) out->args.push_back(0u);  // VjDs41HcPostArArgs tail padding (align 8)
    if (out->args.size() != 168u) return no(why, "hc post ar fused: internal kernarg size error");
    if (epoch_offset) *epoch_offset = epoch_off;
    fin(out, "vj_ds41_hc_post_ar_fused", "vj_ds41_hc_post_ar_fused.hsaco", 256, static_cast<uint32_t>(tiles) * in.splits);
    return true;
}

bool pack_hc_boundary_fused(const HcBoundaryIn& in, vmling::Dispatch* out, uint32_t* epoch_offset, std::string* why) {
    if (in.dim == 0 || in.dim > kHcPreMaxDim || (in.dim & 31u)) return no(why, "hc boundary fused: dim must be a multiple of 32 and <= 5120");
    if (in.tile_rows == 0 || (in.tile_rows & 1u)) return no(why, "hc boundary fused: tile_rows must be even and non-zero");
    if (in.nranks < 1 || in.nranks > kHcPostMaxRanks || in.me >= in.nranks)
        return no(why, "hc boundary fused: nranks must be 1..3 and me < nranks");
    if (in.epoch == 0) return no(why, "hc boundary fused: epoch must be non-zero");
    if (in.wire > 1u) return no(why, "hc boundary fused: wire must be 0 (fp32) or 1 (fp16)");
    if (in.iters == 0) return no(why, "hc boundary fused: iters must be non-zero");
    const bool mega_family = in.mega || in.mega_v2 || in.boundary_v3;
    const uint64_t need_scratch = in.boundary_v3 ? vjhcboundaryv3::kScratchBytes :
                                  in.mega_v2 ? vjhcmegav2::kScratchBytes : vjhcmega::kScratchBytes;
    const char* wob_t64_env = std::getenv("VJ_DS41_RAW_WOB_MEGA_T64");
    const bool wob_t64 = wob_t64_env && !std::strcmp(wob_t64_env, "1");
    const char* wob59 = std::getenv("VJ_DS41_RAW_WOB_MEGA_59");
    const bool tile59 = in.tile_rows == 88u && wob59 && !std::strcmp(wob59, "1");
    const bool raw_tile_ok = in.tile_rows == 128u || (wob_t64 && in.tile_rows == 80u) || tile59;
    if (in.raw_projections && (!in.boundary_v3 || (in.raw_projections & 15u) || !raw_tile_ok ||
                               in.flags != kHcPreOutF32 || in.mega_v2))
        return no(why, "raw mega: invalid projection table, tile or activation format");
    const uint32_t family_tile = in.raw_projections ? vjhcmega::kTile : in.tile_rows;
    if (mega_family && (!vjhcmega::supports(in.dim, family_tile, in.nranks, in.iters, in.wire) ||
                        !in.status || (in.scratch & 15u) || in.scratch_bytes < need_scratch))
        return no(why, "hc boundary mega: unsupported geometry or missing/misaligned scratch or status");
    const uint32_t allowed = kHcPreOutF32 | kHcPreOutBf16 | kHcPreOutQ8 | kHcPreOutQ8_1;
    if (in.flags & ~allowed) return no(why, "hc boundary fused: unknown flag bits");
    const uint64_t tiles = cdiv(in.dim, in.tile_rows);
    const uint64_t max_tiles = (in.raw_projections && (in.tile_rows == 80u || tile59)) ? 64u : kHcPostMaxTiles;
    if (tiles > max_tiles)
        return no(why, "hc boundary fused: tiles > " + std::to_string(max_tiles) + " (flag slot limit)");
    if (!in.partial || !in.rx || !in.flag || !in.ar_post || !in.ar_comb || !in.hc || !in.hc_fn || !in.hc_scale ||
        !in.hc_base || !in.pre_in || !in.pre_out || !in.post_out || !in.comb_out || !in.scratch)
        return no(why, "hc boundary fused: an unbound operand");
    for (uint32_t c = 0; c < in.nranks; ++c)
        if (!in.peer_rx[c] || !in.peer_flag[c]) return no(why, "hc boundary fused: missing peer AllReduce buffer");
    const uint64_t dim = in.dim;
    if (in.partial_bytes < dim * (in.wire == 1u ? 2u : 4u))
        return no(why, "hc boundary fused: partial is smaller than its [dim] wire image");
    if (in.ar_post_bytes < 4u * 4u || in.ar_comb_bytes < 16u * 4u)
        return no(why, "hc boundary fused: ar_post / ar_comb value too small");
    if (in.hc_bytes < 4u * dim * 4u) return no(why, "hc boundary fused: residual is smaller than fp32 [4][dim]");
    if (in.pre_in_bytes < 4u * 4u) return no(why, "hc boundary fused: pre_in is not fp32 [4]");
    if (in.pre_out_bytes < 4u * 4u || in.post_out_bytes < 4u * 4u || in.comb_out_bytes < 16u * 4u)
        return no(why, "hc boundary fused: pre / post / comb output value too small");
    if ((in.flags & kHcPreOutF32) && (!in.y || in.y_bytes < dim * 4u))
        return no(why, "hc boundary fused: kOutF32 needs y [dim] fp32");
    if ((in.flags & kHcPreOutBf16) && (!in.ybf16 || in.ybf16_bytes < dim * 2u))
        return no(why, "hc boundary fused: kOutBf16 needs ybf16 [dim] bf16");
    if ((in.flags & kHcPreOutQ8) && (!in.yq8 || !in.yq8s || in.yq8_bytes < dim || in.yq8s_bytes < (dim / 32u) * 4u))
        return no(why, "hc boundary fused: kOutQ8 needs yq8 [dim] int8 and yq8s [dim/32] fp32");
    if ((in.flags & kHcPreOutQ8_1) && (!in.yq1 || in.yq1_bytes < (dim / 32u) * 36u))
        return no(why, "hc boundary fused: kOutQ8_1 needs yq1 [dim/32] 36 B blocks");
    vjds41spec::HcBoundaryArgs a{};
    a.partial = in.partial; a.rx = in.rx;
    for (uint32_t c = 0; c < kHcPostMaxRanks; ++c) { a.peer_rx[c] = in.peer_rx[c]; a.peer_flag[c] = in.peer_flag[c]; }
    a.flag = in.flag;
    a.ar_post = in.ar_post; a.ar_comb = in.ar_comb; a.hc = in.hc;
    a.hc_fn = in.hc_fn; a.hc_scale = in.hc_scale; a.hc_base = in.hc_base;
    a.pre_in = in.pre_in; a.norm_w = in.norm_w;
    a.pre_out = in.pre_out; a.post_out = in.post_out; a.comb_out = in.comb_out;
    a.y = in.y; a.ybf16 = in.ybf16; a.yq8 = in.yq8; a.yq8s = in.yq8s; a.yq1 = in.yq1;
    a.scratch = in.scratch; a.status = in.status;
    a.dim = in.dim; a.tile_rows = in.tile_rows; a.me = in.me; a.nranks = in.nranks;
    a.flags = in.flags | (in.wire == 1u ? vjds41spec::kHcBoundaryWireF16 : 0u);
    a.epoch = in.epoch; a.iters = in.iters; a.hc_eps = in.hc_eps; a.norm_eps = in.norm_eps;
    out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
    if (out->args.size() != 256u) return no(why, "hc boundary fused: internal kernarg size error");
    if (epoch_offset) *epoch_offset = static_cast<uint32_t>(offsetof(vjds41spec::HcBoundaryArgs, epoch));
    if (in.raw_projections) {
        Args{&out->args}.put<uint64_t>(in.raw_projections);
        out->args.resize(272, 0);
        fin(out, "vj_ds41_raw_mega", "vj_ds41_raw_mega.hsaco", vjhcmega::kThreads, vjhcmega::kBlocks);
    } else if (in.boundary_v3) {
        fin(out, vjhcboundaryv3::kSymbol, vjhcboundaryv3::kObject, vjhcmega::kThreads, vjhcmega::kBlocks);
    } else if (in.mega_v2) {
        fin(out, kHcMegaV2Symbol, kHcMegaV2Object, vjhcmegav2::kThreads, vjhcmegav2::kBlocks);
    } else if (in.mega) {
        fin(out, "vj_ds41_hc_boundary_mega", "vj_ds41_hc_boundary_mega.hsaco", vjhcmega::kThreads, vjhcmega::kBlocks);
    } else {
        const uint32_t blocks = std::max<uint32_t>(static_cast<uint32_t>(tiles), 25u);
        fin(out, "vj_ds41_hc_boundary_fused", "vj_ds41_hc_boundary_fused.hsaco", 256, blocks);
    }
    return true;
}

bool pack_hc_attn_boundary_fused(const HcAttnBoundaryIn& in, vmling::Dispatch* out, uint32_t* epoch_offset, std::string* why) {
    if (in.dim == 0 || in.dim > kHcPreMaxDim || (in.dim & 31u))
        return no(why, "hc attn boundary fused: dim must be a multiple of 32 and <= 5120");
    if (in.nranks < 1u || in.nranks > kHcPostMaxRanks || in.me >= in.nranks)
        return no(why, "hc attn boundary fused: nranks must be 1..3 and me < nranks");
    if (in.epoch == 0) return no(why, "hc attn boundary fused: epoch must be non-zero");
    if (in.iters == 0) return no(why, "hc attn boundary fused: iters must be non-zero");
    if (in.flags != kHcPreOutQ8)
        return no(why, "hc attn boundary fused: the fused Attn RMSNorm emits the Q8 image only (flags == kHcPreOutQ8)");
    if (!in.hc || !in.hc_fn || !in.hc_scale || !in.hc_base || !in.pre_in || !in.pre_out || !in.post_out ||
        !in.comb_out || !in.yq8 || !in.yq8s || !in.scratch)
        return no(why, "hc attn boundary fused: an unbound operand");
    const uint64_t dim = in.dim, nb = dim / 32u;
    if (in.hc_bytes < 4u * dim * 4u) return no(why, "hc attn boundary fused: residual is smaller than fp32 [4][dim]");
    if (in.pre_in_bytes < 4u * 4u) return no(why, "hc attn boundary fused: pre_in is not fp32 [4]");
    if (in.pre_out_bytes < 4u * 4u || in.post_out_bytes < 4u * 4u || in.comb_out_bytes < 16u * 4u)
        return no(why, "hc attn boundary fused: pre / post / comb output value too small");
    if (in.yq8_bytes < dim || in.yq8s_bytes < nb * 4u)
        return no(why, "hc attn boundary fused: Q8 output needs yq8 [dim] int8 and yq8s [dim/32] fp32");
    if (!in.k7) {
        if (in.tile_rows == 0 || (in.tile_rows & 1u))
            return no(why, "hc attn boundary fused: tile_rows must be even and non-zero");
        vmds41::HcBoundaryIn b;
        b.partial = in.partial; b.rx = in.rx; b.flag = in.flag;
        for (uint32_t c = 0; c < kHcPostMaxRanks; ++c) { b.peer_rx[c] = in.peer_rx[c]; b.peer_flag[c] = in.peer_flag[c]; }
        b.ar_post = in.ar_post; b.ar_comb = in.ar_comb; b.hc = in.hc;
        b.hc_fn = in.hc_fn; b.hc_scale = in.hc_scale; b.hc_base = in.hc_base;
        b.pre_in = in.pre_in; b.norm_w = in.norm_w;
        b.pre_out = in.pre_out; b.post_out = in.post_out; b.comb_out = in.comb_out;
        b.yq8 = in.yq8; b.yq8s = in.yq8s;
        b.scratch = in.scratch; b.status = in.status;
        b.partial_bytes = in.partial_bytes; b.ar_post_bytes = in.ar_post_bytes; b.ar_comb_bytes = in.ar_comb_bytes;
        b.hc_bytes = in.hc_bytes; b.pre_in_bytes = in.pre_in_bytes; b.pre_out_bytes = in.pre_out_bytes;
        b.post_out_bytes = in.post_out_bytes; b.comb_out_bytes = in.comb_out_bytes;
        b.yq8_bytes = in.yq8_bytes; b.yq8s_bytes = in.yq8s_bytes;
        b.dim = in.dim; b.tile_rows = in.tile_rows; b.me = in.me; b.nranks = in.nranks; b.wire = 0;
        b.flags = kHcPreOutQ8; b.epoch = in.epoch; b.iters = in.iters; b.hc_eps = in.hc_eps; b.norm_eps = in.norm_eps;
        return pack_hc_boundary_fused(b, out, epoch_offset, why);
    }
    if (in.nranks != 3u)
        return no(why, "hc attn boundary fused: k7 direct_push_3 is a three-card AllReduce (nranks must be 3)");
    if (in.tile_rows == 0 || (in.tile_rows & 7u) || in.tile_rows > 88u)
        return no(why, "hc attn boundary fused: k7 tile_rows must be a multiple of 8 and <= 88");
    const uint64_t tiles = cdiv(in.dim, in.tile_rows);
    if (tiles < 25u || tiles > 64u)
        return no(why, "hc attn boundary fused: k7 tiles must be 25..64 (phase 2 needs 25 WGs and the 64-slot flag ring)");
    if (!in.down_img || !in.sh_down_img || !in.expert_stride || !in.eaq || !in.eas || !in.easum || !in.idx || !in.w ||
        !in.peer_tbl || !in.status || !in.partial || !in.ar_post || !in.ar_comb)
        return no(why, "hc attn boundary fused: an unbound k7 operand (status is mandatory: publish_and_wait reports through it)");
    if (in.partial_bytes < dim * 4u || in.ar_post_bytes < 4u * 4u || in.ar_comb_bytes < 16u * 4u)
        return no(why, "hc attn boundary fused: k7 output or FFN hc_post coefficients are undersized");
    if (!in.inter || (in.inter & 31u) || in.inter > 4096u)
        return no(why, "hc attn boundary fused: inter must be a multiple of 32 and <= 4096");
    if (!in.experts) return no(why, "hc attn boundary fused: experts must be positive");
    const uint32_t nib = in.inter / 32u;
    if (in.q3_stride < nib * 12u + nib * 2u || in.w4_stride < nib * 16u + nib * 2u)
        return no(why, "hc attn boundary fused: a row stride is smaller than one row image");
    if (in.eaq_bytes < 7ull * in.inter || in.eas_bytes < 7ull * nib * 4u || in.easum_bytes < 7ull * nib * 4u)
        return no(why, "hc attn boundary fused: the eaq / eas / easum scratch is smaller than 7 slots");
    vjds41spec::K7AttnBoundaryArgs a{};
    a.down_img = in.down_img; a.expert_stride = in.expert_stride; a.sh_down_img = in.sh_down_img;
    a.eaq = in.eaq; a.eas = in.eas; a.easum = in.easum; a.idx = in.idx; a.w = in.w; a.status = in.status;
    a.ar_out = in.partial;
    a.peer_tbl = in.peer_tbl;
    a.hc = in.hc; a.post = in.ar_post; a.comb = in.ar_comb;
    a.hc_fn = in.hc_fn; a.hc_scale = in.hc_scale; a.hc_base = in.hc_base;
    a.pre_in = in.pre_in; a.norm_w = in.norm_w;
    a.pre_out = in.pre_out; a.post_out = in.post_out; a.comb_out = in.comb_out;
    a.yq8 = in.yq8; a.yq8s = in.yq8s;
    a.scratch = in.scratch;
    a.inter = in.inter; a.q3_stride = in.q3_stride; a.w4_stride = in.w4_stride; a.experts = in.experts;
    a.me = in.me; a.nranks = in.nranks; a.epoch = in.epoch; a.tile_rows = in.tile_rows;
    a.dim = in.dim; a.iters = in.iters; a.flags = in.flags; a.pad = 0u;
    a.hc_eps = in.hc_eps; a.norm_eps = in.norm_eps;
    out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
    if (out->args.size() != 256u) return no(why, "hc attn boundary fused: internal kernarg size error");
    if (epoch_offset) *epoch_offset = static_cast<uint32_t>(offsetof(vjds41spec::K7AttnBoundaryArgs, epoch));
    fin(out, "vj_ds41_hc_attn_boundary_fused", "vj_ds41_hc_attn_boundary_fused.hsaco", 1024, static_cast<uint32_t>(tiles));
    return true;
}

bool pack_bf16(const Bf16In& in, vmling::Dispatch* out, std::string* why) {
    if (!in.n || !in.x || !in.y) return no(why, "f32->bf16: an unbound operand or n == 0");
    if (in.x_bytes < uint64_t(in.n) * 4 || in.y_bytes < uint64_t(in.n) * 2) return no(why, "f32->bf16: value too small");
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.x); a.put<uint64_t>(in.y); a.put<uint32_t>(in.n);
    fin(out, "vj_ds41_f32_to_bf16", "vj_ds41_hc.hsaco", 256, cdiv(in.n, 256));
    return true;
}

bool pack_engram(const EngramIn& in, vmling::Dispatch* out, std::string* why) {
    if (in.hc_mult != 4) return no(why, "engram: the kernel is built for hc_mult 4 (got " + std::to_string(in.hc_mult) + ")");
    if (!in.n_tokens || !in.dim) return no(why, "engram: n_tokens and dim must be non-zero");
    if (!in.hc || !in.ekv || !in.qk) return no(why, "engram: an unbound operand");
    if (in.hc_bytes < uint64_t(in.n_tokens) * 4 * in.dim * 4)
        return no(why, "engram: hc value too small (fp32 [n][4][dim])");
    if (in.ekv_bytes < uint64_t(in.n_tokens) * 5 * in.dim * 4)
        return no(why, "engram: ekv value too small (fp32 [n][5][dim])");
    if (in.qk_bytes < uint64_t(4) * in.dim * 4)
        return no(why, "engram: qk value too small (fp32 [4][dim])");
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.hc); a.put<uint64_t>(in.ekv); a.put<uint64_t>(in.qk);
    a.put<uint32_t>(in.n_tokens); a.put<uint32_t>(in.dim); a.put<float>(in.eps);
    fin(out, "vj_ds41_engram", "vj_ds41_engram.hsaco", 256, 4u * in.n_tokens);
    return true;
}

bool router_dpp_supported(uint32_t n_experts, uint32_t top_k) {
    if ((n_experts == 384 && top_k == 6) || (n_experts == 128 && top_k == 3)) return true;
    return n_experts == 136 && top_k == 6 && router_dpp_136_on();
}

uint32_t router_workgroups(const std::string& symbol, uint32_t n_tokens) {
    if (symbol == vj_r3k6::kSymbol || symbol.rfind("vj_ds41_router_top", 0) == 0) return n_tokens;
    return n_tokens / 4u + (n_tokens % 4u != 0u);  // four token waves per workgroup
}

bool pack_router(const RouterIn& in, vmling::Dispatch* out, std::string* why) {
    const uint32_t cap = (in.max_experts && in.max_experts < in.top_k) ? in.max_experts : in.top_k;
    if (in.max_experts > 6u) return no(why, "router: max_experts must be 0..6 (got " + std::to_string(in.max_experts) + ")");
    const uint32_t slot = in.slot_stride ? in.slot_stride : in.top_k;
    const uint64_t row = in.logits_bytes / sizeof(float);
    // The plan canonicalizes p >= 1 to 0 (off). A direct caller with positive
    // p, even p == 1, needs R3/K6's weight-ordering/cut semantics.
    if (in.raw_v2 && raw_router_v2_object_if_enabled() && in.n_tokens == 1 &&
        in.n_experts == vjrawrouter::kExperts && cap == vjrawrouter::kTopK && in.top_k == cap &&
        in.top_p <= 0.0f && in.gate_temp > 0.0f &&
        in.logits && in.bias && in.ids && in.weights &&
        ((in.logits | in.bias | in.ids | in.weights | in.k_eff | in.logits_bytes | in.bias_bytes) & 3u) == 0u &&
        row >= in.n_experts && row <= UINT32_MAX && in.bias_bytes >= in.n_experts * sizeof(float) &&
        slot >= cap && slot <= INT32_MAX && in.ids_bytes >= 4ull * slot && in.weights_bytes >= 4ull * slot) {
        const vjrawrouter::Args a{in.logits, in.bias, in.ids, in.weights, in.k_eff,
            static_cast<uint32_t>(row), slot, in.gate_temp, in.route_scale, 1, 0};
        out->args.clear();
        Args{&out->args}.put(a);
        fin(out, vjrawrouter::kSymbol, vjrawrouter::kObject, vjrawrouter::kThreads, 1);
        return true;
    }
    if (in.dpp) {
        if (!router_dpp_supported(in.n_experts, in.top_k))
            return no(why, "router dpp: built for 384 experts / top-6 and 128 experts / top-3 only (got " + std::to_string(in.n_experts) +
                               " / " + std::to_string(in.top_k) + ")");
        if (in.top_p > 0.0f) return no(why, "router dpp: no nucleus tail-skip (top_p must be <= 0)");
        const bool is136 = in.n_experts == 136u && in.top_k == 6u;
        if (is136 && in.max_experts != 0u)
            return no(why, "router dpp 136: no VEGAJET_DS41_MAX_EXPERTS cap (max_experts must be 0)");
        if (cap != in.top_k) return no(why, "router dpp: no VEGAJET_DS41_MAX_EXPERTS cap (use the general router variant)");
        if (!in.n_tokens || !in.logits || !in.bias || !in.ids || !in.weights) return no(why, "router dpp: an unbound operand");
        const uint32_t dstride = in.slot_stride ? in.slot_stride : in.top_k;
        if (dstride < in.top_k) return no(why, "router dpp: slot_stride < top_k");
        if (in.logits_bytes < uint64_t(in.n_tokens) * in.n_experts * 4 || in.ids_bytes < uint64_t(in.n_tokens) * dstride * 4 ||
            in.weights_bytes < uint64_t(in.n_tokens) * dstride * 4)
            return no(why, "router dpp: logits / ids / weights value too small");
        out->args.clear();
        Args da{&out->args};
        da.put<uint64_t>(in.logits); da.put<uint64_t>(in.bias); da.put<uint64_t>(in.ids); da.put<uint64_t>(in.weights);
        da.put<int32_t>(static_cast<int32_t>(in.n_tokens)); da.put<int32_t>(static_cast<int32_t>(dstride));
        da.put<float>(in.gate_temp); da.put<float>(in.route_scale);
        const char* sym = in.n_experts == 384 ? "vj_ds41_router_top6_kernel"
                        : in.n_experts == 136 ? "vj_ds41_router_top6_136_kernel"
                                              : "vj_ds41_router_top3_kernel";
        fin(out, sym, "vj_ds41_router_dpp.hsaco", 64, in.n_tokens);  // one wave (token) per work-group
        return true;
    }
    RouterVariant v;
    if (!select_router_variant(in.n_experts, in.top_k, &v, why)) return false;
    if (!in.n_tokens || !in.logits || !in.ids || !in.weights) return no(why, "router: an unbound operand");
    const uint32_t stride = in.slot_stride ? in.slot_stride : in.top_k;
    if (stride < in.top_k) return no(why, "router: slot_stride < top_k");
    if (in.logits_bytes < uint64_t(in.n_tokens) * in.n_experts * 4 || in.ids_bytes < uint64_t(in.n_tokens) * stride * 4 ||
        in.weights_bytes < uint64_t(in.n_tokens) * stride * 4)
        return no(why, "router: logits / ids / weights value too small");
    const uint32_t wg = v.symbol == vj_r3k6::kSymbol ? vj_r3k6::kThreads : 256u;
    const uint32_t blocks = router_workgroups(v.symbol, in.n_tokens);
    if (blocks > UINT32_MAX / wg) return no(why, "router: grid_x exceeds the AQL workitem limit");
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.logits); a.put<uint64_t>(in.bias); a.put<uint64_t>(in.ids); a.put<uint64_t>(in.weights);
    a.put<uint64_t>(in.k_eff);
    a.put<int32_t>(static_cast<int32_t>(in.n_tokens)); a.put<int32_t>(static_cast<int32_t>(in.n_experts));
    a.put<int32_t>(static_cast<int32_t>(cap)); a.put<int32_t>(static_cast<int32_t>(stride));
    a.put<float>(in.gate_temp); a.put<float>(in.route_scale); a.put<float>(in.top_p);
    a.put<int32_t>(static_cast<int32_t>(in.min_k)); a.put<int32_t>(static_cast<int32_t>(in.renorm_after_top_p));
    fin(out, v.symbol.c_str(), v.object.c_str(), wg, blocks);
    return true;
}

bool pack_wo_a(const WoAIn& in, vmling::Dispatch* out, std::string* why) {
    // The MT=8 instantiations tile tokens with grid.z = ceil(m / 8): the batched prefill path
    // (<VJ_DS41_FAST_PREFILL=1>) reuses the gated vj_mla_olora_fp8_mt8.hsaco object for M up to 64.
    // Small m keeps the 1 / 2 / 4 tiles that decode was measured on.
    uint32_t mt = in.m > 8u ? 8u : olora_tile(in.m);
    if (!mt) return no(why, "wo_a: m must be > 0 (1..8 token tiles, MT=8 columns beyond)");
    if (!in.groups || !in.R || (in.dg & 31u) || (in.dg & 7u) || (in.o_stride & 7u) || !in.dg)
        return no(why, "wo_a: needs groups, R > 0, dg % 32 == 0 and o_stride % 8 == 0");
    if (!in.o || !in.wo_a || !in.out) return no(why, "wo_a: an unbound operand");
    const uint32_t out_stride = in.out_stride ? in.out_stride : in.groups * in.R;
    if (in.w4) {
        const uint64_t need_w = woa_w4_image_bytes(in.groups, in.R, in.dg);
        if (in.wo_a_bytes < need_w)
            return no(why, "wo_a: the native W4 image is " + std::to_string(need_w) +
                               " B (VJ_Q4_DOT8 nibble words ++ FP16 group-32 scales), bound " + std::to_string(in.wo_a_bytes) + " B");
    } else if (in.fp8) {
        if (in.wo_a_bytes < woa_fp8_image_bytes(in.groups, in.R, in.dg))
            return no(why, "wo_a: the native FP8 image is " + std::to_string(woa_fp8_image_bytes(in.groups, in.R, in.dg)) +
                               " B (E4M3 codes ++ UE8M0 32x32 grid), bound " + std::to_string(in.wo_a_bytes) + " B");
    } else if (in.wo_a_bytes < uint64_t(in.groups) * in.R * in.dg * 2)
        return no(why, "wo_a: the weight must be a bf16 [groups][R][dg] image (" +
                           std::to_string(uint64_t(in.groups) * in.R * in.dg * 2) + " B), bound " +
                           std::to_string(in.wo_a_bytes) + " B (the FP8 / Q8 trunk image is not readable by this kernel)");
    const uint64_t need_o = (uint64_t(in.m - 1) * in.o_stride + uint64_t(in.groups) * in.dg) * 2;
    if (in.o_bytes < need_o) return no(why, "wo_a: activation value is not a bf16 [m][groups * dg] image");
    if (in.out_bytes < (uint64_t(in.m - 1) * out_stride + uint64_t(in.groups) * in.R) * ((in.flags & kFlagOutF32) ? 4 : 2))
        return no(why, "wo_a: output value too small");
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.o); a.put<uint64_t>(in.wo_a); a.put<uint64_t>(in.out);
    a.put<uint32_t>(in.m); a.put<uint32_t>(in.R); a.put<uint32_t>(in.dg);
    a.put<uint32_t>(in.o_stride); a.put<uint32_t>(out_stride);
    if (in.raw_650 && in.w4 && in.m == 1 && in.dg == 4096 && !(in.R % 8) &&
        (in.flags & kFlagOutF32) && in.wo_a_bytes <= INT32_MAX && !(in.o & 15u)) {
        a.put<uint32_t>(in.flags);
        fin(out, "vj_ds41_raw_woa", "vj_ds41_raw_strip.hsaco", 256, in.R / 8, in.groups, 1);
        return true;
    }
    const bool paired = in.w4 && in.m == 1 && in.dg == 4096 && !(in.R % 8) &&
                        in.wo_a_bytes <= UINT32_MAX && trunk_woa_v3_on();
    a.put<uint32_t>(in.flags | (paired ? 4u : 0u));
    if (paired) {
        fin(out, kWoAW4V2Symbol, kWoAW4V2Object, 256, in.R / 8, in.groups, 1);
        return true;
    }
    if (in.w4) {
        if (olora_w4_v2_on()) {
            // VJ_DS41_OLORA_W4_V2=1: persistent 4-row-per-WG, 240-WG (groups * grid.x) geometry,
            // <=38 VGPR 6-wave target, two uint4 weight blocks issued per row per K chunk.
            const uint32_t row_wgs = cdiv(in.R, 4u);
            const uint32_t target = in.groups ? std::max(1u, 240u / in.groups) : 1u;
            const uint32_t nw = std::min(row_wgs, target);
            fin(out, kWoAW4V2Symbol, kWoAW4V2Object, 256, nw, in.groups, in.m);
            return true;
        }
        // VJ_DS41_WOA_W4=1: one token per blockIdx.z; 4 waves x 4 rows = 16 weight rows share one staged activation tile.
        const bool ultra = in.m == 1u && csa_olora_ultra_on();
        fin(out, ultra ? kWoAW4UltraSymbol : kWoAW4Symbol, ultra ? kWoAW4UltraObject : kWoAW4Object,
            256, cdiv(in.R, 16u), in.groups, in.m);
        return true;
    }
    const std::string sym = in.fp8 ? "_ZN7vjdelta21olora_wo_a_fp8_kernelILi" + std::to_string(mt) + "EEEvPKtPKhPvjjjjjj"
                                   : "_ZN7vjdelta17olora_wo_a_kernelILi" + std::to_string(mt) + "EEEvPKtS2_Pvjjjjjj";
    const std::string obj = std::string(in.fp8 ? "vj_mla_olora_fp8_mt" : "vj_mla_olora_mt") + std::to_string(mt) + ".hsaco";
    // VJ_DS41_WOA_37V=1 (default 0): MT=1 decode uses the 37V persistent-row 240-WG kernel (30 x 8 for groups=8)
    // instead of the 39V 16-rows/workgroup kernel; both live in the MT=1 native-FP8 object.
    if (in.fp8 && mt == 1u && woa_37v_on()) {
        const uint32_t gx_blocks = in.groups >= 240u ? 1u : 240u / in.groups;
        fin(out, "_ZN7vjdelta25olora_wo_a_fp8_37v_kernelEPKtPKhPvjjjjjj", "vj_mla_olora_fp8_mt1.hsaco", 256, gx_blocks,
            in.groups, 1);
        return true;
    }
    // The native-FP8 MT=1 decode kernel stages one activation tile for 16 rows (4 waves x 4 rows); the other
    // tiles keep the original 4-rows-per-workgroup geometry.
    const uint32_t rows_wg = (in.fp8 && mt == 1u) ? 16u : 4u;
    fin(out, sym.c_str(), obj.c_str(), 256, cdiv(in.R, rows_wg), in.groups, cdiv(in.m, mt));
    return true;
}

bool pack_engram_gather(const EngramGatherIn& in, vmling::Dispatch* out, uint32_t* epoch_off, std::string* why) {
    using namespace engram_gather;
    if (!eligible(in.full_rows, in.tp) || in.rank >= kRanks || !in.epoch)
        return no(why, "engram gather: invalid TP=3 geometry or epoch");
    const uint32_t local_rows = cut(in.full_rows, in.rank + 1u) - cut(in.full_rows, in.rank);
    const uint64_t need_local = 4ull * local_rows, need_out = 4ull * in.full_rows;
    if (!in.local || !in.out || !in.status || ((in.local | in.out | in.status) & 3u) ||
        in.local_bytes < need_local || in.out_bytes < need_out || in.rx_bytes < rx_bytes(in.full_rows))
        return no(why, "engram gather: unbound, unaligned or undersized FP32 buffer");
    if (in.out >= in.local ? in.out - in.local < need_local : in.local - in.out < need_out)
        return no(why, "engram gather: local and gathered row buffers overlap");
    engram_gather::Args a{};
    for (uint32_t c = 0; c < kRanks; ++c) {
        if (!in.peer_rx[c] || !in.peer_flag[c] || ((in.peer_rx[c] | in.peer_flag[c]) & 3u))
            return no(why, "engram gather: missing or unaligned BAR0 peer window");
        a.ar.peer_rx[c] = in.peer_rx[c];
        a.ar.peer_flag[c] = in.peer_flag[c];
    }
    a.ar.rx = in.peer_rx[in.rank]; a.ar.flag = in.peer_flag[in.rank];
    a.ar.partial = in.local; a.ar.out = in.out;
    a.ar.me = in.rank; a.ar.n = in.tp; a.ar.rows = stride(in.full_rows); a.ar.tile_rows = kTile;
    a.ar.epoch = in.epoch; a.status = in.status; a.full_rows = in.full_rows;
    out->args.clear();
    Args{&out->args}.put(a);
    fin(out, "vj_ds41_engram_gather", "vj_ds41_engram.hsaco", kThreads, vmar::ar_tiles(a.ar));
    if (epoch_off) *epoch_off = offsetof(engram_gather::Args, ar) + offsetof(vmar::ArTileDesc, epoch);
    return true;
}

bool trunk_b_v2_eligible(const TrunkGemvIn& in) {
    return in.raw_v2 && trunk_b_v2_object_if_enabled() && in.fmt == kTrunkW4A4 && in.split_k <= 1u && !in.grid_rows &&
           in.cols <= vjtrunkv2::kMaxCols && uint64_t(in.rows) * in.cols / 2u <= 0x7fffffffu &&
           vjtrunkv2::grid(in.rows) <= UINT32_MAX / vjtrunkv2::kThreads;
}

bool pack_trunk_gemv(const TrunkGemvIn& in, vmling::Dispatch* out, std::string* why) {
    if (!in.rows || !in.cols || (in.cols & 31u) || in.cols > 8192u) return no(why, "trunk gemv: needs rows > 0 and cols % 32 == 0, cols <= 8192");
    if (in.fmt > kTrunkW4A8) return no(why, "trunk gemv: unknown format");
    if (!in.w || !in.ws || !in.x || !in.y) return no(why, "trunk gemv: an unbound operand");
    const uint32_t nb = in.cols / 32u;
    const bool w4a4 = in.fmt == kTrunkW4A4;
    if (in.fuse_q) {
        // Fused quant prologue: x is the raw fp32 [cols] image; no pre-quantised plane or scale array is read.
        if (in.x_bytes < uint64_t(in.cols) * 4)
            return no(why, "trunk gemv: fused activation is not the fp32 [" + std::to_string(in.cols) + "] image");
    } else {
        if (!in.xs) return no(why, "trunk gemv: an unbound operand");
        if (in.x_bytes < (w4a4 ? in.cols / 2u : in.cols))
            return no(why, std::string("trunk gemv: activation is not the ") + (w4a4 ? "packed int4" : "int8") + " image of " + std::to_string(in.cols) + " columns");
        if (in.xs_bytes < uint64_t(nb) * (w4a4 ? 8u : 4u)) return no(why, "trunk gemv: activation scales are smaller than one entry per 32 columns");
    }
    if (in.y_bytes < uint64_t(in.rows) * 4) return no(why, "trunk gemv: output value is smaller than rows x fp32");
    if (in.grid_rows && (in.grid_rows < in.rows || in.split_k != 1u))
        return no(why, "trunk gemv: uniform TP grid requires a row bound and no Split-K");
    TrunkSplitKPlan sk = plan_trunk_splitk(in.rows, in.cols);
    if (in.split_k == 1u) {
        sk.split_k = 1u; sk.engaged = false; sk.total_wgs = sk.row_wgs;
    } else if (in.split_k > 1u) {
        if (in.split_k > kTrunkSplitMax || in.split_k > sk.chunks)
            return no(why, "trunk gemv split: split_k must be <= min(8, chunks)");
        sk.split_k = in.split_k; sk.engaged = true; sk.total_wgs = sk.row_wgs * sk.split_k;
    }
    const bool use_v2 = trunk_b_v2_eligible(in);
    const bool use_sk = !use_v2 && sk.engaged && !in.fuse_q && in.partials && in.counters;
    if (use_sk) {
        const uint64_t need_p = uint64_t(in.rows) * sk.chunks * 4u;
        const uint64_t need_c = uint64_t(sk.row_wgs) * 4u;
        if (in.partials_bytes < need_p || in.counters_bytes < need_c)
            return no(why, "trunk gemv split: scratch smaller than " + std::to_string(need_p) + " B partials + " +
                               std::to_string(need_c) + " B counters");
        out->args.clear();
        Args a{&out->args};
        a.put<uint64_t>(in.w); a.put<uint64_t>(in.ws); a.put<uint64_t>(in.x); a.put<uint64_t>(in.xs); a.put<uint64_t>(in.y);
        a.put<uint32_t>(in.rows); a.put<uint32_t>(in.cols); a.put<uint32_t>(in.fmt); a.put<uint32_t>(0u);
        a.put<uint64_t>(in.partials); a.put<uint64_t>(in.counters);
        a.put<uint32_t>(sk.split_k); a.put<uint32_t>(sk.chunks);
        if (out->args.size() != 80u) return no(why, "trunk gemv split: internal kernarg size error");
        // Persistent cap 360 WGs (60 CUs x 6); total row_wgs * split_k tasks (>= 240 when engaged).
        const uint32_t wgs = std::max<uint32_t>(1u, std::min<uint32_t>(sk.total_wgs, 360u));
        fin(out, "vj_ds41_trunk_gemv_sk", "vj_ds41_trunk_gemv_b.hsaco", 256, wgs);
        return true;
    }
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.w); a.put<uint64_t>(in.ws); a.put<uint64_t>(in.x); a.put<uint64_t>(in.xs); a.put<uint64_t>(in.y);
    a.put<uint32_t>(in.rows); a.put<uint32_t>(in.cols); a.put<uint32_t>(in.fmt); a.put<uint32_t>(in.fuse_q ? kTrunkFuseQ : 0u);
    a.put<uint64_t>(0);                                                                                   // reserved
    if (in.raw_650 && in.fuse_q && w4a4 && !in.grid_rows && in.split_k <= 1 && in.rows == 5120 &&
        in.cols >= 2048 && in.cols <= 4096 && !(in.x & 15u)) {
        fin(out, "vj_ds41_raw_wob", "vj_ds41_raw_strip.hsaco", 256, in.rows / 16);
        return true;
    }
    if (use_v2) {
        fin(out, vjtrunkv2::kSymbol, vjtrunkv2::kObject, vjtrunkv2::kThreads, vjtrunkv2::grid(in.rows));
        return true;
    }
    const uint32_t grid_rows = in.grid_rows ? in.grid_rows : in.rows;
    const bool ultra = in.ultra && in.cols <= 5120u && cdiv(grid_rows, 8u) < kTrunkSplitTargetWgs;
    const uint32_t tasks = 1u + (grid_rows - 1u) / (ultra ? 4u : 8u);
    // Same longest row loop as the 360-WG cap, fewer redundant activation prologues.
    const uint32_t wgs = !ultra && trunk_woa_v3_on() ? cdiv(tasks, cdiv(tasks, 360u)) : std::min(tasks, 360u);
    fin(out, ultra ? "vj_ds41_trunk_gemv_b_ultra" : "vj_ds41_trunk_gemv_b", "vj_ds41_trunk_gemv_b.hsaco",
        ultra ? 128u : 256u, wgs);
    return true;
}

bool pack_trunk_gemv_dual(const TrunkGemvDualIn& in, vmling::Dispatch* out, std::string* why) {
    if (!in.rows_a || !in.rows_b || !in.cols || (in.cols & 31u) || in.cols > 8192u)
        return no(why, "trunk gemv dual: needs rows_a/rows_b > 0 and cols % 32 == 0, cols <= 8192");
    if (in.fmt != kTrunkQ8 && in.fmt != kTrunkW4A8)
        return no(why, "trunk gemv dual: the shared-activation fusion supports Q8 or W4A8 weights only");
    if (!in.w_a || !in.ws_a || !in.w_b || !in.ws_b || !in.x || !in.xs || !in.y_a || !in.y_b)
        return no(why, "trunk gemv dual: an unbound operand");
    const uint32_t nb = in.cols / 32u;
    if (in.x_bytes < in.cols) return no(why, "trunk gemv dual: activation is not the int8 image of cols");
    if (in.xs_bytes < uint64_t(nb) * 4u) return no(why, "trunk gemv dual: activation scales are smaller than one float per 32 columns");
    if (in.y_a_bytes < uint64_t(in.rows_a) * 4u || in.y_b_bytes < uint64_t(in.rows_b) * 4u)
        return no(why, "trunk gemv dual: output value is smaller than rows x fp32");
    const bool ultra = in.ultra && in.cols <= 5120u &&
                       uint64_t(cdiv(in.rows_a, 8u)) + cdiv(in.rows_b, 8u) < kTrunkSplitTargetWgs;
    const uint32_t grid_a = std::min(cdiv(in.rows_a, ultra ? 4u : 8u), 360u);
    const uint32_t grid_b = std::min(cdiv(in.rows_b, ultra ? 4u : 8u), 360u);
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.w_a); a.put<uint64_t>(in.ws_a); a.put<uint64_t>(in.w_b); a.put<uint64_t>(in.ws_b);
    a.put<uint64_t>(in.x); a.put<uint64_t>(in.xs); a.put<uint64_t>(in.y_a); a.put<uint64_t>(in.y_b);
    a.put<uint32_t>(in.rows_a); a.put<uint32_t>(in.rows_b); a.put<uint32_t>(in.cols);
    a.put<uint32_t>(grid_a); a.put<uint32_t>(grid_b);
    a.put<uint32_t>(in.fmt == kTrunkW4A8 ? kTrunkW4A8 : 0u);  // flags: 0 = legacy Q8, kW4A8 = W4A8 weight planes
    a.put<uint64_t>(0);                                      // reserved
    if (out->args.size() != 96u) return no(why, "trunk gemv dual: internal kernarg size error");
    fin(out, ultra ? "vj_ds41_trunk_gemv_dual_ultra" : "vj_ds41_trunk_gemv_dual", "vj_ds41_trunk_gemv_b.hsaco",
        ultra ? 128u : 256u, grid_a + grid_b);
    return true;
}

bool pack_head(const HeadIn& in, vmling::Dispatch* out, std::string* why) {
    const bool sl_fast = lmhead_shortlist_fast_on();
    if (!in.dim || (in.dim & 31u) || in.dim > (sl_fast ? 5120u : 8192u) || !in.rows)
        return no(why, sl_fast ? "head: dim must be 32..5120 and a multiple of 32"
                               : "head: dim must be 32..8192 and a multiple of 32");
    if (in.tp_n < 1u || in.tp_n > 4u || in.me >= in.tp_n) return no(why, "head: tp_n must be 1..4 and me < tp_n");
    if (in.epoch == 0u) return no(why, "head: epoch must be non-zero");
    if (!in.x || !in.w || !in.ws || !in.part || !in.out_next || !in.status || !in.bar)
        return no(why, "head: an unbound operand (x, w, ws, part, out_next, status, bar)");
    if (in.x_bytes < 4ull * in.dim) return no(why, "head: hidden row is not an fp32 [dim] value");
    if (sl_fast) {
        namespace hsl = vjds41headsl;
        if ((in.flags & ~hsl::kFlagsRowIds) || (in.row_ids && (in.row_ids & 3ull)) ||
            (in.row_ids && (!in.n_rows || in.n_rows > in.rows)) ||
            (!in.row_ids && in.n_rows && in.n_rows > in.rows))
            return no(why, "head shortlist: invalid row_ids/n_rows/flags");
        const uint32_t active = (in.row_ids && in.n_rows) ? in.n_rows : in.rows;
        const uint32_t nwg = std::max<uint32_t>(1u, std::min<uint32_t>((active + 7u) / 8u, 360u));
        if (in.part_bytes < uint64_t(nwg) * 8ull)
            return no(why, "head: partial scratch is smaller than 8 bytes per work-group");
        if (in.tp_n > 1u)
            for (uint32_t c = 0u; c < in.tp_n; ++c)
                if (!in.peer_pair[c] || !in.peer_flag[c]) return no(why, "head: missing BAR0 mailbox for a TP peer");
        hsl::SingleArgs a{};
        a.head.x = in.x; a.head.gamma = in.gamma; a.head.w = in.w; a.head.ws = in.ws; a.head.part = in.part;
        a.head.out_next = in.out_next; a.head.status = in.status; a.head.bar = in.bar;
        for (uint32_t c = 0u; c < 4u; ++c) { a.head.peer_pair[c] = in.peer_pair[c]; a.head.peer_flag[c] = in.peer_flag[c]; }
        a.head.rows = in.rows; a.head.row0 = in.row0; a.head.dim = in.dim; a.head.me = in.me; a.head.tp_n = in.tp_n;
        a.head.epoch = in.epoch; a.head.eps = in.eps; a.head.pad = 0u;
        a.row_ids = in.row_ids; a.n_rows = in.n_rows; a.flags = in.flags;
        out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
        fin(out, hsl::kM1Symbol, hsl::kM1Object, hsl::kThreads, nwg);
        return true;
    }
    const uint32_t nwg = std::max<uint32_t>(1u, std::min<uint32_t>((in.rows + 7u) / 8u, 360u));
    if (in.part_bytes < uint64_t(nwg) * 8ull)
        return no(why, "head: partial scratch is smaller than 8 bytes per work-group");
    if (in.tp_n > 1u)
        for (uint32_t c = 0u; c < in.tp_n; ++c)
            if (!in.peer_pair[c] || !in.peer_flag[c]) return no(why, "head: missing BAR0 mailbox for a TP peer");
    vjds41spec::HeadArgs a{};
    a.x = in.x; a.gamma = in.gamma; a.w = in.w; a.ws = in.ws; a.part = in.part;
    a.out_next = in.out_next; a.status = in.status; a.bar = in.bar;
    for (uint32_t c = 0u; c < 4u; ++c) { a.peer_pair[c] = in.peer_pair[c]; a.peer_flag[c] = in.peer_flag[c]; }
    a.rows = in.rows; a.row0 = in.row0; a.dim = in.dim; a.me = in.me; a.tp_n = in.tp_n;
    a.epoch = in.epoch; a.eps = in.eps; a.pad = 0u;
    out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
    fin(out, "vj_ds41_head", "vj_ds41_head.hsaco", 256, nwg);
    return true;
}

bool pack_verify_head_batch(const vjds41spec::HeadArgs& head, uint64_t activation, uint32_t m,
                            uint32_t out_stride, uint32_t compute_units,
                            vmling::Dispatch* prep, vmling::Dispatch* project) {
    namespace b = vjds41headbatch;
    if (m < b::kMinM || m > vjburst::width || !compute_units || !activation || activation % 16 ||
        !head.dim || head.dim % 32 || head.dim > b::kMaxDim || !head.rows ||
        head.rows - 1 > UINT32_MAX - head.row0 ||
        uint64_t(head.rows) * (head.dim / 2u) > 0x7fffffffull ||
        head.rows >= (1u << 24) || !head.w || head.w % 16 || !head.ws || head.ws % 2 ||
        !head.x || head.x % 4 || head.gamma % 4 || !head.part || head.part % 8 ||
        !head.out_next || head.out_next % 4 || !head.bar || head.bar % 128 || !head.status ||
        out_stride <= b::kNextLogitOffset || out_stride % 4 ||
        head.tp_n < 1u || head.tp_n > 3u || head.me >= head.tp_n)
        return false;
    if (head.tp_n > 1u)
        for (uint32_t t = 0; t < head.tp_n; ++t)
            if (!head.peer_pair[t] || head.peer_pair[t] % 8 || !head.peer_flag[t] || head.peer_flag[t] % 4)
                return false;
    if (lmhead_shortlist_fast_on()) {
        namespace hsl = vjds41headsl;
        if (m > hsl::kMaxM) return false;
        const uint32_t per_cu = m <= 6u ? 6u : 5u;
        const uint32_t max_wgs = m <= 6u ? 360u : 300u;
        const uint32_t nwg = std::max<uint32_t>(
            1u, std::min({(head.rows + 7u) / 8u, max_wgs, per_cu * std::min(compute_units, hsl::kMaxWgs)}));
        const b::PrepArgs p{head.x, head.gamma, activation, head.dim, m, head.eps, 0u};
        const hsl::BatchArgs a{head, activation, 0ull, m, out_stride, 0u, 0u};
        const auto pack = [](vmling::Dispatch* d, const auto& args) {
            const auto* bytes = reinterpret_cast<const uint8_t*>(&args);
            d->args.assign(bytes, bytes + sizeof args);
        };
        pack(prep, p);
        pack(project, a);
        fin(prep, b::kPrepSymbol, b::kM4Object, b::kThreads, m);
        if (m <= 4u)
            fin(project, hsl::kM4Symbol, hsl::kM4Object, hsl::kThreads, nwg);
        else if (m <= 6u)
            fin(project, hsl::kM6Symbol, hsl::kM6Object, hsl::kThreads, nwg);
        else
            fin(project, hsl::kM12Symbol, hsl::kM12Object, hsl::kThreads, nwg);
        return true;
    }
    // The persistent grid must fit concurrently even in the M6 LDS variant.
    const uint32_t nwg = std::min({(head.rows + 7u) / 8u, b::kMaxWgs,
                                   4u * std::min(compute_units, b::kMaxWgs)});
    const b::PrepArgs p{head.x, head.gamma, activation, head.dim, m, head.eps, 0u};
    const b::Args a{head, activation, m, out_stride};
    const auto pack = [](vmling::Dispatch* d, const auto& args) {
        const auto* bytes = reinterpret_cast<const uint8_t*>(&args);
        d->args.assign(bytes, bytes + sizeof args);
    };
    pack(prep, p);
    pack(project, a);
    fin(prep, b::kPrepSymbol, b::kM4Object, b::kThreads, m);
    if (m > b::kMaxM)
        fin(project, vjburst::head, "vj_ds41_head_batch_m12.hsaco", b::kThreads, std::min(nwg, compute_units));
    else
        fin(project, m <= 4 ? b::kM4Symbol : b::kM6Symbol, m <= 4 ? b::kM4Object : b::kM6Object, b::kThreads, nwg);
    return true;
}

bool pack_head_q2(const HeadIn& in, vmling::Dispatch* out, std::string* why) {
    if (!in.dim || (in.dim & 63u) || in.dim > 8192u || !in.rows)
        return no(why, "head q2: dim must be 64..8192 and a multiple of 64 (VJ_Q2_DOT8 group 64)");
    if (in.tp_n < 1u || in.tp_n > 4u || in.me >= in.tp_n) return no(why, "head q2: tp_n must be 1..4 and me < tp_n");
    if (in.epoch == 0u) return no(why, "head q2: epoch must be non-zero");
    if (!in.x || !in.w || !in.ws || !in.part || !in.out_next || !in.status || !in.bar)
        return no(why, "head q2: an unbound operand (x, w, ws, part, out_next, status, bar)");
    if (in.x_bytes < 4ull * in.dim) return no(why, "head q2: hidden row is not an fp32 [dim] value");
    const uint32_t nwg = std::max<uint32_t>(1u, std::min<uint32_t>((in.rows + 7u) / 8u, 360u));
    if (in.part_bytes < uint64_t(nwg) * 8ull)
        return no(why, "head q2: partial scratch is smaller than 8 bytes per work-group");
    if (in.tp_n > 1u)
        for (uint32_t c = 0u; c < in.tp_n; ++c)
            if (!in.peer_pair[c] || !in.peer_flag[c]) return no(why, "head q2: missing BAR0 mailbox for a TP peer");
    vjds41spec::HeadArgs a{};
    a.x = in.x; a.gamma = in.gamma; a.w = in.w; a.ws = in.ws; a.part = in.part;
    a.out_next = in.out_next; a.status = in.status; a.bar = in.bar;
    for (uint32_t c = 0u; c < 4u; ++c) { a.peer_pair[c] = in.peer_pair[c]; a.peer_flag[c] = in.peer_flag[c]; }
    a.rows = in.rows; a.row0 = in.row0; a.dim = in.dim; a.me = in.me; a.tp_n = in.tp_n;
    a.epoch = in.epoch; a.eps = in.eps; a.pad = 0u;
    out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
    fin(out, "vj_ds41_head_q2", "vj_ds41_head_q2.hsaco", 256, nwg);
    return true;
}

bool pack_head_q2_screen(const HeadQ2ScreenIn& in, vmling::Dispatch* out, std::string* why) {
    if (!in.dim || (in.dim & 63u) || in.dim > 5120u)
        return no(why, "head q2 screen: dim must be 64..5120 and a multiple of 64 (VJ_Q2_DOT8 group 64)");
    if (!in.rows || in.rows < 256u) return no(why, "head q2 screen: rows must be >= 256 (top-256 candidate emit)");
    if (in.M < 1u || in.M > 6u) return no(why, "head q2 screen: M must be 1..6");
    if (in.tp_n < 1u || in.tp_n > 4u || in.me >= in.tp_n)
        return no(why, "head q2 screen: tp_n must be 1..4 and me < tp_n");
    if (in.epoch == 0u) return no(why, "head q2 screen: epoch must be non-zero");
    if (!in.x || !in.w || !in.ws || !in.logits || !in.cand || !in.bar || !in.status)
        return no(why, "head q2 screen: an unbound operand (x, w, ws, logits, cand, bar, status)");
    if (in.x_bytes < 4ull * in.M * in.dim)
        return no(why, "head q2 screen: hidden rows are not an fp32 [M][dim] value");
    if (in.logits_bytes < 4ull * in.M * in.rows)
        return no(why, "head q2 screen: logits scratch is smaller than fp32 [M][rows]");
    if (in.cand_bytes < 256ull * in.M * 8ull)
        return no(why, "head q2 screen: candidate buffer is smaller than [M][256] 8-byte pairs");
    if (in.tp_n > 1u)
        for (uint32_t c = 0u; c < in.tp_n; ++c)
            if (!in.peer_cand[c] || !in.peer_rx[c] || !in.peer_flag[c])
                return no(why, "head q2 screen: missing BAR0 peer candidate/flag mailbox for a TP peer");
    vjds41spec::HeadQ2ScreenArgs a{};
    a.x = in.x; a.gamma = in.gamma; a.w = in.w; a.ws = in.ws; a.logits = in.logits; a.cand = in.cand;
    a.bar = in.bar; a.status = in.status;
    for (uint32_t c = 0u; c < 4u; ++c) {
        a.peer_cand[c] = in.peer_cand[c]; a.peer_rx[c] = in.peer_rx[c]; a.peer_flag[c] = in.peer_flag[c];
    }
    a.rows = in.rows; a.row0 = in.row0; a.dim = in.dim; a.me = in.me; a.tp_n = in.tp_n;
    a.epoch = in.epoch; a.M = in.M; a.pad = 0u; a.eps = in.eps;
    for (uint32_t c = 0u; c < 3u; ++c) a.pad2[c] = 0u;
    out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
    const uint32_t nwg = std::max<uint32_t>(1u, std::min<uint32_t>((in.rows + 7u) / 8u, 360u));
    fin(out, "vj_ds41_head_q2_screen", "vj_ds41_head_q2.hsaco", 256, nwg);
    return true;
}

bool pack_head_rescore(const HeadRescoreIn& in, vmling::Dispatch* out, std::string* why) {
    if (!in.dim || (in.dim & 63u) || in.dim > 5120u)
        return no(why, "head rescore: dim must be 64..5120 and a multiple of 64 (Q2 screen group 64)");
    if (!in.rows) return no(why, "head rescore: rows must be non-zero");
    if (in.M < 1u || in.M > 6u) return no(why, "head rescore: M must be 1..6");
    if (in.tp_n < 1u || in.tp_n > 4u || in.me >= in.tp_n)
        return no(why, "head rescore: tp_n must be 1..4 and me < tp_n");
    if (in.epoch == 0u) return no(why, "head rescore: epoch must be non-zero");
    if (!in.x || !in.w || !in.ws || !in.cand || !in.bar || !in.part || !in.status)
        return no(why, "head rescore: an unbound operand (x, w, ws, cand, bar, part, status)");
    if (in.x_bytes < 4ull * in.M * in.dim)
        return no(why, "head rescore: hidden rows are not an fp32 [M][dim] value");
    if (in.cand_bytes < 256ull * in.M * 8ull)
        return no(why, "head rescore: candidate buffer is smaller than [M][256] 8-byte pairs");
    if (in.bar_bytes < 128ull * in.M) return no(why, "head rescore: barrier scratch is smaller than [M] 128-byte lines");
    const uint32_t nwg = 32u;
    if (in.part_bytes < uint64_t(nwg) * in.M * 8ull)
        return no(why, "head rescore: partial scratch is smaller than 8 bytes per work-group per position");
    if (in.tp_n > 1u)
        for (uint32_t c = 0u; c < in.tp_n; ++c)
            if (!in.peer_pair[c] || !in.peer_flag[c])
                return no(why, "head rescore: missing BAR0 mailbox for a TP peer");
    vjds41spec::HeadRescoreArgs a{};
    a.x = in.x; a.gamma = in.gamma; a.w = in.w; a.ws = in.ws; a.cand = in.cand;
    a.out_pairs = in.out_pairs; a.out_next = in.out_next; a.status = in.status; a.bar = in.bar; a.part = in.part;
    for (uint32_t c = 0u; c < 4u; ++c) { a.peer_pair[c] = in.peer_pair[c]; a.peer_flag[c] = in.peer_flag[c]; }
    a.rows = in.rows; a.row0 = in.row0; a.dim = in.dim; a.me = in.me; a.tp_n = in.tp_n;
    a.epoch = in.epoch; a.M = in.M; a.pad = 0u; a.eps = in.eps;
    for (uint32_t c = 0u; c < 3u; ++c) a.pad2[c] = 0u;
    out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
    fin(out, "vj_ds41_head_rescore", "vj_ds41_head_rescore.hsaco", 256, nwg, in.M);
    return true;
}

namespace {

bool rms_quant_valid(const RmsQuantIn& in, const char* tag, std::string* why) {
    const std::string pfx = std::string(tag) + ": ";
    if (!in.cols || (in.cols & 31u) || in.cols > 8192u)
        return no(why, pfx + "cols must be a positive multiple of 32 and <= 8192");
    if (in.mode > kRmsF32Only) return no(why, pfx + "unknown mode");
    if (!in.x || !in.w) return no(why, pfx + "an unbound operand (x, w)");
    if (in.x_bytes < 4ull * in.cols) return no(why, pfx + "input is smaller than [cols] fp32");
    const uint64_t nb = in.cols / 32u;
    if (in.out && in.out_bytes < 4ull * in.cols) return no(why, pfx + "output is smaller than [cols] fp32");
    if (in.mode == kRmsSub4) {
        if (!in.out || !in.q || !in.sc) return no(why, pfx + "mode 0 needs out, q and sc");
        if (in.q_bytes < uint64_t(in.cols) / 2u) return no(why, pfx + "mode 0 q is smaller than cols/2 packed int4 bytes");
        if (in.sc_bytes < nb * 8u) return no(why, pfx + "mode 0 sc is smaller than cols/32 float2 entries");
    } else if (in.mode == kRmsQ8) {
        if (!in.q || !in.sc) return no(why, pfx + "mode 1 needs q and sc");
        if (in.q_bytes < in.cols) return no(why, pfx + "mode 1 q is smaller than cols int8 bytes");
        if (in.sc_bytes < nb * 4u) return no(why, pfx + "mode 1 sc is smaller than cols/32 floats");
    } else if (!in.out) {
        return no(why, pfx + "mode 2 needs the fp32 output");
    }
    return true;
}

void put_rms_quant(Args& a, const RmsQuantIn& in) {
    a.put<uint64_t>(in.x); a.put<uint64_t>(in.w); a.put<uint64_t>(in.out); a.put<uint64_t>(in.q); a.put<uint64_t>(in.sc);
    a.put<uint32_t>(in.cols); a.put<uint32_t>(in.mode); a.put<float>(in.eps); a.put<uint32_t>(0u); a.put<uint64_t>(0u);
}

}  // namespace

static bool pack_rms_quant_impl(const RmsQuantIn& in, vmling::Dispatch* out, const char* symbol, std::string* why) {
    if (!rms_quant_valid(in, "rms quant", why)) return false;
    out->args.clear();
    Args a{&out->args};
    put_rms_quant(a, in);
    fin(out, symbol, "vj_ds41_rms_quant.hsaco", 256, 1);
    return true;
}

bool pack_rms_quant(const RmsQuantIn& in, vmling::Dispatch* out, std::string* why) {
    return pack_rms_quant_impl(in, out, "vj_ds41_rms_quant", why);
}

bool pack_rms_quant_aux(const RmsQuantIn& in, vmling::Dispatch* out, std::string* why) {
    return pack_rms_quant_impl(in, out, "vj_ds41_quant_aux", why);
}

bool pack_quant_f32_aux(const QuantF32In& in, vmling::Dispatch* out, std::string* why) {
    if (!in.cols || (in.cols & 31u) || in.cols > 8192u)
        return no(why, "quant f32: cols must be a positive multiple of 32 and <= 8192");
    if (!in.x || !in.q || !in.sc) return no(why, "quant f32: an unbound operand (x, q, sc)");
    if (in.x_bytes < 4ull * in.cols) return no(why, "quant f32: input is smaller than [cols] fp32");
    const uint64_t nb = in.cols / 32u;
    if (in.sub4) {
        if (in.q_bytes < uint64_t(in.cols) / 2u) return no(why, "quant f32: Sub4 q is smaller than cols/2 packed int4 bytes");
        if (in.sc_bytes < nb * 8u) return no(why, "quant f32: Sub4 sc is smaller than cols/32 float2 entries");
    } else {
        if (in.q_bytes < in.cols) return no(why, "quant f32: Q8 q is smaller than cols int8 bytes");
        if (in.sc_bytes < nb * 4u) return no(why, "quant f32: Q8 sc is smaller than cols/32 floats");
    }
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.x); a.put<uint64_t>(0); a.put<uint64_t>(0); a.put<uint64_t>(in.q); a.put<uint64_t>(in.sc);
    a.put<uint32_t>(in.cols); a.put<uint32_t>(in.sub4 ? 3u : 4u); a.put<float>(0.0f); a.put<uint32_t>(0u); a.put<uint64_t>(0u);
    fin(out, "vj_ds41_quant_aux", "vj_ds41_rms_quant.hsaco", 256, 1);
    return true;
}

bool pack_rms_quant_pair(const RmsQuantPairIn& in, vmling::Dispatch* out, std::string* why) {
    if (!rms_quant_valid(in.q, "rms quant pair q", why) || !rms_quant_valid(in.kv, "rms quant pair kv", why)) return false;
    if (in.q.mode == kRmsF32Only) return no(why, "rms quant pair: block 0 (q) mode must be 0 (Sub4) or 1 (Q8_1)");
    if (in.kv.mode != kRmsF32Only) return no(why, "rms quant pair: block 1 (kv) mode must be 2 (fp32 out only)");
    out->args.clear();
    Args a{&out->args};
    put_rms_quant(a, in.q);
    put_rms_quant(a, in.kv);
    if (out->args.size() != sizeof(vjds41spec::RmsQuantPairArgs))
        return no(why, "rms quant pair: internal kernarg size error");
    // grid = 2 work-groups: blockIdx.x 0 = q (attn_q_a_norm), 1 = kv (attn_kv_norm)
    const char* fast = std::getenv("VJ_DS41_RMS_PAIR_FAST");
    if (fast && std::string(fast) == "1") fin(out, "vj_ds41_rms_quant_pair_fast", "vj_ds41_rms_quant_fast.hsaco", 512, 2);
    else fin(out, "vj_ds41_rms_quant_pair", "vj_ds41_rms_quant.hsaco", 256, 2);
    return true;
}

const char* dual_qkv_rms_object_if_enabled() {
    const auto t = vmplan::ds41_toggles_from_env();
    return (t.fuse_dual_qkv_rms || t.fuse_dual_rms_v2) ? kDualQkvRmsObject : nullptr;
}

const char* dual_qkv_rms_v2_object_if_enabled() {
    return vmplan::ds41_toggles_from_env().fuse_dual_rms_v2 ? vjds41trunk_b::kDualQkvRmsV2Object : nullptr;
}

bool pack_dual_qkv_rms(const TrunkGemvDualIn& gemv, const RmsQuantPairIn& rms, uint64_t counters,
                      vmling::Dispatch* out, std::string* why, bool scalar_v2) {
    using namespace vjds41trunk_b;
    if (!rms_quant_valid(rms.q, "dual qkv rms q", why) || !rms_quant_valid(rms.kv, "dual qkv rms kv", why))
        return false;
    if (rms.q.x != gemv.y_a || rms.kv.x != gemv.y_b || rms.q.cols != gemv.rows_a || rms.kv.cols != gemv.rows_b)
        return no(why, "dual qkv rms: RMS inputs must be the full GEMV output rows");
    if (!rms.q.out || rms.kv.mode != kRmsF32Only || rms.kv.q || rms.kv.sc ||
        (rms.q.mode == kRmsF32Only && (rms.q.q || rms.q.sc)) || rms.q.eps != rms.kv.eps)
        return no(why, "dual qkv rms: expected qn, FP32-only kvn, and a shared epsilon");
    if (!counters || counters % kDualRmsCounterStride)
        return no(why, "dual qkv rms: missing or misaligned arrival scratch");

    TrunkGemvDualIn non_ultra = gemv;
    non_ultra.ultra = false;  // use the 8-row dual GEMV, even when other trunk launches use ultra
    vmling::Dispatch dual;
    if (!pack_trunk_gemv_dual(non_ultra, &dual, why)) return false;

    // Both sides can write at any time. No output or scratch may alias any
    // other operand, even where sequential launches could reuse the space.
    struct Span { uint64_t va, bytes; };
    const uint64_t row = gemv.fmt == kTrunkW4A8 ? gemv.cols / 2u : gemv.cols;
    const uint64_t scale = gemv.cols / 16u;
    const Span reads[] = {{gemv.x, gemv.cols}, {gemv.xs, uint64_t(gemv.cols) / 8u},
                          {gemv.w_a, row * gemv.rows_a}, {gemv.ws_a, scale * gemv.rows_a},
                          {gemv.w_b, row * gemv.rows_b}, {gemv.ws_b, scale * gemv.rows_b},
                          {rms.q.w, 4ull * rms.q.cols}, {rms.kv.w, 4ull * rms.kv.cols}};
    const bool sub4 = rms.q.mode == kRmsSub4;
    const Span writes[] = {{gemv.y_a, 4ull * gemv.rows_a}, {gemv.y_b, 4ull * gemv.rows_b},
                           {rms.q.out, 4ull * rms.q.cols}, {rms.kv.out, 4ull * rms.kv.cols},
                           {rms.q.q, rms.q.q ? rms.q.cols / (sub4 ? 2u : 1u) : 0u},
                           {rms.q.sc, rms.q.sc ? (rms.q.cols / 32u) * (sub4 ? 8u : 4u) : 0u},
                           {counters, kDualRmsScratchBytes}};
    const auto overlap = [](Span a, Span b) {
        return a.bytes && b.bytes && (a.va <= b.va ? b.va - a.va < a.bytes : a.va - b.va < b.bytes);
    };
    for (size_t i = 0; i < sizeof(writes) / sizeof(writes[0]); ++i) {
        for (auto r : reads)
            if (overlap(writes[i], r)) return no(why, "dual qkv rms: write aliases an input");
        for (size_t j = 0; j < i; ++j)
            if (overlap(writes[i], writes[j])) return no(why, "dual qkv rms: overlapping outputs/arrival scratch");
    }

    const bool v2 = (scalar_v2 || vmplan::ds41_toggles_from_env().fuse_dual_rms_v2) && gemv.cols <= 5120u &&
                    !((rms.q.x | rms.kv.x | rms.q.w | rms.kv.w | rms.q.out | rms.kv.out) & 15u) &&
                    !(rms.q.q & 3u);
    if (v2) {
        // VJ_DS41_FUSE_DUAL_RMS_V2=1: 128-thread 4-row/WG ultra dual GEMV + vectorised 128-thread
        // RMS epilogue on each side's last-arrival WG (same 160 B ABI and byte-exact RMS images).
        const uint32_t ga = std::min(cdiv(gemv.rows_a, 4u), 360u);
        const uint32_t gb = std::min(cdiv(gemv.rows_b, 4u), 360u);
        out->args.clear();
        Args v{&out->args};
        v.put<uint64_t>(gemv.w_a); v.put<uint64_t>(gemv.ws_a); v.put<uint64_t>(gemv.w_b); v.put<uint64_t>(gemv.ws_b);
        v.put<uint64_t>(gemv.x); v.put<uint64_t>(gemv.xs); v.put<uint64_t>(gemv.y_a); v.put<uint64_t>(gemv.y_b);
        v.put<uint32_t>(gemv.rows_a); v.put<uint32_t>(gemv.rows_b); v.put<uint32_t>(gemv.cols);
        v.put<uint32_t>(ga); v.put<uint32_t>(gb);
        v.put<uint32_t>(gemv.fmt == kTrunkW4A8 ? kTrunkW4A8 : 0u);
        v.put<uint64_t>(0);
        v.put<uint64_t>(rms.q.w); v.put<uint64_t>(rms.kv.w);
        v.put<uint64_t>(rms.q.out); v.put<uint64_t>(rms.kv.out); v.put<uint64_t>(rms.q.q); v.put<uint64_t>(rms.q.sc);
        v.put<uint64_t>(counters); v.put<float>(rms.q.eps); v.put<uint32_t>(rms.q.mode);
        if (out->args.size() != sizeof(DualQkvRmsArgs)) return no(why, "dual qkv rms v2: internal kernarg size error");
        fin(out, kDualQkvRmsV2Symbol, kDualQkvRmsV2Object, 128, ga + gb);
        return true;
    }
    out->args = std::move(dual.args);
    Args a{&out->args};
    a.put<uint64_t>(rms.q.w); a.put<uint64_t>(rms.kv.w);
    a.put<uint64_t>(rms.q.out); a.put<uint64_t>(rms.kv.out); a.put<uint64_t>(rms.q.q); a.put<uint64_t>(rms.q.sc);
    a.put<uint64_t>(counters); a.put<float>(rms.q.eps); a.put<uint32_t>(rms.q.mode);
    if (out->args.size() != sizeof(DualQkvRmsArgs)) return no(why, "dual qkv rms: internal kernarg size error");
    fin(out, kDualQkvRmsSymbol, kDualQkvRmsObject, dual.wg_x, dual.grid_x / dual.wg_x);
    return true;
}

bool pack_ring_write(const RingWriteIn& in, vmling::Dispatch* out, uint32_t* pos_offset, std::string* why) {
    if (!in.m || (in.D & 31u) || in.fmt == kFmtFp4E2m1) return no(why, "ring write: m > 0, D % 32 == 0 and a bf16 / fp8 row format required");
    if (!in.src || !in.dst) return no(why, "ring write: an unbound operand");
    if (in.src_bytes < uint64_t(in.m) * in.D * 2) return no(why, "ring write: source must be a bf16 [m][D] value");
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.src); a.put<uint64_t>(in.dst);
    a.put<uint32_t>(in.m); a.put<uint32_t>(in.D);
    if (pos_offset) *pos_offset = a.off();
    a.put<uint32_t>(in.start_pos); a.put<uint32_t>(in.ring_slots); a.put<uint32_t>(in.fmt);
    fin(out, "_ZN7vjdelta24window_ring_write_kernelEPKtPhjjjjj", "vj_mla_kv_ring.hsaco", 256, cdiv(in.m * (in.D / 32), 256));
    return true;
}

bool pack_ring_fuse(const RingFuseIn& in, vmling::Dispatch* out, uint32_t* pos_offset, std::string* why) {
    if (!in.m || (in.D & 31u) || in.fmt == kFmtFp4E2m1) return no(why, "ring fuse: m > 0, D % 32 == 0 and a bf16 / fp8 row format required");
    if (!in.src || !in.dst) return no(why, "ring fuse: an unbound operand");
    if (in.src_bytes < uint64_t(in.m) * in.D * 4) return no(why, "ring fuse: source must be an fp32 [m][D] value");
    const uint64_t row_bytes = in.fmt == kFmtBf16 ? uint64_t(in.D) * 2 : uint64_t(in.D) + in.D / 32u;
    const uint64_t slots = in.ring_slots ? in.ring_slots : in.m;
    if (in.dst_bytes < slots * row_bytes) return no(why, "ring fuse: destination smaller than the ring / row image");
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.src); a.put<uint64_t>(in.dst);
    a.put<uint32_t>(in.m); a.put<uint32_t>(in.D);
    if (pos_offset) *pos_offset = a.off();
    a.put<uint32_t>(in.start_pos); a.put<uint32_t>(in.ring_slots); a.put<uint32_t>(in.fmt);
    // 8 lanes per 32-element block x 4 elements/lane => 1024 elements per 256-thread workgroup.
    fin(out, "vj_ds41_ring_fuse", "vj_mla_kv_ring.hsaco", 256, cdiv(in.m * (in.D / 4), 256));
    return true;
}

bool pack_idx_build(const IdxBuildIn& in, vmling::Dispatch* out, uint32_t* pos_offset, std::string* why) {
    if (!in.m || !in.W || !in.out || (in.cmp_w && !in.cmp_idx)) return no(why, "idx build: m, W and the output are required, and cmp_idx when cmp_w > 0");
    if (in.start_pos > 0 && in.m != 1) return no(why, "idx build: a continuation (start_pos > 0) is single-token decode only");
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.out); a.put<uint64_t>(in.cmp_idx);
    a.put<uint32_t>(in.m);
    if (pos_offset) *pos_offset = a.off();
    a.put<uint32_t>(in.start_pos); a.put<uint32_t>(in.W); a.put<uint32_t>(in.cmp_w); a.put<uint32_t>(in.cmp_base);
    const uint32_t row_w = (in.start_pos == 0 ? (in.m < in.W ? in.m : in.W) : in.W) + in.cmp_w;
    fin(out, "_ZN7vjdelta21attn_idx_build_kernelEPiPKijjjjj", "vj_mla_kv_ring.hsaco", 256, cdiv(in.m * row_w, 256));
    return true;
}

bool pack_kv_gather(const KvGatherIn& in, vmling::Dispatch* out, std::string* why) {
    if (!in.m || !in.topk || !in.D || (in.D & 31u)) return no(why, "kv gather: m, topk > 0 and D % 32 == 0 required");
    if (!in.win || !in.idx || !in.out) return no(why, "kv gather: an unbound operand (win, idx, out)");
    out->args.clear();
    Args a{&out->args};  // struct GatherArgs { 4 pointers; 6 x u32 } passed by value (56 B, 8-aligned)
    a.put<uint64_t>(in.win); a.put<uint64_t>(in.cmp); a.put<uint64_t>(in.idx); a.put<uint64_t>(in.out);
    a.put<uint32_t>(in.m); a.put<uint32_t>(in.topk); a.put<uint32_t>(in.D); a.put<uint32_t>(in.cmp_base);
    a.put<uint32_t>(in.win_fmt); a.put<uint32_t>(in.cmp_fmt);
    fin(out, "_ZN7vjdelta16kv_gather_kernelENS_10GatherArgsE", "vj_mla_kv_ring.hsaco", 256, in.m, cdiv(in.topk, 4));
    // grid is (m, ceil(topk / 4)) workgroups: x counts tokens, so wg_x == 256 and grid_x = m * 256 (set by fin)
    return true;
}

bool pack_cand_select(const CandSelectIn& in, vmling::Dispatch* out, uint32_t* len_offset, std::string* why) {
    if (!in.rows || !in.width || in.stride < in.width) return no(why, "cand select: rows, width > 0 and stride >= width required");
    if (!in.block_size || !in.topk_blocks) return no(why, "cand select: block_size and topk_blocks must be non-zero");
    if (!in.logits || !in.mask || (!in.lens && !in.len)) return no(why, "cand select: an unbound operand (logits, mask and lens or len)");
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.logits); a.put<uint64_t>(in.lens); a.put<uint64_t>(in.mask);
    a.put<uint32_t>(in.width); a.put<uint32_t>(in.stride); a.put<uint32_t>(in.block_size); a.put<uint32_t>(in.topk_blocks);
    if (len_offset) *len_offset = a.off();
    a.put<uint32_t>(in.len);
    fin(out, "vj_ds41_cand_select", "vj_ds41_cand.hsaco", 256, in.rows);
    return true;
}

bool pack_cand_apply(const CandApplyIn& in, vmling::Dispatch* out, std::string* why) {
    if (!in.rows || !in.width || in.stride < in.width) return no(why, "cand apply: rows, width > 0 and stride >= width required");
    if (!in.logits || !in.mask) return no(why, "cand apply: an unbound operand");
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.logits); a.put<uint64_t>(in.mask);
    a.put<uint32_t>(in.width); a.put<uint32_t>(in.stride);
    fin(out, "vj_ds41_cand_apply", "vj_ds41_cand.hsaco", 256, cdiv(in.width, 256), in.rows);
    return true;
}

bool pack_rope_tail(const RopeTailIn& in, vmling::Dispatch* out, uint32_t* pos_offset, std::string* why) {
    if (!in.rows || in.dim < 64u || (in.dim & 1u)) return no(why, "rope tail: rows > 0 and an even dim >= 64 required");
    if (!in.x || !in.table) return no(why, "rope tail: an unbound operand (x, table)");
    if (in.sign != 1 && in.sign != -1) return no(why, "rope tail: sign must be +1 or -1");
    if (in.x_bytes < uint64_t(in.rows) * in.dim * 4) return no(why, "rope tail: value is not a fp32 [rows][dim] image");
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.x); a.put<uint32_t>(in.rows); a.put<uint32_t>(in.dim);
    if (pos_offset) *pos_offset = a.off();
    a.put<uint32_t>(in.pos); a.put<uint64_t>(in.table); a.put<int32_t>(in.sign);
    fin(out, "vj_ds41_rope_tail", "vj_ds41_csa.hsaco", 256, cdiv(in.rows * 32u, 256));
    return true;
}

bool pack_rope_tail_multi(const RopeMultiIn& in, vmling::Dispatch* out, uint32_t* pos_offsets, std::string* why) {
    if (in.n == 0 || in.n > vjds41spec::kRopeMultiMax)
        return no(why, "rope tail multi: needs 1.." + std::to_string(vjds41spec::kRopeMultiMax) + " tasks");
    vjds41spec::RopeMultiArgs a{};
    a.n = in.n;
    uint32_t total = 0;
    for (uint32_t i = 0; i < in.n; ++i) {
        const RopeTailIn& t = in.t[i];
        if (!t.rows || t.dim < 64u || (t.dim & 1u)) return no(why, "rope tail multi: task " + std::to_string(i) + " needs rows > 0 and an even dim >= 64");
        if (!t.x || !t.table) return no(why, "rope tail multi: task " + std::to_string(i) + " has an unbound operand (x, table)");
        if (t.sign != 1 && t.sign != -1) return no(why, "rope tail multi: task " + std::to_string(i) + " sign must be +1 or -1");
        if (t.x_bytes < uint64_t(t.rows) * t.dim * 4) return no(why, "rope tail multi: task " + std::to_string(i) + " value is not a fp32 [rows][dim] image");
        a.x[i] = t.x; a.table[i] = t.table; a.rows[i] = t.rows; a.dim[i] = t.dim; a.pos[i] = t.pos; a.sign[i] = t.sign;
        if (pos_offsets) pos_offsets[i] = static_cast<uint32_t>(offsetof(vjds41spec::RopeMultiArgs, pos) + i * sizeof(uint32_t));
        total += t.rows * 32u;
    }
    out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
    fin(out, "vj_ds41_rope_tail_multi", "vj_ds41_csa.hsaco", 256, cdiv(total, 256));
    return true;
}

bool pack_rope_ring_fused(const RopeRingFusedIn& in, vmling::Dispatch* out, uint32_t* pos_offsets,
                          uint32_t* ring_pos_offset, std::string* why) {
    const RopeMultiIn& rm = in.rope;
    if (rm.n == 0 || rm.n > vjds41spec::kRopeMultiMax)
        return no(why, "rope ring fused: needs 1.." + std::to_string(vjds41spec::kRopeMultiMax) + " rope tasks");
    if (in.ring_task >= rm.n) return no(why, "rope ring fused: ring_task outside the rope task list");
    if (!in.m || in.D < 64u || (in.D & 31u) || in.fmt == kFmtFp4E2m1)
        return no(why, "rope ring fused: m > 0, D >= 64 with D % 32 == 0 and a bf16 / fp8 ring format required");
    if (!in.ring_dst) return no(why, "rope ring fused: unbound ring destination");
    const uint64_t row_bytes = in.fmt == kFmtBf16 ? uint64_t(in.D) * 2 : uint64_t(in.D) + in.D / 32u;
    const uint64_t slots = in.ring_slots ? in.ring_slots : in.m;
    if (in.ring_dst_bytes < slots * row_bytes) return no(why, "rope ring fused: destination smaller than the ring / row image");
    vjds41spec::RopeRingFusedArgs a{};
    a.rope.n = rm.n;
    uint32_t total = 0;
    for (uint32_t i = 0; i < rm.n; ++i) {
        const RopeTailIn& t = rm.t[i];
        if (!t.rows || t.dim < 64u || (t.dim & 1u))
            return no(why, "rope ring fused: task " + std::to_string(i) + " needs rows > 0 and an even dim >= 64");
        if (!t.x || !t.table) return no(why, "rope ring fused: task " + std::to_string(i) + " has an unbound operand (x, table)");
        if (t.sign != 1 && t.sign != -1) return no(why, "rope ring fused: task " + std::to_string(i) + " sign must be +1 or -1");
        if (t.x_bytes < uint64_t(t.rows) * t.dim * 4)
            return no(why, "rope ring fused: task " + std::to_string(i) + " value is not a fp32 [rows][dim] image");
        a.rope.x[i] = t.x; a.rope.table[i] = t.table; a.rope.rows[i] = t.rows; a.rope.dim[i] = t.dim;
        a.rope.pos[i] = t.pos; a.rope.sign[i] = t.sign;
        if (pos_offsets)
            pos_offsets[i] = static_cast<uint32_t>(offsetof(vjds41spec::RopeRingFusedArgs, rope) +
                                                   offsetof(vjds41spec::RopeMultiArgs, pos) + i * sizeof(uint32_t));
        if (i != in.ring_task) total += t.rows * 32u;
    }
    const RopeTailIn& rs = rm.t[in.ring_task];
    if (rs.dim != in.D || rs.rows != in.m)
        return no(why, "rope ring fused: the ring task must have dim == D and rows == m");
    a.ring_dst = in.ring_dst; a.m = in.m; a.D = in.D;
    a.start_pos = in.start_pos; a.ring_slots = in.ring_slots; a.fmt = in.fmt; a.ring_task = in.ring_task;
    out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
    if (ring_pos_offset) *ring_pos_offset = static_cast<uint32_t>(offsetof(vjds41spec::RopeRingFusedArgs, start_pos));
    const uint32_t rope_wgs = total ? cdiv(total, 256) : 0u;
    const uint32_t ring_wgs = cdiv(in.m * (in.D >> 2), 256);
    fin(out, "vj_ds41_rope_ring_fused", "vj_ds41_csa.hsaco", 256, rope_wgs + ring_wgs);
    return true;
}

bool pack_attn_chain(const TrunkGemvIn& q, const RopeRingFusedIn& ring, vmling::Dispatch* out,
                     uint32_t* pos_offsets, uint32_t* ring_pos_offset, std::string* why,
                     vmling::Dispatch* q_out, vmling::Dispatch* ring_out) {
    if (!q.rows || q.rows > 64u * 512u || q.rows % 512u || q.fmt != kTrunkW4A4 || q.fuse_q || q.split_k > 1u ||
        plan_trunk_splitk(q.rows, q.cols).engaged)
        return no(why, "attn chain: needs unsplit W4A4 wq_b with whole 512-row heads");
    if (ring.m != 1u || ring.D != 512u || ring.ring_slots != 128u || ring.fmt != kFmtFp8E4m3 ||
        (ring.ring_dst & 3u) || ring.ring_task >= ring.rope.n || ring.rope.n >= vjds41spec::kRopeMultiMax)
        return no(why, "attn chain: needs an aligned CSA ring and up to three side rope tasks");
    const RopeTailIn& kv = ring.rope.t[ring.ring_task];
    if (kv.sign != 1 || kv.pos != ring.start_pos)
        return no(why, "attn chain: Q and KV must use forward RoPE at the current position");
    for (uint32_t t = 0; t < ring.rope.n; ++t)
        if (ring.rope.t[t].x == q.y)
            return no(why, "attn chain: Q RoPE is owned by the projection workgroups");
    vmling::Dispatch qd, rd;
    if (!pack_trunk_gemv(q, &qd, why) || !pack_rope_ring_fused(ring, &rd, pos_offsets, ring_pos_offset, why)) return false;
    if (q_out) *q_out = qd;
    if (ring_out) *ring_out = rd;
    vjds41spec::AttnChainArgs a{};
    a.w = q.w; a.ws = q.ws; a.x = q.x; a.xs = q.xs; a.qh = q.y; a.rows = q.rows; a.cols = q.cols;
    std::memcpy(&a.ring, rd.args.data(), sizeof a.ring);
    out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
    if (pos_offsets)
        for (uint32_t t = 0; t < ring.rope.n; ++t) pos_offsets[t] += offsetof(vjds41spec::AttnChainArgs, ring);
    if (ring_pos_offset) *ring_pos_offset += offsetof(vjds41spec::AttnChainArgs, ring);
    fin(out, "vj_ds41_attn_chain", "vj_ds41_attn_chain.hsaco", 256, (qd.grid_x + rd.grid_x) / 256u);
    return true;
}

bool rank_local_dispatch(const vmplan::Launch& launch) {
    using vmplan::Kernel;
    if (launch.layer < 0 || std::find(launch.ops.begin(), launch.ops.end(), vm::ArTile) != launch.ops.end())
        return false;
    switch (launch.kernel) {
        case Kernel::Ds41Aux:
            return launch.tag == kTagHcPreFused || launch.tag == kTagHcPre || launch.tag == kTagHcPost ||
                   launch.tag == kTagHcSplit || launch.tag == kTagBf16 || launch.tag == kTagRmsQuant ||
                   launch.tag == kTagQuantF32;
        case Kernel::Ds41Router:
        case Kernel::Ds41OLora:
        case Kernel::Ds41KvRing:
        case Kernel::Ds41Csa:
        case Kernel::Ds41CsaAttn:
        case Kernel::Ds41K7:
        case Kernel::Ds41Rms:
            return true;
        default:
            return false;
    }
}

bool independent_fp4(const kfd::AqlPrebakedDispatch& first, const kfd::AqlPrebakedDispatch& second) {
    const auto fp4 = [](const kfd::AqlPrebakedDispatch& d) {
        return d.rank_local && !d.system_collective && d.kernargs && d.kernarg_bytes == sizeof(Fp4RowArgs) &&
               d.kernel && (d.kernel->name == "vj_ds41_fp4_row" || d.kernel->name == "vj_ds41_fp4_row_fast" ||
                            d.kernel->name == kIkeyMx4WriteSymbol);
    };
    if (!fp4(first) || !fp4(second)) return false;
    Fp4RowArgs a{}, b{};
    std::memcpy(&a, first.kernargs, sizeof a);
    std::memcpy(&b, second.kernargs, sizeof b);
    const auto ends = [](const Fp4RowArgs& x, uint64_t& src_end, uint64_t& dst_end) {
        if (!x.src || !x.dst || !x.rows || !x.dim || x.mode > 2u) return false;
        const uint64_t src_row = uint64_t(x.dim) * sizeof(float);
        const uint64_t packed_row = x.mode == 2u ? uint64_t(ikey_mx4_row_bytes(x.dim)) : x.dim / 2u + x.dim / 16u;
        const uint64_t dst_row = x.mode == 0 ? src_row : std::max<uint64_t>(packed_row, x.dst_stride);
        if (!dst_row || (UINT64_MAX - x.src) / x.rows < src_row || (UINT64_MAX - x.dst) / x.rows < dst_row)
            return false;
        src_end = x.src + src_row * x.rows;
        dst_end = x.dst + dst_row * x.rows;
        return true;
    };
    uint64_t as, ad, bs, bd;
    using ds41_scratch_alias::ranges_overlap;
    return ends(a, as, ad) && ends(b, bs, bd) && !ranges_overlap(a.dst, ad, b.dst, bd) &&
           !ranges_overlap(a.dst, ad, b.src, bs) && !ranges_overlap(a.src, as, b.dst, bd);
}

bool pack_fp4_row(const Fp4RowIn& in, vmling::Dispatch* out, uint32_t* dst_offset, std::string* why) {
    if (in.mode == 2u) {
        // VJ_DS41_IKEY_MXFP4: mode 0 math, packed [dim/2 E2M1][dim/32 UE8M0] row; one 32-lane group per block.
        if (!in.rows || !in.dim || (in.dim & 127u)) return no(why, "fp4 row: mode 2 (MXFP4 ikey) needs dim % 128 == 0 (dword-aligned rows)");
        if (!in.src || !in.dst) return no(why, "fp4 row: an unbound operand (src, dst)");
        if (in.src_bytes < uint64_t(in.rows) * in.dim * 4) return no(why, "fp4 row: source is not a fp32 [rows][dim] image");
        const uint64_t row_bytes = ikey_mx4_row_bytes(in.dim);
        if (in.dst_stride && in.dst_stride < row_bytes) return no(why, "fp4 row: dst_stride below the MXFP4 ikey row");
        const uint64_t stride = in.dst_stride ? in.dst_stride : row_bytes;
        if (in.dst_bytes < uint64_t(in.rows - 1u) * stride + row_bytes)
            return no(why, "fp4 row: destination smaller than rows x MXFP4 ikey row");
        const Fp4RowArgs args{in.src, in.dst, in.rows, in.dim, in.mode, in.dst_stride};
        out->args.resize(sizeof args);
        std::memcpy(out->args.data(), &args, sizeof args);
        if (dst_offset) *dst_offset = offsetof(Fp4RowArgs, dst);
        fin(out, kIkeyMx4WriteSymbol, kIkeyMx4Object, 256, cdiv(in.rows * (in.dim / 32u), 8u));
        return true;
    }
    if (in.mode > 1u) return no(why, "fp4 row: mode must be 0 (E8M0-32 fp32), 1 (E4M3-16 packed) or 2 (MXFP4 ikey)");
    if (!in.rows || !in.dim || (in.mode == 0u ? (in.dim & 31u) : (in.dim & 15u)))
        return no(why, in.mode == 0u ? "fp4 row: mode 0 needs dim % 32 == 0" : "fp4 row: mode 1 needs dim % 16 == 0");
    if (!in.src || !in.dst) return no(why, "fp4 row: an unbound operand (src, dst)");
    if (in.src_bytes < uint64_t(in.rows) * in.dim * 4) return no(why, "fp4 row: source is not a fp32 [rows][dim] image");
    const uint64_t row_bytes = in.mode == 0u ? uint64_t(in.dim) * 4 : uint64_t(in.dim) / 2 + in.dim / 16;
    if (in.dst_bytes < uint64_t(in.rows) * row_bytes) return no(why, "fp4 row: destination smaller than rows x row bytes");
    if (in.mode == 1u && in.dst_stride && in.dst_stride < row_bytes) return no(why, "fp4 row: dst_stride below the 288 B row");
    const Fp4RowArgs args{in.src, in.dst, in.rows, in.dim, in.mode, in.dst_stride};
    out->args.resize(sizeof args);
    std::memcpy(out->args.data(), &args, sizeof args);
    if (dst_offset) *dst_offset = offsetof(Fp4RowArgs, dst);
    const uint32_t total = in.rows * (in.mode == 0u ? in.dim / 32u : in.dim / 16u);
    if (fast_misc_on()) {
        // One 32-lane group per mode-0 block, one 16-lane group per mode-1 block; 256 threads per WG.
        const uint32_t groups_per_wg = in.mode == 0u ? 8u : 16u;
        fin(out, "vj_ds41_fp4_row_fast", "vj_ds41_csa.hsaco", 256, cdiv(total, groups_per_wg));
        return true;
    }
    fin(out, "vj_ds41_fp4_row", "vj_ds41_csa.hsaco", 256, cdiv(total, 256));
    return true;
}

bool pack_pool(const PoolIn& in, vmling::Dispatch* out, uint32_t* pos_offset, std::string* why) {
    if (!in.ratio || in.ratio > 16u || !in.dim) return no(why, "pool: ratio 1..16 and dim > 0 required");
    if (!in.value || !in.norm_w || !in.lat || (in.ratio > 1u && (!in.gate || !in.pool)))
        return no(why, "pool: an unbound operand (value, norm_w, lat, and gate + pool for ratio > 1)");
    if (in.value_bytes < uint64_t(in.dim) * 4 || in.lat_bytes < uint64_t(in.dim) * 4) return no(why, "pool: value / lat smaller than one fp32 row");
    if (in.ratio > 1u && in.pool_bytes < uint64_t(in.ratio) * 2 * in.dim * 4) return no(why, "pool: pool state smaller than ratio x 2 x dim fp32");
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.value); a.put<uint64_t>(in.gate); a.put<uint64_t>(in.norm_w); a.put<uint64_t>(in.pool); a.put<uint64_t>(in.lat);
    if (pos_offset) *pos_offset = a.off();
    a.put<uint32_t>(in.pos); a.put<uint32_t>(in.ratio); a.put<uint32_t>(in.dim); a.put<float>(in.eps);
    fin(out, "vj_ds41_pool", "vj_ds41_csa.hsaco", 256, 1);
    return true;
}

bool pack_idx_score(const IdxScoreIn& in, vmling::Dispatch* out, uint32_t* n_offset, std::string* why) {
    if (!in.n_max || !in.heads || !in.dim) return no(why, "idx score: n_max, heads and dim must be non-zero");
    if (!in.iq || !in.ikey || !in.iw || !in.score) return no(why, "idx score: an unbound operand (iq, ikey, iw, score)");
    const bool mx4 = in.ikey_fmt == kIkeyFmtMx4;
    if (in.ikey_fmt > kIkeyFmtMx4) return no(why, "idx score: unknown ikey format");
    if (mx4 && (in.dim & 127u)) return no(why, "idx score: MXFP4 ikey rows need dim % 128 == 0 (dword-aligned rows)");
    if (in.ikey_bytes < uint64_t(in.n_max) * ikey_row_bytes(in.dim, in.ikey_fmt))
        return no(why, mx4 ? "idx score: ikey state smaller than n_max MXFP4 rows" : "idx score: ikey state smaller than n_max x dim fp32");
    if (in.score_bytes < uint64_t(in.n_max) * 4) return no(why, "idx score: score value smaller than n_max fp32");
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.iq); a.put<uint64_t>(in.ikey); a.put<uint64_t>(in.iw); a.put<uint64_t>(in.score);
    if (n_offset) *n_offset = a.off();
    a.put<uint32_t>(0u);  // n: patched per token ((pos + 1) / ratio); blocks past n return at once
    a.put<uint32_t>(in.heads); a.put<uint32_t>(in.dim);
    if (mx4) fin(out, kIkeyMx4ScoreSymbol, kIkeyMx4Object, 256, in.n_max);  // same 44 B kernarg ABI
    else fin(out, "vj_ds41_idx_score", "vj_ds41_csa.hsaco", 256, in.n_max);
    return true;
}

bool pack_idx_select(const IdxSelectIn& in, vmling::Dispatch* out, uint32_t* n_offset, std::string* why) {
    if (!in.score || !in.sel) return no(why, "idx select: an unbound operand (score, sel)");
    if ((in.flags & (kIdxSelBuildMask | kIdxSelUseMask)) && !in.cand_mask) return no(why, "idx select: a candidate-mask mode needs cand_mask");
    if (in.flags & ~(kIdxSelBuildMask | kIdxSelUseMask)) return no(why, "idx select: unknown flag bits");
    if (in.sel_bytes < 512u * 4u) return no(why, "idx select: sel smaller than 512 i32");
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.score); a.put<uint64_t>(in.sel); a.put<uint64_t>(in.cand_mask);
    if (n_offset) *n_offset = a.off();
    a.put<uint32_t>(in.n); a.put<uint32_t>(in.flags); a.put<uint32_t>(in.block_size); a.put<uint32_t>(in.topk_blocks);
    fin(out, fast_misc_on() ? "vj_ds41_idx_select_fast" : "vj_ds41_idx_select", "vj_ds41_csa.hsaco", 256, 1);
    return true;
}

bool raw_idx_fuse_on() {
    const char* v = std::getenv("VJ_DS41_RAW_IDX_FUSE");
    if (!v || !*v) return false;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 && std::strcmp(v, "false") != 0 &&
           std::strcmp(v, "no") != 0;
}

bool pack_raw_idx_score_select(const RawIdxScoreSelectIn& in, vmling::Dispatch* out, uint32_t* n_offset, std::string* why) {
    if (!in.n_max || !in.heads || in.heads > vjrawidx::kMaxHeads || !in.dim)
        return no(why, "raw idx score/select: n_max, heads (1..32) and dim must be non-zero");
    if (!in.iq || !in.ikey || !in.iw || !in.sel) return no(why, "raw idx score/select: an unbound operand (iq, ikey, iw, sel)");
    if ((in.flags & (kIdxSelBuildMask | kIdxSelUseMask)) && !in.cand_mask)
        return no(why, "raw idx score/select: a candidate-mask mode needs cand_mask");
    if (in.flags & ~(kIdxSelBuildMask | kIdxSelUseMask))
        return no(why, "raw idx score/select: unknown flag bits");
    if (in.iq_bytes < uint64_t(in.heads) * in.dim * 4u)
        return no(why, "raw idx score/select: iq smaller than heads x dim fp32");
    const bool mx4 = in.ikey_fmt == kIkeyFmtMx4;
    if (in.ikey_fmt > kIkeyFmtMx4) return no(why, "raw idx score/select: unknown ikey format");
    if (mx4 && in.dim != vjrawidx::kIkeyMx4Dim)
        return no(why, "raw idx score/select: the MXFP4 ikey twin is specialised to dim 128");
    if (in.ikey_bytes < uint64_t(in.n_max) * ikey_row_bytes(in.dim, in.ikey_fmt))
        return no(why, mx4 ? "raw idx score/select: ikey smaller than n_max MXFP4 rows"
                           : "raw idx score/select: ikey smaller than n_max x dim fp32");
    if (in.score_bytes < uint64_t(in.n_max) * 4u)
        return no(why, "raw idx score/select: score smaller than n_max fp32");
    if (in.sel_bytes < 512u * 4u) return no(why, "raw idx score/select: sel smaller than 512 i32");
    const uint32_t kflags = in.flags | (in.fuse_fp4 ? vjrawidx::kSelFuseFp4 : 0u) | (mx4 ? vjrawidx::kSelIkeyMx4 : 0u);
    if (in.fuse_fp4 && (in.dim & 31u)) return no(why, "raw idx score/select: fused fp4 needs dim % 32 == 0");
    if (in.fuse_fp4 && !in.iq_raw) return no(why, "raw idx score/select: fused fp4 needs the raw iq image");
    const vjrawidx::Args args{in.iq, in.ikey, in.iw, in.score, in.sel, in.cand_mask, in.iq_raw,
                              0u, in.heads, in.dim, kflags, in.block_size, in.topk_blocks};
    out->args.assign(reinterpret_cast<const uint8_t*>(&args),
                     reinterpret_cast<const uint8_t*>(&args) + sizeof args);
    if (n_offset) *n_offset = offsetof(vjrawidx::Args, n);
    if (mx4) fin(out, vjrawidx::kSymbolMx4, vjrawidx::kObjectMx4, vjrawidx::kThreads, vjrawidx::kGridWgs);
    else fin(out, vjrawidx::kSymbol, vjrawidx::kObject, vjrawidx::kThreads, vjrawidx::kGridWgs);
    return true;
}


bool pack_idx_front_fused(const vjds41tail::IdxFrontArgs& in, uint64_t desc_va, vmling::Dispatch* out, std::string* why) {
    using namespace vjds41tail;
    const uint32_t rows_qb = in.rows_pack0 & 0xffffu, rows_proj = in.rows_pack0 >> 16;
    const uint32_t rows_ckv = in.rows_pack1 & 0xffffu, rows_cgate = in.rows_pack1 >> 16;
    if (!rows_qb || !in.cols_qb || (in.cols_qb & 31u) || in.cols_qb > 8192u)
        return no(why, "idx front: invalid attn_q_b geometry");
    if (!rows_proj || rows_proj > 32u || !in.cols_hid || (in.cols_hid & 31u) || in.cols_hid > 8192u)
        return no(why, "idx front: invalid indexer.proj geometry");
    if (!rows_ckv || rows_ckv > 512u)
        return no(why, "idx front: invalid compressor KV geometry");
    if (rows_cgate > 512u) return no(why, "idx front: invalid compressor gate geometry");
    if (!desc_va || !in.w_qb || !in.x_qb || !in.xs_qb || !in.y_qb || !in.w_proj || !in.x_hid || !in.xs_hid ||
        !in.y_proj || !in.w_ckv || !in.y_ckv || !in.scratch)
        return no(why, "idx front: an unbound operand");
    if (rows_cgate && (!in.w_cgate || !in.y_cgate))
        return no(why, "idx front: an unbound compressor gate operand");
    const auto sp_proj = plan_trunk_splitk(rows_proj, in.cols_hid);
    const auto sp_ckv = plan_trunk_splitk(rows_ckv, in.cols_hid);
    const auto sp_gate = rows_cgate ? plan_trunk_splitk(rows_cgate, in.cols_hid) : TrunkSplitKPlan{};
    if (!sp_proj.engaged || !sp_ckv.engaged || (rows_cgate && !sp_gate.engaged))
        return no(why, "idx front: narrow hidden projections must use the engaged Split-K schedule");
    if (sp_proj.chunks > 8u || sp_ckv.chunks != sp_proj.chunks || (rows_cgate && sp_gate.chunks != sp_proj.chunks))
        return no(why, "idx front: hidden chunk count mismatch");
    (void)in;
    const uint64_t tasks = (uint64_t(rows_qb) + 7ull) / 8ull +
                           (uint64_t(rows_proj) + 7ull) / 8ull * sp_proj.split_k +
                           (uint64_t(rows_ckv) + 7ull) / 8ull * sp_ckv.split_k +
                           (rows_cgate ? (uint64_t(rows_cgate) + 7ull) / 8ull * sp_gate.split_k : 0ull);
    if (tasks > 65536ull) return no(why, "idx front: too many persistent tasks");
    const uint32_t wgs = static_cast<uint32_t>(std::min<uint64_t>(tasks, kFrontMaxWgs));
    out->args.assign(reinterpret_cast<const uint8_t*>(&desc_va), reinterpret_cast<const uint8_t*>(&desc_va) + sizeof desc_va);
    fin(out, "vj_ds41_idx_front_fused", kTailFusedObject, kTailThreads, wgs);
    return true;
}

bool pack_idx_tail_fused(const vjds41tail::IdxTailArgs& in, vmling::Dispatch* out, std::string* why) {
    using namespace vjds41tail;
    if (in.has_pool) {
        if (!in.ratio || in.ratio > 16u || !in.pool_dim || (in.pool_dim & 15u) || !in.idx_dim || (in.idx_dim & 31u))
            return no(why, "idx tail: invalid pool / indexer geometry");
        if (!in.cv || !in.norm_w || !in.lat || !in.clq || !in.cls || !in.w_ak || !in.ws_ak || !in.k_norm ||
            !in.rope_table || !in.ikey_base || !in.cmp_base || !in.rows_ak || !in.cols_ak || !in.ikey_stride || !in.cmp_stride)
            return no(why, "idx tail: an unbound pool-tail operand");
        if (in.has_gate && !in.cg) return no(why, "idx tail: a gated compressor needs cg");
        if (in.ratio > 1u && !in.has_gate) return no(why, "idx tail: ratio > 1 pool requires the compressor gate");
    }
    if (in.has_index) {
        if (!in.iq || !in.iw || !in.iqf || !in.score || !in.ikey_src || !in.sel || !in.bar || !in.status ||
            !in.idx_heads || !in.idx_dim || (in.idx_dim & 31u) || !in.n_max)
            return no(why, "idx tail: an unbound indexer operand");
        if ((in.flags & (kIdxSelBuildMask | kIdxSelUseMask)) && !in.cand_mask)
            return no(why, "idx tail: candidate-mask mode needs cand_mask");
        if (in.flags & ~(kIdxSelBuildMask | kIdxSelUseMask))
            return no(why, "idx tail: unknown select flags");
    }
    if (!in.has_pool && !in.has_index) return no(why, "idx tail: no phase enabled");
    out->args.assign(reinterpret_cast<const uint8_t*>(&in), reinterpret_cast<const uint8_t*>(&in) + sizeof in);
    fin(out, "vj_ds41_idx_tail_fused", kTailFusedObject, kTailThreads, in.has_index ? kTailGrid : 1u);
    return true;
}

bool verify_micro_batch_on() {
    if (mega_sources()) return true;
    const char* v = std::getenv("VJ_DS41_VERIFY_MICRO_BATCH");
    return v && std::strcmp(v, "1") == 0;
}

bool pack_micro_rows(std::string_view symbol, const void* data, size_t bytes, uint32_t wg, uint32_t grid,
                     uint32_t M, const MicroResolve& resolve, vjmicro::Args& args, const char*& kernel) {
    const bool fast = symbol == "vj_ds41_rms_quant_pair_fast";
    const bool pair = fast || symbol == "vj_ds41_rms_quant_pair";
    const bool aux = symbol == "vj_ds41_quant_aux";
    const unsigned count = pair ? 2 : 1;
    if ((!pair && !aux && symbol != "vj_ds41_rms_quant") || !data || M < 1 || M > vjburst::width ||
        wg != (fast ? 512u : 256u) || grid != wg * count || bytes != count * sizeof(vjds41spec::RmsQuantArgs))
        return false;
    args = {};
    for (unsigned i = 0; i < count; ++i) {
        auto& r = args.rows[i];
        auto& a = r.base;
        std::memcpy(&a, static_cast<const uint8_t*>(data) + i * sizeof a, sizeof a);
        const auto bind = [&](uint64_t& va, uint32_t& stride, uint32_t need) {
            uint64_t base = 0, n = 0;
            if (!va || !resolve(va, &base, &n) || !base || n < need || n > UINT32_MAX ||
                (base | n) % 4 || base > UINT64_MAX - n * M) return false;
            va = base;
            stride = static_cast<uint32_t>(n);
            return true;
        };
        if (!a.cols || a.cols > 8192 || a.cols % 32 || a.mode > (aux ? 4u : 2u) ||
            !bind(a.x, r.x, a.cols * 4)) return false;
        if (a.mode < 3 && (!a.w || ((a.out || a.mode != 1) && !bind(a.out, r.out, a.cols * 4)))) return false;
        const bool sub4 = a.mode == 0 || a.mode == 3;
        if (a.mode != 2 && (!bind(a.q, r.q, sub4 ? a.cols / 2 : a.cols) ||
                            !bind(a.sc, r.sc, a.cols / 32 * (sub4 ? 8 : 4)))) return false;
    }
    kernel = aux ? vjmicro::kAuxSymbol : vjmicro::kRmsSymbol;
    return true;
}

bool verify_csa_m_shared_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_CSA_M_SHARED");
    return v && std::strcmp(v, "1") == 0;
}

bool verify_batch_attn_on() {
    // Ring writes may only move across tokens together with their causal reader.
    if (verify_micro_batch_on()) return true;
    if (verify_csa_m_shared_on()) return true;
    const char* v = std::getenv("VJ_DS41_VERIFY_BATCH_ATTN");
    return v && std::strcmp(v, "1") == 0;
}

bool verify_batch_attn_long_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_BATCH_ATTN_LONG");
    return v && std::strcmp(v, "1") == 0 && verify_batch_attn_on();
}

bool verify_batch_attn_object_enabled(const char* object) {
    if (std::strcmp(object, kVerifyCsaSplitKvMObject) == 0)
        return verify_batch_attn_long_on() || verify_csa_m_shared_on();
    if (std::strcmp(object, vjds41verifyattn::kCsaMSharedM4Object) == 0 ||
        std::strcmp(object, vjds41verifyattn::kCsaMSharedM6Object) == 0)
        return verify_csa_m_shared_on();
    return (std::strcmp(object, kVerifyRopeRingMObject) != 0 && std::strcmp(object, kVerifyCsaAttnMObject) != 0) ||
           verify_batch_attn_on();
}

bool pack_csa_attn(const CsaAttnIn& in, vmling::Dispatch* out, uint32_t* pos_offset, std::string* why) {
    // vj_ds41_csa_attn validates every one of these on device and sets `status`; the host refuses first (spec s3 line 19).
    if (!in.qh || !in.win || !in.cmp || !in.sel || !in.sink || !in.rope || !in.oq || !in.status)
        return no(why, "csa attn: a zero address in MlaLatentArgs (qh, win, cmp, sel, sink, rope, oq, status)");
    if (in.ratio > 16u) return no(why, "csa attn: ratio above 16");
    if (in.n_sel > 512u) return no(why, "csa attn: n_sel above 512");
    const uint32_t local_heads = in.local_heads ? in.local_heads : 64u;
    if (local_heads > 64u || in.head0 >= 64u || in.head0 + local_heads > 64u)
        return no(why, "csa attn: head range [" + std::to_string(in.head0) + ", " + std::to_string(in.head0 + local_heads) +
                           ") is outside the 64-head model");
    if (in.head0 != 0u && local_heads == 64u)
        return no(why, "csa attn: a 64-head launch cannot start at a non-zero head offset");
    if (in.qh_bytes < uint64_t(local_heads) * 512u * 4u)
        return no(why, "csa attn: qh is smaller than a fp32 [" + std::to_string(local_heads) + "][512] value");
    if (in.oq_bytes < (in.bf16_out ? 64u * 512u * 2u : 64u * 512u)) return no(why, "csa attn: output value too small");
    if (!in.bf16_out) return no(why, "csa attn: the E4M3 output form needs an os plane; only the BF16 form (flags bit 0) is lowered");
    if (in.wph == 0u || in.wph > 4u) return no(why, "csa attn: wph must be 1..4 (split-KV, got " + std::to_string(in.wph) + ")");
    if (in.wph > 1u && !in.ws) return no(why, "csa attn: wph > 1 needs the Split-KV workspace (ws)");
    vjds41spec::MlaLatentArgs m{};
    m.qh = in.qh; m.win = in.win; m.cmp = in.cmp; m.sel = in.sel; m.sink = in.sink; m.rope = in.rope; m.oq = in.oq;
    m.os = in.wph > 1u ? in.ws : 0ull;  // BF16 output leaves os unused; split-KV carries the workspace pointer there
    m.status = in.status;
    m.pos = in.pos; m.heads = 64; m.lat = 512; m.rope_dim = 64; m.win_slots = in.win_slots; m.n_sel = in.n_sel;
    m.win_stride = 528; m.cmp_stride = 288; m.src_layer = in.src_layer; m.cmp_visible = 0;
    m.softmax_scale = 0.04419417382415922f;  // 512^-0.5
    m.flags = vjds41spec::kMlaFlagBf16Out;
    if (in.head0 != 0u || local_heads != 64u)
        m.flags |= (in.head0 << vjds41spec::kMlaHead0Shift) | (local_heads << vjds41spec::kMlaHeadsShift);
    m.window = 128; m.pad = in.ratio;
    const bool aligned = !(in.qh & 15u) && !(in.oq & 3u);
    const uint32_t fast_cut = in.wph == 1u ? csa_fast_single_pos_cut(in.ratio) : kCsaGridPosCut;
    const bool fast = csa_fast_on() && aligned && !(in.win & 7u) && !(in.cmp & 3u) && in.pos < fast_cut;
    const bool try_ultra = in.pos < kCsaGridPosCut && aligned && csa_olora_ultra_on();
    bool ultra = fast && local_heads == m.heads;
    if ((fast || try_ultra) && in.ultra_groups) {
        const auto g = shard_attn_tp3::groups_touched(in.ultra_groups, m.heads, {in.head0, in.head0 + local_heads});
        if (g.size()) {
            const uint32_t hpg = m.heads / in.ultra_groups;
            const uint32_t left = in.head0 - g.begin * hpg;
            const uint32_t right = g.end * hpg - (in.head0 + local_heads);
            // Every clearing row is assigned to a distinct local WG. Use the baseline if it doesn't fit.
            if (left + right <= local_heads) {
                m.flags |= (left << vjds41spec::kMlaClearLeftShift) | (right << vjds41spec::kMlaClearRightShift);
                ultra = true;
            }
        }
    }
    out->args.assign(sizeof m, 0);
    std::memcpy(out->args.data(), &m, sizeof m);
    if (pos_offset) *pos_offset = static_cast<uint32_t>(offsetof(vjds41spec::MlaLatentArgs, pos));
    fin(out, ultra ? (fast ? kCsaFastSymbol : kCsaUltraSymbol) : kCsaAttnSymbol,
        ultra ? (fast ? kCsaFastObject : kCsaUltraObject) : kCsaAttnObject, 256, local_heads * (ultra ? 1u : in.wph));
    return true;
}

bool k7_shape_supported(uint32_t dim, uint32_t inter, uint32_t top_k, std::string* why) {
    if (top_k != 6) return no(why, "k7 moe: the kernel is built for 6 routed slots + 1 shared expert (top_k " + std::to_string(top_k) + ")");
    // the Q3 row image stores one {scale, zero-point} f16 pair per 64 weights (planar_to_row_interleaved: Q3 needs cols % 64 == 0)
    if (!dim || dim > 5120 || (dim & 63u)) return no(why, "k7 moe: dim must be 64..5120 and a multiple of 64 (got " + std::to_string(dim) + ")");
    if (!inter || (inter & 63u)) return no(why, "k7 moe: the per-rank inter width must be a non-zero multiple of 64 (got " + std::to_string(inter) + ")");
    return true;
}

bool pack_k7_quant(const K7QuantIn& in, vmling::Dispatch* out, std::string* why) {
    if (!in.dim || in.dim > 5120 || (in.dim & 63u)) return no(why, "k7 quant: dim must be 64..5120 and a multiple of 64 (got " + std::to_string(in.dim) + ")");
    if (!in.x || !in.xq || !in.xs || !in.xsum || !in.status) return no(why, "k7 quant: an unbound operand (x, xq, xs, xsum, status)");
    const uint64_t nb = in.dim / 32;
    if (in.x_bytes < 4ull * in.dim) return no(why, "k7 quant: the input is smaller than [dim] fp32");
    if (in.xq_bytes < in.dim || in.xs_bytes < nb * 4 || in.xsum_bytes < nb * 4)
        return no(why, "k7 quant: the Q8 activation value is smaller than [dim] codes + [dim/32] scale / sum");
    vjds41spec::K7QuantArgs a{};
    a.x = in.x; a.xq = in.xq; a.xs = in.xs; a.xsum = in.xsum; a.status = in.status; a.dim = in.dim;
    out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
    fin(out, "vj_ds41_k7_quant", "vj_ds41_k7_moe.hsaco", 256, cdiv(static_cast<uint32_t>(nb), 8u));
    return true;
}

bool pack_router_fused(const RouterFusedIn& in, vmling::Dispatch* out, std::string* why) {
    if (!in.dim || in.dim > 5120 || (in.dim & 31u))
        return no(why, "router fused: dim must be 32..5120 and a multiple of 32 (got " + std::to_string(in.dim) + ")");
    if (!in.rows || in.rows > 384) return no(why, "router fused: rows must be 1..384 (R <= 6 per lane)");
    if (!in.top_k || in.top_k > 6 || in.top_k > in.rows)
        return no(why, "router fused: top_k must be 1..6 and <= rows (got " + std::to_string(in.top_k) + ")");
    if (in.max_experts > 6u) return no(why, "router fused: max_experts must be 0..6 (got " + std::to_string(in.max_experts) + ")");
    const uint32_t stride = in.slot_stride ? in.slot_stride : in.top_k;
    if (stride < in.top_k) return no(why, "router fused: slot_stride < top_k");
    if (!in.x || !in.gamma || !in.w || !in.bias || !in.fr || !in.lg || !in.ids || !in.wt || !in.count)
        return no(why, "router fused: an unbound operand");
    if (in.x_bytes < 4ull * in.dim || in.gamma_bytes < 4ull * in.dim || in.fr_bytes < 4ull * in.dim)
        return no(why, "router fused: an activation / norm value is smaller than [dim] fp32");
    if (in.lg_bytes < 4ull * in.rows || in.bias_bytes < 4ull * in.rows)
        return no(why, "router fused: the logits / bias value is smaller than [rows] fp32");
    if (in.ids_bytes < 4ull * stride || in.wt_bytes < 4ull * stride)
        return no(why, "router fused: ids / weights value is smaller than [slot_stride]");
    const uint64_t w_need = uint64_t(in.rows) * in.dim * (in.w_bf16 ? 2ull : 4ull);
    if (in.w_bytes < w_need) return no(why, "router fused: the weight image is smaller than [rows][dim]");
    vjds41spec::RouterFusedArgs a{};
    a.x = in.x; a.gamma = in.gamma; a.w = in.w; a.bias = in.bias;
    a.fr = in.fr; a.lg = in.lg; a.ids = in.ids; a.wt = in.wt;
    a.count = in.count; a.status = in.status;
    a.dim = in.dim; a.rows = in.rows; a.top_k = in.top_k; a.slot_stride = stride;
    a.w_fmt = in.w_bf16 ? 1u : 0u;
    a.gate_temp = in.gate_temp; a.route_scale = in.route_scale; a.top_p = in.top_p;
    a.min_k = static_cast<int32_t>(in.min_k);
    a.renorm_after_top_p = static_cast<int32_t>(in.renorm_after_top_p);
    a.max_experts = static_cast<int32_t>(in.max_experts);
    out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
    fin(out, "vj_ds41_router_fused", "vj_ds41_router_fused.hsaco", 256, in.rows);  // one 256-thread work-group per router row
    return true;
}

bool pack_router_gemv(const RouterGemvIn& in, vmling::Dispatch* out, std::string* why) {
    if (!in.dim || in.dim > 5120 || (in.dim & 31u))
        return no(why, "router gemv: dim must be 32..5120 and a multiple of 32 (got " + std::to_string(in.dim) + ")");
    if (!in.rows || in.rows > 1024) return no(why, "router gemv: rows must be 1..1024");
    if (!in.x || !in.gamma || !in.w || !in.fr || !in.lg || !in.status) return no(why, "router gemv: an unbound operand");
    if (in.x_bytes < 4ull * in.dim || in.gamma_bytes < 4ull * in.dim || in.fr_bytes < 4ull * in.dim)
        return no(why, "router gemv: an activation / norm value is smaller than [dim] fp32");
    if (in.lg_bytes < 4ull * in.rows) return no(why, "router gemv: the logits value is smaller than [rows] fp32");
    const uint64_t w_need = uint64_t(in.rows) * in.dim * (in.w_bf16 ? 2ull : 4ull);
    if (in.w_bytes < w_need) return no(why, "router gemv: the weight image is smaller than [rows][dim]");
    vjds41spec::RouterGemvArgs a{};
    a.x = in.x; a.gamma = in.gamma; a.w = in.w; a.fr = in.fr; a.lg = in.lg; a.status = in.status;
    a.dim = in.dim; a.rows = in.rows; a.w_fmt = in.w_bf16 ? 1u : 0u;
    out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
    fin(out, "vj_ds41_router_gemv", "vj_ds41_router_gemv.hsaco", 256, 240);
    return true;
}

static bool bind_router_logits(const RouterLogitsIn& in, vjds41spec::RouterLogitsArgs& a, std::string* why) {
    if (!in.dim || in.dim > 5120 || (in.dim & 31u))
        return no(why, "router logits: dim must be 32..5120 and a multiple of 32 (got " + std::to_string(in.dim) + ")");
    if (!in.rows || in.rows > 1024) return no(why, "router logits: rows must be 1..1024");
    if (!in.x || !in.w || !in.y || !in.status) return no(why, "router logits: an unbound operand");
    if (in.x_bytes < 4ull * in.dim) return no(why, "router logits: the activation is smaller than [dim] fp32");
    if (in.y_bytes < 4ull * in.rows) return no(why, "router logits: the logits value is smaller than [rows] fp32");
    const uint64_t w_need = uint64_t(in.rows) * in.dim * (in.w_bf16 ? 2ull : 4ull);
    if (in.w_bytes < w_need) return no(why, "router logits: the weight image is smaller than [rows][dim]");
    if (in.w_bf16 && (in.dim & 7u)) return no(why, "router logits: bf16 image needs dim % 8 == 0");
    a.x = in.x; a.w = in.w; a.y = in.y; a.status = in.status;
    a.dim = in.dim; a.rows = in.rows; a.w_fmt = in.w_bf16 ? 1u : 0u; a.flags = in.fast ? 1u : 0u;
    return true;
}

bool verify_router_v3_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_ROUTER_V3");
    return v && std::strcmp(v, "1") == 0;
}

namespace {
template<class ArgsT>
void pack_verify_router_v3(const ArgsT& a, uint64_t object, uint32_t wg, uint32_t groups,
                           vmengine::BatchDispatch& out) {
    static_assert(sizeof a <= sizeof out.kernarg);
    out = {};
    out.kernel_object = object;
    out.wg_x = wg;
    out.grid_x = groups * wg;
    out.kernarg_bytes = sizeof a;
    std::memcpy(out.kernarg, &a, sizeof a);
}
} // namespace

bool pack_verify_router_v3_logits(const vjds41routerv2::LogitsArgs& a, uint64_t object,
                                  vmengine::BatchDispatch& out) {
    using namespace vjds41routerv3;
    if (!object || !supports_logits(a.M, kRows, kDim, a.logits_stride, a.w_fmt, a.fast) ||
        !a.x || !a.w || !a.logits || ((a.x | a.w) & 15u) || (a.logits & 3u)) return false;
    pack_verify_router_v3(a, object, logits_threads(a.M, a.w_fmt), kRows, out);
    return true;
}

bool pack_verify_router_v3_top6(const vjds41routerv3::Top6Args& a, uint64_t object,
                                vmengine::BatchDispatch& out) {
    using namespace vjds41routerv3;
    if (!object || a.M < kMinM || a.M > kMaxM || !a.top_k || a.top_k > kTopK ||
        !(a.gate_temp > 0) || !a.logits || !a.bias || !a.ids || !a.weights ||
        ((a.logits | a.bias | a.ids | a.weights | a.k_eff) & 3u)) return false;
    pack_verify_router_v3(a, object, kWave, a.M, out);
    return true;
}

bool pack_router_logits(const RouterLogitsIn& in, vmling::Dispatch* out, std::string* why) {
    vjds41spec::RouterLogitsArgs a{};
    if (!bind_router_logits(in, a, why)) return false;
    out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
    fin(out, "vj_ds41_router_logits", "vj_ds41_router_gemv.hsaco", 256, 240);
    return true;
}

bool pack_router_onepass(const RouterLogitsIn& in, const RouterIn& r, uint64_t count,
                         vmling::Dispatch* out, std::string* why) {
    using namespace vjds41onepass;
    if (r.n_tokens != 1 || r.n_experts != kRows || in.rows != kRows || in.dim != kDim || !in.w_bf16 ||
        r.top_k != kTopK || (r.slot_stride && r.slot_stride != kTopK) ||
        (r.max_experts && r.max_experts < kTopK) || !(r.top_p <= 0.0f) || !(r.gate_temp > 0.0f))
        return no(why, "router onepass: requires BF16 136x5120, one token, uncapped Top-6 and no top-p");
    if (!count || (count & 3u) || ((in.x | in.w) & 15u) || !r.bias || !r.ids || !r.weights ||
        r.logits != in.y || r.logits_bytes < 4ull * kRows || r.bias_bytes != 4ull * kRows ||
        r.ids_bytes < 4ull * kTopK || r.weights_bytes < 4ull * kTopK)
        return no(why, "router onepass: missing, misaligned or undersized operands");
    vjds41spec::RouterLogitsArgs logits{};
    if (!bind_router_logits(in, logits, why)) return false;
    const vjds41onepass::Args a{logits.x, logits.w, logits.y, r.bias, r.ids, r.weights, count, r.gate_temp, r.route_scale};
    const auto* bytes = reinterpret_cast<const uint8_t*>(&a);
    out->args.assign(bytes, bytes + sizeof a);
    fin(out, kSymbol, kObject, kThreads, kGroups);
    return true;
}

bool pack_router_super(const RouterLogitsIn& in, const RouterIn& route, uint64_t count,
                       vmling::Dispatch* out, std::string* why, bool ragged_table) {
    using namespace vjds41super;
    if (ragged_table && (in.rows < 96 || in.rows == kRows || in.rows > 224 || (route.max_experts && route.max_experts < kTopK)))
        return no(why, "SOL router table: expected non-136 width in 96..224 rows and uncapped Top-6");
    const unsigned rows = ragged_table ? in.rows : kRows;
    if (route.gate_temp != 1.0f) return no(why, "router super: requires unit gate temperature");
    if (route.n_tokens != 1 || route.n_experts != rows || in.rows != rows || in.dim != kDim || !in.w_bf16 ||
        route.top_k != kTopK || (route.slot_stride && route.slot_stride != kTopK) || !(route.top_p <= 0.0f))
        return no(why, "router super: requires BF16 136x5120, one token, Top-6 and no top-p");
    if (!count || (count & 3u) || ((in.x | in.w) & 15u) || !route.bias || !route.ids || !route.weights ||
        route.logits != in.y || route.logits_bytes < 4ull * rows || route.bias_bytes != 4ull * rows ||
        route.ids_bytes < 4ull * kTopK || route.weights_bytes < 4ull * kTopK)
        return no(why, "router super: missing, misaligned or undersized operands");
    vjds41spec::RouterLogitsArgs logits{};
    if (!bind_router_logits(in, logits, why)) return false;
    vjds41super::Args a{logits.x, logits.w, logits.y, route.bias, route.ids, route.weights, count, 1.0f,
                        route.route_scale};
    // Super requires unit gate temperature, so offset 56 can carry the cap.
    // Leave it as 1.0f for uncapped routes (0 / >= 6) for baseline parity.
    if (route.max_experts > 0u && route.max_experts < kTopK) a.max_experts = route.max_experts;
    if (ragged_table) a.max_experts = 0x52470000u | rows;
    const auto* bytes = reinterpret_cast<const uint8_t*>(&a);
    out->args.assign(bytes, bytes + sizeof a);
    fin(out, kSymbol, kObject, kThreads, kGroups);
    return true;
}

bool pack_router_logits_136_ultra(const RouterLogitsIn& in, const RouterIn& r, uint64_t count,
                                  vmling::Dispatch* out, std::string* why) {
    constexpr uint32_t k = vj_r3k6::kTopK;
    if (r.n_tokens != 1 || r.n_experts != 136u || in.rows != 136u || r.top_k != k ||
        (r.slot_stride && r.slot_stride != k) || r.max_experts != 0u || r.dpp || !(r.top_p <= 0.0f))
        return no(why, "router logits 136 ultra: requires one 136-expert row, top_k/stride 6, top_p <= 0, max_experts 0");
    if (!count || (count & 3u) || !r.bias || !r.ids || !r.weights || !r.k_eff || r.logits != in.y ||
        r.logits_bytes < 4ull * in.rows || r.ids_bytes < 4ull * k || r.weights_bytes < 4ull * k)
        return no(why, "router logits 136 ultra: missing/undersized handoff, counter or outputs");
    vjds41spec::RouterLogitsR3K6Args a{};
    if (!bind_router_logits(in, a.logits, why)) return false;
    a.bias = r.bias; a.ids = r.ids; a.wt = r.weights; a.k_eff = r.k_eff; a.count = count;
    a.gate_temp = r.gate_temp; a.route_scale = r.route_scale; a.top_p = r.top_p;
    a.top_k = static_cast<int32_t>(k);
    a.min_k = r.min_k; a.renorm_after_top_p = r.renorm_after_top_p;
    out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
    const uint32_t wg = in.w_bf16 ? 64u : 256u;
    fin(out, "vj_ds41_router_136_ultra", "vj_ds41_router_136_ultra.hsaco", wg, 136u);
    return true;
}

bool pack_router_logits_r3k6(const RouterLogitsIn& in, const RouterIn& r, uint64_t count,
                             vmling::Dispatch* out, std::string* why) {
    constexpr uint32_t k = vj_r3k6::kTopK;
    if (r.n_tokens != 1 || r.n_experts != in.rows || in.rows <= 128 || in.rows > vj_r3k6::kThreads ||
        r.top_k != k || (r.slot_stride && r.slot_stride != k) || r.max_experts > k || r.dpp)
        return no(why, "router logits R3/K6: requires one row of 129..192 experts, top_k/stride 6");
    if (!count || (count & 3u) || !r.bias || !r.ids || !r.weights || !r.k_eff || r.logits != in.y ||
        r.logits_bytes < 4ull * in.rows || r.ids_bytes < 4ull * k || r.weights_bytes < 4ull * k)
        return no(why, "router logits R3/K6: missing/undersized handoff, counter or outputs");
    vjds41spec::RouterLogitsR3K6Args a{};
    if (!bind_router_logits(in, a.logits, why)) return false;
    a.bias = r.bias; a.ids = r.ids; a.wt = r.weights; a.k_eff = r.k_eff; a.count = count;
    a.gate_temp = r.gate_temp; a.route_scale = r.route_scale; a.top_p = r.top_p;
    a.top_k = r.max_experts ? r.max_experts : k;
    a.min_k = r.min_k; a.renorm_after_top_p = r.renorm_after_top_p;
    out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
    fin(out, "vj_ds41_router_logits_r3k6", "vj_ds41_router_logits_r3k6.hsaco", 256,
        vjds41spec::router_logits_r3k6_wgs(in.rows, in.dim, in.w_bf16, in.fast));
    return true;
}

bool pack_k7_gu(const K7GuIn& in, vmling::Dispatch* out, std::string* why) {
    if (!k7_shape_supported(in.dim, in.inter, 6, why)) return false;
    if (!in.experts || !(in.swiglu_limit > 0.0f)) return no(why, "k7 gu: experts and swiglu_limit must be positive");
    if (!in.gate_img || !in.up_img || !in.sh_gate_img || !in.sh_up_img || !in.expert_stride || !in.xq || !in.xs || !in.xsum || !in.idx ||
        !in.eaq || !in.eas || !in.easum)
        return no(why, "k7 gu: an unbound operand");
    const uint64_t nb = in.dim / 32, nbo = in.inter / 32;
    // row bytes of the row-interleaved images: Q3 = 12 B codes + 2 x f16 per 32 weights, Q4 = 16 B + f16
    if (in.q3_stride < nb * 12 + nb * 2 || in.w4_stride < nb * 16 + nb * 2) return no(why, "k7 gu: a row stride is smaller than one row image");
    if (in.xq_bytes < in.dim || in.xs_bytes < nb * 4 || in.xsum_bytes < nb * 4) return no(why, "k7 gu: the Q8 activation value is smaller than [dim] codes + [dim/32] scale / sum");
    if (in.eaq_bytes < 7ull * in.inter || in.eas_bytes < 7ull * nbo * 4 || in.easum_bytes < 7ull * nbo * 4)
        return no(why, "k7 gu: the eaq / eas / easum scratch is smaller than 7 slots");
    vjds41spec::K7GuArgs a{};
    a.gate_img = in.gate_img; a.up_img = in.up_img; a.expert_stride = in.expert_stride;
    a.sh_gate_img = in.sh_gate_img; a.sh_up_img = in.sh_up_img;
    a.xq = in.xq; a.xs = in.xs; a.xsum = in.xsum; a.idx = in.idx;
    a.eaq = in.eaq; a.eas = in.eas; a.easum = in.easum; a.status = in.status;
    a.dim = in.dim; a.inter = in.inter; a.q3_stride = in.q3_stride; a.w4_stride = in.w4_stride; a.experts = in.experts;
    a.swiglu_limit = in.swiglu_limit;
    out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
    fin(out, "vj_ds41_k7_gu", "vj_ds41_k7_moe.hsaco", 512, 7u * static_cast<uint32_t>(nbo));
    return true;
}

bool pack_k7_gu_fused(const K7GuFusedIn& in, vmling::Dispatch* out, std::string* why) {
    if (!k7_shape_supported(in.dim, in.inter, 6, why)) return false;
    if (!in.experts || !(in.swiglu_limit > 0.0f)) return no(why, "k7 gu fused: experts and swiglu_limit must be positive");
    if (!in.gate_img || !in.up_img || !in.sh_gate_img || !in.sh_up_img || !in.expert_stride || !in.x || !in.idx ||
        !in.eaq || !in.eas || !in.easum)
        return no(why, "k7 gu fused: an unbound operand");
    const uint64_t nb = in.dim / 32, nbo = in.inter / 32;
    if (in.q2 && (!in.v2 || in.dim != 5120 || in.inter != 768 || in.q3_stride != 1600 || in.w4_stride != 2880 ||
                  in.expert_stride != 768ull*1600)) return no(why, "k7 gu q2: invalid fixed geometry");
    if (in.q3_stride < nb * (in.q2 ? 10 : 14) || in.w4_stride < nb * 18) return no(why, "k7 gu fused: a row stride is smaller than one row image");
    if (in.x_bytes < 4ull * in.dim) return no(why, "k7 gu fused: the FFN norm value is smaller than [dim] fp32");
    if (in.eaq_bytes < 7ull * in.inter || in.eas_bytes < 7ull * nbo * 4 || in.easum_bytes < 7ull * nbo * 4)
        return no(why, "k7 gu fused: the eaq / eas / easum scratch is smaller than 7 slots");
    if ((in.v3 || in.v2) && (!in.status || in.inter > (in.v2 ? vjds41k7v3::kV2MaxInter : vjds41k7v3::kMaxInter) ||
                             (in.q3_stride & 3u) || (in.w4_stride & 3u)))
        return no(why, "k7 gu v2/v3: invalid status, intermediate width or weight row alignment");
    vjds41spec::K7GuFusedArgs a{};
    static_assert(sizeof(a) == vjds41k7v3::kGuKernargBytes);
    a.gate_img = in.gate_img; a.up_img = in.up_img; a.expert_stride = in.expert_stride;
    a.sh_gate_img = in.sh_gate_img; a.sh_up_img = in.sh_up_img;
    a.x = in.x; a.idx = in.idx;
    a.eaq = in.eaq; a.eas = in.eas; a.easum = in.easum; a.status = in.status;
    a.dim = in.dim; a.inter = in.inter; a.q3_stride = in.q3_stride; a.w4_stride = in.w4_stride; a.experts = in.experts;
    a.swiglu_limit = in.swiglu_limit;
    out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
    if (in.raw_650) {
        if (!in.v2 || in.dim != 5120 || (in.x & 15u)) return no(why, "raw GU: requires aligned 5120-column V2 input");
        fin(out, vjds41k7v3::kRawGuSymbol, vjds41k7v3::kRawObject, 512, 7u * static_cast<uint32_t>(nbo));
    } else if (in.q2) {
        fin(out, "vj_ds41_k7_gu_q2", "vj_ds41_k7_q2_moe.hsaco", vjds41k7v3::kThreads, 7u * static_cast<uint32_t>(nbo));
    } else if (in.v3 || in.v2) {
        fin(out, in.v2 ? vjds41k7v3::kGuV2Symbol : vjds41k7v3::kGuSymbol,
            in.v2 ? vjds41k7v3::kV2Object : vjds41k7v3::kObject, vjds41k7v3::kThreads, 7u * static_cast<uint32_t>(nbo));
    } else {
        fin(out, in.ultra ? "vj_ds41_k7_gu_fused_ultra" : "vj_ds41_k7_gu_fused",
            in.ultra ? "vj_ds41_k7_ultra.hsaco" : "vj_ds41_k7_moe.hsaco", 512, 7u * static_cast<uint32_t>(nbo));
    }
    return true;
}

bool pack_k7_down(const K7DownIn& in, vmling::Dispatch* out, uint32_t* epoch_offset, std::string* why) {
    if (!in.inter || (in.inter & 63u)) return no(why, "k7 down: inter must be a non-zero multiple of 64");
    if (!in.experts) return no(why, "k7 down: experts must be positive");
    if (!in.down_img || !in.sh_down_img || !in.expert_stride || !in.eaq || !in.eas || !in.easum || !in.idx || !in.w || !in.status)
        return no(why, "k7 down: an unbound operand (the status word is mandatory: publish_and_wait reports through it)");
    const uint32_t nb = in.inter / 32;
    if (in.q2 && (!in.v2 || in.ar.rows != 5120 || in.inter != 768 || in.q3_stride != 240 || in.w4_stride != 432 ||
                  in.expert_stride != 5120ull*240)) return no(why, "k7 down q2: invalid fixed geometry");
    if (in.q3_stride < nb * (in.q2 ? 10 : 14) || in.w4_stride < nb * 18) return no(why, "k7 down: a row stride is smaller than one row image");
    const vmar::ArTileDesc& ar = in.ar;
    if (ar.n != 3) return no(why, "k7 down: direct_push_3 is a three-card AllReduce (n = " + std::to_string(ar.n) + ")");
    if (in.v3 || in.v2) {
        if (!ar.rows || ar.rows > vjds41k7v3::kMaxRows || (ar.rows & 1u) ||
            ar.tile_rows != (in.v2 ? vjds41k7v3::v2_tile_rows(ar.rows) : vjds41k7v3::tile_rows(ar.rows)) ||
            !vegajet::bar0::tiles_alias_free(ar) || (vmar::ar_row_stride(ar) & 1u) || ar.me >= ar.n ||
            !(ar.reserved[0] & vmar::kArFlagFp16Wire) || !ar.out || !ar.rx || !ar.flag)
            return no(why, "k7 down v3: invalid TP=3 FP16-wire BAR0 descriptor");
        for (uint32_t peer = 0; peer < ar.n; ++peer)
            if (!ar.peer_rx[peer] || !ar.peer_flag[peer]) return no(why, "k7 down v3: missing BAR0 peer windows");
        if (in.inter > (in.v2 ? vjds41k7v3::kV2MaxInter : vjds41k7v3::kMaxInter) ||
            (in.eaq & 15u) || (in.q3_stride & 3u) || (in.w4_stride & 3u))
            return no(why, "k7 down v2/v3: invalid intermediate width or code/weight alignment");
    } else if (!ar.rows || !ar.tile_rows || ar.tile_rows > 88 || (ar.tile_rows & 7u) || (ar.rows & 1u)) {
        return no(why, "k7 down: AllReduce tile_rows must be a multiple of 8 and <= 88, rows even and non-zero");
    }
    if (in.hc != 0ull || in.post != 0ull || in.comb != 0ull) {
        if (!in.hc || !in.post || !in.comb)
            return no(why, "k7 down: the hc_post epilogue needs hc, post and comb together");
        if (in.hc_bytes < 4ull * ar.rows * 4ull)
            return no(why, "k7 down: hc is smaller than fp32 [4][d_model]");
        if (in.post_bytes < 16ull) return no(why, "k7 down: post is smaller than fp32 [4]");
        if (in.comb_bytes < 64ull) return no(why, "k7 down: comb is smaller than fp32 [16]");
    }
    vjds41spec::K7DownArgs a{};
    static_assert(sizeof(a) == vjds41k7v3::kDownKernargBytes);
    a.down_img = in.down_img; a.expert_stride = in.expert_stride; a.sh_down_img = in.sh_down_img;
    a.eaq = in.eaq; a.eas = in.eas; a.easum = in.easum; a.idx = in.idx; a.w = in.w; a.status = in.status;
    a.inter = in.inter; a.q3_stride = in.q3_stride; a.w4_stride = in.w4_stride; a.experts = in.experts;
    a.hc = in.hc; a.post = in.post; a.comb = in.comb;
    static_assert(sizeof(vmar::ArTileDesc) == sizeof(vjds41spec::ArTileDesc), "ArTileDesc ABI twin");
    std::memcpy(&a.ar, &ar, sizeof a.ar);  // byte-identical twins (ops/kernels/vj_ds41_spec_abi.hpp)
    out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
    if (epoch_offset) *epoch_offset = static_cast<uint32_t>(offsetof(vjds41spec::K7DownArgs, ar) + offsetof(vmar::ArTileDesc, epoch));
    if (in.raw_650) {
        if (!in.v2 || ar.rows != 5120 || !ar.partial || (ar.partial & 15u) || in.scratch_bytes < vjds41k7v3::kRawScratch)
            return no(why, "raw down: requires 5120 rows and dedicated aligned tile scratch");
        fin(out, vjds41k7v3::kRawDownSymbol, vjds41k7v3::kRawObject, 512, 3 * cdiv(ar.rows, ar.tile_rows));
    } else if (in.q2) {
        fin(out, "vj_ds41_k7_down_q2", "vj_ds41_k7_q2_moe.hsaco", vjds41k7v3::kThreads, cdiv(ar.rows, ar.tile_rows));
    } else if (in.v3 || in.v2) {
        fin(out, in.v2 ? vjds41k7v3::kDownV2Symbol : vjds41k7v3::kDownSymbol,
            in.v2 ? vjds41k7v3::kV2Object : vjds41k7v3::kObject, vjds41k7v3::kThreads, cdiv(ar.rows, ar.tile_rows));
    } else {
        fin(out, in.ultra ? "vj_ds41_k7_down_ultra" : "vj_ds41_k7_down",
            in.ultra ? "vj_ds41_k7_ultra.hsaco" : "vj_ds41_k7_moe.hsaco", 1024, cdiv(ar.rows, ar.tile_rows));
    }
    return true;
}

bool pack_k7_q2(const K7Q2In& in, vmling::Dispatch* out, std::string* why) {
    if (!in.dim || in.dim > 5120u || (in.dim & 63u))
        return no(why, "k7 q2: dim must be 64..5120 and a multiple of 64 (got " + std::to_string(in.dim) + ")");
    if (!in.inter || (in.inter & 31u))
        return no(why, "k7 q2: inter must be a non-zero multiple of 32 (got " + std::to_string(in.inter) + ")");
    if (!in.experts || !(in.swiglu_limit > 0.0f)) return no(why, "k7 q2: experts and swiglu_limit must be positive");
    if (!in.slots || in.slots > 7u) return no(why, "k7 q2: slots must be 1..7");
    if (in.last_slot_shared && in.slots < 2u) return no(why, "k7 q2: last_slot_shared needs slots >= 2");
    if (!in.gate_img || !in.up_img || !in.expert_stride || !in.xq || !in.idx || !in.eaq || !in.eas || !in.easum)
        return no(why, "k7 q2: an unbound operand");
    if (!in.fuse_q && !in.xs) return no(why, "k7 q2: the routed Sub4 scale operand is unbound");
    const uint32_t nb = in.dim / 32u, nbo = in.inter / 32u;
    const uint64_t q2_row = uint64_t(in.dim) / 32u * 8u + uint64_t(in.dim) / 64u * 4u;
    const uint64_t w4_row = uint64_t(in.dim) / 2u + uint64_t(in.dim) / 32u * 2u;
    if (in.q2_stride < q2_row) return no(why, "k7 q2: q2_stride is smaller than one Q2 row image");
    if (in.fuse_q) {
        if (in.xq_bytes < uint64_t(in.dim) * 4u)
            return no(why, "k7 q2 fused: the fp32 fr input is smaller than [dim] values");
    } else if (in.xq_bytes < uint64_t(in.dim) / 2u || in.xs_bytes < uint64_t(nb) * 8u) {
        return no(why, "k7 q2: the routed Sub4 activation is smaller than [dim/2] codes + [dim/32] float2");
    }
    if (in.eaq_bytes < uint64_t(in.slots) * in.inter || in.eas_bytes < uint64_t(in.slots) * nbo * 4u ||
        in.easum_bytes < uint64_t(in.slots) * nbo * 4u)
        return no(why, "k7 q2: the eaq / eas / easum scratch is smaller than slots");
    const bool need_shared = in.slots > 6u || in.last_slot_shared;
    if (need_shared) {
        if (!in.sh_gate_img || !in.sh_up_img)
            return no(why, "k7 q2: the shared expert slot needs its W4 images");
        if (in.w4_stride < w4_row) return no(why, "k7 q2: w4_stride is smaller than one W4 shared row image");
        if (!in.fuse_q) {
            if (!in.sh_xq || !in.sh_xs || !in.sh_xsum)
                return no(why, "k7 q2: the shared expert slot needs its Q8 activation");
            if (in.sh_xq_bytes < in.dim || in.sh_xs_bytes < uint64_t(nb) * 4u || in.sh_xsum_bytes < uint64_t(nb) * 4u)
                return no(why, "k7 q2: the shared Q8 activation is smaller than [dim] codes + [dim/32] scale / sum");
        }
    }
    vjds41spec::K7Q2Args a{};
    a.gate_img = in.gate_img; a.up_img = in.up_img; a.expert_stride = in.expert_stride;
    a.sh_gate_img = in.sh_gate_img; a.sh_up_img = in.sh_up_img;
    a.xq = in.xq; a.xs = in.xs; a.sh_xq = in.sh_xq; a.sh_xs = in.sh_xs; a.sh_xsum = in.sh_xsum;
    a.idx = in.idx; a.eaq = in.eaq; a.eas = in.eas; a.easum = in.easum; a.status = in.status;
    a.dim = in.dim; a.inter = in.inter; a.q2_stride = in.q2_stride; a.w4_stride = in.w4_stride;
    a.experts = in.experts; a.slots = in.slots;
    a.flags = (in.last_slot_shared ? vjds41spec::kK7Q2SharedLast : 0u) |
              (in.fuse_q ? vjds41spec::kK7Q2FuseQ : 0u);
    a.pad = 0u;
    a.swiglu_limit = in.swiglu_limit; a.pad2 = 0u;
    out->args.assign(reinterpret_cast<const uint8_t*>(&a), reinterpret_cast<const uint8_t*>(&a) + sizeof a);
    fin(out, "vj_ds41_k7_q2", "vj_ds41_k7_q2.hsaco", 512u, in.slots * nbo);
    return true;
}

bool pack_splitkv(const SplitKVIn& in, vmling::Dispatch* out, std::string* why) {
    if (!in.desc) return no(why, "splitkv: an unbound descriptor address (desc)");
    if (!in.heads || in.heads > vjmla_abi::kMaxHeads)
        return no(why, "splitkv: heads must be 1.." + std::to_string(vjmla_abi::kMaxHeads) + " (got " + std::to_string(in.heads) + ")");
    if (!in.wph || in.wph > vjmla_abi::kSplitWph)
        return no(why, "splitkv: wph must be 1.." + std::to_string(vjmla_abi::kSplitWph) + " (got " + std::to_string(in.wph) + ")");
    if (in.flags) return no(why, "splitkv: reserved flags must be 0");
    out->args.clear();
    Args a{&out->args};
    a.put<uint64_t>(in.desc); a.put<uint32_t>(in.wph); a.put<uint32_t>(in.flags); a.put<uint64_t>(in.status);
    fin(out, "vj_mla_splitkv", "vj_mla_splitkv.hsaco", vjmla_abi::kSplitThreads, in.heads * in.wph);
    return true;
}

}  // namespace vegajet::vmds41
