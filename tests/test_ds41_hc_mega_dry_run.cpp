// SPDX-License-Identifier: AGPL-3.0-only
// Metadata-only 40-layer Raw M=1 plan and the actual host packer for every mega boundary.
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_lower_ds41.hpp"
#include "ops/kernels/vj_ds41_hc_mega.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "tests/ds41_plan_fixture.hpp"

#include <algorithm>

namespace {
using namespace vegajet;
using namespace vegajet::vmplan;
namespace mg = vjhcmega;
using namespace ds41_plan_test;

vmds41::HcBoundaryIn pack_input(const Launch& l, uint32_t me) {
    vmds41::HcBoundaryIn in;
    // Distinct, aligned mock VAs; nothing is allocated, uploaded or submitted.
    uint64_t addr = 0x10000;
    const auto next = [&] { addr += 0x400000; return addr; };
    in.partial = next(); in.rx = next(); in.flag = next();
    for (uint32_t r = 0; r < 3; ++r) { in.peer_rx[r] = next(); in.peer_flag[r] = next(); }
    in.ar_post = next(); in.ar_comb = next(); in.hc = next(); in.hc_fn = next(); in.hc_scale = next();
    in.hc_base = next(); in.pre_in = next(); in.norm_w = next(); in.pre_out = next(); in.post_out = next();
    in.comb_out = next(); in.y = next(); in.status = next(); in.scratch = next();
    in.scratch_bytes = mg::kScratchBytes;
    in.dim = static_cast<uint32_t>(l.attrs.at("dim"));
    in.tile_rows = static_cast<uint32_t>(l.attrs.at("tile_rows"));
    in.iters = static_cast<uint32_t>(l.attrs.at("hc_iters"));
    in.hc_eps = static_cast<float>(l.attrs.at("hc_eps"));
    in.norm_eps = static_cast<float>(l.attrs.at("norm_eps"));
    in.epoch = static_cast<uint32_t>(l.layer + 1);
    in.partial_bytes = in.y_bytes = 4ull * in.dim;
    in.hc_bytes = 4u * in.partial_bytes;
    in.ar_post_bytes = in.pre_in_bytes = in.pre_out_bytes = in.post_out_bytes = 16;
    in.ar_comb_bytes = in.comb_out_bytes = 64;
    in.flags = vmds41::kHcPreOutF32; in.nranks = 3; in.me = me;
    in.mega = l.attrs.count("hc_mega") != 0u;
    return in;
}
}  // namespace

int main() {
    const auto get = +[](const char* key) -> const char* {
        return std::strcmp(key, "VJ_DS41_HC_MEGA") == 0 ? std::getenv("VJ_DS41_HC_MEGA") : nullptr;
    };
    ::unsetenv("VJ_DS41_HC_MEGA");
    VJ_CHECK(!ds41_toggles_from_env(get).hc_mega);
    for (const char* val : {"0", "false", "no", ""}) {
        ::setenv("VJ_DS41_HC_MEGA", val, 1);
        VJ_CHECK(!ds41_toggles_from_env(get).hc_mega);
    }
    auto s = fixture();
    const auto separate = lower_ds41(s, recipe, 3);
    audit(s, separate);
    s.toggles.fuse_boundary = true;
    const auto fused = lower_ds41(s, recipe, 3);
    audit(s, fused);
    s.toggles.fuse_boundary = false;
    ::setenv("VJ_DS41_HC_MEGA", "1", 1);
    s.toggles.hc_mega = ds41_toggles_from_env(get).hc_mega;
    const auto mega = lower_ds41(s, recipe, 3);
    audit(s, mega);
    VJ_CHECK(mega.launches.size() + 40 == separate.launches.size());
    VJ_CHECK(mega.launches.size() == fused.launches.size());
    VJ_CHECK(count(mega, vmds41::kTagHcBoundaryFused) == 40);
    VJ_CHECK(count(separate, vmds41::kTagRmsQuantPair) == 40 && count(mega, vmds41::kTagRmsQuantPair) == 40);
    VJ_CHECK(count(separate, vmds41::kTagTrunkGemvDual) == 40 && count(mega, vmds41::kTagTrunkGemvDual) == 40);
    size_t descriptors = 0;
    for (size_t i = 0; i < mega.launches.size(); ++i) {
        const Launch& l = mega.launches[i];
        const Launch& f = fused.launches[i];
        VJ_CHECK(l.tag == f.tag && l.kernel == f.kernel && l.ops == f.ops && l.io == f.io && l.roles == f.roles);
        if (l.tag != vmds41::kTagHcBoundaryFused) continue;
        VJ_CHECK(l.attrs.at("hc_mega") == 1.0 && !f.attrs.count("hc_mega"));
        for (uint32_t me = 0; me < 3; ++me) {
            vmling::Dispatch dx, dr;
            uint32_t ep = 0, ep_ref = 0;
            const auto in = pack_input(l, me);
            VJ_CHECK(vmds41::pack_hc_boundary_fused(in, &dx, &ep, nullptr));
            VJ_CHECK(vmds41::pack_hc_boundary_fused(pack_input(f, me), &dr, &ep_ref, nullptr));
            VJ_CHECK(dx.symbol == "vj_ds41_hc_boundary_mega" && dx.object == "vj_ds41_hc_boundary_mega.hsaco");
            VJ_CHECK(dx.wg_x == mg::kThreads && dx.grid_x == mg::kThreads * mg::kBlocks && dx.grid_y == 1 && dx.grid_z == 1);
            VJ_CHECK(dx.kernarg_bytes == sizeof(vjds41spec::HcBoundaryArgs) && ep == 236 && ep == ep_ref && dx.args == dr.args);
            auto bad = in;
            --bad.scratch_bytes;
            VJ_CHECK(!vmds41::pack_hc_boundary_fused(bad, &dx, nullptr, nullptr));
            bad = in; bad.iters = 19;
            VJ_CHECK(!vmds41::pack_hc_boundary_fused(bad, &dx, nullptr, nullptr));
            ++descriptors;
        }
    }
    VJ_CHECK(descriptors == 120);
    // Fast prefill now schedules Mega boundaries as ordered M=1 collectives.
    s.toggles.fast_prefill = true;
    const auto prefill = lower_ds41(s, recipe, 3);
    audit(s, prefill);
    VJ_CHECK(prefill.fast_prefill && count(prefill, vmds41::kTagHcBoundaryFused) == 40);
    for (const auto& l : prefill.launches)
        if (l.tag == vmds41::kTagHcBoundaryFused) VJ_CHECK(l.attrs.at("hc_mega") == 1.0);
    std::printf("Raw M=1 dry run: separate %zu, baseline boundary %zu, Mega %zu; %zu Mega descriptors, 0 bad\n",
                separate.launches.size(), fused.launches.size(), mega.launches.size(), descriptors);
}
