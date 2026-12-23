// SPDX-License-Identifier: AGPL-3.0-only
// RMSNorm gamma absorption: the tiled bit-copy veto (rmsnorm_absorb::tiled_bitcopy_fold_vetoed).
//
// A gamma shorter than the projection's K (a per-head norm weight repeated over every head) folded into a bit-copy
// source image (Q8_0 -> VJ_Q8_DP4A, Q4_0 -> VJ_Q4_DOT8, ...) can only be carried by decode -> scale -> requantise: a
// second quantisation the unabsorbed path never performs. The veto refuses exactly that case and leaves every other
// fold to the remaining checks (full-width gammas, sources requantised on load anyway). It is a compatibility veto,
// not an exactness proof for the folds it allows. The byte controls show the vetoed fold is really lossy, and that the
// comparison can see equality, so the rule is not vacuous.
#include "core/rmsnorm_absorb.hpp"
#include "core/vm_weight_upload.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace vegajet;
using quant::DiskQuantType;
using quant::NativeFormat;

int g_fail = 0;

void check(bool ok, const char* what, const std::string& detail = std::string()) {
    std::printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", what, detail.empty() ? "" : " -- ", detail.c_str());
    if (!ok) ++g_fail;
}

bool keeps(NativeFormat f, DiskQuantType d, uint64_t glen, uint64_t k) {
    return !rmsnorm_absorb::tiled_bitcopy_fold_vetoed(f, d, glen, k);
}

// One Q8_0 row of `blocks` blocks: fp16 scale 1/16 (0x2C00), codes from a fixed pattern capped at `max_code`.
std::vector<uint8_t> q8_0_row(uint32_t blocks, int max_code) {
    std::vector<uint8_t> d(blocks * 34u);
    for (uint32_t b = 0; b < blocks; ++b) {
        d[b * 34] = 0x00;
        d[b * 34 + 1] = 0x2C;
        for (uint32_t j = 0; j < 32; ++j) {
            int v = int((b * 32 + j) * 37u % 201u) - 100;
            if (j == 5) v = max_code;
            if (v > max_code) v = max_code;
            if (v < -max_code) v = -max_code;
            d[b * 34 + 2 + j] = static_cast<uint8_t>(int8_t(v));
        }
    }
    return d;
}

std::vector<uint8_t> q8_0_bit_copy(const std::vector<uint8_t>& disk, uint32_t blocks) {
    std::vector<uint8_t> qs, ds;
    for (uint32_t b = 0; b < blocks; ++b) {
        ds.push_back(disk[b * 34]);
        ds.push_back(disk[b * 34 + 1]);
        qs.insert(qs.end(), disk.begin() + b * 34 + 2, disk.begin() + b * 34 + 34);
    }
    qs.insert(qs.end(), ds.begin(), ds.end());
    return qs;
}

bool image(const std::vector<uint8_t>& disk, uint32_t cols, const float* gamma, uint64_t glen, std::vector<uint8_t>* out) {
    vmengine::TensorImage img;
    std::string why;
    const bool ok = vmengine::device_image(NativeFormat::VJ_Q8_DP4A, uint32_t(DiskQuantType::Q8_0), disk.data(), 1, cols,
                                           true, &img, &why, gamma, glen, 0);
    if (!ok) std::printf("     device_image: %s\n", why.c_str());
    *out = img.bytes;
    return ok;
}

}  // namespace

int main() {
    // Refused: a tiled gamma (32 per head, K = 128) into bit-copy sources.
    check(!keeps(NativeFormat::VJ_Q8_DP4A, DiskQuantType::Q8_0, 32, 128), "tiled gamma into Q8_0 -> VJ_Q8_DP4A refuses the fold");
    check(!keeps(NativeFormat::VJ_Q4_DOT8, DiskQuantType::Q4_0, 32, 128), "tiled gamma into Q4_0 -> VJ_Q4_DOT8 refuses the fold");
    // Near misses that must keep the existing fold.
    check(keeps(NativeFormat::VJ_Q8_DP4A, DiskQuantType::Q8_0, 128, 128), "full-width gamma into Q8_0 is not vetoed here");
    check(keeps(NativeFormat::VJ_Q8_DP4A, DiskQuantType::Q8_0, 4096, 128),
          "gamma longer than K is not this veto's case (the extent contract refuses it)");
    check(keeps(NativeFormat::VJ_Q8_DP4A, DiskQuantType::Q6_K, 32, 128), "tiled gamma into Q6_K (requantised anyway) keeps the fold");
    check(keeps(NativeFormat::VJ_Q8_DP4A, DiskQuantType::F16, 32, 128), "tiled gamma into F16 keeps the fold");
    check(keeps(NativeFormat::VJ_Q8_DP4A, DiskQuantType::F32, 32, 128), "tiled gamma into F32 keeps the fold");
    check(keeps(NativeFormat::VJ_Q4_DOT8, DiskQuantType::Q4_K, 32, 128), "tiled gamma into Q4_K keeps the fold");
    // Invalid extents never fold.
    check(!keeps(NativeFormat::VJ_Q8_DP4A, DiskQuantType::F16, 0, 128), "empty gamma refuses the fold");
    check(!keeps(NativeFormat::VJ_Q8_DP4A, DiskQuantType::F16, 32, 0), "empty K refuses the fold");
    // The extent contract, on global extents: full-width norms need gamma_len == K, per-head norms gamma_len == the
    // declared head width with K a whole number of heads; HcNorm (descriptor always binds gamma) never folds.
    using rmsnorm_absorb::GammaLayout;
    using rmsnorm_absorb::gamma_extent_ok;
    check(gamma_extent_ok(GammaLayout::Full, 128, 0, 128), "full layout: gamma_len == K folds");
    check(!gamma_extent_ok(GammaLayout::Full, 64, 0, 128), "full layout: shorter gamma is malformed");
    check(!gamma_extent_ok(GammaLayout::Full, 4096, 0, 128), "full layout: longer gamma is malformed");
    check(gamma_extent_ok(GammaLayout::PerHead, 32, 32, 128), "per-head layout: one head's gamma over 4 heads folds");
    check(!gamma_extent_ok(GammaLayout::PerHead, 128, 32, 128), "per-head layout: a full per-head-distinct gamma is malformed");
    check(!gamma_extent_ok(GammaLayout::PerHead, 32, 32, 112), "per-head layout: K not a whole number of heads");
    check(!gamma_extent_ok(GammaLayout::PerHead, 32, 0, 128), "per-head layout: undeclared head width");
    check(!gamma_extent_ok(GammaLayout::None, 128, 0, 128), "no declared layout never folds");
    check(rmsnorm_absorb::gamma_layout(vegajet::vm::HcNorm) == GammaLayout::None &&
              rmsnorm_absorb::gamma_layout(vegajet::vm::RmsF32) == GammaLayout::Full &&
              rmsnorm_absorb::gamma_layout(vegajet::vm::ArResRmsQ8) == GammaLayout::Full &&
              rmsnorm_absorb::gamma_layout(vegajet::vm::GatedNorm) == GammaLayout::PerHead,
          "opcode -> declared gamma layout");
    // The tiled rule agrees with the routing table's lossless flag for every routed disk type.
    for (DiskQuantType t : {DiskQuantType::F32, DiskQuantType::F16, DiskQuantType::BF16, DiskQuantType::Q8_0,
                            DiskQuantType::Q4_0, DiskQuantType::Q6_K, DiskQuantType::Q4_K, DiskQuantType::Q2_0})
        for (NativeFormat f : {NativeFormat::VJ_Q8_DP4A, NativeFormat::VJ_Q4_DOT8})
            if (keeps(f, t, 32, 128) == quant::native_represents_losslessly(f, t)) {
                check(false, "tiled bit-copy veto contradicts native_represents_losslessly");
                break;
            }

    constexpr uint32_t kBlocks = 4, kCols = kBlocks * 32;
    std::vector<float> tiled(32);
    for (uint32_t i = 0; i < 32; ++i) tiled[i] = 0.75f + 0.015625f * float(i);  // 0.75 .. 1.234, repeating per head
    const std::vector<float> ones(32, 1.0f);
    std::vector<uint8_t> got;
    const std::vector<uint8_t> d100 = q8_0_row(kBlocks, 100), d127 = q8_0_row(kBlocks, 127);
    check(image(d100, kCols, nullptr, 0, &got) && got == q8_0_bit_copy(d100, kBlocks),
          "baseline: unabsorbed Q8_0 -> VJ_Q8_DP4A image is a bit copy of the disk blocks");
    check(image(d127, kCols, tiled.data(), tiled.size(), &got) && got != q8_0_bit_copy(d127, kBlocks),
          "negative control: folding a tiled gamma requantises the Q8_0 blocks (lossy fold)");
    check(image(d127, kCols, ones.data(), ones.size(), &got) && got == q8_0_bit_copy(d127, kBlocks),
          "positive control: a tiled gamma == 1 fold over 127-coded blocks is the identity (comparison sees equality)");

    // Representability of the folded image itself: a finite Q8_0 block at the largest finite FP16 scale (0x7bff) and
    // a finite, plausible gamma of 2 would need an FP16 scale of Inf. device_image refuses it with the marker the
    // engine rolls the whole gamma back on; the unfolded image and a gamma-1 fold of the same block stay exact.
    {
        std::vector<uint8_t> top(34, 127);
        top[0] = 0xff;
        top[1] = 0x7b;
        const std::vector<float> two(32, 2.0f), half(32, 0.5f);
        vmengine::TensorImage img;
        std::string why;
        check(rmsnorm_absorb::gamma_is_absorbable(two.data(), two.size()), "gamma 2 passes the plausibility bound");
        const bool ok = vmengine::device_image(NativeFormat::VJ_Q8_DP4A, uint32_t(DiskQuantType::Q8_0), top.data(), 1, 32,
                                               true, &img, &why, two.data(), two.size(), 0);
        check(!ok && rmsnorm_absorb::is_fold_not_representable(why),
              "an FP16-overflowing folded scale is refused as not representable", why);
        check(image(top, 32, nullptr, 0, &got) && got == q8_0_bit_copy(top, 1), "the same block unfolded is a bit copy");
        check(image(top, 32, half.data(), half.size(), &got) && got.size() == 34 && (got[33] & 0x7c) != 0x7c,
              "a shrinking gamma fold of the same block stays finite");
        // same refusal through the 4-bit and affine native formats
        const bool q4 = vmengine::device_image(NativeFormat::VJ_Q4_DOT8, uint32_t(DiskQuantType::Q8_0), top.data(), 1, 32,
                                               true, &img, &why, two.data(), two.size(), 0);
        check(!q4 && rmsnorm_absorb::is_fold_not_representable(why), "VJ_Q4_DOT8 folded overflow is refused", why);
        std::string other;
        const bool bad_geom = vmengine::device_image(NativeFormat::VJ_Q8_DP4A, uint32_t(DiskQuantType::Q8_0), top.data(), 1,
                                                     33, true, &img, &other, two.data(), two.size(), 0);
        check(!bad_geom && !rmsnorm_absorb::is_fold_not_representable(other),
              "other image failures do not carry the representability marker", other);
    }

    if (g_fail) {
        std::printf("test_rmsnorm_absorb_tiled: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_rmsnorm_absorb_tiled: all checks passed\n");
    return 0;
}
