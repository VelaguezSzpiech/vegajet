// SPDX-License-Identifier: AGPL-3.0-only
// One K unit per native image (quant::native_k_unit) drives the TP K partition, the upload slice check and the
// sub4 repack group: uneven bandwidth-weighted FF splits land on whole units, FF companions (gate / up rows) match
// the down projection's K columns, empty or misaligned K slices are refused, and every rank's sub4 slice image is
// byte-identical (codes and scale / zero words) to the same columns of the unsplit image.
#include "models/model_blueprints.hpp"
#include "core/quant_repacker.hpp"
#include "core/vm_split_policy.hpp"
#include "core/vm_weight_upload.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
using vegajet::shard::Range;
namespace q = vegajet::quant;
namespace vs = vegajet::vmsplit;
namespace ve = vegajet::vmengine;
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}
std::string str(const std::vector<Range>& r) {
    std::string s;
    for (const auto& x : r) s += (s.empty() ? "" : " ") + std::to_string(x.begin) + "-" + std::to_string(x.end);
    return s;
}
// contiguous, nonempty, covering [0, n), every boundary a multiple of unit
bool partition_ok(const std::vector<Range>& r, uint64_t n, uint64_t unit) {
    uint64_t at = 0;
    for (const auto& x : r) {
        if (x.begin != at || x.end <= x.begin || x.begin % unit || x.end % unit) return false;
        at = x.end;
    }
    return at == n;
}
// image planes: [0] codes (+ guard words), [1] one scale | zero word per group
std::vector<uint32_t> plane(const ve::TensorImage& img, size_t p) {
    const size_t b0 = img.plane_off.at(p), b1 = p + 1 < img.plane_off.size() ? img.plane_off[p + 1] : img.bytes.size();
    std::vector<uint32_t> w((b1 - b0) / 4);
    std::memcpy(w.data(), img.bytes.data() + b0, w.size() * 4);
    return w;
}
}  // namespace

int main() {
    const auto f32 = static_cast<uint32_t>(q::DiskQuantType::F32);
    // --- the unit is a property of (native format, disk type), never of a slice's geometry ---
    check(q::native_k_unit(q::NativeFormat::VJ_Q2_DOT8, q::DiskQuantType::IQ2_XXS) == q::kSub4Group &&
              q::native_k_unit(q::NativeFormat::VJ_Q3_DOT8, q::DiskQuantType::F32) == q::kSub4Group,
          "sub4 tiers: the sub4 group, whatever the source");
    check(q::native_k_unit(q::NativeFormat::VJ_Q8_DP4A, q::DiskQuantType::Q6_K) == 32 &&
              q::native_k_unit(q::NativeFormat::VJ_Q4_DOT8, q::DiskQuantType::IQ2_XXS) == 32,
          "32-block targets keep 32 (their partitions are unchanged)");
    check(q::native_k_unit(q::NativeFormat::VJ_IQ_PACKED, q::DiskQuantType::IQ2_XXS) == 256,
          "IQ-packed streams whole disk blocks: IQ2_XXS 256");
    check(q::sub4_group_for(8, 1536) == q::kSub4Group && q::sub4_group_for(8, 1504) == 0,
          "sub4_group_for derives from the same group constant");

    // --- uneven bandwidth-weighted FF split (34.6 / 30.7 / 34.7 %) of K = 1536 on a 64-column unit ---
    vegajet::blueprint::Description d;
    d.dims.n_q_heads = 24;
    d.dims.n_kv_heads = 2;
    d.dims.head_dim = 256;
    d.mixer.assign(4, vegajet::blueprint::Mixer::Gdn);
    d.mixer[3] = vegajet::blueprint::Mixer::Gqa;
    vs::Context c;
    c.dims = &d.dims;
    c.desc = &d;
    c.tp = 3;
    c.weights = {0.346, 0.307, 0.347};
    c.ff_unit = q::native_k_unit(q::NativeFormat::VJ_Q2_DOT8, q::DiskQuantType::IQ2_XXS);
    const auto ff = vs::ff_ranges(c, 1536);
    check(partition_ok(ff, 1536, 64), "ff_ranges on the sub4 unit: " + str(ff));
    vs::Context c32 = c;
    c32.ff_unit = 32;
    const auto ff32 = vs::ff_ranges(c32, 1536);
    check(!partition_ok(ff32, 1536, 64), "the old 32-column unit cuts inside a sub4 group: " + str(ff32));

    // --- FF companions: gate / up rows equal the down projection's K columns; the split rule tags the family ---
    const auto up = vs::split_for(c, "blk.0.ffn_up_exps.weight", 1536, 3072, false);
    const auto gate = vs::split_for(c, "blk.0.ffn_gate_exps.weight", 1536, 3072, false);
    const auto dn = vs::split_for(c, "blk.0.ffn_down_exps.weight", 3072, 1536, false);
    check(up.mode == vs::Mode::Rows && gate.mode == vs::Mode::Rows && dn.mode == vs::Mode::Cols &&
              str(up.ranges) == str(dn.ranges) && str(gate.ranges) == str(dn.ranges),
          "gate / up FF rows == down K columns: " + str(dn.ranges));
    check(dn.k_family == vs::KFamily::Ff && up.k_family == vs::KFamily::None, "down is tagged as the FF K family");
    vs::Context ch = c;
    ch.ff_unit = 32;
    ch.attn_out_block = 256;
    const auto so = vs::split_for(ch, "blk.3.attn_output.weight", 2560, 24 * 256, false);
    check(so.mode == vs::Mode::Cols && so.k_family == vs::KFamily::Head, "attn_output is tagged as the head K family");
    ch.attn_out_block = 4096;  // misaligned heads fall back to a row cut: no K family left behind
    const auto sg = vs::split_for(ch, "blk.3.attn_output.weight", 2560, 24 * 256, false);
    check(sg.mode != vs::Mode::Cols && sg.k_family == vs::KFamily::None, "a fallback row cut clears the K family");

    // --- fail closed: empty, out-of-range and unit-misaligned K slices ---
    const auto q2 = q::NativeFormat::VJ_Q2_DOT8;
    std::string why;
    bool ok = ve::k_slice_ok(q2, f32, 1536, 512, 512, &why);
    check(!ok, "zero-width K slice refused: " + why);
    check(!ve::k_slice_ok(q2, f32, 1536, 0, 0, nullptr), "[0, 0) is never a K slice");
    ok = ve::k_slice_ok(q2, f32, 1536, 1024, 1600, &why);
    check(!ok, "out-of-row K slice refused: " + why);
    ok = ve::k_slice_ok(q2, f32, 1536, 512, 992, &why);
    check(!ok, "32-aligned but sub4-misaligned slice refused: " + why);
    check(ve::k_slice_ok(q::NativeFormat::VJ_Q8_DP4A, f32, 1536, 512, 992, nullptr), "the same cut is legal for Q8");
    vs::Context tiny = c;
    const auto narrow = vs::ff_ranges(tiny, 128);  // 2 units for 3 ranks: some rank must get nothing
    bool refused = false;
    for (const auto& r : narrow) refused = refused || !ve::k_slice_ok(q2, f32, 128, r.begin, r.end, nullptr);
    check(refused, "a planner range that leaves a rank empty is refused: " + str(narrow));

    // --- byte-identical split-vs-unsplit sub4 images, on the measured shares and on a strongly uneven split ---
    vs::Context skew = c;
    skew.weights = {0.5, 0.2, 0.3};
    const auto ffu = vs::ff_ranges(skew, 1536);
    check(partition_ok(ffu, 1536, 64) && ffu[0].size() != ffu[1].size() && ffu[1].size() != ffu[2].size(),
          "uneven 50 / 20 / 30 % split on the sub4 unit: " + str(ffu));
    const uint64_t rows = 48, cols = 1536;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 0.05f);
    std::vector<float> w(rows * cols);
    for (auto& v : w) v = nd(rng);
    for (const auto fmt : {q::NativeFormat::VJ_Q2_DOT8, q::NativeFormat::VJ_Q3_DOT8}) {
        ve::TensorImage whole;
        check(ve::device_image(fmt, f32, reinterpret_cast<const uint8_t*>(w.data()), rows, cols, true, &whole, &why),
              std::string(q::native_format_name(fmt)) + " whole-row image");
        const auto wq = plane(whole, 0), wd = plane(whole, 1);
        const uint32_t bits = q::sub4_bits(fmt), g = q::kSub4Group;
        bool same = true;
        std::vector<Range> cuts = ff;
        cuts.insert(cuts.end(), ffu.begin(), ffu.end());
        for (const auto& r : cuts) {
            const uint64_t n = r.size();
            std::vector<float> s(rows * n);
            for (uint64_t i = 0; i < rows; ++i) std::memcpy(&s[i * n], &w[i * cols + r.begin], n * 4);
            ve::TensorImage part;
            same = same && ve::k_slice_ok(fmt, f32, cols, r.begin, r.end, nullptr) &&
                   ve::device_image(fmt, f32, reinterpret_cast<const uint8_t*>(s.data()), rows, n, true, &part, &why);
            if (!same) break;
            const auto pq = plane(part, 0), pd = plane(part, 1);
            for (uint64_t i = 0; i < rows && same; ++i) {
                same = std::memcmp(&pq[i * n / 32 * bits], &wq[(i * cols + r.begin) / 32 * bits], n / 32 * bits * 4) == 0 &&
                       std::memcmp(&pd[i * n / g], &wd[(i * cols + r.begin) / g], n / g * 4) == 0;
            }
        }
        check(same, std::string(q::native_format_name(fmt)) + " rank slices " + str(ff) + " and " + str(ffu) +
                        ": codes and scale / zero words byte-identical to the unsplit image");
    }
    // --- unchanged whole-row contract: a row that is not whole sub4 groups was refused before (sub4_group_for gave
    // 0) and is still refused (the repack checks cols against the same unit); 64-aligned rows pack as before ---
    {
        std::vector<float> odd(4 * 1504, 0.01f);
        ve::TensorImage img;
        why.clear();
        const bool packed = ve::device_image(q2, f32, reinterpret_cast<const uint8_t*>(odd.data()), 4, 1504, true, &img, &why);
        check(!packed && q::sub4_group_for(4, 1504) == 0, "a 1504-column whole row stays unpackable as sub4: " + why);
        // the exact pre-change call: repack with sub4_group_for(rows, cols)
        const auto ref = q::repack_to_vj_sub4(q::DiskQuantType::F32, reinterpret_cast<const uint8_t*>(w.data()),
                                              uint32_t(rows), uint32_t(cols), q2, q::sub4_group_for(rows, cols));
        ve::TensorImage now;
        check(ve::device_image(q2, f32, reinterpret_cast<const uint8_t*>(w.data()), rows, cols, true, &now, &why) &&
                  plane(now, 0) == ref.qs && plane(now, 1) == ref.dm,
              "a whole 1536-column row packs byte-identically to the pre-change group selection");
    }
    std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
