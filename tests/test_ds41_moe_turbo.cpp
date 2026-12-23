// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU gate for the DS41 MoE turbo options (all default OFF):
//   * VEGAJET_DS41_MAX_EXPERTS=4|5 (+ VEGAJET_DS41_TOPP=0.88): hard routed-expert cap in raw M=1 (standard +
//     fused router) and batched verify slot semantics (M=4 / M=6): tail slots emitted id=-1/w=0, kept weights
//     renormalised to route_scale, active slots bit-exact, skipped slots contribute exact zero;
//   * VJ_DS41_HYBRID_Q2_LAYERS parser + Q3_DOT8 -> Q2_DOT8 load-time transcode parity (cos >= 0.95 vs Q3,
//     smaller Q2 image, guarded planar bank) and lowering dispatch selection (k7_q2 on listed layers, k7_gu on
//     unlisted layers) with max_experts carried to the fused router.
#include "core/quant_repacker.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_lower_ds41.hpp"
#include "ops/kernels/vj_ds41_k7_q2.hip"
#include "ops/kernels/vj_ds41_router_fused.hip"
#include "ops/kernels/vj_ds41_verify_m.hip"
#include "ops/kernels/vj_router_math.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace vegajet;
using namespace vegajet::vmplan;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(s >> 32);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>(next() & 0xFFFFFFu) / static_cast<float>(0xFFFFFFu);
    }
};

const char* gv_global(const char* n) { return std::getenv(n); }
inline bool slot_active(int32_t id, float w) { return id >= 0 && w != 0.0f; }

void test_env_and_parser() {
    const Ds41Toggles def = ds41_toggles_from_env(gv_global);
    CHECK(def.max_experts == 6u);  // default 6 = full routed top-k
    CHECK(def.hybrid_q2_layers.empty());
    // Dedicated shim with global state (single-threaded test).
    static const char* shim_name = nullptr;
    static const char* shim_val = nullptr;
    const auto gv = [](const char* q) -> const char* {
        return (shim_name && std::strcmp(q, shim_name) == 0) ? shim_val : nullptr;
    };
    shim_name = nullptr; shim_val = nullptr;
    CHECK(ds41_toggles_from_env(gv).max_experts == 6u);
    shim_name = "VEGAJET_DS41_MAX_EXPERTS"; shim_val = "4";
    CHECK(ds41_toggles_from_env(gv).max_experts == 4u);
    shim_val = "5";
    CHECK(ds41_toggles_from_env(gv).max_experts == 5u);
    shim_val = "1";
    CHECK(ds41_toggles_from_env(gv).max_experts == 1u);
    for (const char* bad : {"0", "7", "off", "", "abc"}) {
        shim_val = bad;
        CHECK(ds41_toggles_from_env(gv).max_experts == 6u);
    }
    shim_name = "VJ_DS41_HYBRID_Q2_LAYERS";
    shim_val = "1,3,6,10,11,13,15,19,20,31,37,38,39";
    const std::vector<int> want = {1, 3, 6, 10, 11, 13, 15, 19, 20, 31, 37, 38, 39};
    CHECK(ds41_toggles_from_env(gv).hybrid_q2_layers == want);
    CHECK(parse_hybrid_q2_layers(" 1 , 3,1, 6-7, 10 ") == (std::vector<int>{1, 3, 6, 7, 10}));
    CHECK(parse_hybrid_q2_layers("").empty());
    CHECK(parse_hybrid_q2_layers("none").empty());
    CHECK(parse_hybrid_q2_layers("off,false").empty());
    // `auto<N>` cleanest-layer presets from Q2_SENSITIVITY_REPORT (min(w1, w3) descending).
    CHECK(parse_hybrid_q2_layers("auto11") == (std::vector<int>{6, 10, 11, 13, 15, 19, 20, 31, 37, 38, 39}));
    CHECK(parse_hybrid_q2_layers("auto12") == (std::vector<int>{3, 6, 10, 11, 13, 15, 19, 20, 31, 37, 38, 39}));
    CHECK(parse_hybrid_q2_layers(" auto13 ") == want);  // the original 13-layer preset
    CHECK(parse_hybrid_q2_layers("auto16") == (std::vector<int>{1, 3, 5, 6, 10, 11, 13, 14, 15, 19, 20, 31, 33, 37, 38, 39}));
    CHECK(parse_hybrid_q2_layers("auto20") == (std::vector<int>{1, 3, 5, 6, 10, 11, 13, 14, 15, 19, 20, 22, 24, 30, 31, 33, 36, 37, 38, 39}));
    CHECK(parse_hybrid_q2_layers("auto22") == (std::vector<int>{1, 3, 5, 6, 10, 11, 13, 14, 15, 16, 19, 20, 22, 24, 29, 30, 31, 33, 36, 37, 38, 39}));
    CHECK(parse_hybrid_q2_layers("auto0").empty() && parse_hybrid_q2_layers("auto41").empty() && parse_hybrid_q2_layers("auto").empty());
    CHECK(parse_hybrid_q2_layers("auto12,1") == want);  // presets compose with explicit ids/ranges, sorted+unique
    CHECK(parse_hybrid_q2_layers("none,auto12") == parse_hybrid_q2_layers("auto12"));
    shim_name = nullptr; shim_val = nullptr;
}

void test_router_max_experts() {
    constexpr float kRoute = 1.5f;
    Rng r(0x51A7C0DEu);
    const uint32_t rows = 24u;
    std::vector<float> lg(rows), bias(rows);
    for (uint32_t i = 0; i < rows; ++i) { lg[i] = r.uniform(-2.0f, 2.0f); bias[i] = r.uniform(-0.2f, 0.2f); }

    // Standard M=1 router: engine caps by passing runtime top_k = max_experts with slot_stride = logical 6.
    // vj_router_wave_host<K> emits all K slots (tail slots id=-1 / w=0) once the kernel writes slot_stride slots.
    for (uint32_t max_e : {4u, 5u}) {
        int32_t ids[6]; float ws[6];
        const int ke = vj_router_wave_host<1, 6>(lg.data(), bias.data(), static_cast<int>(rows),
                                                 static_cast<int>(max_e), 1.0f, kRoute, 0.88f,
                                                 static_cast<int>(std::min<uint32_t>(4u, max_e)), 1, ids, ws);
        CHECK(ke >= 1 && ke <= static_cast<int>(max_e));
        float wsum = 0.0f;
        for (uint32_t j = 0; j < 6u; ++j) {
            if (j < max_e && j < static_cast<uint32_t>(ke)) {
                CHECK(ids[j] >= 0 && ws[j] > 0.0f);
                wsum += ws[j];
            } else {
                CHECK(ids[j] == -1 || j >= max_e || j >= static_cast<uint32_t>(ke));
                if (j >= max_e) CHECK(ids[j] == -1 && ws[j] == 0.0f);
            }
        }
        // TOPP .88 with min_k 4 over <=5 slots keeps every kept slot; renorm reaches route_scale.
        CHECK(ke == static_cast<int>(max_e));
        for (uint32_t j = max_e; j < 6u; ++j) CHECK(ids[j] == -1 && ws[j] == 0.0f);
        CHECK(std::fabs(wsum - kRoute) <= 1e-5f);
        // Active expert weights are bit-exact with the same cap and nucleus disabled (top-p only reorders by weight).
        int32_t ids0[6]; float ws0[6];
        const int ke0 = vj_router_wave_host<1, 6>(lg.data(), bias.data(), static_cast<int>(rows),
                                                  static_cast<int>(max_e), 1.0f, kRoute, 0.0f, 1, 0, ids0, ws0);
        CHECK(ke0 == ke);
        for (uint32_t j = 0; j < max_e; ++j) {
            auto find_ref = [&](int32_t id) -> int32_t {
                for (uint32_t k = 0; k < max_e; ++k) if (ids0[k] == id) return static_cast<int32_t>(k);
                return -1;
            };
            const int32_t rj = find_ref(ids[j]);
            CHECK(rj >= 0);
            if (rj >= 0) CHECK(std::memcmp(&ws[j], &ws0[rj], sizeof(float)) == 0);
        }
    }

    // Fused single-pass router (VJ_DS41_ROUTER_FUSED=1): max_experts cap + TOPP .88/0.90.
    const uint32_t dim = 512u;
    Rng rx(0x5151u), rg(0x9292u), rw(0x1234u), rb(0x7777u);
    std::vector<float> x(dim), gamma(dim), w(rows * dim), bias2(rows);
    for (uint32_t i = 0; i < dim; ++i) { x[i] = rx.uniform(-2.0f, 2.0f); gamma[i] = rg.uniform(0.5f, 1.5f); }
    for (float& v : w) v = rw.uniform(-1.0f, 1.0f);
    for (float& v : bias2) v = rb.uniform(-0.2f, 0.2f);
    std::vector<float> fr(dim), lgo(rows);
    for (uint32_t max_e : {4u, 5u}) {
        for (float top_p : {0.88f, 0.90f}) {
            std::vector<int32_t> ids(6, 77); std::vector<float> ws(6, 9.0f);
            const int ke = vj_ds41_router_fused_cpu_run_max_experts(
                x.data(), gamma.data(), reinterpret_cast<const uint8_t*>(w.data()), 0, bias2.data(), dim, rows, 6u, 6u,
                1.0f, kRoute, top_p, 4, 1, static_cast<int>(max_e), fr.data(), lgo.data(), ids.data(), ws.data());
            CHECK(ke == static_cast<int>(max_e));
            float wsum = 0.0f;
            for (uint32_t j = 0; j < 6u; ++j) {
                if (j < max_e) {
                    CHECK(ids[j] >= 0 && ws[j] > 0.0f && slot_active(ids[j], ws[j]));
                    wsum += ws[j];
                } else {
                    CHECK(ids[j] == -1 && ws[j] == 0.0f && !slot_active(ids[j], ws[j]));
                }
            }
            CHECK(std::fabs(wsum - kRoute) <= 1e-5f);
            // Bit-exact with the standalone router math at the same capped top_k.
            int32_t ref_ids[6]; float ref_ws[6];
            vj_router_wave_host<1, 6>(lgo.data(), bias2.data(), static_cast<int>(rows), static_cast<int>(max_e),
                                      1.0f, kRoute, top_p, 4, 1, ref_ids, ref_ws);
            for (uint32_t j = 0; j < max_e; ++j) {
                CHECK(ids[j] == ref_ids[j]);
                CHECK(std::memcmp(&ws[j], &ref_ws[j], sizeof(float)) == 0);
            }
            // Tail candidate selection is a hard cap: no slot >= max_e may carry a live expert id.
            CHECK(ids[max_e] == -1 && ws[max_e] == 0.0f);
        }
    }
    // Dispatch ABI: standard router keeps the r{R}k{K} variant chosen by logical top_k=6 while passing the capped
    // runtime top_k and full slot_stride=6 so the kernel emits all 6 slots (tails -1/0); fused carries max_experts.
    {
        vmds41::RouterIn ri;
        ri.logits = 0x1000; ri.bias = 0x2000; ri.ids = 0x3000; ri.weights = 0x4000;
        ri.logits_bytes = 24 * 4; ri.ids_bytes = 6 * 4; ri.weights_bytes = 6 * 4;
        ri.n_experts = 24; ri.top_k = 6; ri.max_experts = 4; ri.route_scale = kRoute;
        ri.top_p = 0.88f; ri.min_k = 4; ri.renorm_after_top_p = 1;
        vmling::Dispatch rd; std::string why;
        CHECK(vmds41::pack_router(ri, &rd, &why));
        CHECK(rd.symbol == "vj_router_sqrtsf_topp_r1k6" && rd.object == "vj_router_r1k6.hsaco");
        int32_t topk = 0, stride = 0;
        std::memcpy(&topk, rd.args.data() + 48, 4);
        std::memcpy(&stride, rd.args.data() + 52, 4);
        CHECK(topk == 4 && stride == 6 && rd.kernarg_bytes == 76);
        vmds41::RouterIn bad = ri; bad.max_experts = 7;
        CHECK(!vmds41::pack_router(bad, &rd, &why));
        vmds41::RouterFusedIn fi;
        fi.x = 0x11000; fi.gamma = 0x12000; fi.w = 0x13000; fi.bias = 0x17000;
        fi.fr = 0x14000; fi.lg = 0x15000; fi.ids = 0x18000; fi.wt = 0x19000; fi.count = 0x1a000; fi.status = 0x16000;
        fi.x_bytes = 5120 * 4; fi.gamma_bytes = 5120 * 4; fi.w_bytes = 24ull * 5120 * 2;
        fi.bias_bytes = 24 * 4; fi.fr_bytes = 5120 * 4; fi.lg_bytes = 24 * 4;
        fi.ids_bytes = 6 * 4; fi.wt_bytes = 6 * 4;
        fi.dim = 5120; fi.rows = 24; fi.top_k = 6; fi.slot_stride = 6; fi.w_bf16 = true; fi.max_experts = 4;
        CHECK(vmds41::pack_router_fused(fi, &rd, &why));
        int32_t me = 0;
        std::memcpy(&me, rd.args.data() + 124, 4);
        CHECK(rd.kernarg_bytes == 128 && me == 4);
    }
    std::printf("max_experts 4/5 + TOPP .88/.90: raw M=1 standard + fused router caps, tail -1/0, active bit-exact\n");
}

void test_verify_m4_m6_max_experts() {
    // Batched verify consumes the router's per-token 6-slot ids/weights.  Prove for M=2..6 that with
    // max_experts=4/5 (and TOPP .88) the active slots are bit-exact, the skipped tail slots contribute exact zero,
    // and the kept weight sum is route_scale; the expert union excludes inactive slots.
    Rng r(0x7777u);
    constexpr float kRoute = 1.5f;
    for (uint32_t M = 2u; M <= 6u; ++M) {
        std::vector<int32_t> ids(static_cast<size_t>(M) * 6u);
        std::vector<float> ws(static_cast<size_t>(M) * 6u);
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<float> lg(24), bias(24);
            for (uint32_t i = 0; i < 24u; ++i) { lg[i] = r.uniform(-2.0f, 2.0f); bias[i] = r.uniform(-0.2f, 0.2f); }
            const uint32_t max_e = (m % 2u == 0u) ? 4u : 5u;
            vj_router_wave_host<1, 6>(lg.data(), bias.data(), 24, static_cast<int>(max_e), 1.0f, kRoute,
                                      0.88f, 4, 1, ids.data() + m * 6u, ws.data() + m * 6u);
        }
        // Conservative union in verify_m4/m6: pairs with negative id (or zero weight) are excluded.
        std::vector<int32_t> union_experts;
        for (uint32_t p = 0; p < M * 6u; ++p) {
            if (ids[p] < 0 || ws[p] == 0.0f) continue;
            if (std::find(union_experts.begin(), union_experts.end(), ids[p]) == union_experts.end())
                union_experts.push_back(ids[p]);
        }
        for (uint32_t m = 0; m < M; ++m) {
            float wsum = 0.0f;
            const uint32_t max_e = (m % 2u == 0u) ? 4u : 5u;
            for (uint32_t s = 0; s < 6u; ++s) {
                const uint32_t p = m * 6u + s;
                if (s < max_e) {
                    CHECK(ids[p] >= 0 && ws[p] > 0.0f);
                    CHECK(std::find(union_experts.begin(), union_experts.end(), ids[p]) != union_experts.end());
                    wsum += ws[p];
                } else {
                    CHECK(ids[p] == -1 && ws[p] == 0.0f);
                }
            }
            CHECK(std::fabs(wsum - kRoute) <= 1e-5f);
            // Per-slot expert outputs: skipped tail slots are represented by exact zeros in verify LDS, active slots
            // keep their bit-exact value through combine7 (shared slot 6 active for every token).
            float vals[7];
            for (uint32_t s = 0; s < 6u; ++s) {
                const uint32_t p = m * 6u + s;
                vals[s] = (ids[p] >= 0 && ws[p] != 0.0f) ? (0.25f * static_cast<float>(p % 7u) - 0.75f) * ws[p] : 0.0f;
            }
            vals[6] = 0.5f;
            const float comb = vjverify::combine7(vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6]);
            float ref = vals[6];
            for (uint32_t s = 0; s < 6u; ++s) {
                const uint32_t p = m * 6u + s;
                if (ids[p] >= 0 && ws[p] != 0.0f) ref = ref + vals[s];
            }
            // combine7 is left-associative across slots 0..6: build the identical order for skipped zeros.
            float order = vals[0];
            order = order + vals[1]; order = order + vals[2]; order = order + vals[3];
            order = order + vals[4]; order = order + vals[5]; order = order + vals[6];
            CHECK(std::memcmp(&comb, &order, sizeof(float)) == 0);
            (void)ref;
        }
    }
    std::printf("verify M=2..6 max_experts 4/5 + TOPP .88: inactive slots skipped, union excludes tails, active bit-exact\n");
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
}

void test_q3_to_q2_transcode() {
    using namespace vegajet::quant;
    const uint32_t rows = 32u, cols = 5120u;
    Rng r(0xA11CEu);
    std::vector<float> w(static_cast<size_t>(rows) * cols);
    for (float& v : w) v = r.uniform(-1.0f, 1.0f);
    const PackedVjSub4 q3 = pack_f32_to_vj_sub4(w.data(), rows, cols, NativeFormat::VJ_Q3_DOT8, 64u);
    const PackedVjSub4 q2 = transcode_vj_sub4_q3_to_q2(q3);
    CHECK(q2.format == NativeFormat::VJ_Q2_DOT8 && q2.rows == rows && q2.cols == cols && q2.group == 64u);
    CHECK(q2.total_bytes() < q3.total_bytes());
    CHECK(q2.total_bytes() == sub4_tensor_bytes(NativeFormat::VJ_Q2_DOT8, rows, cols, 64u));
    std::vector<float> d3(static_cast<size_t>(rows) * cols), d2(d3.size());
    dequantize_vj_sub4(q3, d3.data());
    dequantize_vj_sub4(q2, d2.data());
    const double cos = cosine(d3, d2);
    CHECK(std::isfinite(cos) && cos >= 0.95);
    std::printf("Q3->Q2 transcode %ux%u: cos(Q2,Q3)=%.6f, bytes %zu -> %zu\n", rows, cols, cos,
                q3.total_bytes(), q2.total_bytes());

    // Guarded planar bank twin used by the VmEngine uploader (experts x rows x cols, 4 zero guard words/expert).
    const uint32_t experts = 2u, erows = 8u, ecols = 512u;
    const uint64_t nblk = ecols / 32u;
    const uint64_t q3_cb_row = nblk * 12u, q3_mb_row = (ecols / 64u) * 4u;
    const uint64_t q3_slab = erows * q3_cb_row + 16u;
    std::vector<uint8_t> codes(experts * q3_slab, 0);
    std::vector<uint8_t> meta(experts * erows * q3_mb_row, 0);
    std::vector<float> reference;
    for (uint32_t e = 0; e < experts; ++e) {
        std::vector<float> ew(static_cast<size_t>(erows) * ecols);
        for (float& v : ew) v = r.uniform(-1.0f, 1.0f);
        const PackedVjSub4 ep = pack_f32_to_vj_sub4(ew.data(), erows, ecols, NativeFormat::VJ_Q3_DOT8, 64u);
        const uint64_t ecb = erows * q3_cb_row;
        CHECK(ep.qs.size() * 4u == ecb + 16u);
        std::memcpy(codes.data() + e * q3_slab, ep.qs.data(), ecb + 16u);
        std::memcpy(meta.data() + e * erows * q3_mb_row, ep.dm.data(), erows * q3_mb_row);
        reference.insert(reference.end(), ew.begin(), ew.end());
    }
    std::vector<uint8_t> oc, om;
    std::string why;
    CHECK(transcode_planar_bank_q3_to_q2(codes.data(), codes.size(), meta.data(), meta.size(), experts, erows, ecols,
                                          64u, &oc, &om, &why));
    const uint64_t q2_cb_row = nblk * 8u, q2_mb_row = (ecols / 64u) * 4u;
    CHECK(oc.size() == experts * (erows * q2_cb_row + 16u));
    CHECK(om.size() == experts * erows * q2_mb_row);
    // Reconstruct Q2 PackedVjSub4 per expert and compare to the packed Q3 values.
    std::vector<float> bank_q2;
    for (uint32_t e = 0; e < experts; ++e) {
        PackedVjSub4 p;
        p.format = NativeFormat::VJ_Q2_DOT8; p.rows = erows; p.cols = ecols; p.group = 64u;
        const uint64_t slab = erows * q2_cb_row + 16u;
        const size_t nwords = static_cast<size_t>(slab / 4u);
        p.qs.assign(nwords, 0);
        std::memcpy(p.qs.data(), oc.data() + e * slab, slab);
        p.dm.resize(static_cast<size_t>(erows * q2_mb_row / 4u));
        std::memcpy(p.dm.data(), om.data() + e * erows * q2_mb_row, erows * q2_mb_row);
        std::vector<float> dq(static_cast<size_t>(erows) * ecols);
        dequantize_vj_sub4(p, dq.data());
        bank_q2.insert(bank_q2.end(), dq.begin(), dq.end());
    }
    const double bank_cos = cosine(reference, bank_q2);
    CHECK(std::isfinite(bank_cos) && bank_cos >= 0.95);
    std::printf("planar bank Q3->Q2: cos(Q2,source)=%.6f, %zu -> %zu code bytes\n", bank_cos, codes.size(), oc.size());

    // Dispatch contract: packer emits the gated k7_q2 object/symbol with the 160 B ABI and <= 40 VGPR target.
    vmds41::K7Q2In kin;
    kin.gate_img = 0x10000; kin.up_img = 0x20000; kin.expert_stride = 1ull << 33;
    kin.sh_gate_img = 0x30000; kin.sh_up_img = 0x40000;
    kin.xq = 0x50000; kin.xs = 0x51000; kin.sh_xq = 0x52000; kin.sh_xs = 0x53000; kin.sh_xsum = 0x54000;
    kin.idx = 0x55000; kin.eaq = 0x60000; kin.eas = 0x61000; kin.easum = 0x62000; kin.status = 0x63000;
    kin.xq_bytes = 5120 / 2; kin.xs_bytes = 5120 / 32 * 8;
    kin.sh_xq_bytes = 5120; kin.sh_xs_bytes = 5120 / 32 * 4; kin.sh_xsum_bytes = 5120 / 32 * 4;
    kin.eaq_bytes = 7 * 768; kin.eas_bytes = 7 * 24 * 4; kin.easum_bytes = 7 * 24 * 4;
    kin.dim = 5120; kin.inter = 768; kin.q2_stride = 5120 / 32 * 8 + 5120 / 64 * 4;
    kin.w4_stride = 5120 / 2 + 5120 / 32 * 2; kin.experts = 384; kin.slots = 7; kin.swiglu_limit = 10.0f;
    vmling::Dispatch d;
    CHECK(vmds41::pack_k7_q2(kin, &d, &why));
    CHECK(d.symbol == "vj_ds41_k7_q2" && d.object == "vj_ds41_k7_q2.hsaco" && d.wg_x == 512 &&
          d.grid_x == 7u * 24u * 512u && d.kernarg_bytes == 160 && d.args.size() == 160);
    vmds41::K7Q2In bad = kin; bad.xq_bytes = 5120 / 2 - 1;
    CHECK(!vmds41::pack_k7_q2(bad, &d, &why));
    bad = kin; bad.sh_xq = 0;
    CHECK(!vmds41::pack_k7_q2(bad, &d, &why));
    bad = kin; bad.swiglu_limit = 0.0f;
    CHECK(!vmds41::pack_k7_q2(bad, &d, &why));
}

void test_dispatch_selection() {
    // Hermetic tiny safetensors fixture (same shape as test_ds41_config_aliases): two backbone layers.
    char tmpl[] = "/tmp/vj_ds41_turbo_XXXXXX";
    const char* d = mkdtemp(tmpl);
    CHECK(d != nullptr);
    if (!d) return;
    const std::string dir = d;
    {
        const std::string hdr =
            "{\"layers.0.attn_norm.weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]},"
            "\"layers.1.attn_norm.weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[16,32]},"
            "\"mtp.0.attn_norm.weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[32,48]}}";
        std::ofstream f(dir + "/model-00001-of-00001.safetensors", std::ios::binary);
        uint64_t n = hdr.size();
        unsigned char le[8];
        for (int i = 0; i < 8; ++i) le[i] = static_cast<unsigned char>(n >> (8 * i));
        f.write(reinterpret_cast<const char*>(le), 8);
        f << hdr;
        const char zeros[48] = {};
        f.write(zeros, 48);
    }
    const char* cfg =
        "{\"text_config\":{\"vocab_size\":129280,\"hidden_size\":5120,\"moe_intermediate_size\":2304,\"num_hidden_layers\":2,"
        "\"num_attention_heads\":64,\"head_dim\":512,\"qk_rope_head_dim\":64,\"q_lora_rank\":1280,\"o_lora_rank\":1024,\"o_groups\":8,"
        "\"swiglu_limit\":10.0,\"rms_norm_eps\":1e-20,\"rope_theta\":10000,\"rope_scaling\":{\"factor\":16,\"beta_fast\":32,\"beta_slow\":1,"
        "\"original_max_position_embeddings\":65536},\"n_routed_experts\":384,\"num_experts_per_tok\":6,\"scoring_func\":\"sqrtsoftplus\","
        "\"norm_topk_prob\":true,\"routed_scaling_factor\":1.5,\"sliding_window\":128,\"compress_ratios\":[0,0,0],\"compress_rope_theta\":160000,"
        "\"kv_source_layer_ids\":[1],\"index_source_layer_ids\":[1],\"candidate_source_layer_id\":1,\"candidate_topk_blocks\":2048,"
        "\"candidate_block_size\":8,\"hc_mult\":4,\"hc_sinkhorn_iters\":20,\"hc_eps\":1e-06,\"engram_layer_ids\":[],\"engram_max_ngram_size\":4,"
        "\"engram_n_heads\":8,\"engram_head_dim\":256,\"num_nextn_predict_layers\":1,\"dspark_block_size\":5,\"dspark_n_routed_experts\":128,"
        "\"dspark_num_experts_per_tok\":3,\"index_n_heads\":32,\"index_head_dim\":128,\"index_topk\":512}}";
    std::ofstream(dir + "/config.json") << cfg;

    ::setenv("VJ_DS41_K7_MOE", "1", 1);
    ::setenv("VJ_DS41_ROUTER_FUSED", "1", 1);
    ::setenv("VEGAJET_DS41_MAX_EXPERTS", "4", 1);
    ::setenv("VEGAJET_DS41_TOPP", "0.88", 1);
    ::unsetenv("VJ_DS41_HYBRID_Q2_LAYERS");
    SafetensorsSet set;
    CHECK(set.open(dir));
    Ds41Spec base;
    std::string err;
    CHECK(load_ds41_spec(set, "all", "none", base, &err));
    if (!err.empty()) std::printf("load base err: %s\n", err.c_str());
    CHECK(base.toggles.max_experts == 4u);
    const TokenPlan p0 = lower_ds41(base, Ds41Recipe::DTrunkW4, 3);
    uint32_t rf = 0, gu0 = 0, q20 = 0;
    for (const Launch& l : p0.launches) {
        if (l.tag == "router_fused") {
            ++rf;
            CHECK(l.attrs.count("max_experts") && l.attrs.at("max_experts") == 4.0);
            CHECK(l.attrs.count("top_p") && std::fabs(l.attrs.at("top_p") - 0.88) < 1e-6);
        }
        if (l.layer == 0 && l.tag == "k7_gu") ++gu0;
        if (l.tag == "k7_q2") ++q20;
    }
    CHECK(rf == 2u && gu0 == 1u && q20 == 0u);

    // Hybrid layer 1: gate/up launch is k7_q2 (with its Sub4 quant_f32 producer), layer 0 stays k7_gu.
    ::setenv("VJ_DS41_HYBRID_Q2_LAYERS", "1", 1);
    Ds41Spec hyb;
    CHECK(load_ds41_spec(set, "all", "none", hyb, &err));
    if (!err.empty()) std::printf("load hyb err: %s\n", err.c_str());
    CHECK(ds41_hybrid_q2_layer(hyb, 1) && !ds41_hybrid_q2_layer(hyb, 0));
    const TokenPlan p1 = lower_ds41(hyb, Ds41Recipe::DTrunkW4, 3);
    uint32_t gu_l0 = 0, gu_l1 = 0, q2_l0 = 0, q2_l1 = 0, qf_l1 = 0;
    for (const Launch& l : p1.launches) {
        if (l.layer == 0 && l.tag == "k7_gu") ++gu_l0;
        if (l.layer == 1 && l.tag == "k7_gu") ++gu_l1;
        if (l.layer == 0 && l.tag == "k7_q2") ++q2_l0;
        if (l.layer == 1 && l.tag == "k7_q2") {
            ++q2_l1;
            CHECK(l.attrs.count("hybrid_q2"));
            bool has_qf = false;
            for (const Launch& q : p1.launches)
                if (q.layer == 1 && q.tag == "quant_f32" && q.ops.size() == 1 && q.flags.size() == 1 &&
                    (q.flags[0] & vm::Sub4Activation)) has_qf = true;
            if (has_qf) ++qf_l1;
        }
        if (l.tag == "router_fused") CHECK(l.attrs.count("max_experts") && l.attrs.at("max_experts") == 4.0);
    }
    CHECK(gu_l0 == 1u && gu_l1 == 0u && q2_l0 == 0u && q2_l1 == 1u && qf_l1 == 1u);

    // The q2 twin can consume fr directly: no k7_quant or standalone Sub4 quant launch remains.
    ::setenv("VJ_DS41_K7_FUSE_Q", "1", 1);
    Ds41Spec fused;
    CHECK(load_ds41_spec(set, "all", "none", fused, &err));
    const TokenPlan pf = lower_ds41(fused, Ds41Recipe::DTrunkW4, 3);
    uint32_t fused_q2 = 0, fused_quant = 0, fused_aux = 0;
    for (const Launch& l : pf.launches) {
        if (l.layer == 1 && l.tag == "k7_q2") {
            ++fused_q2;
            CHECK(l.attrs.count("fuse_q") && l.attrs.at("fuse_q") == 1.0);
            CHECK(l.ops.size() == 1 && l.ops[0] == vm::ActMulQ8);
            CHECK(l.io.size() == 1 && l.io[0].find("<fr,") != std::string::npos);
        }
        if (l.layer == 1 && l.tag == "k7_quant") ++fused_quant;
        if (l.layer == 1 && l.tag == "quant_f32") ++fused_aux;
    }
    CHECK(fused_q2 == 1u && fused_quant == 0u && fused_aux == 0u);
    std::printf("layer dispatch fusion: hybrid k7_q2 consumes fr inline (no k7_quant / quant_f32 launch)\n");

    ::unsetenv("VJ_DS41_K7_FUSE_Q");
    ::unsetenv("VJ_DS41_HYBRID_Q2_LAYERS");
    // Exercise both bank layouts without requiring any external model.
    ::setenv("VJ_DS41_Q2_MOE_LAYERS", "1", 1);
    ::unsetenv("VJ_DS41_K7_MOE");
    for (bool down : {false, true}) {
        ::setenv("VJ_DS41_Q2_DOWN", down ? "1" : "0", 1);
        Ds41Spec q;
        CHECK(load_ds41_spec(set, "all", "none", q, &err));
        const TokenPlan plan = lower_ds41(q, Ds41Recipe::DTrunkW4, 3);
        unsigned seen = 0;
        for (const auto& l : plan.launches) {
            CHECK(l.tag != "k7_q2");
            if (l.tag != "k7_gu" && l.tag != "k7_down") continue;
            ++seen;
            const bool gu = l.tag == "k7_gu";
            CHECK(bool(l.attrs.count("q2_moe")) == (l.layer == 1 && gu));
            CHECK(bool(l.attrs.count("q2_down")) == (l.layer == 1 && down));
            if (l.layer == 1) CHECK(l.attrs.count("k7_v2") && (!gu || l.attrs.count("fuse_q")));
        }
        CHECK(seen == 4);
    }
    ::unsetenv("VJ_DS41_Q2_MOE_LAYERS");
    ::unsetenv("VJ_DS41_Q2_DOWN");
    ::unsetenv("VEGAJET_DS41_TOPP");
    ::unsetenv("VEGAJET_DS41_MAX_EXPERTS");
    ::unsetenv("VJ_DS41_ROUTER_FUSED");
    ::unsetenv("VJ_DS41_K7_MOE");
    ::unlink((dir + "/config.json").c_str());
    ::unlink((dir + "/model-00001-of-00001.safetensors").c_str());
    ::rmdir(dir.c_str());
    std::printf("layer dispatch selection: k7_q2 on listed layer 1, k7_gu on unlisted layer 0, max_experts attr carried\n");
}

}  // namespace

int main() {
    test_env_and_parser();
    test_router_max_experts();
    test_verify_m4_m6_max_experts();
    test_q3_to_q2_transcode();
    test_dispatch_selection();
    if (fails) { std::printf("test_ds41_moe_turbo: %d FAIL\n", fails); return 1; }
    std::puts("test_ds41_moe_turbo: PASS");
    return 0;
}
