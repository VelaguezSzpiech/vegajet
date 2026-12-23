// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU parity gate for VJ_DS41_SHARD_ENGRAM_AND_TAIL=1.
//
//  * toggle parsing: default OFF, explicit truthy arms the Engram TP3 shard and the fused raw tail;
//  * 40-layer metadata plan: fused front/tail launch collapse, exact engram row-shard geometry, and a
//    strict BAR0 audit (only the two engram gathers are added; no extra summing AllReduce);
//  * bit-exact TP3 Engram parity: full GEMV + gate vs three output-row slices, FP32 mailbox gather and gate;
//  * bit-exact fused front parity against vj_ds41_trunk_gemv_b / vj_ds41_trunk_gemv_sk on W4A4 + Q8 images;
//  * bit-exact fused pool/index tail parity against the unfused pool -> quant -> attn_k -> k_norm -> rope ->
//    fp4(ikey/cmp) and fp4(iq) -> score -> select_fast chain across positions, ratio completions, mask build/use.
#define VJ_DS41_TAIL_CPU_EMU 1
#include "ops/kernels/vj_ds41_tail_fused.hip"
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa.hip"
#include "core/quant_repacker.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_lower_ds41.hpp"
#include "ops/kernels/vj_ds41_engram_gather.hpp"
#include "ops/kernels/vj_ds41_engram_math.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace vegajet;
namespace vp = vmplan;
namespace qt = quant;
namespace tb = vjds41trunk_b;
namespace eg = engram_gather;
namespace tl = vjds41tail;

int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)
#define CHECK_W(c) do { if (!(c)) { std::printf("FAIL %s:%d %s (%s)\n", __FILE__, __LINE__, #c, why.c_str()); ++fails; } } while (0)

std::vector<float> randv(std::mt19937& rng, size_t n, float scale = 1.0f) {
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}

uint32_t rne(float v) { return static_cast<uint32_t>(static_cast<int32_t>(std::nearbyint(v))); }

// Activation images (same producer contracts as the VM).
struct Act { std::vector<uint8_t> x, xs; };
Act quant_act(const std::vector<float>& v, uint32_t cols, uint32_t fmt) {
    Act out;
    const uint32_t nb = cols / 32u;
    if (fmt == tb::kW4A4) {
        out.x.assign(cols / 2u, 0);
        out.xs.resize(size_t(nb) * 8u);
        for (uint32_t b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (uint32_t j = 0; j < 32u; ++j) amax = std::max(amax, std::fabs(v[b * 32u + j]));
            const float d = amax * (1.0f / 7.0f);
            const float id = amax > 0.0f ? 7.0f / amax : 0.0f;
            int32_t sum = 0;
            for (uint32_t j = 0; j < 32u; ++j) {
                int32_t c = amax > 0.0f ? int32_t(rne(v[b * 32u + j] * id)) : 0;
                c = std::max(-8, std::min(7, c));
                sum += c;
                const uint8_t nib = uint8_t(c) & 0xFu;
                uint8_t& dst = out.x[b * 16u + (j >> 1)];
                if ((j & 1u) == 0u) dst = nib;
                else dst = uint8_t(dst | (nib << 4));
            }
            const float s0 = d, s1 = d * float(sum);
            std::memcpy(out.xs.data() + size_t(b) * 8u, &s0, 4);
            std::memcpy(out.xs.data() + size_t(b) * 8u + 4u, &s1, 4);
        }
    } else {  // Q8
        out.x.assign(cols, 0);
        out.xs.resize(size_t(nb) * 4u);
        for (uint32_t b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (uint32_t j = 0; j < 32u; ++j) amax = std::max(amax, std::fabs(v[b * 32u + j]));
            const float d = amax * (1.0f / 127.0f);
            const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
            for (uint32_t j = 0; j < 32u; ++j) {
                int32_t c = amax > 0.0f ? int32_t(rne(v[b * 32u + j] * id)) : 0;
                c = std::max(-127, std::min(127, c));
                out.x[b * 32u + j] = uint8_t(int8_t(c));
            }
            std::memcpy(out.xs.data() + size_t(b) * 4u, &d, 4);
        }
    }
    return out;
}

// Contiguous two-plane weight image: plane0 codes then FP16 scales (as the engine uploads).
std::vector<uint8_t> weight_image(const std::vector<float>& wf, uint32_t rows, uint32_t cols, uint32_t fmt) {
    if (fmt == tb::kW4A4 || fmt == tb::kW4A8) {
        const auto p = qt::pack_f32_to_vj_q4_dot8(wf.data(), rows, cols);
        const size_t p0 = size_t(rows) * (cols / 2u);
        std::vector<uint8_t> img(p0 + p.ds.size() * 2u);
        std::memcpy(img.data(), p.qs.data(), p.qs.size() * 4u);
        std::memcpy(img.data() + p0, p.ds.data(), p.ds.size() * 2u);
        return img;
    }
    const auto p = qt::pack_f32_to_vj_q8(wf.data(), rows, cols);
    const size_t p0 = size_t(rows) * cols;
    std::vector<uint8_t> img(p0 + p.ds.size() * 2u);
    std::memcpy(img.data(), p.qs.data(), p.qs.size());
    std::memcpy(img.data() + p0, p.ds.data(), p.ds.size() * 2u);
    return img;
}

bool samef(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}
bool sameb(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size()) == 0;
}

void test_env_toggle() {
    const auto env_on = [](const char* k) -> const char* {
        return std::strcmp(k, "VJ_DS41_SHARD_ENGRAM_AND_TAIL") == 0 ? "1" : nullptr;
    };
    const auto env_off = [](const char*) -> const char* { return nullptr; };
    const auto env_zero = [](const char* k) -> const char* {
        return std::strcmp(k, "VJ_DS41_SHARD_ENGRAM_AND_TAIL") == 0 ? "0" : nullptr;
    };
    const auto on = vp::ds41_toggles_from_env(env_on);
    CHECK(on.shard_engram_and_tail && on.shard_engram_kv && on.tail_fuse);
    const auto off = vp::ds41_toggles_from_env(env_off);
    CHECK(!off.shard_engram_and_tail && !off.shard_engram_kv && !off.tail_fuse);
    const auto zero = vp::ds41_toggles_from_env(env_zero);
    CHECK(!zero.shard_engram_and_tail && !zero.shard_engram_kv && !zero.tail_fuse);
}

vp::Ds41Spec plan_spec(bool tail) {
    vp::Ds41Spec s;
    s.cfg.n_layers = 40; s.cfg.norm_eps = 1e-20f;
    s.hidden = 5120; s.heads = 64; s.head_dim = 512; s.rope = 64;
    s.q_lora = 1280; s.o_lora = 1024; s.o_groups = 8; s.window = 128;
    s.idx_heads = 32; s.idx_dim = 128; s.idx_topk = 512;
    s.hc = 4; s.hc_iters = 20; s.hc_eps = 1e-6f;
    s.top_k = 6; s.n_experts = 384; s.vocab = 129280;
    s.norm_topk_prob = true; s.swiglu_limit = 10.0f; s.route_scale = 1.5f;
    s.engram_cols = 24; s.engram_head_dim = 256;
    s.cand_block_size = 8; s.cand_topk_blocks = 2048; s.candidate_source = 2;
    s.cfg.kv_source_layers = {2, 10, 20, 30};
    s.cfg.index_source_layers = {2, 6, 10, 15, 20, 25, 30, 35};
    for (int id = 0; id < 40; ++id) {
        vp::Ds41LayerSpec l;
        l.id = id;
        l.ratio = id < 2 ? 0 : id < 20 ? 2 : 16;
        l.kv_source = ::ds41::guards::contains(s.cfg.kv_source_layers, id);
        l.index_source = ::ds41::guards::contains(s.cfg.index_source_layers, id);
        l.engram = id == 1 || id == 14;
        if (l.kv_source) {
            l.t["attn_comp_kv.weight"] = {};
            l.t["attn_comp_gate.weight"] = {};
            l.t["indexer.attn_k.weight"] = {};
        }
        if (l.engram) {
            auto& w = l.t["engram_kv.weight"];
            w.rows = 5ull * s.hidden; w.cols = uint64_t(s.engram_cols) * s.engram_head_dim;
            w.dtype = "F8_E4M3";
        }
        s.layers.push_back(l);
        s.selection_backbone.push_back(id);
    }
    auto& t = s.toggles;
    t.hc_fused = t.woa_tp3 = t.trunk_gemv = t.fuse_qkv = t.rms_quant = true;
    t.fuse_rope_ring = t.k7_moe = t.k7_fuse_q = t.k7_hc_post = t.router_fused = true;
    t.fast_head = true;
    t.zero_vm_blocks = true;
    t.shard_engram_and_tail = tail;
    t.shard_engram_kv = tail;
    t.tail_fuse = tail;
    return s;
}

void test_plan_shard_and_tail() {
    const auto s_off = plan_spec(false), s_on = plan_spec(true);
    const auto p_off = vp::lower_ds41(s_off, vp::Ds41Recipe::DTrunkW4, 3);
    const auto p_on = vp::lower_ds41(s_on, vp::Ds41Recipe::DTrunkW4, 3);
    CHECK(p_off.complete() && p_on.complete());
    std::map<std::string, int> off_tags, on_tags;
    size_t off_ar = 0, on_ar = 0, on_gather = 0;
    for (const auto& l : p_off.launches) {
        ++off_tags[l.tag];
        off_ar += std::count(l.ops.begin(), l.ops.end(), vm::ArTile);
    }
    for (const auto& l : p_on.launches) {
        ++on_tags[l.tag];
        on_ar += std::count(l.ops.begin(), l.ops.end(), vm::ArTile);
        if (l.tag == vmds41::kTagEngramGather) {
            ++on_gather;
            CHECK(l.attrs.count("engram_full_rows") && l.attrs.at("engram_full_rows") == 25600.0);
            CHECK(l.io.front() == "ekv<ekv_local");
        }
        if (l.tag == vmds41::kTagCsaIndexFront) {
            CHECK(l.roles.front() == "indexer.attn_q_b.weight");
            CHECK(l.ops.front() == vm::GemvQ4Dot8);
            const bool pool = l.layer == 2 || l.layer == 10 || l.layer == 20 || l.layer == 30;
            CHECK(l.roles.size() == (pool ? 4u : 2u));
        }
        if (l.tag == vmds41::kTagCsaIndexTail) {
            const bool pool = l.layer == 2 || l.layer == 10 || l.layer == 20 || l.layer == 30;
            CHECK((l.attrs.at("has_pool") > 0.5) == pool);
            CHECK(l.attrs.at("src_ratio") == (l.layer < 20 ? 2.0 : 16.0));
        }
    }
    CHECK(off_tags[vmds41::kTagCsaFp4] == 16 && off_tags[vmds41::kTagCsaScore] == 8 &&
          off_tags[vmds41::kTagCsaSelect] == 8 && off_tags[vmds41::kTagCsaPool] == 4);
    CHECK(on_tags[vmds41::kTagCsaIndexFront] == 8 && on_tags[vmds41::kTagCsaIndexTail] == 8);
    CHECK(on_tags[vmds41::kTagCsaFp4] == 0 && on_tags[vmds41::kTagCsaScore] == 0 &&
          on_tags[vmds41::kTagCsaSelect] == 0 && on_tags[vmds41::kTagCsaPool] == 0);
    CHECK(on_tags[vmds41::kTagEngramGather] == 2 && on_gather == 2);
    // Sharding adds only the two question gathers (not a summing AllReduce): every other ArTile is unchanged.
    CHECK(on_ar == off_ar + 2);
    std::printf("plan launches: off=%zu on=%zu delta=%zu (fused tail -56 launches, +2 engram gathers)\n",
                p_off.launches.size(), p_on.launches.size(), p_off.launches.size() - p_on.launches.size());
    CHECK(p_off.launches.size() == p_on.launches.size() + 54u);
    const auto audit_on = vp::audit_trunk_gemv_b(s_on, p_on, vp::Ds41Recipe::DTrunkW4, 3);
    unsigned engram_calls = 0;
    for (const auto& c : audit_on.calls) {
        if (c.role != "engram_kv.weight") continue;
        ++engram_calls;
        CHECK(!c.replicated);
        CHECK(c.rows == 8544u || c.rows == 8512u || c.rows == 8544u);
        CHECK(c.rows == eg::stride(25600));
        CHECK(c.bytes == uint64_t(c.rows) * (c.opcode == "W4A8" ? 3072u + 384u : 6144u + 384u));
    }
    CHECK(engram_calls == 2);
    CHECK(eg::cut(25600, 0) == 0 && eg::cut(25600, 1) == 8544 && eg::cut(25600, 2) == 17056 && eg::cut(25600, 3) == 25600);
    CHECK(eg::cut(25600, 1) - eg::cut(25600, 0) == 8544);
    CHECK(eg::cut(25600, 2) - eg::cut(25600, 1) == 8512);
    CHECK(eg::cut(25600, 3) - eg::cut(25600, 2) == 8544);
    CHECK(eg::stride(25600) == 8544);
}

// CPU bit-exact TP=3 Engram: full GEMV + nonlinear gate vs row-sharded per-rank GEMV + FP32 all-gather.
void test_engram_shard_math() {
    const uint32_t kDim = 64, kRows = 5 * kDim, kCols = 64 * 4;  // 256 cols
    std::mt19937 rng(0x5eed1234u);
    for (uint32_t fmt : {tb::kW4A4, tb::kW4A8, tb::kQ8}) {
        // Use the real full [kRows][kCols] matrix; shard by slice rows with the full image plane offsets.
        const auto wf = randv(rng, size_t(kRows) * kCols);
        auto img = weight_image(wf, kRows, kCols, fmt);
        const auto act = quant_act(randv(rng, kCols, 0.4f), kCols, fmt);
        const size_t p0 = fmt == tb::kQ8 ? size_t(kRows) * kCols : size_t(kRows) * (kCols / 2u);
        auto run = [&](uint32_t r0, uint32_t rows) {
            std::vector<float> y(rows, 0.0f);
            tb::TrunkGemvBArgs a{};
            const size_t roff = fmt == tb::kQ8 ? size_t(r0) * kCols : size_t(r0) * (kCols / 2u);
            const size_t soff = size_t(r0) * (kCols / 32u) * 2u;
            a.w = reinterpret_cast<uint64_t>(img.data() + roff);
            a.ws = reinterpret_cast<uint64_t>(img.data() + p0 + soff);
            a.x = reinterpret_cast<uint64_t>(act.x.data());
            a.xs = reinterpret_cast<uint64_t>(act.xs.data());
            a.y = reinterpret_cast<uint64_t>(y.data());
            a.rows = rows; a.cols = kCols; a.format = fmt; a.flags = 0; a.reserved = 0;
            tb::vj_ds41_trunk_gemv_b_cpu(a, tb::vj_ds41_trunk_gemv_b_grid(rows));
            return y;
        };
        const auto full = run(0, kRows);
        std::array<std::vector<float>, 3> local;
        for (uint32_t r = 0; r < 3; ++r) local[r] = run(eg::cut(kRows, r), eg::cut(kRows, r + 1) - eg::cut(kRows, r));
        // Emulate both mailbox banks for two epochs; every destination reconstructs all FP32 bits.
        for (uint32_t epoch : {1u, 2u}) {
            for (uint32_t rank = 0; rank < 3; ++rank) {
                std::vector<float> rx(eg::rx_bytes(kRows) / 4u, -777.0f), gathered(kRows, -777.0f);
                for (uint32_t src = 0; src < 3; ++src) {
                    if (src == rank) continue;
                    const size_t off = eg::rx_offset(kRows, epoch, src) / 4u;
                    std::copy(local[src].begin(), local[src].end(), rx.begin() + off);
                }
                for (uint32_t src = 0; src < 3; ++src) {
                    const size_t off = eg::rx_offset(kRows, epoch, src) / 4u;
                    const float* p = src == rank ? local[src].data() : rx.data() + off;
                    std::copy_n(p, local[src].size(), gathered.begin() + eg::cut(kRows, src));
                }
                if (epoch == 2) CHECK(!samef(full, gathered));  // negative control: single corrupted slice
                else CHECK(samef(full, gathered));
                // Nonlinear Engram gate/delta equivalence (same 4 stream + value layout as vj_ds41_engram).
                std::vector<float> hc(4 * kDim), hc_base(4 * kDim);
                for (uint32_t j = 0; j < hc.size(); ++j) hc[j] = hc_base[j] = float(int((j * 13u) % 37u) - 18) / 17.f;
                const std::vector<float> qk = randv(rng, 4 * kDim, 0.5f);
                auto apply = [&](std::vector<float>& h, const float* ekv) {
                    for (uint32_t c = 0; c < 4; ++c) {
                        float sx = 0, sk = 0, sd = 0;
                        for (uint32_t i = 0; i < kDim; ++i) {
                            const float x = h[c * kDim + i], k = ekv[c * kDim + i];
                            sx = std::fma(x, x, sx); sk = std::fma(k, k, sk);
                            sd = std::fma(x * qk[c * kDim + i], k, sd);
                        }
                        const float dot = vj_ds41::engram_dot(sd, sx, sk, kDim, 1e-20f);
                        const float g = vj_ds41::engram_gate(dot);
                        for (uint32_t i = 0; i < kDim; ++i)
                            h[c * kDim + i] = vj_ds41::engram_delta(h[c * kDim + i], g, ekv[4 * kDim + i]);
                    }
                };
                apply(hc, full.data());
                apply(hc_base, gathered.data());
                if (epoch == 2) CHECK(!samef(hc, hc_base));
                else CHECK(samef(hc, hc_base));
            }
            local[2].back() += 0.5f;  // negative control: a single corrupted slice must fail
        }
    }
}

void test_front_parity() {
    std::mt19937 rng(0xf20a7u);
    const uint32_t rows_qb = 64, cols_qb = 1280;
    const uint32_t rows_proj = 8, rows_ckv = 16, rows_cgate = 16, cols_hid = 5120;
    const auto w_qb = weight_image(randv(rng, size_t(rows_qb) * cols_qb), rows_qb, cols_qb, tb::kW4A4);
    const auto w_proj = weight_image(randv(rng, size_t(rows_proj) * cols_hid), rows_proj, cols_hid, tb::kQ8);
    const auto w_ckv = weight_image(randv(rng, size_t(rows_ckv) * cols_hid), rows_ckv, cols_hid, tb::kQ8);
    const auto w_cgate = weight_image(randv(rng, size_t(rows_cgate) * cols_hid), rows_cgate, cols_hid, tb::kQ8);
    const auto act_qb = quant_act(randv(rng, cols_qb, 0.5f), cols_qb, tb::kW4A4);
    const auto act_hid = quant_act(randv(rng, cols_hid, 0.5f), cols_hid, tb::kQ8);
    std::vector<uint8_t> scratch(tl::kFrontScratchBytes, 0);
    std::vector<float> y_qb(rows_qb, 0), y_proj(rows_proj, 0), y_ckv(rows_ckv, 0), y_cgate(rows_cgate, 0);
    tl::IdxFrontArgs a{};
    a.w_qb = reinterpret_cast<uint64_t>(w_qb.data());
    a.x_qb = reinterpret_cast<uint64_t>(act_qb.x.data());
    a.xs_qb = reinterpret_cast<uint64_t>(act_qb.xs.data());
    a.y_qb = reinterpret_cast<uint64_t>(y_qb.data());
    a.w_proj = reinterpret_cast<uint64_t>(w_proj.data());
    a.x_hid = reinterpret_cast<uint64_t>(act_hid.x.data());
    a.xs_hid = reinterpret_cast<uint64_t>(act_hid.xs.data());
    a.y_proj = reinterpret_cast<uint64_t>(y_proj.data());
    a.w_ckv = reinterpret_cast<uint64_t>(w_ckv.data());
    a.y_ckv = reinterpret_cast<uint64_t>(y_ckv.data());
    a.w_cgate = reinterpret_cast<uint64_t>(w_cgate.data());
    a.y_cgate = reinterpret_cast<uint64_t>(y_cgate.data());
    a.scratch = reinterpret_cast<uint64_t>(scratch.data());
    a.cols_qb = cols_qb; a.cols_hid = cols_hid;
    a.rows_pack0 = rows_qb | (rows_proj << 16);
    a.rows_pack1 = rows_ckv | (rows_cgate << 16);
    const auto sp = vmds41::plan_trunk_splitk(rows_proj, cols_hid);
    const auto sc = vmds41::plan_trunk_splitk(rows_ckv, cols_hid);
    const auto sg = vmds41::plan_trunk_splitk(rows_cgate, cols_hid);
    CHECK(sp.engaged && sc.engaged && sg.engaged && sp.chunks == sc.chunks && sc.chunks == sg.chunks);
    a.split_pack = sp.split_k | (sc.split_k << 4) | (sg.split_k << 8) | (sp.chunks << 12);
    // Packer contract.
    std::string why;
    vmling::Dispatch d;
    a.rows_pack1 = rows_ckv | (0u << 16);  // gate optional: pack accepts 2..3 ops
    CHECK_W(vmds41::pack_idx_front_fused(a, 0x123400ull, &d, &why));
    const uint64_t ftasks = (rows_qb + 7u) / 8u + ((rows_proj + 7u) / 8u) * sp.split_k +
                            ((rows_ckv + 7u) / 8u) * sc.split_k;
    CHECK(d.symbol == "vj_ds41_idx_front_fused" && d.object == vmds41::kTailFusedObject && d.args.size() == 8 &&
          d.wg_x == 256 && d.grid_x == 256u * uint32_t(std::min<uint64_t>(ftasks, tl::kFrontMaxWgs)));
    CHECK(!vmds41::pack_idx_front_fused(a, 0, &d, &why));
    auto bad = a; bad.w_qb = 0; CHECK(!vmds41::pack_idx_front_fused(bad, 1, &d, &why));
    a.rows_pack1 = rows_ckv | (rows_cgate << 16);
    CHECK_W(vmds41::pack_idx_front_fused(a, 0x123400ull, &d, &why));

    vjds41tail_impl::vj_ds41_idx_front_fused_cpu(a);
    // Baselines (independent existing kernels).
    std::vector<float> r_qb(rows_qb, 0), r_proj(rows_proj, 0), r_ckv(rows_ckv, 0), r_cgate(rows_cgate, 0);
    {
        tb::TrunkGemvBArgs q{};
        const size_t p0 = size_t(rows_qb) * (cols_qb / 2u);
        q.w = reinterpret_cast<uint64_t>(w_qb.data ()); q.ws = reinterpret_cast<uint64_t>(w_qb.data() + p0);
        q.x = a.x_qb; q.xs = a.xs_qb; q.y = reinterpret_cast<uint64_t>(r_qb.data());
        q.rows = rows_qb; q.cols = cols_qb; q.format = tb::kW4A4;
        tb::vj_ds41_trunk_gemv_b_cpu(q, tb::vj_ds41_trunk_gemv_b_grid(rows_qb));
    }
    auto ref_sk = [&](const std::vector<uint8_t>& wimg, std::vector<float>& out, uint32_t rows, uint32_t split) {
        const size_t p0 = size_t(rows) * cols_hid;
        tb::TrunkGemvSplitArgs s{};
        s.w = reinterpret_cast<uint64_t>(wimg.data());
        s.ws = reinterpret_cast<uint64_t>(wimg.data() + p0);
        s.x = a.x_hid; s.xs = a.xs_hid; s.y = reinterpret_cast<uint64_t>(out.data());
        s.rows = rows; s.cols = cols_hid; s.format = tb::kQ8;
        const auto pk = vmds41::plan_trunk_splitk(rows, cols_hid);
        s.chunks = sp.chunks; s.split_k = split;
        std::vector<float> partials(size_t(rows) * sp.chunks, 0.0f);
        std::vector<uint32_t> counters((rows + 7u) / 8u, 0u);
        s.partials = reinterpret_cast<uint64_t>(partials.data());
        s.counters = reinterpret_cast<uint64_t>(counters.data());
        tb::vj_ds41_trunk_gemv_sk_cpu(s);
        (void)pk;
    };
    ref_sk(w_proj, r_proj, rows_proj, sp.split_k);
    ref_sk(w_ckv, r_ckv, rows_ckv, sc.split_k);
    ref_sk(w_cgate, r_cgate, rows_cgate, sg.split_k);
    CHECK(samef(y_qb, r_qb));
    CHECK(samef(y_proj, r_proj));
    CHECK(samef(y_ckv, r_ckv));
    CHECK(samef(y_cgate, r_cgate));
}

std::vector<uint8_t> quant_q8_ref(const std::vector<float>& x) {
    const uint32_t nb = uint32_t(x.size()) / 32u;
    std::vector<uint8_t> out(x.size());
    std::vector<float> sc(nb);
    for (uint32_t b = 0; b < nb; ++b) {
        float mx = 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) mx = std::max(mx, std::fabs(x[b * 32u + j]));
        const float d = mx / 127.0f;
        const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) {
            int32_t c = mx > 0.0f ? int32_t(std::nearbyint(x[b * 32u + j] * id)) : 0;
            c = std::max(-127, std::min(127, c));
            out[b * 32u + j] = uint8_t(int8_t(c));
        }
        sc[b] = d;
    }
    std::vector<uint8_t> bytes(out.size() + sc.size() * 4u);
    std::memcpy(bytes.data(), out.data(), out.size());
    std::memcpy(bytes.data() + out.size(), sc.data(), sc.size() * 4u);
    return bytes;
}

void test_tail_parity(bool has_pool) {
    std::mt19937 rng(has_pool ? 0x7a11u : 0x1d3e5u);
    const uint32_t pool_dim = 512, idx_dim = 128, idx_heads = 32;
    const uint32_t ratio = 2, sr = 2, n_max = 128;
    const uint32_t rows_ak = 128, cols_ak = pool_dim;
    const auto cv = randv(rng, pool_dim, 0.4f), cg = randv(rng, pool_dim, 0.4f);
    const auto norm_w = randv(rng, pool_dim, 0.7f);
    const auto k_norm = randv(rng, idx_dim, 0.7f);
    const auto rope = randv(rng, 32, 0.01f);
    const auto w_ak_img = weight_image(randv(rng, size_t(rows_ak) * cols_ak), rows_ak, cols_ak, tb::kQ8);
    std::vector<float> ikey_src(size_t(n_max) * idx_dim), cmp_state(size_t(n_max / 2) * 72u);
    for (auto& v : ikey_src) v = randv(rng, 1, 0.5f)[0];
    for (auto& v : cmp_state) v = randv(rng, 1, 0.5f)[0];
    std::vector<float> pool_state(size_t(ratio) * 2u * pool_dim, 0.0f);
    std::vector<float> lat_b(pool_dim, 0.0f), lat_f(pool_dim, 0.0f);
    // Independent working buffers for the unfused chain and fused chain.
    std::vector<float> lat_ref(pool_dim, 0.0f), pool_ref(pool_state);
    std::vector<float> ikey_ref(ikey_src), cmp_ref(cmp_state);
    std::vector<float> ikey_f(ikey_src), cmp_f(cmp_state);
    std::vector<uint8_t> sel_ref(512 * 4, 0), sel_f(512 * 4, 0), mask_ref(n_max, 0), mask_f(n_max, 0);
    std::vector<float> iq = randv(rng, size_t(idx_heads) * idx_dim, 0.5f);
    std::vector<float> iw = randv(rng, idx_heads, 0.5f);
    const auto positions = has_pool ? std::vector<uint32_t>{0, 1, 2, 3, 17, 18, 19, 20, 21, 34, 35}
                                    : std::vector<uint32_t>{17, 18, 19, 20, 21, 22, 23};
    for (size_t ti = 0; ti < positions.size(); ++ti) {
        const uint32_t pos = positions[ti];
        const uint32_t n = (pos + 1u) / sr;
        const uint32_t flags = (ti == 2) ? 1u : (ti > 2 && (ti % 3) == 0 ? 2u : 0u);
        // ---------------- fused ----------------
        tl::IdxTailArgs fa{};
        fa.cv = reinterpret_cast<uint64_t>(cv.data());
        fa.cg = reinterpret_cast<uint64_t>(cg.data());
        fa.norm_w = reinterpret_cast<uint64_t>(norm_w.data());
        fa.pool = reinterpret_cast<uint64_t>(pool_state.data());
        fa.lat = reinterpret_cast<uint64_t>(lat_f.data());
        fa.w_ak = reinterpret_cast<uint64_t>(w_ak_img.data());
        fa.ws_ak = reinterpret_cast<uint64_t>(w_ak_img.data() + size_t(rows_ak) * cols_ak);
        fa.k_norm = reinterpret_cast<uint64_t>(k_norm.data());
        fa.rope_table = reinterpret_cast<uint64_t>(rope.data());
        const uint32_t row = pos / ratio;
        fa.ikey_base = reinterpret_cast<uint64_t>(ikey_f.data() + size_t(row) * idx_dim);
        fa.cmp_base = reinterpret_cast<uint64_t>(reinterpret_cast<uint8_t*>(cmp_f.data()) + size_t(row) * 288u);
        fa.iq = reinterpret_cast<uint64_t>(iq.data());
        fa.iw = reinterpret_cast<uint64_t>(iw.data());
        fa.ikey_src = reinterpret_cast<uint64_t>(ikey_f.data());
        fa.sel = reinterpret_cast<uint64_t>(sel_f.data());
        fa.cand_mask = flags ? reinterpret_cast<uint64_t>(mask_f.data()) : 0ull;
        fa.ratio = ratio; fa.pos = pos; fa.pool_dim = pool_dim;
        fa.idx_heads = idx_heads; fa.idx_dim = idx_dim; fa.n_max = n_max; fa.n = n;
        fa.rows_ak = rows_ak; fa.cols_ak = cols_ak;
        fa.flags = flags; fa.block_size = 8u; fa.topk_blocks = 2048u;
        fa.has_pool = has_pool ? 1u : 0u; fa.has_index = 1u; fa.has_gate = 1u;
        fa.eps = 1e-20f;
        fa.ikey_stride = idx_dim * 4u; fa.cmp_stride = 288u; fa.bar = 0x1000; fa.status = 0x2000;
        // scratch outputs (nominal values, also compared bit-exactly)
        std::vector<uint8_t> clq_f(pool_dim, 0), cls_f(pool_dim / 32 * 4, 0);
        std::vector<float> ik_f(idx_dim, 0), ikn_f(idx_dim, 0);
        fa.clq = reinterpret_cast<uint64_t>(clq_f.data());
        fa.cls = reinterpret_cast<uint64_t>(cls_f.data());
        fa.ik = reinterpret_cast<uint64_t>(ik_f.data());
        fa.ikn = reinterpret_cast<uint64_t>(ikn_f.data());
        std::vector<float> iqf_f(size_t(idx_heads) * idx_dim, 0);
        std::vector<float> score_f(n_max, 0);
        fa.iqf = reinterpret_cast<uint64_t>(iqf_f.data());
        fa.score = reinterpret_cast<uint64_t>(score_f.data());
        std::string why;
        vmling::Dispatch d;
        CHECK_W(vmds41::pack_idx_tail_fused(fa, &d, &why));
        CHECK(d.symbol == "vj_ds41_idx_tail_fused" && d.object == vmds41::kTailFusedObject && d.args.size() == sizeof(tl::IdxTailArgs) &&
              d.wg_x == 256 && d.grid_x == 256u * tl::kTailGrid);
        CHECK(d.args.size() == sizeof(tl::IdxTailArgs));
        tl::IdxTailArgs packed{};
        std::memcpy(&packed, d.args.data(), sizeof packed);
        CHECK(packed.bar == fa.bar && packed.cand_mask == fa.cand_mask && packed.n == fa.n && packed.pos == fa.pos);
        vjds41tail_impl::vj_ds41_idx_tail_fused_cpu(fa);
        // ---------------- unfused reference ----------------
        std::vector<uint8_t> clq_r(pool_dim, 0), cls_r(pool_dim / 32 * 4, 0);
        std::vector<float> ik_r(idx_dim, 0), ikn_r(idx_dim, 0);
        if (has_pool) {
            vj_ds41_cpu_pool(cv.data(), cg.data(), norm_w.data(), pool_ref.data(), lat_ref.data(), pos, ratio, pool_dim, 1e-20f);
            const auto q = quant_q8_ref(lat_ref);
            std::memcpy(clq_r.data(), q.data(), pool_dim);
            std::memcpy(cls_r.data(), q.data() + pool_dim, pool_dim / 32 * 4);
            tb::TrunkGemvBArgs g{};
            g.w = fa.w_ak; g.ws = fa.ws_ak; g.x = reinterpret_cast<uint64_t>(clq_r.data());
            g.xs = reinterpret_cast<uint64_t>(cls_r.data()); g.y = reinterpret_cast<uint64_t>(ik_r.data());
            g.rows = rows_ak; g.cols = cols_ak; g.format = tb::kQ8;
            tb::vj_ds41_trunk_gemv_b_cpu(g, tb::vj_ds41_trunk_gemv_b_grid(rows_ak));
            vjds41spec::RmsQuantArgs ra{};
            ra.x = reinterpret_cast<uint64_t>(ik_r.data()); ra.w = fa.k_norm;
            ra.out = reinterpret_cast<uint64_t>(ikn_r.data()); ra.cols = idx_dim; ra.mode = 2; ra.eps = 1e-20f;
            vjrmsq::vj_ds41_rms_quant_cpu(ra);
            const uint32_t rpos = pos + 1u - ratio;
            vj_ds41_cpu_rope_tail(ikn_r.data(), 1, idx_dim, rpos, rope.data(), 1);
            vj_ds41_cpu_fp4_row_fast(ikn_r.data(), ikey_ref.data() + size_t(row) * idx_dim, 1, idx_dim, 0, 0);
            vj_ds41_cpu_rope_tail(lat_ref.data(), 1, pool_dim, rpos, rope.data(), 1);
            vj_ds41_cpu_fp4_row_fast(lat_ref.data(), reinterpret_cast<uint8_t*>(cmp_ref.data()) + size_t(row) * 288u,
                                     1, pool_dim, 1, 0);
        }
        std::vector<float> iqf_r(size_t(idx_heads) * idx_dim, 0), score_r(n_max, 0.0f);
        vj_ds41_cpu_fp4_row_fast(iq.data(), iqf_r.data(), idx_heads, idx_dim, 0, 0);
        vj_ds41_cpu_idx_score(iqf_r.data(), ikey_ref.data(), iw.data(), score_r.data(), n, idx_heads, idx_dim);
        vj_ds41_cpu_idx_select_fast(score_r.data(), reinterpret_cast<int32_t*>(sel_ref.data()),
                                    mask_ref.data(), n, flags, 8u, 2048u);
        // ---------------- compare bit-exact ----------------
        if (has_pool) {
            CHECK(samef(pool_state, pool_ref));
            CHECK(samef(lat_f, lat_ref));
            CHECK(sameb(clq_f, clq_r));
            CHECK(sameb(cls_f, cls_r));
            CHECK(samef(ik_f, ik_r));
            CHECK(samef(ikn_f, ikn_r));
            CHECK(samef(ikey_f, ikey_ref));
            CHECK(samef(cmp_f, cmp_ref));
        }
        CHECK(samef(iqf_f, iqf_r));
        CHECK(samef(score_f, score_r));
        CHECK(sameb(sel_f, sel_ref));
        CHECK(sameb(mask_f, mask_ref));
        lat_b = lat_f;
    }
}

}  // namespace

// Small helper avoids depending on the private object-name constant in dispatch.cpp.

int main() {
    test_env_toggle();
    test_plan_shard_and_tail();
    test_engram_shard_math();
    test_front_parity();
    test_tail_parity(true);
    test_tail_parity(false);
    if (fails) { std::printf("test_ds41_engram_shard_tail_cpu: %d FAILED\n", fails); return 1; }
    std::puts("test_ds41_engram_shard_tail_cpu: PASS");
    return 0;
}
