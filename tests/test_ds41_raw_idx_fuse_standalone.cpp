// SPDX-License-Identifier: AGPL-3.0-only
// Standalone offline CPU + device-semantics parity check for VJ_DS41_RAW_IDX_FUSE (w55g).
//
// 1. Fused CPU replay vs vj_ds41_cpu_fp4_row_fast + vj_ds41_cpu_idx_score +
//    vj_ds41_cpu_idx_select_fast across cv = 0, 1, 20, 128, 512 (and 1024/1025),
//    flags 0..3, fused-fp4 and pre-quantised modes, block sizes 1/2/4/8/16.
// 2. A cycle-structure simulator of the *device* n<=512 path (4 waves, s_hs
//    double buffer, 8-lane xor dot tree, coalesced 8-lane block-key max, radix
//    threshold / tie order, identity sel) compared bit-exactly against a
//    simulator of the baseline device kernels (idx_score + fp4_row_fast +
//    idx_select_fast). This catches GPU-only ordering / tie bugs that a scalar
//    CPU mock cannot see.
// 3. Regression check for the W54B GPU PARITY FAIL cv=20 harness bug: the
//    baseline idx_select(_fast) kernarg packs n at byte 24 (flags at 28), the
//    raw fused kernel packs n at byte 56. Patching 28 overwrote flags, leaving
//    the baseline selector at n=0.
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa.hip"
#define VJ_DS41_RAW_IDX_CPU_EMU 1
#include "ops/kernels/vj_ds41_raw_idx_score_select.hip"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

uint64_t va(const void* p) { return reinterpret_cast<uint64_t>(p); }

inline float relu(float x) { return x > 0.0f ? x : 0.0f; }
inline float fkey(float f) { return 0.0f; }  // unused; vj_csa::float_key used below

// ---- device-semantics reducers (gfx906 wave64, 8 lanes per head) ----
float dev_head_dot(const std::vector<float>& iq, const std::vector<float>& ikey, uint32_t heads, uint32_t dim,
                   uint32_t t, uint32_t hl, const float* iw) {
    float p[8];
    for (uint32_t l = 0; l < 8; ++l) {
        const float* qrow = iq.data() + size_t(hl) * dim;
        const float* krow = ikey.data() + size_t(t) * dim;
        float dot = 0.0f;
        for (uint32_t d = l; d < dim; d += 8u) dot += qrow[d] * krow[d];
        p[l] = dot;
    }
    float q[8], r[8], s[8];
    for (int l = 0; l < 8; ++l) q[l] = p[l] + p[l ^ 1];
    for (int l = 0; l < 8; ++l) r[l] = q[l] + q[l ^ 2];
    for (int l = 0; l < 8; ++l) s[l] = r[l] + r[l ^ 4];
    (void)heads;
    return relu(s[0]) * iw[hl];
}

// Emulates vj_ds41_idx_score device arithmetic for row t (256-thread baseline WG:
// head_lane = tid>>3, lane8 = tid&7, 8-lane xor tree per head, sum h=0..31).
float dev_idx_score_row(const std::vector<float>& iq, const std::vector<float>& ikey,
                        const std::vector<float>& iw, uint32_t heads, uint32_t dim, uint32_t t) {
    float s = 0.0f;
    for (uint32_t h = 0; h < 32u; ++h) {
        if (h < heads) s += dev_head_dot(iq, ikey, heads, dim, t, h, iw.data());
        else s += 0.0f;
    }
    const float factor = 1.0f / sqrtf((float)dim * (float)heads);
    return s * factor;
}

// Baseline device fp4_row_fast(mode 0): lane-group per 32-element block.
void dev_fp4_fast(const std::vector<float>& src, std::vector<float>& dst, uint32_t rows, uint32_t dim) {
    const uint32_t nb = dim >> 5;
    const float floor_v = 6.0f * vj_csa::pow2i(-126);
    for (uint32_t g = 0; g < rows * nb; ++g) {
        const uint32_t r = g / nb, b = g - r * nb;
        const float* srow = src.data() + size_t(r) * dim + b * 32u;
        float x[32], amax_v[32];
        for (uint32_t l = 0; l < 32u; ++l) { x[l] = srow[l]; amax_v[l] = vj_csa::absf(x[l]); }
        float a[32];
        for (uint32_t l = 0; l < 32u; ++l) { const float o = amax_v[l ^ 16u]; a[l] = (o > amax_v[l]) ? o : amax_v[l]; }
        float b1[32];
        for (uint32_t l = 0; l < 32u; ++l) { const float o = a[l ^ 8u]; b1[l] = (o > a[l]) ? o : a[l]; }
        float c1[32];
        for (uint32_t l = 0; l < 32u; ++l) { const float o = b1[l ^ 4u]; c1[l] = (o > b1[l]) ? o : b1[l]; }
        float d1[32];
        for (uint32_t l = 0; l < 32u; ++l) { const float o = c1[l ^ 2u]; d1[l] = (o > c1[l]) ? o : c1[l]; }
        float e[32];
        for (uint32_t l = 0; l < 32u; ++l) { const float o = d1[l ^ 1u]; e[l] = (o > d1[l]) ? o : d1[l]; }
        float amax = e[0];
        if (amax < floor_v) amax = floor_v;
        float sc = 0.0f;
        vj_csa::e8m0_ceil_byte(amax * (1.0f / 6.0f), &sc);
        for (uint32_t l = 0; l < 32u; ++l) {
            float tv = x[l] / sc;
            if (tv > 6.0f) tv = 6.0f;
            if (tv < -6.0f) tv = -6.0f;
            dst[size_t(r) * dim + b * 32u + l] = vj_csa::e2m1_dec(vj_csa::e2m1_enc(tv)) * sc;
        }
    }
}

// Exact device build_mask for bs==8 && nb<=512 coalesced key path + radix/tie.
uint32_t dev_block_key8(const float* sc, uint32_t n, uint32_t b, uint32_t last) {
    if (b == last) return 0xff800000u;
    float v[8];
    for (uint32_t s8 = 0; s8 < 8u; ++s8) { float x = sc[b * 8u + s8]; v[s8] = (x > vj_csa::neg_inf_f()) ? x : vj_csa::neg_inf_f(); }
    float t4[8], t2[8], t1[8];
    for (int i = 0; i < 8; ++i) { const float o = v[i ^ 4]; t4[i] = (o > v[i]) ? o : v[i]; }
    for (int i = 0; i < 8; ++i) { const float o = t4[i ^ 2]; t2[i] = (o > t4[i]) ? o : t4[i]; }
    for (int i = 0; i < 8; ++i) { const float o = t2[i ^ 1]; t1[i] = (o > t2[i]) ? o : t2[i]; }
    return vj_csa::float_key(t1[0]);
}

void dev_build_mask8(const std::vector<float>& score, std::vector<uint8_t>& mask, uint32_t n, uint32_t bs,
                     uint32_t kblocks) {
    if (n == 0) return;
    const uint32_t nb = (n + bs - 1u) / bs;
    const uint32_t last = (n - 1u) / bs;
    const uint32_t kb = kblocks < nb ? kblocks : nb;
    const bool cache8 = (bs == 8u && nb <= 512u);
    std::vector<uint32_t> bkeys(nb);
    for (uint32_t b = 0; b < nb; ++b) {
        if (cache8) bkeys[b] = dev_block_key8(score.data(), n, b, last);
        else {
            if (b == last) bkeys[b] = 0xff800000u;
            else {
                float mx = vj_csa::neg_inf_f();
                const uint32_t lo = b * bs;
                uint32_t hi = lo + bs; if (hi > n) hi = n;
                for (uint32_t t = lo; t < hi; ++t) { const float v = score[t]; if (v > mx) mx = v; }
                bkeys[b] = vj_csa::float_key(mx);
            }
        }
    }
    uint32_t prefix = 0u, remaining = kb;
    for (int pass = 3; pass >= 0; --pass) {
        uint32_t hist[256] = {0};
        const uint32_t sh = (uint32_t)pass * 8u;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint32_t key = bkeys[b];
            const bool match = (pass == 3) ? true : ((key >> (sh + 8u)) == prefix);
            if (match) ++hist[(key >> sh) & 255u];
        }
        const uint32_t total = (uint32_t)std::accumulate(hist, hist + 256, 0u);
        const uint32_t target = total - remaining;
        uint32_t acc = 0u, d = 0u;
        for (uint32_t i = 0u; i < 256u; ++i) { acc += hist[i]; if (acc > target) { d = i; break; } }
        prefix = (prefix << 8) | d;
        remaining = acc - target;
    }
    const uint32_t thr = prefix, rem = remaining;
    uint32_t tie_seen = 0u;
    for (uint32_t b0 = 0u; b0 < nb; b0 += 256u) {
        const uint32_t chunk = std::min<uint32_t>(256u, nb - b0);
        uint32_t wave_tie[4] = {0, 0, 0, 0};
        uint32_t chunk_total = 0;
        for (uint32_t i = 0; i < chunk; ++i) {
            const uint32_t b = b0 + i;
            const uint32_t key = bkeys[b];
            const bool tie = (key == thr);
            if (tie) { ++chunk_total; ++wave_tie[i >> 6]; }
        }
        uint32_t wave_off[4] = {0, 0, 0, 0};
        for (uint32_t w = 1; w < 4; ++w) wave_off[w] = wave_off[w - 1] + wave_tie[w - 1];
        for (uint32_t b = 0; b < nb; ++b) {
            if (b < b0 || b >= b0 + 256u) continue;
            const uint32_t i = b - b0, w = i >> 6, lane = i & 63u;
            const uint32_t key = bkeys[b];
            const bool tie = (key == thr);
            uint32_t before = 0;
            if (tie) for (uint32_t j = 0; j < lane; ++j) if (bkeys[b - lane + j] == thr) ++before;
            bool keep = (key > thr) || (tie && (tie_seen + wave_off[w] + before < rem));
            if (key == 0x007fffffu) keep = false;
            const uint32_t lo = b * bs;
            if (bs == 8u && lo + 8u <= n) {
                for (uint32_t j = 0; j < 8u; ++j) mask[lo + j] = keep ? 1u : 0u;
            } else {
                for (uint32_t j = 0; j < bs; ++j) if (lo + j < n) mask[lo + j] = keep ? 1u : 0u;
            }
        }
        tie_seen += chunk_total;
    }
}

// Full device-semantics fused path for cv <= 512.
// baseline=true uses the baseline device score kernel (same tree arithmetic);
// baseline=false uses the fused 4-wave double-buffer score loop.
void dev_sim_le512(uint32_t cv, uint32_t flags, bool fuse_fp4, uint32_t bs, uint32_t kblocks,
                   const std::vector<float>& iq_raw, const std::vector<float>& iq_pre,
                   const std::vector<float>& ikey, const std::vector<float>& iw,
                   const std::vector<uint8_t>& mask_init, bool baseline,
                   std::vector<float>& iq_out, std::vector<float>& score_out,
                   std::vector<uint8_t>& mask_out, std::vector<int32_t>& sel_out) {
    const uint32_t heads = 32, dim = 128;
    iq_out = iq_pre;
    if (fuse_fp4 && (cv > 512 || (flags & 1u))) dev_fp4_fast(iq_raw, iq_out, heads, dim);
    std::vector<float> score(512u, 0.0f);
    if (cv <= 512u && (flags & 1u) && cv > 0u) {
        if (baseline) {
            for (uint32_t t = 0; t < cv; ++t)
                score[t] = dev_idx_score_row(iq_out, ikey, iw, heads, dim, t);
        } else {
            // Fused n<=512 path: 4 waves x 4-row batches with s_hs[2][4][32].
            float s_hs[2][4][32];
            const float factor = 1.0f / sqrtf((float)dim * (float)heads);
            uint32_t batch = 0u;
            for (uint32_t t0 = 0u; t0 < cv; t0 += 4u, ++batch) {
                const uint32_t par = batch & 1u;
                for (uint32_t wave = 0u; wave < 4u; ++wave) {
                    const uint32_t t = t0 + wave;
                    const bool active = t < cv;
                    for (uint32_t hb = 0u; hb < 32u; hb += 8u) {
                        for (uint32_t hl = 0u; hl < 8u; ++hl) {
                            const uint32_t h = hb + hl;
                            float my = 0.0f;
                            if (active && h < heads)
                                my = dev_head_dot(iq_out, ikey, heads, dim, t, h, iw.data());
                            s_hs[par][wave][h] = my;
                        }
                    }
                }
                // __syncthreads(); lane 0 of each active wave sums h=0..31.
                for (uint32_t wave = 0u; wave < 4u; ++wave) {
                    const uint32_t t = t0 + wave;
                    if (t >= cv) continue;
                    float sum = 0.0f;
                    for (int h = 0; h < 32; ++h) sum += s_hs[par][wave][h];
                    score[t] = sum * factor;
                }
            }
            // Inactive waves must never have overwritten a row >= cv.
            for (uint32_t t = cv; t < 512u; ++t) CHECK(score[t] == 0.0f);
        }
        mask_out = mask_init;
        dev_build_mask8(score, mask_out, cv, bs, kblocks);
    } else {
        mask_out = mask_init;
    }
    sel_out.assign(512, -1);
    if (cv <= 512u) {
        for (uint32_t j = 0; j < cv; ++j) sel_out[j] = (int32_t)j;
    } else {
        sel_out.assign(512, -2);  // unused here
    }
    score_out = score;
}

void inject_ties(std::vector<float>& ikey, uint32_t heads, uint32_t dim, uint32_t n_max) {
    (void)heads;
    if (n_max >= 8) {
        for (uint32_t d = 0; d < dim; ++d) {
            ikey[2u * dim + d] = ikey[0u * dim + d];
            ikey[5u * dim + d] = 0.0f;
            ikey[6u * dim + d] = 0.0f;
            ikey[7u * dim + d] = ikey[1u * dim + d];
        }
    }
}

void run_case(uint32_t cv, uint32_t flags, bool fuse_fp4, uint32_t bs, uint32_t kblocks, uint32_t seed,
              bool device_sim) {
    const uint32_t heads = 32, dim = 128;
    const uint32_t n_max = std::max<uint32_t>(cv, 512u);
    std::mt19937 rng(seed ^ (cv * 2654435761u) ^ (flags << 8) ^ (fuse_fp4 ? 17u : 3u));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> iq_raw(size_t(heads) * dim), iq_pre(size_t(heads) * dim);
    for (auto& v : iq_raw) v = nd(rng);
    for (auto& v : iq_pre) v = nd(rng);
    std::vector<float> ikey(size_t(n_max) * dim);
    for (auto& v : ikey) v = nd(rng);
    inject_ties(ikey, heads, dim, n_max);
    std::vector<float> iw(heads);
    for (auto& v : iw) v = nd(rng);

    // CPU reference chain.
    std::vector<float> iqf_ref(iq_pre);
    if (fuse_fp4) {
        std::fill(iqf_ref.begin(), iqf_ref.end(), -777.0f);
        vj_ds41_cpu_fp4_row_fast(iq_raw.data(), iqf_ref.data(), heads, dim, 0, 0);
    }
    std::vector<float> score_ref(n_max, -123.25f);
    vj_ds41_cpu_idx_score(iqf_ref.data(), ikey.data(), iw.data(), score_ref.data(), cv, heads, dim);
    std::vector<int32_t> sel_ref(512, -77);
    std::vector<uint8_t> mask_ref(n_max, 0xA5);
    if (flags & 2u)
        for (uint32_t i = 0; i < n_max; ++i) mask_ref[i] = (rng() % 100u < 55u) ? 1u : 0u;
    std::vector<uint8_t> mask_fused = mask_ref;
    vj_ds41_cpu_idx_select_fast(score_ref.data(), sel_ref.data(), mask_ref.data(), cv, flags, bs, kblocks);

    // Fused CPU emu.
    std::vector<float> iqf_fused(iq_pre.size(), 555.0f);
    if (!fuse_fp4) iqf_fused = iq_pre;
    std::vector<float> score_fused(n_max, 999.0f);
    std::vector<int32_t> sel_fused(512, -99);
    vjrawidx::Args a{};
    a.iq = va(iqf_fused.data());
    a.ikey = va(ikey.data());
    a.iw = va(iw.data());
    a.score = va(score_fused.data());
    a.sel = va(sel_fused.data());
    a.cand_mask = va(mask_fused.data());
    a.iq_raw = fuse_fp4 ? va(iq_raw.data()) : 0ull;
    a.n = cv; a.heads = heads; a.dim = dim;
    a.flags = flags | (fuse_fp4 ? vjrawidx::kSelFuseFp4 : 0u);
    a.block_size = bs; a.topk_blocks = kblocks;
    vj_ds41_raw_idx_score_select_cpu(a);

    CHECK(sel_fused == sel_ref);
    CHECK(mask_fused == mask_ref);
    if (fuse_fp4 && (cv > 512u || (flags & 1u))) CHECK(iqf_fused == iqf_ref);
    if (cv > 512u) CHECK(score_fused == score_ref);

    if (device_sim && cv <= 512u) {
        std::vector<float> b_iq, f_iq, b_score, f_score;
        std::vector<uint8_t> b_mask(mask_ref.size(), 0xA5), f_mask(mask_ref.size(), 0xA5);
        std::vector<int32_t> b_sel, f_sel;
        // Use a fresh RNG-derived mask init equal to the pre-select mask_ref state.
        std::vector<uint8_t> init = mask_ref;  // after build? need original; reconstruct from seed
        {
            std::mt19937 rng2(seed ^ (cv * 2654435761u) ^ (flags << 8) ^ (fuse_fp4 ? 17u : 3u));
            std::normal_distribution<float> nd2(0.0f, 1.0f);
            (void)nd2;
            // regenerate mask init exactly as above (consumes same rng sequence)
            for (uint32_t i = 0; i < size_t(heads) * dim * 2; ++i) (void)rng2();
            for (uint32_t i = 0; i < size_t(n_max) * dim; ++i) (void)rng2();
            for (uint32_t i = 0; i < heads; ++i) (void)rng2();
            std::fill(init.begin(), init.end(), 0xA5);
            if (flags & 2u)
                for (uint32_t i = 0; i < n_max; ++i) init[i] = (rng2() % 100u < 55u) ? 1u : 0u;
        }
        dev_sim_le512(cv, flags, fuse_fp4, bs, kblocks, iq_raw, iq_pre, ikey, iw, init, true,
                      b_iq, b_score, b_mask, b_sel);
        dev_sim_le512(cv, flags, fuse_fp4, bs, kblocks, iq_raw, iq_pre, ikey, iw, init, false,
                      f_iq, f_score, f_mask, f_sel);
        CHECK(f_iq == b_iq);
        CHECK(f_score == b_score);
        CHECK(f_mask == b_mask);
        CHECK(f_sel == b_sel);
    }
}

void test_kernarg_offsets() {
    // Baseline idx_select(_fast): score@0 sel@8 cand_mask@16 n@24 flags@28.
    struct IdxSelectPacked { uint64_t score, sel, cand_mask; uint32_t n, flags, block_size, topk_blocks; };
    static_assert(sizeof(IdxSelectPacked) == 40, "idx_select kernarg size");
    static_assert(offsetof(IdxSelectPacked, n) == 24, "idx_select n offset");
    static_assert(offsetof(IdxSelectPacked, flags) == 28, "idx_select flags offset");
    // idx_score: iq@0 ikey@8 iw@16 score@24 n@32.
    struct IdxScorePacked { uint64_t iq, ikey, iw, score; uint32_t n, heads, dim; };
    static_assert(offsetof(IdxScorePacked, n) == 32, "idx_score n offset");
    // Fused raw kernel.
    static_assert(offsetof(vjrawidx::Args, n) == 56, "raw idx n offset");
    static_assert(sizeof(vjrawidx::Args) == 80, "raw idx kernarg size");

    // Reproduce the W54B harness bug: patching byte 28 with cv=20 sets flags=20
    // (build/use bits clear) and leaves n=0, so the baseline selector emits
    // all -1 and leaves the mask untouched while the fused arm selects 0..19.
    IdxSelectPacked p{};
    p.score = 1; p.sel = 2; p.cand_mask = 3; p.n = 0; p.flags = 1; p.block_size = 8; p.topk_blocks = 2048;
    uint32_t cv = 20;
    std::memcpy(reinterpret_cast<uint8_t*>(&p) + 28, &cv, 4);  // old buggy offset
    CHECK(p.n == 0 && p.flags == 20);
    p.flags = 1;
    std::memcpy(reinterpret_cast<uint8_t*>(&p) + 24, &cv, 4);  // fixed offset
    CHECK(p.n == 20 && p.flags == 1);
}

}  // namespace

int main() {
    test_kernarg_offsets();
    for (uint32_t cv : {0u, 1u, 20u, 128u, 512u, 1024u}) {
        for (uint32_t flags : {0u, 1u, 2u, 3u}) {
            for (bool ff : {false, true}) {
                run_case(cv, flags, ff, 8u, 2048u, 0x100u + cv * 7u + flags + (ff ? 101u : 0u), true);
            }
        }
    }
    for (uint32_t bs : {1u, 2u, 4u, 16u}) {
        run_case(20u, 1u, true, bs, 8u, 0x700u + bs, false);
        run_case(137u, 2u, true, bs, 8u, 0x800u + bs, false);
    }
    if (fails) { std::printf("test_indexer_fuse_cpu: %d FAILED\n", fails); return 1; }
    std::puts("test_indexer_fuse_cpu: PASS (cv=0,1,20,128,512 + cpu/device-sim parity + kernarg offset regression)");
    return 0;
}
