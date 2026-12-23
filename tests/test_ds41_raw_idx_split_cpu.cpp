// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa.hip"
#define VJ_DS41_RAW_IDX_CPU_EMU 1
#include "ops/kernels/vj_ds41_raw_idx_score_select.hip"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
namespace {
int fails = 0, cases = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)
uint64_t va(const void* p) { return reinterpret_cast<uint64_t>(p); }
// The raw plan above 512 rows: query FP4 image + one group per row + select (VJ_DS41_RAW_IDX_FUSE=0) must select what the merged launch
// selects, on the packed key rows (VJ_DS41_IKEY_MXFP4=1) the engine keeps. `distinct` key rows only: most scores are ties.
void run_split(uint32_t cv, uint32_t flags, uint32_t distinct, uint32_t seed) {
    const uint32_t heads = 32, dim = 128, rb = vj_csa::ikey_mx4_row_bytes(dim), n = std::max(cv, 512u);
    std::mt19937 rng(seed * 7919u + cv + flags);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> raw(size_t(heads) * dim), iq_a(raw.size(), 1.f), iq_b(raw.size(), 2.f), key(size_t(distinct) * dim), iw(heads);
    for (auto* v : {&raw, &key, &iw}) for (auto& x : *v) x = nd(rng);
    std::vector<uint8_t> img(size_t(distinct) * rb), ikey(size_t(n) * rb), mask_a(n, 0xA5), mask_b;
    for (uint32_t i = 0; i < distinct; ++i) vj_csa::ikey_mx4_pack_row(key.data() + size_t(i) * dim, img.data() + size_t(i) * rb, dim);
    for (uint32_t i = 0; i < n; ++i) std::memcpy(ikey.data() + size_t(i) * rb, img.data() + size_t(rng() % distinct) * rb, rb);
    if (flags & 2u) for (auto& m : mask_a) m = rng() % 100u < 55u;
    mask_b = mask_a;
    std::vector<float> score_a(n, -1.f), score_b(n, -2.f);
    std::vector<int32_t> sel_a(512, -7), sel_b(512, -9);
    vj_ds41_cpu_fp4_row_fast(raw.data(), iq_a.data(), heads, dim, 0, 0);
    vj_ds41_cpu_idx_score_mx4(iq_a.data(), ikey.data(), iw.data(), score_a.data(), cv, heads, dim);
    vj_ds41_cpu_idx_select_fast(score_a.data(), sel_a.data(), mask_a.data(), cv, flags, 8u, 2048u);
    vjrawidx::Args a{};
    a.iq = va(iq_b.data()); a.ikey = va(ikey.data()); a.iw = va(iw.data()); a.score = va(score_b.data()); a.sel = va(sel_b.data());
    a.cand_mask = va(mask_b.data()); a.iq_raw = va(raw.data()); a.n = cv; a.heads = heads; a.dim = dim;
    a.flags = flags | vjrawidx::kSelFuseFp4 | vjrawidx::kSelIkeyMx4; a.block_size = 8; a.topk_blocks = 2048;
    vj_ds41_raw_idx_score_select_cpu(a);
    ++cases;
    CHECK(sel_a == sel_b);
    CHECK(mask_a == mask_b);
    if (cv > 512u) CHECK(!std::memcmp(score_a.data(), score_b.data(), size_t(cv) * 4u));
}

}  // namespace
int main() {
    for (uint32_t cv : {511u, 512u, 513u, 1500u, 3000u, 32767u, 32768u})
        for (uint32_t flags : {0u, 1u, 2u})
            for (uint32_t distinct : {1u, 7u, 40000u}) run_split(cv, flags, distinct, 11u + distinct);
    std::puts("separate scorer and selector = merged launch at 511 512 513 1500 3000 32767 32768, with 1 / 7 / 40000 distinct rows");
    std::printf("%d cases, %d failed\n", cases, fails);
    return fails ? 1 : 0;
}
