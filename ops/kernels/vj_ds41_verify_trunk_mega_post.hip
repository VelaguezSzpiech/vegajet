// SPDX-License-Identifier: AGPL-3.0-only
#include "vj_ds41_verify_trunk_mega.hpp"
#include "vj_ds41_verify_wob_ar_v6.hpp"
#define VJ_AR_V5_BODY_ONLY
#include "vj_ds41_verify_ar_post_v5.hip"
#undef VJ_AR_V5_BODY_ONLY

// One resident WG owns the entire 128-column tile, including publication.
// Aligned TP uses 3/2/3 groups; the default 3/4/3 adds one more strip.
extern "C" __global__ __launch_bounds__(1024, 1)
    __attribute__((amdgpu_num_vgpr(48))) void vj_ds41_verify_trunk_mega_post(const vjwar6::Args f) {
#if defined(__HIP_DEVICE_COMPILE__)
    using namespace vjwar6;
    const auto& a = f.ar;
    const auto& d = f.d;
    const uint32_t max_m = a.M == 1u ? 1u : (a.M <= narrow::kMaxM ? narrow::kMaxM : kMaxM);
    if (!supported(f, max_m) || (d.cols != 2048 && d.cols != 3072 && d.cols != 4096) ||
        gridDim.x != kTiles || blockDim.x != kThreads) return;
    const unsigned t = threadIdx.x, tile = blockIdx.x, row = tile * kRows + t / 8;
    constexpr unsigned F = vjdensev3::kW4A4;
    union Tile {
        vjdensev3::Stage<6, F> narrow;
        vjdensev3::Stage<12, F> wide;
        float partial[kMaxM * kRows];
    };
    __shared__ Tile storage;
    __shared__ v5::Weights mix[4 * kMaxM];
    __shared__ unsigned ok;
    if (!t) ok = 1;
    auto store = [&](unsigned m, float acc) {
        float y = vjtm::reduce(acc);
        if (!(t % 8)) {
            vjdensev3::tb_store_f32(d.y_a, row + m * b::kDim, y);
            storage.partial[m * kRows + t / 8] = y;
        }
    };
    if (a.M == 1) {
        float y = d.cols == 2048 ? vjtm::strip<false, 8>(d, false, row, 0, 0, 0.f, t % 8)
                                 : vjtm::strip<false, 12>(d, false, row, 0, 0, 0.f, t % 8);
        if (d.cols == 4096) y = vjtm::strip<false, 4>(d, false, row, 0, 96, y, t % 8);
        store(0, y);
    } else if (a.M == 2) {
        // Two tokens still fit a direct paired burst, without LDS barriers.
        float y = 0.f;
        float x = vjtm::strip<false, 8, true>(d, false, row, 0, 0, 0.f, t % 8, &y);
        if (d.cols >= 3072) x = vjtm::strip<false, 4, true>(d, false, row, 0, 64, x, t % 8, &y);
        if (d.cols == 4096) x = vjtm::strip<false, 4, true>(d, false, row, 0, 96, x, t % 8, &y);
        store(0, x);
        store(1, y);
    } else if (a.M <= 6) vjtm::project<6, F>(d, storage.narrow, false, row, store);
    else vjtm::project<12, F>(d, storage.wide, false, row, store);
    const unsigned mk = t - (kThreads - 64);
    if (mk < 4 * a.M) mix[mk] = v5::weights(vjgc<float>(a.comb), vjgc<float>(a.post), mk);
    __syncthreads();
    if (t < a.M * v5::pushes) push_rows(a, tile, t, storage.partial);
    const bool ready = v5_publish_wait<false>(a, tile, t, &ok);
    v5::finish_opt_t<false, kThreads>(a, tile, t, ready, mix);
#endif
    __builtin_amdgcn_s_waitcnt(0);
}
