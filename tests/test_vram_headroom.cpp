// SPDX-License-Identifier: AGPL-3.0-only
// core/vram_headroom: the per-GPU context reserve matches the sizes core/vm_engine.cpp allocates, a gated
// hyper-connection plan keeps whole KV heads and bounds its context at indexer.top_k, max_context inverts the reserve,
// and the 88 GiB three-card cap holds.
#include "core/vram_headroom.hpp"

#include <cstdio>
#include <string>

namespace bp = vegajet::blueprint;
namespace hr = vegajet::headroom;
int g_fail = 0;
void check(bool ok, const char* what, const std::string& d = {}) {
    std::printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", what, d.empty() ? "" : " -- ", d.c_str());
    if (!ok) ++g_fail;
}

int main() {
    bp::Description d;
    d.dims.n_layers = 4;
    d.dims.n_q_heads = 8;
    d.dims.n_kv_heads = 4;
    d.dims.head_dim = 128;
    d.dims.d_model = 1024;
    d.mixer.assign(4, bp::Mixer::Gqa);
    {
        const auto r = hr::context_reserve(d, 1000, 2);
        // per layer: K + V, 2 kv heads per rank, FP16
        check(r.kv_bytes == 4ull * 2 * 1000 * 2 * 128 * 2 && r.fixed_state == 0 && r.ctx == 1000,
              "GQA: K + V FP16 per token for this rank's share of the KV heads", std::to_string(r.kv_bytes));
        check(r.total() == r.kv_bytes + hr::kScratchBytes, "total = state + scratch");
    }
    // gated hyper-connections: replicated mixer (whole KV heads), dense attention bounded at indexer.top_k
    d.dims.hc_streams = 4;
    d.dims.hc_rank = 64;
    d.dims.idx_top_k = 2048;
    {
        const auto r = hr::context_reserve(d, 1u << 20, 3);
        check(r.ctx == 2048 && r.kv_bytes == 4ull * 2 * 2048 * 4 * 128 * 2,
              "a gated-HC plan keeps every KV head and sizes for indexer.top_k", std::to_string(r.ctx));
    }
    d.dims.hc_streams = 1;
    d.dims.hc_rank = 0;
    // MLA latent cache + GDN constant state
    d.mixer = {bp::Mixer::Mla, bp::Mixer::Gdn, bp::Mixer::Mla, bp::Mixer::Gdn};
    d.dims.kv_lora = 512;
    d.dims.qk_rope = 64;
    d.dims.gdn_v_heads = 32;
    d.dims.gdn_k_groups = 16;
    d.dims.gdn_v_dim = 128;
    d.dims.gdn_k_dim = 128;
    d.dims.conv_kernel = 4;
    {
        const auto a = hr::context_reserve(d, 4096, 3), b = hr::context_reserve(d, 8192, 3);
        check(a.kv_bytes == 2ull * 4096 * (512 + 64) * 2, "MLA: latent + rotary key FP16 per token, not split", std::to_string(a.kv_bytes));
        check(a.fixed_state == b.fixed_state && a.fixed_state > 0 && b.kv_bytes == 2 * a.kv_bytes,
              "GDN state is independent of the context; the caches double with it");
        const uint64_t per_gpu = 30ull << 30, weights = 20ull << 30;
        const uint32_t m = hr::max_context(d, 3, per_gpu, weights);
        check(m > 0 && weights + hr::context_reserve(d, m, 3).total() <= per_gpu &&
                  (m == (1u << 20) || weights + hr::context_reserve(d, m + 1, 3).total() > per_gpu),
              "max_context is the largest context that fits", std::to_string(m));
        check(hr::max_context(d, 3, per_gpu, per_gpu) == 0, "no room for state: max_context 0");
    }
    check(hr::kTotalHbmCapBytes / 3 <= 30ull << 30, "the three-card cap leaves each 32 GiB MI50 at most 29.3 GiB");
    if (g_fail) {
        std::printf("test_vram_headroom: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_vram_headroom: all checks passed\n");
    return 0;
}
