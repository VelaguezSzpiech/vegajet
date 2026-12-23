// SPDX-License-Identifier: AGPL-3.0-only
// Replay the fused whole-head W4A4 projection and RoPE/ring seam against
// trunk_gemv_b -> rope_tail_multi -> ring encoding. No runtime or device.
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_attn_chain.hip"
#include "ops/kernels/vj_ds41_csa.hip"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace vjds41trunk_b;
using namespace vjds41spec;
template<class T> uint64_t va(T* p) { return reinterpret_cast<uintptr_t>(p); }
template<class T> bool exact(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

bool run(uint32_t heads, uint32_t pos, uint32_t side_tasks) {
    constexpr uint32_t D = 512, cols = 1280, nb = cols / 32, slots = 128, stride = 528;
    const uint32_t rows = heads * D;
    std::mt19937 rng(0x4131 + heads + pos);
    std::vector<uint8_t> w(size_t(rows) * cols / 2), x(cols / 2);
    std::vector<uint16_t> ws(size_t(rows) * nb);
    std::vector<float> xs(nb * 2), ref_q(rows), got_q(rows, NAN);
    for (auto& b : w) b = static_cast<uint8_t>(rng());
    for (auto& b : x) b = static_cast<uint8_t>(rng());
    for (auto& h : ws) h = uint16_t(0x2800 + rng() % 0x900);
    for (auto& s : xs) s = float(1 + rng() % 320) / 4096.0f;
    std::array<float, 32> freq;
    for (uint32_t pair = 0; pair < 32u; ++pair)
        freq[pair] = std::pow(side_tasks ? 160000.0f : 10000.0f, -float(pair) / 32.0f);

    TrunkGemvBArgs q{va(w.data()), va(ws.data()), va(x.data()), va(xs.data()), va(ref_q.data()), rows, cols, kW4A4, 0, 0};
    vj_ds41_trunk_gemv_b_cpu(q, 0);
    std::vector<float> ref_side[4], got_side[4];
    RopeMultiArgs ref_rope{};
    AttnChainArgs a{q.w, q.ws, q.x, q.xs, va(got_q.data()), rows, cols, {}};
    auto& rr = a.ring;
    rr.rope.n = side_tasks + 1u; rr.ring_task = side_tasks;
    rr.m = 1; rr.D = D; rr.start_pos = pos; rr.ring_slots = slots; rr.fmt = 1;
    for (uint32_t t = 0; t < rr.rope.n; ++t) {
        const bool ring = t == rr.ring_task;
        const uint32_t n = ring || t != 0 ? 1 : 32;
        const uint32_t d = ring || t == 2 ? D : 128;
        rr.rope.rows[t] = ref_rope.rows[t] = n;
        rr.rope.dim[t] = ref_rope.dim[t] = d;
        rr.rope.pos[t] = ref_rope.pos[t] = !ring && t > 0 ? pos + 1u - 4u : pos;
        rr.rope.sign[t] = ref_rope.sign[t] = 1;
        rr.rope.table[t] = ref_rope.table[t] = va(freq.data());
        ref_side[t].resize(n * d);
        for (auto& v : ref_side[t]) v = float(int(rng() % 2001) - 1000) / 256.0f;
        got_side[t] = ref_side[t];
        ref_rope.x[t] = va(ref_side[t].data());
        rr.rope.x[t] = va(got_side[t].data());
    }
    const uint32_t qi = rr.rope.n;
    ref_rope.n = qi + 1u; ref_rope.x[qi] = va(ref_q.data()); ref_rope.table[qi] = va(freq.data());
    ref_rope.rows[qi] = heads; ref_rope.dim[qi] = D; ref_rope.pos[qi] = pos; ref_rope.sign[qi] = 1u;
    if (vj_ds41_cpu_rope_tail_multi(ref_rope)) return false;

    // Preserve all other ring slots and use the separately specified BF16-rounding window encoder.
    std::vector<uint8_t> ref_ring(slots * stride, 0x35), got_ring = ref_ring;
    std::array<float, D> kv;
    for (uint32_t i = 0; i < D; ++i) kv[i] = vj_csa::bf16_round(ref_side[rr.ring_task][i]);
    vj_csa::window_encode_row(kv.data(), ref_ring.data() + pos % slots * stride, D);
    rr.ring_dst = va(got_ring.data());
    if (attn_chain_cpu(a)) return false;

    float max_abs = 0.0f;
    for (uint32_t i = 0; i < rows; ++i) {
        if (!std::isfinite(got_q[i])) return false;
        max_abs = std::max(max_abs, std::fabs(got_q[i] - ref_q[i]));
    }
    bool side_exact = true;
    for (uint32_t t = 0; t < rr.rope.n; ++t) side_exact &= exact(ref_side[t], got_side[t]);
    const bool ring_exact = exact(ref_ring, got_ring);
    const bool q_exact = exact(ref_q, got_q);
    // Negative control: overwrite a nonzero-position tail with a skipped rotation, then damage one ring code.
    if (pos) {
        TrunkGemvBArgs raw = q; raw.y = va(got_q.data());
        vj_ds41_trunk_gemv_b_cpu(raw, 0);
        if (exact(ref_q, got_q)) return false;
    }
    got_ring[pos % slots * stride + 7] ^= 0x01u;
    if (exact(ref_ring, got_ring)) return false;
    std::printf("heads=%u pos=%u side_tasks=%u Q max_abs=%g exact=%d; side exact=%d ring exact=%d\n",
                heads, pos, side_tasks, max_abs, q_exact, side_exact, ring_exact);
    return max_abs <= 1e-5f && q_exact && side_exact && ring_exact;
}
} // namespace

int main() {
    return run(64, 0, 0) && run(22, 127, 3) && run(21, 128, 1) && run(64, 65535, 3) ? 0 : 1;
}
