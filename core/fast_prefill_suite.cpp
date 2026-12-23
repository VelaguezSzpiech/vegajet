// SPDX-License-Identifier: AGPL-3.0-only
#include "core/fast_prefill_suite.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace vegajet::fpsuite {

namespace {

// ---- environment levers, parsed once ---------------------------------------------------------------------------
bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return false;
    return !(v[0] == '0' && v[1] == '\0');
}

std::once_flag g_once;
bool g_fast_prefill = false;

void parse_env() {
    g_fast_prefill = env_flag("VJ_FAST_PREFILL");
}

// Byte count of a plane that must fit the kernels' 32-bit buffer offsets (VegaJet buffers are < 2 GiB by design).
bool plane_ok(uint64_t va, uint64_t bytes) {
    if (!va) return false;
    if (va >= (1ull << 31)) return false;
    return bytes == 0 || va + bytes <= (1ull << 32);
}

bool set_reason(std::string* why, const std::string& msg) {
    if (why) *why = msg;
    return false;
}

} // namespace

// ---- levers ----------------------------------------------------------------------------------------------------
bool fast_prefill() {
    std::call_once(g_once, parse_env);
    return g_fast_prefill;
}
void note_symbol_missing(const char* symbol) {
    static std::mutex mu;
    static std::vector<std::string> seen;
    const std::string s = symbol ? symbol : "";
    std::lock_guard<std::mutex> lock(mu);
    for (const std::string& n : seen)
        if (n == s) return;
    seen.push_back(s);
    std::fprintf(stderr,
                 "[vegajet] fast prefill: the loaded code objects do not export `%s`; that phase keeps the M = 1 "
                 "path\n",
                 s.c_str());
}

// ---- Q8 GEMM ---------------------------------------------------------------------------------------------------
Q8Desc make_q8_desc(const void* w_qs, const void* w_ds, const void* x_qs, const void* x_ds, void* y, uint32_t N,
                    uint32_t K, uint32_t M, uint32_t w_ld, uint32_t x_ld, uint32_t y_ld, bool wscale_bf16,
                    bool xscale_pair) {
    Q8Desc d{};
    d.w_qs = reinterpret_cast<uint64_t>(w_qs);
    d.w_ds = reinterpret_cast<uint64_t>(w_ds);
    d.x_qs = reinterpret_cast<uint64_t>(x_qs);
    d.x_ds = reinterpret_cast<uint64_t>(x_ds);
    d.y = reinterpret_cast<uint64_t>(y);
    d.N = N;
    d.K = K;
    d.M = M;
    d.w_ld = w_ld ? w_ld : K;
    d.x_ld = x_ld ? x_ld : K;
    d.wds_ld = (K / 32u) * 2u;
    d.wds_bstep = 2u;
    d.xds_ld = (K / 32u) * (xscale_pair ? 8u : 4u);
    d.xds_bstep = xscale_pair ? 8u : 4u;
    d.y_ld = y_ld ? y_ld : N;
    d.flags = wscale_bf16 ? kQ8FlagWScaleBf16 : 0u;
    return d;
}

namespace {

uint32_t q8_tile_m(uint32_t M) { return M <= 32u ? 32u : 64u; }

bool q8_check(const Q8Desc& d, Q8Variant v, std::string* why) {
    if (d.N == 0u) return set_reason(why, "q8: N == 0");
    if (d.M == 0u) return set_reason(why, "q8: M == 0");
    if (d.K == 0u || (d.K % 32u) != 0u) return set_reason(why, "q8: K is not a positive multiple of 32");
    if (d.w_ld < d.K || d.x_ld < d.K) return set_reason(why, "q8: a codes row stride is shorter than K");
    if (d.y_ld < d.N) return set_reason(why, "q8: y_ld < N");
    const uint32_t nb = d.K / 32u;
    if (d.wds_bstep != 2u || d.wds_ld < nb * 2u) return set_reason(why, "q8: weight scale plane layout");
    const uint32_t want = v == Q8Variant::kHalfScale ? 8u : 4u;
    if (d.xds_bstep != want || d.xds_ld < nb * want) return set_reason(why, "q8: activation scale plane layout");
    if (v == Q8Variant::kHalfScale && d.K != 2560u) return set_reason(why, "q8: the Q8_1_16 variant is cols == 2560");
    if (!plane_ok(d.w_qs, 0) || !plane_ok(d.w_ds, 0) || !plane_ok(d.x_qs, 0) || !plane_ok(d.x_ds, 0) ||
        !plane_ok(d.y, 0))
        return set_reason(why, "q8: a plane address is missing or outside the 32-bit buffer range");
    return true;
}

} // namespace

bool finish_launch(Launch* l, std::string* why) {
    if (!l) return set_reason(why, "launch: null");
    if (!l->symbol || !l->symbol[0]) return set_reason(why, "launch: no kernel symbol");
    if (l->wg_x == 0u) return set_reason(why, "launch: wg_x == 0");
    if (l->wgs_x == 0u) return set_reason(why, "launch: no workgroup");
    if (l->wgs_y == 0u || l->wgs_z == 0u || l->wg_y == 0u || l->wg_z == 0u)
        return set_reason(why, "launch: empty grid or block dimension");
    if (l->kernarg_bytes != kKernargBytes)
        return set_reason(why, "launch: kernarg_bytes must be 24 (hidden_block_count_x lives at +24)");
    // 32-bit sanity: grid_x is a workitem count, so a 16-bit overflow would truncate silently in the AQL packet.
    const uint64_t items = uint64_t(l->wgs_x) * l->wg_x;
    if (items == 0u || items > 0x7fffffffull) return set_reason(why, "launch: grid.x out of range");
    return true;
}

bool make_q8_launch(const Q8Desc& d, uint64_t desc_va, uint64_t status_va, Launch* out, std::string* why) {
    if (!out) return set_reason(why, "q8: null launch");
    if (d.flags & kQ8FlagWScaleBf16) return set_reason(why, "q8: bf16 weight scales are not wired by this caller");
    if (!q8_check(d, Q8Variant::kSingleScale, why)) return false;
    if (!plane_ok(desc_va, sizeof(Q8Desc))) return set_reason(why, "q8: descriptor VA out of range");
    const uint32_t bt = q8_tile_m(d.M);
    Launch l{};
    l.symbol = bt == 32u ? "vj_prefill_gemm_q8_32x64_kernel" : "vj_prefill_gemm_q8_64x64_kernel";
    // Grid: (ceil(M / BT), ceil(N / BN)) workgroups; blockIdx.x is the token tile (weight sectors stay hot in L2).
    l.wgs_x = (d.M + bt - 1u) / bt;
    l.wgs_y = (d.N + kQ8BN - 1u) / kQ8BN;
    l.wgs_z = 1u;
    l.wg_x = bt == 32u ? 128u : 256u;
    l.wg_y = 1u;
    l.wg_z = 1u;
    l.args = Args{desc_va, l.wgs_x, 0u, status_va}; // m_tiles must be the gridDim.x the kernel reads back
    if (!finish_launch(&l, why)) return false;
    if (l.args.m != l.wgs_x) return set_reason(why, "q8: m_tiles must equal ceil(M / BT)");
    *out = l;
    return true;
}

// ---- MLA flash prefill ------------------------------------------------------------------------------------------
bool make_mla_launch(const MlaDesc& d, uint64_t desc_va, uint64_t status_va, uint32_t M, uint32_t pos0, Launch* out,
                    std::string* why) {
    if (!out) return set_reason(why, "mla: null launch");
    if (M == 0u) return set_reason(why, "mla: M == 0");
    if (d.heads == 0u) return set_reason(why, "mla: heads == 0");
    if (d.k_n == 0u) return set_reason(why, "mla: k_n == 0");
    if (d.d_kv != kMlaDKv || d.d_rope != kMlaDRope)
        return set_reason(why, "mla: only the absorbed 512 + 64 latent geometry is a compiled tile");
    if (d.k_st < kMlaDKv * 2u || d.kr_st < kMlaDRope * 2u) return set_reason(why, "mla: KV cache row strides");
    if (d.q_st < kMlaDKv * 2u * d.heads || d.qr_st < kMlaDRope * 2u * d.heads)
        return set_reason(why, "mla: query token strides");
    if (!d.out_q8 || !d.out_sc || !d.osc_st || !d.oq_st) return set_reason(why, "mla: no Q8 output planes");
    if (!plane_ok(d.q_lat, 0) || !plane_ok(d.q_rot, 0) || !plane_ok(d.k_lat, 0) || !plane_ok(d.k_rot, 0) ||
        !plane_ok(d.out_q8, 0) || !plane_ok(d.out_sc, 0) || (d.gate && !plane_ok(d.gate, 0)))
        return set_reason(why, "mla: a plane address is missing or outside the 32-bit buffer range");
    if (!plane_ok(desc_va, sizeof(MlaDesc))) return set_reason(why, "mla: descriptor VA out of range");
    Launch l{};
    l.symbol = "vj_mla_flash_prefill";
    l.wgs_x = (M + kMlaQueries - 1u) / kMlaQueries; // the kernel refuses a short grid: it would drop tail queries
    l.wgs_y = d.heads;
    l.wgs_z = 1u;
    l.wg_x = kMlaThreads;
    l.args = Args{desc_va, M, pos0, status_va};
    if (!finish_launch(&l, why)) return false;
    // This kernel's kernarg is {desc, M, pos0, status} and it refuses `gridDim.x != ceil(M / 8)` itself, so the grid
    // and the kernarg have to agree on the tile count here, not on M.
    if (l.wgs_x != (M + kMlaQueries - 1u) / kMlaQueries) return set_reason(why, "mla: grid.x != ceil(M / 8)");
    *out = l;
    return true;
}

// ---- grouped MoE -----------------------------------------------------------------------------------------------
bool moe_shape_ok(uint32_t M, uint32_t tile, uint32_t cols, uint32_t rows, uint32_t drows, uint32_t k, uint32_t experts,
                  uint32_t nb, uint32_t ntiles) {
    return M >= 1u && M <= 128u && (tile == 4u || tile == 8u || tile == 16u) && cols % 256u == 0u && cols >= 256u &&
           cols <= 8192u && rows % 256u == 0u && rows >= 256u && rows <= 16384u && drows != 0u && drows % 4u == 0u &&
           drows <= 16384u && k >= 1u && k <= 32u && experts != 0u && experts <= kMoeMaxExperts && nb <= experts &&
           ntiles <= 8192u;
}

const char* moe_gu_symbol(uint32_t tile) {
    return tile == kMoeTile16 ? "vj_vm_moe_iq_grouped"
                              : (tile == kMoeTile8 ? "vj_vm_moe_iq_grouped8" : "vj_vm_moe_iq_grouped4");
}
const char* moe_dn_symbol(uint32_t tile) {
    return tile == kMoeTile16 ? "vj_vm_moe_iq_grouped_dn"
                              : (tile == kMoeTile8 ? "vj_vm_moe_iq_grouped_dn8" : "vj_vm_moe_iq_grouped_dn4");
}

void Csr::reserve(uint32_t n_experts, uint32_t max_sel) {
    if (count.size() != n_experts) {
        count.assign(n_experts, 0u);
        cursor.assign(n_experts, 0u);
    }
    token_idx.resize(max_sel);
    token_wts.resize(max_sel);
    slot_of.resize(max_sel);
    expert_ids.resize(n_experts);
    token_off.resize(n_experts + 1u);
    tile_meta.resize(4u * (max_sel + 4u)); // 4 words per tile, at most one tile per selection
}

namespace {

inline void emit_tiles(uint32_t b, uint32_t beg, uint32_t cnt, uint32_t tile, uint32_t* tm, uint32_t& nt) {
    const uint32_t tshift = tile == 4u ? 2u : (tile == 8u ? 3u : 4u);
    const uint32_t nth = (cnt + tile - 1u) >> tshift;
    uint32_t s0 = beg;
    for (uint32_t t = 0; t < nth; ++t, s0 += tile) {
        tm[nt * 4u + 0u] = b;
        tm[nt * 4u + 1u] = s0;
        tm[nt * 4u + 2u] = t + 1u == nth ? cnt - ((nth - 1u) << tshift) : tile;
        tm[nt * 4u + 3u] = 0u;
        ++nt;
    }
}

} // namespace

bool moe_build_csr(const Route& in, uint32_t tile, Csr& out) {
    const uint32_t M = in.M, K = in.top_k, ne = in.n_experts;
    if (!in.ids || !in.wts || M == 0u || M > 128u || K == 0u || K > 32u || ne == 0u || ne > kMoeMaxExperts ||
        (tile != 4u && tile != 8u && tile != 16u))
        return false;
    const uint32_t* rid = in.ids;
    const float* rw = in.wts;
    const uint32_t total = M * K;
    out.reserve(ne, total);
    out.tile = tile;
    out.total = total;
    uint32_t* count = out.count.data();
    std::memset(count, 0, ne * sizeof(uint32_t));
    for (uint32_t i = 0; i < total; ++i) {
        const uint32_t e = rid[i];
        if (e >= ne || !std::isfinite(rw[i])) return false;
        ++count[e];
    }
    uint32_t* off = out.token_off.data();
    uint32_t* ids = out.expert_ids.data();
    uint32_t* cursor = out.cursor.data();
    uint32_t* tm = out.tile_meta.data();
    uint32_t nb = 0, run = 0, nt = 0, mx = 0, mn = 0xffffffffu;
    for (uint32_t e = 0; e < ne; ++e) {
        const uint32_t c = count[e];
        if (!c) continue;
        ids[nb] = e;
        off[nb] = run;
        cursor[e] = run;
        emit_tiles(nb, run, c, tile, tm, nt);
        run += c;
        if (c > mx) mx = c;
        if (c < mn) mn = c;
        ++nb;
    }
    off[nb] = run;
    out.nb = nb;
    out.max_bucket = nb ? mx : 0u;
    out.min_nonzero = nb ? mn : 0u;
    uint32_t* tidx = out.token_idx.data();
    uint32_t* slot = out.slot_of.data();
    float* twts = out.token_wts.data();
    uint32_t s = 0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t j = 0; j < K; ++j, ++s) {
            const uint32_t p = cursor[rid[s]]++;
            tidx[p] = m;
            twts[p] = rw[s];
            slot[s] = p;
        }
    }
    out.ntiles = nt;
    return true;
}

uint32_t moe_best_tile(uint32_t total, uint32_t nb) {
    if (!nb) return 4u;
    const uint32_t mean = total / nb;
    return mean >= 12u ? 16u : (mean >= 6u ? 8u : 4u);
}

bool moe_retile(Csr& out) {
    if (!out.nb || !out.total) return false;
    out.tile = moe_best_tile(out.total, out.nb);
    uint32_t* tm = out.tile_meta.data();
    uint32_t nt = 0;
    for (uint32_t b = 0; b < out.nb; ++b)
        emit_tiles(b, out.token_off[b], out.token_off[b + 1u] - out.token_off[b], out.tile, tm, nt);
    out.ntiles = nt;
    return true;
}

uint32_t moe_pick_tile(uint32_t M, uint32_t top_k, uint32_t n_experts) {
    const uint32_t total = M * top_k;
    if (!total || !n_experts) return 4u;
    double nb = n_experts * (1.0 - std::pow(1.0 - 1.0 / double(n_experts), double(total)));
    if (nb < 1.0) nb = 1.0;
    const double mean = double(total) / nb;
    if (mean >= 12.0) return 16u;
    if (mean >= 6.0) return 8u;
    return 4u;
}

void moe_fill_csr(GroupedMoeDesc& d, const Csr& c) {
    d.nb = c.nb;
    d.ntiles = c.ntiles;
    d.tile = c.tile;
}

uint32_t moe_stage_wgs(const GroupedMoeDesc& d) {
    const uint32_t rgc = moe_rowgroups(d.rows, d.tile);
    const uint32_t units = d.ntiles * rgc;
    if (!units) return 0u;
    const uint32_t cap = 60u * moe_wgs_per_cu(d.tile); // one workgroup per CU slot of a 60-CU MI50
    return units < cap ? units : cap;
}

// ---- builders ---------------------------------------------------------------------------------------------------
bool make_moe_launches(const GroupedMoeDesc& d, uint64_t desc_va, uint64_t status_va, uint32_t M, Launch* gu, Launch* dn,
                       std::string* why) {
    if (!gu || !dn) return set_reason(why, "moe: null launch");
    if (!moe_shape_ok(M, d.tile, d.cols, d.rows, d.drows, d.k, d.experts, d.nb, d.ntiles))
        return set_reason(why, "moe: shape outside the kernel's contract (see moe_shape_ok)");
    if (!d.xq || !d.xs || !d.ea || !d.eq || !d.es || !d.ed || !d.out || !d.expert_ids || !d.tile_meta)
        return set_reason(why, "moe: a required plane is null");
    if (!plane_ok(desc_va, sizeof(GroupedMoeDesc))) return set_reason(why, "moe: descriptor VA out of range");
    const uint32_t wgs = moe_stage_wgs(d);
    if (!wgs) return set_reason(why, "moe: no workgroup unit");
    Launch a{}, b{};
    a.symbol = moe_gu_symbol(d.tile);
    a.wg_x = kMoeThreads;
    a.wgs_x = wgs;
    a.args = Args{desc_va, M, 0u, status_va};
    b.symbol = moe_dn_symbol(d.tile);
    b.wg_x = kMoeThreads;
    b.wgs_x = wgs;
    b.args = Args{desc_va, M, 0u, status_va};
    if (!finish_launch(&a, why) || !finish_launch(&b, why)) return false;
    *gu = a;
    *dn = b;
    return true;
}

} // namespace vegajet::fpsuite
