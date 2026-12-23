// SPDX-License-Identifier: AGPL-3.0-only
// Bit-exact CPU parity for DSpark Ultra V3 against ULTRA_V2.
#include "tests/ds41_olora_emu_shim.h"
#include "core/ds41_dspark_markov.hpp"
#define VJ_CPU_EMU 1
#define VJ_DS41_CSA_CPU_EMU 1
#define VJ_MARKOV_TREE_EMU 1  // W88: also compile the tree verify Markov twins (vj_dspark_markov_tree.hiph)
#include "ops/kernels/vj_mla_olora_sliding_delta.hip"
#include "ops/kernels/vj_dspark_ultra_v2.hip"
#include "ops/kernels/vj_dspark_ultra_v3.hip"
#include "ops/kernels/vj_dspark_v4_attention.hip"
#include "ops/kernels/vj_dspark_v4_woa.hip"
#include "ops/kernels/vj_dspark_v4_ob.hip"
#include "ops/kernels/vj_dspark_v4_gu.hip"
#include "ops/kernels/vj_dspark_v4_down.hip"
#include "ops/kernels/vj_dspark_v5_moe.hip"
#include "ops/kernels/vj_dspark_v6.hip"
namespace v4 = vjdsparkv4;
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace v3 = vjdsparkv3;
namespace v2 = vjdsparkv2;
namespace ds = vjdsparkstraight;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)

template<class T>
struct Table {
    std::vector<uint8_t> bytes;
    explicit Table(const std::vector<T>& rows) {
        const size_t pitch = (sizeof(T) + 7u) & ~size_t(7u);
        bytes.assign(rows.size() * pitch, 0);
        for (size_t i = 0; i < rows.size(); ++i)
            std::memcpy(bytes.data() + i * pitch, &rows[i], sizeof(T));
    }
    v3::DraftBatchV3 v3(unsigned n) const { return {uintptr_t(bytes.data()), n, 0}; }
};

// Independent reproduction of the ULTRA_V2 kernel arithmetic trees.
namespace refv2 {
struct Batch {
    uint64_t table; unsigned n, pad;
    template<class T> T get(unsigned q) const { T a; std::memcpy(&a, reinterpret_cast<const T*>(table) + q, sizeof(T)); return a; }
};
struct U3 { unsigned a, b, c; unsigned operator[](int i) const { return i == 0 ? a : i == 1 ? b : c; } };
struct U4 { unsigned x, y, z, w; unsigned operator[](int i) const { return i == 0 ? x : i == 1 ? y : i == 2 ? z : w; } };
inline int dot8(unsigned w, unsigned x, int d) {
    for (unsigned j = 0; j < 32; j += 4)
        d += (int(((w >> j) & 15) ^ 8) - 8) * (int(((x >> j) & 15) ^ 8) - 8);
    return d;
}
inline int dot8x4(U4 w, U4 x) { return dot8(w[3], x[3], dot8(w[2], x[2], dot8(w[1], x[1], dot8(w[0], x[0], 0)))); }
inline float half(uint16_t h) { return vjdelta::w4_f16_to_f32(h); }
template<unsigned Width> inline float sumw(float v) {
    for (unsigned s = Width / 2; s; s >>= 1) v += __shfl_xor(v, s, Width);
    return v;
}
inline float as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
struct float4 { float x, y, z, w; };
template<bool Sub4, bool RmsQ8 = false>
inline void quant(float v, uint32_t b, uint32_t lane, uint64_t q, uint64_t scales) {
    float mx = std::fabs(v);
    mx = std::fmax(mx, __shfl_xor(mx, 16, 32)); mx = std::fmax(mx, __shfl_xor(mx, 8, 32));
    mx = std::fmax(mx, __shfl_xor(mx, 4, 32)); mx = std::fmax(mx, __shfl_xor(mx, 2, 32));
    mx = std::fmax(mx, __shfl_xor(mx, 1, 32));
    constexpr float R = Sub4 ? 7.f : 127.f;
    const float inv = mx > 0.f ? R / mx : 0.f;
    const float sc = Sub4 || RmsQ8 ? mx * (1.f / R) : mx / R;
    const float a = Sub4 || RmsQ8 || std::isfinite(inv) ? v * inv : (v / mx) * R;
    const int c = std::max(Sub4 ? -8 : -127, std::min(int(R), int(nearbyintf(a))));
    if constexpr (Sub4) {
        const uint32_t odd = vjds41head::as_u32(__shfl_xor(as_float(uint32_t(c) & 15u), 1, 32));
        const float total = sumw<32>(float(c));
        if (!(lane & 1u)) reinterpret_cast<uint8_t*>(q)[16u * b + lane / 2] = (uint32_t(c) & 15u) | (odd << 4);
        if (!lane) { reinterpret_cast<float*>(scales)[2u*b] = sc; reinterpret_cast<float*>(scales)[2u*b+1] = sc * total; }
    } else {
        reinterpret_cast<int8_t*>(q)[32u * b + lane] = static_cast<int8_t>(c);
        if (!lane) reinterpret_cast<float*>(scales)[b] = sc;
    }
}

// V2 batch_dot semantics, with CPU pointer loads instead of gfx906 raw buffers.
template <bool Q3, class T>
inline void batch_dot(Batch batch, unsigned mask, uint64_t w, uint64_t ws, unsigned cols, unsigned r, float* acc) {
    constexpr bool down = std::is_same<T, ds::DownArgs>::value;
    const unsigned tid = threadIdx.x, lane = tid & 31u, nb = cols / 32, steps = (nb + 31) / 32;
    for (unsigned q = 0; q < batch.n; ++q) acc[256 * q + tid] = 0;
    unsigned chunk = Q3 ? (r & 15u) % steps : 0;
    for (unsigned i = 0; i < steps; ++i) {
        unsigned b = chunk * 32 + lane;
        if (++chunk == steps) chunk = 0;
        if (b >= nb) continue;
        U3 qw{}; U4 sw{}; unsigned dm;
        if constexpr (Q3) {
            std::memcpy(&qw, reinterpret_cast<const uint8_t*>(w) + 12u * (r * nb + b), 12);
            dm = reinterpret_cast<const unsigned*>(ws)[(r * nb + b) / 2];
        } else {
            std::memcpy(&sw, reinterpret_cast<const uint8_t*>(w) + 16u * (r * nb + b), 16);
            dm = reinterpret_cast<const uint16_t*>(ws)[r * nb + b];
        }
        for (unsigned q = 0; q < batch.n; ++q) {
            unsigned slot = (mask >> (4 * q)) & 15;
            if (!slot) continue;
            const auto a = batch.get<T>(q);
            uint64_t x, xs;
            if constexpr (down) {
                x = Q3 ? a.eq + (slot - 1) * (cols / 2) : a.sq;
                xs = Q3 ? a.es + (slot - 1) * (cols / 4) : a.ss;
            } else { x = a.x; xs = a.xs; }
            U4 v{}; std::memcpy(&v, reinterpret_cast<const uint8_t*>(x) + 16u * b, 16);
            float& z = acc[256 * q + tid];
            if constexpr (Q3) {
                float sx0, sx1;
                std::memcpy(&sx0, reinterpret_cast<const uint8_t*>(xs) + 8u * b, 4);
                std::memcpy(&sx1, reinterpret_cast<const uint8_t*>(xs) + 8u * b + 4, 4);
                int p = vjdsparkstraight::q3_block_dot(qw[0], qw[1], qw[2], v[0], v[1], v[2], v[3],
                    [](unsigned ww, unsigned xx, int s) { return dot8(ww, xx, s); });
                z = std::fma(half(dm), sx0 * float(p) - half(dm >> 16) * sx1, z);
            } else {
                z = std::fma(float(dot8x4(sw, v)), half(dm) * reinterpret_cast<const float*>(xs)[2 * b], z);
            }
        }
    }
    for (unsigned q = 0; q < batch.n; ++q) acc[256 * q + tid] = sumw<32>(acc[256 * q + tid]);
}
__global__ void moe_gu(Batch batch) {
    const auto a = batch.get<ds::GateUpArgs>(0);
    const unsigned nb = a.inter / 32, owner = blockIdx.x / nb, b = blockIdx.x % nb, tid = threadIdx.x;
    const bool shared = owner == batch.n * a.top_k;
    unsigned id = 0;
    unsigned mask = 0;
    if (shared) mask = 0x11111;
    else {
        id = reinterpret_cast<const unsigned*>(batch.get<ds::GateUpArgs>(owner / a.top_k).ids)[owner % a.top_k];
        if (id < a.experts) {
            bool reject = false;
            for (unsigned q = 0; q < batch.n && !reject; ++q) {
                const auto row = reinterpret_cast<const unsigned*>(batch.get<ds::GateUpArgs>(q).ids);
                for (unsigned j = 0; j < a.top_k; ++j) if (row[j] == id) {
                    if (q * a.top_k + j < owner) { reject = true; break; }
                    mask |= (j + 1) << (4 * q);
                }
            }
            if (reject) mask = 0;
        }
    }
    if (!mask) return;
    static float acc[5 * 256], v[2][5][32];
    for (unsigned u = 0; u < 2; ++u) {
        const auto e = u ? a.up : a.gate;
        for (unsigned c = tid / 32; c < 32; c += 8) {
            if (shared) batch_dot<false, ds::GateUpArgs>(batch, mask, u ? a.shared_up : a.shared_gate,
                                                         u ? a.shared_up_s : a.shared_gate_s, a.dim, b * 32 + c, acc);
            else batch_dot<true, ds::GateUpArgs>(batch, mask, e.w + id * e.expert_w_stride,
                                                  e.ws + id * e.expert_s_stride, a.dim, b * 32 + c, acc);
            if (!(tid & 31u)) for (unsigned q = 0; q < batch.n; ++q) v[u][q][c] = acc[256 * q + tid];
        }
    }
    __syncthreads();
    const unsigned q = tid / 32, lane = tid & 31, slot = (mask >> (4 * q)) & 15;
    if (q >= batch.n || !slot) return;
    const auto out = batch.get<ds::GateUpArgs>(q);
    float g = v[0][q][lane], u = v[1][q][lane];
    if (a.limit > 0) { g = std::fmin(g, a.limit); u = std::fmax(-a.limit, std::fmin(u, a.limit)); }
    quant<true>((g / (1.f + std::exp(-g))) * u, (slot - 1) * nb + b, lane, shared ? out.sq : out.eq, shared ? out.ss : out.es);
}
__global__ void moe_down(Batch batch) {
    const auto a = batch.get<ds::DownArgs>(0);
    const unsigned tid = threadIdx.x, r = blockIdx.x * 8 + tid / 32;
    static float acc[5 * 256], part[5][3][8];
    if (!(tid & 31u)) for (unsigned q = 0; q < batch.n; ++q) for (unsigned j = 0; j < a.top_k; ++j) part[q][j][tid / 32] = 0;
    for (unsigned owner = 0; owner < batch.n * a.top_k; ++owner) {
        unsigned id = reinterpret_cast<const unsigned*>(batch.get<ds::DownArgs>(owner / a.top_k).ids)[owner % a.top_k];
        unsigned mask = 0;
        if (id < a.experts) {
            bool reject = false;
            for (unsigned q = 0; q < batch.n && !reject; ++q) {
                const auto row = reinterpret_cast<const unsigned*>(batch.get<ds::DownArgs>(q).ids);
                for (unsigned j = 0; j < a.top_k; ++j) if (row[j] == id) {
                    if (q * a.top_k + j < owner) { reject = true; break; }
                    mask |= (j + 1) << (4 * q);
                }
            }
            if (reject) mask = 0;
        }
        if (!mask) continue;
        batch_dot<true, ds::DownArgs>(batch, mask, a.down.w + id * a.down.expert_w_stride,
                                      a.down.ws + id * a.down.expert_s_stride, a.inter, r, acc);
        if (!(tid & 31u)) for (unsigned q = 0; q < batch.n; ++q) {
            const unsigned slot = (mask >> (4 * q)) & 15;
            if (slot) part[q][slot - 1][tid / 32] = acc[256 * q + tid];
        }
    }
    batch_dot<false, ds::DownArgs>(batch, 0x11111u, a.shared_down, a.shared_down_s, a.inter, r, acc);
    if (!(tid & 31u)) for (unsigned q = 0; q < batch.n; ++q) {
        const auto out = batch.get<ds::DownArgs>(q);
        float z = 0;
        for (unsigned j = 0; j < a.top_k; ++j)
            z = std::fma(reinterpret_cast<const float*>(out.weights)[j], part[q][j][tid / 32], z);
        reinterpret_cast<float*>(out.y)[r] = z + acc[256 * q + tid];
    }
}
__global__ void f32_wg(ds::F32Args a) {
    const unsigned wg = blockIdx.x, tid = threadIdx.x, lane = tid & 63;
    auto out = reinterpret_cast<float*>(a.y);
    if (a.format == ds::Workgroup) {
        if (wg >= a.rows) return;
        static float part[4];
        float acc = 0.f;
        for (unsigned c = tid; c < a.cols / 4; c += 256) {
            const float4 w = reinterpret_cast<const float4*>(a.w)[uint64_t(wg) * (a.cols / 4) + c];
            const float4 x = reinterpret_cast<const float4*>(a.x)[c];
            acc = std::fma(w.w, x.w, std::fma(w.z, x.z, std::fma(w.y, x.y, std::fma(w.x, x.x, acc))));
        }
        acc = sumw<64>(acc);
        if (!lane) part[tid / 64] = acc;
        __syncthreads();
        if (!tid) out[wg] = part[0] + part[1] + part[2] + part[3];
    } else {
        const unsigned r = wg * 4 + tid / 64;
        if (r >= a.rows) return;
        float acc = 0.f;
        for (unsigned c = lane; c < a.cols / 8; c += 64) {
            const unsigned* u = reinterpret_cast<const unsigned*>(a.w) + (uint64_t(r) * (a.cols / 8) + c) * 4;
            float v0 = vjds41head::as_f32(u[0] << 16), v1 = vjds41head::as_f32(u[0] & 0xffff0000u);
            float v2 = vjds41head::as_f32(u[1] << 16), v3 = vjds41head::as_f32(u[1] & 0xffff0000u);
            const float4 x0 = reinterpret_cast<const float4*>(a.x)[2 * c];
            acc = std::fma(v3, x0.w, std::fma(v2, x0.z, std::fma(v1, x0.y, std::fma(v0, x0.x, acc))));
            float v4 = vjds41head::as_f32(u[2] << 16), v5 = vjds41head::as_f32(u[2] & 0xffff0000u);
            float v6 = vjds41head::as_f32(u[3] << 16), v7 = vjds41head::as_f32(u[3] & 0xffff0000u);
            const float4 x1 = reinterpret_cast<const float4*>(a.x)[2 * c + 1];
            acc = std::fma(v7, x1.w, std::fma(v6, x1.z, std::fma(v5, x1.y, std::fma(v4, x1.x, acc))));
        }
        acc = sumw<64>(acc);
        if (!lane) out[r] = acc;
    }
}
}  // namespace refv2

int main() {
    std::mt19937 rng(4413);
    auto sample = [&] { return float(int(rng() % 20001) - 10000) / 4093.f; };

    // 1. f32_v3 Workgroup M-token weight-once vs ULTRA_V2 Workgroup + BF16 per-token.
    {
        constexpr unsigned rows = 7, cols = 128, m = 5;
        std::vector<float> w(rows * cols), x(m * cols), y_ref(m * rows), y_v3(m * rows);
        for (auto& v : w) v = sample();
        for (auto& v : x) v = sample();
        for (unsigned t = 0; t < m; ++t) {
            ds::F32Args a{};
            a.w = uintptr_t(w.data()); a.x = uintptr_t(&x[t * cols]); a.y = uintptr_t(&y_ref[t * rows]);
            a.rows = rows; a.cols = cols; a.format = ds::Workgroup; a.gemv_groups = rows;
            const unsigned qg = (cols + 255) / 256;
            vj_emu_launch(dim3(rows + qg), dim3(256), true, [&] { refv2::f32_wg(a); });
        }
        std::vector<ds::F32Args> rowsv(m);
        for (unsigned t = 0; t < m; ++t)
            rowsv[t] = {uintptr_t(w.data()), uintptr_t(&x[t * cols]), uintptr_t(&y_v3[t * rows]),
                        uint64_t(0), uint64_t(0), uint64_t(0), uint64_t(0), rows, cols, ds::Workgroup, rows};
        Table<ds::F32Args> tab(rowsv);
        auto b = tab.v3(m);
        const unsigned qg = (cols + 255) / 256;
        vj_emu_launch(dim3(rows + m * qg), dim3(256), true, [&] { v3::vj_dspark_f32_v3_batch(b); });
        CHECK(!std::memcmp(y_ref.data(), y_v3.data(), y_ref.size() * 4));

        std::vector<float> yb_ref(m * rows), yb_v3(m * rows);
        std::vector<uint16_t> bf(rows * cols);
        for (unsigned i = 0; i < bf.size(); ++i) bf[i] = vjdelta::f2bf(w[i]);
        for (unsigned t = 0; t < m; ++t) {
            ds::F32Args a{};
            a.w = uintptr_t(bf.data()); a.x = uintptr_t(&x[t * cols]); a.y = uintptr_t(&yb_ref[t * rows]);
            a.rows = rows; a.cols = cols; a.format = ds::BF16; a.gemv_groups = (rows + 3) / 4;
            vj_emu_launch(dim3(a.gemv_groups), dim3(256), true, [&] { refv2::f32_wg(a); });
        }
        for (unsigned t = 0; t < m; ++t)
            rowsv[t] = {uintptr_t(bf.data()), uintptr_t(&x[t * cols]), uintptr_t(&yb_v3[t * rows]),
                        uint64_t(0), uint64_t(0), uint64_t(0), uint64_t(0), rows, cols, ds::BF16, (rows + 3) / 4};
        Table<ds::F32Args> tab2(rowsv);
        auto b2 = tab2.v3(m);
        vj_emu_launch(dim3((rows + 3) / 4, m), dim3(256), true, [&] { v3::vj_dspark_f32_v3_batch(b2); });
        CHECK(!std::memcmp(yb_ref.data(), yb_v3.data(), yb_ref.size() * 4));
        std::puts("ok   f32_v3 workgroup+bf16 bit-exact");
    }

    // 2. MoE GU / down V3 vs the ULTRA_V2 batch semantics.
    {
        constexpr unsigned dim = 128, inter = 128, experts = 3, topk = 3, m = 4;
        const unsigned nb_dim = dim / 32, nb_inter = inter / 32;
        std::vector<uint8_t> gc(experts * (uint64_t(inter) * nb_dim * 12 + 16)),
            uc(experts * (uint64_t(inter) * nb_dim * 12 + 16)),
            dc(experts * (uint64_t(dim) * nb_inter * 12 + 16));
        for (auto& c : gc) c = uint8_t(rng());
        for (auto& c : uc) c = uint8_t(rng());
        for (auto& c : dc) c = uint8_t(rng());
        std::vector<uint16_t> gsc(experts * inter * dim / 32), usc(experts * inter * dim / 32),
            dsc(experts * dim * inter / 32), sgsc(inter * dim / 32), susc(inter * dim / 32), sdsc(dim * inter / 32);
        for (auto& s : gsc) s = uint16_t(0x2200 + rng() % 512);
        for (auto& s : usc) s = uint16_t(0x2200 + rng() % 512);
        for (auto& s : dsc) s = uint16_t(0x2200 + rng() % 512);
        for (auto& s : sgsc) s = uint16_t(0x2200 + rng() % 512);
        for (auto& s : susc) s = uint16_t(0x2200 + rng() % 512);
        for (auto& s : sdsc) s = uint16_t(0x2200 + rng() % 512);
        std::vector<uint8_t> sgc(inter * dim / 2), suc(inter * dim / 2), sdc(dim * inter / 2);
        for (auto& c : sgc) c = uint8_t(rng());
        for (auto& c : suc) c = uint8_t(rng());
        for (auto& c : sdc) c = uint8_t(rng());
        const uint64_t gstride = uint64_t(inter) * nb_dim * 12 + 16;
        const uint64_t ustride = gstride;
        const uint64_t dstride = uint64_t(dim) * nb_inter * 12 + 16;
        std::vector<uint32_t> ids(m * topk);
        std::vector<float> wts(m * topk);
        for (unsigned q = 0; q < m; ++q)
            for (unsigned j = 0; j < topk; ++j) {
                ids[q * topk + j] = (q + j) % experts;
                wts[q * topk + j] = 0.25f + 0.1f * j;
            }
        std::vector<uint8_t> in_a4(m * dim / 2);
        for (auto& c : in_a4) c = uint8_t(rng());
        std::vector<float> in_sc(m * (dim / 32) * 2);
        for (auto& v : in_sc) v = sample() * 0.01f;
        std::vector<uint8_t> eq_buf(m * inter * topk / 2), shg(m * inter / 2), shu(m * inter / 2);
        std::vector<float> es_buf(m * inter * topk / 32 * 2), shs(m * inter / 32 * 2);
        std::vector<uint8_t> eq_ref, shg_ref, shu_ref;
        std::vector<float> es_ref, shs_ref;
        uint32_t status = 0;
        auto build_gu = [&](std::vector<ds::GateUpArgs>& v) {
            v.resize(m);
            for (unsigned q = 0; q < m; ++q) {
                ds::GateUpArgs a{};
                a.gate = {uintptr_t(gc.data()), uintptr_t(gsc.data()), gstride, uint64_t(inter) * (dim / 64) * 4};
                a.up = {uintptr_t(uc.data()), uintptr_t(usc.data()), ustride, uint64_t(inter) * (dim / 64) * 4};
                a.shared_gate = uintptr_t(sgc.data()); a.shared_gate_s = uintptr_t(sgsc.data());
                a.shared_up = uintptr_t(suc.data()); a.shared_up_s = uintptr_t(susc.data());
                a.x = uintptr_t(in_a4.data() + q * dim / 2);
                a.xs = uintptr_t(in_sc.data() + q * (dim / 32) * 2);
                a.ids = uintptr_t(ids.data() + q * topk);
                a.eq = uintptr_t(eq_buf.data() + q * inter * topk / 2);
                a.es = uintptr_t(es_buf.data() + q * inter * topk / 32 * 2);
                a.sq = uintptr_t(shg.data() + q * inter / 2);
                a.ss = uintptr_t(shs.data() + q * inter / 32 * 2);
                a.status = uintptr_t(&status);
                a.dim = dim; a.inter = inter; a.experts = experts; a.top_k = topk; a.limit = 10.f;
                v[q] = a;
            }
        };
        std::vector<ds::GateUpArgs> gv;
        build_gu(gv);
        Table<ds::GateUpArgs> gt(gv);
        const unsigned gu_grid = (inter / 32) * (m * topk + 1);
        vj_emu_launch(dim3(gu_grid), dim3(256), true, [&] { refv2::moe_gu({uintptr_t(gt.bytes.data()), m, 0}); });
        eq_ref = eq_buf; es_ref = es_buf; shg_ref = shg; shu_ref = shu; shs_ref = shs;
        std::fill(eq_buf.begin(), eq_buf.end(), 0); std::fill(es_buf.begin(), es_buf.end(), 0);
        std::fill(shg.begin(), shg.end(), 0); std::fill(shs.begin(), shs.end(), 0);
        std::fill(shu.begin(), shu.end(), 0);
        Table<ds::GateUpArgs> gt_v3(gv);
        auto gb = gt_v3.v3(m);
        vj_emu_launch(dim3(gu_grid), dim3(256), true, [&] { v3::vj_dspark_moe_gu_v3_batch(gb); });
        CHECK(!std::memcmp(eq_ref.data(), eq_buf.data(), eq_ref.size()));
        CHECK(!std::memcmp(es_ref.data(), es_buf.data(), es_ref.size() * 4));
        CHECK(!std::memcmp(shg_ref.data(), shg.data(), shg_ref.size()));
        CHECK(!std::memcmp(shs_ref.data(), shs.data(), shs_ref.size() * 4));

        std::fill(eq_buf.begin(),eq_buf.end(),0xa5); std::fill(es_buf.begin(),es_buf.end(),-1.f);
        std::fill(shg.begin(),shg.end(),0xa5); std::fill(shs.begin(),shs.end(),-1.f);
        vj_emu_launch(dim3(gu_grid),dim3(256),true,[&] { v4::vj_dspark_v4_gu(gb); });
        CHECK(eq_buf==eq_ref && shg==shg_ref);
        CHECK(!std::memcmp(es_ref.data(),es_buf.data(),es_ref.size()*4));
        CHECK(!std::memcmp(shs_ref.data(),shs.data(),shs_ref.size()*4));
        std::fill(eq_buf.begin(),eq_buf.end(),0xa5); std::fill(es_buf.begin(),es_buf.end(),-1.f);
        std::fill(shg.begin(),shg.end(),0xa5); std::fill(shs.begin(),shs.end(),-1.f);
        vj_emu_launch(dim3(4*m,nb_inter),dim3(256),true,[&] { vjdsparkv5::vj_dspark_v5_gu(gb); });
        CHECK(eq_buf==eq_ref && shg==shg_ref);
        CHECK(!std::memcmp(es_ref.data(),es_buf.data(),es_ref.size()*4));
        CHECK(!std::memcmp(shs_ref.data(),shs.data(),shs_ref.size()*4));
        std::vector<float> ys_ref(m * dim), ys_v3(m * dim), dscales(m * dim / 32 * 2);
        for (auto& v : dscales) v = sample() * 0.01f;
        auto build_dn = [&](std::vector<ds::DownArgs>& v) {
            v.resize(m);
            for (unsigned q = 0; q < m; ++q) {
                ds::DownArgs a{};
                a.down = {uintptr_t(dc.data()), uintptr_t(dsc.data()), dstride, uint64_t(dim) * (inter / 64) * 4};
                a.shared_down = uintptr_t(sdc.data()); a.shared_down_s = uintptr_t(sdsc.data());
                a.ids = uintptr_t(ids.data() + q * topk); a.weights = uintptr_t(wts.data() + q * topk);
                a.eq = uintptr_t(eq_ref.data() + q * inter * topk / 2);
                a.es = uintptr_t(es_ref.data() + q * inter * topk / 32 * 2);
                a.sq = uintptr_t(shg_ref.data() + q * inter / 2);
                a.ss = uintptr_t(shs_ref.data() + q * inter / 32 * 2);
                a.y = uintptr_t(&ys_ref[q * dim]); a.status = uintptr_t(&status);
                a.dim = dim; a.inter = inter; a.experts = experts; a.top_k = topk;
                v[q] = a;
            }
        };
        std::vector<ds::DownArgs> dv;
        build_dn(dv);
        Table<ds::DownArgs> dt(dv);
        vj_emu_launch(dim3((dim + 7) / 8), dim3(256), true, [&] { refv2::moe_down({uintptr_t(dt.bytes.data()), m, 0}); });
        build_dn(dv);
        for (unsigned q = 0; q < m; ++q) dv[q].y = uintptr_t(&ys_v3[q * dim]);
        Table<ds::DownArgs> dt3(dv);
        auto db = dt3.v3(m);
        vj_emu_launch(dim3((dim + 7) / 8), dim3(256), true, [&] { v3::vj_dspark_moe_down_v3_batch(db); });
        CHECK(!std::memcmp(ys_ref.data(), ys_v3.data(), ys_ref.size() * 4));
        std::fill(ys_v3.begin(),ys_v3.end(),-1.f);
        vj_emu_launch(dim3((dim+7)/8,m),dim3(256),true,[&] { v4::vj_dspark_v4_down(db); });
        CHECK(!std::memcmp(ys_ref.data(),ys_v3.data(),ys_ref.size()*4));
        std::fill(ys_v3.begin(),ys_v3.end(),-1.f);
        vj_emu_launch(dim3(m,dim/8),dim3(256),true,[&] { vjdsparkv5::vj_dspark_v5_down(db); });
        CHECK(!std::memcmp(ys_ref.data(),ys_v3.data(),ys_ref.size()*4));
        std::puts("ok   moe_gu_v3 + moe_down_v3, V4 and V5 bit-exact");
    }

    // 3. Dense W4A4 V3 vs ULTRA_V2 tile_v2.
    {
        constexpr unsigned m = 5, n = 5, nb = 97, k = nb * 32;
        std::vector<uint4> codes(n * nb), act(m * nb);
        std::vector<uint16_t> scales(n * nb);
        for (auto& u : codes) u = {unsigned(rng()), unsigned(rng()), unsigned(rng()), unsigned(rng())};
        for (auto& a : act) a = {unsigned(rng()), unsigned(rng()), unsigned(rng()), unsigned(rng())};
        for (auto& s : scales) s = uint16_t(0x2300 + rng() % 1024);
        std::vector<float> xs(m * nb * 2);
        for (auto& v : xs) v = sample() * 0.01f;
        std::vector<float> ref(m * n), out(m * n);
        ds::DenseArgs tile{};
        tile.w = uintptr_t(codes.data()); tile.ws = uintptr_t(scales.data());
        tile.rows = n; tile.cols = k; tile.m = m; tile.format = ds::W4A4;
        for (unsigned t = 0; t < m; ++t)
            tile.row[t] = {uintptr_t(&act[t * nb]), uintptr_t(&xs[t * nb * 2]), uintptr_t(&ref[t * n])};
        vj_emu_launch(dim3((n + 7) / 8), dim3(256), true, [&] { v2::vj_dspark_tile_w4a4_v2(tile); });
        for (unsigned t = 0; t < m; ++t) tile.row[t].y = uintptr_t(&out[t * n]);
        vj_emu_launch(dim3((n + 7) / 8), dim3(256), true, [&] { v3::vj_dspark_tile_w4a4_v3(tile); });
        CHECK(!std::memcmp(ref.data(), out.data(), ref.size() * 4));
        std::puts("ok   tile_w4a4_v3 bit-exact");
    }

    // 4. Attention V3 (with q/o rope tails) vs ULTRA_V2 attention + rope_tail_multi.
    {
        constexpr unsigned heads = 2, queries = 3, pos = 3, block_rows = 2;
        const unsigned count = pos + 1;
        std::vector<uint8_t> window(count * 528), block(block_rows * 528);
        for (auto& b : window) b = uint8_t(rng());
        for (auto& b : block) b = uint8_t(rng());
        // Valid e8m0 scale bytes to keep decode finite.
        for (unsigned j = 0; j < count; ++j) for (unsigned k = 0; k < 16; ++k) window[j * 528 + 512 + k] = 127;
        for (unsigned j = 0; j < block_rows; ++j) for (unsigned k = 0; k < 16; ++k) block[j * 528 + 512 + k] = 127;
        std::vector<float> sinks(heads), table(32);
        for (auto& s : sinks) s = sample();
        for (auto& t : table) t = 0.001f * float(int(rng() % 100) + 1);
        std::vector<float> q(queries * heads * 512), out_ref(queries * heads * 512), out_v3(queries * heads * 512);
        for (auto& x : q) x = sample();
        const float scale = 1.f / std::sqrt(512.f);
        // Reference: one query per WG, exact V2 attention loop, then rope_tail_multi (q +1, o -1).
        std::vector<float> q_orig(q);
        std::vector<float> q_rot(q);
        for (unsigned qi = 0; qi < queries; ++qi) {
            for (unsigned h = 0; h < heads; ++h) {
                float* qrow = &q_rot[(qi * heads + h) * 512];
                float* orow = &out_ref[(qi * heads + h) * 512];
                for (unsigned pair = 0; pair < 32; ++pair) {
                    const unsigned at = 448 + 2 * pair;
                    float s, c; vj_csa::sincosf_local(float(pos + 1 + qi) * table[pair], &s, &c);
                    const float x0 = qrow[at], x1 = qrow[at + 1];
                    qrow[at] = x0 * c - x1 * s; qrow[at + 1] = x0 * s + x1 * c;
                }
                std::vector<float> oth(512);
                for (unsigned i = 0; i < 256; ++i) {
                    float mi = sinks[h], di = 1.f, xi = 0.f, yi = 0.f;
                    std::vector<float> d(256);
                    auto dec = [&](const uint8_t* row, unsigned idx) {
                        unsigned c = row[idx], e = row[512 + idx / 32];
                        float sc = e ? vjds41head::as_f32(e << 23) : 0x1p-127f;
                        return refv2::half(uint16_t(((c & 128) << 8) | ((c & 127) << 7))) * (sc * 256.f);
                    };
                    for (unsigned j = 0; j < count + block_rows; ++j) {
                        const uint8_t* row = j < count ? &window[j * 528] : &block[(j - count) * 528];
                        const float ki = dec(row, i), li = dec(row, i + 256);
                        for (unsigned t = 0; t < 256; ++t)
                            d[t] = qrow[t] * dec(row, t) + qrow[t + 256] * dec(row, t + 256);
                        for (unsigned s = 128; s; s >>= 1)
                            for (unsigned t = 0; t < s; ++t) d[t] += d[t + s];
                        const float score = d[0] * scale;
                        const float top = std::fmax(mi, score), b = std::exp(mi - top), p = std::exp(score - top);
                        di = di * b + p;
                        xi = xi * b + ki * p;
                        yi = yi * b + li * p;
                        mi = top;
                    }
                    oth[i] = xi / di;
                    oth[i + 256] = yi / di;
                }
                for (unsigned i = 0; i < 512; ++i) orow[i] = oth[i];
                for (unsigned pair = 0; pair < 32; ++pair) {
                    const unsigned at = 448 + 2 * pair;
                    float s, c; vj_csa::sincosf_local(float(pos + 1 + qi) * table[pair], &s, &c);
                    s = -s;
                    const float x0 = orow[at], x1 = orow[at + 1];
                    orow[at] = x0 * c - x1 * s; orow[at + 1] = x0 * s + x1 * c;
                }
            }
        }
        v3::AttentionBatchV3Args a{};
        a.window = uintptr_t(window.data()); a.block = uintptr_t(block.data()); a.sinks = uintptr_t(sinks.data());
        a.pos = pos; a.block_rows = block_rows; a.heads = heads; a.queries = queries; a.scale = scale;
        for (unsigned qi = 0; qi < queries; ++qi) {
            a.query[qi].q = uintptr_t(&q_orig[qi * heads * 512]);
            a.query[qi].out = uintptr_t(&out_v3[qi * heads * 512]);
        }
        a.rope_table = uintptr_t(table.data());
        a.rope_sign_q = 1; a.rope_sign_o = -1;
        vj_emu_launch(dim3(heads, (queries + 1) / 2), dim3(256), true, [&] { v3::vj_dspark_attention_v3_batch(a); });
        CHECK(!std::memcmp(out_ref.data(), out_v3.data(), out_ref.size() * 4));
        std::puts("ok   attention_v3 + q/o rope bit-exact");
        constexpr unsigned nb = heads*16, stride = nb*40, rows = 32;
        std::vector<uint8_t> ref(queries*stride), packed(queries*stride,0x55);
        VjDsparkWoa w{};
        w.queries=queries; w.dg=heads*512; w.rows=rows;
        auto fused=a;
        for (unsigned j=0; j<queries; ++j) {
            w.x[j]=a.query[j].out; w.y[j]=uintptr_t(&ref[j*stride]);
            fused.query[j].out=uintptr_t(&packed[j*stride]);
        }
        vj_emu_launch(dim3(queries*nb/8),dim3(256),true,[&]{v2::vj_dspark_woa_prep_v2(w);});
        vj_emu_launch(dim3(heads,queries),dim3(256),true,[&]{v4::vj_dspark_v4_attention(fused);});
        CHECK(ref==packed);
        packed.back()^=1; CHECK(ref!=packed); packed.back()^=1;
        std::vector<uint8_t> weights(rows*nb*18), aq(queries*16), expect(queries*16);
        for (unsigned i=0; i<rows*nb*16; ++i) weights[i]=uint8_t(rng());
        std::fill(weights.begin()+rows*nb*16,weights.end(),0x23);
        std::vector<float> oa(rows*queries), sc(2*queries), ref_sc(2*queries);
        w.weights=uintptr_t(weights.data());
        v4::Woa wo{};
        for (unsigned j=0; j<queries; ++j) {
            w.x[j]=fused.query[j].out; w.y[j]=uintptr_t(&oa[j*rows]);
            wo.quant.row[j]={w.y[j],uintptr_t(&aq[j*16]),uintptr_t(&sc[2*j])};
        }
        wo.dense=w;
        vj_emu_launch(dim3(rows/4),dim3(256),true,[&]{v2::vj_dspark_woa_w4_v2(w);});
        vj_emu_launch(dim3(queries),dim3(32),true,[&]{
            const unsigned j=blockIdx.x;
            refv2::quant<true>(oa[rows*j+threadIdx.x],j,threadIdx.x,uintptr_t(expect.data()),uintptr_t(ref_sc.data()));
        });
        vj_emu_launch(dim3(1),dim3(256),true,[&]{v4::vj_dspark_v4_woa(wo);});
        CHECK(aq==expect && !std::memcmp(sc.data(),ref_sc.data(),sc.size()*4));
        std::puts("ok   V4 attention -> packed WO-A -> A4 codes and metadata bit-exact; mutation detected");
        // Replay the second head as a compact local shard. Neither the window
        // nor the block is head-sharded; Q/O and the sink must move together.
        std::vector<float> local_q(queries * 512), local_o(queries * 512);
        a.heads = 1;
        a.sinks += sizeof(float);
        for (unsigned qi = 0; qi < queries; ++qi) {
            std::memcpy(&local_q[qi * 512], &q[(qi * heads + 1) * 512], 512 * sizeof(float));
            a.query[qi].q = uintptr_t(&local_q[qi * 512]);
            a.query[qi].out = uintptr_t(&local_o[qi * 512]);
        }
        vj_emu_launch(dim3(1, (queries + 1) / 2), dim3(256), true, [&] { v3::vj_dspark_attention_v3_batch(a); });
        for (unsigned qi = 0; qi < queries; ++qi)
            CHECK(!std::memcmp(&out_ref[(qi * heads + 1) * 512], &local_o[qi * 512], 512 * sizeof(float)));
        const auto good = local_o;
        sinks[0] = 1.e8f;
        a.sinks = uintptr_t(sinks.data());  // negative control: foreign sink
        vj_emu_launch(dim3(1, (queries + 1) / 2), dim3(256), true, [&] { v3::vj_dspark_attention_v3_batch(a); });
        CHECK(std::memcmp(good.data(), local_o.data(), good.size() * sizeof(float)) != 0);
        std::puts("ok   compact local head bit-exact; wrong sink detected");
    }

    // 5. ob + HC-post V3 vs tile_v2 + scalar hc_post_lane.
    for (unsigned n : {5u,8u}) {
        constexpr unsigned m = 5, nb = 97, k = nb * 32;
        std::vector<uint4> codes(n * nb), act(m * nb);
        std::vector<uint16_t> scales(n * nb);
        for (auto& u : codes) u = {unsigned(rng()), unsigned(rng()), unsigned(rng()), unsigned(rng())};
        for (auto& a : act) a = {unsigned(rng()), unsigned(rng()), unsigned(rng()), unsigned(rng())};
        for (auto& s : scales) s = uint16_t(0x2300 + rng() % 1024);
        std::vector<float> xs(m * nb * 2);
        for (auto& v : xs) v = sample() * 0.01f;
        std::vector<float> f_ref(m * n), res(m * 4 * n), post(m * 4), comb(m * 16);
        for (auto& v : res) v = sample();
        for (auto& v : post) v = sample();
        for (auto& v : comb) v = sample();
        ds::DenseArgs tile{};
        tile.w = uintptr_t(codes.data()); tile.ws = uintptr_t(scales.data());
        tile.rows = n; tile.cols = k; tile.m = m; tile.format = ds::W4A4;
        for (unsigned t = 0; t < m; ++t)
            tile.row[t] = {uintptr_t(&act[t * nb]), uintptr_t(&xs[t * nb * 2]), uintptr_t(&f_ref[t * n])};
        vj_emu_launch(dim3((n + 7) / 8), dim3(256), true, [&] { v2::vj_dspark_tile_w4a4_v2(tile); });
        std::vector<float> res_ref(res);
        for (unsigned t = 0; t < m; ++t) for (unsigned d = 0; d < n; ++d) {
            float* r = &res_ref[(t * 4) * n + d];
            const float x = r[0], y = r[n], z = r[2 * n], w = r[3 * n], f = f_ref[t * n + d];
            for (unsigned j = 0; j < 4; ++j)
                r[j * n] = ds::hc_post_lane(&comb[t * 16], j, post[t * 4 + j], f, x, y, z, w);
        }
        v3::ObHcPostV3Args a{};
        a.w = uintptr_t(codes.data()); a.ws = uintptr_t(scales.data());
        a.rows = n; a.cols = k; a.m = m;
        for (unsigned t = 0; t < m; ++t) {
            a.row[t].x = uintptr_t(&act[t * nb]);
            a.row[t].xs = uintptr_t(&xs[t * nb * 2]);
            a.row[t].res = uintptr_t(&res[(t * 4) * n]);
            a.row[t].post = uintptr_t(&post[t * 4]);
            a.row[t].comb = uintptr_t(&comb[t * 16]);
        }
        const auto initial=res;
        vj_emu_launch(dim3((n + 7) / 8), dim3(256), true, [&] { v3::vj_dspark_ob_hcpost_v3(a); });
        CHECK(!std::memcmp(res_ref.data(), res.data(), res_ref.size() * 4));
        std::puts("ok   ob_hcpost_v3 bit-exact");
        if (n==8) {
            std::copy(initial.begin(),initial.end(),res.begin());
            vj_emu_launch(dim3(1),dim3(256),true,[&]{v4::vj_dspark_v4_ob(a);});
            CHECK(!std::memcmp(res_ref.data(),res.data(),res_ref.size()*4));
            std::puts("ok   V4 OB + in-place HC post bit-exact");
        }
    }

    // Production strides, including untouched rows. Sample the last WG to
    // exercise the final K, scale-plane and stream offsets.
    {
        std::mt19937 gen(606);
        constexpr unsigned m=5, n=5120, nb=256;
        std::vector<uint4> w(n*nb), x(m*nb);
        std::vector<uint16_t> ws(n*nb);
        for (auto& v:w) v={unsigned(gen()),unsigned(gen()),unsigned(gen()),unsigned(gen())};
        for (auto& v:x) v={unsigned(gen()),unsigned(gen()),unsigned(gen()),unsigned(gen())};
        for (auto& v:ws) v=0x2000+gen()%2048;
        std::vector<float> xs(m*nb*2), post(m*4), comb(m*16), ref(m*4*n);
        for (auto vec:{&xs,&post,&comb,&ref}) for (auto& v:*vec) v=float(int(gen()%2001)-1000)/997.f;
        auto got=ref;
        v3::ObHcPostV3Args a{};
        a.w=uintptr_t(w.data()); a.ws=uintptr_t(ws.data()); a.rows=n; a.cols=nb*32; a.m=m;
        for (unsigned t=0;t<m;++t) {
            auto& r=a.row[t];
            r.x=uintptr_t(&x[t*nb]); r.xs=uintptr_t(&xs[t*nb*2]);
            r.post=uintptr_t(&post[t*4]); r.comb=uintptr_t(&comb[t*16]); r.res=uintptr_t(&ref[t*4*n]);
        }
        vj_emu_launch(dim3(1),dim3(256),true,[&]{blockIdx.x=n/8-1; v3::vj_dspark_ob_hcpost_v3(a);});
        for (unsigned t=0;t<m;++t) a.row[t].res=uintptr_t(&got[t*4*n]);
        vj_emu_launch(dim3(1),dim3(256),true,[&]{blockIdx.x=n/8-1; vjdsparkv6::vj_dspark_v6_ob(a);});
        CHECK(!std::memcmp(ref.data(),got.data(),ref.size()*4));
        got.back()=-got.back();
        CHECK(std::memcmp(ref.data(),got.data(),ref.size()*4));
        std::puts("ok   V6 OB vs V3 last full-width tile bit-exact + negative control");
    }
    {
        std::mt19937 gen(607);
        constexpr unsigned m=5, stride=8*128, rows=1024, blocks=stride*rows;
        std::vector<uint8_t> w(blocks*18), x(m*stride*40);
        for (auto& v:w) v=gen();
        for (unsigned i=0;i<blocks;++i) w[16*blocks+2*i+1]=0x20+gen()%8;
        for (auto& v:x) v=gen();
        std::vector<float> ref(m*8*rows,-1), got(ref);
        VjDsparkWoa a{};
        a.queries=m; a.rows=rows; a.dg=4096; a.weights=uintptr_t(w.data());
        for (unsigned t=0;t<m;++t) {
            auto p=&x[t*stride*40];
            a.x[t]=uintptr_t(p); a.y[t]=uintptr_t(&ref[t*8*rows]);
            for (unsigned k=0;k<stride;++k) {
                v2::Meta meta{float(gen()%1000)/1733.f,int(gen()%8192)-4096};
                std::memcpy(p+stride*32+k*8,&meta,8);
            }
        }
        vj_emu_launch(dim3(1,8),dim3(256),true,[&]{blockIdx.x=rows/4-1; v2::vj_dspark_woa_w4_v2(a);});
        for (unsigned t=0;t<m;++t) a.y[t]=uintptr_t(&got[t*8*rows]);
        vj_emu_launch(dim3(1,8),dim3(256),true,[&]{blockIdx.x=rows/4-1; vjdsparkv6::vj_dspark_v6_woa(a);});
        CHECK(!std::memcmp(ref.data(),got.data(),ref.size()*4));
        got.back()=-got.back();
        CHECK(std::memcmp(ref.data(),got.data(),ref.size()*4));
        std::puts("ok   V6 WOA vs V2 all groups last tile bit-exact + negative control");
    }

    // 6. Single-launch Markov step V3 vs ULTRA_V2 markov_v2 + argpart/argmax.
    {
        constexpr unsigned rows = 13, cols = 256, vocab = 64;
        std::vector<float> mat(rows * cols), base(rows), embed(vocab * cols);
        std::vector<unsigned> map(rows);
        for (auto& z : mat) z = float(int(rng() % 16) - 8) * 0.125f;
        for (auto& z : base) z = sample() * 0.01f;
        for (auto& z : embed) z = float(int(rng() % 9) - 4) * 0.25f;
        for (unsigned i = 0; i < rows; ++i) map[i] = 7 * rows - i * 3;
        for (unsigned stage = 0; stage < 3; ++stage) {
            std::vector<float> mrow(rows * cols);
            for (auto& z : mrow) {
                const int q = int(rng() % 16) - 8;
                if (stage == 0) z = q * 0.125f;
                else if (stage == 1) z = q * (1025.f / 32768.f);
                else z = 0.1234567f * q + 0.00013f;
            }
            std::vector<uint8_t> blob(mrow.size() * 4);
            std::memcpy(blob.data(), mrow.data(), blob.size());
            const unsigned fmt = v2::pack_markov(blob);
            const unsigned want_fmt = stage == 0 ? unsigned(ds::BF16) : stage == 1 ? v2::kQ8Exact : unsigned(ds::Wave64);
            CHECK(fmt == want_fmt);
            unsigned token = 5 + stage * 17;
            std::vector<float> me(cols), bias_ref(rows), bias_v3(rows);
            std::memcpy(me.data(), embed.data() + token * cols, cols * 4);
            ds::F32Args fa{};
            fa.w = uintptr_t(blob.data()); fa.x = uintptr_t(me.data()); fa.y = uintptr_t(bias_ref.data());
            fa.rows = rows; fa.cols = cols; fa.format = fmt; fa.gemv_groups = (rows + 3) / 4;
            vj_emu_launch(dim3(fa.gemv_groups), dim3(256), true, [&] { v2::vj_dspark_markov_v2(fa); });
            std::vector<unsigned> partial(2 * v2::kParts, 0);
            unsigned anchor = ~0u;
            vjds41spec::HeadArgs h{};
            h.x = uintptr_t(base.data()); h.w = uintptr_t(bias_ref.data());
            h.rows = rows; h.ws = uintptr_t(map.data()); h.row0 = 0;
            h.part = uintptr_t(partial.data()); h.out_next = uintptr_t(&anchor); h.tp_n = 1;
            vj_emu_launch(dim3(v2::kParts), dim3(256), true, [&] { v2::vj_dspark_argpart_v2(h); });
            vj_emu_launch(dim3(1), dim3(256), true, [&] { v2::vj_dspark_argmax_v2(h); });

            v3::MarkovStepV3Args ma{};
            ma.w = uintptr_t(blob.data()); ma.bias_out = uintptr_t(bias_v3.data());
            ma.base_x = uintptr_t(base.data()); ma.rowmap = uintptr_t(map.data());
            unsigned out_next = ~0u, wcount = 0;
            std::vector<uint32_t> part((rows + 3) / 4 * 2, 0), counter(1, 0);
            ma.out_next = uintptr_t(&out_next);
            ma.table = uintptr_t(embed.data()); ma.token_id_ptr = uintptr_t(&token);
            std::vector<float> me_v3(cols, 0.f);
            ma.me_out = uintptr_t(me_v3.data());
            ma.part = uintptr_t(part.data()); ma.counter = uintptr_t(counter.data());
            ma.status = uintptr_t(&wcount);
            ma.rows = rows; ma.cols = cols; ma.format = fmt; ma.row0 = 0; ma.vocab = vocab;
            ma.me = 0; ma.tp_n = 1; ma.epoch = 1;
            vj_emu_launch(dim3((rows + 3) / 4), dim3(256), true, [&] { v3::vj_dspark_markov_step_v3(ma); });
            CHECK(!std::memcmp(bias_ref.data(), bias_v3.data(), bias_ref.size() * 4));
            CHECK(!std::memcmp(me.data(), me_v3.data(), me.size() * 4));
            CHECK(out_next == anchor && counter[0] == 0);
            // One side WG + two strided producer WGs, including a partial row group.
            std::vector<float> hidden(5120), weight(5376), ref(256);
            for (auto& f : hidden) f = sample();
            for (auto& f : weight) f = sample();
            for (unsigned j = 0; j < weight.size(); ++j)
                ref[j % 256] = fmaf(j < 5120 ? hidden[j] : me[j-5120], weight[j], ref[j % 256]);
            for (unsigned s = 128; s; s >>= 1)
                for (unsigned j = 0; j < s; ++j) ref[j] += ref[j+s];
            float conf = 0.f;
            v3::MarkovConfArgs b{ma, uintptr_t(weight.data()), uintptr_t(hidden.data()), uintptr_t(&conf), 5120, 0};
            out_next = ~0u;
            std::fill(me_v3.begin(), me_v3.end(), 0.f);
            std::fill(bias_v3.begin(), bias_v3.end(), 0.f);
            vj_emu_launch(dim3(3), dim3(256), true, [&] { v3::vj_dspark_markov_conf(b); });
            CHECK(!std::memcmp(&conf, ref.data(), 4));
            CHECK(!std::memcmp(me.data(), me_v3.data(), me.size() * 4));
            CHECK(!std::memcmp(bias_ref.data(), bias_v3.data(), bias_ref.size() * 4));
            CHECK(out_next == anchor && counter[0] == 0);
            ref[0] = nextafterf(conf, INFINITY);
            CHECK(std::memcmp(&conf, ref.data(), 4));
            // Corrupt the reference winner's base logit and reuse the same counter.
            const auto idx = std::find(map.begin(), map.end(), anchor) - map.begin();
            CHECK(idx < rows);
            const float saved = base[idx];
            base[idx] = -INFINITY;
            vj_emu_launch(dim3((rows + 3) / 4), dim3(256), true, [&] { v3::vj_dspark_markov_step_v3(ma); });
            CHECK(out_next != anchor && out_next != ~0u && counter[0] == 0);
            base[idx] = saved;
        }
        std::puts("ok   markov_step_v3 and fused embed+bias+argmax+confidence bit-exact");
    }

    // A non-NaN seed must stay non-NaN even when all candidate scores are NaNs.
    for (float best : {-INFINITY, -1.f, -0.f, 0.f, 1.f, INFINITY})
        for (float cand : {NAN, -INFINITY, -1.f, -0.f, 0.f, 1.f, INFINITY})
            for (unsigned id : {0u, 1u, 2u, ~0u}) {
                const bool ref = !std::isnan(cand) && (cand > best || (cand == best && id < 1u));
                CHECK(v3::tree_wins(cand, id, best, 1u) == ref);
            }
    // 6b. W88 tree verify twins: top-2 (depth 1: best == linear, runner-up = 2nd under head_wins) and dual
    // (depth 2: primary == linear(tok), secondary == linear(tok2)), plain and rank-256 fused-confidence forms.
    {
        constexpr unsigned cols = 256, vocab = 3000;
        for (unsigned trial = 0; trial < 6; ++trial) {
            const unsigned rows = trial < 3 ? 1777u : 61u;  // many WGs / one partial group
            std::vector<float> mat(rows * cols), base(rows), embed(vocab * cols);
            std::vector<unsigned> map(rows);
            for (auto& z : mat) z = float(int(rng() % 16) - 8) * 0.125f;
            for (auto& z : base) z = trial == 2 ? 0.f : sample() * 0.01f;    // trial 2: heavy ties
            for (auto& z : embed) z = float(int(rng() % 9) - 4) * 0.25f;
            for (unsigned i = 0; i < rows; ++i) map[i] = (i * 1543u + 11u) % vocab;
            std::vector<uint8_t> blob(mat.size() * 4);
            std::memcpy(blob.data(), mat.data(), blob.size());
            const unsigned fmt = v2::pack_markov(blob);
            const bool fused = trial & 1u;
            unsigned tok = 7 + trial * 101, tok2 = 900 + trial * 37;
            std::vector<uint32_t> part(((rows + 3) / 4) * 4 + 8, 0), counter(1, 0);
            unsigned status = 0;
            const unsigned nwg = std::min((rows + 3) / 4, 7u);
            auto make = [&](unsigned* t, unsigned* out, float* bias, float* me_out, uint32_t* tree) {
                v3::MarkovStepV3Args ma{};
                ma.w = uintptr_t(blob.data()); ma.bias_out = uintptr_t(bias); ma.base_x = uintptr_t(base.data());
                ma.rowmap = uintptr_t(map.data()); ma.out_next = uintptr_t(out); ma.table = uintptr_t(embed.data());
                ma.token_id_ptr = uintptr_t(t); ma.me_out = uintptr_t(me_out); ma.part = uintptr_t(part.data());
                ma.counter = uintptr_t(counter.data()); ma.status = uintptr_t(&status); ma.reserved = uintptr_t(tree);
                ma.rows = rows; ma.cols = cols; ma.format = fmt; ma.row0 = 0; ma.vocab = vocab;
                ma.me = 0; ma.tp_n = 1; ma.epoch = 1;
                return ma;
            };
            // Linear references.
            std::vector<float> bias1(rows), bias2(rows), me1(cols), me2(cols), scratch_me(cols);
            unsigned lin1 = ~0u, lin2 = ~0u;
            auto la = make(&tok, &lin1, bias1.data(), me1.data(), nullptr);
            vj_emu_launch(dim3(nwg), dim3(256), true, [&] { v3::vj_dspark_markov_step_v3(la); });
            auto lb = make(&tok2, &lin2, bias2.data(), me2.data(), nullptr);
            vj_emu_launch(dim3(nwg), dim3(256), true, [&] { v3::vj_dspark_markov_step_v3(lb); });
            // Scalar top-2 under head_wins over every row.
            float r0v = -INFINITY, r1v = -INFINITY; unsigned r0i = ~0u, r1i = ~0u;
            for (unsigned r = 0; r < rows; ++r) v3::tree_top2_insert(r0v, r0i, r1v, r1i, base[r] + bias1[r], map[r]);
            CHECK(r0i == lin1);
            // Top-2 twin.
            uint32_t tree[2] = {~0u, ~0u};
            unsigned out = ~0u;
            std::vector<float> bias_t(rows), me_t(cols);
            auto ta = make(&tok, &out, bias_t.data(), me_t.data(), tree);
            float conf = 0.f;
            std::vector<float> hidden(512), weight(512 + 256);
            for (auto& f : hidden) f = sample();
            for (auto& f : weight) f = sample();
            if (fused) {
                v3::MarkovConfArgs b{ta, uintptr_t(weight.data()), uintptr_t(hidden.data()), uintptr_t(&conf), 512, 0};
                vj_emu_launch(dim3(nwg + 1), dim3(256), true, [&] { v3::vj_dspark_markov_conf_top2(b); });
                float conf_lin = 0.f;
                unsigned o2 = ~0u;
                v3::MarkovConfArgs bl{make(&tok, &o2, bias_t.data(), me_t.data(), nullptr), uintptr_t(weight.data()),
                                      uintptr_t(hidden.data()), uintptr_t(&conf_lin), 512, 0};
                vj_emu_launch(dim3(nwg + 1), dim3(256), true, [&] { v3::vj_dspark_markov_conf(bl); });
                CHECK(!std::memcmp(&conf, &conf_lin, 4) && o2 == lin1);
            } else {
                vj_emu_launch(dim3(nwg), dim3(256), true, [&] { v3::vj_dspark_markov_step_top2_v3(ta); });
                CHECK(!std::memcmp(bias_t.data(), bias1.data(), rows * 4));
            }
            CHECK(!std::memcmp(me_t.data(), me1.data(), cols * 4));
            CHECK(out == lin1 && tree[0] == r1i && tree[0] != out && counter[0] == 0);
            // Dual twin: token B read from tree[0].
            tree[0] = tok2; tree[1] = ~0u;
            out = ~0u;
            std::fill(bias_t.begin(), bias_t.end(), 0.f);
            auto da = make(&tok, &out, bias_t.data(), me_t.data(), tree);
            if (fused) {
                v3::MarkovConfArgs b{da, uintptr_t(weight.data()), uintptr_t(hidden.data()), uintptr_t(&conf), 512, 0};
                vj_emu_launch(dim3(nwg + 1), dim3(256), true, [&] { v3::vj_dspark_markov_conf_dual(b); });
            } else {
                vj_emu_launch(dim3(nwg), dim3(256), true, [&] { v3::vj_dspark_markov_step_dual_v3(da); });
                CHECK(!std::memcmp(bias_t.data(), bias1.data(), rows * 4));
            }
            CHECK(out == lin1 && tree[0] == tok2 && tree[1] == lin2 && counter[0] == 0 && status == 0);
        }
        std::puts("ok   W88 tree Markov twins: top-2 best == linear, runner-up == scalar top-2, dual == two linear steps");
    }

    // 7. q_b + KV block-store V3 dense half vs tile_v2 and block half vs scalar rope/store.
    {
        constexpr unsigned m = 5, n = 5, nb = 97, k = nb * 32;
        std::vector<uint4> codes(n * nb), act(m * nb);
        std::vector<uint16_t> scales(n * nb);
        for (auto& u : codes) u = {unsigned(rng()), unsigned(rng()), unsigned(rng()), unsigned(rng())};
        for (auto& a : act) a = {unsigned(rng()), unsigned(rng()), unsigned(rng()), unsigned(rng())};
        for (auto& s : scales) s = uint16_t(0x2300 + rng() % 1024);
        std::vector<float> xs(m * nb * 2);
        for (auto& v : xs) v = sample() * 0.01f;
        std::vector<float> ref(m * n), out(m * n);
        ds::DenseArgs tile{};
        tile.w = uintptr_t(codes.data()); tile.ws = uintptr_t(scales.data());
        tile.rows = n; tile.cols = k; tile.m = m; tile.format = ds::W4A4;
        for (unsigned t = 0; t < m; ++t)
            tile.row[t] = {uintptr_t(&act[t * nb]), uintptr_t(&xs[t * nb * 2]), uintptr_t(&ref[t * n])};
        vj_emu_launch(dim3((n + 7) / 8), dim3(256), true, [&] { v2::vj_dspark_tile_w4a4_v2(tile); });
        std::vector<float> kv(m * 512);
        std::vector<uint8_t> block_v3(m * 528, 0), block_ref(m * 528, 0);
        for (auto& x : kv) x = sample();
        std::vector<float> table(32);
        for (auto& t : table) t = 0.001f + 0.0001f * float(rng() % 10);
        v3::QbStoreV3Args a{};
        a.d = tile; a.d.format = ds::W4A4;
        for (unsigned t = 0; t < m; ++t) a.d.row[t].y = uintptr_t(&out[t * n]);
        a.s.block = uintptr_t(block_v3.data()); a.s.table = uintptr_t(table.data());
        a.s.pos = 6; a.s.rows = m;
        for (unsigned q = 0; q < m; ++q) a.s.kv[q] = uintptr_t(&kv[q * 512]);
        // Reference standalone store: one independent WG per KV row.
        vj_emu_launch(dim3(m), dim3(256), true, [&] {
            const unsigned row = blockIdx.x, tid = threadIdx.x;
            if (tid >= 128) return;
            float x[4];
            float peak = vj_csa::rope_ring_load<false>(a.s.kv[row], a.s.table, a.s.pos + 1 + row, tid, x);
            for (unsigned mask = 1; mask < 8; mask <<= 1)
                peak = std::max(peak, __shfl_xor(peak, mask, 64));
            vj_csa::rope_ring_store(uintptr_t(&block_ref[row * 528]), tid, x, peak);
        });
        vj_emu_launch(dim3((n + 7) / 8 + m), dim3(256), true, [&] { v3::vj_dspark_qb_store_v3(a); });
        CHECK(!std::memcmp(ref.data(), out.data(), ref.size() * 4));
        CHECK(block_ref == block_v3);
        block_ref[528] ^= 1;
        CHECK(block_ref != block_v3);
        std::puts("ok   qb_store_v3 dense + KV bytes bit-exact");
    }
    return 0;
}
